using CommunityToolkit.HighPerformance;
using System.Numerics;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;

namespace Matmul
{
    public static class MatmulParallelSimdWinograd
    {
        private const int WinogradThreshold = 64;
        private const int ParallelThreshold = 256;
        private readonly static int vecSize = Vector<double>.Count;

        private class WorkspacePool
        {
            private readonly double[][,] _temps;
            private readonly int _baseSize;

            public WorkspacePool(int maxSize, int levels)
            {
                _baseSize = maxSize;
                // We need 10 temporary matrices per level (for t1-t6, A22Mod, B22Mod, C12_temp, C21_temp)
                _temps = new double[levels * 10][,];

                int size = maxSize / 2;
                for (int level = 0; level < levels && size >= 1; level++)
                {
                    for (int i = 0; i < 10; i++)
                        _temps[level * 10 + i] = new double[size, size];

                    size /= 2;
                }
            }

            public double[,] GetTemp(int level, int index)
            {
                int idx = level * 10 + index;
                if (idx < _temps.Length && _temps[idx] != null)
                    return _temps[idx];

                // Fallback allocation if we exceed pre-allocated levels
                int size = _baseSize >> (level + 1);
                return new double[size, size];
            }
        }

        public static double[,] Multiply(double[,] A, double[,] B)
        {
            int n = A.GetLength(0);
            if (n != A.GetLength(1) || B.GetLength(0) != B.GetLength(1))
                throw new ArgumentException("Matrices must be square");
            if (n != B.GetLength(0))
                throw new ArgumentException("Matrices must have the same dimensions");

            int m = NextPowerOfTwo(n);
            // Allocate padded matrices if needed
            double[,] APadded, BPadded;
            if (m != n)
            {
                APadded = new double[m, m];
                BPadded = new double[m, m];
                A.AsSpan2D().CopyTo(APadded.AsSpan2D(0, 0, n, n));
                B.AsSpan2D().CopyTo(BPadded.AsSpan2D(0, 0, n, n));
            }
            else
            {
                APadded = A;
                BPadded = B;
            }

            // Allocate result and workspace
            var C = new double[m, m];
            // Pre-allocate workspace to reuse across recursion
            // We need space for temporary matrices at each recursion level
            int levels = (int)Math.Log2(m / (double)WinogradThreshold) + 1;
            if (levels < 0)
                levels = 0;

            var workspace = new WorkspacePool(m, levels);
            WinogradRecursive(APadded, BPadded, C, workspace, 0);
            if (m == n)
                return C;

            var result = new double[n, n];
            C.AsSpan2D().Slice(0, 0, n, n).CopyTo(result);
            return result;

        }

        private static int NextPowerOfTwo(int n)
        {
            int power = 1;
            while (power < n) power *= 2;
            return power;
        }

        private static void WinogradRecursive(Memory2D<double> A, Memory2D<double> B, Memory2D<double> C, WorkspacePool pool, int level)
        {
            int n = A.Height;
            if (n <= WinogradThreshold)
            {
                MultiplySimd(A.Span, B.Span, C.Span);
                return;
            }
            int half = n / 2;

            // Get quadrant views (zero-copy slicing!)
            var A11 = A.Slice(0, 0, half, half);
            var A12 = A.Slice(0, half, half, half);
            var A21 = A.Slice(half, 0, half, half);
            var A22 = A.Slice(half, half, half, half);

            var B11 = B.Slice(0, 0, half, half);
            var B12 = B.Slice(0, half, half, half);
            var B21 = B.Slice(half, 0, half, half);
            var B22 = B.Slice(half, half, half, half);

            var C11 = C.Slice(0, 0, half, half);
            var C12 = C.Slice(0, half, half, half);
            var C21 = C.Slice(half, 0, half, half);
            var C22 = C.Slice(half, half, half, half);

            // Get pre-allocated temporaries from workspace
            var A22Mod = pool.GetTemp(level, 0);
            var B22Mod = pool.GetTemp(level, 1);
            var t1 = pool.GetTemp(level, 2);
            var t2 = pool.GetTemp(level, 3);
            var t3 = pool.GetTemp(level, 4);
            var t4 = pool.GetTemp(level, 5);
            var t5 = pool.GetTemp(level, 6);
            var t6 = pool.GetTemp(level, 7);

            // We also need space for M1-M7 results
            // M1, M2 can go directly into C11 (M1+M2 = C11)
            // We'll use workspace for intermediate M values
            var M1 = pool.GetTemp(level, 8);
            var M2 = pool.GetTemp(level, 9);

            // For M3-M7 we'll reuse C quadrants strategically and use additional temps
            var M3 = new double[half, half];
            var M4 = new double[half, half];
            var M5 = new double[half, half];
            var M6 = new double[half, half];
            var M7 = new double[half, half];

            // A22Mod = A12 - A21 + A22
            // B22Mod = B12 - B21 + B22
            AddSubAdd(A12.Span, A21.Span, A22.Span, A22Mod);
            AddSubAdd(B12.Span, B21.Span, B22.Span, B22Mod);

            var B12Span = B12.Span;
            var A22ModSpan = A22Mod.AsSpan2D();
            var B22ModSpan = B22Mod.AsSpan2D();
            // Compute temporaries
            Add(A21.Span, A22Mod, t1);
            Subtract(A22ModSpan, A12.Span, t2);
            Subtract(A22ModSpan, A11.Span, t3);
            Subtract(B22ModSpan, B11.Span, t4);
            Add(B21.Span, B22ModSpan, t5);
            Subtract(B22ModSpan, B12Span, t6);

            // 7 recursive multiplications
            int nextLevel = level + 1;
            if (level == 0 && n > ParallelThreshold)
            {
                // Each parallel task needs its own workspace to avoid data races
                int remainingLevels = (int)Math.Log2(half / (double)WinogradThreshold) + 1;
                Parallel.Invoke(
                    () => { var wp = new WorkspacePool(half, remainingLevels); WinogradRecursive(A11, B11, M1, wp, 0); },
                    () => { var wp = new WorkspacePool(half, remainingLevels); WinogradRecursive(A12, B21, M2, wp, 0); },
                    () => { var wp = new WorkspacePool(half, remainingLevels); WinogradRecursive(A21, t4, M3, wp, 0); },
                    () => { var wp = new WorkspacePool(half, remainingLevels); WinogradRecursive(A22Mod, B22Mod, M4, wp, 0); },
                    () => { var wp = new WorkspacePool(half, remainingLevels); WinogradRecursive(t1, t5, M5, wp, 0); },
                    () => { var wp = new WorkspacePool(half, remainingLevels); WinogradRecursive(t2, t6, M6, wp, 0); },
                    () => { var wp = new WorkspacePool(half, remainingLevels); WinogradRecursive(t3, B12, M7, wp, 0); }
                );
            }
            else
            {
                WinogradRecursive(A11, B11, M1, pool, nextLevel);
                WinogradRecursive(A12, B21, M2, pool, nextLevel);
                WinogradRecursive(A21, t4, M3, pool, nextLevel);
                WinogradRecursive(A22Mod, B22Mod, M4, pool, nextLevel);
                WinogradRecursive(t1, t5, M5, pool, nextLevel);
                WinogradRecursive(t2, t6, M6, pool, nextLevel);
                WinogradRecursive(t3, B12, M7, pool, nextLevel);
            }
            // Combine results into C
            // C11 = M1 + M2
            // C12 = M5 - M7 - C22  (where C22 = M5 + M6 - M2 - M4)
            // C21 = C22 - (M3 + M6)
            // C22 = M5 + M6 - M2 - M4

            var M2Span = new Span2D<double>(M2);
            var M5Span = new Span2D<double>(M5);
            var M6Span = new Span2D<double>(M6);
            Add(M1, M2Span, C11.Span);
            Compute_C22(M5Span, M6Span, M2Span, M4, C22.Span);
            Subtract(M5Span, M7, C12.Span);
            SubtractInPlace(C12.Span, C22.Span);
            Add(M3, M6Span, C21.Span);
            SubtractFromInPlace(C22.Span, C21.Span);
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static void Add(Span2D<double> A, Span2D<double> B, Span2D<double> C)
        {
            int rows = A.Height;
            int cols = A.Width;
            for (int i = 0; i < rows; i++)
            {
                var sA = A.GetRowSpan(i);
                var sB = B.GetRowSpan(i);
                var sC = C.GetRowSpan(i);
                var vA = MemoryMarshal.Cast<double, Vector<double>>(sA);
                var vB = MemoryMarshal.Cast<double, Vector<double>>(sB);
                var vC = MemoryMarshal.Cast<double, Vector<double>>(sC);
                int vecLength = vA.Length;
                for (int jVec = 0; jVec < vecLength; jVec++)
                    vC[jVec] = vA[jVec] + vB[jVec];

                for (int j = vecLength * vecSize; j < cols; j++)
                    sC[j] = sA[j] + sB[j];
            }
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static void Subtract(Span2D<double> A, Span2D<double> B, Span2D<double> C)
        {
            int rows = A.Height;
            int cols = A.Width;
            for (int i = 0; i < rows; i++)
            {
                var sA = A.GetRowSpan(i);
                var sB = B.GetRowSpan(i);
                var sC = C.GetRowSpan(i);
                var vA = MemoryMarshal.Cast<double, Vector<double>>(sA);
                var vB = MemoryMarshal.Cast<double, Vector<double>>(sB);
                var vC = MemoryMarshal.Cast<double, Vector<double>>(sC);
                int vecLength = vA.Length;
                for (int jVec = 0; jVec < vecLength; jVec++)
                    vC[jVec] = vA[jVec] - vB[jVec];

                for (int j = vecLength * vecSize; j < cols; j++)
                    sC[j] = sA[j] - sB[j];
            }
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static void SubtractInPlace(Span2D<double> A, Span2D<double> B)
        {
            // A = A - B
            int rows = A.Height;
            int cols = A.Width;
            for (int i = 0; i < rows; i++)
            {
                var sA = A.GetRowSpan(i);
                var sB = B.GetRowSpan(i);
                var vA = MemoryMarshal.Cast<double, Vector<double>>(sA);
                var vB = MemoryMarshal.Cast<double, Vector<double>>(sB);
                int vecLength = vA.Length;
                for (int jVec = 0; jVec < vecLength; jVec++)
                    vA[jVec] -= vB[jVec];

                for (int j = vecLength * vecSize; j < cols; j++)
                    sA[j] -= sB[j];
            }
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static void SubtractFromInPlace(Span2D<double> A, Span2D<double> B)
        {
            // B = A - B
            int rows = A.Height;
            int cols = A.Width;
            for (int i = 0; i < rows; i++)
            {
                var sA = A.GetRowSpan(i);
                var sB = B.GetRowSpan(i);
                var vA = MemoryMarshal.Cast<double, Vector<double>>(sA);
                var vB = MemoryMarshal.Cast<double, Vector<double>>(sB);
                int vecLength = vA.Length;
                for (int jVec = 0; jVec < vecLength; jVec++)
                    vB[jVec] = vA[jVec] - vB[jVec];

                for (int j = vecLength * vecSize; j < cols; j++)
                    sB[j] = sA[j] - sB[j];
            }
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static void AddSubAdd(Span2D<double> A, Span2D<double> B, Span2D<double> C, Span2D<double> result)
        {
            // result = A - B + C
            int rows = A.Height;
            int cols = A.Width;
            for (int i = 0; i < rows; i++)
            {
                var sA = A.GetRowSpan(i);
                var sB = B.GetRowSpan(i);
                var sC = C.GetRowSpan(i);
                var sR = result.GetRowSpan(i);
                var vA = MemoryMarshal.Cast<double, Vector<double>>(sA);
                var vB = MemoryMarshal.Cast<double, Vector<double>>(sB);
                var vC = MemoryMarshal.Cast<double, Vector<double>>(sC);
                var vR = MemoryMarshal.Cast<double, Vector<double>>(sR);
                int vecLength = vA.Length;
                for (int jVec = 0; jVec < vecLength; jVec++)
                    vR[jVec] = vA[jVec] - vB[jVec] + vC[jVec];

                for (int j = vecLength * vecSize; j < cols; j++)
                    sR[j] = sA[j] - sB[j] + sC[j];
            }
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static void Compute_C22(Span2D<double> M5, Span2D<double> M6, Span2D<double> M2, Span2D<double> M4, Span2D<double> C22)
        {
            // C22 = M5 + M6 - M2 - M4
            int rows = M5.Height;
            int cols = M5.Width;
            for (int i = 0; i < rows; i++)
            {
                var s2 = M2.GetRowSpan(i);
                var s4 = M4.GetRowSpan(i);
                var s5 = M5.GetRowSpan(i);
                var s6 = M6.GetRowSpan(i);
                var sC = C22.GetRowSpan(i);
                var v2 = MemoryMarshal.Cast<double, Vector<double>>(s2);
                var v4 = MemoryMarshal.Cast<double, Vector<double>>(s4);
                var v5 = MemoryMarshal.Cast<double, Vector<double>>(s5);
                var v6 = MemoryMarshal.Cast<double, Vector<double>>(s6);
                var vC = MemoryMarshal.Cast<double, Vector<double>>(sC);
                int vecLength = v5.Length;
                for (int jVec = 0; jVec < vecLength; jVec++)
                    vC[jVec] = v5[jVec] + v6[jVec] - v2[jVec] - v4[jVec];

                for (int j = vecLength * vecSize; j < cols; j++)
                    sC[j] = s5[j] + s6[j] - s2[j] - s4[j];
            }
        }

        private static void MultiplySimd(Span2D<double> A, Span2D<double> B, Span2D<double> C)
        {
            int n = A.Height;
            // Clear C first
            for (int i = 0; i < n; i++)
            {
                var rowC = C.GetRowSpan(i);
                rowC.Clear();
            }
            for (int i = 0; i < n; i++)
            {
                var sA = A.GetRowSpan(i);
                var sC = C.GetRowSpan(i);
                Span<Vector<double>> vC = MemoryMarshal.Cast<double, Vector<double>>(sC);
                for (int k = 0; k < n; k++)
                {
                    var A_ik = sA[k];
                    var vA = new Vector<double>(A_ik);
                    var sB = B.GetRowSpan(k);
                    ReadOnlySpan<Vector<double>> vB = MemoryMarshal.Cast<double, Vector<double>>(sB);
                    var vecLength = vB.Length;
                    for (int jVec = 0; jVec < vecLength; ++jVec)
                        vC[jVec] += vB[jVec] * vA;

                    for (int j = vecLength * vecSize; j < n; ++j)
                        sC[j] += A_ik * sB[j];
                }
            }
        }
    }
}