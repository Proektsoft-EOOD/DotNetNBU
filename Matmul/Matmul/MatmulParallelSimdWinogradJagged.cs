using System.Buffers;
using System.Numerics;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;

namespace Matmul
{
    public static class MatmulParallelSimdWinogradJagged
    {
        private const int KernelSize = 64; //Do not change this value!!!
        private const int ParallelThreshold = 256;
        private static readonly int VecSize = Vector<double>.Count;
        private static readonly ArrayPool<double> Pool = ArrayPool<double>.Shared;
        public static bool IsUnrolled = false; // Switch to benchmark unrolled version of the 64x64 kernels
        private readonly struct MatrixView
        {
            private readonly double[] _data;
            public readonly int Rows;
            public readonly int Cols;
            public readonly int Stride;
            private readonly int _offset;

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public MatrixView(double[] data, int n) : this(data, n, n, n, 0) { }

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public MatrixView(double[] data, int rows, int cols, int stride, int offset)
            {
                _data = data;
                Rows = rows;
                Cols = cols;
                Stride = stride;
                _offset = offset;
            }

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public Span<double> GetRow(int row) => _data.AsSpan(_offset + row * Stride, Cols);

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public ref double GetRowReference(int row) => ref _data[_offset + row * Stride];

            public double this[int row, int col]
            {
                [MethodImpl(MethodImplOptions.AggressiveInlining)]
                get => _data[_offset + row * Stride + col];
                [MethodImpl(MethodImplOptions.AggressiveInlining)]
                set => _data[_offset + row * Stride + col] = value;
            }

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public MatrixView Slice(int rowStart, int colStart, int rows, int cols) =>
                new(_data, rows, cols, Stride, _offset + rowStart * Stride + colStart);
        }

        public static double[][] Multiply(double[][] A, double[][] B)
        {
            var n = A.Length;
            if (A.Length != A[0].Length || B.Length != B[0].Length)
                throw new ArgumentException("Matrices must be square");
            if (n != B.Length)
                throw new ArgumentException("Matrices must have the same dimensions");

            var m = NextPowerOfTwo(n);
            var l = m * m;
            var AFlat = Pool.Rent(l);
            var BFlat = Pool.Rent(l);
            var CFlat = Pool.Rent(l);
            try
            {
                AFlat.AsSpan().Clear();
                BFlat.AsSpan().Clear();
                CFlat.AsSpan().Clear();
                CopyToFlat(A, AFlat, n, m);
                CopyToFlat(B, BFlat, n, m);
                var viewA = new MatrixView(AFlat, m);
                var viewB = new MatrixView(BFlat, m);
                var viewC = new MatrixView(CFlat, m);
                WinogradRecursive(viewA, viewB, viewC, 0);
                var result = new double[n][];
                var ii = 0; 
                for (int i = 0; i < n; i++)
                {
                    result[i] = new double[n];
                    Array.Copy(CFlat, ii, result[i], 0, n);
                    ii += m;
                }
                return result;
            }
            finally
            {
                Pool.Return(AFlat);
                Pool.Return(BFlat);
                Pool.Return(CFlat);
            }
        }
        private static void CopyToFlat(double[][] src, double[] dst, int n, int stride)
        {
            var ii = 0;
            for (int i = 0; i < n; i++)
            {
                Array.Copy(src[i], 0, dst, ii, n);
                ii += stride;
            }
        }

        private static int NextPowerOfTwo(int n)
        {
            var power = 1;
            while (power < n) 
                power *= 2;

            return power;
        }

        private static void WinogradRecursive(MatrixView A, MatrixView B, MatrixView C, int level)
        {
            var n = A.Rows;
            if (n == KernelSize)

            {
                if (Avx512F.IsSupported)
                {
                    if (IsUnrolled)
                        MultiplyAvx512Kernel_64x64_unrolled(A, B, C);
                    else
                        MultiplyAvx512Kernel_64x64(A, B, C);
                }
                else if (Fma.IsSupported)
                {
                    if (IsUnrolled)
                        MultiplyFmaKernel_64x64_unrolled(A, B, C);
                    else
                        MultiplyFmaKernel_64x64(A, B, C);
                }
                else
                    MultiplySimdGeneric(A, B, C);

                return;
            }
            if (n < KernelSize)
            {
                MultiplySimd(A, B, C);
                return;
            }
            var half = n / 2;
            var l = half * half;
            // Zero-copy quadrant slicing!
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
            // Rent temporaries
            double[] a22Mod = Pool.Rent(l);
            double[] b22Mod = Pool.Rent(l);
            double[] t1 = Pool.Rent(l);
            double[] t2 = Pool.Rent(l);
            double[] t3 = Pool.Rent(l);
            double[] t4 = Pool.Rent(l);
            double[] t5 = Pool.Rent(l);
            double[] t6 = Pool.Rent(l);
            double[] m1 = Pool.Rent(l);
            double[] m2 = Pool.Rent(l);
            double[] m3 = Pool.Rent(l);
            double[] m4 = Pool.Rent(l);
            double[] m5 = Pool.Rent(l);
            double[] m6 = Pool.Rent(l);
            double[] m7 = Pool.Rent(l);
            try
            {
                // Create views for temporaries
                var A22Mod = new MatrixView(a22Mod, half);
                var B22Mod = new MatrixView(b22Mod, half);
                var M1 = new MatrixView(m1, half);
                var M2 = new MatrixView(m2, half);
                var M3 = new MatrixView(m3, half);
                var M4 = new MatrixView(m4, half);
                var M5 = new MatrixView(m5, half);
                var M6 = new MatrixView(m6, half);
                var M7 = new MatrixView(m7, half);
                // A22Mod = A12 - A21 + A22
                // B22Mod = B12 - B21 + B22
                AddSubAdd(A12, A21, A22, A22Mod);
                AddSubAdd(B12, B21, B22, B22Mod);
                int nextLevel = level + 1;
                // 7 recursive parallel multiplications
                if (level == 0 && n > ParallelThreshold)
                {
                    // Parallel execution now works with regular struct
                    Parallel.Invoke(
                        () => WinogradRecursive(A11, B11, M1, nextLevel),
                        () => WinogradRecursive(A12, B21, M2, nextLevel),
                        () =>
                        {
                            var T4 = new MatrixView(t4, half);
                            Subtract(B22Mod, B11, T4);
                            WinogradRecursive(A21, T4, M3, nextLevel);
                        },
                        () => WinogradRecursive(A22Mod, B22Mod, M4, nextLevel),
                        () => {
                            var T1 = new MatrixView(t1, half);
                            var T5 = new MatrixView(t5, half);
                            Add(A21, A22Mod, T1);
                            Add(B21, B22Mod, T5);
                            WinogradRecursive(T1, T5, M5, nextLevel);
                        },
                        () =>
                        {
                            var T2 = new MatrixView(t2, half);
                            var T6 = new MatrixView(t6, half);
                            Subtract(A22Mod, A12, T2);
                            Subtract(B22Mod, B12, T6);
                            WinogradRecursive(T2, T6, M6, nextLevel);
                        },
                        () =>
                        {
                            var T3 = new MatrixView(t3, half);
                            Subtract(A22Mod, A11, T3);
                            WinogradRecursive(T3, B12, M7, nextLevel);
                        }
                    );
                }
                else
                {
                    // Compute temporaries
                    var T1 = new MatrixView(t1, half);
                    var T2 = new MatrixView(t2, half);
                    var T3 = new MatrixView(t3, half);
                    var T4 = new MatrixView(t4, half);
                    var T5 = new MatrixView(t5, half);
                    var T6 = new MatrixView(t6, half);
                    // 7 recursive multiplications
                    Add(A21, A22Mod, T1);      // T1 = A21 + A22Mod
                    Subtract(A22Mod, A12, T2); // T2 = A22Mod - A12
                    Subtract(A22Mod, A11, T3); // T3 = A22Mod - A11
                    Subtract(B22Mod, B11, T4); // T4 = B22Mod - B11
                    Add(B21, B22Mod, T5);      // T5 = B21 + B22Mod
                    Subtract(B22Mod, B12, T6); // T6 = B22Mod - B12
                    WinogradRecursive(A11, B11, M1, nextLevel);
                    WinogradRecursive(A12, B21, M2, nextLevel);
                    WinogradRecursive(A21, T4, M3, nextLevel);
                    WinogradRecursive(A22Mod, B22Mod, M4, nextLevel);
                    WinogradRecursive(T1, T5, M5, nextLevel);
                    WinogradRecursive(T2, T6, M6, nextLevel);
                    WinogradRecursive(T3, B12, M7, nextLevel);
                }
                // Combine results
                Add(M1, M2, C11);                    // C11 = M1 + M2
                Compute_C22(M5, M6, M2, M4, C22);    // C22 = M5 + M6 - M2 - M4
                Subtract(M5, M7, C12);               // C12 = M5 - M7
                SubtractInPlace(C12, C22);           // C12 -= C22
                Add(M3, M6, C21);                    // C21 = M3 + M6
                SubtractFromInPlace(C22, C21);       // C21 = C22 - C21
            }
            finally
            {
                Pool.Return(a22Mod);
                Pool.Return(b22Mod);
                Pool.Return(t1);
                Pool.Return(t2);
                Pool.Return(t3);
                Pool.Return(t4);
                Pool.Return(t5);
                Pool.Return(t6);
                Pool.Return(m1);
                Pool.Return(m2);
                Pool.Return(m3);
                Pool.Return(m4);
                Pool.Return(m5);
                Pool.Return(m6);
                Pool.Return(m7);
            }
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static void Add(MatrixView A, MatrixView B, MatrixView C)
        {
            var rows = A.Rows;
            var cols = A.Cols;
            for (int i = 0; i < rows; i++)
            {
                var sA = A.GetRow(i);
                var sB = B.GetRow(i);
                var sC = C.GetRow(i);
                var vA = MemoryMarshal.Cast<double, Vector<double>>(sA);
                var vB = MemoryMarshal.Cast<double, Vector<double>>(sB);
                var vC = MemoryMarshal.Cast<double, Vector<double>>(sC);
                var vecLen = vA.Length;
                for (int j = 0; j < vecLen; j++)
                    vC[j] = vA[j] + vB[j];

                for (int j = vecLen * VecSize; j < cols; j++)
                    sC[j] = sA[j] + sB[j];
            }
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static void Subtract(MatrixView A, MatrixView B, MatrixView C)
        {
            var rows = A.Rows;
            var cols = A.Cols;
            for (int i = 0; i < rows; i++)
            {
                var sA = A.GetRow(i);
                var sB = B.GetRow(i);
                var sC = C.GetRow(i);
                var vA = MemoryMarshal.Cast<double, Vector<double>>(sA);
                var vB = MemoryMarshal.Cast<double, Vector<double>>(sB);
                var vC = MemoryMarshal.Cast<double, Vector<double>>(sC);
                var vecLen = vA.Length;
                for (int j = 0; j < vecLen; j++)
                    vC[j] = vA[j] - vB[j];

                for (int j = vecLen * VecSize; j < cols; j++)
                    sC[j] = sA[j] - sB[j];
            }
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static void SubtractInPlace(MatrixView A, MatrixView B)
        {
            // A = A - B
            var rows = A.Rows;
            var cols = A.Cols;
            for (int i = 0; i < rows; i++)
            {
                var sA = A.GetRow(i);
                var sB = B.GetRow(i);
                var vA = MemoryMarshal.Cast<double, Vector<double>>(sA);
                var vB = MemoryMarshal.Cast<double, Vector<double>>(sB);
                var vecLen = vA.Length;
                for (int j = 0; j < vecLen; j++)
                    vA[j] -= vB[j];

                for (int j = vecLen * VecSize; j < cols; j++)
                    sA[j] -= sB[j];
            }
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static void SubtractFromInPlace(MatrixView A, MatrixView B)
        {
            // B = A - B
            var rows = A.Rows;
            var cols = A.Cols;
            for (int i = 0; i < rows; i++)
            {
                var sA = A.GetRow(i);
                var sB = B.GetRow(i);
                var vA = MemoryMarshal.Cast<double, Vector<double>>(sA);
                var vB = MemoryMarshal.Cast<double, Vector<double>>(sB);
                var vecLen = vA.Length;
                for (int j = 0; j < vecLen; j++)
                    vB[j] = vA[j] - vB[j];

                for (int j = vecLen * VecSize; j < cols; j++)
                    sB[j] = sA[j] - sB[j];
            }
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static void AddSubAdd(MatrixView A, MatrixView B, MatrixView C, MatrixView result)
        {
            // result = A - B + C
            var rows = A.Rows;
            var cols = A.Cols;
            for (int i = 0; i < rows; i++)
            {
                var sA = A.GetRow(i);
                var sB = B.GetRow(i);
                var sC = C.GetRow(i);
                var sR = result.GetRow(i);
                var vA = MemoryMarshal.Cast<double, Vector<double>>(sA);
                var vB = MemoryMarshal.Cast<double, Vector<double>>(sB);
                var vC = MemoryMarshal.Cast<double, Vector<double>>(sC);
                var vR = MemoryMarshal.Cast<double, Vector<double>>(sR);
                var vecLen = vA.Length;
                for (int j = 0; j < vecLen; j++)
                    vR[j] = vA[j] - vB[j] + vC[j];

                for (int j = vecLen * VecSize; j < cols; j++)
                    sR[j] = sA[j] - sB[j] + sC[j];
            }
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static void Compute_C22(MatrixView M5, MatrixView M6, MatrixView M2, MatrixView M4, MatrixView C22)
        {
            // C22 = M5 + M6 - M2 - M4
            var rows = M5.Rows;
            var cols = M5.Cols;
            for (int i = 0; i < rows; i++)
            {
                var s2 = M2.GetRow(i);
                var s4 = M4.GetRow(i);
                var s5 = M5.GetRow(i);
                var s6 = M6.GetRow(i);
                var sC = C22.GetRow(i);
                var v2 = MemoryMarshal.Cast<double, Vector<double>>(s2);
                var v4 = MemoryMarshal.Cast<double, Vector<double>>(s4);
                var v5 = MemoryMarshal.Cast<double, Vector<double>>(s5);
                var v6 = MemoryMarshal.Cast<double, Vector<double>>(s6);
                var vC = MemoryMarshal.Cast<double, Vector<double>>(sC);
                var vecLen = v5.Length;
                for (int j = 0; j < vecLen; j++)
                    vC[j] = v5[j] + v6[j] - v2[j] - v4[j];

                for (int j = vecLen * VecSize; j < cols; j++)
                    sC[j] = s5[j] + s6[j] - s2[j] - s4[j];
            }
        }

        private static void MultiplySimd(MatrixView A, MatrixView B, MatrixView C)
        {
            if (Avx512F.IsSupported)
                MultiplyAvx512(A, B, C);
            else if (Fma.IsSupported)
                MultiplyFma(A, B, C);
            else
                MultiplySimdGeneric(A, B, C);
        }

        // Generic SIMD version
        private static void MultiplySimdGeneric(MatrixView A, MatrixView B, MatrixView C)
        {
            int n = A.Rows;
            for (int i = 0; i < n; ++i)
            {
                var sC = C.GetRow(i);
                sC.Clear();
                var vC = MemoryMarshal.Cast<double, Vector<double>>(sC);
                ref Vector<double> c = ref MemoryMarshal.GetReference(vC);
                for (int k = 0; k < n; ++k)
                {
                    var A_ik = A[i, k];
                    var vA = new Vector<double>(A_ik);
                    var sB = B.GetRow(k);
                    var vB = MemoryMarshal.Cast<double, Vector<double>>(sB);
                    ref Vector<double> b = ref MemoryMarshal.GetReference(vB);
                    var vecLen = vB.Length;
                    for (int j = 0; j < vecLen; ++j)
                        Unsafe.Add(ref c, j) += vA * Unsafe.Add(ref b, j);

                    for (int j = vecLen * VecSize; j < n; ++j)
                        sC[j] += A_ik * sB[j];
                }
            }
        }

        // FMA version (AVX2 with FMA)
        private static void MultiplyFma(MatrixView A, MatrixView B, MatrixView C)
        {
            int n = A.Rows;
            for (int i = 0; i < n; ++i)
            {
                var sC = C.GetRow(i);
                sC.Clear();
                ref double rC = ref MemoryMarshal.GetReference(sC);
                for (int k = 0; k < n; ++k)
                {
                    var A_ik = A[i, k];
                    var sB = B.GetRow(k);
                    ref var rB = ref MemoryMarshal.GetReference(sB);
                    // Process 4 doubles at a time with AVX2 + FMA
                    var vA = Vector256.Create(A_ik);
                    int j = 0;
                    for (; j + 4 <= n; j += 4)
                    {
                        var vB = Unsafe.As<double, Vector256<double>>(ref Unsafe.Add(ref rB, j));
                        var vC = Unsafe.As<double, Vector256<double>>(ref Unsafe.Add(ref rC, j));
                        // FMA: vC = vC + (vA * vB)
                        vC = Fma.MultiplyAdd(vA, vB, vC);
                        Unsafe.As<double, Vector256<double>>(ref Unsafe.Add(ref rC, j)) = vC;
                    }
                    for (; j < n; ++j)
                        Unsafe.Add(ref rC, j) += A_ik * Unsafe.Add(ref rB, j);
                }
            }
        }

        // AVX-512 version
        private static void MultiplyAvx512(MatrixView A, MatrixView B, MatrixView C)
        {
            int n = A.Rows;
            for (int i = 0; i < n; ++i)
            {
                var sC = C.GetRow(i);
                sC.Clear();
                ref var rC = ref MemoryMarshal.GetReference(sC);
                for (int k = 0; k < n; ++k)
                {
                    var A_ik = A[i, k];
                    var sB = B.GetRow(k);
                    ref var rB = ref MemoryMarshal.GetReference(sB);
                    // Process 8 doubles at a time with AVX-512
                    var vA = Vector512.Create(A_ik);
                    int j = 0;
                    for (; j + 8 <= n; j += 8)
                    {
                        var vB = Unsafe.As<double, Vector512<double>>(ref Unsafe.Add(ref rB, j));
                        var vC = Unsafe.As<double, Vector512<double>>(ref Unsafe.Add(ref rC, j));
                        vC = Avx512F.FusedMultiplyAdd(vA, vB, vC);
                        Unsafe.As<double, Vector512<double>>(ref Unsafe.Add(ref rC, j)) = vC;
                    }
                    // Handle remainder with AVX2 if possible
                    if (Fma.IsSupported && j + 4 <= n)
                    {
                        var vA256 = Vector256.Create(A_ik);
                        var vB256 = Unsafe.As<double, Vector256<double>>(ref Unsafe.Add(ref rB, j));
                        var vC256 = Unsafe.As<double, Vector256<double>>(ref Unsafe.Add(ref rC, j));
                        vC256 = Fma.MultiplyAdd(vA256, vB256, vC256);
                        Unsafe.As<double, Vector256<double>>(ref Unsafe.Add(ref rC, j)) = vC256;
                        j += 4;
                    }
                    // Handle final remainder
                    for (; j < n; ++j)
                        Unsafe.Add(ref rC, j) += A_ik * Unsafe.Add(ref rB, j);
                }
            }
        }

        // AVX-512 kernel for 64x64 matrices
        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        private static void MultiplyAvx512Kernel_64x64(MatrixView A, MatrixView B, MatrixView C)
        {
            const int VectorSize = 8;
            const int VectorsPerRow = KernelSize / VectorSize;

            // Allocate accumulator ays outside the loop
            Span<Vector512<double>> vC0 = stackalloc Vector512<double>[VectorsPerRow];
            Span<Vector512<double>> vC1 = stackalloc Vector512<double>[VectorsPerRow];

            for (int i = 0; i < KernelSize; i += 2)
            {
                ref double rC0 = ref C.GetRowReference(i);
                ref double rC1 = ref C.GetRowReference(i + 1);
                // Get references to the start of accumulator ays
                ref var refC0 = ref MemoryMarshal.GetReference(vC0);
                ref var refC1 = ref MemoryMarshal.GetReference(vC1);
                // Clear/initialize for this i-iteration
                for (int j = 0; j < VectorsPerRow; ++j)
                {
                    Unsafe.Add(ref refC0, j) = Vector512<double>.Zero;
                    Unsafe.Add(ref refC1, j) = Vector512<double>.Zero;
                }
                for (int k = 0; k < KernelSize; ++k)
                {
                    var vA0 = Vector512.Create(A[i, k]);
                    var vA1 = Vector512.Create(A[i + 1, k]);
                    ref double rB = ref B.GetRowReference(k);

                    // Process all 8 vectors
                    for (int j = 0; j < VectorsPerRow; ++j)
                    {
                        var vB = Unsafe.As<double, Vector512<double>>(ref rB);
                        Unsafe.Add(ref refC0, j) = Avx512F.FusedMultiplyAdd(vA0, vB, Unsafe.Add(ref refC0, j));
                        Unsafe.Add(ref refC1, j) = Avx512F.FusedMultiplyAdd(vA1, vB, Unsafe.Add(ref refC1, j));
                        rB = ref Unsafe.Add(ref rB, VectorSize);
                    }
                }

                // Store results
                ref double pC0 = ref rC0;
                ref double pC1 = ref rC1;
                for (int j = 0; j < VectorsPerRow; ++j)
                {
                    Unsafe.As<double, Vector512<double>>(ref pC0) = Unsafe.Add(ref refC0, j);
                    Unsafe.As<double, Vector512<double>>(ref pC1) = Unsafe.Add(ref refC1, j);
                    pC0 = ref Unsafe.Add(ref pC0, VectorSize);
                    pC1 = ref Unsafe.Add(ref pC1, VectorSize);
                }
            }
        }


        // Optimized 64x64 micro-kernel with register blocking unrolled for 2 rows of C and 8 vectors per row (full width)
        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        private static void MultiplyAvx512Kernel_64x64_unrolled(MatrixView A, MatrixView B, MatrixView C)
        {
            // For 64x64, process entire matrix with optimal micro-kernels
            // Using 2x8 register blocking (2 rows of C, 8 vectors per row)
            for (int i = 0; i < KernelSize; i += 2)
            {
                ref double rC0 = ref C.GetRowReference(i);
                ref double rC1 = ref C.GetRowReference(i + 1);

                // Clear the two rows
                for (int j = 0; j < KernelSize; j += 8)
                {
                    Unsafe.As<double, Vector512<double>>(ref Unsafe.Add(ref rC0, j)) = Vector512<double>.Zero;
                    Unsafe.As<double, Vector512<double>>(ref Unsafe.Add(ref rC1, j)) = Vector512<double>.Zero;
                }
                for (int k = 0; k < KernelSize; ++k)
                {
                    double a0 = A[i, k];
                    double a1 = A[i + 1, k];
                    var vA0 = Vector512.Create(a0);
                    var vA1 = Vector512.Create(a1);
                    ref double rB = ref B.GetRowReference(k);

                    // Process entire row with 8 vector registers (64 doubles)
                    var vB0 = Unsafe.As<double, Vector512<double>>(ref rB);
                    var vB1 = Unsafe.As<double, Vector512<double>>(ref Unsafe.Add(ref rB, 8));
                    var vB2 = Unsafe.As<double, Vector512<double>>(ref Unsafe.Add(ref rB, 16));
                    var vB3 = Unsafe.As<double, Vector512<double>>(ref Unsafe.Add(ref rB, 24));
                    var vB4 = Unsafe.As<double, Vector512<double>>(ref Unsafe.Add(ref rB, 32));
                    var vB5 = Unsafe.As<double, Vector512<double>>(ref Unsafe.Add(ref rB, 40));
                    var vB6 = Unsafe.As<double, Vector512<double>>(ref Unsafe.Add(ref rB, 48));
                    var vB7 = Unsafe.As<double, Vector512<double>>(ref Unsafe.Add(ref rB, 56));

                    // Row 0: 8 FMAs
                    var vC00 = Unsafe.As<double, Vector512<double>>(ref rC0);
                    var vC01 = Unsafe.As<double, Vector512<double>>(ref Unsafe.Add(ref rC0, 8));
                    var vC02 = Unsafe.As<double, Vector512<double>>(ref Unsafe.Add(ref rC0, 16));
                    var vC03 = Unsafe.As<double, Vector512<double>>(ref Unsafe.Add(ref rC0, 24));
                    var vC04 = Unsafe.As<double, Vector512<double>>(ref Unsafe.Add(ref rC0, 32));
                    var vC05 = Unsafe.As<double, Vector512<double>>(ref Unsafe.Add(ref rC0, 40));
                    var vC06 = Unsafe.As<double, Vector512<double>>(ref Unsafe.Add(ref rC0, 48));
                    var vC07 = Unsafe.As<double, Vector512<double>>(ref Unsafe.Add(ref rC0, 56));

                    vC00 = Avx512F.FusedMultiplyAdd(vA0, vB0, vC00);
                    vC01 = Avx512F.FusedMultiplyAdd(vA0, vB1, vC01);
                    vC02 = Avx512F.FusedMultiplyAdd(vA0, vB2, vC02);
                    vC03 = Avx512F.FusedMultiplyAdd(vA0, vB3, vC03);
                    vC04 = Avx512F.FusedMultiplyAdd(vA0, vB4, vC04);
                    vC05 = Avx512F.FusedMultiplyAdd(vA0, vB5, vC05);
                    vC06 = Avx512F.FusedMultiplyAdd(vA0, vB6, vC06);
                    vC07 = Avx512F.FusedMultiplyAdd(vA0, vB7, vC07);

                    Unsafe.As<double, Vector512<double>>(ref rC0) = vC00;
                    Unsafe.As<double, Vector512<double>>(ref Unsafe.Add(ref rC0, 8)) = vC01;
                    Unsafe.As<double, Vector512<double>>(ref Unsafe.Add(ref rC0, 16)) = vC02;
                    Unsafe.As<double, Vector512<double>>(ref Unsafe.Add(ref rC0, 24)) = vC03;
                    Unsafe.As<double, Vector512<double>>(ref Unsafe.Add(ref rC0, 32)) = vC04;
                    Unsafe.As<double, Vector512<double>>(ref Unsafe.Add(ref rC0, 40)) = vC05;
                    Unsafe.As<double, Vector512<double>>(ref Unsafe.Add(ref rC0, 48)) = vC06;
                    Unsafe.As<double, Vector512<double>>(ref Unsafe.Add(ref rC0, 56)) = vC07;

                    // Row 1: 8 FMAs
                    var vC10 = Unsafe.As<double, Vector512<double>>(ref rC1);
                    var vC11 = Unsafe.As<double, Vector512<double>>(ref Unsafe.Add(ref rC1, 8));
                    var vC12 = Unsafe.As<double, Vector512<double>>(ref Unsafe.Add(ref rC1, 16));
                    var vC13 = Unsafe.As<double, Vector512<double>>(ref Unsafe.Add(ref rC1, 24));
                    var vC14 = Unsafe.As<double, Vector512<double>>(ref Unsafe.Add(ref rC1, 32));
                    var vC15 = Unsafe.As<double, Vector512<double>>(ref Unsafe.Add(ref rC1, 40));
                    var vC16 = Unsafe.As<double, Vector512<double>>(ref Unsafe.Add(ref rC1, 48));
                    var vC17 = Unsafe.As<double, Vector512<double>>(ref Unsafe.Add(ref rC1, 56));

                    vC10 = Avx512F.FusedMultiplyAdd(vA1, vB0, vC10);
                    vC11 = Avx512F.FusedMultiplyAdd(vA1, vB1, vC11);
                    vC12 = Avx512F.FusedMultiplyAdd(vA1, vB2, vC12);
                    vC13 = Avx512F.FusedMultiplyAdd(vA1, vB3, vC13);
                    vC14 = Avx512F.FusedMultiplyAdd(vA1, vB4, vC14);
                    vC15 = Avx512F.FusedMultiplyAdd(vA1, vB5, vC15);
                    vC16 = Avx512F.FusedMultiplyAdd(vA1, vB6, vC16);
                    vC17 = Avx512F.FusedMultiplyAdd(vA1, vB7, vC17);

                    Unsafe.As<double, Vector512<double>>(ref rC1) = vC10;
                    Unsafe.As<double, Vector512<double>>(ref Unsafe.Add(ref rC1, 8)) = vC11;
                    Unsafe.As<double, Vector512<double>>(ref Unsafe.Add(ref rC1, 16)) = vC12;
                    Unsafe.As<double, Vector512<double>>(ref Unsafe.Add(ref rC1, 24)) = vC13;
                    Unsafe.As<double, Vector512<double>>(ref Unsafe.Add(ref rC1, 32)) = vC14;
                    Unsafe.As<double, Vector512<double>>(ref Unsafe.Add(ref rC1, 40)) = vC15;
                    Unsafe.As<double, Vector512<double>>(ref Unsafe.Add(ref rC1, 48)) = vC16;
                    Unsafe.As<double, Vector512<double>>(ref Unsafe.Add(ref rC1, 56)) = vC17;
                }
            }
        }

        // FMA version for AVX2
        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        private static void MultiplyFmaKernel_64x64(MatrixView A, MatrixView B, MatrixView C)
        {
            const int VectorSize = 4;
            const int VectorsPerRow = KernelSize / VectorSize;

            // Allocate outside the loop
            Span<Vector256<double>> vC0 = stackalloc Vector256<double>[VectorsPerRow];
            Span<Vector256<double>> vC1 = stackalloc Vector256<double>[VectorsPerRow];

            for (int i = 0; i < KernelSize; i += 2)
            {
                ref double rC0 = ref C.GetRowReference(i);
                ref double rC1 = ref C.GetRowReference(i + 1);
                // Get references to the start of accumulator ays
                ref var refC0 = ref MemoryMarshal.GetReference(vC0);
                ref var refC1 = ref MemoryMarshal.GetReference(vC1);

                // Clear/initialize for this i-iteration
                for (int j = 0; j < VectorsPerRow; ++j)
                {
                    Unsafe.Add(ref refC0, j) = Vector256<double>.Zero;
                    Unsafe.Add(ref refC1, j) = Vector256<double>.Zero;
                }
                for (int k = 0; k < KernelSize; ++k)
                {
                    var vA0 = Vector256.Create(A[i, k]);
                    var vA1 = Vector256.Create(A[i + 1, k]);
                    ref double rB = ref B.GetRowReference(k);

                    // Process all 8 vectors
                    for (int j = 0; j < VectorsPerRow; ++j)
                    {
                        var vB = Unsafe.As<double, Vector256<double>>(ref rB);
                        Unsafe.Add(ref refC0, j) = Fma.MultiplyAdd(vA0, vB, Unsafe.Add(ref refC0, j));
                        Unsafe.Add(ref refC1, j) = Fma.MultiplyAdd(vA1, vB, Unsafe.Add(ref refC1, j));
                        rB = ref Unsafe.Add(ref rB, VectorSize);
                    }
                }

                // Store results
                ref double pC0 = ref rC0;
                ref double pC1 = ref rC1;
                for (int j = 0; j < VectorsPerRow; ++j)
                {
                    Unsafe.As<double, Vector256<double>>(ref pC0) = Unsafe.Add(ref refC0, j);
                    Unsafe.As<double, Vector256<double>>(ref pC1) = Unsafe.Add(ref refC1, j);
                    pC0 = ref Unsafe.Add(ref pC0, VectorSize);
                    pC1 = ref Unsafe.Add(ref pC1, VectorSize);
                }
            }
        }

        // FMA version for AVX2 - unrolled version for testing purposes
        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        private static void MultiplyFmaKernel_64x64_unrolled(MatrixView A, MatrixView B, MatrixView C)
        {
            // 2x16 register blocking for AVX2 (2 rows, 16 vectors of 4 doubles each)
            for (int i = 0; i < KernelSize; i += 2)
            {
                ref double rC0 = ref C.GetRowReference(i);
                ref double rC1 = ref C.GetRowReference(i + 1);
                // Clear rows
                for (int j = 0; j < KernelSize; j += 4)
                {
                    Unsafe.As<double, Vector256<double>>(ref Unsafe.Add(ref rC0, j)) = Vector256<double>.Zero;
                    Unsafe.As<double, Vector256<double>>(ref Unsafe.Add(ref rC1, j)) = Vector256<double>.Zero;
                }
                for (int k = 0; k < KernelSize; ++k)
                {
                    double a0 = A[i, k];
                    double a1 = A[i + 1, k];
                    var vA0 = Vector256.Create(a0);
                    var vA1 = Vector256.Create(a1);
                    ref double rB = ref B.GetRowReference(k);

                    // Manually unrolled: process all 16 vectors (64 doubles)
                    // This creates 16 independent dependency chains
                    // Load all B vectors
                    var vB00 = Unsafe.As<double, Vector256<double>>(ref rB);
                    var vB01 = Unsafe.As<double, Vector256<double>>(ref Unsafe.Add(ref rB, 4));
                    var vB02 = Unsafe.As<double, Vector256<double>>(ref Unsafe.Add(ref rB, 8));
                    var vB03 = Unsafe.As<double, Vector256<double>>(ref Unsafe.Add(ref rB, 12));
                    var vB04 = Unsafe.As<double, Vector256<double>>(ref Unsafe.Add(ref rB, 16));
                    var vB05 = Unsafe.As<double, Vector256<double>>(ref Unsafe.Add(ref rB, 20));
                    var vB06 = Unsafe.As<double, Vector256<double>>(ref Unsafe.Add(ref rB, 24));
                    var vB07 = Unsafe.As<double, Vector256<double>>(ref Unsafe.Add(ref rB, 28));
                    var vB08 = Unsafe.As<double, Vector256<double>>(ref Unsafe.Add(ref rB, 32));
                    var vB09 = Unsafe.As<double, Vector256<double>>(ref Unsafe.Add(ref rB, 36));
                    var vB10 = Unsafe.As<double, Vector256<double>>(ref Unsafe.Add(ref rB, 40));
                    var vB11 = Unsafe.As<double, Vector256<double>>(ref Unsafe.Add(ref rB, 44));
                    var vB12 = Unsafe.As<double, Vector256<double>>(ref Unsafe.Add(ref rB, 48));
                    var vB13 = Unsafe.As<double, Vector256<double>>(ref Unsafe.Add(ref rB, 52));
                    var vB14 = Unsafe.As<double, Vector256<double>>(ref Unsafe.Add(ref rB, 56));
                    var vB15 = Unsafe.As<double, Vector256<double>>(ref Unsafe.Add(ref rB, 60));

                    // Row 0
                    var vC00 = Unsafe.As<double, Vector256<double>>(ref rC0);
                    var vC01 = Unsafe.As<double, Vector256<double>>(ref Unsafe.Add(ref rC0, 4));
                    var vC02 = Unsafe.As<double, Vector256<double>>(ref Unsafe.Add(ref rC0, 8));
                    var vC03 = Unsafe.As<double, Vector256<double>>(ref Unsafe.Add(ref rC0, 12));
                    var vC04 = Unsafe.As<double, Vector256<double>>(ref Unsafe.Add(ref rC0, 16));
                    var vC05 = Unsafe.As<double, Vector256<double>>(ref Unsafe.Add(ref rC0, 20));
                    var vC06 = Unsafe.As<double, Vector256<double>>(ref Unsafe.Add(ref rC0, 24));
                    var vC07 = Unsafe.As<double, Vector256<double>>(ref Unsafe.Add(ref rC0, 28));
                    var vC08 = Unsafe.As<double, Vector256<double>>(ref Unsafe.Add(ref rC0, 32));
                    var vC09 = Unsafe.As<double, Vector256<double>>(ref Unsafe.Add(ref rC0, 36));
                    var vC10 = Unsafe.As<double, Vector256<double>>(ref Unsafe.Add(ref rC0, 40));
                    var vC11 = Unsafe.As<double, Vector256<double>>(ref Unsafe.Add(ref rC0, 44));
                    var vC12 = Unsafe.As<double, Vector256<double>>(ref Unsafe.Add(ref rC0, 48));
                    var vC13 = Unsafe.As<double, Vector256<double>>(ref Unsafe.Add(ref rC0, 52));
                    var vC14 = Unsafe.As<double, Vector256<double>>(ref Unsafe.Add(ref rC0, 56));
                    var vC15 = Unsafe.As<double, Vector256<double>>(ref Unsafe.Add(ref rC0, 60));

                    vC00 = Fma.MultiplyAdd(vA0, vB00, vC00);
                    vC01 = Fma.MultiplyAdd(vA0, vB01, vC01);
                    vC02 = Fma.MultiplyAdd(vA0, vB02, vC02);
                    vC03 = Fma.MultiplyAdd(vA0, vB03, vC03);
                    vC04 = Fma.MultiplyAdd(vA0, vB04, vC04);
                    vC05 = Fma.MultiplyAdd(vA0, vB05, vC05);
                    vC06 = Fma.MultiplyAdd(vA0, vB06, vC06);
                    vC07 = Fma.MultiplyAdd(vA0, vB07, vC07);
                    vC08 = Fma.MultiplyAdd(vA0, vB08, vC08);
                    vC09 = Fma.MultiplyAdd(vA0, vB09, vC09);
                    vC10 = Fma.MultiplyAdd(vA0, vB10, vC10);
                    vC11 = Fma.MultiplyAdd(vA0, vB11, vC11);
                    vC12 = Fma.MultiplyAdd(vA0, vB12, vC12);
                    vC13 = Fma.MultiplyAdd(vA0, vB13, vC13);
                    vC14 = Fma.MultiplyAdd(vA0, vB14, vC14);
                    vC15 = Fma.MultiplyAdd(vA0, vB15, vC15);

                    Unsafe.As<double, Vector256<double>>(ref rC0) = vC00;
                    Unsafe.As<double, Vector256<double>>(ref Unsafe.Add(ref rC0, 4)) = vC01;
                    Unsafe.As<double, Vector256<double>>(ref Unsafe.Add(ref rC0, 8)) = vC02;
                    Unsafe.As<double, Vector256<double>>(ref Unsafe.Add(ref rC0, 12)) = vC03;
                    Unsafe.As<double, Vector256<double>>(ref Unsafe.Add(ref rC0, 16)) = vC04;
                    Unsafe.As<double, Vector256<double>>(ref Unsafe.Add(ref rC0, 20)) = vC05;
                    Unsafe.As<double, Vector256<double>>(ref Unsafe.Add(ref rC0, 24)) = vC06;
                    Unsafe.As<double, Vector256<double>>(ref Unsafe.Add(ref rC0, 28)) = vC07;
                    Unsafe.As<double, Vector256<double>>(ref Unsafe.Add(ref rC0, 32)) = vC08;
                    Unsafe.As<double, Vector256<double>>(ref Unsafe.Add(ref rC0, 36)) = vC09;
                    Unsafe.As<double, Vector256<double>>(ref Unsafe.Add(ref rC0, 40)) = vC10;
                    Unsafe.As<double, Vector256<double>>(ref Unsafe.Add(ref rC0, 44)) = vC11;
                    Unsafe.As<double, Vector256<double>>(ref Unsafe.Add(ref rC0, 48)) = vC12;
                    Unsafe.As<double, Vector256<double>>(ref Unsafe.Add(ref rC0, 52)) = vC13;
                    Unsafe.As<double, Vector256<double>>(ref Unsafe.Add(ref rC0, 56)) = vC14;
                    Unsafe.As<double, Vector256<double>>(ref Unsafe.Add(ref rC0, 60)) = vC15;

                    // Row 1
                    var vC10_1 = Unsafe.As<double, Vector256<double>>(ref rC1);
                    var vC11_1 = Unsafe.As<double, Vector256<double>>(ref Unsafe.Add(ref rC1, 4));
                    var vC12_1 = Unsafe.As<double, Vector256<double>>(ref Unsafe.Add(ref rC1, 8));
                    var vC13_1 = Unsafe.As<double, Vector256<double>>(ref Unsafe.Add(ref rC1, 12));
                    var vC14_1 = Unsafe.As<double, Vector256<double>>(ref Unsafe.Add(ref rC1, 16));
                    var vC15_1 = Unsafe.As<double, Vector256<double>>(ref Unsafe.Add(ref rC1, 20));
                    var vC16_1 = Unsafe.As<double, Vector256<double>>(ref Unsafe.Add(ref rC1, 24));
                    var vC17_1 = Unsafe.As<double, Vector256<double>>(ref Unsafe.Add(ref rC1, 28));
                    var vC18_1 = Unsafe.As<double, Vector256<double>>(ref Unsafe.Add(ref rC1, 32));
                    var vC19_1 = Unsafe.As<double, Vector256<double>>(ref Unsafe.Add(ref rC1, 36));
                    var vC1A_1 = Unsafe.As<double, Vector256<double>>(ref Unsafe.Add(ref rC1, 40));
                    var vC1B_1 = Unsafe.As<double, Vector256<double>>(ref Unsafe.Add(ref rC1, 44));
                    var vC1C_1 = Unsafe.As<double, Vector256<double>>(ref Unsafe.Add(ref rC1, 48));
                    var vC1D_1 = Unsafe.As<double, Vector256<double>>(ref Unsafe.Add(ref rC1, 52));
                    var vC1E_1 = Unsafe.As<double, Vector256<double>>(ref Unsafe.Add(ref rC1, 56));
                    var vC1F_1 = Unsafe.As<double, Vector256<double>>(ref Unsafe.Add(ref rC1, 60));

                    vC10_1 = Fma.MultiplyAdd(vA1, vB00, vC10_1);
                    vC11_1 = Fma.MultiplyAdd(vA1, vB01, vC11_1);
                    vC12_1 = Fma.MultiplyAdd(vA1, vB02, vC12_1);
                    vC13_1 = Fma.MultiplyAdd(vA1, vB03, vC13_1);
                    vC14_1 = Fma.MultiplyAdd(vA1, vB04, vC14_1);
                    vC15_1 = Fma.MultiplyAdd(vA1, vB05, vC15_1);
                    vC16_1 = Fma.MultiplyAdd(vA1, vB06, vC16_1);
                    vC17_1 = Fma.MultiplyAdd(vA1, vB07, vC17_1);
                    vC18_1 = Fma.MultiplyAdd(vA1, vB08, vC18_1);
                    vC19_1 = Fma.MultiplyAdd(vA1, vB09, vC19_1);
                    vC1A_1 = Fma.MultiplyAdd(vA1, vB10, vC1A_1);
                    vC1B_1 = Fma.MultiplyAdd(vA1, vB11, vC1B_1);
                    vC1C_1 = Fma.MultiplyAdd(vA1, vB12, vC1C_1);
                    vC1D_1 = Fma.MultiplyAdd(vA1, vB13, vC1D_1);
                    vC1E_1 = Fma.MultiplyAdd(vA1, vB14, vC1E_1);
                    vC1F_1 = Fma.MultiplyAdd(vA1, vB15, vC1F_1);

                    Unsafe.As<double, Vector256<double>>(ref rC1) = vC10_1;
                    Unsafe.As<double, Vector256<double>>(ref Unsafe.Add(ref rC1, 4)) = vC11_1;
                    Unsafe.As<double, Vector256<double>>(ref Unsafe.Add(ref rC1, 8)) = vC12_1;
                    Unsafe.As<double, Vector256<double>>(ref Unsafe.Add(ref rC1, 12)) = vC13_1;
                    Unsafe.As<double, Vector256<double>>(ref Unsafe.Add(ref rC1, 16)) = vC14_1;
                    Unsafe.As<double, Vector256<double>>(ref Unsafe.Add(ref rC1, 20)) = vC15_1;
                    Unsafe.As<double, Vector256<double>>(ref Unsafe.Add(ref rC1, 24)) = vC16_1;
                    Unsafe.As<double, Vector256<double>>(ref Unsafe.Add(ref rC1, 28)) = vC17_1;
                    Unsafe.As<double, Vector256<double>>(ref Unsafe.Add(ref rC1, 32)) = vC18_1;
                    Unsafe.As<double, Vector256<double>>(ref Unsafe.Add(ref rC1, 36)) = vC19_1;
                    Unsafe.As<double, Vector256<double>>(ref Unsafe.Add(ref rC1, 40)) = vC1A_1;
                    Unsafe.As<double, Vector256<double>>(ref Unsafe.Add(ref rC1, 44)) = vC1B_1;
                    Unsafe.As<double, Vector256<double>>(ref Unsafe.Add(ref rC1, 48)) = vC1C_1;
                    Unsafe.As<double, Vector256<double>>(ref Unsafe.Add(ref rC1, 52)) = vC1D_1;
                    Unsafe.As<double, Vector256<double>>(ref Unsafe.Add(ref rC1, 56)) = vC1E_1;
                    Unsafe.As<double, Vector256<double>>(ref Unsafe.Add(ref rC1, 60)) = vC1F_1;
                }
            }
        }
    }
}