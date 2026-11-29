using System.Numerics;
using System.Runtime.InteropServices;

namespace Matmul
{
    public static class MatmulJagged
    {
        public static double[][] MultiplyParallelSimd(double[][] A, double[][] B)
        {
            var rowsA = A.Length;
            var colsA = A[0].Length;
            var colsB = B[0].Length;
            var C = new double[rowsA][];
            var vecSize = Vector<double>.Count;
            for (int i = 0; i < rowsA; ++i)
                C[i] = new double[colsB];

            Parallel.For(0, rowsA, i =>
            {
                Span<double> sC = C[i];
                Span<Vector<double>> vC = MemoryMarshal.Cast<double, Vector<double>>(sC);
                Span<double> sA = A[i];
                for (int k = 0; k < colsA; ++k)
                {
                    var A_ik = sA[k];
                    var vA = new Vector<double>(A_ik);
                    ReadOnlySpan<double> sB = B[k];
                    ReadOnlySpan<Vector<double>> vB = MemoryMarshal.Cast<double, Vector<double>>(sB);
                    var vecLength = vB.Length;
                    for (int jVec = 0; jVec < vecLength; ++jVec)
                        vC[jVec] += vB[jVec] * vA;

                    for (int j = vecLength * vecSize; j < colsB; ++j)
                        sC[j] += A_ik * sB[j];
                }
            });
            return C;
        }

        public static double[][] MuliplyTransposedParallelSimd(double[][] A, double[][] B)
        {
            var rowsA = A.Length;
            var colsA = A[0].Length;
            var colsB = B[0].Length;
            var C = new double[rowsA][];
            var vecSize = Vector<double>.Count;
            for (int i = 0; i < rowsA; ++i)
                C[i] = new double[colsB];

            // Transpose B
            var B_T = new double[colsB][];
            for (int j = 0; j < colsB; ++j)
            {
                var B_Tj = new double[colsA];
                for (int k = 0; k < colsA; ++k)
                    B_Tj[k] = B[k][j];

                B_T[j] = B_Tj;
            }

            Parallel.For(0, rowsA, i =>
            {
                Span<double> sC = C[i];
                Span<Vector<double>> vC = MemoryMarshal.Cast<double, Vector<double>>(sC);
                Span<double> sA = A[i];
                ReadOnlySpan<Vector<double>> vA = MemoryMarshal.Cast<double, Vector<double>>(sA);
                for (int j= 0; j < colsB; ++j)
                {
                    var sum = 0.0;
                    Span<double> sB = B_T[j];
                    ReadOnlySpan<Vector<double>> vB = MemoryMarshal.Cast<double, Vector<double>>(sB);
                    var vecLength = vB.Length;
                    for (int kVec = 0; kVec < vecLength; ++kVec)
                        sum += Vector.Dot(vA[kVec], vB[kVec]);

                    for (int k = vecLength * vecSize; k < colsA; ++k)
                        sum += sA[k] * sB[k];

                    sC[j] = sum;
                }
            });
            return C;
        }
    }
}