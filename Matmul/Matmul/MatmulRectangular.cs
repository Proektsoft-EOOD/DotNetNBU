using System.Numerics;
using System.Runtime.InteropServices;

namespace Matmul
{
    public static class MatmulRectangular
    {
        public static double[,] MultiplyNaive(double[,] A, double[,] B)
        {
            var rowsA = A.GetLength(0);
            var colsA = A.GetLength(1);
            var rowsB = B.GetLength(0);
            var colsB = B.GetLength(1);
            if (colsA != rowsB)
                throw new ArgumentException("Dimensions does not match.");

            var C = new double[rowsA, colsB];
            for (int i = 0; i < rowsA; ++i)
                for (int j = 0; j < colsB; ++j)
                {
                    var sum = 0d;
                    for (int k = 0; k < colsA; ++k)
                        sum += A[i, k] * B[k, j];

                    C[i, j] = sum;
                }

            return C;
        }

        public static double[,] MultiplySwapped(double[,] A, double[,] B)
        {
            var rowsA = A.GetLength(0);
            var colsA = A.GetLength(1);
            var rowsB = B.GetLength(0);
            var colsB = B.GetLength(1);
            if (colsA != rowsB)
                throw new ArgumentException("Dimensions does not match.");

            var C = new double[rowsA, colsB];
            for (int i = 0; i < rowsA; ++i)
                for (int k = 0; k < colsA; ++k)
                {
                    var a_ik = A[i, k];
                    for (int j = 0; j < colsB; ++j)
                        C[i, j] += a_ik * B[k, j];
                }

            return C;
        }

        public static double[,] MultiplyTransposed(double[,] A, double[,] B)
        {
            var rowsA = A.GetLength(0);
            var colsA = A.GetLength(1);
            var rowsB = B.GetLength(0);
            var colsB = B.GetLength(1);
            if (colsA != rowsB)
                throw new ArgumentException("Dimensions does not match.");

            var BT = Transpose(B, rowsB, colsB);
            var C = new double[rowsA, colsB];
            for (int i = 0; i < rowsA; ++i)
                for (int j = 0; j < colsB; ++j)
                {
                    var sum = 0d;
                    for (int k = 0; k < colsA; ++k)
                        sum += A[i, k] * BT[j, k];

                    C[i, j] = sum;
                }

            return C;
        }

        private static double[,] Transpose(double[,] A, int rows, int cols)
        {
            var AT = new double[cols, rows];
            for (int i = 0; i < rows; ++i)
                for (int j = 0; j < cols; ++j)
                    AT[j, i] = A[i, j];

            return AT;
        }

        public static double[,] MultiplyParallel(double[,] A, double[,] B)
        {
            var rowsA = A.GetLength(0);
            var colsA = A.GetLength(1);
            var colsB = B.GetLength(1);
            var C = new double[rowsA, colsB];
            Parallel.For(0, rowsA, i =>
            {
                for (int k = 0; k < colsA; ++k)
                {
                    var A_ik = A[i, k];
                    for (int j = 0; j < colsB; ++j)
                        C[i, j] += A_ik * B[k, j];
                }
            });
            return C;
        }

        public static double[,] MultiplySimd(double[,] A, double[,] B)
        {
            var rowsA = A.GetLength(0);
            var colsA = A.GetLength(1);
            var colsB = B.GetLength(1);
            var C = new double[rowsA, colsB];
            var vecSize = Vector<double>.Count;
            for (int i = 0; i<rowsA; ++i)
            {
                Span<double> sC = MemoryMarshal.CreateSpan(ref C[i, 0], colsB);
                Span<Vector<double>> vC = MemoryMarshal.Cast<double, Vector<double>>(sC);
                for (int k = 0; k < colsA; ++k)
                {
                    var A_ik = A[i, k];
                    var vA = new Vector<double>(A_ik);
                    ReadOnlySpan<double> sB = MemoryMarshal.CreateReadOnlySpan(ref B[k, 0], colsB);
                    ReadOnlySpan<Vector<double>> vB = MemoryMarshal.Cast<double, Vector<double>>(sB);
                    var vecLength = vB.Length;
                    for (int jVec = 0; jVec < vecLength; ++jVec)
                        vC[jVec] += vB[jVec] * vA;

                    for (int j = vecLength * vecSize; j < colsB; ++j)
                        sC[j] += A_ik * sB[j];
                }
            }
            return C;
        }
    }
}