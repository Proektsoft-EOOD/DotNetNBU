using System.Buffers;
using System.Runtime.InteropServices;

namespace Matmul
{
    public static class MatmulOpenBlas
    {
        private static readonly ArrayPool<double> ArrayPool = ArrayPool<double>.Create();
        private const string BlasDll = "libopenblas.dll";
        private enum CblasLayout { RowMajor = 101, ColMajor = 102 }
        private enum CblasTranspose { NoTrans = 111, Trans = 112, ConjTrans = 113 }

        [DllImportAttribute(BlasDll, CallingConvention = CallingConvention.Cdecl)]
        private static extern void cblas_dgemm(
            CblasLayout layout,
            CblasTranspose transA,
            CblasTranspose transB,
            int m, int n, int k,
            double alpha,
            double[] a, int lda,
            double[] b, int ldb,
            double beta,
            double[] c, int ldc);

        public static double[][] Multiply(double[][] A, double[][] B)
        {
            var m = A.Length;
            var k = A[0].Length;
            var n = B[0].Length;

            var flatA = Flatten(A, m, k);
            var flatB = Flatten(B, k, n);
            var flatC = ArrayPool.Rent(m * n);

            cblas_dgemm(
                CblasLayout.RowMajor,
                CblasTranspose.NoTrans,
                CblasTranspose.NoTrans,
                m, n, k,
                1.0,
                flatA, k,
                flatB, n,
                0.0,
                flatC, n);

            var C = Unflatten(flatC, m, n);
            ArrayPool.Return(flatA);
            ArrayPool.Return(flatB);
            ArrayPool.Return(flatC);
            return C;
        }

        private static double[] Flatten(double[][] jagged, int rows, int cols)
        {
            var flat = ArrayPool.Rent(rows * cols);
            for (int i = 0; i < rows; i++)
                Array.Copy(jagged[i], 0, flat, i * cols, cols);

            return flat;
        }

        private static double[][] Unflatten(double[] flat, int rows, int cols)
        {
            var jagged = new double[rows][];
            for (int i = 0; i < rows; i++)
            {
                jagged[i] = new double[cols];
                Array.Copy(flat, i * cols, jagged[i], 0, cols);
            }
            return jagged;
        }
    }
}