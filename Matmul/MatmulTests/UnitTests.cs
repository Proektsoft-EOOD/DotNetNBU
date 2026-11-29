using MathNet.Numerics.LinearAlgebra;
using Matmul;

namespace MatmulTests
{
    public class UnitTests
    {
        private const double tol = 1e-11;
        private const int N = 500;    
        private static Matrix<double> a = Matrix<double>.Build.Random(N, N);
        private static Matrix<double> b = Matrix<double>.Build.Random(N, N);
        private static Matrix<double> c = a * b;

        [Fact]
        public void TestNaive()
        {
            var A = CreateRectangular(a);
            var B = CreateRectangular(b);
            var C = MatmulRectangular.MultiplyNaive(A, B);
            var result = CompareRectangular(C, c);
            Assert.True(result);
        }

        [Fact]
        public void TestSwapped()
        {
            var A = CreateRectangular(a);
            var B = CreateRectangular(b);
            var C = MatmulRectangular.MultiplySwapped(A, B);
            var result = CompareRectangular(C, c);
            Assert.True(result);
        }

        [Fact]
        public void TestTransposed()
        {
            var A = CreateRectangular(a);
            var B = CreateRectangular(b);
            var C = MatmulRectangular.MultiplyTransposed(A, B);
            var result = CompareRectangular(C, c);
            Assert.True(result);
        }

        [Fact]
        public void TestParallel()
        {
            var A = CreateRectangular(a);
            var B = CreateRectangular(b);
            var C = MatmulRectangular.MultiplyParallel(A, B);
            var result = CompareRectangular(C, c);
            Assert.True(result);
        }

        [Fact]
        public void TestSimd()
        {
            var A = CreateRectangular(a);
            var B = CreateRectangular(b);
            var C = MatmulRectangular.MultiplySimd(A, B);
            var result = CompareRectangular(C, c);
            Assert.True(result);
        }

        [Fact]
        public void TestParallelSimdJagged()
        {
            var A = CreateJagged(a);
            var B = CreateJagged(b);
            var C = MatmulJagged.MultiplyParallelSimd(A, B);
            var result = CompareJagged(C, c);
            Assert.True(result);
        }

        [Fact]
        public void TestTransposedParallelSimd()
        {
            var A = CreateJagged(a);
            var B = CreateJagged(b);
            var C = MatmulJagged.MuliplyTransposedParallelSimd(A, B);
            var result = CompareJagged(C, c);
            Assert.True(result);
        }

        [Fact]
        public void TestWinograd()
        {
            var A = CreateRectangular(a);
            var B = CreateRectangular(b);
            var C = MatmulWinograd.Multiply(A, B);
            var result = CompareRectangular(C, c);
            Assert.True(result);
        }

        [Fact]
        public void TestParallelSimdWinograd()
        {
            var A = CreateRectangular(a);
            var B = CreateRectangular(b);
            var C = MatmulParallelSimdWinograd.Multiply(A, B);
            var result = CompareRectangular(C, c);
            Assert.True(result);
        }

        [Fact]
        public void TestParallelSimdWinogradJagged()
        {
            var A = CreateJagged(a);
            var B = CreateJagged(b);
            MatmulParallelSimdWinogradJagged.IsUnrolled = false;
            var C = MatmulParallelSimdWinogradJagged.Multiply(A, B);
            var result = CompareJagged(C, c);
            Assert.True(result);
        }

        [Fact]
        public void TestParallelSimdWinogradJaggedUnrolled()
        {
            var A = CreateJagged(a);
            var B = CreateJagged(b);
            MatmulParallelSimdWinogradJagged.IsUnrolled = true;
            var C = MatmulParallelSimdWinogradJagged.Multiply(A, B);
            var result = CompareJagged(C, c);
            Assert.True(result);
        }

        [Fact]
        public void TestOpenBlas()
        {
            var A = CreateJagged(a);
            var B = CreateJagged(b);
            var C = MatmulOpenBlas.Multiply(A, B);
            var result = CompareJagged(C, c);
            Assert.True(result);
        }

        [Fact]
        public void TestBlocked()
        {
            var A = CreateJagged(a);
            var B = CreateJagged(b);
            var C = MatmulBlocked.Multiply(A, B);
            var result = CompareJagged(C, c);
            Assert.True(result);
        }

        // Sizes that are not multiples of the kernel tile, over the small, the serial
        // blocked and the parallel paths, with one and several blocks of k
        [Theory]
        [InlineData(1, 1, 1)]
        [InlineData(7, 13, 9)]
        [InlineData(37, 300, 45)]
        [InlineData(200, 100, 333)]
        [InlineData(1001, 517, 263)]
        [InlineData(3, 1000, 1000)]
        public void TestBlockedRectangular(int m, int k, int n)
        {
            var am = Matrix<double>.Build.Random(m, k);
            var bm = Matrix<double>.Build.Random(k, n);
            var C = MatmulBlocked.Multiply(CreateJagged(am), CreateJagged(bm));
            Assert.Equal(m, C.Length);
            Assert.True(CompareJagged(C, am * bm));
        }

        private static double[,] CreateRectangular(Matrix<double> a)
        {
            double[,] A = new double[a.RowCount, a.ColumnCount];
            for (int i = 0; i < a.RowCount; i++)
                for (int j = 0; j < a.ColumnCount; j++)
                    A[i, j] = a[i, j];

            return A;
        }

        private static double[][] CreateJagged(Matrix<double> a)
        {
            double[][] A = new double[a.RowCount][];
            for (int i = 0; i < a.RowCount; i++)
                A[i] = a.Row(i).AsArray();

            return A;
        }

        private static bool CompareRectangular(double [,] a, Matrix<double> b)
        {
            for (int i = 0; i < b.RowCount; i++)
                for (int j = 0; j < b.ColumnCount; j++)
                {
                    var a_ij = a[i, j];
                    var b_ij = b[i, j];
                    if (Math.Abs(a_ij - b_ij) > tol)
                        return false;
                }

            return true;
        }

        private static bool CompareJagged(double[][] a, Matrix<double> b)
        {
            for (int i = 0; i < b.RowCount; i++)
            {
                var a_i = a[i];
                for (int j = 0; j < b.ColumnCount; j++)
                {
                    var a_ij = a_i[j];
                    var b_ij = b[i, j];
                    if (Math.Abs(a_ij - b_ij) > tol)
                        return false;
                }
            }
            return true;
        }
    }
}
