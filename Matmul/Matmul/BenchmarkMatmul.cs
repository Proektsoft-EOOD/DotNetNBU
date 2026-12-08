using BenchmarkDotNet.Attributes;
using MathNet.Numerics.LinearAlgebra;
using MathNet.Numerics.Providers.LinearAlgebra;
using System.Diagnostics;
namespace Matmul
{
    [SimpleJob()]
    public class BenchmarkMatmul
    {
        double[,] A, B;
        double[][] AA, BB;
        Matrix<double> a, b;
       
        [Params(250, 500, 1000, 2000, 4000)]
        public int N;

        [GlobalSetup]
        public void Setup()
        {
            A = new double[N, N];
            B = new double[N, N];
            AA = new double[N][];
            BB = new double[N][];
            var rand = new Random(42);
            for (int i = 0; i < N; ++i)
            {
                AA[i] = new double[N];
                BB[i] = new double[N];
                for (int j = 0; j < N; ++j)
                {
                    A[i, j] = 0.2 * rand.NextDouble();
                    B[i, j] = 2 * rand.NextDouble();
                    AA[i][j] = 0.2 * rand.NextDouble();
                    BB[i][j] = 2 * rand.NextDouble();
                }
            }
            a = Matrix<double>.Build.Random(N, N);
            b = Matrix<double>.Build.Random(N, N);
        }

        /*
        [Benchmark]
        public double[,] Naive() => MatmulRectangular.MultiplyNaive(A, B);

        [Benchmark]
        public double[,] Swapped() => MatmulRectangular.MultiplySwapped(A, B);

        [Benchmark]
        public double[,] Transposed() => MatmulRectangular.MultiplyTransposed(A, B);

        [Benchmark]
        public double[,] Parallel() => MatmulRectangular.MultiplyParallel(A, B);

        [Benchmark]
        public double[,] Simd() => MatmulRectangular.MultiplySimd(A, B);

        [Benchmark]
        public double[][] ParallelSimdJagged() => MatmulJagged.MultiplyParallelSimd(AA, BB);
		
		[Benchmark]
		public double[][] ParallelSimdTransposed() => MatmulJagged.MuliplyTransposedParallelSimd(AA, BB);
        
        [Benchmark]
		public double[,] Winograd() => MatmulWinograd.Multiply(A, B);

		[Benchmark]
		public double[,] ParallelSimdWinograd() => MatmulParallelSimdWinograd.Multiply(A, B);
        
        [Benchmark]
        public double[][] ParallelSimdWinogradJagged()
        {
            MatmulParallelSimdWinogradJagged.IsUnrolled = false;
            return MatmulParallelSimdWinogradJagged.Multiply(AA, BB);
        }

        [Benchmark]
        public double[][] ParallelSimdWinogradJaggedUnrolled()
        {
            MatmulParallelSimdWinogradJagged.IsUnrolled = true;
            return MatmulParallelSimdWinogradJagged.Multiply(AA, BB);
        }
        
        [Benchmark]
        public Matrix<double> MathDotNet()
        {
            LinearAlgebraControl.UseManaged();
            return a * b;
        }

        */
        [Benchmark]
        public double[][] Blocked() => MatmulBlocked.Multiply(AA, BB);

        [Benchmark]
        public Matrix<double> MathDotNetMKL()
        {
            LinearAlgebraControl.UseNativeMKL();
            return a * b;
        }

        [Benchmark]
        public double[][] OpenBlas() => MatmulOpenBlas.Multiply(AA, BB);

        public void SimpleBenchmark()
        {
            Stopwatch stopwatch;

			for (int k = 0; k < 7; ++k)
            {
                Console.Write("Enter matrix size N = ");
                N = Console.ReadLine() is string line && int.TryParse(line, out var n) ? n : 0;
                if (N <= 0) break;
				Setup();
                stopwatch = Stopwatch.StartNew();
                //Naive();
                //Report($"Naive (3 nested loops):   ");
                //Swapped();
                //Report($"Swapped (cache friendly): ");
                //Transposed();
                //Report($"Transposed              : ");
                //Parallel();
                //Report($"Parallel:                 ");
                //Simd();                           
                //Report($"SIMD only:                ");
                //ParallelSimdJagged();             
                //Report($"Parallel SIMD Jg Swapped: ");
                //ParallelSimdTransposed();
                //Report($"Parallel SIMD Transposed: ");
                //ParallelSimdWinograd();
                //Report($"Parallel SIMD Winograd:   ");
                //ParallelSimdWinogradJaggedUnrolled();
                //Report($"Parallel SIMD Winograd Jg:");
                //MathDotNet();
                //Report($"MathDotNet:               ");
                Blocked();
                Report($"Blocked C# implementation:");
                OpenBlas();
                Report($"OpenBlas:                 ");
                MathDotNetMKL();
                Report($"MathDotNet MKL:           ");
                stopwatch.Stop();
            }

            void Report(string prompt)
            {
                stopwatch.Stop();
                Console.WriteLine($"{prompt} {stopwatch.ElapsedMilliseconds} ms");
                stopwatch.Restart();
            }
        }
    }
}