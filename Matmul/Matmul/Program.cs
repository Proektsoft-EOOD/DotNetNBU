// See https://aka.ms/new-console-template for more informat
using BenchmarkDotNet.Running;
using BenchmarkDotNet.Configs;
namespace Matmul
{
    public static class Program
    {
        public static void Main(string[] args)
        {
            new BenchmarkMatmul().SimpleBenchmark();
            // BenchmarkRunner.Run<BenchmarkMatmul>();
            //BenchmarkSwitcher.FromAssembly(typeof(Program).Assembly).Run(args, new DebugInProcessConfig());
        }
    }
}
