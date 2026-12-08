import cupy as cp
import numpy as np
from cupyx.profiler import benchmark

dtype = cp.float64   # try cp.float32 too

n = 250
for _ in range(5):
    A = cp.random.rand(n, n).astype(dtype)
    B = cp.random.rand(n, n).astype(dtype)
    r = benchmark(cp.matmul, (A, B), n_repeat=20, n_warmup=3)
    t = np.median(r.gpu_times)          # seconds, measured with CUDA events
    print(f"n = {n:5d}: {t*1e3:9.3f} ms  {2*n**3/t/1e9:9.1f} GFLOP/s")
    n *= 2