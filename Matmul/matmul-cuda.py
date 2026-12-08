import cupy as cp
import time
n = 250
for i in range(1, 6):
    A = cp.round(cp.random.rand(n, n))
    B = cp.round(cp.random.rand(n, n) * 2)
    C = cp.dot(A, B)
    cp.cuda.Device(0).synchronize()  # Optional pre-timing
    start = time.perf_counter()
    C = cp.dot(A, B)
    C = cp.dot(A, B)
    C = cp.dot(A, B)
    C = cp.dot(A, B)
    cp.cuda.Device(0).synchronize()  # Wait for GPU before stopping the timer
    end = time.perf_counter()
    # print(C)
    print(f"n = {n}, time: {(end - start)/4*1000:.4f} ms")
    n *= 2
