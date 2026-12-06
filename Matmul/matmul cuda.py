import cupy as cp
a = cp.random.rand(1000, 1000)
b = cp.random.rand(1000, 1000)
cp.cuda.Device(0).synchronize()  # Optional pre-timing
import time
start = time.time()
c = cp.dot(a, b)
cp.cuda.Device(0).synchronize()  # Wait for GPU
print("Time:", time.time() - start)
