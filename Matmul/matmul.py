import numpy as np
import time
n = 250
for i in range(1, 6):
    A = np.round(np.random.rand(n, n))
    B = np.round(np.random.rand(n, n) * 2)
    C = A @ B
    start = time.time()
    C = A @ B
    C = A @ B
    C = A @ B
    C = A @ B
    end = time.time()
    # print(C)
    print(f"n = {n}, time: {(end - start)/3*1000:.4f} ms")
    n *= 2