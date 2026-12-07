"""Read and write matrices in the two formats used by fox.

text  (.txt): first line "m n", then one value per line, row-major
binary (.bin): int32 m, int32 n, then m*n float64, row-major
"""
import sys
import numpy as np


def write(path, M):
    M = np.asarray(M, dtype=np.float64)
    m, n = M.shape
    if str(path).endswith(".bin"):
        with open(path, "wb") as f:
            np.array([m, n], dtype=np.int32).tofile(f)
            M.tofile(f)
    else:
        with open(path, "w") as f:
            f.write(f"{m} {n}\n")
            np.savetxt(f, M.reshape(-1), fmt="%.17g")


def read(path):
    if str(path).endswith(".bin"):
        with open(path, "rb") as f:
            m, n = np.fromfile(f, dtype=np.int32, count=2)
            return np.fromfile(f, dtype=np.float64, count=m * n).reshape(m, n)
    with open(path) as f:
        m, n = map(int, f.readline().split())
        return np.loadtxt(f, dtype=np.float64).reshape(m, n)


if __name__ == "__main__":
    # convert: python tools/matrix_io.py in.txt out.bin
    write(sys.argv[2], read(sys.argv[1]))
