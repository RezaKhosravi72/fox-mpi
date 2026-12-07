"""Visual correctness demo: C = A B restores a scrambled picture.

A is a 2048 x 2048 picture whose columns were shuffled, B is the permutation
matrix that undoes the shuffle. fox multiplies them on 16 ranks with MPI-IO
and the result C must be the original picture, bit for bit.
"""
import os
import subprocess
import sys

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "tools"))
import matrix_io  # noqa: E402

n = 2048
y, x = np.mgrid[-1.25:1.25:n * 1j, -2.1:0.9:n * 1j]
c = x + 1j * y
z = np.zeros_like(c)
it = np.zeros(c.shape)
alive = np.ones(c.shape, bool)
for k in range(200):
    z[alive] = z[alive] ** 2 + c[alive]
    esc = alive & (np.abs(z) > 4)
    it[esc] = k + 1 - np.log2(np.log(np.abs(z[esc])))
    alive &= ~esc
picture = np.where(alive, 0.0, np.sqrt(it / it.max()))

perm = np.random.default_rng(7).permutation(n)
A = picture[:, perm]                 # scrambled columns
B = np.zeros((n, n))
B[np.arange(n), perm] = 1.0          # (A B)[:, perm[k]] = A[:, k] = picture[:, perm[k]]

d = os.path.join(ROOT, "data", "demo")
os.makedirs(d, exist_ok=True)
matrix_io.write(f"{d}/A.bin", A)
matrix_io.write(f"{d}/B.bin", B)
mpirun = os.environ.get("MPIRUN", "mpirun").split()
out = subprocess.run(mpirun + ["-n", "16", os.path.join(ROOT, "fox"), "-v", "-o", "C.bin",
                               "A.bin", "B.bin"], cwd=d, capture_output=True, text=True, check=True)
print(out.stdout.strip())
C = matrix_io.read(f"{d}/C.bin")
print("C equals the picture bit for bit:", np.array_equal(C, picture))
np.savez_compressed(f"{ROOT}/data/demo.npz", A=A[::4, ::4], B_perm=np.argsort(perm),
                    C=C[::4, ::4], exact=np.array_equal(C, picture), log=out.stdout)
for f in ("A.bin", "B.bin", "C.bin"):
    os.remove(f"{d}/{f}")
os.rmdir(d)
