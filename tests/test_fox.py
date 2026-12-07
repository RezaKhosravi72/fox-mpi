"""Correctness suite for fox: every result is compared with NumPy's A @ B.

Run from the repository root:  python3 tests/test_fox.py
MPIRUN can name the launcher (default "mpirun"); for Open MPI on a laptop use
MPIRUN="mpirun --oversubscribe".
"""
import os
import shlex
import subprocess
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "tools"))
import matrix_io  # noqa: E402

MPIRUN = shlex.split(os.environ.get("MPIRUN", "mpirun"))
FOX = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "fox"))
passed = failed = 0


def run(p, args, cwd):
    return subprocess.run(MPIRUN + ["-n", str(p), FOX] + args, cwd=cwd,
                          capture_output=True, text=True)


def check(name, ok, detail=""):
    global passed, failed
    passed += ok
    failed += not ok
    print(f"  [{'pass' if ok else 'FAIL'}] {name} {detail}")


def field(out, key):
    return float(out.split(f"{key}=")[1].split()[0])


rng = np.random.default_rng(1)
ROOT = os.path.dirname(FOX)
with tempfile.TemporaryDirectory(dir=ROOT) as d:   # shared file system, visible to every node
    n = 72                      # divisible by q = 1, 2, 3, 4, 6
    A, B = rng.standard_normal((n, n)), rng.standard_normal((n, n))
    ref = A @ B
    for ext in ("txt", "bin"):
        matrix_io.write(f"{d}/A.{ext}", A)
        matrix_io.write(f"{d}/B.{ext}", B)

    print("products against NumPy (n = 72)")
    for p in (1, 4, 9, 16):
        for mode in ("blocking", "overlap"):
            for ext in ("txt", "bin"):
                r = run(p, ["-m", mode, "-v", "-o", f"C.{ext}", f"A.{ext}", f"B.{ext}"], d)
                if r.returncode:
                    check(f"p={p:2d} {mode:8s} {ext}", False, r.stderr.strip())
                    continue
                err = np.abs(matrix_io.read(f"{d}/C.{ext}") - ref).max()
                res = field(r.stdout, "resid")
                check(f"p={p:2d} {mode:8s} {ext}", err < 1e-12 and res < 1e-14,
                      f"max|C-AB| = {err:.1e}, Freivalds {res:.1e}")

    print("structured matrices")
    I = np.eye(n)
    P = np.eye(n)[rng.permutation(n)]
    for label, X, Y in (("A I = A", A, I), ("I B = B", I, B), ("A P (permutation)", A, P)):
        matrix_io.write(f"{d}/X.bin", X)
        matrix_io.write(f"{d}/Y.bin", Y)
        r = run(4, ["-o", "Z.bin", "X.bin", "Y.bin"], d)
        ok = r.returncode == 0 and np.array_equal(matrix_io.read(f"{d}/Z.bin"), X @ Y)
        check(label, ok, "(bit-exact)")

    print("generated matrices (Freivalds' test only)")
    for p, nn in ((1, 384), (4, 384), (9, 384), (16, 384)):
        r = run(p, ["-n", str(nn), "-m", "overlap"], d)
        ok = r.returncode == 0 and field(r.stdout, "resid") < 1e-14
        check(f"p={p:2d} n={nn}", ok, f"Freivalds {field(r.stdout, 'resid'):.1e}" if ok else r.stderr.strip())
    r1 = run(1, ["-n", "384", "-o", "G1.bin"], d)
    r9 = run(9, ["-n", "384", "-o", "G9.bin", "-m", "blocking"], d)
    same = np.array_equal(matrix_io.read(f"{d}/G1.bin"), matrix_io.read(f"{d}/G9.bin"))
    check("p=9 result identical to p=1", r1.returncode == 0 and r9.returncode == 0 and np.allclose(
        matrix_io.read(f"{d}/G1.bin"), matrix_io.read(f"{d}/G9.bin"), rtol=0, atol=1e-12),
        "(bit-exact)" if same else "(within 1e-12)")

    print("input errors are refused")
    check("p = 2 (not a square)", run(2, ["-n", "64"], d).returncode != 0)
    check("n = 70 with q = 4", run(16, ["-n", "70"], d).returncode != 0)

print(f"\n{passed} passed, {failed} failed")
sys.exit(1 if failed else 0)
