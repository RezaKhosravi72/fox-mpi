#!/bin/bash
# Strong and weak scaling of fox on up to 256 cores (AMD EPYC 7452 nodes, 64 cores each).
#   sbatch bench/pleiades.slurm          (from the repository root)
#SBATCH --job-name=fox-scaling
#SBATCH --partition=normal
#SBATCH --ntasks=256
#SBATCH --mem-per-cpu=3G
#SBATCH --time=00:40:00
#SBATCH --output=bench/results/slurm_%j.log

source bench/env.sh                # foss/2023a: GCC 12.3, OpenMPI 4.1.5, OpenBLAS
mpicc -O3 -march=native -std=c11 -DUSE_CBLAS -o fox_blas src/fox.c -lm -lopenblas
mkdir -p bench/results
make clean >/dev/null; make ARCH=-march=native >/dev/null
MPIRUN="mpirun" python3 tests/test_fox.py > bench/results/tests.txt 2>&1
RUN="mpirun --bind-to core --map-by core"
{ lscpu | grep "Model name"; echo "nodes: $SLURM_JOB_NODELIST ($SLURM_JOB_NUM_NODES)"; mpirun --version | head -1; gcc --version | head -1; } > bench/results/machine.txt

# strong scaling: one fixed problem, n = 12288 (divisible by every q)
for q in 1 2 3 4 6 8 12 16; do
  p=$((q*q)); reps=3; [ $p -eq 1 ] && reps=1
  for mode in blocking overlap; do
    $RUN -n $p ./fox_blas -n 12288 -m $mode -r $reps >> bench/results/strong_n12288.txt
  done
done

# weak scaling: a 2048 x 2048 block per rank, n = 2048 q (up to 32768)
for q in 1 2 3 4 6 8 12 16; do
  p=$((q*q))
  for mode in blocking overlap; do
    $RUN -n $p ./fox_blas -n $((2048*q)) -m $mode -r 3 >> bench/results/weak_nb2048.txt
  done
done
