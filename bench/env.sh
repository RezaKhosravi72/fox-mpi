# Pleiades (Wuppertal) toolchain used for the scaling runs
module purge
module load 2023a
module load foss/2023a SciPy-bundle/2023.07
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
