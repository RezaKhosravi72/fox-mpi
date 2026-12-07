# fox-mpi: Fox's algorithm for distributed matrix multiplication

![C11](https://img.shields.io/badge/C-11-blue) ![MPI](https://img.shields.io/badge/MPI-3-orange) ![MPI-IO](https://img.shields.io/badge/MPI--IO-collective-9cf) ![TFLOPs](https://img.shields.io/badge/peak-5.9%20TFLOP%2Fs-red) ![cores](https://img.shields.io/badge/scaled%20to-256%20cores-blueviolet) ![tests](https://img.shields.io/badge/tests-26%20passing-brightgreen)

A from-scratch C/MPI implementation of **Fox's algorithm** (broadcast–multiply–roll) for dense matrix multiplication **C = A B** on a q × q process grid. It overlaps communication with computation through non-blocking collectives, moves data with MPI derived datatypes and collective MPI-IO, and verifies every product in parallel.

<p align="center"><img src="figures/fox_stages.png" width="860"></p>

📄 **Technical report:** [`report/report.pdf`](report/report.pdf)

## Highlights

- **5.9 TFLOP/s on 256 cores.** A 12288 × 12288 product drops from 89 s on one core to **0.63 s on 256 cores: 142× faster**.
- **6.5 TFLOP/s sustained at n = 32768** in weak scaling (a 2048 × 2048 block per rank, 1 → 256 ranks).
- **Communication hidden behind computation.** The overlapped schedule (`MPI_Ibcast` + `MPI_Isend`/`MPI_Irecv` into double buffers) cuts the time spent waiting for messages by **up to 43 %**.
- **No rank ever holds a full matrix.** Blocks travel as MPI derived datatypes; binary files are read and written by all ranks at once with collective MPI-IO.
- **Every product verified in parallel.** A distributed Freivalds test gives residuals ≤ 7 × 10⁻¹⁵ in all 32 benchmark runs; 26 tests compare against NumPy on 1–16 ranks, bit-exact for identity and permutation products.
- **Compact:** one 530-line C file, OpenMPI / MPICH, optional OpenBLAS kernel.

Measured on the Pleiades cluster (Wuppertal): AMD EPYC 7452 nodes, Open MPI 4.1.5, GCC 12.3, OpenBLAS; 256 ranks across 13 nodes.

## Results

<p align="center"><img src="figures/scaling.png" width="900"><br><em>Strong scaling to 142× on 256 cores, weak scaling to 6.5 TFLOP/s at n = 32768, and the communication wait removed by the overlapped schedule. Raw data: bench/results/.</em></p>

<p align="center"><img src="figures/demo_unscramble.png" width="860"><br><em>Correctness made visible: a 2048 × 2048 picture with shuffled columns, multiplied by a permutation matrix on 16 ranks with MPI-IO, comes back bit for bit.</em></p>

## The MPI toolbox in this code

| MPI feature | Used for |
|---|---|
| `MPI_Cart_create`, `MPI_Cart_sub`, `MPI_Cart_shift` | periodic q × q process grid with row and column communicators |
| `MPI_Ibcast`, `MPI_Isend` / `MPI_Irecv`, `MPI_Testall` | overlapped schedule: stage s + 1 is in flight while stage s computes |
| `MPI_Bcast`, `MPI_Sendrecv_replace` | classic blocking schedule |
| `MPI_Type_vector` | sending an n̄ × n̄ block straight out of a block row, no packing |
| `MPI_Type_create_subarray` + `MPI_File_set_view` + `MPI_File_read_all` / `write_all` | every rank reads and writes only its own block of a binary matrix file |
| `MPI_Allreduce`, `MPI_Bcast` on sub-communicators | parallel Freivalds verification on the grid |

## How it works

The n × n matrices are cut into q × q blocks of size n̄ = n/q; rank (r, c) owns A<sub>rc</sub>, B<sub>rc</sub> and C<sub>rc</sub>, and no rank ever holds a full matrix. In stage s = 0, …, q − 1, with k = (r + s) mod q,

1. rank (r, k) broadcasts A<sub>rk</sub> along row r,
2. every rank adds C<sub>rc</sub> += A<sub>rk</sub> B<sub>kc</sub>,
3. the B blocks roll one step up their column.

After q stages, C<sub>rc</sub> = Σ<sub>k</sub> A<sub>rk</sub> B<sub>kc</sub>. In the **overlap** schedule the broadcast and the roll of stage s + 1 are started with non-blocking calls into double buffers before the product of stage s, and the product is split into row panels with `MPI_Testall` between them, so the messages progress while the cores compute.

Every run checks itself with **Freivalds' test** on the grid: for a random vector x it compares A(Bx) with Cx using only distributed matrix–vector products, in O(n²) work instead of O(n³).

## Build and run

```bash
make                        # own cache-tiled kernel
make BLAS=1                 # local products with OpenBLAS dgemm
make test                   # 26 checks against NumPy (1, 4, 9 and 16 ranks)

mpirun -n 16 ./fox -n 8192              # generated matrices, timing + verification
mpirun -n 16 ./fox A.txt B.txt -o C.txt # text files (rank 0 streams block rows)
mpirun -n 64 ./fox A.bin B.bin -o C.bin # binary files (collective MPI-IO)
```

Options: `-m overlap|blocking` (schedule), `-r R` (repeat, report the fastest), `-k K` (row panels per product), `-v` (verify). The number of ranks must be a perfect square q² and q must divide n. `tools/matrix_io.py` reads, writes and converts both file formats.

Each run prints one line:

```
n=12288 p=256 q=16 nb=768 mode=overlap kernel=blas time=0.625236 gflops=5935.125 comp=0.592359 comm=0.210950 io_in=0.006 io_out=0.000 resid=1.712e-15
```

## Reproduce

```bash
sbatch bench/pleiades.slurm            # strong + weak scaling, up to 256 cores
python analysis/demo_image.py          # picture demo (16 ranks)
python analysis/make_figures.py        # all figures
```

## Layout

```
src/fox.c              grid, Fox schedules, kernels, I/O, verification (one file)
tests/test_fox.py      correctness suite
tools/matrix_io.py     text / binary matrix files
bench/                 Slurm script and raw results of the scaling runs
analysis/              demo and figure scripts
figures/, report/      figures and the technical report
```

## Author

Reza Khosravi
