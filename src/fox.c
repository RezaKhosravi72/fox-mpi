/*
 * fox.c -- distributed dense matrix multiplication C = A B with Fox's algorithm.
 *
 * p = q*q MPI ranks form a periodic q x q Cartesian grid; rank (r, c) owns the
 * nb x nb blocks A_rc, B_rc, C_rc with nb = n/q. No rank ever holds a global
 * n x n matrix. Stage s of q:
 *
 *     row r broadcasts A_{r,(r+s) mod q} along its row communicator,
 *     every rank accumulates C_rc += A_{r,(r+s)} B_{(r+s),c},
 *     B blocks are shifted one step up the column communicator.
 *
 * Two schedules:
 *     blocking  MPI_Bcast + MPI_Sendrecv_replace after the local product;
 *     overlap   the broadcast and the shift of stage s+1 are started with
 *               MPI_Ibcast / MPI_Isend / MPI_Irecv before the local product of
 *               stage s (double buffering) and progressed with MPI_Testall
 *               between row panels of the product.
 *
 * Input / output:
 *     *.txt   course text format (header "m n", one value per line); rank 0
 *             streams one block row (nb x n) at a time and sends each block
 *             with an MPI_Type_vector -- O(n^2/q) memory on rank 0;
 *     *.bin   binary (int32 m, int32 n, row-major doubles); every rank reads
 *             or writes its own block collectively with MPI-IO through an
 *             MPI_Type_create_subarray file view;
 *     -n N    no files: every rank generates its blocks from a hash of the
 *             global indices (benchmarks).
 *
 * Verification (-v, always on with -n): Freivalds' test, computed in parallel
 * on the grid: || A (B x) - C x || / || A (B x) || for a random vector x.
 *
 * Author: Reza Khosravi
 */
#define _POSIX_C_SOURCE 200809L   /* getopt under -std=c11 */
#include <mpi.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#ifdef USE_CBLAS
/* declared here so that no cblas.h is needed */
void cblas_dgemm(int order, int ta, int tb, int m, int n, int k, double alpha,
                 const double *a, int lda, const double *b, int ldb, double beta,
                 double *c, int ldc);
#define CBLAS_ROW_MAJOR 101
#define CBLAS_NO_TRANS 111
#endif

/* ------------------------------------------------------------------------ */
/* grid                                                                       */
/* ------------------------------------------------------------------------ */

typedef struct {
    MPI_Comm cart, row, col;   /* q x q grid, my row, my column            */
    int rank, p, q, r, c;      /* cart rank, size, grid edge, my coords    */
    int n, nb;                 /* global and block size                     */
} grid_t;

static int is_root(const grid_t *g) { return g->rank == 0; }

static void die(const grid_t *g, const char *msg)
{
    if (!g || g->rank == 0) fprintf(stderr, "fox: %s\n", msg);
    MPI_Abort(MPI_COMM_WORLD, 1);
}

static double *xmalloc(const grid_t *g, size_t count)
{
    double *a = malloc(count * sizeof(double));
    if (!a) die(g, "out of memory");
    return a;
}

static void grid_init(grid_t *g)
{
    int p;
    MPI_Comm_size(MPI_COMM_WORLD, &p);
    int q = (int)floor(sqrt((double)p) + 0.5);
    if (q * q != p) die(NULL, "the number of ranks must be a perfect square");

    int dims[2] = {q, q}, periods[2] = {1, 1}, coords[2];
    MPI_Cart_create(MPI_COMM_WORLD, 2, dims, periods, 1, &g->cart);
    MPI_Comm_rank(g->cart, &g->rank);
    MPI_Cart_coords(g->cart, g->rank, 2, coords);

    int keep_row[2] = {0, 1}, keep_col[2] = {1, 0};
    MPI_Cart_sub(g->cart, keep_row, &g->row);   /* rank in row = column c */
    MPI_Cart_sub(g->cart, keep_col, &g->col);   /* rank in col = row r    */

    g->p = p; g->q = q; g->r = coords[0]; g->c = coords[1];
    g->n = g->nb = 0;
}

static void grid_set_n(grid_t *g, int n)
{
    if (n <= 0) die(g, "matrix size must be positive");
    if (n % g->q) {
        char msg[128];
        snprintf(msg, sizeof msg, "n = %d is not divisible by q = %d", n, g->q);
        die(g, msg);
    }
    g->n = n; g->nb = n / g->q;
}

static int cart_rank_of(const grid_t *g, int r, int c)
{
    int coords[2] = {r, c}, rank;
    MPI_Cart_rank(g->cart, coords, &rank);
    return rank;
}

/* ------------------------------------------------------------------------ */
/* local kernel: C[i0:i1, :] += A[i0:i1, :] B   (nb x nb, row-major)          */
/* ------------------------------------------------------------------------ */

#define TJ 256
#define TK 128

static void gemm_rows(int nb, int i0, int i1, const double *restrict A,
                      const double *restrict B, double *restrict C)
{
#ifdef USE_CBLAS
    if (i1 > i0)
        cblas_dgemm(CBLAS_ROW_MAJOR, CBLAS_NO_TRANS, CBLAS_NO_TRANS, i1 - i0, nb, nb,
                    1.0, A + (size_t)i0 * nb, nb, B, nb, 1.0, C + (size_t)i0 * nb, nb);
#else
    for (int jj = 0; jj < nb; jj += TJ) {
        int j1 = jj + TJ < nb ? jj + TJ : nb;
        for (int kk = 0; kk < nb; kk += TK) {
            int k1 = kk + TK < nb ? kk + TK : nb;
            for (int i = i0; i < i1; ++i) {
                double *restrict ci = C + (size_t)i * nb;
                const double *restrict ai = A + (size_t)i * nb;
                for (int k = kk; k < k1; ++k) {
                    const double a = ai[k];
                    const double *restrict bk = B + (size_t)k * nb;
                    for (int j = jj; j < j1; ++j) ci[j] += a * bk[j];
                }
            }
        }
    }
#endif
}

/* product split into row panels; pending requests are progressed in between */
static void gemm_progress(int nb, const double *A, const double *B, double *C,
                          MPI_Request *req, int nreq, int npanel)
{
    int flag;
    for (int t = 0; t < npanel; ++t) {
        int i0 = (int)((long)nb * t / npanel), i1 = (int)((long)nb * (t + 1) / npanel);
        gemm_rows(nb, i0, i1, A, B, C);
        if (nreq) MPI_Testall(nreq, req, &flag, MPI_STATUSES_IGNORE);
    }
}

/* ------------------------------------------------------------------------ */
/* Fox's algorithm                                                            */
/* ------------------------------------------------------------------------ */

typedef struct { double total, comp, comm; } timing_t;

static void fox_blocking(const grid_t *g, const double *A, const double *B, double *C,
                         double *Abuf, double *Bw, timing_t *t)
{
    const int nb = g->nb, q = g->q;
    const size_t nn = (size_t)nb * nb;
    int up, down;
    MPI_Cart_shift(g->col, 0, -1, &down, &up);   /* send to r-1, receive from r+1 */

    memcpy(Bw, B, nn * sizeof(double));
    memset(C, 0, nn * sizeof(double));
    for (int s = 0; s < q; ++s) {
        const int root = (g->r + s) % q;
        double t0 = MPI_Wtime();
        if (g->c == root) memcpy(Abuf, A, nn * sizeof(double));
        MPI_Bcast(Abuf, (int)nn, MPI_DOUBLE, root, g->row);
        double t1 = MPI_Wtime();
        gemm_rows(nb, 0, nb, Abuf, Bw, C);
        double t2 = MPI_Wtime();
        if (s < q - 1)
            MPI_Sendrecv_replace(Bw, (int)nn, MPI_DOUBLE, up, 7, down, 7, g->col,
                                 MPI_STATUS_IGNORE);
        double t3 = MPI_Wtime();
        t->comm += (t1 - t0) + (t3 - t2);
        t->comp += t2 - t1;
    }
}

static void fox_overlap(const grid_t *g, const double *A, const double *B, double *C,
                        double *Abuf[2], double *Bw[2], int npanel, timing_t *t)
{
    const int nb = g->nb, q = g->q;
    const size_t nn = (size_t)nb * nb;
    int up, down;
    MPI_Cart_shift(g->col, 0, -1, &down, &up);

    memset(C, 0, nn * sizeof(double));
    double t0 = MPI_Wtime();
    if (g->c == g->r) memcpy(Abuf[0], A, nn * sizeof(double));
    MPI_Bcast(Abuf[0], (int)nn, MPI_DOUBLE, g->r, g->row);
    t->comm += MPI_Wtime() - t0;

    const double *Bcur = B;          /* stage 0 uses B itself; B is never written */
    int cur = 0, bw = 0;
    for (int s = 0; s < q; ++s) {
        MPI_Request req[3];
        int nreq = 0, nxt = cur ^ 1;
        if (s < q - 1) {
            const int root = (g->r + s + 1) % q;
            if (g->c == root) memcpy(Abuf[nxt], A, nn * sizeof(double));
            MPI_Ibcast(Abuf[nxt], (int)nn, MPI_DOUBLE, root, g->row, &req[nreq++]);
            MPI_Irecv(Bw[bw], (int)nn, MPI_DOUBLE, down, 7, g->col, &req[nreq++]);
            MPI_Isend((void *)Bcur, (int)nn, MPI_DOUBLE, up, 7, g->col, &req[nreq++]);
        }
        double t1 = MPI_Wtime();
        gemm_progress(nb, Abuf[cur], Bcur, C, req, nreq, npanel);
        double t2 = MPI_Wtime();
        MPI_Waitall(nreq, req, MPI_STATUSES_IGNORE);
        double t3 = MPI_Wtime();
        t->comp += t2 - t1;
        t->comm += t3 - t2;
        if (s < q - 1) { Bcur = Bw[bw]; bw ^= 1; cur = nxt; }
    }
}

/* ------------------------------------------------------------------------ */
/* data: generated, text (rank-0 streaming) or binary (MPI-IO)                */
/* ------------------------------------------------------------------------ */

static uint64_t splitmix64(uint64_t x)
{
    x += 0x9E3779B97F4A7C15ull;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
    return x ^ (x >> 31);
}

/* deterministic value in [-1, 1) for global entry (i, j) of matrix `id` */
static double hash_value(uint64_t id, uint64_t i, uint64_t j, uint64_t n)
{
    uint64_t h = splitmix64(id * 0x632BE59BD9B4E019ull ^ (i * n + j));
    return (double)(h >> 11) * 0x1.0p-52 - 1.0;
}

static void generate_block(const grid_t *g, int id, double *X)
{
    const int nb = g->nb;
    for (int i = 0; i < nb; ++i)
        for (int j = 0; j < nb; ++j)
            X[(size_t)i * nb + j] = hash_value(id, (uint64_t)g->r * nb + i,
                                               (uint64_t)g->c * nb + j, g->n);
}

static int ends_with(const char *s, const char *suffix)
{
    size_t a = strlen(s), b = strlen(suffix);
    return a >= b && strcmp(s + a - b, suffix) == 0;
}

/* matrix size from a file header (rank 0 reads, everyone gets it) */
static int read_size(const grid_t *g, const char *path)
{
    int dims[2] = {0, 0};
    if (is_root(g)) {
        FILE *f = fopen(path, ends_with(path, ".bin") ? "rb" : "r");
        if (!f) { perror(path); die(g, "cannot open input"); }
        int ok = ends_with(path, ".bin") ? fread(dims, sizeof(int), 2, f) == 2
                                         : fscanf(f, "%d %d", &dims[0], &dims[1]) == 2;
        fclose(f);
        if (!ok) die(g, "cannot read matrix header");
        if (dims[0] != dims[1]) die(g, "matrices must be square");
    }
    MPI_Bcast(dims, 2, MPI_INT, 0, g->cart);
    return dims[0];
}

/* nb x nb block inside an nb x n strip (or n x n matrix: stride n) */
static MPI_Datatype block_in_rows(const grid_t *g)
{
    MPI_Datatype t;
    MPI_Type_vector(g->nb, g->nb, g->n, MPI_DOUBLE, &t);
    MPI_Type_commit(&t);
    return t;
}

static void read_text(const grid_t *g, const char *path, double *X)
{
    const int nb = g->nb, n = g->n, q = g->q, tag = 11;
    const size_t nn = (size_t)nb * nb;
    if (!is_root(g)) {
        MPI_Recv(X, (int)nn, MPI_DOUBLE, 0, tag, g->cart, MPI_STATUS_IGNORE);
        return;
    }
    MPI_Datatype blk = block_in_rows(g);
    double *strip = xmalloc(g, (size_t)nb * n);
    FILE *f = fopen(path, "r");
    int m0, n0;
    if (!f || fscanf(f, "%d %d", &m0, &n0) != 2) die(g, "cannot read text matrix");
    for (int R = 0; R < q; ++R) {
        for (size_t k = 0; k < (size_t)nb * n; ++k)
            if (fscanf(f, "%lf", &strip[k]) != 1) die(g, "text matrix is truncated");
        for (int Cb = 0; Cb < q; ++Cb) {
            int dest = cart_rank_of(g, R, Cb);
            if (dest == 0)
                for (int i = 0; i < nb; ++i)
                    memcpy(X + (size_t)i * nb, strip + (size_t)i * n + (size_t)Cb * nb,
                           nb * sizeof(double));
            else
                MPI_Send(strip + (size_t)Cb * nb, 1, blk, dest, tag, g->cart);
        }
    }
    fclose(f);
    free(strip);
    MPI_Type_free(&blk);
}

static void write_text(const grid_t *g, const char *path, const double *X)
{
    const int nb = g->nb, n = g->n, q = g->q, tag = 12;
    const size_t nn = (size_t)nb * nb;
    if (!is_root(g)) {
        MPI_Send(X, (int)nn, MPI_DOUBLE, 0, tag, g->cart);
        return;
    }
    MPI_Datatype blk = block_in_rows(g);
    double *strip = xmalloc(g, (size_t)nb * n);
    FILE *f = fopen(path, "w");
    if (!f) { perror(path); die(g, "cannot write output"); }
    fprintf(f, "%d %d\n", n, n);
    for (int R = 0; R < q; ++R) {
        for (int Cb = 0; Cb < q; ++Cb) {
            int src = cart_rank_of(g, R, Cb);
            if (src == 0)
                for (int i = 0; i < nb; ++i)
                    memcpy(strip + (size_t)i * n + (size_t)Cb * nb, X + (size_t)i * nb,
                           nb * sizeof(double));
            else
                MPI_Recv(strip + (size_t)Cb * nb, 1, blk, src, tag, g->cart,
                         MPI_STATUS_IGNORE);
        }
        for (size_t k = 0; k < (size_t)nb * n; ++k) fprintf(f, "%.15g\n", strip[k]);
    }
    fclose(f);
    free(strip);
    MPI_Type_free(&blk);
}

/* collective MPI-IO through a subarray file view */
static void io_binary(const grid_t *g, const char *path, double *X, int write)
{
    int sizes[2] = {g->n, g->n}, sub[2] = {g->nb, g->nb};
    int starts[2] = {g->r * g->nb, g->c * g->nb};
    MPI_Datatype view;
    MPI_Type_create_subarray(2, sizes, sub, starts, MPI_ORDER_C, MPI_DOUBLE, &view);
    MPI_Type_commit(&view);

    MPI_File fh;
    int mode = write ? (MPI_MODE_CREATE | MPI_MODE_WRONLY) : MPI_MODE_RDONLY;
    if (MPI_File_open(g->cart, path, mode, MPI_INFO_NULL, &fh) != MPI_SUCCESS)
        die(g, "MPI_File_open failed");
    if (write) {
        MPI_File_set_size(fh, 0);
        int hdr[2] = {g->n, g->n};
        if (is_root(g)) MPI_File_write_at(fh, 0, hdr, 2, MPI_INT, MPI_STATUS_IGNORE);
    }
    MPI_File_set_view(fh, 2 * sizeof(int), MPI_DOUBLE, view, "native", MPI_INFO_NULL);
    int count = g->nb * g->nb;
    if (write) MPI_File_write_all(fh, X, count, MPI_DOUBLE, MPI_STATUS_IGNORE);
    else       MPI_File_read_all(fh, X, count, MPI_DOUBLE, MPI_STATUS_IGNORE);
    MPI_File_close(&fh);
    MPI_Type_free(&view);
}

static void load(const grid_t *g, const char *path, double *X)
{
    if (ends_with(path, ".bin")) io_binary(g, path, X, 0);
    else read_text(g, path, X);
}

static void store(const grid_t *g, const char *path, double *X)
{
    if (ends_with(path, ".bin")) io_binary(g, path, X, 1);
    else write_text(g, path, X);
}

/* ------------------------------------------------------------------------ */
/* Freivalds' test on the grid                                                */
/* ------------------------------------------------------------------------ */

/* y_r = sum_c M_rc x_c on every rank of row r */
static void matvec(const grid_t *g, const double *M, const double *x, double *y,
                   double *tmp)
{
    const int nb = g->nb;
    for (int i = 0; i < nb; ++i) {
        double s = 0.0;
        for (int j = 0; j < nb; ++j) s += M[(size_t)i * nb + j] * x[j];
        tmp[i] = s;
    }
    MPI_Allreduce(tmp, y, nb, MPI_DOUBLE, MPI_SUM, g->row);
}

static double freivalds(const grid_t *g, const double *A, const double *B, const double *C)
{
    const int nb = g->nb;
    double *x = xmalloc(g, nb), *y = xmalloc(g, nb), *z = xmalloc(g, nb),
           *w = xmalloc(g, nb), *tmp = xmalloc(g, nb);
    for (int j = 0; j < nb; ++j) x[j] = hash_value(99, 0, (uint64_t)g->c * nb + j, g->n);

    matvec(g, B, x, y, tmp);                       /* y_r = (B x)_r                 */
    MPI_Bcast(y, nb, MPI_DOUBLE, g->c, g->col);    /* diagonal rank (c,c) -> y_c    */
    matvec(g, A, y, z, tmp);                       /* z_r = (A B x)_r               */
    matvec(g, C, x, w, tmp);                       /* w_r = (C x)_r                 */

    double loc[2] = {0.0, 0.0}, tot[2];
    for (int i = 0; i < nb; ++i) {
        loc[0] += (z[i] - w[i]) * (z[i] - w[i]);
        loc[1] += z[i] * z[i];
    }
    /* each row block is counted q times in both sums: the ratio is unaffected */
    MPI_Allreduce(loc, tot, 2, MPI_DOUBLE, MPI_SUM, g->cart);
    free(x); free(y); free(z); free(w); free(tmp);
    return sqrt(tot[0] / tot[1]);
}

/* ------------------------------------------------------------------------ */

static void usage(void)
{
    fprintf(stderr,
        "usage: mpirun -n P ./fox [options] (A.txt|A.bin B.txt|B.bin | -n N)\n"
        "  -n N        generate random N x N matrices instead of reading files\n"
        "  -o FILE     write C (.txt: rank-0 streaming, .bin: MPI-IO)\n"
        "  -m MODE     overlap (default) or blocking\n"
        "  -r R        repeat the multiplication R times, report the fastest\n"
        "  -k K        row panels per local product in overlap mode (default 8)\n"
        "  -v          verify with Freivalds' test (always on with -n)\n"
        "  P must be a perfect square q*q and q must divide N.\n");
}

int main(int argc, char **argv)
{
    MPI_Init(&argc, &argv);
    grid_t g;
    grid_init(&g);

    int ngen = 0, reps = 1, npanel = 8, verify = 0, overlap = 1, opt;
    const char *out = NULL;
    while ((opt = getopt(argc, argv, "n:o:m:r:k:vh")) != -1) {
        switch (opt) {
        case 'n': ngen = atoi(optarg); break;
        case 'o': out = optarg; break;
        case 'm':
            if (!strcmp(optarg, "overlap")) overlap = 1;
            else if (!strcmp(optarg, "blocking")) overlap = 0;
            else { if (is_root(&g)) usage(); die(&g, "unknown mode"); }
            break;
        case 'r': reps = atoi(optarg); break;
        case 'k': npanel = atoi(optarg); break;
        case 'v': verify = 1; break;
        default: if (is_root(&g)) usage(); MPI_Finalize(); return opt == 'h' ? 0 : 1;
        }
    }
    if (reps < 1 || npanel < 1) die(&g, "-r and -k must be positive");
    if (!ngen && argc - optind != 2) { if (is_root(&g)) usage(); MPI_Finalize(); return 1; }

    if (ngen) {
        grid_set_n(&g, ngen);
        verify = 1;
    } else {
        int na = read_size(&g, argv[optind]), nbm = read_size(&g, argv[optind + 1]);
        if (na != nbm) die(&g, "A and B have different sizes");
        grid_set_n(&g, na);
    }

    const size_t nn = (size_t)g.nb * g.nb;
    double *A = xmalloc(&g, nn), *B = xmalloc(&g, nn), *C = xmalloc(&g, nn);
    double *Abuf[2] = {xmalloc(&g, nn), xmalloc(&g, nn)};
    double *Bw[2] = {xmalloc(&g, nn), xmalloc(&g, nn)};

    double t_io = MPI_Wtime();
    if (ngen) { generate_block(&g, 1, A); generate_block(&g, 2, B); }
    else { load(&g, argv[optind], A); load(&g, argv[optind + 1], B); }
    t_io = MPI_Wtime() - t_io;

    timing_t best = {1e300, 0, 0};
    for (int it = 0; it < reps; ++it) {
        timing_t t = {0, 0, 0};
        MPI_Barrier(g.cart);
        double t0 = MPI_Wtime();
        if (overlap) fox_overlap(&g, A, B, C, Abuf, Bw, npanel, &t);
        else fox_blocking(&g, A, B, C, Abuf[0], Bw[0], &t);
        t.total = MPI_Wtime() - t0;
        double loc[3] = {t.total, t.comp, t.comm}, mx[3];
        MPI_Allreduce(loc, mx, 3, MPI_DOUBLE, MPI_MAX, g.cart);
        if (mx[0] < best.total) { best.total = mx[0]; best.comp = mx[1]; best.comm = mx[2]; }
    }

    double resid = verify ? freivalds(&g, A, B, C) : -1.0;

    double t_out = MPI_Wtime();
    if (out) store(&g, out, C);
    t_out = MPI_Wtime() - t_out;

    if (is_root(&g)) {
        double flops = 2.0 * (double)g.n * g.n * g.n;
        printf("n=%d p=%d q=%d nb=%d mode=%s kernel=%s time=%.6f gflops=%.3f "
               "comp=%.6f comm=%.6f io_in=%.3f io_out=%.3f resid=%.3e\n",
               g.n, g.p, g.q, g.nb, overlap ? "overlap" : "blocking",
#ifdef USE_CBLAS
               "blas",
#else
               "tiled",
#endif
               best.total, flops / best.total * 1e-9, best.comp, best.comm, t_io, t_out,
               resid);
        if (verify && !(resid < 1e-12)) fprintf(stderr, "fox: VERIFICATION FAILED\n");
    }
    int failed = verify && !(resid < 1e-12);

    free(A); free(B); free(C);
    free(Abuf[0]); free(Abuf[1]); free(Bw[0]); free(Bw[1]);
    MPI_Comm_free(&g.row); MPI_Comm_free(&g.col); MPI_Comm_free(&g.cart);
    MPI_Finalize();
    return failed;
}
