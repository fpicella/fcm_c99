// Point squirmers in a slab: C99 port of slab.py (driver) on top of fcm.c (pointsq.py + noslip.py).
// Usage:  fcm_slab <input file> [key=value ...]   (key = value lines, see examples/*.in and README.md;
//         command-line key=value pairs override the file, e.g. threads=16)
// mode = run         the slab simulation (writes params.json, run.npz, state.npz like slab.py)
// mode = velocities  one solver call on a given configuration (tests): reads config, writes output
#define _POSIX_C_SOURCE 200809L    /* mkdir, stat, truncate */
#include <errno.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <unistd.h>
#include "fcm.h"
#include "fcm_par.h"
#include "npz.h"
#include "rng.h"
#include "util.h"

static char* xstrdup(const char* s) {
    size_t n = strlen(s) + 1;
    char* d = (char*)xmalloc(n);
    memcpy(d, s, n);
    return d;
}

// dir + "/" + name, malloc'd
static char* path_join(const char* dir, const char* name) {
    size_t a = strlen(dir), b = strlen(name);
    char* p = (char*)xmalloc(a + b + 2);
    memcpy(p, dir, a); p[a] = '/'; memcpy(p + a + 1, name, b + 1);
    return p;
}

// ---------------------------------------------------------------- input file
typedef struct {
    char* key;
    char* val;
    int used;
} KeyVal;

typedef struct {
    KeyVal* kv;
    int n, cap;
} Input;

static int input_index(const Input* in, const char* k) {
    for (int i = 0; i < in->n; i++) if (!strcmp(in->kv[i].key, k)) return i;
    return -1;
}

// set (or replace) key k
static void input_set(Input* in, const char* k, const char* v) {
    int i = input_index(in, k);
    if (i >= 0) { free(in->kv[i].val); in->kv[i].val = xstrdup(v); return; }
    if (in->n == in->cap) { in->cap = in->cap ? 2 * in->cap : 32; in->kv = (KeyVal*)xrealloc(in->kv, sizeof(KeyVal) * (size_t)in->cap); }
    in->kv[in->n].key = xstrdup(k); in->kv[in->n].val = xstrdup(v); in->kv[in->n].used = 0;
    in->n++;
}

static char* trim(char* s) {
    while (*s == ' ' || *s == '\t' || *s == '\r') s++;
    size_t l = strlen(s);
    while (l > 0 && (s[l - 1] == ' ' || s[l - 1] == '\t' || s[l - 1] == '\r')) s[--l] = 0;
    return s;
}

// one line without its '\n' into *buf (grown as needed); 0 at the end of the file
static int read_line(FILE* f, char** buf, size_t* cap) {
    size_t l = 0;
    int ch;
    if (!*buf) { *cap = 256; *buf = (char*)xmalloc(*cap); }
    while ((ch = fgetc(f)) != EOF && ch != '\n') {
        if (l + 1 >= *cap) { *cap *= 2; *buf = (char*)xrealloc(*buf, *cap); }
        (*buf)[l++] = (char)ch;
    }
    (*buf)[l] = 0;
    return !(ch == EOF && l == 0);
}

static void input_read(Input* in, const char* fn) {
    FILE* f = fopen(fn, "r");
    if (!f) fcm_error("cannot open input file %s", fn);
    char* line = NULL;
    size_t cap = 0;
    while (read_line(f, &line, &cap)) {
        char* c = strchr(line, '#'); if (c) *c = 0;
        char* e = strchr(line, '='); if (!e) continue;
        *e = 0;
        char* k = trim(line);
        char* v = trim(e + 1);
        if (*k) input_set(in, k, v);
    }
    free(line);
    fclose(f);
}

static const char* input_get(Input* in, const char* k) {
    int i = input_index(in, k);
    if (i < 0) return NULL;
    in->kv[i].used = 1;
    return in->kv[i].val;
}
static const char* input_str(Input* in, const char* k, const char* d) { const char* v = input_get(in, k); return v ? v : d; }
static double input_num(Input* in, const char* k, double d) {
    const char* v = input_get(in, k);
    if (!v) return d;
    char* e;
    errno = 0;
    double x = strtod(v, &e);
    if (e == v) fcm_error("input: %s = '%s' is not a number", k, v);
    if (errno == ERANGE) fcm_error("input: %s = '%s' is out of range", k, v);
    return x;
}
static long input_int(Input* in, const char* k, long d) {
    const char* v = input_get(in, k);
    if (!v) return d;
    char* e;
    errno = 0;
    long x = strtol(v, &e, 10);
    if (e == v) fcm_error("input: %s = '%s' is not an integer", k, v);
    if (errno == ERANGE) fcm_error("input: %s = '%s' is out of range", k, v);
    return x;
}
static int input_flag(Input* in, const char* k, int d) {
    const char* v = input_get(in, k);
    if (!v) return d;
    return !strcmp(v, "1") || !strcmp(v, "true") || !strcmp(v, "True") || !strcmp(v, "yes");
}
static int cmp_str(const void* a, const void* b) { return strcmp(*(const char* const*)a, *(const char* const*)b); }
static void input_warn_unused(const Input* in) {      // in key order
    const char** keys = (const char**)xmalloc(sizeof(char*) * (size_t)in->n);
    int m = 0;
    for (int i = 0; i < in->n; i++) if (!in->kv[i].used) keys[m++] = in->kv[i].key;
    qsort(keys, (size_t)m, sizeof(char*), cmp_str);
    for (int i = 0; i < m; i++) fprintf(stderr, "warning: unknown input key '%s' ignored\n", keys[i]);
    free(keys);
}
static void input_free(Input* in) {
    for (int i = 0; i < in->n; i++) { free(in->kv[i].key); free(in->kv[i].val); }
    free(in->kv);
}

static void mkdirs(const char* p) {
    size_t n = strlen(p), l = 0;
    char* cur = (char*)xmalloc(n + 2);
    if (n && p[0] == '/') cur[l++] = '/';
    const char* s = p;
    while (*s) {
        while (*s == '/') s++;
        const char* e = s;
        while (*e && *e != '/') e++;
        if (e > s) {
            memcpy(cur + l, s, (size_t)(e - s)); l += (size_t)(e - s);
            cur[l++] = '/'; cur[l] = 0;
            mkdir(cur, 0755);
        }
        s = e;
    }
    free(cur);
}
static int exists(const char* p) { struct stat st; return stat(p, &st) == 0; }

// ---------------------------------------------------------------- union-find and cell lists
static int dsu_find(int* p, int x) { while (p[x] != x) { p[x] = p[p[x]]; x = p[x]; } return x; }
static void dsu_pair(void* ctx, int i, int j) {
    int* p = (int*)ctx;
    int a = dsu_find(p, i), b = dsu_find(p, j);
    if (a != b) p[imax(a, b)] = imin(a, b);
}

typedef void (*PairFn)(void* ctx, int i, int j);

// all pairs (i < j) with distance <= rc; periodic in x (period Lx) and y (period Ly), open in z. pts: n x 3, x in [0, Lx], y in [0, Ly]
static void pairs_within(const double* pts, int n, double Lx, double Ly, double rc, PairFn fn, void* ctx) {
    if (n < 2) return;
    double zmin = 1e300, zmax = -1e300;
    for (int i = 0; i < n; i++) { zmin = dmin(zmin, pts[3 * i + 2]); zmax = dmax(zmax, pts[3 * i + 2]); }
    int nc = imax(1, (int)floor(Lx / rc)), ncy = imax(1, (int)floor(Ly / rc));
    int nzc = imax(1, (int)floor((zmax - zmin) / rc));
    double cw = Lx / nc, cwy = Ly / ncy, czw = (zmax - zmin) / nzc;
#define CX(x) imin(imax((int)floor((x) / cw), 0), nc - 1)
#define CY(y) imin(imax((int)floor((y) / cwy), 0), ncy - 1)
#define CZ(z) imin(imax(czw > 0 ? (int)floor(((z) - zmin) / czw) : 0, 0), nzc - 1)
    size_t ncell = (size_t)nc * ncy * nzc;
    int* head = (int*)xmalloc(sizeof(int) * ncell);
    int* next = (int*)xmalloc(sizeof(int) * (size_t)n);
    for (size_t c = 0; c < ncell; c++) head[c] = -1;
    for (int i = 0; i < n; i++) {
        size_t c = ((size_t)CX(pts[3 * i]) * ncy + CY(pts[3 * i + 1])) * nzc + CZ(pts[3 * i + 2]);
        next[i] = head[c]; head[c] = i;
    }
    double rc2 = rc * rc;
    for (int i = 0; i < n; i++) {
        int ci = CX(pts[3 * i]), cj = CY(pts[3 * i + 1]), ck = CZ(pts[3 * i + 2]);
        size_t seen[27];
        int nseen = 0;
        for (int a = -1; a <= 1; a++) for (int b = -1; b <= 1; b++) for (int c = -1; c <= 1; c++) {
            int kk = ck + c; if (kk < 0 || kk >= nzc) continue;
            size_t cell = ((size_t)((ci + a + nc) % nc) * ncy + (cj + b + ncy) % ncy) * nzc + kk;
            int dup = 0;
            for (int s = 0; s < nseen; s++) if (seen[s] == cell) { dup = 1; break; }
            if (dup) continue;
            seen[nseen++] = cell;
            for (int j = head[cell]; j >= 0; j = next[j]) {
                if (j <= i) continue;
                double dx = pts[3 * i] - pts[3 * j], dy = pts[3 * i + 1] - pts[3 * j + 1], dz = pts[3 * i + 2] - pts[3 * j + 2];
                dx -= Lx * nearbyint(dx / Lx); dy -= Ly * nearbyint(dy / Ly);
                if (dx * dx + dy * dy + dz * dz <= rc2) fn(ctx, i, j);
            }
        }
    }
#undef CX
#undef CY
#undef CZ
    free(head); free(next);
}

// ---------------------------------------------------------------- velocities mode (tests)
typedef struct {
    double* X; double *F, *T, *S, *q;
    int n;
} Config;

static void read_config(Config* c, const char* cfg) {
    Npz z;
    npz_read(&z, cfg);
    const NpyArray* X = npz_get(&z, "X");
    c->n = X->ndim ? (int)X->shape[0] : 0;
    const size_t n = (size_t)c->n;
    const char* names[5] = {"X", "F", "T", "S", "q"};
    const size_t sizes[5] = {3 * n, 3 * n, 3 * n, 9 * n, 3 * n};
    for (int k = 0; k < 5; k++)
        if (npy_size(npz_get(&z, names[k])) != sizes[k]) fcm_error("%s: %s must have %zu values (%zu cells)", cfg, names[k], sizes[k], n);
    c->X = npy_to_double(X);
    c->F = npy_to_double(npz_get(&z, "F")); c->T = npy_to_double(npz_get(&z, "T"));
    c->S = npy_to_double(npz_get(&z, "S")); c->q = npy_to_double(npz_get(&z, "q"));
    npz_free(&z);
}
static void free_config(Config* c) { free(c->X); free(c->F); free(c->T); free(c->S); free(c->q); }

// zsym: the config holds the real cells only; images are implied (FCMSlab)
static int velocities_slab(const double L[3], double sigma, double h, int P, int noslip, int measure, const char* cfg,
                           const char* outp, int dump, int k0fix, int fftgood, int top) {
    SlabSolver solver;
    slab_solver_init(&solver, L, sigma, h, P, noslip, measure, fftgood);
    solver.k0fix = k0fix; solver.noslip_top = top;
    Config c;
    read_config(&c, cfg);
    int n = c.n;
    double* U = (double*)xmalloc(sizeof(double) * 3 * (size_t)n);
    double* W = (double*)xmalloc(sizeof(double) * 3 * (size_t)n);
    slab_solver_raw(&solver, n, c.X, c.F, c.T, c.S, c.q, U, W);
    int64_t ns[3] = {solver.Ns[0], solver.Ns[1], solver.Ns[2]}, P64 = solver.P;
    size_t sh[2] = {(size_t)n, 3}, s3[1] = {3};
    NpzItem items[10];
    int ni = 0;
    items[ni].name = "U"; items[ni++].a = npy_f8(2, sh, U);
    items[ni].name = "W"; items[ni++].a = npy_f8(2, sh, W);
    items[ni].name = "self_t"; items[ni++].a = npy_f8(0, NULL, &solver.self_t);
    items[ni].name = "self_r"; items[ni++].a = npy_f8(0, NULL, &solver.self_r);
    items[ni].name = "self_d"; items[ni++].a = npy_f8(0, NULL, &solver.self_d);
    items[ni].name = "Lv"; items[ni++].a = npy_f8(1, s3, solver.Lv);
    items[ni].name = "h"; items[ni++].a = npy_f8(0, NULL, &solver.h);
    items[ni].name = "P"; items[ni++].a = npy_i8(0, NULL, &P64);
    items[ni].name = "Ns"; items[ni++].a = npy_i8(1, s3, ns);
    double* gr = NULL;
#ifndef FCM_USE_MPI
    size_t sg[4] = {3, (size_t)ns[0], (size_t)ns[1], (size_t)ns[2] / 2 + 1};
    if (dump) { gr = fcm_slab_grid_copy(&solver); items[ni].name = "u"; items[ni++].a = npy_f8(4, sg, gr); }
#else
    (void)dump;
#endif
    if (solver.rank == 0) npz_write(outp, items, ni, 0);
    if (solver.rank == 0) printf("velocities (half domain): n = %d, grid %d x %d x %d -> %s\n", n, solver.Ns[0], solver.Ns[1], solver.Ns[2], outp);
    free(gr); free(U); free(W);
    free_config(&c);
    slab_solver_free(&solver);
    return 0;
}

static int mode_velocities(Input* in) {
    double sigma = input_num(in, "sigma", 1.0 / sqrt(M_PI));
    double h = input_num(in, "h", -1);
    int P = (int)input_int(in, "P", -1);
    double L[3];
    L[0] = input_num(in, "Lx", 20);
    L[1] = input_num(in, "Ly", input_num(in, "Lx", 20));
    L[2] = input_num(in, "Lz", input_num(in, "Lx", 20));
    int noslip = input_flag(in, "noslip", 0);
    int measure = strcmp(input_str(in, "plan", "estimate"), "estimate") != 0;
    const char* cfg = input_str(in, "config", "config.npz");
    const char* outp = input_str(in, "output", "velocities.npz");
    int dump = input_flag(in, "dump_grid", 0), k0fix = input_flag(in, "k0fix", 0), zsym = input_flag(in, "zsym", 0);
    int fftgood = input_flag(in, "fft_grid", 0);
    int top = input_flag(in, "noslip_top", 0);
    input_warn_unused(in);
    if (top && !(zsym && noslip)) fcm_error("noslip_top = 1 needs noslip = 1 and zsym = 1");
    if (zsym) return velocities_slab(L, sigma, h, P, noslip, measure, cfg, outp, dump, k0fix, fftgood, top);
    FCM solver;
    fcm_init(&solver, L, sigma, h, P, noslip, measure, 0);
    solver.k0fix = k0fix;
    Config c;
    read_config(&c, cfg);
    int n = c.n;
    double* U = (double*)xmalloc(sizeof(double) * 3 * (size_t)n);
    double* W = (double*)xmalloc(sizeof(double) * 3 * (size_t)n);
    fcm_raw(&solver, n, c.X, c.F, c.T, c.S, c.q, U, W);
    int64_t ns[3] = {solver.Ns[0], solver.Ns[1], solver.Ns[2]}, P64 = solver.P;
    size_t sh[2] = {(size_t)n, 3}, s3[1] = {3};
    size_t sg[4] = {3, (size_t)ns[0], (size_t)ns[1], (size_t)ns[2]};
    NpzItem items[10];
    int ni = 0;
    items[ni].name = "U"; items[ni++].a = npy_f8(2, sh, U);
    items[ni].name = "W"; items[ni++].a = npy_f8(2, sh, W);
    items[ni].name = "self_t"; items[ni++].a = npy_f8(0, NULL, &solver.self_t);
    items[ni].name = "self_r"; items[ni++].a = npy_f8(0, NULL, &solver.self_r);
    items[ni].name = "self_d"; items[ni++].a = npy_f8(0, NULL, &solver.self_d);
    items[ni].name = "Lv"; items[ni++].a = npy_f8(1, s3, solver.Lv);
    items[ni].name = "h"; items[ni++].a = npy_f8(0, NULL, &solver.h);
    items[ni].name = "P"; items[ni++].a = npy_i8(0, NULL, &P64);
    items[ni].name = "Ns"; items[ni++].a = npy_i8(1, s3, ns);
    double* gr = NULL;
    if (dump) { gr = fcm_grid_copy(&solver); items[ni].name = "u"; items[ni++].a = npy_f8(4, sg, gr); }
    npz_write(outp, items, ni, 0);
    printf("velocities: n = %d, grid %d x %d x %d, h = %.6f, P = %d, self_t = %.15g -> %s\n", n, ns[0] ? solver.Ns[0] : 0,
           solver.Ns[1], solver.Ns[2], solver.h, solver.P, solver.self_t, outp);
    free(gr); free(U); free(W);
    free_config(&c);
    fcm_free(&solver);
    return 0;
}

// ---------------------------------------------------------------- slab run (slab.py)
#define LOGW 19                      // log row: t, colvar, lam_dom, <U_z>, <e_z>, clusters, spacing, max cluster, B1, spec[10]
#define NPROF 15                     // vertical profile bins

typedef struct {
    // parameters (slab.py names and defaults)
    double Lx_in, Ly_in, H_in, phi, vs, beta, B, Dr, T, dt;
    double slow, t0, t1, sigma_mf;
    double a_eff;                    // hydrodynamic envelope radius (Gaussian width a_eff/sqrt(pi), grid h = width); steric radius stays 1
    int lock, passive, nohydro, resume, noslip, k0fix, noslip_top;
    long every, seed, split;
    const char *out, *init, *cell;   // cell: 'x y z ex ey ez', a single cell (overrides phi)
    long init_frame;
    // planar dynamics: 0 = 3D; 1 = vertical plane y = Ly/2 (motion in x-z, rotation about y);
    // 2 = horizontal plane z = z_plane (motion in x-y, rotation about z). The flow stays three-dimensional.
    int planar;
    double z_plane;
    long ncells;
    // state
    FCM* solver;                     // zsym = 0: doubled domain with explicit images (as slab.py)
    SlabSolver* hsolver;             // zsym = 1: half domain, cosine/sine transform in z (MPI + OpenMP if built with MPI)
    int zsym, fftgood;
    int rank;
    double self_t, self_r, self_d;
    double Lx, Ly, H, rs_, Wt, B1_0; // Ly: period in y (Ly_in, default Lx: square box)
    int N;
    double *X, *e, *Up, *Wp;
    int have_prev;                   // Up, Wp hold the previous step (AB2)
    Mt64 rng;
    Gauss gauss;
    double* log;                     // nlog rows of LOGW
    size_t nlog, caplog;
    int64_t* profs;                  // nprof rows of NPROF
    size_t nprof, capprof;
    size_t nsnap;                    // snapshots in out/snaps.npy (appended, one frame per diagnostic)
    double snaps_npz_mb;             // snapshots are also copied into run.npz while they total less than this
    long ckpt_every;                 // steps between checkpoints (state.npz); 0 = at every snapshot
    char *snaps_path, *run_path, *state_path;
    double tm_steric, tm_solver, tm_diag, tm_save, tm_sp, tm_fft, tm_wall, tm_int;
    // work arrays of vel()
    double *F, *Tq, *Xa, *ea, *Fa, *Ta, *Sa, *qa, *Ua, *Wa;
} Slab;

static double B1_at(const Slab* s, double t) {
    if (s->slow == 1.0 || t <= s->t0) return s->B1_0;
    double f = s->t1 <= s->t0 ? 1.0 : dmin(1.0, (t - s->t0) / (s->t1 - s->t0));
    return s->B1_0 * (1 - f * (1 - s->slow));
}

static double* log_push(Slab* s) {
    if (s->nlog == s->caplog) { s->caplog = s->caplog ? 2 * s->caplog : 64; s->log = (double*)xrealloc(s->log, sizeof(double) * LOGW * s->caplog); }
    return s->log + LOGW * s->nlog++;
}
static int64_t* prof_push(Slab* s) {
    if (s->nprof == s->capprof) { s->capprof = s->capprof ? 2 * s->capprof : 64; s->profs = (int64_t*)xrealloc(s->profs, sizeof(int64_t) * NPROF * s->capprof); }
    return s->profs + NPROF * s->nprof++;
}

typedef struct {
    const double* X;
    double Lx, Ly, rs;
    double* F;
} StericCtx;

static void steric_pair(void* ctx, int i, int j) {
    StericCtx* c = (StericCtx*)ctx;
    const double* X = c->X;
    double d[3];
    d[0] = X[3 * i] - X[3 * j]; d[1] = X[3 * i + 1] - X[3 * j + 1]; d[2] = X[3 * i + 2] - X[3 * j + 2];
    d[0] -= c->Lx * nearbyint(d[0] / c->Lx); d[1] -= c->Ly * nearbyint(d[1] / c->Ly);
    double r = sqrt(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]);
    double mag = 6 * M_PI * 3.0 * exp(-(dmax(r, 1.9 * c->rs) - 2.0 * c->rs) / (0.1 * c->rs)) / r;
    for (int k = 0; k < 3; k++) { c->F[3 * i + k] += mag * d[k]; c->F[3 * j + k] -= mag * d[k]; }
}

static void steric(const Slab* s, double* F) {
    const int N = s->N;
    const double* X = s->X;
    for (size_t m = 0; m < 3 * (size_t)N; m++) F[m] = 0.0;
    double* pts = (double*)xmalloc(sizeof(double) * 3 * (size_t)N);
    for (int i = 0; i < N; i++) { pts[3 * i] = pymod(X[3 * i], s->Lx); pts[3 * i + 1] = pymod(X[3 * i + 1], s->Ly); pts[3 * i + 2] = X[3 * i + 2]; }
    StericCtx c;
    c.X = X; c.Lx = s->Lx; c.Ly = s->Ly; c.rs = s->rs_; c.F = F;
    pairs_within(pts, N, s->Lx, s->Ly, 2.6 * s->rs_, steric_pair, &c);
    free(pts);
    for (int i = 0; i < N; i++) {
        double z = X[3 * i + 2];
        double g0 = fabs(z - 0.0), g1 = fabs(z - s->H);
        if (g0 < 1.3) F[3 * i + 2] += 1.0 * 6 * M_PI * 3.0 * exp(-(dmax(g0, 0.95) - 1.0) / 0.1);
        if (g1 < 1.3) F[3 * i + 2] += -1.0 * 6 * M_PI * 3.0 * exp(-(dmax(g1, 0.95) - 1.0) / 0.1);
    }
}

// planar dynamics: keep the translation in the plane and the rotation about its normal
static void project_planar(const Slab* s, double* U, double* Om) {
    int nrm = s->planar == 1 ? 1 : 2;              // normal of the plane: y (xz) or z (xy)
    for (int i = 0; i < s->N; i++) {
        U[3 * i + nrm] = 0;
        for (int c = 0; c < 3; c++) if (c != nrm) Om[3 * i + c] = 0;
    }
}

static void vel(Slab* s, double t, double* U, double* Om) {
    const int N = s->N;
    const double* e = s->e;
    double B1 = B1_at(s, t), B2 = s->beta * B1;
    double ts = fcm_wtime();
    double* F = s->F;
    steric(s, F);
    for (int i = 0; i < N; i++) F[3 * i + 2] += -s->Wt;
    s->tm_steric += fcm_wtime() - ts;
    double* Tq = s->Tq;
    for (size_t m = 0; m < 3 * (size_t)N; m++) Tq[m] = 0.0;
    if (!(s->lock || s->B <= 0))
        for (int i = 0; i < N; i++) {   // 8 pi / (2B) e x z
            double c = 8 * M_PI / (2 * s->B);
            Tq[3 * i] = c * e[3 * i + 1]; Tq[3 * i + 1] = -c * e[3 * i]; Tq[3 * i + 2] = 0.0;
        }
    for (size_t m = 0; m < 3 * (size_t)N; m++) { U[m] = 0.0; Om[m] = 0.0; }
    if (s->nohydro) {
        for (size_t m = 0; m < 3 * (size_t)N; m++) { U[m] = F[m] / (6 * M_PI) + (2 * B1 / 3) * e[m]; Om[m] = Tq[m] / (8 * M_PI); }
        return;
    }
    const double R[3] = {1.0, 1.0, -1.0};
    double w = 1.0 / s->split;
    double *Fa = s->Fa, *Ta = s->Ta, *Sa = s->Sa, *qa = s->qa, *Ua = s->Ua, *Wa = s->Wa;
    if (s->zsym) {     // real cells only, images implied by the half-domain solver
        size_t M = (size_t)N;
        for (size_t p = 0; p < M; p++)
            for (int i = 0; i < 3; i++) {
                Fa[3 * p + i] = F[3 * p + i] * w; Ta[3 * p + i] = Tq[3 * p + i] * w;
                qa[3 * p + i] = (B1 / 3.0) * w * e[3 * p + i];
                for (int j = 0; j < 3; j++)
                    Sa[9 * p + 3 * i + j] = 4 * M_PI * B2 * w * (e[3 * p + i] * e[3 * p + j] - (i == j ? 1.0 / 3 : 0.0));
            }
        double t_s = fcm_wtime();
        slab_solver_raw(s->hsolver, N, s->X, Fa, Ta, Sa, qa, Ua, Wa);
        s->tm_solver += fcm_wtime() - t_s;
        s->tm_sp += s->hsolver->t_spread; s->tm_fft += s->hsolver->t_fft; s->tm_wall += s->hsolver->t_wall; s->tm_int += s->hsolver->t_interp;
        for (size_t m = 0; m < 3 * M; m++) {
            U[m] = Ua[m] - s->self_t * w * F[m] + F[m] / (6 * M_PI) + (2 * B1 / 3) * e[m] - s->self_d * qa[m];
            Om[m] = Wa[m] - s->self_r * w * Tq[m] + Tq[m] / (8 * M_PI);
        }
        return;
    }
    size_t M = 2 * (size_t)N;
    double *Xa = s->Xa, *ea = s->ea;
    const double* X = s->X;
    for (int i = 0; i < N; i++)
        for (int c = 0; c < 3; c++) {
            Xa[3 * i + c] = X[3 * i + c]; Xa[3 * (N + i) + c] = X[3 * i + c] * R[c];
            ea[3 * i + c] = e[3 * i + c]; ea[3 * (N + i) + c] = e[3 * i + c] * R[c];
            Fa[3 * i + c] = F[3 * i + c] * w; Fa[3 * (N + i) + c] = F[3 * i + c] * R[c] * w;
            Ta[3 * i + c] = Tq[3 * i + c] * w; Ta[3 * (N + i) + c] = -Tq[3 * i + c] * R[c] * w;
        }
    for (size_t p = 0; p < M; p++)
        for (int i = 0; i < 3; i++) {
            qa[3 * p + i] = (B1 / 3.0) * w * ea[3 * p + i];
            for (int j = 0; j < 3; j++)
                Sa[9 * p + 3 * i + j] = 4 * M_PI * B2 * w * (ea[3 * p + i] * ea[3 * p + j] - (i == j ? 1.0 / 3 : 0.0));
        }
    double t_s = fcm_wtime();
    fcm_raw(s->solver, (int)M, Xa, Fa, Ta, Sa, qa, Ua, Wa);
    s->tm_solver += fcm_wtime() - t_s;
    s->tm_sp += s->solver->t_spread; s->tm_fft += s->solver->t_fft; s->tm_wall += s->solver->t_wall; s->tm_int += s->solver->t_interp;
    for (int i = 0; i < N; i++)
        for (int c = 0; c < 3; c++) {
            size_t m = 3 * (size_t)i + c;
            U[m] = Ua[m] - s->solver->self_t * w * F[m] + F[m] / (6 * M_PI) + (2 * B1 / 3) * e[m] - s->solver->self_d * qa[m];
            Om[m] = Wa[m] - s->solver->self_r * w * Tq[m] + Tq[m] / (8 * M_PI);
        }
}

static double complex cpolar1(double t) { return cos(t) + sin(t) * I; }

// diagnostics(): column variance, dominant wavelength, spectrum, profile, clusters (slab.py)
static void diagnostics(const Slab* s, double* var, double* lam, double* spec, int64_t* prof, int* ncl, double* dnn,
                        int* mcl) {
    enum { nc = 32 };
    const int N = s->N;
    const double Lx = s->Lx, Ly = s->Ly, H = s->H;
    const double* X = s->X;
    double col[nc * nc];
    for (int k = 0; k < nc * nc; k++) col[k] = 0.0;
    for (int i = 0; i < N; i++) {
        int ix = ((int)floor(pymod(X[3 * i], Lx) / (Lx / nc)) % nc + nc) % nc;
        int iy = ((int)floor(pymod(X[3 * i + 1], Ly) / (Ly / nc)) % nc + nc) % nc;
        col[ix * nc + iy] += 1;
    }
    double m = (double)N / (nc * nc);
    double mean = 0; for (int k = 0; k < nc * nc; k++) mean += col[k]; mean /= nc * nc;
    double vv = 0; for (int k = 0; k < nc * nc; k++) vv += (col[k] - mean) * (col[k] - mean); vv /= nc * nc;
    *var = vv / m;
    // |fft2(col - m)|^2 binned by round(|k|)
    double complex A[nc * nc], Bm[nc * nc];
    for (int k = 0; k < nc * nc; k++) A[k] = col[k] - m;
    for (int i = 0; i < nc; i++)
        for (int ky = 0; ky < nc; ky++) {
            double complex sum = 0;
            for (int j = 0; j < nc; j++) sum += A[i * nc + j] * cpolar1(-2 * M_PI * ky * j / nc);
            Bm[i * nc + ky] = sum;
        }
    for (int k = 0; k < 10; k++) spec[k] = 0.0;
    for (int kx = 0; kx < nc; kx++)
        for (int ky = 0; ky < nc; ky++) {
            double complex sum = 0;
            for (int i = 0; i < nc; i++) sum += Bm[i * nc + ky] * cpolar1(-2 * M_PI * kx * i / nc);
            double fx = kx < nc / 2 ? kx : kx - nc, fy = ky < nc / 2 ? ky : ky - nc;
            int kb = (int)nearbyint(sqrt(fx * fx + fy * fy));
            if (kb >= 1 && kb <= 10) spec[kb - 1] += creal(sum) * creal(sum) + cimag(sum) * cimag(sum);
        }
    int best = 0;
    for (int k = 1; k < 10; k++) if (spec[best] < spec[k]) best = k;
    *lam = Lx / (1 + best);
    // np.histogram(z, 15, (0, H))
    for (int k = 0; k < NPROF; k++) prof[k] = 0;
    double edges[NPROF + 1];
    for (int k = 0; k <= 15; k++) edges[k] = 0.0 + k * (H / 15.0);   // linspace
    edges[15] = H;
    for (int i = 0; i < N; i++) {
        double z = X[3 * i + 2];
        if (z < 0.0 || z > H) continue;
        int b = (int)floor((z - 0.0) * (15.0 / (H - 0.0)));
        if (b == 15) b--;
        if (z < edges[b]) b--;
        else if (z >= edges[b + 1] && b != 14) b++;
        prof[b]++;
    }
    // clusters below the top layer: friends-of-friends, link 3a
    double* pts = (double*)xmalloc(sizeof(double) * 3 * (size_t)N);
    int Nb = 0;
    for (int i = 0; i < N; i++) {
        if (X[3 * i + 2] < H - 5) { pts[3 * Nb] = pymod(X[3 * i], Lx); pts[3 * Nb + 1] = pymod(X[3 * i + 1], Ly); pts[3 * Nb + 2] = X[3 * i + 2]; Nb++; }
    }
    int* par = (int*)xmalloc(sizeof(int) * (size_t)Nb);
    for (int i = 0; i < Nb; i++) par[i] = i;
    pairs_within(pts, Nb, Lx, Ly, 3.0, dsu_pair, par);
    // components in increasing order of their root, members in increasing index
    int* start = (int*)xcalloc((size_t)Nb + 1, sizeof(int));
    int* memb = (int*)xmalloc(sizeof(int) * (size_t)Nb);
    int* root = (int*)xmalloc(sizeof(int) * (size_t)Nb);
    for (int i = 0; i < Nb; i++) { root[i] = dsu_find(par, i); start[root[i] + 1]++; }
    for (int r = 0; r < Nb; r++) start[r + 1] += start[r];
    for (int i = 0; i < Nb; i++) memb[start[root[i]]++] = i;
    for (int r = Nb; r > 0; r--) start[r] = start[r - 1];
    start[0] = 0;
    *mcl = 0; *ncl = 0;
    double* cen = (double*)xmalloc(sizeof(double) * 2 * (size_t)Nb);
    int ncen = 0;
    for (int r = 0; r < Nb; r++) {
        int sz = start[r + 1] - start[r];
        if (sz == 0) continue;
        *mcl = imax(*mcl, sz);
        if (sz >= 10) {
            (*ncl)++;
            double sx = 0, cx = 0, sy = 0, cy = 0;
            for (int k = start[r]; k < start[r + 1]; k++) {
                int i = memb[k];
                double tx = 2 * M_PI * pts[3 * i] / Lx, ty = 2 * M_PI * pts[3 * i + 1] / Ly;
                sx += sin(tx); cx += cos(tx); sy += sin(ty); cy += cos(ty);
            }
            double kk = sz;
            cen[2 * ncen] = pymod(atan2(sx / kk, cx / kk) * Lx / (2 * M_PI), Lx);
            cen[2 * ncen + 1] = pymod(atan2(sy / kk, cy / kk) * Ly / (2 * M_PI), Ly);
            ncen++;
        }
    }
    if (ncen >= 2) {
        double sum = 0;
        for (int i = 0; i < ncen; i++) {
            double bestd = 1e300;
            for (int j = 0; j < ncen; j++) {
                if (i == j) continue;
                double dx = cen[2 * i] - cen[2 * j], dy = cen[2 * i + 1] - cen[2 * j + 1];
                dx -= Lx * nearbyint(dx / Lx); dy -= Ly * nearbyint(dy / Ly);
                bestd = dmin(bestd, sqrt(dx * dx + dy * dy));
            }
            sum += bestd;
        }
        *dnn = sum / ncen;
    } else *dnn = NAN;
    free(pts); free(par); free(start); free(memb); free(root); free(cen);
}

// out/snaps.npy: float32 (nsnap, N, 6), a fixed 128-byte npy header rewritten at every append, so numpy reads
// it at any time (np.load(..., mmap_mode="r")) and the snapshots never have to be rewritten
static void snap_header(const Slab* s, FILE* f, size_t k) {
    char hd[128], h0[128];
    int l = snprintf(hd, sizeof hd, "{'descr': '<f4', 'fortran_order': False, 'shape': (%zu, %d, 6), }", k, s->N);
    if (l < 0 || l > 128 - 10 - 1) fcm_error("snaps.npy: header too long");
    memcpy(h0, "\x93NUMPY", 6);
    h0[6] = 1; h0[7] = 0;
    h0[8] = (char)118; h0[9] = 0;                // header length 128 - 10
    memcpy(h0 + 10, hd, (size_t)l);
    memset(h0 + 10 + l, ' ', (size_t)(128 - 10 - l - 1));
    h0[127] = '\n';
    fseek(f, 0, SEEK_SET);
    if (fwrite(h0, 1, 128, f) != 128) fcm_error("cannot write %s", s->snaps_path);
}
static void append_snap(Slab* s, const float* sn) {
    if (s->rank != 0) return;
    FILE* f = fopen(s->snaps_path, s->nsnap == 0 ? "w+b" : "r+b");
    if (!f) fcm_error("cannot open %s", s->snaps_path);
    size_t fb = (size_t)s->N * 6 * sizeof(float);
    fseek(f, (long)(128 + s->nsnap * fb), SEEK_SET);
    if (fwrite(sn, 1, fb, f) != fb) fcm_error("cannot write %s", s->snaps_path);
    s->nsnap++;
    snap_header(s, f, s->nsnap);
    if (fclose(f) != 0) fcm_error("cannot write %s", s->snaps_path);
}
static float* read_snaps(const Slab* s) {
    size_t cnt = s->nsnap * (size_t)s->N * 6;
    float* S = (float*)xmalloc(sizeof(float) * cnt);
    FILE* f = fopen(s->snaps_path, "rb");
    if (!f) fcm_error("cannot read snaps.npy");
    fseek(f, 128, SEEK_SET);
    if (fread(S, sizeof(float), cnt, f) != cnt) { fclose(f); fcm_error("snaps.npy is short"); }
    fclose(f);
    return S;
}

static void save(Slab* s, long it, int final) {
    if (s->rank != 0) return;
    double ts = fcm_wtime();
    const size_t N = (size_t)s->N;
    size_t nl = s->nlog, wl = nl ? LOGW : 0;
    size_t shl[2] = {nl, wl}, shp[2] = {s->nprof, NPROF}, shs[3] = {s->nsnap, N, 6};
    NpzItem items[6];
    int ni = 0;
    items[ni].name = "log"; items[ni++].a = npy_f8(2, shl, s->log);
    items[ni].name = "prof"; items[ni++].a = npy_i8(2, shp, s->profs);
    items[ni].name = "Lx"; items[ni++].a = npy_f8(0, NULL, &s->Lx);
    items[ni].name = "Ly"; items[ni++].a = npy_f8(0, NULL, &s->Ly);
    items[ni].name = "H"; items[ni++].a = npy_f8(0, NULL, &s->H);
    int with_snaps = final || s->nsnap * (double)N * 24 <= s->snaps_npz_mb * 1e6;
    float* S = NULL;
    if (with_snaps) { S = read_snaps(s); items[ni].name = "snaps"; items[ni++].a = npy_f4(3, shs, S); }
    npz_write(s->run_path, items, ni, 1);
    free(S);
    if (!final && s->ckpt_every > 0 && it % s->ckpt_every != 0) { s->tm_save += fcm_wtime() - ts; return; }
    char* r = rng_state_text(&s->rng, &s->gauss);
    int64_t it64 = it, zero = 0;
    size_t sh[2] = {N, 3}, shr[1] = {strlen(r)};
    NpzItem st[6];
    int ns = 0;
    st[ns].name = "X"; st[ns++].a = npy_f8(2, sh, s->X);
    st[ns].name = "e"; st[ns++].a = npy_f8(2, sh, s->e);
    st[ns].name = "it"; st[ns++].a = npy_i8(0, NULL, &it64);
    if (!s->have_prev) { st[ns].name = "Up"; st[ns++].a = npy_i8(0, NULL, &zero); st[ns].name = "Wp"; st[ns++].a = npy_i8(0, NULL, &zero); }
    else { st[ns].name = "Up"; st[ns++].a = npy_f8(2, sh, s->Up); st[ns].name = "Wp"; st[ns++].a = npy_f8(2, sh, s->Wp); }
    st[ns].name = "rng_state"; st[ns++].a = npy_u1(1, shr, (const uint8_t*)r);
    npz_write(s->state_path, st, ns, 0);
    free(r);
    s->tm_save += fcm_wtime() - ts;
}

static const char* tf(int v) { return v ? "true" : "false"; }

static void write_params(const Slab* s, const char* fn) {
    if (s->rank != 0) return;
    FILE* f = fopen(fn, "w");
    if (!f) fcm_error("cannot write %s", fn);
    fprintf(f, "{\n \"Lx\": %.17g,\n \"H\": %.17g,\n \"phi\": %.17g,\n \"vs\": %.17g,\n \"beta\": %.17g,\n \"B\": %.17g,\n \"Dr\": %.17g,\n",
            s->Lx_in, s->H_in, s->phi, s->vs, s->beta, s->B, s->Dr);
    fprintf(f, " \"lock\": %s,\n \"passive\": %s,\n \"T\": %.17g,\n \"dt\": %.17g,\n \"every\": %ld,\n \"seed\": %ld,\n", tf(s->lock), tf(s->passive), s->T, s->dt, s->every, s->seed);
    fprintf(f, " \"slow\": %.17g,\n \"t0\": %.17g,\n \"t1\": %.17g,\n \"nohydro\": %s,\n \"resume\": %s,\n \"sigma_mf\": %.17g,\n",
            s->slow, s->t0, s->t1, tf(s->nohydro), tf(s->resume), s->sigma_mf);
    fprintf(f, " \"noslip\": %s,\n \"split\": %ld,\n \"out\": \"%s\",\n \"code\": \"fcm_c99\",\n \"k0fix\": %s,\n \"noslip_top\": %s,\n \"zsym\": %s,\n \"init\": \"%s\",\n",
            tf(s->noslip), s->split, s->out, tf(s->k0fix), tf(s->noslip_top), tf(s->zsym), s->init);
    fprintf(f, " \"a_eff\": %.17g,\n", s->a_eff);
    fprintf(f, " \"planar\": \"%s\",\n \"z_plane\": %.17g,\n \"ncells\": %ld,\n",
            s->planar == 1 ? "xz" : s->planar == 2 ? "xy" : "none", s->z_plane, s->ncells);
    fprintf(f, " \"Ly\": %.17g,\n \"Ly_used\": %.17g,\n", s->Ly_in, s->Ly);
    fprintf(f, " \"N\": %d,\n \"Lx_used\": %.17g,\n \"H_used\": %.17g\n}", s->N, s->Lx, s->H);
    if (fclose(f) != 0) fcm_error("cannot write %s", fn);
}

static void initial_condition(Slab* s) {
    const int N = s->N;
    const double Lx = s->Lx, Ly = s->Ly, H = s->H;
    if (s->cell[0]) {         // one cell at a given position and orientation
        double v[6];
        const char* c = s->cell;
        for (int k = 0; k < 6; k++) {
            char* e;
            v[k] = strtod(c, &e);
            if (e == c) fcm_error("cell = needs 'x y z ex ey ez'");
            c = e;
        }
        double nn = sqrt(v[3] * v[3] + v[4] * v[4] + v[5] * v[5]);
        s->X[0] = v[0]; s->X[1] = v[1]; s->X[2] = v[2];
        s->e[0] = v[3] / nn; s->e[1] = v[4] / nn; s->e[2] = v[5] / nn;
        return;
    }
    double* X = s->X;
    double* e = s->e;
    if (s->init[0]) {
        Npz d;
        npz_read(&d, s->init);
        size_t n = 0;
        if (npz_find(&d, "X")) {
            const NpyArray* aX = npz_get(&d, "X");
            const NpyArray* ae = npz_get(&d, "e");
            n = npy_size(aX) / 3;
            if (n == (size_t)N) {
                if (npy_size(ae) != 3 * n) fcm_error("init file: X and e have different numbers of cells");
                double* Xd = npy_to_double(aX);
                double* ed = npy_to_double(ae);
                memcpy(X, Xd, sizeof(double) * 3 * n); memcpy(e, ed, sizeof(double) * 3 * n);
                free(Xd); free(ed);
            }
        } else if (npz_find(&d, "snaps")) {
            const NpyArray* a = npz_get(&d, "snaps");
            if (a->ndim != 3 || a->shape[2] != 6) fcm_error("init file: snaps must be (frames, cells, 6)");
            size_t nf = a->shape[0];
            n = a->shape[1];
            size_t f = s->init_frame < 0 ? nf + (size_t)s->init_frame : (size_t)s->init_frame;
            if (f >= nf) fcm_error("init_frame = %ld, but the init file has %zu frames", s->init_frame, nf);
            if (n == (size_t)N) {
                double* S = npy_to_double(a);
                for (size_t i = 0; i < n; i++) for (int c = 0; c < 3; c++) { X[3 * i + c] = S[(f * n + i) * 6 + c]; e[3 * i + c] = S[(f * n + i) * 6 + 3 + c]; }
                for (size_t i = 0; i < n; i++) {   // float32 snapshot: renormalise e
                    double nn = sqrt(e[3 * i] * e[3 * i] + e[3 * i + 1] * e[3 * i + 1] + e[3 * i + 2] * e[3 * i + 2]);
                    for (int c = 0; c < 3; c++) e[3 * i + c] /= nn;
                }
                free(S);
            }
        } else fcm_error("init file has neither X/e nor snaps");
        npz_free(&d);
        if (n != (size_t)N) fcm_error("init file has %zu cells, the box needs N = %d", n, N);
        printf("initial state read from %s\n", s->init);
        return;
    }
    // uniform, non-overlapping (distance > 2.2 rs), away from the planes (random sequential addition)
    Mt64* rng = &s->rng;
    double rmin = 2.2 * s->rs_;
    int nc = imax(1, (int)floor(Lx / rmin)), ncy = imax(1, (int)floor(Ly / rmin)), nzc = imax(1, (int)floor((H - 2.4) / rmin));
    double cw = Lx / nc, cwy = Ly / ncy, czw = (H - 2.4) / nzc;
#define CID(v, w, n) imin(imax((int)floor((v) / (w)), 0), (n) - 1)
    size_t ncell = (size_t)nc * ncy * nzc;
    int* head = (int*)xmalloc(sizeof(int) * ncell);
    int* next = (int*)xmalloc(sizeof(int) * (size_t)N);
    for (size_t c = 0; c < ncell; c++) head[c] = -1;
    int placed = 0;
    long tries = 0;
    while (placed < N) {
        if (++tries > 1000L * N + 1000000) fcm_error("cannot place the cells without overlap");
        double x = rng_uniform(rng, 0.0, Lx);
        double y = rng_uniform(rng, 0.0, Ly);
        double z = rng_uniform(rng, 1.2, H - 1.2);
        if (s->planar == 1) y = 0.5 * Ly;
        if (s->planar == 2) z = s->z_plane;
        int a = CID(x, cw, nc), b = CID(y, cwy, ncy), c = CID(z - 1.2, czw, nzc);
        int ok = 1;
        for (int da = -1; da <= 1 && ok; da++) for (int db = -1; db <= 1 && ok; db++) for (int dc = -1; dc <= 1 && ok; dc++) {
            int cc = c + dc; if (cc < 0 || cc >= nzc) continue;
            for (int j = head[((size_t)((a + da + nc) % nc) * ncy + (b + db + ncy) % ncy) * nzc + cc]; j >= 0; j = next[j]) {
                double dx = x - X[3 * j], dy = y - X[3 * j + 1], dz = z - X[3 * j + 2];
                dx -= Lx * nearbyint(dx / Lx); dy -= Ly * nearbyint(dy / Ly);
                if (dx * dx + dy * dy + dz * dz < rmin * rmin) { ok = 0; break; }
            }
        }
        if (!ok) continue;
        size_t cell = ((size_t)a * ncy + b) * nzc + c;
        next[placed] = head[cell]; head[cell] = placed;
        X[3 * placed] = x; X[3 * placed + 1] = y; X[3 * placed + 2] = z;
        placed++;
    }
#undef CID
    free(head); free(next);
    if (s->lock) { for (int i = 0; i < N; i++) { e[3 * i] = 0; e[3 * i + 1] = 0; e[3 * i + 2] = 1; } }
    else if (s->B > 0 && s->Dr > 0) {   // equilibrium von Mises-Fisher distribution about z, kappa = 1/(2 B Dr)
        double kap = 1.0 / (2 * s->B * s->Dr);
        for (int i = 0; i < N; i++) {
            double u = rng_uniform(rng, 0.0, 1.0);
            double c = 1 + log(u + (1 - u) * exp(-2 * kap)) / kap;
            double ph = 2 * M_PI * rng_uniform(rng, 0.0, 1.0), sn = sqrt(dmax(0.0, 1 - c * c));
            e[3 * i] = sn * cos(ph); e[3 * i + 1] = sn * sin(ph); e[3 * i + 2] = c;
        }
    } else {
        for (int i = 0; i < N; i++) {
            double v[3];
            v[0] = gauss_next(&s->gauss, rng); v[1] = gauss_next(&s->gauss, rng); v[2] = gauss_next(&s->gauss, rng);
            double nn = sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
            for (int c = 0; c < 3; c++) e[3 * i + c] = v[c] / nn;
        }
    }
    if (s->planar) {      // orientations in the plane
        for (int i = 0; i < N; i++) {
            double* ep = &e[3 * i];
            if (s->planar == 1) {     // x-z plane: angle from z with the 2D equilibrium p ~ exp(kappa cos theta)
                double th;
                if (s->lock) th = 0;
                else if (s->B > 0 && s->Dr > 0) {
                    double kap = 1.0 / (2 * s->B * s->Dr);
                    do { th = M_PI * (2 * rng_uniform(rng, 0.0, 1.0) - 1); } while (rng_uniform(rng, 0.0, 1.0) > exp(kap * (cos(th) - 1)));
                } else th = M_PI * (2 * rng_uniform(rng, 0.0, 1.0) - 1);
                ep[0] = sin(th); ep[1] = 0; ep[2] = cos(th);
            } else {                  // x-y plane: uniform horizontal direction
                double ph = 2 * M_PI * rng_uniform(rng, 0.0, 1.0);
                ep[0] = cos(ph); ep[1] = sin(ph); ep[2] = 0;
            }
        }
    }
}

// resume from out/state.npz and out/run.npz; returns the step of the checkpoint
static long resume_run(Slab* s) {
    const int N = s->N;
    Npz st;
    npz_read(&st, s->state_path);
    const NpyArray* aX = npz_get(&st, "X");
    if (aX->ndim < 1 || (int)aX->shape[0] != N || npy_size(aX) != 3 * (size_t)N) fcm_error("checkpoint has a different number of cells");
    const NpyArray* ae = npz_get(&st, "e");
    if (npy_size(ae) != 3 * (size_t)N) fcm_error("checkpoint has a different number of cells");
    double* v = npy_to_double(aX); memcpy(s->X, v, sizeof(double) * 3 * N); free(v);
    v = npy_to_double(ae); memcpy(s->e, v, sizeof(double) * 3 * N); free(v);
    long it0 = (long)npy_scalar(npz_get(&st, "it"));
    const NpyArray* aU = npz_get(&st, "Up");
    if (aU->ndim > 0) {
        const NpyArray* aW = npz_get(&st, "Wp");
        if (npy_size(aU) != 3 * (size_t)N || npy_size(aW) != 3 * (size_t)N) fcm_error("checkpoint has a different number of cells");
        v = npy_to_double(aU); memcpy(s->Up, v, sizeof(double) * 3 * N); free(v);
        v = npy_to_double(aW); memcpy(s->Wp, v, sizeof(double) * 3 * N); free(v);
        s->have_prev = 1;
    }
    const NpyArray* ar = npz_find(&st, "rng_state");
    if (!ar) ar = npz_find(&st, "rng_cpp");     // older checkpoints: same state, earlier name of the entry
    if (ar) {
        if (rng_state_parse(&s->rng, &s->gauss, (const char*)ar->data, ar->nbytes) != 0)
            fcm_error("cannot read the random-number state of %s", s->state_path);
    } else {
        fprintf(stderr, "warning: checkpoint from slab.py (numpy RNG): noise continues from a fresh stream\n");
        mt64_seed(&s->rng, (uint64_t)s->seed * 1000003ULL + (uint64_t)it0);
    }
    npz_free(&st);
    Npz r;
    npz_read(&r, s->run_path);
    const NpyArray* al = npz_get(&r, "log");
    size_t wl = al->ndim > 1 ? al->shape[1] : 0, nl = al->ndim > 0 ? al->shape[0] : 0;
    if (wl && wl != LOGW) fcm_error("%s: the log has %zu columns, %d expected", s->run_path, wl, LOGW);
    if (wl) {
        double* L = npy_to_double(al);
        for (size_t i = 0; i < nl; i++) memcpy(log_push(s), L + i * wl, sizeof(double) * LOGW);
        free(L);
    }
    const NpyArray* apf = npz_get(&r, "prof");
    size_t np = apf->ndim > 0 ? apf->shape[0] : 0;
    if (np && npy_size(apf) != np * NPROF) fcm_error("%s: prof must have %d columns", s->run_path, NPROF);
    if (np) {
        double* Pf = npy_to_double(apf);
        for (size_t i = 0; i < np; i++) { int64_t* row = prof_push(s); for (int k = 0; k < NPROF; k++) row[k] = (int64_t)Pf[i * NPROF + k]; }
        free(Pf);
    }
    // keep the diagnostics up to the checkpoint time (run.npz may be ahead of state.npz)
    while (s->nlog > 0 && s->log[LOGW * (s->nlog - 1)] > it0 * s->dt + 1e-9) s->nlog--;
    if (s->nprof > s->nlog) s->nprof = s->nlog;
    // snapshots: snaps.npy (runs of this code), or the snapshots inside run.npz (slab.py runs) copied into it
    size_t want = s->nlog;
    if (exists(s->snaps_path)) {
        FILE* f = fopen(s->snaps_path, "rb");
        if (!f) fcm_error("cannot open %s", s->snaps_path);
        fseek(f, 0, SEEK_END); long sz = ftell(f); fclose(f);
        size_t have = sz > 128 ? (size_t)((sz - 128) / ((long)N * 24)) : 0;
        if (have < want) fcm_error("snaps.npy has fewer frames than the log");
        s->nsnap = want;
        if (s->rank == 0) {      // drop frames written after the checkpoint
            FILE* g = fopen(s->snaps_path, "r+b");
            if (!g) fcm_error("cannot open %s", s->snaps_path);
            snap_header(s, g, s->nsnap);
            fclose(g);
            if (truncate(s->snaps_path, (off_t)(128 + s->nsnap * (size_t)N * 24)) != 0) fcm_error("cannot truncate snaps.npy");
        }
    } else if (npz_find(&r, "snaps")) {
        const NpyArray* a = npz_get(&r, "snaps");
        size_t nf = a->ndim > 0 ? a->shape[0] : 0, sw = (size_t)N * 6;
        size_t m = want < nf ? want : nf;
        if (m && npy_size(a) < nf * sw) fcm_error("%s: snaps do not match the number of cells", s->run_path);
        double* S = m ? npy_to_double(a) : NULL;
        float* fr = (float*)xmalloc(sizeof(float) * sw);
        for (size_t i = 0; i < m; i++) {
            for (size_t k = 0; k < sw; k++) fr[k] = (float)S[i * sw + k];
            append_snap(s, fr);
        }
        free(fr); free(S);
        if (s->rank != 0) s->nsnap = m;
    }
    npz_free(&r);
    printf("resumed at t = %.1f\n", it0 * s->dt); fflush(stdout);
    return it0;
}

static int slab_run(Input* in) {
    static const Slab zero;
    Slab S = zero, *s = &S;
    s->Lx_in = input_num(in, "Lx", 150); s->Ly_in = input_num(in, "Ly", s->Lx_in); s->H_in = input_num(in, "H", 75);
    s->phi = input_num(in, "phi", 0.015); s->vs = input_num(in, "vs", 0.2);
    s->beta = input_num(in, "beta", 1.0); s->B = input_num(in, "B", 40); s->Dr = input_num(in, "Dr", 0.006); s->lock = input_flag(in, "lock", 0);
    s->passive = input_flag(in, "passive", 0); s->T = input_num(in, "T", 400); s->dt = input_num(in, "dt", 0.25); s->every = input_int(in, "every", 20);
    s->seed = input_int(in, "seed", 1); s->slow = input_num(in, "slow", 1.0); s->t0 = input_num(in, "t0", 0); s->t1 = input_num(in, "t1", 0);
    s->nohydro = input_flag(in, "nohydro", 0); s->resume = input_flag(in, "resume", 0); s->sigma_mf = input_num(in, "sigma_mf", 0);
    s->a_eff = input_num(in, "a_eff", 1.0);
    if (s->a_eff <= 0) fcm_error("a_eff must be > 0");
    if (s->a_eff != 1.0 && s->sigma_mf > 0) fcm_error("a_eff and sigma_mf cannot be combined");
    s->noslip = input_flag(in, "noslip", 0); s->split = input_int(in, "split", 1); s->out = input_str(in, "out", "");
    s->cell = input_str(in, "cell", "");
    {
        const char* pl = input_str(in, "planar", "none");
        if (!strcmp(pl, "none") || !strcmp(pl, "0")) s->planar = 0;
        else if (!strcmp(pl, "xz")) s->planar = 1;
        else if (!strcmp(pl, "xy")) s->planar = 2;
        else fcm_error("planar must be none, xz or xy");
    }
    s->z_plane = input_num(in, "z_plane", -1); s->ncells = input_int(in, "ncells", 0);
    s->init = input_str(in, "init", ""); s->init_frame = input_int(in, "init_frame", -1); s->k0fix = input_flag(in, "k0fix", 1);
    s->noslip_top = input_flag(in, "noslip_top", 0);
    const char* plan = input_str(in, "plan", "auto");        // auto: measure below 2e8 grid points, estimate above
    const char* wisdom = input_str(in, "wisdom", "");        // FFTW wisdom file: read before planning, written after
    s->zsym = input_flag(in, "zsym", 1);
    if (s->noslip_top && !(s->noslip && s->zsym)) fcm_error("noslip_top = 1 needs noslip = 1 and zsym = 1");
    int dry_run = input_flag(in, "dry_run", 0);
    s->ckpt_every = input_int(in, "checkpoint_every", 0); s->snaps_npz_mb = input_num(in, "snaps_npz_mb", 64);
    s->fftgood = input_flag(in, "fft_grid", 1);
    MPI_Comm_rank(MPI_COMM_WORLD, &s->rank);
    int nranks;
    MPI_Comm_size(MPI_COMM_WORLD, &nranks);
    if (s->rank != 0) { if (!freopen("/dev/null", "w", stdout)) {} }
    if (nranks > 1 && !s->zsym) fcm_error("MPI runs need zsym = 1 (the doubled-domain solver is OpenMP only)");
    if (s->fftgood && !s->zsym) fcm_error("fft_grid = 1 needs zsym = 1");
    if (s->rank == 0) input_warn_unused(in);
    if (!s->out[0]) fcm_error("input: 'out' (output folder) is required");
    mkdirs(s->out);
    s->snaps_path = path_join(s->out, "snaps.npy"); s->run_path = path_join(s->out, "run.npz"); s->state_path = path_join(s->out, "state.npz");
    mt64_seed(&s->rng, (uint64_t)s->seed);
    gauss_reset(&s->gauss);
    // a_eff widens the hydrodynamic Gaussian of every moment (one envelope, as pointsq.py); the self-mobilities
    // (self_t, self_r, self_d) are calibrated for that width and replaced by the exact ones of a sphere of radius 1
    // in vel(), so an isolated cell sinks, swims and turns exactly as with a_eff = 1
    double sig = s->a_eff / sqrt(M_PI);
    double sg = s->sigma_mf > 0 ? s->sigma_mf : sig, hg = s->sigma_mf > 0 ? s->sigma_mf / 2 : -1;
    if (dry_run) {   // grid, cells and memory only, nothing allocated
        double Lv[3] = {s->Lx_in, s->Ly_in, 2 * s->H_in};
        int G[3];
        double hh;
        fcm_grid(Lv, hg > 0 ? hg : sg, s->fftgood && s->zsym, G, &hh);
        double Ld = Lv[0], Ldy = Lv[1], Hd = Lv[2] / 2;
        long Nd = lround(nearbyint(s->phi * Ld * Ldy * Hd / (4.0 / 3 * M_PI))) * s->split;
        double nz = s->zsym ? G[2] / 2 + 1 : G[2] + 2;
        double grid_gb = 4.0 * G[0] * (G[1] + 2) * nz * 8 / 1e9;
        double wall_gb = 0;   // wall profiles are computed on the fly (no tables)
        printf("dry run: N = %ld, box %.2f x %.2f x %.2f, grid [%d %d %d] (%s), h = %.5f, memory about %.1f GB, %ld steps\n",
               Nd, Ld, Ldy, Hd, G[0], G[1], G[2], s->zsym ? "half domain stored" : "doubled domain", hh, grid_gb + wall_gb + 1e-9 * Nd * 400,
               lround(s->T / s->dt));
        return 0;
    }
    int measure;
    {
        double Lv[3] = {s->Lx_in, s->Ly_in, 2 * s->H_in};
        int G[3];
        double hh;
        fcm_grid(Lv, hg > 0 ? hg : sg, s->fftgood && s->zsym, G, &hh);
        double pts = (double)G[0] * G[1] * (s->zsym ? G[2] / 2 + 1 : G[2]);
        measure = !strcmp(plan, "measure") || (!strcmp(plan, "auto") && pts < 2e8);
        if (wisdom[0] && exists(wisdom)) {
            int ok = fftw_import_wisdom_from_filename(wisdom);
            printf("FFTW wisdom %s from %s\n", ok ? "read" : "NOT read", wisdom);
        }
        printf("planning FFTs (%s) for grid [%d %d %d] ...\n", measure ? "measure" : "estimate", G[0], G[1], G[2]);
        fflush(stdout);
    }
    const int* Ns;
    double L2[3] = {s->Lx_in, s->Ly_in, 2 * s->H_in};
    if (s->zsym) {
        s->hsolver = (SlabSolver*)xmalloc(sizeof(SlabSolver));
        slab_solver_init(s->hsolver, L2, sg, hg, -1, s->noslip, measure, s->fftgood);
        s->hsolver->k0fix = s->k0fix; s->hsolver->noslip_top = s->noslip_top;
        s->Lx = s->hsolver->Lv[0]; s->Ly = s->hsolver->Lv[1]; s->H = s->hsolver->Lv[2] / 2; Ns = s->hsolver->Ns;
        s->self_t = s->hsolver->self_t; s->self_r = s->hsolver->self_r; s->self_d = s->hsolver->self_d;
    } else {
        s->solver = (FCM*)xmalloc(sizeof(FCM));
        fcm_init(s->solver, L2, sg, hg, -1, s->noslip, measure, 0);
        s->solver->k0fix = s->k0fix;
        s->Lx = s->solver->Lv[0]; s->Ly = s->solver->Lv[1]; s->H = s->solver->Lv[2] / 2; Ns = s->solver->Ns;
        s->self_t = s->solver->self_t; s->self_r = s->solver->self_r; s->self_d = s->solver->self_d;
    }
    if (wisdom[0] && s->rank == 0) fftw_export_wisdom_to_filename(wisdom);
    s->N = (int)nearbyint(s->phi * s->Lx * s->Ly * s->H / (4.0 / 3 * M_PI)) * (int)s->split;
    if (s->ncells > 0) s->N = (int)s->ncells * (int)s->split;
    if (s->cell[0]) s->N = 1;
    if (s->planar == 2) {
        if (s->z_plane < 0) s->z_plane = s->H / 2;
        if (s->z_plane < 1.2 || s->z_plane > s->H - 1.2) fcm_error("z_plane must be in [1.2, H - 1.2]");
    }
    s->rs_ = pow((double)s->split, -1.0 / 3.0);
    s->Wt = 6 * M_PI * s->vs;
    s->B1_0 = s->passive ? 0.0 : 1.5;
    printf("N = %d, Lx = %.1f, Ly = %.1f, H = %.1f, grid [%d %d %d]%s, threads %d\n", s->N, s->Lx, s->Ly, s->H, Ns[0], Ns[1], Ns[2],
           s->zsym ? " (half domain stored)" : "", omp_get_max_threads());
    fflush(stdout);
    const int N = s->N;
    const size_t n3 = 3 * (size_t)N, M3 = s->zsym ? n3 : 2 * n3;
    s->X = (double*)xmalloc(sizeof(double) * n3); s->e = (double*)xmalloc(sizeof(double) * n3);
    s->Up = (double*)xmalloc(sizeof(double) * n3); s->Wp = (double*)xmalloc(sizeof(double) * n3);
    s->F = (double*)xmalloc(sizeof(double) * n3); s->Tq = (double*)xmalloc(sizeof(double) * n3);
    s->Fa = (double*)xmalloc(sizeof(double) * M3); s->Ta = (double*)xmalloc(sizeof(double) * M3);
    s->qa = (double*)xmalloc(sizeof(double) * M3); s->Ua = (double*)xmalloc(sizeof(double) * M3);
    s->Wa = (double*)xmalloc(sizeof(double) * M3); s->Sa = (double*)xmalloc(sizeof(double) * 3 * M3);
    if (!s->zsym) { s->Xa = (double*)xmalloc(sizeof(double) * M3); s->ea = (double*)xmalloc(sizeof(double) * M3); }
    double* U = (double*)xmalloc(sizeof(double) * n3);
    double* Om = (double*)xmalloc(sizeof(double) * n3);
    initial_condition(s);
    {
        char* pf = path_join(s->out, "params.json");
        write_params(s, pf);
        free(pf);
    }

    const double dt = s->dt, H = s->H, Lx = s->Lx, Ly = s->Ly;
    long nsteps = lround(s->T / dt);
    long it0 = 0;
    if (s->resume && exists(s->state_path)) {
        it0 = resume_run(s);
        if (it0 >= nsteps) { printf("already at or past T = %g: nothing to do\n", s->T); return 0; }
    }

    double tstart = fcm_wtime();
    double* X = s->X;
    double* e = s->e;
    double* xi = (double*)xmalloc(sizeof(double) * n3);
    float* sn = (float*)xmalloc(sizeof(float) * 6 * (size_t)N);
    for (long it = it0; it <= nsteps; it++) {
        double t = it * dt;
        if ((it % s->every == 0 && it > it0) || (it == 0 && s->nlog == 0)) {
            double td = fcm_wtime();
            double var, lam, dcl, spec[10];
            int64_t prof[NPROF];
            int ncl, mcl;
            diagnostics(s, &var, &lam, spec, prof, &ncl, &dcl, &mcl);
            double ez = 0; for (int i = 0; i < N; i++) ez += e[3 * i + 2]; ez /= N;
            double* row = log_push(s);
            row[0] = t; row[1] = var; row[2] = lam; row[3] = 0.0; row[4] = ez; row[5] = (double)ncl; row[6] = dcl; row[7] = (double)mcl;
            row[8] = B1_at(s, t);
            for (int k = 0; k < 10; k++) row[9 + k] = spec[k];
            memcpy(prof_push(s), prof, sizeof prof);
            for (int i = 0; i < N; i++) {
                sn[6 * i] = (float)pymod(X[3 * i], Lx); sn[6 * i + 1] = (float)pymod(X[3 * i + 1], Ly); sn[6 * i + 2] = (float)X[3 * i + 2];
                for (int c = 0; c < 3; c++) sn[6 * i + 3 + c] = (float)e[3 * i + c];
            }
            append_snap(s, sn);
            double top = (prof[13] + prof[14]) / (double)N, bot = (prof[0] + prof[1]) / (double)N;
            s->tm_diag += fcm_wtime() - td;
            printf("t=%6.1f B1=%.2f colvar=%.2f lam_dom=%.0f <ez>=%.3f top/bottom=%.2f/%.2f clusters>=10: %d spacing %.1f max %d [%.0fs]\n",
                   t, B1_at(s, t), var, lam, ez, top, bot, ncl, dcl, mcl, fcm_wtime() - tstart);
            fflush(stdout);
            save(s, it, 0);
        }
        vel(s, t, U, Om);
        if (s->planar) project_planar(s, U, Om);
        if (s->nlog > 0 && fabs(s->log[LOGW * (s->nlog - 1)] - t) < 1e-9) {
            double sum = 0; for (int i = 0; i < N; i++) sum += U[3 * i + 2]; s->log[LOGW * (s->nlog - 1) + 3] = sum / N;
        }
        if (it == nsteps) break;
        int ab2 = s->have_prev;
        const double *Up = s->Up, *Wp = s->Wp;
        for (int i = 0; i < N; i++)
            for (int c = 0; c < 3; c++) {
                size_t m = 3 * (size_t)i + c;
                double dX = ab2 ? 1.5 * U[m] - 0.5 * Up[m] : U[m];
                X[m] += dt * dX;
            }
        for (int i = 0; i < N; i++) X[3 * i + 2] = dmin(dmax(X[3 * i + 2], 0.9), H - 0.9);
        if (!s->lock) {
            double sq = sqrt(2 * s->Dr * dt);
            for (int i = 0; i < N; i++) {
                double dW[3], *ep = &e[3 * i];
                for (int c = 0; c < 3; c++) { size_t m = 3 * (size_t)i + c; dW[c] = ab2 ? 1.5 * Om[m] - 0.5 * Wp[m] : Om[m]; }
                double cr[3];
                cr[0] = dW[1] * ep[2] - dW[2] * ep[1]; cr[1] = dW[2] * ep[0] - dW[0] * ep[2]; cr[2] = dW[0] * ep[1] - dW[1] * ep[0];
                for (int c = 0; c < 3; c++) ep[c] += dt * cr[c];
            }
            if (s->Dr > 0) {
                for (size_t m = 0; m < n3; m++) xi[m] = gauss_next(&s->gauss, &s->rng);
                if (s->planar) for (int i = 0; i < N; i++) { xi[3 * i] = 0; if (s->planar == 1) xi[3 * i + 2] = 0; else xi[3 * i + 1] = 0; }
                for (int i = 0; i < N; i++) {
                    double* ep = &e[3 * i];
                    double* r = &xi[3 * i];
                    double cr[3];
                    cr[0] = r[1] * ep[2] - r[2] * ep[1]; cr[1] = r[2] * ep[0] - r[0] * ep[2]; cr[2] = r[0] * ep[1] - r[1] * ep[0];
                    for (int c = 0; c < 3; c++) ep[c] += sq * cr[c];
                }
            }
            for (int i = 0; i < N; i++) {
                double* ep = &e[3 * i];
                double nn = sqrt(ep[0] * ep[0] + ep[1] * ep[1] + ep[2] * ep[2]);
                for (int c = 0; c < 3; c++) ep[c] /= nn;
            }
        }
        memcpy(s->Up, U, sizeof(double) * n3); memcpy(s->Wp, Om, sizeof(double) * n3);
        s->have_prev = 1;
    }
    save(s, nsteps, 1);
    double tot = fcm_wtime() - tstart;
    long ns = nsteps - it0;
    printf("done: %ld steps in %.2f s (%.4f s/step, %.2f s per time unit); solver %.2f (spread %.2f, fft %.2f, wall %.2f, interp %.2f), steric %.2f, diagnostics %.2f, save %.2f\n",
           ns, tot, ns ? tot / ns : 0.0, ns ? tot / (ns * dt) : 0.0, s->tm_solver, s->tm_sp, s->tm_fft, s->tm_wall, s->tm_int, s->tm_steric, s->tm_diag, s->tm_save);
    if (s->solver) { fcm_free(s->solver); free(s->solver); }
    if (s->hsolver) { slab_solver_free(s->hsolver); free(s->hsolver); }
    free(xi); free(sn); free(U); free(Om);
    free(s->X); free(s->e); free(s->Up); free(s->Wp); free(s->F); free(s->Tq); free(s->Fa); free(s->Ta); free(s->qa);
    free(s->Ua); free(s->Wa); free(s->Sa); free(s->Xa); free(s->ea); free(s->log); free(s->profs);
    free(s->snaps_path); free(s->run_path); free(s->state_path);
    return 0;
}

static int run_main(int argc, char** argv) {
    if (argc < 2) { fprintf(stderr, "usage: %s <input file> [key=value ...]\n", argv[0]); return 1; }
    Input in = {NULL, 0, 0};
    input_read(&in, argv[1]);
    for (int a = 2; a < argc; a++) {      // command-line overrides: key=value (e.g. threads=16 T=10)
        const char* e = strchr(argv[a], '=');
        if (!e) fcm_error("command-line argument '%s' is not key=value", argv[a]);
        char* k = xstrdup(argv[a]);
        k[e - argv[a]] = 0;
        input_set(&in, k, e + 1);
        free(k);
    }
    int nth = (int)input_int(&in, "threads", 0);
    if (nth > 0) omp_set_num_threads(nth);
#ifdef _OPENMP
    fftw_init_threads();
#endif
    fftw_mpi_init();
#ifdef _OPENMP
    fftw_plan_with_nthreads(omp_get_max_threads());
#endif
    const char* mode = input_str(&in, "mode", "run");
    int rc;
    if (!strcmp(mode, "velocities")) rc = mode_velocities(&in);
    else if (!strcmp(mode, "run")) rc = slab_run(&in);
    else fcm_error("unknown mode %s", mode);
    input_free(&in);
    return rc;
}

int main(int argc, char** argv) {
    int prov;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &prov);
    int rc = run_main(argc, argv);
    MPI_Finalize();
    return rc;
}
