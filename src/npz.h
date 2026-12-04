/* Minimal .npy / .npz reader and writer (numpy-compatible), so the code reads and writes the same run.npz /
   state.npz files as slab.py. Writer: stored or deflated zip entries (zlib), no zip64. Reader: stored or deflated
   entries, zip64 sizes/offsets (as numpy's np.savez writes them). */
#ifndef FCM_NPZ_H
#define FCM_NPZ_H
#include <stddef.h>
#include <stdint.h>

#define NPY_MAXDIM 8

typedef struct {
    char descr[32];                  /* "<f8", "<f4", "<i8", "|u1", "<U12", ... */
    int ndim;                        /* 0 = 0-d */
    size_t shape[NPY_MAXDIM];
    size_t nbytes;
    const void* data;                /* raw little-endian bytes, C order */
} NpyArray;

size_t npy_size(const NpyArray* a);              /* number of elements (1 for a 0-d array) */
double npy_scalar(const NpyArray* a);            /* 0-d (or first element) as double */
double* npy_to_double(const NpyArray* a);        /* all elements as doubles; free() it */

/* arrays to write, pointing to the caller's data (not copied; it must live until npz_write returns) */
NpyArray npy_f8(int ndim, const size_t* shape, const double* p);
NpyArray npy_f4(int ndim, const size_t* shape, const float* p);
NpyArray npy_i8(int ndim, const size_t* shape, const int64_t* p);
NpyArray npy_u1(int ndim, const size_t* shape, const uint8_t* p);

typedef struct {
    const char* name;
    NpyArray a;
} NpzItem;

/* Write a .npz (zip of .npy) through path.tmp, renamed at the end. compress = deflate (like np.savez_compressed),
   else stored (np.savez). */
void npz_write(const char* path, const NpzItem* items, int n, int compress);

typedef struct {
    int n;
    char** names;                    /* without the .npy suffix */
    NpyArray* arrays;
    void** bufs;                     /* owned data of each entry */
    char* path;
} Npz;

void npz_read(Npz* z, const char* path);
const NpyArray* npz_find(const Npz* z, const char* name);   /* NULL if absent */
const NpyArray* npz_get(const Npz* z, const char* name);    /* stops with an error if absent */
void npz_free(Npz* z);

#endif
