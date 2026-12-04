#include "npz.h"
#include <ctype.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <zlib.h>
#include "util.h"

// ---------------------------------------------------------------- arrays
size_t npy_size(const NpyArray* a) {
    size_t n = 1;
    for (int i = 0; i < a->ndim; i++) n *= a->shape[i];
    return n;
}

static size_t npy_elsize(const char* descr) {
    if (!strcmp(descr, "<f8") || !strcmp(descr, "<i8")) return 8;
    if (!strcmp(descr, "<f4") || !strcmp(descr, "<i4")) return 4;
    return 0;
}

// element i as double (descr "<f8", "<f4", "<i8" or "<i4"; memcpy: the data need not be aligned)
static double npy_get(const NpyArray* a, size_t i) {
    const char* p = (const char*)a->data;
    if (!strcmp(a->descr, "<f8")) { double v; memcpy(&v, p + 8 * i, 8); return v; }
    if (!strcmp(a->descr, "<f4")) { float v; memcpy(&v, p + 4 * i, 4); return v; }
    if (!strcmp(a->descr, "<i8")) { int64_t v; memcpy(&v, p + 8 * i, 8); return (double)v; }
    { int32_t v; memcpy(&v, p + 4 * i, 4); return (double)v; }
}

double npy_scalar(const NpyArray* a) {
    size_t es = npy_elsize(a->descr);
    if (!es) fcm_error("npz: unsupported scalar dtype %s", a->descr);
    if (a->nbytes < es) fcm_error("npz: empty array");
    return npy_get(a, 0);
}

double* npy_to_double(const NpyArray* a) {
    size_t n = npy_size(a), es = npy_elsize(a->descr);
    if (!es) fcm_error("npz: unsupported dtype %s", a->descr);
    if (a->nbytes < n * es) fcm_error("npz: array data shorter than its shape");
    double* v = (double*)xmalloc(sizeof(double) * n);
    for (size_t i = 0; i < n; i++) v[i] = npy_get(a, i);
    return v;
}

static NpyArray npy_view(const char* descr, size_t elsize, int ndim, const size_t* shape, const void* data) {
    NpyArray a;
    memset(&a, 0, sizeof a);
    strcpy(a.descr, descr);
    a.ndim = ndim;
    for (int i = 0; i < ndim; i++) a.shape[i] = shape[i];
    a.nbytes = npy_size(&a) * elsize;
    a.data = data;
    return a;
}
NpyArray npy_f8(int ndim, const size_t* shape, const double* p) { return npy_view("<f8", 8, ndim, shape, p); }
NpyArray npy_f4(int ndim, const size_t* shape, const float* p) { return npy_view("<f4", 4, ndim, shape, p); }
NpyArray npy_i8(int ndim, const size_t* shape, const int64_t* p) { return npy_view("<i8", 8, ndim, shape, p); }
NpyArray npy_u1(int ndim, const size_t* shape, const uint8_t* p) { return npy_view("|u1", 1, ndim, shape, p); }

// npy header (version 1.0), padded so that the data start at a multiple of 64 bytes; returns its length
static size_t npy_header(const NpyArray* a, char* out, size_t cap) {
    char sh[256], hd[512];
    size_t l = 0;
    sh[l++] = '(';
    for (int i = 0; i < a->ndim; i++)
        l += (size_t)sprintf(sh + l, "%zu%s", a->shape[i], a->ndim == 1 ? "," : (i + 1 < a->ndim ? ", " : ""));
    sh[l++] = ')'; sh[l] = 0;
    int k = sprintf(hd, "{'descr': '%s', 'fortran_order': False, 'shape': %s, }", a->descr, sh);
    size_t tot = 10 + (size_t)k + 1, pad = (64 - tot % 64) % 64;
    size_t hl = (size_t)k + pad + 1;
    if (10 + hl > cap) fcm_error("npz: header too long");
    memcpy(out, "\x93NUMPY", 6);
    out[6] = 1; out[7] = 0;
    out[8] = (char)(hl & 0xff); out[9] = (char)(hl >> 8);
    memcpy(out + 10, hd, (size_t)k);
    memset(out + 10 + k, ' ', pad);
    out[10 + hl - 1] = '\n';
    return 10 + hl;
}

// ---------------------------------------------------------------- writer
static void put16(unsigned char* p, unsigned v) { p[0] = (unsigned char)(v & 0xff); p[1] = (unsigned char)((v >> 8) & 0xff); }
static void put32(unsigned char* p, uint32_t v) { for (int i = 0; i < 4; i++) p[i] = (unsigned char)((v >> (8 * i)) & 0xff); }

static void wr(FILE* f, const void* p, size_t n, const char* tmp) {
    if (n && fwrite(p, 1, n, f) != n) fcm_error("npz: write error on %s", tmp);
}

void npz_write(const char* path, const NpzItem* items, int n, int compress) {
    size_t lp = strlen(path);
    char* tmp = (char*)xmalloc(lp + 5);
    memcpy(tmp, path, lp); memcpy(tmp + lp, ".tmp", 5);
    FILE* f = fopen(tmp, "wb");
    if (!f) fcm_error("npz: cannot write %s", tmp);
    unsigned char* central = NULL;
    size_t ncentral = 0;
    uint64_t offset = 0;
    unsigned char* zbuf = compress ? (unsigned char*)xmalloc(1 << 20) : NULL;
    for (int it = 0; it < n; it++) {
        const NpyArray* a = &items[it].a;
        size_t nl = strlen(items[it].name) + 4;
        char* name = (char*)xmalloc(nl + 1);
        sprintf(name, "%s.npy", items[it].name);
        char hdr[1024];
        size_t hlen = npy_header(a, hdr, sizeof hdr);
        uint64_t usize = hlen + a->nbytes, csize = 0;
        uint32_t crc = (uint32_t)crc32(0L, (const Bytef*)hdr, (uInt)hlen);
        {   // crc of the data, in pieces of at most 1 GB (uInt lengths)
            const unsigned char* p = (const unsigned char*)a->data;
            size_t left = a->nbytes;
            while (left) { size_t c = left < (1u << 30) ? left : (1u << 30); crc = (uint32_t)crc32(crc, p, (uInt)c); p += c; left -= c; }
        }
        unsigned method = compress ? 8 : 0;
        unsigned char lh[30];
        put32(lh, 0x04034b50); put16(lh + 4, 20); put16(lh + 6, 0); put16(lh + 8, method); put16(lh + 10, 0); put16(lh + 12, 0x21);
        put32(lh + 14, crc); put32(lh + 18, 0); put32(lh + 22, (uint32_t)usize);   // compressed size patched below
        put16(lh + 26, (unsigned)strlen(name)); put16(lh + 28, 0);
        long lhpos = ftell(f);
        wr(f, lh, 30, tmp); wr(f, name, strlen(name), tmp);
        if (!compress) {
            wr(f, hdr, hlen, tmp); wr(f, a->data, a->nbytes, tmp);
            csize = usize;
        } else {
            z_stream zs;
            memset(&zs, 0, sizeof zs);
            if (deflateInit2(&zs, 6, Z_DEFLATED, -15, 8, Z_DEFAULT_STRATEGY) != Z_OK) fcm_error("npz: deflateInit failed");
            const unsigned char* pieces[2] = {(const unsigned char*)hdr, (const unsigned char*)a->data};
            size_t lens[2] = {hlen, a->nbytes};
            for (int pc = 0; pc < 2; pc++) {
                const unsigned char* p = pieces[pc];
                size_t left = lens[pc];
                int last = (pc == 1);
                do {
                    size_t c = left < (1u << 30) ? left : (1u << 30);
                    zs.next_in = (Bytef*)p; zs.avail_in = (uInt)c;
                    p += c; left -= c;
                    int flush = (last && left == 0) ? Z_FINISH : Z_NO_FLUSH;
                    int r;
                    do {
                        zs.next_out = zbuf; zs.avail_out = 1 << 20;
                        r = deflate(&zs, flush);
                        if (r == Z_STREAM_ERROR) fcm_error("npz: deflate failed");
                        wr(f, zbuf, (size_t)((1 << 20) - zs.avail_out), tmp);
                    } while (zs.avail_out == 0 || (flush == Z_FINISH && r != Z_STREAM_END));
                } while (left);
            }
            csize = zs.total_out;
            deflateEnd(&zs);
        }
        if (csize >= 0xffffffffULL || usize >= 0xffffffffULL || offset >= 0xffffffffULL)
            fcm_error("npz: entry %s of %s too large (no zip64 writer)", name, path);
        unsigned char cs[4];
        put32(cs, (uint32_t)csize);
        if (fseek(f, lhpos + 18, SEEK_SET) != 0) fcm_error("npz: seek error on %s", tmp);
        wr(f, cs, 4, tmp);
        if (fseek(f, 0, SEEK_END) != 0) fcm_error("npz: seek error on %s", tmp);
        unsigned char ch[46];
        put32(ch, 0x02014b50); put16(ch + 4, 20); put16(ch + 6, 20); put16(ch + 8, 0); put16(ch + 10, method); put16(ch + 12, 0);
        put16(ch + 14, 0x21); put32(ch + 16, crc); put32(ch + 20, (uint32_t)csize); put32(ch + 24, (uint32_t)usize);
        put16(ch + 28, (unsigned)strlen(name)); put16(ch + 30, 0); put16(ch + 32, 0); put16(ch + 34, 0); put16(ch + 36, 0);
        put32(ch + 38, 0x81a40000u); put32(ch + 42, (uint32_t)offset);
        central = (unsigned char*)xrealloc(central, ncentral + 46 + strlen(name));
        memcpy(central + ncentral, ch, 46); memcpy(central + ncentral + 46, name, strlen(name));
        ncentral += 46 + strlen(name);
        offset += 30 + strlen(name) + csize;
        free(name);
    }
    unsigned char eo[22];
    put32(eo, 0x06054b50); put16(eo + 4, 0); put16(eo + 6, 0); put16(eo + 8, (unsigned)n); put16(eo + 10, (unsigned)n);
    put32(eo + 12, (uint32_t)ncentral); put32(eo + 16, (uint32_t)offset); put16(eo + 20, 0);
    wr(f, central, ncentral, tmp); wr(f, eo, 22, tmp);
    if (fclose(f) != 0) fcm_error("npz: write error on %s", tmp);
    if (rename(tmp, path) != 0) fcm_error("npz: cannot rename %s", tmp);
    free(central); free(zbuf); free(tmp);
}

// ---------------------------------------------------------------- reader
static uint64_t rd(const unsigned char* p, int n) { uint64_t v = 0; for (int i = n - 1; i >= 0; i--) v = (v << 8) | p[i]; return v; }

// parse one .npy entry; the array points into buf (which the caller keeps)
static NpyArray parse_npy(const char* p, size_t n, const char* path) {
    NpyArray a;
    memset(&a, 0, sizeof a);
    if (n < 10 || memcmp(p, "\x93NUMPY", 6) != 0) fcm_error("npz: not an npy entry in %s", path);
    int major = (unsigned char)p[6];
    size_t hl, off;
    if (major == 1) { hl = (unsigned char)p[8] | ((size_t)(unsigned char)p[9] << 8); off = 10; }
    else {
        if (n < 12) fcm_error("npz: truncated npy entry in %s", path);
        hl = (unsigned char)p[8] | ((size_t)(unsigned char)p[9] << 8) | ((size_t)(unsigned char)p[10] << 16) | ((size_t)(unsigned char)p[11] << 24);
        off = 12;
    }
    if (off + hl > n) fcm_error("npz: truncated npy header in %s", path);
    char* hd = (char*)xmalloc(hl + 1);
    memcpy(hd, p + off, hl); hd[hl] = 0;
    const char* d0 = strstr(hd, "'descr'");
    const char* c0 = d0 ? strchr(d0, ':') : NULL;
    const char* q1 = c0 ? strchr(c0 + 1, '\'') : NULL;
    const char* q2 = q1 ? strchr(q1 + 1, '\'') : NULL;
    if (!q2 || (size_t)(q2 - q1 - 1) >= sizeof a.descr) fcm_error("npz: bad npy header in %s", path);
    memcpy(a.descr, q1 + 1, (size_t)(q2 - q1 - 1));
    if (strstr(hd, "'fortran_order': True")) fcm_error("npz: fortran order not supported");
    const char* s0 = strstr(hd, "'shape'");
    s0 = s0 ? strchr(s0, '(') : NULL;
    const char* s1 = s0 ? strchr(s0, ')') : NULL;
    if (!s1) fcm_error("npz: bad npy header in %s", path);
    for (const char* c = s0 + 1; c < s1;) {
        while (c < s1 && !isdigit((unsigned char)*c)) c++;
        if (c >= s1) break;
        if (a.ndim == NPY_MAXDIM) fcm_error("npz: too many dimensions in %s", path);
        a.shape[a.ndim++] = (size_t)strtoull(c, NULL, 10);
        while (c < s1 && isdigit((unsigned char)*c)) c++;
    }
    free(hd);
    a.data = p + off + hl;
    a.nbytes = n - off - hl;
    return a;
}

void npz_read(Npz* z, const char* path) {
    memset(z, 0, sizeof *z);
    z->path = (char*)xmalloc(strlen(path) + 1);
    strcpy(z->path, path);
    FILE* f = fopen(path, "rb");
    if (!f) fcm_error("npz: cannot open %s", path);
    fseek(f, 0, SEEK_END); long sz = ftell(f); fseek(f, 0, SEEK_SET);
    if (sz < 22) { fclose(f); fcm_error("npz: no end of central directory in %s", path); }
    unsigned char* b = (unsigned char*)xmalloc((size_t)sz);
    if (fread(b, 1, (size_t)sz, f) != (size_t)sz) { fclose(f); fcm_error("npz: read error %s", path); }
    fclose(f);
    const uint64_t usz = (uint64_t)sz;
#define NEED(off, len) do { if ((uint64_t)(off) + (uint64_t)(len) > usz) fcm_error("npz: corrupt zip file %s", path); } while (0)
    long e = sz - 22;
    while (e >= 0 && rd(&b[e], 4) != 0x06054b50) e--;
    if (e < 0) fcm_error("npz: no end of central directory in %s", path);
    uint64_t cnt = rd(&b[e + 10], 2), cdoff = rd(&b[e + 16], 4);
    if (cdoff == 0xffffffffULL || cnt == 0xffff) {   // zip64 end of central directory
        long l = e - 20;
        if (l >= 0 && rd(&b[l], 4) == 0x07064b50) {
            uint64_t z64 = rd(&b[l + 8], 8);
            NEED(z64, 56);
            cnt = rd(&b[z64 + 32], 8); cdoff = rd(&b[z64 + 48], 8);
        }
    }
    z->names = (char**)xcalloc((size_t)cnt, sizeof(char*));
    z->arrays = (NpyArray*)xcalloc((size_t)cnt, sizeof(NpyArray));
    z->bufs = (void**)xcalloc((size_t)cnt, sizeof(void*));
    uint64_t p = cdoff;
    for (uint64_t k = 0; k < cnt; k++) {
        NEED(p, 46);
        if (rd(&b[p], 4) != 0x02014b50) fcm_error("npz: bad central header in %s", path);
        int method = (int)rd(&b[p + 10], 2);
        uint64_t csize = rd(&b[p + 20], 4), usize = rd(&b[p + 24], 4);
        int nl = (int)rd(&b[p + 28], 2), xl = (int)rd(&b[p + 30], 2), cl = (int)rd(&b[p + 32], 2);
        uint64_t loff = rd(&b[p + 42], 4);
        NEED(p + 46, nl + xl + cl);
        char* name = (char*)xmalloc((size_t)nl + 1);
        memcpy(name, &b[p + 46], (size_t)nl); name[nl] = 0;
        uint64_t x = p + 46 + nl, xe = x + xl;
        while (x + 4 <= xe) {                         // zip64 extra field
            int id = (int)rd(&b[x], 2), len = (int)rd(&b[x + 2], 2);
            uint64_t q = x + 4;
            if (id == 1) {
                if (usize == 0xffffffffULL) { usize = rd(&b[q], 8); q += 8; }
                if (csize == 0xffffffffULL) { csize = rd(&b[q], 8); q += 8; }
                if (loff == 0xffffffffULL) { loff = rd(&b[q], 8); q += 8; }
            }
            x += 4 + len;
        }
        p = xe + cl;
        NEED(loff, 30);
        uint64_t data = loff + 30 + rd(&b[loff + 26], 2) + rd(&b[loff + 28], 2);
        char* raw = (char*)xmalloc((size_t)usize);
        if (method == 0) { NEED(data, usize); memcpy(raw, &b[data], (size_t)usize); }
        else if (method == 8) {
            NEED(data, csize);
            z_stream zs;
            memset(&zs, 0, sizeof zs);
            inflateInit2(&zs, -15);
            const unsigned char* in = &b[data];
            uint64_t inleft = csize, outleft = usize;
            char* out = raw;
            int r = Z_OK;
            while (r == Z_OK) {                       // pieces of at most 1 GB (uInt lengths)
                if (!zs.avail_in && inleft) { uInt c = (uInt)(inleft < (1u << 30) ? inleft : (1u << 30)); zs.next_in = (Bytef*)in; zs.avail_in = c; in += c; inleft -= c; }
                if (!zs.avail_out && outleft) { uInt c = (uInt)(outleft < (1u << 30) ? outleft : (1u << 30)); zs.next_out = (Bytef*)out; zs.avail_out = c; out += c; outleft -= c; }
                r = inflate(&zs, Z_NO_FLUSH);
                if (r == Z_BUF_ERROR && (inleft || outleft)) r = Z_OK;
            }
            inflateEnd(&zs);
            if (r != Z_STREAM_END) fcm_error("npz: inflate failed for %s", name);
        } else fcm_error("npz: unsupported compression in %s", path);
        size_t ln = strlen(name);
        if (ln > 4 && !strcmp(name + ln - 4, ".npy")) name[ln - 4] = 0;
        z->names[k] = name;
        z->bufs[k] = raw;
        z->arrays[k] = parse_npy(raw, (size_t)usize, path);
        z->n++;
    }
#undef NEED
    free(b);
}

const NpyArray* npz_find(const Npz* z, const char* name) {
    for (int k = z->n - 1; k >= 0; k--)          // the last entry of a name wins
        if (!strcmp(z->names[k], name)) return &z->arrays[k];
    return NULL;
}

const NpyArray* npz_get(const Npz* z, const char* name) {
    const NpyArray* a = npz_find(z, name);
    if (!a) fcm_error("npz: no array '%s' in %s", name, z->path);
    return a;
}

void npz_free(Npz* z) {
    for (int k = 0; k < z->n; k++) { free(z->names[k]); free(z->bufs[k]); }
    free(z->names); free(z->arrays); free(z->bufs); free(z->path);
    memset(z, 0, sizeof *z);
}
