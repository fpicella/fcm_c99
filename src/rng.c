#include "rng.h"
#include <errno.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "util.h"

// MT19937-64: w = 64, n = 312, m = 156, r = 31, a = 0xb5026f5aa96619e9, (u, d) = (29, 0x5555555555555555),
// (s, b) = (17, 0x71d67fffeda60000), (t, c) = (37, 0xfff7eee000000000), l = 43, f = 6364136223846793005
#define MT64_M 156
#define MT64_UPPER 0xffffffff80000000ULL
#define MT64_LOWER 0x000000007fffffffULL

void mt64_seed(Mt64* r, uint64_t seed) {
    r->x[0] = seed;
    for (size_t i = 1; i < MT64_N; i++) {
        uint64_t x = r->x[i - 1];
        x ^= x >> 62;
        x *= 6364136223846793005ULL;
        x += i;
        r->x[i] = x;
    }
    r->p = MT64_N;
}

static void mt64_gen(Mt64* r) {
    const uint64_t a = 0xb5026f5aa96619e9ULL;
    uint64_t* x = r->x;
    size_t k;
    for (k = 0; k < MT64_N - MT64_M; k++) {
        uint64_t y = (x[k] & MT64_UPPER) | (x[k + 1] & MT64_LOWER);
        x[k] = x[k + MT64_M] ^ (y >> 1) ^ ((y & 1) ? a : 0);
    }
    for (; k < MT64_N - 1; k++) {
        uint64_t y = (x[k] & MT64_UPPER) | (x[k + 1] & MT64_LOWER);
        x[k] = x[k + MT64_M - MT64_N] ^ (y >> 1) ^ ((y & 1) ? a : 0);
    }
    uint64_t y = (x[MT64_N - 1] & MT64_UPPER) | (x[0] & MT64_LOWER);
    x[MT64_N - 1] = x[MT64_M - 1] ^ (y >> 1) ^ ((y & 1) ? a : 0);
    r->p = 0;
}

uint64_t mt64_next(Mt64* r) {
    if (r->p >= MT64_N) mt64_gen(r);
    uint64_t z = r->x[r->p++];
    z ^= (z >> 29) & 0x5555555555555555ULL;
    z ^= (z << 17) & 0x71d67fffeda60000ULL;
    z ^= (z << 37) & 0xfff7eee000000000ULL;
    z ^= z >> 43;
    return z;
}

// one draw divided by 2^64; a result rounded up to 1 is replaced by the largest double below 1
double rng_canonical(Mt64* r) {
    double v = (double)mt64_next(r) / 18446744073709551616.0;
    if (v >= 1.0) v = nextafter(1.0, 0.0);
    return v;
}

double rng_uniform(Mt64* r, double a, double b) { return (rng_canonical(r) * (b - a)) + a; }

void gauss_reset(Gauss* g) { g->saved_available = 0; g->saved = 0.0; }

double gauss_next(Gauss* g, Mt64* r) {
    double ret;
    if (g->saved_available) {
        g->saved_available = 0;
        ret = g->saved;
    } else {
        double x, y, r2;
        do {
            x = 2.0 * rng_canonical(r) - 1.0;
            y = 2.0 * rng_canonical(r) - 1.0;
            r2 = x * x + y * y;
        } while (r2 > 1.0 || r2 == 0.0);
        const double mult = sqrt(-2 * log(r2) / r2);
        g->saved = x * mult;
        g->saved_available = 1;
        ret = y * mult;
    }
    return ret * 1.0 + 0.0;           // stddev 1, mean 0
}

char* rng_state_text(const Mt64* r, const Gauss* g) {
    // 312 words and the index (decimal), then mean, stddev, flag and saved value (%.17e, 17 significant digits)
    size_t cap = 21 * (MT64_N + 1) + 128, l = 0;
    char* s = (char*)xmalloc(cap);
    for (size_t i = 0; i < MT64_N; i++) l += (size_t)sprintf(s + l, "%llu ", (unsigned long long)r->x[i]);
    l += (size_t)sprintf(s + l, "%llu %.17e %.17e %d", (unsigned long long)r->p, 0.0, 1.0, g->saved_available ? 1 : 0);
    if (g->saved_available) sprintf(s + l, " %.17e", g->saved);
    return s;
}

int rng_state_parse(Mt64* r, Gauss* g, const char* text, size_t n) {
    char* s = (char*)xmalloc(n + 1);
    memcpy(s, text, n); s[n] = 0;
    char* c = s;
    char* e;
    int ok = 1;
    errno = 0;
    for (size_t i = 0; ok && i < MT64_N; i++) { r->x[i] = (uint64_t)strtoull(c, &e, 10); ok = (e != c); c = e; }
    unsigned long long p = ok ? strtoull(c, &e, 10) : 0;
    if (ok) { ok = (e != c && p <= MT64_N && errno == 0); c = e; }
    double mean = 0, sd = 1;
    if (ok) { mean = strtod(c, &e); ok = (e != c); c = e; }
    if (ok) { sd = strtod(c, &e); ok = (e != c); c = e; }
    long avail = 0;
    if (ok) { avail = strtol(c, &e, 10); ok = (e != c && (avail == 0 || avail == 1)); c = e; }
    double saved = 0;
    if (ok && avail) { saved = strtod(c, &e); ok = (e != c); c = e; }
    ok = ok && mean == 0.0 && sd == 1.0;
    if (ok) { r->p = (size_t)p; g->saved_available = (int)avail; g->saved = saved; }
    free(s);
    return ok ? 0 : -1;
}
