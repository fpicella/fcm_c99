/* Random numbers:
     Mt64   = the 64-bit Mersenne Twister MT19937-64 (Nishimura 2000),
     rng_canonical = one 64-bit draw / 2^64, in [0, 1),
     rng_uniform   = a + (b - a) rng_canonical, in [a, b),
     Gauss  = standard normal variates by Marsaglia's polar method, the second value of each pair kept for the
              next call.
   The state is saved as text (state.npz entry rng_state; older checkpoints call it rng_cpp, which is read too), so
   that a resumed run continues the same sequence. */
#ifndef FCM_RNG_H
#define FCM_RNG_H
#include <stddef.h>
#include <stdint.h>

#define MT64_N 312

typedef struct {
    uint64_t x[MT64_N];
    size_t p;
} Mt64;

typedef struct {
    int saved_available;
    double saved;
} Gauss;

void mt64_seed(Mt64* r, uint64_t seed);
uint64_t mt64_next(Mt64* r);
double rng_canonical(Mt64* r);                    /* [0, 1) */
double rng_uniform(Mt64* r, double a, double b);  /* [a, b) */
void gauss_reset(Gauss* g);
double gauss_next(Gauss* g, Mt64* r);             /* standard normal */

/* state as text: the 312 words and the index of the generator, then the state of Gauss; malloc'd, NUL-terminated */
char* rng_state_text(const Mt64* r, const Gauss* g);
/* parse that text (n bytes, not necessarily NUL-terminated); returns 0 on success */
int rng_state_parse(Mt64* r, Gauss* g, const char* text, size_t n);

#endif
