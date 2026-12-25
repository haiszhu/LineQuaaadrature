/* The uniform levels: declined, and the plain code of line3_weights.f90 runs. */
#include <stdint.h>

int linepot16_uniform_r64(int64_t n, int64_t nref, int64_t batch, int64_t stride,
                          const double *sx, const double *wparam, const double *packed_p, const double *sx0,
                          const double *tx, const int64_t *ids, int64_t max_power,
                          double *w1, double *w3, double *w5, double *e1, double *e3, double *e5, double *work,
                          double *w7, double *e7)
{
    (void)n; (void)nref; (void)batch; (void)stride; (void)sx; (void)wparam; (void)packed_p; (void)sx0; (void)tx;
    (void)ids; (void)max_power; (void)w1; (void)w3; (void)w5; (void)e1; (void)e3; (void)e5; (void)work; (void)w7;
    (void)e7;
    return 1;
}
