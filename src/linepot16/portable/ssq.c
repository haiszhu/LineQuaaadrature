/* The roots and the scaling of the swap: declined, and the plain code of line3_weights.f90 runs. */
#include <stdint.h>

int linepot16_polish_r64(int64_t n, int64_t count, const double *tx, const double *sx, const int64_t (*ids)[2],
                         const double *gl, const double *lambda, double _Complex *z)
{
    (void)n; (void)count; (void)tx; (void)sx; (void)ids; (void)gl; (void)lambda; (void)z;
    return 1;
}

int linepot16_ssq_scale_r64(int64_t n, const double *tx, const double *sx,
                            const double *w1, const double *w3, const double *w5, double *e1, double *e3,
                            double *e5, const double *w7, double *e7)
{
    (void)n; (void)tx; (void)sx; (void)w1; (void)w3; (void)w5; (void)e1; (void)e3; (void)e5; (void)w7; (void)e7;
    return 1;
}
