/* Moments and weights near the roots: declined, and the plain code of the top files runs. */
#include <stdint.h>

int ssqmoments16_single_nearby_r64(int64_t n, double a, double b, double *i1, double *i3, double *i5, int max_power,
                                   double *i7)
{
    (void)n; (void)a; (void)b; (void)i1; (void)i3; (void)i5; (void)max_power; (void)i7;
    return 1;
}

int ssqmoments16_dual_nearby_r64(int64_t n, double a, double b, double p, double q, double *i12, double *i1)
{
    (void)n; (void)a; (void)b; (void)p; (void)q; (void)i12; (void)i1;
    return 1;
}

int ssqmoments16_single_weights_r64(int64_t n, int64_t count, const double _Complex *z, const double *t,
                                    const double *hi, const double *lo, int max_power,
                                    double *w1, double *w3, int *done, double _Complex *c)
{
    (void)n; (void)z; (void)t; (void)hi; (void)lo; (void)max_power; (void)w1; (void)w3; (void)c;
    for (int64_t j = 0; j < count; ++j) done[j] = 0;
    return 1;
}

int ssqmoments16_dual_weights_r64(int64_t n, int64_t count, const double _Complex *z, const double _Complex *w,
                                  const double *hi, const double *lo, double *weights, int *done)
{
    (void)n; (void)z; (void)w; (void)hi; (void)lo; (void)weights;
    for (int64_t j = 0; j < count; ++j) done[j] = 0;
    return 1;
}
