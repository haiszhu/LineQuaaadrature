/* The projected roots: declined, and the plain code of asvestas_solid_angle.f90 runs. */
#include <stdint.h>

int solidangle16_project_r64(int64_t m, int64_t n, const double *tx, const double *sx, int64_t stride,
                             const int64_t *route, const double _Complex *seed, const double *e1, const double *e2,
                             const double *leg, const double *first, const double *second, double _Complex *roots)
{
    (void)m; (void)n; (void)tx; (void)sx; (void)stride; (void)route; (void)seed; (void)e1; (void)e2; (void)leg;
    (void)first; (void)second; (void)roots;
    return 1;
}

int solidangle16_root_sums_r64(int64_t n, const double *tx, const double *sx, const double *e1, const double *e2,
                               const double *qhat, const double *dgamma, const double *beta, const double *t,
                               const double *w, const double *w1, const double *w12, const double *z, const double *root, double *sums)
{
    (void)n; (void)tx; (void)sx; (void)e1; (void)e2; (void)qhat; (void)dgamma; (void)beta; (void)t; (void)w; (void)w1; (void)w12;
    (void)z; (void)root; (void)sums;
    return 1;
}
