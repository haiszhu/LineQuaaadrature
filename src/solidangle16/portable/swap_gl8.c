/* The solid angle from order-8 edges: declined, and the plain code of asvestas_solid_angle.f90 runs. */
#include <complex.h>
#include <stdint.h>

int solidangle16_swap_gl8_r64(int64_t m, int64_t edges, const double *tx, const double *sx, int64_t stride_sx,
                              const double *ends, const int64_t *route, const double _Complex *seed, const double *a1,
                              const double *a2, const double *qhat, const double *t, const double *leg, const double *e1,
                              const double *lambda, double *ias)
{
    (void)m; (void)edges; (void)tx; (void)sx; (void)stride_sx; (void)ends; (void)route; (void)seed; (void)a1; (void)a2;
    (void)qhat; (void)t; (void)leg; (void)e1; (void)lambda; (void)ias;
    return 1;
}

int solidangle16_uniform_gl8_r64(int64_t m, int64_t edges, const double *tx, const int64_t *nq, const double *sx, const double *dx,
                                 const double *wparam, const int64_t *route, const double *a1, const double *a2,
                                 const double *qhat, double *ias)
{
    (void)m; (void)edges; (void)tx; (void)nq; (void)sx; (void)dx; (void)wparam; (void)route; (void)a1; (void)a2; (void)qhat; (void)ias;
    return 1;
}
