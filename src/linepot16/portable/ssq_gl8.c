/* The weights of order-8 edges: declined, and the plain code of line3_weights.f90 runs. */
#include <complex.h>
#include <stdint.h>

int linepot16_ssq_gl8_r64(int64_t m, const double *tx, const double *sx, int64_t edges, const int64_t *nq, double rho,
                          const double *t, const double *hi, const int64_t *flags, int64_t *route, double _Complex *z,
                          double *e1, int64_t powers, double _Complex *c, double *lambda)
{
    (void)m; (void)tx; (void)sx; (void)edges; (void)nq; (void)rho; (void)t; (void)hi; (void)flags; (void)route; (void)z;
    (void)e1; (void)powers; (void)c; (void)lambda;
    return 1;
}

int linepot16_line3_uniform_gl8_r64(int64_t m, const double *tx, int64_t edges, const int64_t *route, const int64_t *nq,
                                    const double *sx, const double *wparam, const double *p, int64_t powers, double *e1,
                                    double *e3, double *e5)
{
    (void)m; (void)tx; (void)edges; (void)route; (void)nq; (void)sx; (void)wparam; (void)p; (void)powers; (void)e1; (void)e3; (void)e5;
    return 1;
}
