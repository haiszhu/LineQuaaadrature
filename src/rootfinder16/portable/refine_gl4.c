/* The roots of order-4 edges: no pair is done here, and the plain code of rootfinder.f90 takes them all. */
#include <complex.h>
#include <stdint.h>

int32_t rootfinder16_refine_gl4_r64(int64_t m, const double *tx, int64_t edges, const double *coeff,
                                    double tol, double _Complex *troot, int64_t *flags)
{
    (void)tx; (void)coeff; (void)tol; (void)troot;
    for (int64_t k = 0; k < m*edges; ++k) flags[k] = 0;
    return 1;
}
