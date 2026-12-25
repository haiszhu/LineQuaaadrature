/* The solid angle from order-4 edges: no target is done here, and the plain code of asvestas_solid_angle.f90
 * takes them all. */
#include <complex.h>
#include <stdint.h>

int64_t solidangle16_swap_gl5_r64(int64_t m, int64_t edges, const double *tx, const double *sx,
        const double *deriv, const double *ends, const int64_t *rfc, const double _Complex *seed,
        const double *e1, const double *e2, const double *qhat, const double *tgl,
        const double *wgl, const double *w1, const int64_t *nq, const double *uniform, int64_t nm, double scale, double *moments, double *ias)
{
    (void)m; (void)edges; (void)tx; (void)sx; (void)deriv; (void)ends; (void)rfc; (void)seed; (void)e1; (void)e2; (void)qhat;
    (void)tgl; (void)wgl; (void)w1; (void)nq; (void)uniform; (void)nm; (void)scale; (void)moments; (void)ias;
    return 0;
}
