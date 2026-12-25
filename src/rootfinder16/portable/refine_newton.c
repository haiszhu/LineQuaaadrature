/* One root of an order-16 edge: declined, and the plain code of rootfinder.f90 runs. */
#include <stdint.h>

int rootfinder16_refine_newton_r64(int64_t n, const double *xhat, const double *yhat,
                                   const double *zhat, double x0, double y0, double z0,
                                   double _Complex initial, double _Complex *root)
{
    (void)n; (void)xhat; (void)yhat; (void)zhat; (void)x0; (void)y0; (void)z0; (void)initial; (void)root;
    return 1;
}
