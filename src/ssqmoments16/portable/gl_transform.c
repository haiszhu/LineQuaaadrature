/* Moments to nodal weights: declined, and the plain code of gl_transform.f90 runs. */
#include <stdint.h>

int ssqmoments16_apply_gl_r64(int64_t n, const double *hi, const double *lo, double *moments)
{
    (void)n; (void)hi; (void)lo; (void)moments;
    return 1;
}

int ssqmoments16_apply_gl_one_r64(int64_t n, const double *hi, const double *lo, double *moments)
{
    (void)n; (void)hi; (void)lo; (void)moments;
    return 1;
}
