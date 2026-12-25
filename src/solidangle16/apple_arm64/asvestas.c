/* Each NEON lane follows one target on the same edge. Preserve the order
 * of nodes and compile without contraction to match the Fortran sums. */
#include <arm_neon.h>
#include <stdint.h>
#include "gather.h"

typedef float64x2_t vec;

/* rfc 0..3. Two independent pairs overlap the square roots and divisions. */
int solidangle16_asvestas_r64(int64_t m, int64_t n, const double *tx, const double *s,
        const double *wc, const double *q, const int64_t *route, int64_t stride,
        int64_t level, double *omega)
{
    for (int64_t j = 0; j < m; ) {
        int64_t ids[4];
        int count = gather(m, route, stride, level, &j, 4, ids);
        if (!count) break;
        vec x0[2], y0[2], z0[2], sum[2];
        for (int a = 0; a < 2; ++a) {
            int64_t i = ids[2*a], l = ids[2*a+1];
            x0[a] = (vec){tx[3*i],   tx[3*l]};
            y0[a] = (vec){tx[3*i+1], tx[3*l+1]};
            z0[a] = (vec){tx[3*i+2], tx[3*l+2]};
            sum[a] = (vec){omega[i], omega[l]};
        }
        for (int64_t k = 0; k < n; ++k) {
            #pragma clang loop unroll(full)
            for (int a = 0; a < 2; ++a) {
                vec x = s[3*k]-x0[a], y = s[3*k+1]-y0[a], z = s[3*k+2]-z0[a];
                vec r = vsqrtq_f64(x*x + y*y + z*z);
                vec num = x*wc[3*k] + y*wc[3*k+1] + z*wc[3*k+2];
                vec dot = x*q[0] + y*q[1] + z*q[2];
                sum[a] += num/(r*(r-dot));
            }
        }
        for (int i = 0; i < count; ++i) omega[ids[i]] = sum[i/2][i%2];
    }
    return 0;
}
