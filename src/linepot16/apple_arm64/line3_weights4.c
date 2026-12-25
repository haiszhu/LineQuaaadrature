/* The uniform levels of order-4 edges, two targets per vector. */
#include <arm_neon.h>
#include <math.h>
#include <stdint.h>

typedef float64x2_t vec;

/* rfc(e,j) = 0..3 is the coarsest level, rfc+1 equal panels on the edge, whose
 * Bernstein ellipses exclude the root a+ib of the edge's linear part, else 4.
 * On p panels rho = rho0 exp(p b), b the size of the quadratic and cubic
 * Legendre coefficients over the linear one. coeff: 4 x 3 x edges. The
 * count(e) targets of edge e with rfc 4 go to list(:,e), from 0, and their
 * coordinates to xs(:,:,e). Returns 0. */
int linepot16_levels_gl4_r64(int64_t m, int64_t edges, const double *tx, const double *coeff,
                             double rho0, int64_t *rfc, int64_t *count, int64_t *list, double *xs)
{
    const vec one = vdupq_n_f64(1), half = vdupq_n_f64(0.5), quarter = vdupq_n_f64(0.25), third2 = vdupq_n_f64(2/3.);
    const vec p01 = {1, 2}, p23 = {3, 4};
    vec major[edges][2], minor[edges][2];
    double scale[edges];
    for (int64_t e = 0; e < edges; ++e) {
        const double *x = coeff+12*e, *y = x+4, *z = x+8, over = 1/(x[1]*x[1]+y[1]*y[1]+z[1]*z[1]);
        const vec bend = vsqrtq_f64(vdupq_n_f64((x[2]*x[2]+y[2]*y[2]+z[2]*z[2]+x[3]*x[3]+y[3]*y[3]+z[3]*z[3])*over));
        /* The ellipses are major d^2 + minor b^2 = 1, d = a - the panel's center:
         * major = 4 p^2/(rho+1/rho)^2, minor = 4 p^2/(rho-1/rho)^2. */
        for (int l = 0; l < 2; ++l) {
            const vec p = l ? p23 : p01, b = vmulq_f64(p, bend);
            const vec rho = vmulq_n_f64(vfmaq_f64(one, b, vfmaq_f64(one, b, vfmaq_n_f64(half, b, 1/6.))), rho0);
            const vec r2 = vmulq_f64(rho, rho), up = vaddq_f64(r2, one), down = vsubq_f64(r2, one);
            const vec sum = vmulq_f64(up, up), diff = vmulq_f64(down, down);
            const vec over2 = vdivq_f64(vmulq_n_f64(vmulq_f64(vmulq_f64(p, p), r2), 4), vmulq_f64(sum, diff));
            major[e][l] = vmulq_f64(diff, over2); minor[e][l] = vmulq_f64(sum, over2);
        }
        scale[e] = over;
    }
    for (int64_t e = 0; e < edges; ++e, coeff += 12, list += m, xs += 3*m) {
        const double *x = coeff, *y = coeff+4, *z = coeff+8, over = scale[e];
        const vec cx = vdupq_n_f64(x[0]), cy = vdupq_n_f64(y[0]), cz = vdupq_n_f64(z[0]);
        const vec ux = vdupq_n_f64(x[1]*over), uy = vdupq_n_f64(y[1]*over), uz = vdupq_n_f64(z[1]*over);
        int64_t n = 0;
        for (int64_t j = 0; j < m; j += 2) {
            const double *t0 = tx+3*j, *t1 = j+1 < m ? t0+3 : t0;
            const vec p = vld1q_f64(t0), q = vld1q_f64(t1);
            const vec dx = vsubq_f64(vzip1q_f64(p, q), cx), dy = vsubq_f64(vzip2q_f64(p, q), cy);
            const vec dz = vsubq_f64(vld1q_lane_f64(t1+2, vld1q_dup_f64(t0+2), 1), cz);
            /* a >= 0, as the panels lie symmetric, and the nearest centers */
            const vec a = vabsq_f64(vfmaq_f64(vfmaq_f64(vmulq_f64(dx, ux), dy, uy), dz, uz));
            const vec square = vfmaq_f64(vfmaq_f64(vmulq_f64(dx, dx), dy, dy), dz, dz);
            const vec b2 = vfmsq_f64(vmulq_n_f64(square, over), a, a);
            const vec d2 = vabdq_f64(a, half), d3 = vminq_f64(a, vabdq_f64(a, third2)), d4 = vabdq_f64(d2, quarter);
#define OUTSIDE(d, l) vcgeq_f64(vfmaq_laneq_f64(vmulq_laneq_f64(b2, minor[e][(l)/2], (l)%2), vmulq_f64(d, d), major[e][(l)/2], (l)%2), one)
            int64x2_t level = vbslq_s64(OUTSIDE(d4, 3), vdupq_n_s64(3), vdupq_n_s64(4));
            level = vbslq_s64(OUTSIDE(d3, 2), vdupq_n_s64(2), level);
            level = vbslq_s64(OUTSIDE(d2, 1), vdupq_n_s64(1), level);
            level = vbicq_s64(level, vreinterpretq_s64_u64(OUTSIDE(a, 0)));
#undef OUTSIDE
            const int64_t l0 = vgetq_lane_s64(level, 0), l1 = vgetq_lane_s64(level, 1);
            rfc[edges*j+e] = l0;
            list[n] = j; n += l0 >> 2;
            if (j+1 < m) { rfc[edges*(j+1)+e] = l1; list[n] = j+1; n += l1 >> 2; }
        }
        for (int64_t k = 0; k < n; ++k) {
            const double *t = tx+3*list[k];
            vst1q_f64(xs+3*k, vld1q_f64(t)); xs[3*k+2] = t[2];
        }
        count[e] = n;
    }
    return 0;
}
