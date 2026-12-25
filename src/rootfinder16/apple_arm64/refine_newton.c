#include <arm_neon.h>
#include <complex.h>
#include <float.h>
#include <stdint.h>

#define LEGENDRE_STEP(k) { (2*(k)+1)/((k)+1.0), -(k)/((k)+1.0) }
static const double legendre[22][2] = {
    LEGENDRE_STEP(1), LEGENDRE_STEP(2), LEGENDRE_STEP(3), LEGENDRE_STEP(4),
    LEGENDRE_STEP(5), LEGENDRE_STEP(6), LEGENDRE_STEP(7), LEGENDRE_STEP(8),
    LEGENDRE_STEP(9), LEGENDRE_STEP(10), LEGENDRE_STEP(11), LEGENDRE_STEP(12),
    LEGENDRE_STEP(13), LEGENDRE_STEP(14), LEGENDRE_STEP(15), LEGENDRE_STEP(16),
    LEGENDRE_STEP(17), LEGENDRE_STEP(18), LEGENDRE_STEP(19), LEGENDRE_STEP(20),
    LEGENDRE_STEP(21), LEGENDRE_STEP(22)
};
#undef LEGENDRE_STEP

/* Re and Im of one complex value occupy the two FP64 lanes. */
static inline float64x2_t complex_mul(float64x2_t a, float64x2_t b)
{
    const float64x2_t rotate_sign = {-1.0, 1.0};
    float64x2_t rotated = vextq_f64(a, a, 1);
    return vfmaq_f64(vmulq_laneq_f64(a, b, 0), rotated,
                    vmulq_laneq_f64(rotate_sign, b, 1));
}

int rootfinder16_refine_newton_r64(int64_t n, const double *xhat, const double *yhat,
                                   const double *zhat, double x0, double y0, double z0,
                                   double _Complex initial, double _Complex *root)
{
    if (n != 16 && n != 24) return 1;
    const float64x2_t one = {1, 0}, zero = {0, 0}, rotate_sign = {-1, 1};
    const float64x2_t target_x = {x0, 0}, target_y = {y0, 0}, target_z = {z0, 0};
    float64x2_t t = {creal(initial), cimag(initial)};
    const double tol = 1e-15;
    for (int iter = 0; iter < 20; ++iter) {
        float64x2_t p0 = one, p1 = t, d0 = zero, d1 = one;
        float64x2_t x = {xhat[0], 0}, y = {yhat[0], 0}, z = {zhat[0], 0};
        float64x2_t xp = {xhat[1], 0}, yp = {yhat[1], 0}, zp = {zhat[1], 0};
        float64x2_t t_real = vdupq_laneq_f64(t,0);
        float64x2_t t_imag_sign = vmulq_laneq_f64(rotate_sign,t,1);

        x = vfmaq_n_f64(x,t,xhat[1]);
        y = vfmaq_n_f64(y,t,yhat[1]);
        z = vfmaq_n_f64(z,t,zhat[1]);

        for (int64_t k = 2; k < n; ++k) {
            const double alpha = legendre[k-2][0], beta = legendre[k-2][1];
            /* Form alpha*t before P and P' enter their dependent FMAs. */
            float64x2_t ar = vmulq_n_f64(t_real,alpha);
            float64x2_t ai = vmulq_n_f64(t_imag_sign,alpha);
            float64x2_t p2 = vfmaq_f64(vmulq_n_f64(p0,beta),p1,ar);
            float64x2_t d2 = vfmaq_n_f64(vmulq_n_f64(d0,beta),p1,alpha);
            p2 = vfmaq_f64(p2,vextq_f64(p1,p1,1),ai);
            d2 = vfmaq_f64(d2,d1,ar);
            d2 = vfmaq_f64(d2,vextq_f64(d1,d1,1),ai);
            x = vfmaq_n_f64(x,p2,xhat[k]);
            y = vfmaq_n_f64(y,p2,yhat[k]);
            z = vfmaq_n_f64(z,p2,zhat[k]);
            xp = vfmaq_n_f64(xp,d2,xhat[k]);
            yp = vfmaq_n_f64(yp,d2,yhat[k]);
            zp = vfmaq_n_f64(zp,d2,zhat[k]);

            p0 = p1;
            p1 = p2;
            d0 = d1;
            d1 = d2;
        }

        x = vsubq_f64(x,target_x);
        y = vsubq_f64(y,target_y);
        z = vsubq_f64(z,target_z);
        float64x2_t f = vaddq_f64(vaddq_f64(complex_mul(x,x),complex_mul(y,y)),
                                 complex_mul(z,z));
        /* fp = F'/2. Scale its conjugate before multiplying by -F. */
        float64x2_t fp = vaddq_f64(vaddq_f64(complex_mul(x,xp),complex_mul(y,yp)),
                                  complex_mul(z,zp));
        double den = vaddvq_f64(vmulq_f64(fp,fp));
        /* Leave extreme scales and non-finite denominators to Fortran. */
        if (!(den > DBL_MIN && den < DBL_MAX/4)) return 1;
        float64x2_t inverse = vmulq_n_f64(vmulq_f64(fp,rotate_sign),0.5/den);
        float64x2_t dt = complex_mul(f,inverse);
        t = vaddq_f64(t,dt);
        if (vaddvq_f64(vmulq_f64(dt,dt)) < tol*tol) {
            __real__ *root = vgetq_lane_f64(t,0);
            __imag__ *root = vgetq_lane_f64(t,1);
            return 0;
        }
    }
    return 1;
}
