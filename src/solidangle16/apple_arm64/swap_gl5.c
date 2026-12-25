/* The singularity swap of the solid angle for order-4 edges, on their 5 Gauss
 * nodes. Each NEON lane follows one target on the same edge. */
#include <arm_neon.h>
#include <complex.h>
#include <float.h>
#include <math.h>
#include <stdint.h>

typedef float64x2_t vec;

int ssqmoments16_dual_first_two_neon(int64_t count, const double complex *z, const double complex *w,
                                     double *i12);

/* The reduced argument of atan2(y, x): u = min/max, or (min-max)/(min+max)
 * above tan(pi/8), so |u| <= tan(pi/8). num/den gives u; the caller divides,
 * so that two angles share one division. */
typedef struct { vec num, den; uint64x2_t mid, steep, left, sign; } atan_part;

static inline atan_part atan2_reduce(vec y, vec x)
{
    const vec ax = vabsq_f64(x), ay = vabsq_f64(y);
    const vec low = vminq_f64(ax, ay), high = vmaxq_f64(vmaxq_f64(ax, ay), vdupq_n_f64(DBL_MIN));
    const uint64x2_t mid = vcgtq_f64(low, vmulq_n_f64(high, 0.41421356237309504880));
    atan_part a;
    a.num = vbslq_f64(mid, vsubq_f64(low, high), low);
    a.den = vbslq_f64(mid, vaddq_f64(low, high), high);
    a.mid = mid;
    a.steep = vcgtq_f64(ay, ax);
    a.left = vcltq_f64(x, vdupq_n_f64(0));
    a.sign = vandq_u64(vreinterpretq_u64_f64(y), vdupq_n_u64(0x8000000000000000ull));
    return a;
}

/* atan2 from u = num/den: atan(u) = u R(u^2), R of degree 6, within 8e-12
 * for |u| <= tan(pi/8). */
static inline vec atan2_finish(atan_part a, vec u)
{
    const vec z = vmulq_f64(u, u);
    vec p = vfmaq_n_f64(vdupq_n_f64(-8.45619302941625073e-02), z, 4.70734838155086321e-02);
    p = vfmaq_f64(vdupq_n_f64(1.10404892599184248e-01), p, z);
    p = vfmaq_f64(vdupq_n_f64(-1.42815887762745286e-01), p, z);
    p = vfmaq_f64(vdupq_n_f64(1.99998838567448545e-01), p, z);
    p = vfmaq_f64(vdupq_n_f64(-3.33333320976134995e-01), p, z);
    p = vfmaq_f64(vdupq_n_f64(9.99999999978398946e-01), p, z);
    vec r = vmulq_f64(u, p);
    r = vaddq_f64(r, vbslq_f64(a.mid, vdupq_n_f64(0.78539816339744830962), vdupq_n_f64(0)));
    r = vbslq_f64(a.steep, vsubq_f64(vdupq_n_f64(1.57079632679489661923), r), r);
    r = vbslq_f64(a.left, vsubq_f64(vdupq_n_f64(3.14159265358979323846), r), r);
    return vreinterpretq_f64_u64(vorrq_u64(vreinterpretq_u64_f64(r), a.sign));
}

#define CLOSE_ROOT 0.05
#define W_TOL 1e-8
enum { N = 5, W_STEPS = 6, BLOCK = 128 };

typedef struct { vec re, im, size2; } newton_step;

/* The Newton step -f/f' at r + iy of f = (((g4 t + g3) t + g2) t + g1) t - (tp + i tq), and its size squared. */
static inline __attribute__((always_inline)) newton_step projected_step(vec (*g)[2], vec tp, vec tq, vec r, vec i)
{
    const vec ar = vfmsq_f64(vfmaq_f64(g[3][0], g[4][0], r), g[4][1], i), ai = vfmaq_f64(vfmaq_f64(g[3][1], g[4][1], r), g[4][0], i);
    const vec br = vfmsq_f64(vfmaq_f64(g[2][0], ar, r), ai, i), bi = vfmaq_f64(vfmaq_f64(g[2][1], ar, i), ai, r);
    const vec cr = vfmsq_f64(vfmaq_f64(g[1][0], br, r), bi, i), ci = vfmaq_f64(vfmaq_f64(g[1][1], br, i), bi, r);
    const vec fr = vfmsq_f64(vfmaq_f64(tp, ci, i), cr, r), fi = vfmsq_f64(vfmsq_f64(tq, cr, i), ci, r);     /* -f */
    /* f' = c + t (b + t (a + g4 t)) */
    const vec dr = vfmsq_f64(vfmaq_f64(ar, g[4][0], r), g[4][1], i), di = vfmaq_f64(vfmaq_f64(ai, g[4][1], r), g[4][0], i);
    const vec er = vfmsq_f64(vfmaq_f64(br, dr, r), di, i), ei = vfmaq_f64(vfmaq_f64(bi, dr, i), di, r);
    const vec hr = vfmsq_f64(vfmaq_f64(cr, er, r), ei, i), hi = vfmaq_f64(vfmaq_f64(ci, er, i), ei, r);
    const vec inverse = vdivq_f64(vdupq_n_f64(1), vfmaq_f64(vmulq_f64(hr, hr), hi, hi));
    newton_step s;
    s.re = vmulq_f64(vfmaq_f64(vmulq_f64(fr, hr), fi, hi), inverse);
    s.im = vmulq_f64(vfmsq_f64(vmulq_f64(fi, hr), fr, hi), inverse);
    s.size2 = vfmaq_f64(vmulq_f64(s.re, s.re), s.im, s.im);
    return s;
}

enum { MOST = 8, TWO = 2+2*MOST };
/* Two nodes on one side of the middle: x(t) = (p, q, a) in the frame, |x|^2,
 * and w dx/dt as cp = -w dq, cq = w dp and own = p cp + q cq. */
typedef struct { vec p, q, a, norm, cp, cq, own; } node_two;

/* The targets of one level, one at a time:
 *   the solid angle's edge integral, of (x-y) x dx . (-qhat)/(R (R - qhat.(x-y))),
 * and int t^k/R dt, k = 0:3, from the same R, with depth 1 also int t^k/R^3 dt
 * and with depth 2 int t^k/R^5 dt, k = 0:more-1. R^2 is |x|^2+|y|^2-2 x.y: the
 * level keeps the target y away from the nodes. The nodes come by fours, -t and t for
 * two t; half = nodes/4. */
static inline __attribute__((always_inline))
void uniform_targets(const int half, const int depth, const int more, int64_t n, const int64_t *ids, const node_two (*node)[2], const double *uniform,
                     const double (*frame)[BLOCK+1], const double *shift, int64_t stride, double unit, double *ias, double *moments)
{
    for (int64_t i = 0; i < n; ++i) {
        const int64_t j = ids[i];
        const double yp = frame[0][j]-shift[0], yq = frame[1][j]-shift[1], ya = frame[2][j]-shift[2];
        const vec square = vdupq_n_f64(yp*yp+yq*yq+ya*ya), a = vdupq_n_f64(ya), minus2 = {-2*yp, -2*yq}, pq = {yp, yq};
        vec angle = vdupq_n_f64(0), m0 = angle, m1 = angle, m2 = angle, m3 = angle, inverses[half][2];
        #pragma GCC unroll 8
        for (int k = 0; k < half; ++k) {
            const double *w = uniform+TWO*k+2;
            vec *over = inverses[k];
            #pragma GCC unroll 2
            for (int side = 0; side < 2; ++side) {
                const node_two *x = node[k]+side;
                const vec along = vfmaq_n_f64(vaddq_f64(square, x->norm), x->a, -2*ya);
                const vec r = vsqrtq_f64(vfmaq_laneq_f64(vfmaq_laneq_f64(along, x->p, minus2, 0), x->q, minus2, 1));
                const vec gap = vaddq_f64(vsubq_f64(r, x->a), a), inverse = vdivq_f64(vdupq_n_f64(1), vmulq_f64(r, gap));
                over[side] = vmulq_f64(inverse, gap);
                angle = vfmaq_f64(angle, vfmsq_laneq_f64(vfmsq_laneq_f64(x->own, x->cp, pq, 0), x->cq, pq, 1), inverse);
            }
            const vec even = vaddq_f64(over[1], over[0]), odd = vsubq_f64(over[1], over[0]);
            m0 = vfmaq_f64(m0, even, vld1q_f64(w)); m1 = vfmaq_f64(m1, odd, vld1q_f64(w+2));
            m2 = vfmaq_f64(m2, even, vld1q_f64(w+4)); m3 = vfmaq_f64(m3, odd, vld1q_f64(w+6));
        }
        double *u = moments+stride*j;
        ias[j] += vaddvq_f64(angle);
        vst1q_f64(u, vmulq_n_f64(vpaddq_f64(m0, m1), unit)); vst1q_f64(u+2, vmulq_n_f64(vpaddq_f64(m2, m3), unit));
        if (!depth) continue;
        vec high[2][MOST];
        #pragma GCC unroll 2
        for (int d = 0; d < depth; ++d)
            #pragma GCC unroll 8
            for (int l = 0; l < more; ++l) high[d][l] = vdupq_n_f64(0);
        #pragma GCC unroll 8
        for (int k = 0; k < half; ++k) {
            const double *w = uniform+TWO*k+2;
            const vec a0 = inverses[k][0], a1 = inverses[k][1], b0 = vmulq_f64(a0, a0), b1 = vmulq_f64(a1, a1);
            vec c0 = vmulq_f64(a0, b0), c1 = vmulq_f64(a1, b1);
            #pragma GCC unroll 2
            for (int d = 0; d < depth; ++d) {
                const vec even = vaddq_f64(c1, c0), odd = vsubq_f64(c1, c0);
                #pragma GCC unroll 4
                for (int l = 0; l < more; l += 2) {
                    high[d][l] = vfmaq_f64(high[d][l], even, vld1q_f64(w+2*l));
                    high[d][l+1] = vfmaq_f64(high[d][l+1], odd, vld1q_f64(w+2*l+2));
                }
                c0 = vmulq_f64(c0, b0); c1 = vmulq_f64(c1, b1);
            }
        }
        double power = unit;
        #pragma GCC unroll 2
        for (int d = 0; d < depth; ++d) {
            power *= unit*unit;
            #pragma GCC unroll 4
            for (int l = 0; l < more; l += 2) vst1q_f64(u+4+more*d+l, vmulq_n_f64(vpaddq_f64(high[d][l], high[d][l+1]), power));
        }
    }
}

/* An edge in the orthonormal frame (e1, e2, qhat), from its midpoint, the
 * middle node, so that differences of these carry rounding of the edge's size
 * rather than of the coordinates': its nodes p, q, a, their derivatives, its
 * ends, the midpoint from the origin, and the monomials g[k] of the edge,
 * k >= 1, from the differences there: the even ones from the half sums over a
 * pair of nodes +-t, the odd ones from the half differences. */
typedef struct {
    double p[N], q[N], a[N], pd_re[N], pd_im[N], g_re[N], g_im[N], g_a[N], end_p[2], end_q[2], shift[3];
} edge_frame;

static void frame_edge(edge_frame *f, const double *origin, const double (*mono)[2], const double *sx, const double *deriv,
                       const double *ends, const double *e1, const double *e2, const double *qhat)
{
    const double *mid = sx+3*(N/2);
    const vec e0 = {e1[0], e2[0]}, ey = {e1[1], e2[1]}, ez = {e1[2], e2[2]};
    vec pq[N];
    for (int k = 0; k < N; ++k) {
        const double dx = sx[3*k]-mid[0], dy = sx[3*k+1]-mid[1], dz = sx[3*k+2]-mid[2];
        pq[k] = vfmaq_n_f64(vfmaq_n_f64(vmulq_n_f64(e0, dx), ey, dy), ez, dz);
        f->a[k] = fma(dz, qhat[2], fma(dy, qhat[1], dx*qhat[0]));
        const vec pd = vfmaq_n_f64(vfmaq_n_f64(vmulq_n_f64(e0, deriv[3*k]), ey, deriv[3*k+1]), ez, deriv[3*k+2]);
        vst1q_lane_f64(f->p+k, pq[k], 0); vst1q_lane_f64(f->q+k, pq[k], 1);
        vst1q_lane_f64(f->pd_re+k, pd, 0); vst1q_lane_f64(f->pd_im+k, pd, 1);
    }
    f->g_re[0] = f->g_im[0] = f->g_a[0] = 0;
    for (int k = 1; k < N; ++k) {
        const double s = k & 1 ? -1 : 1;
        const vec g = vfmaq_n_f64(vmulq_n_f64(vfmaq_n_f64(pq[4], pq[0], s), mono[k][0]), vfmaq_n_f64(pq[3], pq[1], s), mono[k][1]);
        vst1q_lane_f64(f->g_re+k, g, 0); vst1q_lane_f64(f->g_im+k, g, 1);
        f->g_a[k] = fma(fma(f->a[0], s, f->a[4]), mono[k][0], fma(f->a[1], s, f->a[3])*mono[k][1]);
    }
    for (int k = 0; k < 2; ++k) {
        const vec end = vfmaq_n_f64(vfmaq_n_f64(vmulq_n_f64(e0, ends[3*k]-mid[0]), ey, ends[3*k+1]-mid[1]), ez, ends[3*k+2]-mid[2]);
        vst1q_lane_f64(f->end_p+k, end, 0); vst1q_lane_f64(f->end_q+k, end, 1);
    }
    const double *axis[3] = {e1, e2, qhat};
    for (int c = 0; c < 3; ++c)
        f->shift[c] = (mid[0]-origin[0])*axis[c][0]+(mid[1]-origin[1])*axis[c][1]+(mid[2]-origin[2])*axis[c][2];
}

/* The targets of one edge with rfc 0 to 3. The nodes of a level come from the
 * monomials of the edge through its base nodes, about the middle one, four at
 * a time: nq(l) is a multiple of 4. */
static void uniform_edge(int64_t m, const double (*frame)[BLOCK+1], const edge_frame *f, const int64_t *route,
        int64_t edges, const int64_t *nq, const double *uniform, double *ias, const int nm, double unit, double *moments)
{
    int64_t ids[5][BLOCK], count[5] = {0};
    for (int64_t j = 0; j < m; ++j) { const int64_t l = route[edges*j]; ids[l][count[l]++] = j; }
    if (count[4] == m) return;
    vec g[3][N];
    for (int k = 1; k < N; ++k) {
        g[0][k] = vdupq_n_f64(f->g_re[k]); g[1][k] = vdupq_n_f64(f->g_im[k]); g[2][k] = vdupq_n_f64(f->g_a[k]);
    }
    for (int l = 0; l < 4; uniform += TWO*(nq[l]/4), ++l) {
        const int64_t half = nq[l]/4;
        if (!count[l]) continue;
        node_two node[half][2];
        for (int64_t k = 0; k < half; ++k) {
            const vec t = vld1q_f64(uniform+TWO*k), w = vld1q_f64(uniform+TWO*k+2), wt = vld1q_f64(uniform+TWO*k+4);
            const vec t2 = vmulq_f64(t, t), t3 = vmulq_n_f64(t2, 3), t4 = vaddq_f64(t2, t2), wt2 = vaddq_f64(wt, wt);
            for (int c = 0; c < 3; ++c) {
                const vec even = vmulq_f64(t2, vfmaq_f64(g[c][2], t2, g[c][4])), odd = vmulq_f64(t, vfmaq_f64(g[c][1], t2, g[c][3]));
                (&node[k][0].p)[c] = vsubq_f64(even, odd); (&node[k][1].p)[c] = vaddq_f64(even, odd);
            }
            const vec p1 = vmulq_f64(w, vfmaq_f64(g[0][1], t3, g[0][3])), p2 = vmulq_f64(wt2, vfmaq_f64(g[0][2], t4, g[0][4]));
            const vec q1 = vmulq_f64(w, vfmaq_f64(g[1][1], t3, g[1][3])), q2 = vmulq_f64(wt2, vfmaq_f64(g[1][2], t4, g[1][4]));
            node[k][0].cp = vsubq_f64(q2, q1); node[k][1].cp = vnegq_f64(vaddq_f64(q1, q2));
            node[k][0].cq = vsubq_f64(p1, p2); node[k][1].cq = vaddq_f64(p1, p2);
            for (int side = 0; side < 2; ++side) {
                node_two *x = node[k]+side;
                x->norm = vfmaq_f64(vfmaq_f64(vmulq_f64(x->p, x->p), x->q, x->q), x->a, x->a);
                x->own = vfmaq_f64(vmulq_f64(x->p, x->cp), x->q, x->cq);
            }
        }
#define LEVEL(n, depth, more) uniform_targets(n, depth, more, count[l], ids[l], (const node_two (*)[2])node, uniform, frame, f->shift, nm*edges, unit, ias, moments)
#define TARGETS(n) do { if (nm == 4) LEVEL(n, 0, 0); else if (nm == 10) LEVEL(n, 1, 6); else if (nm == 16) LEVEL(n, 2, 6); else LEVEL(n, 2, 8); } while (0)
        switch (half) {
        case 2: TARGETS(2); break;
        case 4: TARGETS(4); break;
        case 6: TARGETS(6); break;
        case 8: TARGETS(8); break;
        default: TARGETS((int)half);
        }
#undef TARGETS
#undef LEVEL
    }
}

/* The targets of one edge with rfc 4, in three passes: Newton for each
 * projected root w of gamma(t) = e1.(x(t)-x0) + i e2.(x(t)-x0) from the
 * distance root z; ssqmoments16's I12(0:1) for all of them in one call; the
 * phase and node sums. Returns their number, or -1 if a moment fails. Each
 * node takes two square roots and one division; the four quotients come from
 * one reciprocal of their product of denominators.
 *
 * With hh = Im(gamma'/gamma) - Im(1/(t-w)), a the height over the edge along
 * qhat and w12 the dual weights of 1/(|t-z| |t-w|^2), the angle's edge term is
 *   phase - sum w1 (a/r) hh - Im(w) sum w12 (a/r)/d2sq.
 * By partial fractions, with lambda = w1/d1 the weights of 1/|t-z| and
 * J = int dt/(|t-z| (t-w)) = (I12(1) - Re(w) I12(0)) + i Im(w) I12(0),
 * Im(w) times the dual weight of node k is
 *   Im[lambda_k/(t_k-w) + l_k(w) (J - sum_i lambda_i/(t_i-w))],
 * l_k the Lagrange basis. The Im(1/(t-w)) terms cancel, leaving
 * sum w1 (a/r) Im(gamma'/gamma) + Im[(J - S) P(w)], where P is the interpolant
 * of d1 (a/r) at w on the nodes.
 *
 * With want, the number of moments of a pair, powers takes int t^k/R dt,
 * k = 0:3, at want stride j for target j.
 *
 * together says that every edge of the closed boundary takes this path for
 * every target. The edges' phases, each the arg of ends(2) conj(ends(1)) on its
 * branch, then sum to a multiple of 2 pi, as consecutive edges share an end.
 * The edge then adds only the quadrature of the rest to ias and its branch
 * estimate to est(j); the caller adds 2 pi round(est/(2 pi)) once every edge is
 * done. An estimate only has to be within about 1 of its phase.
 *
 * J grows like the inverse of the distance to the edge, so P(w) must be
 * accurate relative to that distance, and the interpolant of d1 (a/r) has a
 * fixed error. A target with |Im z| or |Im w| below CLOSE_ROOT therefore
 * takes a second pass with
 * P(w) = a(w) H(w): a, the height over the edge along qhat, from its own
 * polynomial, and only the smooth H = d1/r interpolated. The projected edge is
 * gamma = (t-w) Q, so hh = Im(gamma'/gamma) - Im(1/(t-w)) is Im(Q'/Q), which
 * does not subtract two poles at a node next to the target. |Im w| is at least
 * 1e-15: right above a straight edge w is real, the two sides agree, and the
 * moments need a side. The phase is that of (1-w)/(-1-w) plus arg Q(1) -
 * arg Q(-1), which belongs to the same w. The rest is
 *   sum w1 (a/r) hh + Im[sum lambda (P(t)-P(w))/(t-w) + P(w) J],
 * with (P(t)-P(w))/(t-w) from the divided differences of a and H, as w may
 * be a node: H's is, with b_j = beta_j/(t_j-w),
 *   sum_{j != k} b_j (H_k-H_j) / ((t_k-w) sum_j b_j).
 * Right above or below a vertex the phases of its two edges are those of two
 * roots at +-1 that hold nothing but rounding, and no longer sum to a
 * multiple of 2 pi. The end minus the target has the same bits on both edges,
 * so the root counted from that end gives phases that do. As a/r is -1 or 1
 * where gamma is 0, the rest holds minus or plus the rounded phase, and the
 * difference of the two phases corrects it. */
static inline __attribute__((always_inline))
int64_t swap_edge(const int want, int64_t m, const double *tx, const double (*frame)[BLOCK+1], const edge_frame *f,
        const double *beta, const double *ends, int64_t stride, const int64_t *route, int all, int packed,
        const double complex *seed, int64_t seed_stride,
        const double *e1, const double *e2, const double *tgl,
        const double *wgl, const double *w1, int64_t w1_stride, double unit, double *powers,
        double *ias, const int together, double *est_sum)
{
    int64_t ids[BLOCK+4];
    int64_t count = m;
    /* The targets of the edge in the frame, in place when it swaps them all. */
    double part[3][BLOCK+1];
    const double *at[3] = {frame[0], frame[1], frame[2]};
    if (all) {
        for (int64_t j = 0; j < m; ++j) ids[j] = j;
    } else {
        count = 0;
        for (int64_t j = 0; j < m; ++j)
            if (route[stride*j] == 4) ids[count++] = j;
        if (!count) return 0;
        for (int c = 0; c < 3; ++c) {
            for (int64_t k = 0; k < count; ++k) part[c][k] = frame[c][ids[k]];
            part[c][count] = part[c][0];
            at[c] = part[c];
        }
    }
    /* The last vector repeats the first target. */
    for (int64_t j = count; j < count+4; ++j) ids[j] = ids[0];
    /* row(k) is the place of target k's root and weights. */
    int64_t list[BLOCK+4];
    const int64_t *row = ids;
    if (packed) {
        for (int64_t j = 0; j < count; ++j) list[j] = j;
        for (int64_t j = count; j < count+4; ++j) list[j] = 0;
        row = list;
    }
    double complex zr[BLOCK+4], wr[BLOCK+4];
    double moments[2*(BLOCK+4)], add[BLOCK+4], estimate[BLOCK+4];
    const double *node_p = f->p, *node_q = f->q, *node_a = f->a, *end_p = f->end_p, *end_q = f->end_q;
    const double *pd_re = f->pd_re, *pd_im = f->pd_im, *g_re = f->g_re, *g_im = f->g_im, *g_a = f->g_a;
    const int64_t nv = (count+1)/2;
    vec tp[BLOCK/2+3], tq[BLOCK/2+3], ta[BLOCK/2+3], tr[BLOCK/2+3], ti[BLOCK/2+3], zi[BLOCK/2+3];
    /* Targets in the frame, from the edge's midpoint, and the projected root w
     * by Newton on f = (((g4 t + g3) t + g2) t + g1) t - (tp + i tq), two
     * targets per vector. w is close to the distance root z for a target
     * inside the projected edge and to conj(z) for one outside: the side of
     * the edge's quadratic part at Re z picks the start. The swap below is
     * exact for any w off the edge: an error in w moves the result only
     * through the quadrature of the difference of poles, by about the error
     * over Im w. A step s leaves about bend |s|^2; the pairs for which that is
     * above W_TOL, high above the patch, where z and w are far apart, go on. */
    const double op = f->shift[0], oq = f->shift[1], oa = f->shift[2];
    vec G[N][2];
    for (int k = 1; k < N; ++k) {
        G[k][0] = vdupq_n_f64(g_re[k]);
        G[k][1] = vdupq_n_f64(g_im[k]);
    }
    const double g1_2 = g_re[1]*g_re[1]+g_im[1]*g_im[1], turn2 = g_im[2]*g_re[1]-g_re[2]*g_im[1];
    const double bend2 = ((g_re[2]*g_re[2]+g_im[2]*g_im[2]) + 9*(g_re[3]*g_re[3]+g_im[3]*g_im[3]) + 36*(g_re[4]*g_re[4]+g_im[4]*g_im[4]))/g1_2;
    const vec step_tol = vdupq_n_f64(W_TOL*W_TOL/3);
    int64_t more[BLOCK/2+3], nmore = 0;
    vec low = vdupq_n_f64(CLOSE_ROOT);
    for (int64_t v = 0; v < nv; ++v) {
        const int64_t j0 = row[2*v], j1 = row[2*v+1];
        tp[v] = vsubq_f64(vld1q_f64(at[0]+2*v), vdupq_n_f64(op));
        tq[v] = vsubq_f64(vld1q_f64(at[1]+2*v), vdupq_n_f64(oq));
        ta[v] = vsubq_f64(vld1q_f64(at[2]+2*v), vdupq_n_f64(oa));
        const vec za = vld1q_f64((const double *)(seed + seed_stride*j0)), zb = vld1q_f64((const double *)(seed + seed_stride*j1));
        vst1q_f64((double *)(zr + 2*v), za);
        vst1q_f64((double *)(zr + 2*v + 1), zb);
        const vec r = vuzp1q_f64(za, zb), y = vuzp2q_f64(za, zb);
        zi[v] = y;
        const vec side = vfmsq_n_f64(vfmsq_n_f64(vmulq_n_f64(tq[v], g_re[1]), tp[v], g_im[1]), vmulq_f64(r, r), turn2);
        const vec i = vbslq_f64(vdupq_n_u64(1ull << 63), side, y);
        const newton_step s = projected_step(G, tp[v], tq[v], r, i);
        tr[v] = vaddq_f64(r, s.re);
        ti[v] = vaddq_f64(i, s.im);
        const uint64x2_t done = vcltq_f64(vmulq_n_f64(vmulq_f64(s.size2, s.size2), bend2), step_tol);
        more[nmore] = v;
        nmore += 1 + (int64_t)(vgetq_lane_u64(done, 0) & vgetq_lane_u64(done, 1));
    }
    for (int64_t k = 0; k < nmore; ++k) {
        const int64_t v = more[k];
        for (int step = 1; step < W_STEPS; ++step) {
            const newton_step s = projected_step(G, tp[v], tq[v], tr[v], ti[v]);
            tr[v] = vaddq_f64(tr[v], s.re);
            ti[v] = vaddq_f64(ti[v], s.im);
            if (vmaxvq_f64(vmulq_n_f64(vmulq_f64(s.size2, s.size2), bend2)) < W_TOL*W_TOL/3) break;
        }
    }
    /* The close targets, and two more steps for their w. */
    int64_t close[BLOCK+4], open[BLOCK+4], nclose = 0, nopen = 0;
    for (int64_t v = 0; v < nv; ++v) {
        vst1q_f64((double *)(wr + 2*v), vzip1q_f64(tr[v], ti[v]));
        vst1q_f64((double *)(wr + 2*v + 1), vzip2q_f64(tr[v], ti[v]));
        low = vminq_f64(low, vminq_f64(vabsq_f64(ti[v]), zi[v]));
    }
    if (vminvq_f64(low) < CLOSE_ROOT)
        for (int64_t k = 0; k < count; ++k) {
            const int near = fabs(cimag(wr[k])) < CLOSE_ROOT || cimag(zr[k]) < CLOSE_ROOT;
            close[nclose] = k; nclose += near;
            open[nopen] = k; nopen += !near;
        }
    else
        for (; nopen < 2*nv; ++nopen) open[nopen] = nopen;
    if (nclose & 1) close[nclose] = close[nclose-1];
    if (nopen & 1) open[nopen] = open[nopen-1];
    const double *tp1 = (const double *)tp, *tq1 = (const double *)tq, *ta1 = (const double *)ta;
    for (int64_t c = 0; c < nclose; c += 2) {
        const int64_t k0 = close[c], k1 = close[c+1];
        const vec w0 = vld1q_f64((const double *)(wr + k0)), w1v = vld1q_f64((const double *)(wr + k1));
        const vec xp = {tp1[k0], tp1[k1]}, xq = {tq1[k0], tq1[k1]};
        vec x = vuzp1q_f64(w0, w1v), y = vuzp2q_f64(w0, w1v);
        for (int step = 0; step < 2; ++step) {
            vec vr = vdupq_n_f64(g_re[N-1]), vi = vdupq_n_f64(g_im[N-1]), dr = vdupq_n_f64(0), di = dr;
            for (int k = N-2; k >= 0; --k) {
                const vec dr1 = vfmsq_f64(vfmaq_f64(vr, dr, x), di, y);
                di = vfmaq_f64(vfmaq_f64(vi, dr, y), di, x);
                dr = dr1;
                const vec c_re = k ? vdupq_n_f64(g_re[k]) : vnegq_f64(xp), c_im = k ? vdupq_n_f64(g_im[k]) : vnegq_f64(xq);
                const vec vr1 = vfmsq_f64(vfmaq_f64(c_re, vr, x), vi, y);
                vi = vfmaq_f64(vfmaq_f64(c_im, vr, y), vi, x);
                vr = vr1;
            }
            const vec inverse = vdivq_f64(vdupq_n_f64(-1), vfmaq_f64(vmulq_f64(dr, dr), di, di));
            x = vfmaq_f64(x, vfmaq_f64(vmulq_f64(vr, dr), vi, di), inverse);
            y = vfmaq_f64(y, vfmsq_f64(vmulq_f64(vi, dr), vr, di), inverse);
        }
        y = vbslq_f64(vdupq_n_u64(1ull << 63), y, vmaxnmq_f64(vabsq_f64(y), vdupq_n_f64(1e-15)));
        vst1q_f64((double *)(wr + k1), vzip2q_f64(x, y));
        vst1q_f64((double *)(wr + k0), vzip1q_f64(x, y));
    }
    if (!ssqmoments16_dual_first_two_neon(count, zr, wr, moments)) return -1;
    /* The padded lanes repeat target ids[0]; their moments are never used. */
    for (int64_t k = 2*count; k < 2*(count+4); ++k) moments[k] = 0;

    vec TG[N], NP[N], NQ[N], NA[N], PR[N], PI[N], BE[N];
    for (int k = 0; k < N; ++k) {
        TG[k] = vdupq_n_f64(tgl[k]);
        NP[k] = vdupq_n_f64(node_p[k]); NQ[k] = vdupq_n_f64(node_q[k]); NA[k] = vdupq_n_f64(node_a[k]);
        PR[k] = vdupq_n_f64(pd_re[k]); PI[k] = vdupq_n_f64(pd_im[k]); BE[k] = vdupq_n_f64(beta[k]);
    }
    /* l(w) = w (w^4 - l_sum w^2 + l_product), the nodes in pairs +-t. */
    const vec l_sum = vdupq_n_f64(tgl[0]*tgl[0]+tgl[1]*tgl[1]), l_product = vdupq_n_f64(tgl[0]*tgl[0]*tgl[1]*tgl[1]);
    const vec end_p0 = vdupq_n_f64(end_p[0]), end_q0 = vdupq_n_f64(end_q[0]);
    const vec end_p1 = vdupq_n_f64(end_p[1]), end_q1 = vdupq_n_f64(end_q[1]);
    /* The node sums, two targets per vector, in the frame of the edge's
     * midpoint (coordinates of the edge's size). */
#define LANES(p, k0, k1) vld1q_lane_f64((const double *)(p) + (k1), vld1q_dup_f64((const double *)(p) + (k0)), 1)
    /* int t^k/R dt, k = 0:3, of targets a and b from the weights of 1/R over R,
     * the nodes in pairs +-t. */
#define STORE_POWERS(u, a, b) do { \
        const vec s0_ = vaddq_f64(u[4], u[0]), s1_ = vaddq_f64(u[3], u[1]), d0_ = vsubq_f64(u[4], u[0]), d1_ = vsubq_f64(u[3], u[1]); \
        const vec p0_ = vaddq_f64(vaddq_f64(s0_, s1_), u[2]), p1_ = vfmaq_laneq_f64(vmulq_laneq_f64(d0_, tg1, 0), d1_, tg1, 1); \
        const vec p2_ = vfmaq_laneq_f64(vmulq_laneq_f64(s0_, tg2, 0), s1_, tg2, 1); \
        const vec p3_ = vfmaq_laneq_f64(vmulq_laneq_f64(d0_, tg3, 0), d1_, tg3, 1); \
        double *a_ = powers + want*stride*(a), *b_ = powers + want*stride*(b); \
        vst1q_f64(b_, vmulq_n_f64(vzip2q_f64(p0_, p1_), unit)); vst1q_f64(b_ + 2, vmulq_n_f64(vzip2q_f64(p2_, p3_), unit)); \
        vst1q_f64(a_, vmulq_n_f64(vzip1q_f64(p0_, p1_), unit)); vst1q_f64(a_ + 2, vmulq_n_f64(vzip1q_f64(p2_, p3_), unit)); } while (0)
    const vec tg1 = {tgl[4], tgl[3]}, tg2 = vmulq_f64(tg1, tg1), tg3 = vmulq_f64(tg2, tg1);
    for (int64_t v = 0; v < nopen; v += 2) {
        const int64_t k0 = open[v], k1 = open[v+1];
        const vec z0 = vld1q_f64((const double *)(zr + k0)), z1 = vld1q_f64((const double *)(zr + k1));
        const vec za = vuzp1q_f64(z0, z1), zb = vuzp2q_f64(z0, z1);
        vec wa = tr[v/2], wb = ti[v/2], xp = tp[v/2], xq = tq[v/2], xa = ta[v/2];
        if (nclose) {
            const vec w0 = vld1q_f64((const double *)(wr + k0)), w1v = vld1q_f64((const double *)(wr + k1));
            wa = vuzp1q_f64(w0, w1v); wb = vuzp2q_f64(w0, w1v);
            xp = LANES(tp, k0, k1); xq = LANES(tq, k0, k1); xa = LANES(ta, k0, k1);
        }
        const vec zb2 = vmulq_f64(zb, zb), wb2 = vmulq_f64(wb, wb);
        const int64_t id0 = ids[k0], id1 = ids[k1];
        const double *weight0 = w1 + w1_stride*row[k0], *weight1 = w1 + w1_stride*row[k1];
        /* J = (I12(1) - Re(w) I12(0)) + i Im(w) I12(0), and J - S */
        const vec m0 = vld1q_f64(moments + 2*k0), m1 = vld1q_f64(moments + 2*k1), i0 = vuzp1q_f64(m0, m1), i1 = vuzp2q_f64(m0, m1);
        vec e_re = vfmsq_f64(i1, wa, i0), e_im = vmulq_f64(wb, i0);
        vec h = vdupq_n_f64(0), rest = h, pr = h, pi = h;
        vec over_r[N];
        #pragma clang loop unroll(full)
        for (int k = 0; k < N; ++k) {
            const vec weight = vcombine_f64(vld1_f64(weight0 + k), vld1_f64(weight1 + k));
            const vec pre = vsubq_f64(NP[k], xp), pim = vsubq_f64(NQ[k], xq), a = vsubq_f64(NA[k], xa);
            const vec plane = vfmaq_f64(vmulq_f64(pre, pre), pim, pim), r = vsqrtq_f64(vfmaq_f64(plane, a, a));
            const vec s1 = vsubq_f64(TG[k], za), s2 = vsubq_f64(TG[k], wa);
            const vec d2 = vfmaq_f64(zb2, s1, s1), d1 = vsqrtq_f64(d2), q2 = vfmaq_f64(wb2, s2, s2);
            /* 1/(r d1) and 1/(plane q2) from one division. */
            const vec rd = vmulq_f64(r, d1), pq = vmulq_f64(plane, q2);
            const vec inverse = vdivq_f64(vdupq_n_f64(1), vmulq_f64(rd, pq));
            const vec over_rd = vmulq_f64(pq, inverse), over_pq = vmulq_f64(rd, inverse);
            /* Im(gamma'/gamma), and 1/(t - w) = g */
            const vec num = vfmsq_f64(vmulq_f64(pre, PI[k]), pim, PR[k]);
            const vec ip = vmulq_f64(vmulq_f64(num, q2), over_pq);
            const vec over_q2 = vmulq_f64(plane, over_pq);
            const vec g_re2 = vmulq_f64(s2, over_q2), g_im2 = vmulq_f64(wb, over_q2);
            /* The estimate takes the rule of the middle node, t = 0. */
            if (k == N/2) h = vaddq_f64(vsubq_f64(ip, g_im2), vsubq_f64(ip, g_im2));
            /* lambda = w1/d1, and F = d1 (a/r) = a d1^2/(r d1); w1 a/r = lambda F */
            const vec part_rd = vmulq_f64(weight, over_rd), lambda = vmulq_f64(part_rd, r);
            if (want) over_r[k] = vmulq_f64(part_rd, d1);
            const vec F = vmulq_f64(vmulq_f64(a, d2), over_rd);
            const vec f = vmulq_f64(F, BE[k]);
            rest = vfmaq_f64(rest, vmulq_f64(lambda, F), ip);
            e_re = vfmsq_f64(e_re, lambda, g_re2);
            e_im = vfmsq_f64(e_im, lambda, g_im2);
            pr = vfmaq_f64(pr, f, g_re2);
            pi = vfmaq_f64(pi, f, g_im2);
        }
        if (want) STORE_POWERS(over_r, id0, id1);
        /* l(w) = prod (w - t_i) */
        const vec wa2 = vmulq_f64(wa, wa), u_re = vsubq_f64(wa2, wb2), u_im = vmulq_f64(vaddq_f64(wa, wa), wb);
        const vec x_re = vsubq_f64(u_re, l_sum);
        const vec c_re = vfmsq_f64(vfmaq_f64(l_product, u_re, x_re), u_im, u_im), c_im = vmulq_f64(u_im, vaddq_f64(x_re, u_re));
        const vec l_re = vfmsq_f64(vmulq_f64(wa, c_re), wb, c_im), l_im = vfmaq_f64(vmulq_f64(wa, c_im), wb, c_re);
        /* P(w) = -l(w) sum beta_k d1 (a/r) g_k; Im[(J - S) P] */
        const vec q_re = vfmsq_f64(vmulq_f64(l_im, pi), l_re, pr), q_im = vfmaq_f64(vmulq_f64(l_re, pi), l_im, pr);
        rest = vfmaq_f64(vfmsq_f64(rest, e_re, q_im), e_im, q_re);
        /* The arg change of t - w along the edge, atan2(-Im w, -1-Re w) -
         * atan2(-Im w, 1-Re w), is atan2(-2 Im w, |w|^2 - 1); it and the
         * middle node's rule for the rest only pick the branch of the arg of
         * the ends, so on [0, 1] atan t is t (pi/4 + 0.273 (1 - t)), within
         * 4e-3. */
        const vec cy = vmulq_n_f64(wb, -2), cx = vsubq_f64(vaddq_f64(wa2, wb2), vdupq_n_f64(1));
        const vec acx = vabsq_f64(cx), acy = vabsq_f64(cy);
        const vec t_low = vdivq_f64(vminq_f64(acx, acy), vmaxq_f64(vmaxq_f64(acx, acy), vdupq_n_f64(DBL_MIN)));
        vec rough = vmulq_f64(t_low, vfmaq_n_f64(vdupq_n_f64(0.78539816339744830962 + 0.273), t_low, -0.273));
        rough = vbslq_f64(vcgtq_f64(acy, acx), vsubq_f64(vdupq_n_f64(1.57079632679489661923), rough), rough);
        rough = vbslq_f64(vcltzq_f64(cx), vsubq_f64(vdupq_n_f64(3.14159265358979323846), rough), rough);
        rough = vbslq_f64(vdupq_n_u64(1ull << 63), cy, rough);
        const vec est = vsubq_f64(rough, h);
        /* Joint targets take the estimate and the rest only. */
        if (together) {
            vst1q_lane_f64(add + k0, vnegq_f64(rest), 0); vst1q_lane_f64(add + k1, vnegq_f64(rest), 1);
            vst1q_lane_f64(estimate + k0, est, 0); vst1q_lane_f64(estimate + k1, est, 1);
            continue;
        }
        /* The arg of ends(2) conj(ends(1)); phase = -ang - 2 pi turns with
         * turns = round((est + ang)/(2 pi)). */
        const vec end_re0 = vsubq_f64(end_p0, xp), end_im0 = vsubq_f64(end_q0, xq);
        const vec end_re1 = vsubq_f64(end_p1, xp), end_im1 = vsubq_f64(end_q1, xq);
        const atan_part arg = atan2_reduce(vfmsq_f64(vmulq_f64(end_im1, end_re0), end_re1, end_im0),
                                           vfmaq_f64(vmulq_f64(end_re1, end_re0), end_im1, end_im0));
        const vec ang = atan2_finish(arg, vdivq_f64(arg.num, arg.den));
        const vec turns = vrndaq_f64(vmulq_n_f64(vaddq_f64(est, ang), -0.15915494309189533577));
        const vec value = vsubq_f64(vfmsq_n_f64(vnegq_f64(ang), turns, 6.28318530717958647693), rest);
        vst1q_lane_f64(add + k0, value, 0); vst1q_lane_f64(add + k1, value, 1);
        estimate[k0] = estimate[k1] = 0;
    }
    /* The close targets. */
    for (int64_t c = 0; c < nclose; c += 2) {
        const int64_t id[2] = {close[c], close[c+1]};
        const vec z0 = vld1q_f64((const double *)(zr + id[0])), z1 = vld1q_f64((const double *)(zr + id[1]));
        const vec w0 = vld1q_f64((const double *)(wr + id[0])), w1v = vld1q_f64((const double *)(wr + id[1]));
        const vec za = vuzp1q_f64(z0, z1), zb = vuzp2q_f64(z0, z1), wa = vuzp1q_f64(w0, w1v), wb = vuzp2q_f64(w0, w1v);
        const vec xp = {tp1[id[0]], tp1[id[1]]}, xq = {tq1[id[0]], tq1[id[1]]}, xa = {ta1[id[0]], ta1[id[1]]};
        const double *weight0 = w1 + w1_stride*row[id[0]], *weight1 = w1 + w1_stride*row[id[1]];
        const vec zero = vdupq_n_f64(0);
        /* Q of degree N-2 by synthetic division of gamma. */
        vec Q_re[N-1], Q_im[N-1];
        Q_re[N-2] = vdupq_n_f64(g_re[N-1]);
        Q_im[N-2] = vdupq_n_f64(g_im[N-1]);
        for (int k = N-3; k >= 0; --k) {
            Q_re[k] = vfmsq_f64(vfmaq_f64(vdupq_n_f64(g_re[k+1]), Q_re[k+1], wa), Q_im[k+1], wb);
            Q_im[k] = vfmaq_f64(vfmaq_f64(vdupq_n_f64(g_im[k+1]), Q_re[k+1], wb), Q_im[k+1], wa);
        }
        vec h = zero, rest = zero, den_re = zero, den_im = zero, num_re = zero, num_im = zero;
        vec Hk[N], node_r[N], lambda[N], g_r[N], g_i[N], bk_re[N], bk_im[N];
        for (int k = 0; k < N; ++k) {
            const vec weight = {weight0[k], weight1[k]};
            const vec pre = vsubq_f64(vdupq_n_f64(node_p[k]), xp), pim = vsubq_f64(vdupq_n_f64(node_q[k]), xq);
            const vec a = vsubq_f64(vdupq_n_f64(node_a[k]), xa);
            /* A target on the node counts as 1e-13 away, as its root does. */
            const vec plane = vfmaq_f64(vmulq_f64(pre, pre), pim, pim);
            const vec least = vdupq_n_f64(1e-26*(pd_re[k]*pd_re[k] + pd_im[k]*pd_im[k]));
            const vec radius = vsqrtq_f64(vmaxnmq_f64(vfmaq_f64(plane, a, a), least));
            const vec s1 = vsubq_f64(TG[k], za), s2 = vsubq_f64(TG[k], wa);
            const vec d1 = vsqrtq_f64(vfmaq_f64(vmulq_f64(zb, zb), s1, s1));
            const vec over_q2 = vdivq_f64(vdupq_n_f64(1), vfmaq_f64(vmulq_f64(wb, wb), s2, s2));
            const vec over_r = vdivq_f64(vdupq_n_f64(1), radius), H = vmulq_f64(d1, over_r);
            g_r[k] = vmulq_f64(s2, over_q2);
            g_i[k] = vmulq_f64(wb, over_q2);
            /* Q and Q' at the node */
            vec vr = Q_re[N-2], vi = Q_im[N-2], dr = zero, di = zero;
            for (int l = N-3; l >= 0; --l) {
                dr = vfmaq_f64(vr, dr, TG[k]);
                di = vfmaq_f64(vi, di, TG[k]);
                vr = vfmaq_f64(Q_re[l], vr, TG[k]);
                vi = vfmaq_f64(Q_im[l], vi, TG[k]);
            }
            const vec hh = vdivq_f64(vfmsq_f64(vmulq_f64(di, vr), dr, vi), vfmaq_f64(vmulq_f64(vr, vr), vi, vi));
            h = vfmaq_n_f64(h, hh, wgl[k]);
            rest = vfmaq_f64(rest, vmulq_f64(weight, vmulq_f64(a, over_r)), hh);
            Hk[k] = H;
            lambda[k] = vdivq_f64(weight, d1);
            if (want) node_r[k] = vmulq_f64(weight, over_r);
            const vec b_re = vmulq_n_f64(g_r[k], beta[k]), b_im = vmulq_n_f64(g_i[k], beta[k]);
            bk_re[k] = b_re; bk_im[k] = b_im;
            den_re = vaddq_f64(den_re, b_re); den_im = vaddq_f64(den_im, b_im);
            num_re = vfmaq_f64(num_re, b_re, H); num_im = vfmaq_f64(num_im, b_im, H);
        }
        if (want) STORE_POWERS(node_r, ids[id[0]], ids[id[1]]);
        /* H(w) by barycentric interpolation, a(w) by Horner. */
        const vec over_den = vdivq_f64(vdupq_n_f64(1), vfmaq_f64(vmulq_f64(den_re, den_re), den_im, den_im));
        const vec H_re = vmulq_f64(vfmaq_f64(vmulq_f64(num_re, den_re), num_im, den_im), over_den);
        const vec H_im = vmulq_f64(vfmsq_f64(vmulq_f64(num_im, den_re), num_re, den_im), over_den);
        vec a_re = vdupq_n_f64(g_a[N-1]), a_im = zero;
        for (int k = N-2; k >= 0; --k) {
            const vec next = vfmsq_f64(vfmaq_f64(k ? vdupq_n_f64(g_a[k]) : vnegq_f64(xa), a_re, wa), a_im, wb);
            a_im = vfmaq_f64(vmulq_f64(a_re, wb), a_im, wa);
            a_re = next;
        }
        const vec p_re = vfmsq_f64(vmulq_f64(a_re, H_re), a_im, H_im), p_im = vfmaq_f64(vmulq_f64(a_re, H_im), a_im, H_re);
        /* (a(t)-a(w))/(t-w), and a(w)/sum b */
        vec A_re[N-1], A_im[N-1];
        A_re[N-2] = vdupq_n_f64(g_a[N-1]);
        A_im[N-2] = zero;
        for (int k = N-3; k >= 0; --k) {
            A_re[k] = vfmsq_f64(vfmaq_f64(vdupq_n_f64(g_a[k+1]), A_re[k+1], wa), A_im[k+1], wb);
            A_im[k] = vfmaq_f64(vmulq_f64(A_re[k+1], wb), A_im[k+1], wa);
        }
        const vec c_re = vmulq_f64(vfmaq_f64(vmulq_f64(a_re, den_re), a_im, den_im), over_den);
        const vec c_im = vmulq_f64(vfmsq_f64(vmulq_f64(a_im, den_re), a_re, den_im), over_den);
        for (int k = 0; k < N; ++k) {
            vec s_re = zero, s_im = zero, slope = A_im[N-2];
            for (int l = 0; l < N; ++l) {
                if (l == k) continue;
                const vec dH = vsubq_f64(Hk[k], Hk[l]);
                s_re = vfmaq_f64(s_re, bk_re[l], dH);
                s_im = vfmaq_f64(s_im, bk_im[l], dH);
            }
            for (int l = N-3; l >= 0; --l) slope = vfmaq_f64(A_im[l], slope, TG[k]);
            const vec e_re = vfmsq_f64(vmulq_f64(c_re, g_r[k]), c_im, g_i[k]);
            const vec e_im = vfmaq_f64(vmulq_f64(c_re, g_i[k]), c_im, g_r[k]);
            slope = vfmaq_f64(vfmaq_f64(vmulq_f64(slope, Hk[k]), e_re, s_im), e_im, s_re);
            rest = vfmaq_f64(rest, lambda[k], slope);
        }
        /* Q(1) conj(Q(-1)) */
        vec even_re = zero, even_im = zero, odd_re = zero, odd_im = zero;
        for (int k = 0; k < N-1; ++k) {
            if (k & 1) { odd_re = vaddq_f64(odd_re, Q_re[k]); odd_im = vaddq_f64(odd_im, Q_im[k]); }
            else { even_re = vaddq_f64(even_re, Q_re[k]); even_im = vaddq_f64(even_im, Q_im[k]); }
        }
        const vec r1 = vaddq_f64(even_re, odd_re), i1p = vaddq_f64(even_im, odd_im);
        const vec r0 = vsubq_f64(even_re, odd_re), i0p = vsubq_f64(even_im, odd_im);
        const vec turn_re = vfmaq_f64(vmulq_f64(r1, r0), i1p, i0p), turn_im = vfmsq_f64(vmulq_f64(i1p, r0), r1, i0p);
        const vec i0 = {moments[2*id[0]], moments[2*id[1]]}, i1 = {moments[2*id[0]+1], moments[2*id[1]+1]};
        rest = vfmaq_f64(rest, p_re, vmulq_f64(wb, i0));
        rest = vfmaq_f64(rest, p_im, vfmsq_f64(i1, wa, i0));
        /* The arg change of t - w along the edge, less the arg of Q(1) conj(Q(-1)) on the branch of its estimate h. */
        const vec cy = vmulq_n_f64(wb, -2), one = vdupq_n_f64(1);
        const vec cx = vfmaq_f64(vmulq_f64(vsubq_f64(wa, one), vaddq_f64(wa, one)), wb, wb);
        const atan_part arc = atan2_reduce(cy, cx), arg = atan2_reduce(turn_im, turn_re);
        const vec whole = atan2_finish(arc, vdivq_f64(arc.num, arc.den)), part_q = atan2_finish(arg, vdivq_f64(arg.num, arg.den));
        const vec turns = vrndaq_f64(vmulq_n_f64(vsubq_f64(h, part_q), 0.15915494309189533577));
        const vec phases = vfmsq_n_f64(vsubq_f64(whole, part_q), turns, 6.28318530717958647693);
        for (int l = 0; l < 2; ++l) {
            const int64_t k = id[l];
            const double x = creal(wr[k]), y = cimag(wr[k]), phase = phases[l];
            double true_phase = phase;
            if (fabs(fabs(x)-1) + fabs(y) < 1e-4) {
                /* w = +-1 + u from the end minus the target. */
                const int side = x > 0;
                const double s = side ? 1 : -1, *end = ends + 3*side, *target = tx + 3*ids[k];
                const double dx = end[0]-target[0], dy = end[1]-target[1], dz = end[2]-target[2];
                double complex c0 = __builtin_complex(dx*e1[0]+dy*e1[1]+dz*e1[2], dx*e2[0]+dy*e2[1]+dz*e2[2]);
                if (c0 == 0) c0 = __builtin_complex(3e-30, 4e-30);
                double complex c1 = 0, c2 = 0, c3 = 0;
                for (int i = N-1; i >= 1; --i) {
                    const double complex gi = __builtin_complex(g_re[i], g_im[i]);
                    const double odd = i & 1 ? 1 : s;
                    c1 += i*odd*gi;
                    c2 += 0.5*i*(i-1)*odd*s*gi;
                    c3 += i*(i-1)*(i-2)/6.0*odd*gi;
                }
                double complex u = -c0/c1;
                for (int step = 0; step < 2; ++step)
                    u -= (c0+u*(c1+u*(c2+u*c3)))/(c1+u*(2*c2+u*3*c3));
                true_phase += atan2(-2*cimag(u), creal(u)*(creal(u)+2*s)+cimag(u)*cimag(u)) - whole[l];
            }
            const double excess = phase-true_phase;
            add[k] = (together ? 0 : true_phase) - rest[l] + (a_re[l] > 0 ? -excess : excess);
            estimate[k] = together ? true_phase : 0;
        }
    }
    /* 0*inf and 0*NaN are NaN. */
    vec finite = vdupq_n_f64(0);
    add[count] = estimate[count] = 0;
    for (int64_t v = 0; v < nv; ++v)
        finite = vfmaq_n_f64(finite, vaddq_f64(vld1q_f64(add + 2*v), vld1q_f64(estimate + 2*v)), 0);
    if (vaddvq_f64(finite) != 0) return -1;
    if (all) {
        for (int64_t k = 0; k < count; ++k) ias[k] += add[k];
        for (int64_t k = 0; k < count; ++k) est_sum[k] += estimate[k];
    } else {
        for (int64_t k = 0; k < count; ++k) {
            ias[ids[k]] += add[k];
            est_sum[ids[k]] += estimate[k];
        }
    }
    return count;
}

/* Adds the edge integrals to ias: the swap for the pairs with rfc 4, the rule
 * of level l, nq(l+1) nodes, for rfc = l < 4, unless nq(1) = 0. sx, deriv: x and
 * dx/dt at the nodes, 3 x 5 x edges. ends: 3 x 2 x edges. w1: the weights of
 * 1/R at the roots seed, before the division by R, for rfc 4: 5 x edges x m and
 * edges x m if nq(1) = 0, else those of the pairs with rfc 4 alone, edge by
 * edge, each edge's targets in order.
 * moments, unless null, takes int t^k/R dt, k = 0:3, of every pair, with the
 * edge at t in (-1,1), nm x edges x m. nm = 10 adds int t^k/R^3 dt, k = 0:5, of the
 * pairs with rfc < 4 and nothing to the others, nm = 16 also int t^k/R^5 dt, and
 * nm = 20 both for k = 0:7.
 * R counts there in units of 1/scale.
 * uniform holds the levels' nodes, one level after the other: by fours, -t and
 * t for two t, as t and w t^k, k = 0:7, of the two. Returns the
 * number of leading targets that are done, m unless one failed. */
int64_t solidangle16_swap_gl5_r64(int64_t m, int64_t edges, const double *tx, const double *sx,
        const double *deriv, const double *ends, const int64_t *rfc, const double complex *seed,
        const double *e1, const double *e2, const double *qhat, const double *tgl,
        const double *wgl, const double *w1, const int64_t *nq, const double *uniform, int64_t nm, double scale, double *moments, double *ias)
{
    /* Consecutive edges that share an end, bit for bit, close the boundary. */
    int closed = 1;
    for (int64_t e = 0; e < edges; ++e)
        for (int c = 0; c < 3; ++c) closed &= ends[6*e+3+c] == ends[6*((e+1)%edges)+c];
    /* Barycentric weights of the nodes, l_k(w) = l(w) beta_k/(w - t_k), with
     * beta_k = 1/prod_{i != k} (t_k - t_i), the nodes in pairs +-t, by one
     * division. */
    const double a2 = tgl[0]*tgl[0], b2 = tgl[1]*tgl[1], outer = 2*a2*(a2-b2), inner = 2*b2*(b2-a2), middle = a2*b2;
    const double all = 1/(outer*inner*middle);
    const double beta[N] = {all*inner*middle, all*outer*middle, all*outer*inner, all*outer*middle, all*inner*middle};
    /* The monomials g[k] of a quartic with g(0) = 0 are mono[k][0] times the
     * sum (even k) or difference (odd k) of its values at t[4] and t[0], plus
     * mono[k][1] times that at t[3] and t[1]. */
    const double mono[N][2] = {{0, 0}, {-beta[0]*tgl[4]*b2, -beta[1]*tgl[3]*a2}, {-beta[0]*b2, -beta[1]*a2},
                               {beta[0]*tgl[4], beta[1]*tgl[3]}, {beta[0], beta[1]}};
    const int packed = nq[0] > 0;
    edge_frame *f = __builtin_alloca(edges*sizeof *f);
    int64_t *next = __builtin_alloca((edges+1)*sizeof *next);
    for (int64_t e = 0; e <= edges; ++e) next[e] = 0;
    if (packed)
        for (int64_t j = 0; j < m; ++j)
            for (int64_t e = 0; e < edges; ++e) next[e+1] += rfc[edges*j+e] >> 2;
    for (int64_t e = 0; e < edges; ++e) {
        next[e+1] += next[e];
        frame_edge(f+e, sx, mono, sx+3*N*e, deriv+3*N*e, ends+6*e, e1, e2, qhat);
    }
    for (int64_t j0 = 0; j0 < m; j0 += BLOCK) {
        const int64_t count = m-j0 < BLOCK ? m-j0 : BLOCK;
        const int64_t *route = rfc+edges*j0;
        /* The targets in the frame (e1, e2, qhat), from a node of the patch. */
        double frame[3][BLOCK+1];
        for (int64_t j = 0; j < count; j += 2) {
            const double *y0 = tx+3*(j0+j), *y1 = j+1 < count ? y0+3 : tx+3*j0;
            const vec p = vld1q_f64(y0), q = vld1q_f64(y1);
            const vec x = vsubq_f64(vzip1q_f64(p, q), vdupq_n_f64(sx[0])), y = vsubq_f64(vzip2q_f64(p, q), vdupq_n_f64(sx[1]));
            const vec z = vsubq_f64(vld1q_lane_f64(y1+2, vld1q_dup_f64(y0+2), 1), vdupq_n_f64(sx[2]));
            const double *axis[3] = {e1, e2, qhat};
            for (int c = 0; c < 3; ++c) {
                const vec f = vfmaq_n_f64(vfmaq_n_f64(vmulq_n_f64(x, axis[c][0]), y, axis[c][1]), z, axis[c][2]);
                if (j+1 < BLOCK) vst1q_f64(frame[c]+j, f);
                else vst1q_lane_f64(frame[c]+j, f, 0);
            }
        }
        /* Mostly every edge of every target takes the swap. */
        int64_t other = 0;
        for (int64_t k = 0; k < edges*count; ++k) other |= route[k] ^ 4;
        const int together = closed && !other;
        double est[BLOCK] = {0}, add[BLOCK] = {0};
        for (int64_t e = 0; e < edges; ++e) {
            const int64_t at = packed ? next[e] : edges*j0+e, stride = packed ? 1 : edges;
            double *powers = moments ? moments+nm*(edges*j0+e) : 0;
            if (other && packed) uniform_edge(count, (const double (*)[BLOCK+1])frame, f+e, route+e, edges, nq, uniform, add, (int)nm, 1/scale, powers);
#define SWAP(want) swap_edge(want, count, tx+3*j0, (const double (*)[BLOCK+1])frame, f+e, beta, ends+6*e, edges, route+e, \
                             !other, packed, seed+at, stride, e1, e2, tgl, wgl, w1+N*at, N*stride, 1/scale, powers, add, together, est)
            const int64_t done = !powers ? SWAP(0) : nm == 4 ? SWAP(4) : nm == 10 ? SWAP(10) : nm == 16 ? SWAP(16) : SWAP(20);
#undef SWAP
            if (done < 0) return j0;
            next[e] += done;
        }
        for (int64_t j = 0; j < count; ++j)
            ias[j0+j] += add[j]+(together ? 6.28318530717958647693*rint(est[j]*0.15915494309189533577) : 0);
    }
    return m;
}
