/* L4 screen of target-edge pairs, Apple ARM64 NEON.
 *
 * For each edge, a cheap distance test first drops targets that provably
 * cannot be selected (see line_quad_l4_screen_r64 and the spec). Their seeds
 * are returned as NaN. The remaining candidates are processed four at a time.
 * Each gets the chord seed of the Fortran initial guess, bit for bit, and the
 * same nearest-subpanel Bernstein ellipse test. When all seeds are needed,
 * load the targets directly in groups of four and retain the same marks.
 */
#include <arm_neon.h>
#include <complex.h>
#include <math.h>
#include <stdint.h>
#include <stddef.h>

enum { BLOCK = 256 };

typedef struct {
    float64x2_t first_distance, second_distance;
    uint64x2_t first_node, second_node;
} nearest_nodes;

static inline void update_nearest(nearest_nodes *near, float64x2_t distance, uint64x2_t node)
{
    uint64x2_t first = vcltq_f64(distance, near->first_distance);
    uint64x2_t second = vcltq_f64(distance, near->second_distance);
    near->second_distance = vbslq_f64(first, near->first_distance,
                               vbslq_f64(second, distance, near->second_distance));
    near->second_node = vbslq_u64(first, near->first_node,
                           vbslq_u64(second, node, near->second_node));
    near->first_distance = vbslq_f64(first, distance, near->first_distance);
    near->first_node = vbslq_u64(first, node, near->first_node);
}

static inline float64x2_t load_pair(const double *x, uint64x2_t nodes)
{
    float64x2_t pair = vdupq_n_f64(x[vgetq_lane_u64(nodes, 0)]);
    return vsetq_lane_f64(x[vgetq_lane_u64(nodes, 1)], pair, 1);
}

/* The Fortran chord initial guess with the same operation order. */
static inline void project_chord(int64_t n, const double *edge, const double *tgl,
                              float64x2x3_t tx, nearest_nodes near,
                              float64x2_t *re, float64x2_t *im)
{
    float64x2_t dx = vdupq_n_f64(0), distance = vdupq_n_f64(0), chord_norm = vdupq_n_f64(0);
    for (int k = 0; k < 3; ++k) {
        const double *coord = edge + k * n;
        float64x2_t first = load_pair(coord, near.first_node);
        float64x2_t p = vsubq_f64(first, load_pair(coord, near.second_node));
        float64x2_t r = vsubq_f64(tx.val[k], first);
        chord_norm = vaddq_f64(chord_norm, vmulq_f64(p, p));
        distance = vaddq_f64(distance, vmulq_f64(r, r));
        dx = vaddq_f64(dx, vmulq_f64(r, p));
    }
    float64x2_t pnorm2i = vdivq_f64(vdupq_n_f64(1), chord_norm);
    float64x2_t t_first = load_pair(tgl, near.first_node);
    float64x2_t dt = vsubq_f64(t_first, load_pair(tgl, near.second_node));
    float64x2_t a = vmulq_f64(vmulq_f64(dt, dx), pnorm2i);
    float64x2_t b = vsubq_f64(distance, vmulq_f64(vmulq_f64(dx, dx), pnorm2i));
    *im = vmulq_f64(vmulq_f64(vsqrtq_f64(vmaxq_f64(vdupq_n_f64(0), b)), dt),
                    vsqrtq_f64(pnorm2i));
    *re = vaddq_f64(t_first, a);
}

/* Map the seed to the nearest of the 16 L4 subpanel centers and test its
 * Bernstein ellipse, with the operations of the Fortran screen. */
static inline uint64x2_t inside_ellipse(float64x2_t re, float64x2_t im,
                                        double inverse_major, double inverse_minor)
{
    const float64x2_t one = vdupq_n_f64(1);
    float64x2_t position = vmaxq_f64(vdupq_n_f64(-1), vminq_f64(one, re));
    float64x2_t panel = vminq_f64(vdupq_n_f64(16),
                                  vaddq_f64(one, vrndmq_f64(vmulq_n_f64(vaddq_f64(position, one), 8))));
    float64x2_t x = vsubq_f64(vmulq_n_f64(vaddq_f64(re, one), 16),
                              vsubq_f64(vaddq_f64(panel, panel), one));
    float64x2_t y = vmulq_n_f64(im, 16);
    x = vmulq_n_f64(x, inverse_major);
    y = vmulq_n_f64(y, inverse_minor);
    return vcltq_f64(vaddq_f64(vmulq_f64(x, x), vmulq_f64(y, y)), one);
}

/* True where the target is farther from the edge's end-to-end segment than
 * the reach bound, with the operations of the Fortran test. bound holds the
 * segment start, its direction w, 1/|w|^2 and the squared reach. */
static inline uint64x2_t beyond_reach(float64x2x3_t tx, const double *bound)
{
    const float64x2_t vx = vsubq_f64(tx.val[0], vdupq_n_f64(bound[0]));
    const float64x2_t vy = vsubq_f64(tx.val[1], vdupq_n_f64(bound[1]));
    const float64x2_t vz = vsubq_f64(tx.val[2], vdupq_n_f64(bound[2]));
    float64x2_t along = vaddq_f64(vaddq_f64(vmulq_n_f64(vx, bound[3]), vmulq_n_f64(vy, bound[4])),
                                  vmulq_n_f64(vz, bound[5]));
    along = vmulq_n_f64(along, bound[6]);
    along = vmaxq_f64(vdupq_n_f64(0), vminq_f64(vdupq_n_f64(1), along));
    const float64x2_t dx = vsubq_f64(vx, vmulq_n_f64(along, bound[3]));
    const float64x2_t dy = vsubq_f64(vy, vmulq_n_f64(along, bound[4]));
    const float64x2_t dz = vsubq_f64(vz, vmulq_n_f64(along, bound[5]));
    const float64x2_t d2 = vaddq_f64(vaddq_f64(vmulq_f64(dx, dx), vmulq_f64(dy, dy)), vmulq_f64(dz, dz));
    return vcgtq_f64(d2, vdupq_n_f64(bound[7]));
}

/* A negative index pads the tail. Packed candidates have already passed
 * the reach test, so only the dense path supplies a bound for the marks. */
static inline void guess_four(int64_t n, const double *edge, const double *tgl,
                              const float64x2x3_t t[2], const int64_t ids[4], const double *bound,
                              double inverse_major, double inverse_minor, int64_t edges,
                              double _Complex *tinit, int8_t *marked)
{
    const nearest_nodes empty = {
        vdupq_n_f64(1e16), vdupq_n_f64(1e16), vdupq_n_u64(0), vdupq_n_u64(0)
    };
    nearest_nodes best[2] = {empty, empty};
    for (int64_t k = 0; k < n; ++k) {
        const float64x2_t x = vdupq_n_f64(edge[k]);
        const float64x2_t y = vdupq_n_f64(edge[n+k]);
        const float64x2_t z = vdupq_n_f64(edge[2*n+k]);
        const uint64x2_t node = vdupq_n_u64(k);
        #pragma clang loop unroll(full)
        for (int q = 0; q < 2; ++q) {
            const float64x2_t dx = vsubq_f64(x,t[q].val[0]);
            const float64x2_t dy = vsubq_f64(y,t[q].val[1]);
            const float64x2_t dz = vsubq_f64(z,t[q].val[2]);
            float64x2_t r2 = vaddq_f64(vmulq_f64(dx,dx),vmulq_f64(dy,dy));
            r2 = vaddq_f64(r2,vmulq_f64(dz,dz));
            update_nearest(&best[q], r2, node);
        }
    }
    for (int q = 0; q < 2; ++q) {
        float64x2_t re, im;
        project_chord(n, edge, tgl, t[q], best[q], &re, &im);
        uint64x2_t inside = inside_ellipse(re, im, inverse_major, inverse_minor);
        if (bound) inside = vbicq_u64(inside, beyond_reach(t[q], bound));
        for (int lane = 0; lane < 2; ++lane) {
            const int64_t jj = ids[2*q + lane];
            if (jj < 0) break;
            double _Complex z;
            __real__ z = lane ? vgetq_lane_f64(re, 1) : vgetq_lane_f64(re, 0);
            __imag__ z = lane ? vgetq_lane_f64(im, 1) : vgetq_lane_f64(im, 0);
            tinit[edges*jj] = z;
            uint64_t bit = lane ? vgetq_lane_u64(inside, 1) : vgetq_lane_u64(inside, 0);
            marked[edges*jj] = (int8_t)(bit & 1);
        }
    }
}

/* tinit and marked are column-major (edges, m) arrays. bounds holds 8 values
 * per edge, from the Fortran screen. */
int rootfinder16_initial_guesses_r64(int64_t m, const double *tx, int64_t n, int64_t edges,
                                     const double *tgl, const double *sxbd, const double *bounds,
                                     double inverse_major, double inverse_minor,
                                     double _Complex *tinit, int8_t *marked, int all_seeds)
{
    double _Complex rejected;
    __real__ rejected = NAN;
    __imag__ rejected = NAN;
    /* Candidates of one block, as contiguous coordinates, padded to a multiple of 4. */
    int64_t candidate[BLOCK + 4];
    double cx[BLOCK + 4], cy[BLOCK + 4], cz[BLOCK + 4];

    for (int64_t e = 0; e < edges; ++e) {
        const double *edge = sxbd + 3 * n * e;
        const double *bound = bounds + 8 * e;
        if (all_seeds) {
            for (int64_t j = 0; j < m; j += 4) {
                int64_t ids[4] = {j, j+1, j+2, j+3};
                float64x2x3_t t[2];
                if (m - j >= 4) {
                    t[0] = vld3q_f64(tx + 3*j);
                    t[1] = vld3q_f64(tx + 3*j + 6);
                } else {
                    /* Duplicate a valid target in unused lanes. */
                    double tail[12];
                    for (int l = 0; l < 4; ++l) {
                        if (j+l >= m) ids[l] = -1;
                        for (int k = 0; k < 3; ++k)
                            tail[3*l+k] = tx[3*(ids[l] < 0 ? j : ids[l]) + k];
                    }
                    t[0] = vld3q_f64(tail);
                    t[1] = vld3q_f64(tail+6);
                }
                guess_four(n, edge, tgl, t, ids, bound, inverse_major, inverse_minor,
                           edges, tinit + e, marked + e);
            }
            continue;
        }
        for (int64_t start = 0; start < m; start += BLOCK) {
            const int64_t stop = start + BLOCK < m ? start + BLOCK : m;
            int64_t count = 0;
            /* Every pair starts dropped; candidates are overwritten below. */
            for (int64_t j = start; j < stop; j += 2) {
                const int pair = j + 1 < stop;
                float64x2x3_t t;
                if (pair) {
                    t = vld3q_f64(tx + 3*j);
                } else {
                    for (int k = 0; k < 3; ++k) t.val[k] = vdupq_n_f64(tx[3*j + k]);
                }
                const uint64x2_t far = beyond_reach(t, bound);
                for (int lane = 0; lane <= pair; ++lane) {
                    const int64_t jj = j + lane;
                    tinit[e + edges*jj] = rejected;
                    marked[e + edges*jj] = 0;
                    candidate[count] = jj;
                    cx[count] = lane ? vgetq_lane_f64(t.val[0], 1) : vgetq_lane_f64(t.val[0], 0);
                    cy[count] = lane ? vgetq_lane_f64(t.val[1], 1) : vgetq_lane_f64(t.val[1], 0);
                    cz[count] = lane ? vgetq_lane_f64(t.val[2], 1) : vgetq_lane_f64(t.val[2], 0);
                    count += !(lane ? vgetq_lane_u64(far, 1) : vgetq_lane_u64(far, 0));
                }
            }
            for (int64_t c = count; c < count + 4; ++c) {
                candidate[c] = -1;
                cx[c] = cy[c] = cz[c] = 0;
            }

            /* Every candidate still scans all n nodes. After the reach test,
             * this scan is most of the screen's time: about 2 us per patch
             * for the 150 GL16 and 117 GL24 self candidates.
             *
             * Further investigation (not tried): find the two nearest nodes
             * with a local search. Project the nodes and the target on the
             * edge's end-to-end direction. When the node projections increase
             * along the edge (checked once per edge), |x_k - x0| is at least
             * the projected gap. Start at the node whose projection is
             * nearest the target's, then widen the window to each side until
             * the projected gap exceeds the second-nearest distance, with a
             * rounding margin. No node outside the window can be among the
             * two nearest. A near target needs only 2-5 nodes. If the
             * projections do not increase, use this full scan.
             * The seeds must stay bit for bit, including the scan's tie order:
             * the two smallest squared distances by value, then by index.
             * Windows differ between lanes. Sorting or bucketing the
             * candidates by start node keeps the broadcast node loads.
             * Estimated saving 0.6-0.8 us per patch. */
            for (int64_t c = 0; c < count; c += 4) {
                float64x2x3_t t[2];
                for (int q = 0; q < 2; ++q) {
                    t[q].val[0] = vld1q_f64(cx + c + 2*q);
                    t[q].val[1] = vld1q_f64(cy + c + 2*q);
                    t[q].val[2] = vld1q_f64(cz + c + 2*q);
                }
                guess_four(n, edge, tgl, t, candidate + c, NULL, inverse_major, inverse_minor,
                           edges, tinit + e, marked + e);
            }
        }
    }
    return 0;
}
