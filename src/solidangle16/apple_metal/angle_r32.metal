// Solid angles of triangular patches from their edges in FP32, one source
// patch per threadgroup, after the FP32 path of src/linux_cuda/angle.cu and
// moments.cuh (sa16_cuda_angle_r32). In the gauge of the unit vector q, with
// d = x(t) - target, r = |d|, a = q.d and Y the projection of d on the plane
// across q as a complex number, an edge adds
//   int_{-1}^{1} d.(q x x')/(r (r - a)) dt = -int (1 + a/r) Im(Y'/Y) dt.
// A target takes its three edges in order. At levels 0-3 an edge sums the
// first form on the level's refined nodes: eight lanes of a SIMD group share
// TILE targets, each lane taking every eighth node, and the weighted vectors
// w_k q x x'(t_k) of the edge are shared by the threadgroup. At level 4 a
// thread takes one target-edge pair. With z the root of r^2 beside the edge,
// w the root of Y that Newton's iteration reaches from z, and the base Gauss
// nodes t_j with Lagrange polynomials L_j,
//   h(t) = Im(Y'/Y - 1/(t - w)),  G(t) = a |t - z|/r,
//   A_j = int L_j/|t - z|,  B_j = int L_j/(|t - w|^2 |t - z|),
//   edge = -(change of arg Y) - sum_j A_j G_j h_j - Im(w) sum_j B_j G_j,
// with A and B from the Legendre moments H_k = int P_k/|t - z| and
// Im(F_k)/|Im w|, F_k = int P_k/((t - w)|t - z|).
//
// Everything is FP32, as on CUDA: the caller rounds positions in a frame of
// the patch's own. No sum here is compensated, so the compiler may fuse
// multiply-adds as it does for the CUDA kernel. The host supplies THREADS
// (threads in a threadgroup, a multiple of 32) and BATCH (targets per pass
// over the queues).
#include <metal_stdlib>
using namespace metal;

constant int width = 8;  // lanes that share the targets of one tile
constant int lanes = 32; // threads in a SIMD group
constant int tile = 4;   // targets a lane carries at levels 0-3

static inline float2 times(float2 a, float2 b) { return float2(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x); }

static inline float norm2(float2 z) { return z.x * z.x + z.y * z.y; }

// Smith's division.
static inline float2 over(float2 a, float2 b)
{
    if (fabs(b.x) >= fabs(b.y)) {
        const float r = b.y / b.x, den = b.x + b.y * r;
        return float2((a.x + a.y * r) / den, (a.y - a.x * r) / den);
    }
    const float r = b.x / b.y, den = b.y + b.x * r;
    return float2((a.x * r + a.y) / den, (a.y * r - a.x) / den);
}

// sqrt(x^2 + y^2) without the squares leaving the float range.
static inline float hypotenuse(float x, float y)
{
    x = fabs(x);
    y = fabs(y);
    const float big = max(x, y), small = min(x, y);
    if (!(big > 0) || isinf(big)) return big;
    const float r = small / big;
    return big * sqrt(r * r + 1.0f);
}

static inline float2 csqrt(float2 x)
{
    const float t = sqrt(0.5f * (hypotenuse(x.x, x.y) + fabs(x.x)));
    if (t == 0) return float2(0);
    if (x.x >= 0) return float2(t, x.y / (2 * t));
    return float2(fabs(x.y) / (2 * t), copysign(t, x.y));
}

// v sum_k x^k/(2k+1) through the sixth power for |x| < 0.04: the tail is
// below the precision of a float.
static inline float2 series(float2 v, float2 x)
{
    float2 sum = float2(1.0f / 13, 0);
    for (int k = 5; k >= 0; --k) sum = float2(1.0f / float(2 * k + 1), 0) + times(x, sum);
    return times(v, sum);
}

// (s - c)/(b^2 + s c + r delta), in the form whose denominator adds.
static inline float2 arg(float s, float r, float b, float2 c, float2 delta)
{
    const float2 t = float2(s, 0) - c, u = float2(b * b, 0) + s * c, v = r * delta;
    if (u.x * v.x + u.y * v.y >= 0) return over(t, u + v);
    return over(v - u, (b * b) * t);
}

// The two moment families by Gauss rules on panels at most half as long as
// their distance from the nearer root: for roots far from [-1,1], where the
// forward recurrence loses accuracy, and for a real projected root, which has
// no imaginary seed.
template <int N>
static bool panel_moments(float2 z, float2 w, const device float *gl, const device float *wgl, thread float *i1,
                          thread float *i12)
{
    if ((z.y == 0 && fabs(z.x) <= 1) || (w.y == 0 && fabs(w.x) <= 1)) return false;
    for (int j = 0; j < N; ++j) i1[j] = i12[j] = 0;
    float left = -1;
    for (int panel = 0; panel < 512 && left < 1; ++panel) {
        const float d = min(hypotenuse(left - z.x, z.y), hypotenuse(left - w.x, w.y));
        const float right = min(left + 0.5f * d, 1.0f);
        if (!(right > left)) return false;
        const float half_length = 0.5f * (right - left);
        for (int k = 0; k < N; ++k) {
            const float node = left + half_length * (1 + gl[k]);
            const float a = half_length * wgl[k] / hypotenuse(node - z.x, z.y);
            const float b = a / norm2(float2(node - w.x, w.y));
            float last = 0, cur = 1;
            for (int j = 0; j < N; ++j) {
                i1[j] += a * cur;
                i12[j] += b * cur;
                const float next = (float(2 * j + 1) * node * cur - float(j) * last) / float(j + 1);
                last = cur;
                cur = next;
            }
        }
        left = right;
    }
    return left == 1 && isfinite(i1[0]) && isfinite(i12[0]);
}

// z = (a, b) is the distance root and w = (p, q) the projected root. Only
// positive widths enter the moments. With r = |t - z|, H_k = int P_k/r,
// D_k = int P_k'/r and F_k = int P_k/((t - w) r): integrating (r P_k)' gives
// the H recurrence, D_{k+1} = D_{k-1} + (2k+1) H_k advances D, and
// t/(t - w) = 1 + w/(t - w) turns Bonnet's recurrence into F's. With
// s = t - a, c = w - a, u = s/(r + b) and v = 1/(b + c u), F_0 is a series
// in delta^2 v^2, delta^2 = (w - z)(w - conj z), when the two roots are
// close, else a logarithm.
template <int N>
static bool moments(float2 z, float2 w, const device float *gl, const device float *wgl, thread float *i1,
                    thread float *i12)
{
    const float a = z.x, b = fabs(z.y), p = w.x, q = fabs(w.y);
    if (b < 1.e-7f || q < 1.e-7f || norm2(z) > 1.5625f || norm2(w) > 1.5625f)
        return panel_moments<N>(z, w, gl, wgl, i1, i12);
    const float sl = -1 - a, sr = 1 - a, rl = hypotenuse(sl, b), rr = hypotenuse(sr, b);
    // The growing solution of the Legendre recurrence dominates for distant
    // poles: bound both focal distance sums before recursing.
    if (rl + rr > 2.12f || hypotenuse(1 - p, q) + hypotenuse(1 + p, q) > 2.12f)
        return panel_moments<N>(z, w, gl, wgl, i1, i12);
    const float near = 1 - fabs(a);
    const float den = near > 0 ? b * b / (min(rl, rr) + near) : min(rl, rr) - near;
    if (!(den > 0)) return false;
    i1[0] = log((1 + fabs(a) + max(rl, rr)) / den);
    const float2 c = float2(p - a, q), d2 = times(float2(p - a, q - b), float2(p - a, q + b));
    const float2 vl = over(float2(1, 0), float2(b, 0) + (sl / (rl + b)) * c);
    const float2 vr = over(float2(1, 0), float2(b, 0) + (sr / (rr + b)) * c);
    const float2 xl = times(times(d2, vl), vl), xr = times(times(d2, vr), vr);
    float2 j;
    if (max(norm2(xl), norm2(xr)) < 0.0016f) {
        j = 2.0f * (series(vl, xl) - series(vr, xr));
    } else if (fabs(a) > 1) {
        return panel_moments<N>(z, w, gl, wgl, i1, i12);
    } else {
        const float2 delta = csqrt(d2);
        const float2 x = over(arg(sr, rr, b, c, delta), arg(sl, rl, b, c, delta));
        j = over(float2(0.5f * log(norm2(x)), atan2(x.y, x.x)), delta);
    }
    float last = 0, cur = i1[0], d0 = 0, d1 = 0;
    float2 pole = j, prev = float2(0);
    for (int k = 0; k < N; ++k) {
        i1[k] = cur;
        i12[k] = pole.y / q;
        const float end = k % 2 ? rr + rl : rr - rl, f = float(2 * k + 1);
        const float rhs = end + f * a * cur + 2 * a * d0 - (1 + norm2(z)) * d1;
        const float next = (f * rhs + float(k * k) * last) / float((k + 1) * (k + 1));
        const float2 following = (1.0f / float(k + 1)) * (f * (times(float2(p, q), pole) + float2(cur, 0)) - float(k) * prev);
        const float dn = f * cur + d0;
        d0 = d1;
        d1 = dn;
        last = cur;
        cur = next;
        prev = pole;
        pole = following;
    }
    return isfinite(i12[N - 1]) && isfinite(i1[N - 1]);
}

// The gauge direction and two unit axes across it: the first from the
// coordinate axis of q's smallest component, as the CPU.
struct Frame {
    float3 q, u, v;
    float2 project(float3 d) const { return float2(dot(u, d), dot(v, d)); }
};

static inline Frame frame_of(float3 gauge)
{
    Frame f;
    f.q = gauge;
    const float x = fabs(f.q.x), y = fabs(f.q.y), z = fabs(f.q.z);
    const float3 e = x <= y && x <= z ? float3(1, 0, 0) : y <= z ? float3(0, 1, 0) : float3(0, 0, 1);
    f.u = e - dot(e, f.q) * f.q;
    f.u = (1.0f / sqrt(dot(f.u, f.u))) * f.u;
    f.v = cross(f.q, f.u);
    return f;
}

struct Rule {
    const device float *gl, *wgl, *leg;
};

struct Edge {
    const device packed_float3 *x, *dx, *ends;
};

// Newton's iteration for the root of the projected interpolant from root.
// The target comes off the nodes before the Legendre transform, which keeps
// the low bits of the projected root beside the edge; four coefficients of
// the three coordinates share a pass over the nodes and are projected last.
template <int N> static bool project(Rule r, Frame frame, Edge edge, float3 target, thread float2 &root)
{
    float2 c[N], dc[N];
    for (int k = 0; k < N; k += 4) {
        float3 sum[4] = {float3(0), float3(0), float3(0), float3(0)};
        for (int i = 0; i < N; ++i) {
            const float3 d = float3(edge.x[i]) - target;
            for (int j = 0; j < 4; ++j) sum[j] += r.leg[i * N + k + j] * d;
        }
        for (int j = 0; j < 4; ++j) c[k + j] = frame.project(sum[j]);
    }
    // sum_k c_k P_k has the derivative coefficients (2k+1) (c_{k+1} + c_{k+3} + ...).
    float2 odd = float2(0), even = float2(0);
    for (int k = N - 1; k >= 0; --k) {
        dc[k] = float(2 * k + 1) * (k % 2 ? even : odd);
        if (k % 2)
            odd += c[k];
        else
            even += c[k];
    }
    for (int it = 0; it < 20; ++it) {
        float2 last = float2(1, 0), cur = root;
        float2 val = c[0] + times(c[1], root), slope = dc[0] + times(dc[1], root);
        for (int k = 2; k < N; ++k) {
            const float2 next = (float(2 * k - 1) / float(k)) * times(root, cur) - (float(k - 1) / float(k)) * last;
            val += times(c[k], next);
            slope += times(dc[k], next);
            last = cur;
            cur = next;
        }
        const float2 step = over(val, slope);
        root -= step;
        if (!isfinite(root.x) || !isfinite(root.y)) return false;
        // At unit scale FP32 steps can oscillate by a few ulps.
        const float tol = 4.8e-7f;
        if (norm2(step) <= tol * tol) return true;
    }
    return false;
}

// Adds the edge's share at target to value, given the distance root z.
// Returns 0, 1 for a root that is not finite or a projected root Newton's
// iteration does not reach, 2 for moments that fail, 3 for a sum that is not
// finite.
template <int N> static int ssq(Rule r, Frame frame, Edge edge, float3 target, float2 z, thread float &value)
{
    float2 w = z;
    if (!isfinite(z.x) || !isfinite(z.y) || !project<N>(r, frame, edge, target, w)) return 1;
    float i1[N], i12[N];
    if (!moments<N>(z, w, r.gl, r.wgl, i1, i12)) return 2;
    // P_j(-t) = (-1)^j P_j(t): a row of the transform serves both mirrored
    // nodes and both moment families.
    float smooth = 0, first = 0, dual = 0;
    for (int k = 0; k < N / 2; ++k) {
        float ae = 0, ao = 0, be = 0, bo = 0;
        for (int t = 0; t < N; t += 2) {
            const float even = r.leg[k * N + t], odd = r.leg[k * N + t + 1];
            ae += even * i1[t];
            ao += odd * i1[t + 1];
            be += even * i12[t];
            bo += odd * i12[t + 1];
        }
        for (int side = 0; side < 2; ++side) {
            const int idx = side ? N - 1 - k : k;
            const float a = side ? ae - ao : ae + ao, b = side ? be - bo : be + bo;
            const float3 d = float3(edge.x[idx]) - target;
            const float2 y = frame.project(d), dy = frame.project(float3(edge.dx[idx]));
            const float node = r.gl[idx];
            const float2 pole = float2(node, 0) - w;
            const float hh = (dy.y * y.x - dy.x * y.y) / norm2(y) - w.y / norm2(pole);
            const float d1 = sqrt(norm2(float2(node - z.x, z.y)));
            const float factor = d1 * dot(frame.q, d) * rsqrt(dot(d, d));
            smooth += r.wgl[idx] * hh;
            first += a * factor * hh;
            dual += b * factor;
        }
    }
    // The change of arg Y is the angle between the projected ends up to whole
    // turns, which its estimate from h and the root settles.
    const float2 to = frame.project(float3(edge.ends[1]) - target), from = frame.project(float3(edge.ends[0]) - target);
    const float2 product = times(to, float2(from.x, -from.y));
    const float ang = atan2(product.y, product.x);
    const float est = atan2(-w.y, -1 - w.x) - atan2(-w.y, 1 - w.x) - smooth;
    const float turn = 6.2831853071795864769f;
    const float phase = -ang - turn * round((-est - ang) / turn);
    value += phase - first - w.y * dual;
    return isfinite(value) ? 0 : 3;
}

// offsets(patches+1) int; tx(3,m); sxbd and deriv (3,29N,3,patches), the
// rules of an edge with N, 4N, 8N and 16N nodes in that order; wparam(29N);
// ends(3,2,3,patches); gauge(3,patches), unit vectors; gl(N), wgl(N) and
// leg(N,N), leg(k+1,j) = (k+1/2) wgl(j) P_k(gl(j)); levels(3,m) int;
// roots(3,m) complex; ias(m), which receives its value plus the target's
// three edges; info(m) int.
template <int N>
static void evaluate(const device int *offsets, const device packed_float3 *tx, const device packed_float3 *sxbd,
                     const device packed_float3 *deriv, const device float *wparam, const device packed_float3 *ends,
                     const device packed_float3 *gauge, Rule rule, const device int *levels,
                     const device float2 *roots, device float *ias, device int *info, uint patch, int self, int simd,
                     int lane, threadgroup float *wc, threadgroup float *sums, threadgroup uchar *error,
                     threadgroup ushort *tasks, threadgroup atomic_int *used)
{
    const int start = offsets[patch], count = offsets[patch + 1] - start;
    if (count <= 0) return;
    const int Q = 29 * N;
    const Frame frame = frame_of(float3(gauge[patch]));
    const int member = lane % width, group = simd * (lanes / width) + lane / width;
    for (int base = 0; base < count; base += BATCH) {
        const int size = min(BATCH, count - base);
        const uint first = uint(start + base);
        for (int j = self; j < size; j += THREADS) {
            sums[j] = ias[first + uint(j)];
            error[j] = 0;
        }
        for (int e = 0; e < 3; ++e) {
            const uint at = uint(Q) * (3 * patch + uint(e));
            const Edge edge = Edge{sxbd + at, deriv + at, ends + 2 * (3 * patch + uint(e))};
            for (int l = self; l < 5; l += THREADS) atomic_store_explicit(used + l, 0, memory_order_relaxed);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            // One queue a level; a target that failed on an earlier edge is
            // left out. The edge's weighted gauge vectors.
            for (int j = self; j < size; j += THREADS) {
                const int l = levels[3 * (first + uint(j)) + uint(e)];
                if (l >= 0 && l <= 4 && error[j] == 0)
                    tasks[l * BATCH + atomic_fetch_add_explicit(used + l, 1, memory_order_relaxed)] = ushort(j);
            }
            for (int k = self; k < Q; k += THREADS) {
                const float3 c = wparam[k] * cross(frame.q, float3(edge.dx[k]));
                wc[3 * k] = c.x;
                wc[3 * k + 1] = c.y;
                wc[3 * k + 2] = c.z;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (int l = 0; l < 4; ++l) {
                // Level l has N (1, 4, 8, 16) nodes after N (0, 1, 5, 13).
                const int nodes = l ? N * (2 << l) : N, begin = l ? N * ((2 << l) - 3) : 0;
                const int queued = atomic_load_explicit(used + l, memory_order_relaxed);
                const threadgroup ushort *queue = tasks + l * BATCH;
                for (int head = 0; head < queued; head += (THREADS / width) * tile) {
                    // A SIMD group runs one loop: its lanes past the queue
                    // repeat the last target and store nothing.
                    if (head + simd * (lanes / width) * tile >= queued) continue;
                    const int k = head + group * tile;
                    float3 targets[tile];
                    float sum[tile];
                    for (int t = 0; t < tile; ++t) {
                        targets[t] = float3(tx[first + uint(queue[min(k + t, queued - 1)])]);
                        sum[t] = 0;
                    }
                    for (int i = begin + member; i < begin + nodes; i += width) {
                        const float3 pt = float3(edge.x[i]), weight = float3(wc[3 * i], wc[3 * i + 1], wc[3 * i + 2]);
                        for (int t = 0; t < tile; ++t) {
                            const float3 d = pt - targets[t];
                            const float inv = rsqrt(dot(d, d));
                            const float num = dot(d, weight) * (inv * inv), den = 1 - inv * dot(frame.q, d);
                            sum[t] += num / den;
                        }
                    }
                    for (int step = width / 2; step > 0; step /= 2)
                        for (int t = 0; t < tile; ++t) sum[t] += simd_shuffle_xor(sum[t], ushort(step));
                    for (int t = 0; t < tile; ++t)
                        if (member == t && k + t < queued) sums[queue[k + t]] += sum[t];
                }
            }
            const int queued4 = atomic_load_explicit(used + 4, memory_order_relaxed);
            for (int id = self; id < queued4; id += THREADS) {
                const int j = tasks[4 * BATCH + id];
                float value = sums[j];
                error[j] = uchar(ssq<N>(rule, frame, edge, float3(tx[first + uint(j)]),
                                        roots[3 * (first + uint(j)) + uint(e)], value));
                sums[j] = value;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        for (int j = self; j < size; j += THREADS) {
            int code = error[j];
            if (!code && !isfinite(sums[j])) code = 3;
            info[first + uint(j)] = code;
            if (!code) ias[first + uint(j)] = sums[j];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

#define ANGLE_KERNEL(name, order)                                                                             \
    kernel void name(const device int *offsets [[buffer(0)]], const device packed_float3 *tx [[buffer(1)]],   \
                     const device packed_float3 *sxbd [[buffer(2)]],                                          \
                     const device packed_float3 *deriv [[buffer(3)]], const device float *wparam [[buffer(4)]], \
                     const device packed_float3 *ends [[buffer(5)]],                                          \
                     const device packed_float3 *gauge [[buffer(6)]], const device float *gl [[buffer(7)]],   \
                     const device float *wgl [[buffer(8)]], const device float *leg [[buffer(9)]],            \
                     const device int *levels [[buffer(10)]], const device float2 *roots [[buffer(11)]],      \
                     device float *ias [[buffer(12)]], device int *info [[buffer(13)]],                       \
                     uint patch [[threadgroup_position_in_grid]], uint self [[thread_index_in_threadgroup]],  \
                     uint simd [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]])   \
    {                                                                                                         \
        threadgroup float wc[3 * 29 * order];                                                                 \
        threadgroup float sums[BATCH];                                                                        \
        threadgroup uchar error[BATCH];                                                                       \
        threadgroup ushort tasks[5 * BATCH];                                                                  \
        threadgroup atomic_int used[5];                                                                       \
        evaluate<order>(offsets, tx, sxbd, deriv, wparam, ends, gauge, Rule{gl, wgl, leg}, levels, roots, ias, \
                        info, patch, int(self), int(simd), int(lane), wc, sums, error, tasks, used);          \
    }

ANGLE_KERNEL(angles16, 16)
ANGLE_KERNEL(angles24, 24)
