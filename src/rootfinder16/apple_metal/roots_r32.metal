// Roots for the line quadrature of triangular patches in FP32, one source
// patch per threadgroup, after the FP32 path of src/linux_cuda/roots.cu
// (rf16_cuda_roots_ssq_r32, src/linux_cuda/fp32.md). Each target-edge pair
// gets the chord seed, Newton and then Muller on the first 16 Legendre
// coefficients with a step tolerance of 5e-7, the refinement level and, at
// level 4, the barycentric Newton polish on all edge nodes. Input, arithmetic
// and output are FP32.
//
// The host supplies THREADS (threads in a threadgroup, a multiple of 32) and
// BATCH (targets per pass over the level-4 queue).
#include <metal_stdlib>
using namespace metal;

// Metal's safe math mode still fuses a*b+c into one rounding. Round every
// operation as written, so that a scalar FP32 program reproduces the roots,
// and fuse only where fma() says so.
#pragma METAL fp contract(off)

constant int terms = 16;        // Legendre coefficients of the common solve
constant int largest_order = 24;
constant float tol = 5e-7f;     // step tolerance of the FP32 solvers

// A complex number is float2: real, then imaginary.
static inline float2 times(float2 a, float2 b)
{
    return float2(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x);
}

// hypot(a.x, a.y) without overflow or underflow of the squares.
static inline float magnitude(float2 a)
{
    const float x = fabs(a.x), y = fabs(a.y), large = max(x, y);
    if (!(large > 0) || isinf(large)) return large;
    const float r = min(x, y) / large;
    return large * sqrt(1 + r * r);
}

// Division scaled by the divisor's larger component, which avoids squaring a
// small denominator. The scaled divisor serves several numerators.
struct Divisor {
    bool swapped;
    float ratio, d;

    void prepare(float2 b)
    {
        swapped = fabs(b.x) < fabs(b.y);
        const float lo = swapped ? b.x : b.y, hi = swapped ? b.y : b.x;
        ratio = lo / hi;
        d = hi + lo * ratio;
    }

    float2 divide(float2 a) const
    {
        const float hi = swapped ? a.y : a.x, lo = swapped ? a.x : a.y;
        const float re = hi + lo * ratio;
        const float im = swapped ? hi * ratio - lo : lo - hi * ratio;
        return float2(re / d, im / d);
    }
};

static inline float2 over(float2 a, float2 b)
{
    Divisor divisor;
    divisor.prepare(b);
    return divisor.divide(a);
}

static inline float2 principal_sqrt(float2 a)
{
    if (a.x == 0 && a.y == 0) return float2(0, a.y);
    const float d = sqrt(0.5f * (magnitude(a) + fabs(a.x)));
    if (a.x >= 0) return float2(d, 0.5f * a.y / d);
    return float2(0.5f * fabs(a.y) / d, copysign(d, a.y));
}

// The builtin dot does not keep one order of summation.
static inline float inner(float3 a, float3 b)
{
    return a.x * b.x + a.y * b.y + a.z * b.z;
}

// Node k of an edge stored as three rows of order samples.
static inline float3 node(const threadgroup float *s, int order, int k)
{
    return float3(s[k], s[order + k], s[2 * order + k]);
}

// The chord seed: project the target on the chord through the two nearest
// nodes, keeping the first on ties, including the signed chord.
static inline float2 chord(const threadgroup float *gl, const threadgroup float *s, int order, float3 t)
{
    float first = INFINITY, second = INFINITY;
    int a = 0, b = 0;
    for (int k = 0; k < order; ++k) {
        const float3 r = node(s, order, k) - t;
        const float d = inner(r, r);
        const bool nearest = d < first;
        b = nearest ? a : (d < second ? k : b);
        a = nearest ? k : a;
        second = min(second, max(d, first));
        first = min(first, d);
    }
    const float3 p = node(s, order, a) - node(s, order, b), r = t - node(s, order, a);
    const float inv = 1.0f / inner(p, p), proj = inner(r, p), dt = gl[a] - gl[b];
    return float2(gl[a] + dt * proj * inv, sqrt(max(0.0f, first - proj * proj * inv)) * dt * sqrt(inv));
}

static inline float2 add_term(float2 a, float c, float2 b)
{
    return float2(fma(c, b.x, a.x), fma(c, b.y, a.y));
}

// F = sum_i (x_i(z) - target_i)^2 without complex conjugation and, with
// derivative, F'. The constant term is shifted first.
template <bool derivative>
static inline float2 evaluate(const threadgroup float *c, float3 t, float2 z, thread float2 &fp)
{
    float2 x = float2(c[0] - t.x, 0), y = float2(c[terms] - t.y, 0), w = float2(c[2 * terms] - t.z, 0);
    x = x + c[1] * z;
    y = y + c[terms + 1] * z;
    w = w + c[2 * terms + 1] * z;
    float2 dx = float2(c[1], 0), dy = float2(c[terms + 1], 0), dw = float2(c[2 * terms + 1], 0);
    float2 pm = float2(1, 0), p = z, dm = float2(0, 0), d = float2(1, 0);
    for (int k = 2; k < terms; ++k) {
        const float a = float(2 * k - 1) / float(k), b = float(1 - k) / float(k);
        const float2 next = float2(fma(a, fma(z.x, p.x, -z.y * p.y), b * pm.x),
                                   fma(a, fma(z.x, p.y, z.y * p.x), b * pm.y));
        x = add_term(x, c[k], next);
        y = add_term(y, c[terms + k], next);
        w = add_term(w, c[2 * terms + k], next);
        if (derivative) {
            // P'_k = P'_{k-2} + (2k-1) P_{k-1}.
            const float2 dn = add_term(dm, float(2 * k - 1), p);
            dx = add_term(dx, c[k], dn);
            dy = add_term(dy, c[terms + k], dn);
            dw = add_term(dw, c[2 * terms + k], dn);
            dm = d;
            d = dn;
        }
        pm = p;
        p = next;
    }
    if (derivative) fp = 2.0f * (times(x, dx) + times(y, dy) + times(w, dw));
    return times(x, x) + times(y, y) + times(w, w);
}

// 20 Newton steps, then 20 Muller steps on the last three points, each
// stopping at |step| < tol. Returns the step count (21-40 for Muller) or 0
// with a NaN root.
static inline int refine(const threadgroup float *c, float3 t, thread float2 &z)
{
    const float2 one = float2(1, 0);
    float2 prev = z, old = z, fp = float2(0), fo = float2(0), df;
    for (int k = 1; k <= 20; ++k) {
        const float2 f = evaluate<true>(c, t, z, df);
        const float2 step = over(-1.0f * f, df);
        old = prev;
        fo = fp;
        prev = z;
        fp = f;
        z = z + step;
        if (magnitude(step) < tol) return k;
    }
    for (int k = 21; k <= 40; ++k) {
        const float2 f = evaluate<false>(c, t, z, df);
        const float2 q = over(z - prev, prev - old), u = q + one;
        const float2 a = times(q, f) - times(times(q, u), fp) + times(times(q, q), fo);
        const float2 b = times(2.0f * q + one, f) - times(times(u, u), fp) + times(times(q, q), fo);
        const float2 h = times(u, f), s = principal_sqrt(times(b, b) - times(4.0f * a, h));
        const float2 d1 = b + s, d2 = b - s;
        const float2 den = magnitude(d1) > magnitude(d2) ? d1 : d2;
        const float2 step = over(times(-2.0f * (z - prev), h), den);
        old = prev;
        fo = fp;
        prev = z;
        fp = f;
        z = z + step;
        if (magnitude(step) < tol) return k;
    }
    z = float2(NAN, NAN);
    return 0;
}

struct Route {
    float major_inv, minor_inv;  // 2/(rho+1/rho) and 2/(rho-1/rho), rho = exp(20/order)

    float metric(float2 z, int panels) const
    {
        const float u = max(-1.0f, min(1.0f, z.x));
        const int j = min(panels - 1, int(float(panels) * (u + 1) * 0.5f));
        const float x = major_inv * (float(panels) * (z.x + 1) - float(2 * j + 1));
        const float y = minor_inv * float(panels) * z.y;
        return x * x + y * y;
    }

    bool inside(float2 z, int panels) const { return metric(z, panels) < 1; }

    // The first of 1, 4, 8 and 16 panels whose ellipse excludes z, or 4.
    int level(float2 z) const
    {
        const int panels[4] = {1, 4, 8, 16};
        for (int k = 0; k < 4; ++k)
            if (!(metric(z, panels[k]) < 1)) return k;
        return 4;
    }
};

// One step of the CPU's barycentric Newton loop on every node of the edge,
// in its order of summation in both passes.
static inline float2 polish_step(const threadgroup float *gl, const threadgroup float *lambda,
                                 const threadgroup float *s, int order, float3 t, float2 z)
{
    float2 weights[largest_order];
    float2 sum = float2(0), x = float2(0), y = float2(0), w = float2(0);
    for (int j = 0; j < order; ++j) {
        const float v = z.x - gl[j], norm = v * v + z.y * z.y;
        const float2 inv = float2(v / norm, -z.y / norm);
        const float2 q = lambda[j] * inv;
        weights[j] = times(q, inv);
        const float3 delta = node(s, order, j) - t;
        sum = sum + q;
        x = x + delta.x * q;
        y = y + delta.y * q;
        w = w + delta.z * q;
    }
    Divisor divisor;
    divisor.prepare(sum);
    x = divisor.divide(x);
    y = divisor.divide(y);
    w = divisor.divide(w);
    float2 dx = float2(0), dy = float2(0), dw = float2(0);
    for (int j = 0; j < order; ++j) {
        const float2 q = weights[j];
        const float3 r = node(s, order, j) - t;
        dx = dx + times(q, float2(x.x - r.x, x.y));
        dy = dy + times(q, float2(y.x - r.y, y.y));
        dw = dw + times(q, float2(w.x - r.z, w.y));
    }
    dx = divisor.divide(dx);
    dy = divisor.divide(dy);
    dw = divisor.divide(dw);
    return over(times(x, x) + times(y, y) + times(w, w), 2.0f * (times(x, dx) + times(y, dy) + times(w, dw)));
}

// Up to five steps, stopping when |step| <= 1e-8 |Im z| after the update:
// deliberately the CPU's threshold.
static inline int polish(const threadgroup float *gl, const threadgroup float *lambda,
                         const threadgroup float *s, int order, float3 t, thread float2 &z)
{
    for (int k = 1; k <= 5; ++k) {
        const float2 step = polish_step(gl, lambda, s, order, t, z);
        z = z - step;
        if (magnitude(step) <= 1e-8f * fabs(z.y)) return k;
    }
    return 5;
}

struct Arguments {
    Route ellipse;
    int optional;  // 1 seeds, 2 marked, 4 polish steps
};

// offsets(patches+1) int; tx(3,pairs); gl(order); sx(order,3,3,patches);
// coeff(16,3,3,patches); roots and seeds (2,3,pairs), real then imaginary;
// steps, levels, marked and polish (3,pairs) int.
static void solve(int order, const device int *offsets, const device float *tx, const device float *rule,
                  const device float *sx, const device float *coeff, device float2 *roots, device int *steps,
                  device int *levels, device float2 *seeds, device int *marked, device int *polish_steps,
                  constant Arguments &arguments, uint patch, int lane, threadgroup float *nodes,
                  threadgroup float *poly, threadgroup float *gl, threadgroup float *lambda,
                  threadgroup ushort *tasks, threadgroup atomic_int *used)
{
    const int start = offsets[patch], count = offsets[patch + 1] - start;
    if (count <= 0) return;
    for (int j = lane; j < 9 * order; j += THREADS) nodes[j] = sx[patch * uint(9 * order) + j];
    for (int j = lane; j < 9 * terms; j += THREADS) poly[j] = coeff[patch * uint(9 * terms) + j];
    if (lane < order) gl[lane] = rule[lane];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // The same barycentric weights serve the three edges of the patch.
    if (lane < order) {
        float product = 1;
        for (int j = 0; j < order; ++j)
            if (lane != j) product *= gl[lane] - gl[j];
        lambda[lane] = 1.0f / product;
    }
    const Route ellipse = arguments.ellipse;
    for (int base = 0; base < count; base += BATCH) {
        if (lane == 0) atomic_store_explicit(used, 0, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const int size = min(BATCH, count - base);
        // Adjacent lanes share an edge except at the two edge boundaries.
        for (int u = lane; u < 3 * size; u += THREADS) {
            const int e = (u >= size) + (u >= 2 * size), j = u - e * size;
            const uint i = uint(start + base + j), out = 3 * i + uint(e);
            const float3 t = float3(tx[3 * i], tx[3 * i + 1], tx[3 * i + 2]);
            float2 z = chord(gl, nodes + 3 * order * e, order, t);
            if (arguments.optional & 1) seeds[out] = z;
            if (arguments.optional & 2) marked[out] = ellipse.inside(z, 16);
            const int k = refine(poly + 3 * terms * e, t, z);
            const int l = k ? ellipse.level(z) : 3;
            roots[out] = z;
            steps[out] = k;
            levels[out] = l;
            if (l == 4)
                tasks[atomic_fetch_add_explicit(used, 1, memory_order_relaxed)] = ushort(3 * j + e);
            else if (arguments.optional & 4)
                polish_steps[out] = 0;
        }
        // Each task has its own output, so the order of the queue is immaterial.
        threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
        const int queued = atomic_load_explicit(used, memory_order_relaxed);
        for (int k = lane; k < queued; k += THREADS) {
            const int task = tasks[k], e = task % 3;
            const uint i = uint(start + base + task / 3), out = 3 * i + uint(e);
            const float3 t = float3(tx[3 * i], tx[3 * i + 1], tx[3 * i + 2]);
            float2 z = roots[out];
            const int iterations = polish(gl, lambda, nodes + 3 * order * e, order, t, z);
            roots[out] = z;
            if (arguments.optional & 4) polish_steps[out] = iterations;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

#define ROOTS_KERNEL(name, order)                                                                         \
    kernel void name(const device int *offsets [[buffer(0)]], const device float *tx [[buffer(1)]],       \
                     const device float *gl [[buffer(2)]], const device float *sx [[buffer(3)]],          \
                     const device float *coeff [[buffer(4)]], device float2 *roots [[buffer(5)]],         \
                     device int *steps [[buffer(6)]], device int *levels [[buffer(7)]],                   \
                     device float2 *seeds [[buffer(8)]], device int *marked [[buffer(9)]],                \
                     device int *polish_steps [[buffer(10)]], constant Arguments &arguments [[buffer(11)]], \
                     uint patch [[threadgroup_position_in_grid]], uint lane [[thread_index_in_threadgroup]]) \
    {                                                                                                     \
        threadgroup float nodes[9 * largest_order], poly[9 * terms], rule[largest_order], lambda[largest_order]; \
        threadgroup ushort tasks[3 * BATCH];                                                              \
        threadgroup atomic_int used;                                                                      \
        solve(order, offsets, tx, gl, sx, coeff, roots, steps, levels, seeds, marked, polish_steps,      \
              arguments, patch, int(lane), nodes, poly, rule, lambda, tasks, &used);                      \
    }

ROOTS_KERNEL(roots_ssq16, 16)
ROOTS_KERNEL(roots_ssq24, 24)
