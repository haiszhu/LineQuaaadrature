// Roots for the line quadrature of triangular patches in float pairs, one
// source patch per threadgroup, after src/linux_cuda/roots.cu. Each
// target-edge pair gets
//   * the chord seed of line_quad_root_initial_guess_r64,
//   * Newton on the first 16 Legendre coefficients with the stop rule of the
//     Apple ARM64 batch solver (src/apple_arm64/refine_batch.c): stop when
//     |dt| < tol or when the predicted next step 4|C||dt|^2 is below tol,
//   * the scalar Newton and Muller solver of line_quad_root_refine_r64 from
//     the seed when that stops without converging,
//   * the refinement level of linepot16_build_ssq_weights_r64 and, at level 4,
//     its barycentric Newton polish on all edge nodes, here on each edge's
//     samples less its linear Legendre part.
//
// Metal has no double. A value is two floats, high then low, about 48 bits.
// Compile in the safe math mode: the error terms vanish if the compiler
// reassociates them. The host supplies THREADS (threads in a threadgroup, a
// multiple of 32) and BATCH (targets per pass over the level-4 queue).
#include <metal_stdlib>
using namespace metal;

constant int terms = 16;        // Legendre coefficients of the common solve
constant int largest_order = 24;
constant float tol = 1e-15f;    // step tolerance of the CPU solvers

// One value in two floats, high then low.
struct Pair {
    float h, l;
};

static inline Pair quick(float a, float b)
{
    const float s = a + b;
    return Pair{s, b - (s - a)};
}

static inline Pair sum(float a, float b)
{
    const float s = a + b, v = s - a;
    return Pair{s, (a - (s - v)) + (b - v)};
}

static inline Pair prod(float a, float b)
{
    const float p = a * b;
    return Pair{p, fma(a, b, -p)};
}

static inline Pair operator+(Pair a, Pair b)
{
    Pair s = sum(a.h, b.h);
    const Pair t = sum(a.l, b.l);
    s = quick(s.h, s.l + t.h);
    return quick(s.h, s.l + t.l);
}

static inline Pair operator-(Pair a)
{
    return Pair{-a.h, -a.l};
}

static inline Pair operator-(Pair a, Pair b)
{
    return a + (-b);
}

static inline Pair operator*(Pair a, Pair b)
{
    const Pair p = prod(a.h, b.h);
    return quick(p.h, p.l + fma(a.h, b.l, a.l * b.h));
}

static inline Pair operator*(float a, Pair b)
{
    const Pair p = prod(a, b.h);
    return quick(p.h, fma(a, b.l, p.l));
}

static inline Pair root(Pair a)
{
    const float x = rsqrt(a.h), y = a.h * x;
    return quick(y, (a - prod(y, y)).h * (0.5f * x));
}

static inline bool less(Pair a, Pair b)
{
    return a.h < b.h || (a.h == b.h && a.l < b.l);
}

// 1/a from one float division and the residual of its product with a.
static inline Pair reciprocal(Pair a)
{
    const float first = 1.0f / a.h;
    return quick(first, (Pair{1.0f, 0.0f} - first * a).h * first);
}

static inline Pair load(const device float2 *p)
{
    return Pair{p->x, p->y};
}

// One value in three floats, about 72 bits: a position is its FP64 value
// exactly.
struct Triple {
    float h, m, l;
};

static inline Triple tidy(float a, float b, float c)
{
    const Pair s = sum(b, c), t = sum(a, s.h), u = sum(t.l, s.l);
    return Triple{t.h, u.h, u.l};
}

static inline Triple operator-(Triple a)
{
    return Triple{-a.h, -a.m, -a.l};
}

static inline Triple operator+(Triple x, Triple y)
{
    const Pair a = sum(x.h, y.h), b = sum(x.m, y.m), c = sum(a.l, b.h);
    return tidy(a.h, c.h, c.l + b.l + (x.l + y.l));
}

static inline Triple operator-(Triple x, Triple y)
{
    return x + (-y);
}

static inline Triple operator*(Triple x, Triple y)
{
    const Pair a = prod(x.h, y.h), b = prod(x.h, y.m), c = prod(x.m, y.h);
    const Pair d = sum(b.h, c.h), e = sum(a.l, d.h);
    return tidy(a.h, e.h, fma(x.h, y.l, fma(x.m, y.m, x.l * y.h)) + (b.l + c.l) + (d.l + e.l));
}

static inline Triple wide(Pair a, float low)
{
    return Triple{a.h, a.l, low};
}

static inline Pair narrow(Triple a)
{
    return Pair{a.h, a.m + a.l};
}

struct Complex {
    Pair x, y;
};

static inline Complex operator+(Complex a, Complex b)
{
    return Complex{a.x + b.x, a.y + b.y};
}

static inline Complex operator-(Complex a, Complex b)
{
    return Complex{a.x - b.x, a.y - b.y};
}

static inline Complex operator*(Pair a, Complex b)
{
    return Complex{a * b.x, a * b.y};
}

static inline Complex operator*(float a, Complex b)
{
    return Complex{a * b.x, a * b.y};
}

static inline Complex operator*(Complex a, Complex b)
{
    return Complex{a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x};
}

// A power of two that takes the larger part of b to [1,2), as column_scale
// does in quatapprox16's quaternion_lu.metal. Clamping the exponent keeps the
// scale normal at the finite extremes.
static inline float scale_of(Complex b)
{
    const float largest = max(fabs(b.x.h), fabs(b.y.h));
    return as_type<float>(max(1, 254 - (as_type<int>(largest) >> 23)) << 23);
}

// 1/b = s conj(s b)/|s b|^2 with the exact power-of-two scale s, so that the
// squared modulus neither overflows nor loses its low part.
static inline Complex reciprocal(Complex b)
{
    const float s = scale_of(b);
    const Complex c = Complex{s * b.x, -(s * b.y)};
    return (s * reciprocal(c.x * c.x + c.y * c.y)) * c;
}

static inline Complex operator/(Complex a, Complex b)
{
    return a * reciprocal(b);
}

// |a| in float, scaled so that the squares neither underflow nor overflow.
static inline float magnitude(Complex a)
{
    const float x = fabs(a.x.h), y = fabs(a.y.h), large = max(x, y);
    if (!(large > 0) || isinf(large)) return large;
    const float r = min(x, y) / large;
    return large * sqrt(1 + r * r);
}

// Complex float, for Newton's derivative terms.
static inline float2 times(float2 a, float2 b)
{
    return float2(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x);
}

static inline float size(float2 a)
{
    return magnitude(Complex{Pair{a.x, 0}, Pair{a.y, 0}});
}

// a/b with the power-of-two scale of reciprocal(Complex).
static inline float2 over(float2 a, float2 b)
{
    const float s = scale_of(Complex{Pair{b.x, 0}, Pair{b.y, 0}});
    const float2 c = float2(s * b.x, -(s * b.y));
    return times(a, c) * (s / (c.x * c.x + c.y * c.y));
}

// The principal square root of a scaled by an even power of two 4^m, so that
// its squared modulus stays in range, then unscaled by 2^-m exactly.
static inline Complex principal_sqrt(Complex a)
{
    if (a.x.h == 0 && a.y.h == 0) return a;
    const int m = -(((as_type<int>(max(fabs(a.x.h), fabs(a.y.h))) >> 23) - 127) >> 1);
    const float up = as_type<float>((127 + 2 * m) << 23), down = as_type<float>((127 - m) << 23);
    const Complex b = up * a;
    const Pair absolute = b.x.h < 0 ? -b.x : b.x;
    const Pair d = root(0.5f * (root(b.x * b.x + b.y * b.y) + absolute));
    const Pair other = (0.5f * b.y) * reciprocal(d);
    if (b.x.h >= 0) return down * Complex{d, other};
    return down * Complex{other.h < 0 ? -other : other, b.y.h < 0 ? -d : d};
}

struct Vector {
    Pair x, y, z;
};

static inline Vector operator-(Vector a, Vector b)
{
    return Vector{a.x - b.x, a.y - b.y, a.z - b.z};
}

static inline Pair dot(Vector a, Vector b)
{
    return a.x * b.x + a.y * b.y + a.z * b.z;
}

// Node k of an edge stored as three rows of order samples.
static inline Vector node(const threadgroup Pair *s, int order, int k)
{
    return Vector{s[k], s[order + k], s[2 * order + k]};
}

// The chord seed of line_quad_root_initial_guess_r64: project the target on
// the chord through the two nearest nodes, keeping the first on ties.
static inline Complex chord(const threadgroup Pair *gl, const threadgroup Pair *s, int order, Vector t)
{
    Pair first = Pair{INFINITY, 0}, second = Pair{INFINITY, 0};
    int a = 0, b = 0;
    for (int k = 0; k < order; ++k) {
        const Vector r = node(s, order, k) - t;
        const Pair d = dot(r, r);
        if (less(d, first)) {
            second = first;
            b = a;
            first = d;
            a = k;
        } else if (less(d, second)) {
            second = d;
            b = k;
        }
    }
    const Vector p = node(s, order, a) - node(s, order, b), r = t - node(s, order, a);
    const Pair inv = reciprocal(dot(p, p)), proj = dot(r, p), dt = gl[a] - gl[b];
    Pair across = first - proj * proj * inv;
    if (across.h < 0) across = Pair{0, 0};
    const Pair height = across.h == 0 ? Pair{0, 0} : root(across);
    return Complex{gl[a] + dt * proj * inv, height * dt * root(inv)};
}

// F = c.c and, with derivative, G = c.c' = F'/2 and the speed c'.c', for
// c(z) = x(z) - target from 16 Legendre coefficients. The constant term is
// shifted first, as in src/linux_cuda/roots.cu. F, which vanishes at the root,
// needs pairs; Newton needs only the leading bits of G and the speed, so the
// derivative terms are in float.
struct Series {
    Complex f;
    float2 g, speed;
};

template <bool derivative>
static inline Series evaluate(const threadgroup Pair *c, Vector t, Complex z)
{
    const Pair zero = Pair{0, 0};
    Complex x = Complex{c[0] - t.x, zero}, y = Complex{c[terms] - t.y, zero},
            w = Complex{c[2 * terms] - t.z, zero};
    x = x + c[1] * z;
    y = y + c[terms + 1] * z;
    w = w + c[2 * terms + 1] * z;
    float2 dx = float2(c[1].h, 0), dy = float2(c[terms + 1].h, 0), dw = float2(c[2 * terms + 1].h, 0);
    float2 dm = float2(0), d = float2(1, 0);
    Complex pm = Complex{Pair{1, 0}, zero}, p = z;
    for (int k = 2; k < terms; ++k) {
        // P_k = ((2k-1) z P_{k-1} - (k-1) P_{k-2})/k, with the quotients in pairs.
        const float a = float(2 * k - 1), b = float(1 - k), q = 1.0f / float(k);
        const Pair qk = quick(q, fma(-q, float(k), 1.0f) * q);
        const Complex next = qk * (a * (z * p) + b * pm);
        x = x + c[k] * next;
        y = y + c[terms + k] * next;
        w = w + c[2 * terms + k] * next;
        if (derivative) {
            // P'_k = P'_{k-2} + (2k-1) P_{k-1}.
            const float2 dn = dm + a * float2(p.x.h, p.y.h);
            dx += c[k].h * dn;
            dy += c[terms + k].h * dn;
            dw += c[2 * terms + k].h * dn;
            dm = d;
            d = dn;
        }
        pm = p;
        p = next;
    }
    Series s;
    s.f = x * x + y * y + w * w;
    if (derivative) {
        s.g = times(float2(x.x.h, x.y.h), dx) + times(float2(y.x.h, y.y.h), dy) + times(float2(w.x.h, w.y.h), dw);
        s.speed = times(dx, dx) + times(dy, dy) + times(dw, dw);
    }
    return s;
}

// A Newton step -F/(2G) in float, from F's leading part.
static inline Complex newton_step(Series s)
{
    const float2 dt = -0.5f * over(float2(s.f.x.h, s.f.y.h), s.g);
    return Complex{Pair{dt.x, 0}, Pair{dt.y, 0}};
}

// The scalar solver of line_quad_root_refine_r64 from the seed z: 20 Newton
// steps, then 20 Muller steps on the last three points, each stopping at
// |dt| < tol. Returns the step count (21-40 for Muller) or 0 with a NaN root.
// Past an edge's end, on the edge's own line, z meets its conjugate: the steps
// near that double root stay at the rounding of x, above tol. The point after
// the shortest one then is the root, if that step was under 1e-10; polish
// refines it.
static inline int scalar_refine(const threadgroup Pair *c, Vector t, thread Complex &z)
{
    const Complex none = Complex{Pair{0, 0}, Pair{0, 0}}, one = Complex{Pair{1, 0}, Pair{0, 0}};
    Complex tp = z, tpp = z, fp = none, fpp = none, best = z;
    float shortest = 1e-10f;
    for (int k = 1; k <= 20; ++k) {
        const Series s = evaluate<true>(c, t, z);
        const Complex dt = newton_step(s);
        tpp = tp;
        fpp = fp;
        fp = s.f;
        tp = z;
        z = z + dt;
        const float step = magnitude(dt);
        if (step < tol) return k;
        if (step < shortest) {
            shortest = step;
            best = z;
        }
    }
    for (int k = 21; k <= 40; ++k) {
        const Complex f = evaluate<false>(c, t, z).f;
        const Complex q = (z - tp) / (tp - tpp), u = q + one;
        const Complex a = q * f - q * u * fp + q * q * fpp;
        const Complex b = (2.0f * q + one) * f - u * u * fp + q * q * fpp;
        const Complex h = u * f, s = principal_sqrt(b * b - 4.0f * (a * h));
        const Complex d1 = b + s, d2 = b - s;
        const Complex dt = (-2.0f * ((z - tp) * h)) / (magnitude(d1) > magnitude(d2) ? d1 : d2);
        tpp = tp;
        fpp = fp;
        fp = f;
        tp = z;
        z = z + dt;
        const float step = magnitude(dt);
        if (step < tol) return k;
        if (step < shortest) {
            shortest = step;
            best = z;
        }
    }
    if (shortest < 1e-10f) {
        z = best;
        return 40;
    }
    z = Complex{Pair{NAN, NAN}, Pair{NAN, NAN}};
    return 0;
}

// Newton with the batch solver's stop rule, then the scalar solver from the
// seed if that has not stopped after 20 steps or meets a zero or nonfinite
// Newton denominator.
static inline int refine(const threadgroup Pair *c, Vector t, thread Complex &z)
{
    const Complex seed = z;
    for (int k = 1; k <= 20; ++k) {
        const Series s = evaluate<true>(c, t, z);
        if (!(fabs(s.g.x) + fabs(s.g.y) > 0) || !isfinite(s.g.x) || !isfinite(s.g.y) || !isfinite(s.f.x.h) ||
            !isfinite(s.f.y.h))
            break;
        const Complex dt = newton_step(s);
        z = z + dt;
        // |dt| < tol, or 4 |C| |dt|^2 < tol with C = (c'.c')/(2 G), in an
        // order that cannot underflow to a false stop.
        const float step = magnitude(dt);
        if (step < tol || 2.0f * size(s.speed) * step * (step / size(s.g)) < tol) return k;
    }
    z = seed;
    return scalar_refine(c, t, z);
}

struct Route {
    Pair major_inv, minor_inv;  // 2/(rho+1/rho) and 2/(rho-1/rho), rho = exp(20/order)

    // (a/major)^2 + (b/minor)^2 < 1 in the nearest subpanel of the given
    // count, as linepot16_build_ssq_weights_r64 measures it.
    bool inside(Complex z, int panels) const
    {
        const float position = clamp(z.x.h, -1.0f, 1.0f);
        const int segment = min(panels, 1 + int(floor(float(panels) * (position + 1) * 0.5f)));
        const Pair local = float(panels) * (z.x + Pair{1, 0}) - Pair{float(2 * segment - 1), 0};
        const Pair a = major_inv * local, b = minor_inv * (float(panels) * z.y);
        return less(a * a + b * b, Pair{1, 0});
    }

    // The first of 1, 4, 8 and 16 panels whose ellipse excludes z, or 4.
    int level(Complex z) const
    {
        const int panels[4] = {1, 4, 8, 16};
        for (int k = 0; k < 4; ++k)
            if (!inside(z, panels[k])) return k;
        return 4;
    }
};

// The barycentric Newton loop of linepot16_build_ssq_weights_r64: up to five
// steps, stopping when |step| <= 1e-8 |Im z| after the update. The root error
// is the interpolant's rounding over |x'|, and the weights and the solid
// angle amplify it by 1/Im z. The interpolant reproduces lines, so
// x(z) = I[u](z) + a + b z - t exactly, where a + b t is the edge's linear
// Legendre part and u its samples less that line, about 50 times smaller on a
// sphere's patches. u is formed once a patch and a - t + b Re z each step in
// three floats, where the terms are the size of the patch and their sum the
// target's distance from the edge; the rest is pairs of that small size.
// The derivative sums share the pass: sum q2 (I - u) = I sum q2 - sum q2 u.
struct Point {
    Triple x, y, z;
};

static inline int polish(const threadgroup Pair *gl, const threadgroup Pair *lambda, const threadgroup Pair *u,
                         int order, Point a, Point b, Point t, thread Complex &z)
{
    const Complex none = Complex{Pair{0, 0}, Pair{0, 0}};
    const Point offset = Point{a.x - t.x, a.y - t.y, a.z - t.z};
    const Vector slope = Vector{narrow(b.x), narrow(b.y), narrow(b.z)};
    for (int k = 1; k <= 5; ++k) {
        Complex total = none, square = none, x = none, y = none, w = none, dx = none, dy = none, dw = none;
        for (int j = 0; j < order; ++j) {
            const Pair v = z.x - gl[j], r = reciprocal(v * v + z.y * z.y);
            const Complex inv = Complex{v * r, -(z.y * r)};
            const Complex q = lambda[j] * inv, q2 = q * inv;
            const Vector d = node(u, order, j);
            total = total + q;
            square = square + q2;
            x = x + d.x * q;
            y = y + d.y * q;
            w = w + d.z * q;
            dx = dx + d.x * q2;
            dy = dy + d.y * q2;
            dw = dw + d.z * q2;
        }
        const Complex scale = reciprocal(total);
        x = x * scale;
        y = y * scale;
        w = w * scale;
        dx = (x * square - dx) * scale + Complex{slope.x, Pair{0, 0}};
        dy = (y * square - dy) * scale + Complex{slope.y, Pair{0, 0}};
        dw = (w * square - dw) * scale + Complex{slope.z, Pair{0, 0}};
        const Triple re = wide(z.x, 0);
        x = x + Complex{narrow(offset.x + b.x * re), slope.x * z.y};
        y = y + Complex{narrow(offset.y + b.y * re), slope.y * z.y};
        w = w + Complex{narrow(offset.z + b.z * re), slope.z * z.y};
        const Complex step = (x * x + y * y + w * w) / (2.0f * (x * dx + y * dy + w * dw));
        z = z - step;
        if (magnitude(step) <= 1e-8f * fabs(z.y.h)) return k;
    }
    return 5;
}

struct Arguments {
    Route ellipse;
    int optional;              // 1 seeds, 2 marked, 4 polish steps, 8 third floats
    float2 gl[largest_order];  // Gauss nodes and their barycentric weights,
    float2 lambda[largest_order];  // formed in FP64 by the host
    float gl_low[largest_order];   // the nodes' third floats
};

// offsets(patches+1) int; tx(2,3,pairs); sx(2,order,3,3,patches);
// coeff(2,16,3,3,patches); roots and seeds (4,3,pairs) as (re high, re low,
// im high, im low); steps, levels, marked and polish (3,pairs) int. The
// third floats, read only when the host supplies them: tx_low(3,pairs),
// sx_low(order,3,3,patches) and coeff_low(2,3,3,patches), the constant and
// linear coefficients'.
static void solve(int order, const device int *offsets, const device float2 *tx, const device float2 *sx,
                  const device float2 *coeff, const device float *tx_low, const device float *sx_low,
                  const device float *coeff_low, device float4 *roots, device int *steps,
                  device int *levels, device float4 *seeds, device int *marked, device int *polish_steps,
                  constant Arguments &arguments, uint patch, int lane, threadgroup Pair *nodes,
                  threadgroup Pair *poly, threadgroup Pair *gl, threadgroup Pair *lambda, threadgroup Pair *line,
                  threadgroup ushort *tasks, threadgroup atomic_int *used)
{
    const int start = offsets[patch], count = offsets[patch + 1] - start;
    if (count <= 0) return;
    for (int j = lane; j < 9 * order; j += THREADS) nodes[j] = load(sx + patch * uint(9 * order) + j);
    for (int j = lane; j < 9 * terms; j += THREADS) poly[j] = load(coeff + patch * uint(9 * terms) + j);
    if (lane < order) {
        gl[lane] = Pair{arguments.gl[lane].x, arguments.gl[lane].y};
        lambda[lane] = Pair{arguments.lambda[lane].x, arguments.lambda[lane].y};
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // Each edge's samples less its linear Legendre part, for the polish.
    const bool low = arguments.optional & 8;
    const uint first = patch * 18u;
    for (int u = lane; u < 9 * order; u += THREADS) {
        const int row = u / order, j = u - row * order;
        const Triple s = wide(nodes[u], low ? sx_low[patch * uint(9 * order) + u] : 0.0f),
                     a = wide(poly[row * terms], low ? coeff_low[first + 2 * row] : 0.0f),
                     b = wide(poly[row * terms + 1], low ? coeff_low[first + 2 * row + 1] : 0.0f);
        line[u] = narrow(s - a - b * wide(gl[j], arguments.gl_low[j]));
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
            const Vector t = Vector{load(tx + 3 * i), load(tx + 3 * i + 1), load(tx + 3 * i + 2)};
            Complex z = chord(gl, nodes + 3 * order * e, order, t);
            if (arguments.optional & 1) seeds[out] = float4(z.x.h, z.x.l, z.y.h, z.y.l);
            if (arguments.optional & 2) marked[out] = ellipse.inside(z, 16);
            const int k = refine(poly + 3 * terms * e, t, z);
            const int l = k ? ellipse.level(z) : 3;
            roots[out] = float4(z.x.h, z.x.l, z.y.h, z.y.l);
            steps[out] = k;
            levels[out] = l;
            if (l == 4)
                tasks[atomic_fetch_add_explicit(used, 1, memory_order_relaxed)] = ushort(3 * j + e);
            else if (arguments.optional & 4)
                polish_steps[out] = 0;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
        const int queued = atomic_load_explicit(used, memory_order_relaxed);
        for (int k = lane; k < queued; k += THREADS) {
            const int task = tasks[k], e = task % 3;
            const uint i = uint(start + base + task / 3), out = 3 * i + uint(e);
            const Vector t = Vector{load(tx + 3 * i), load(tx + 3 * i + 1), load(tx + 3 * i + 2)};
            const float4 r = roots[out];
            Complex z = Complex{Pair{r.x, r.y}, Pair{r.z, r.w}};
            const threadgroup Pair *c = poly + 3 * terms * e;
            Point a, b, x;
            a.x = wide(c[0], low ? coeff_low[first + 6 * e] : 0.0f);
            b.x = wide(c[1], low ? coeff_low[first + 6 * e + 1] : 0.0f);
            a.y = wide(c[terms], low ? coeff_low[first + 6 * e + 2] : 0.0f);
            b.y = wide(c[terms + 1], low ? coeff_low[first + 6 * e + 3] : 0.0f);
            a.z = wide(c[2 * terms], low ? coeff_low[first + 6 * e + 4] : 0.0f);
            b.z = wide(c[2 * terms + 1], low ? coeff_low[first + 6 * e + 5] : 0.0f);
            x.x = wide(t.x, low ? tx_low[3 * i] : 0.0f);
            x.y = wide(t.y, low ? tx_low[3 * i + 1] : 0.0f);
            x.z = wide(t.z, low ? tx_low[3 * i + 2] : 0.0f);
            const int iterations = polish(gl, lambda, line + 3 * order * e, order, a, b, x, z);
            roots[out] = float4(z.x.h, z.x.l, z.y.h, z.y.l);
            if (arguments.optional & 4) polish_steps[out] = iterations;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

#define ROOTS_KERNEL(name, order)                                                                         \
    kernel void name(const device int *offsets [[buffer(0)]], const device float2 *tx [[buffer(1)]],      \
                     const device float2 *sx [[buffer(2)]], const device float2 *coeff [[buffer(3)]],     \
                     device float4 *roots [[buffer(4)]], device int *steps [[buffer(5)]],                 \
                     device int *levels [[buffer(6)]], device float4 *seeds [[buffer(7)]],                \
                     device int *marked [[buffer(8)]], device int *polish_steps [[buffer(9)]],            \
                     constant Arguments &arguments [[buffer(10)]],                                        \
                     const device float *tx_low [[buffer(11)]], const device float *sx_low [[buffer(12)]], \
                     const device float *coeff_low [[buffer(13)]],                                        \
                     uint patch [[threadgroup_position_in_grid]], uint lane [[thread_index_in_threadgroup]]) \
    {                                                                                                     \
        threadgroup Pair nodes[9 * largest_order], poly[9 * terms], rule[largest_order],                 \
            lambda[largest_order], line[9 * largest_order];                                               \
        threadgroup ushort tasks[3 * BATCH];                                                              \
        threadgroup atomic_int used;                                                                      \
        solve(order, offsets, tx, sx, coeff, tx_low, sx_low, coeff_low, roots, steps, levels, seeds,     \
              marked, polish_steps,                                                                       \
              arguments, patch, int(lane), nodes, poly, rule, lambda, line, tasks, &used);                \
    }

ROOTS_KERNEL(roots_ssq16, 16)
ROOTS_KERNEL(roots_ssq24, 24)
