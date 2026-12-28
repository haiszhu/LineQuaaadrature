// The swap edges of the DLPn at order 16, in float pairs, as quatapprox16's src/linux_cuda/swaps_vr16.cu, with the
// arithmetic and the projection onto the root that the close sums of rrq16_close.metal, compiled after this file, take too.
//
// Metal has no double. A value is two floats, high then low, about 48 bits,
// or three, about 72. The remainder needs the edge at the root, r(z), which
// is as small as the target's distance from the edge while its samples are
// the size of the patch. As in rootfinder16's polish, the interpolant
// reproduces lines, so r(z) = I[u](z) + a - t + b z, where a + b t is the
// edge's linear Legendre part and u its samples less that line: I[u] in
// pairs, a - t + b Re z in three floats. A node less the target is likewise
// taken in three floats. Compile in the safe math mode: the error terms
// vanish if the compiler reassociates them. The host supplies THREADS
// (threads in a threadgroup, a multiple of 32).
#include <metal_stdlib>
using namespace metal;

constant int largest_order = 24;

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

// One value in three floats: a position is its FP64 value exactly.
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

// A power of two that takes a float of the size of largest to [1,2), as in
// rootfinder16's roots.metal. Clamping the exponent keeps the scale normal
// at the finite extremes.
static inline float scale_of(float largest)
{
    return as_type<float>(max(1, 254 - ((as_type<int>(largest) & 0x7fffffff) >> 23)) << 23);
}

// 1/b = s conj(s b)/|s b|^2 with the exact power-of-two scale s, so that the
// squared modulus neither overflows nor loses its low part.
static inline Complex reciprocal(Complex b)
{
    const float s = scale_of(max(fabs(b.x.h), fabs(b.y.h)));
    const Complex c = Complex{s * b.x, -(s * b.y)};
    return (s * reciprocal(c.x * c.x + c.y * c.y)) * c;
}

struct Arguments {
    float2 gl[largest_order];      // Gauss nodes
    float2 lambda[largest_order];  // sqrt((1 - t^2) w) (-1)^k: their barycentric weights up to a factor
    float2 two_pi, scale;          // 2 pi and -1/(4 pi)
    float gl_low[largest_order];   // the nodes' third floats
};

// swap_projection of layerpot16's lap3d_close.f90 for edge e of pair j, whose
// root is z: the nodes' cardinal values at z before their common scale, and
// the projection whose product with the fields at z is the remainder. r, dy
// and moment are its factors, for other numerators with two factors of r. r(z)
// and each node less the target come from the three-float positions, then
// turn into the patch frame. The arguments are contract's.
struct Projection {
    Complex cardinal[largest_order], scale, proj[3], r[3], dy[3], moment;
};

static Projection swap_projection(int order, uint patch, uint j, uint e, Complex z, const device float2 *w1,
                                  const device float2 *w3, const device float2 *deriv, const device float2 *frame,
                                  const device float2 *line, const device float2 *sx, const device float *sx_low,
                                  const device float2 *coeff, const device float *coeff_low, const device float2 *tx,
                                  const device float *tx_low, constant Arguments &arguments)
{
    const uint rows = uint(3 * order), h = rows * j + e * uint(order);
    const uint row = (3 * patch + e) * 3, node = (rows * patch + e * uint(order)) * 3;
    const Complex none = Complex{Pair{0, 0}, Pair{0, 0}};
    Projection p;
    Triple t[3];
    for (uint c = 0; c < 3; ++c) t[c] = wide(load(tx + 3 * j + c), tx_low[3 * j + c]);
    const Pair alpha = load(frame + 12), cube = reciprocal(alpha * alpha * alpha);
    Complex total = none, moment = none, u[3] = {none, none, none}, tz[3] = {none, none, none};
    for (int l = 0; l < order; ++l) {
        const Pair lambda = Pair{arguments.lambda[l].x, arguments.lambda[l].y};
        // Re z less the node, which is close to it at the nodes nearest the target.
        const Pair v = narrow(wide(z.x, 0) - Triple{arguments.gl[l].x, arguments.gl[l].y, arguments.gl_low[l]});
        const Complex cardinal = lambda * reciprocal(Complex{v, z.y});
        p.cardinal[l] = cardinal;
        total = total + cardinal;
        Pair d[3];
        float largest = 0;
        for (uint c = 0; c < 3; ++c) {
            const uint i = uint(order) * (row + c) + uint(l);
            u[c] = u[c] + load(line + i) * cardinal;
            tz[c] = tz[c] + load(deriv + node + 3 * uint(l) + c) * cardinal;
            d[c] = narrow(wide(load(sx + i), sx_low[i]) - t[c]);
            largest = max(largest, fabs(d[c].h));
        }
        // (w3 - w1)/|alpha d|^3, with d scaled to size one first so that its
        // cube stays a normal float.
        const float s = scale_of(largest);
        const Pair x = s * d[0], y = s * d[1], w = s * d[2], r2 = x * x + y * y + w * w;
        const Pair m = (s * (s * (s * (load(w3 + h + l) - load(w1 + h + l))))) * (cube * reciprocal(r2 * root(r2)));
        moment = moment - Complex{v * m, -(z.y * m)};
    }
    p.scale = reciprocal(total);
    Complex dot = none;
    for (uint c = 0; c < 3; ++c) {
        const Triple a = wide(load(coeff + 16 * (row + c)), coeff_low[2 * (row + c)]),
                     b = wide(load(coeff + 16 * (row + c) + 1), coeff_low[2 * (row + c) + 1]);
        const Complex part = u[c] * p.scale;
        u[c] = Complex{part.x + narrow(a - t[c] + b * wide(z.x, 0)), part.y + narrow(b) * z.y};
    }
    for (uint c = 0; c < 3; ++c) {
        p.r[c] = alpha * (load(frame + c) * u[0] + load(frame + 3 + c) * u[1] + load(frame + 6 + c) * u[2]);
        p.dy[c] = tz[c] * p.scale;
        dot = dot + p.r[c] * p.dy[c];
    }
    const Pair inv = reciprocal(z.y);
    const Complex factor = inv * (dot * moment);
    for (uint c = 0; c < 3; ++c) p.proj[c] = p.r[c] * factor;
    p.moment = inv * moment;
    return p;
}

// Three pairs, or triples, or their complex kinds.
template <typename T>
struct Three {
    T x, y, z;
};

// alpha R v, a vector turned into the patch frame, in three floats: v is an
// FP64 difference or tangent exactly and the frame's pairs are taken as they
// are. DLPn's sum takes its nodes less the target and its tangents this way.
static inline Three<Triple> turned(const device float2 *frame, Triple v0, Triple v1, Triple v2)
{
    const Triple alpha = wide(load(frame + 12), 0);
    return Three<Triple>{
        alpha * (wide(load(frame), 0) * v0 + wide(load(frame + 3), 0) * v1 + wide(load(frame + 6), 0) * v2),
        alpha * (wide(load(frame + 1), 0) * v0 + wide(load(frame + 4), 0) * v1 + wide(load(frame + 7), 0) * v2),
        alpha * (wide(load(frame + 2), 0) * v0 + wide(load(frame + 5), 0) * v1 + wide(load(frame + 8), 0) * v2)};
}

// r x d from the three floats. An edge node less a target near the edge is
// nearly along the tangent: the product is far smaller than |r||d|, and a
// pair's rounding of either factor shows in it.
static inline Three<Pair> cross(Three<Triple> r, Three<Triple> d)
{
    return Three<Pair>{narrow(r.y * d.z - r.z * d.y), narrow(r.z * d.x - r.x * d.z), narrow(r.x * d.y - r.y * d.x)};
}

// The swap edges of DLPn, after project_swaps of swaps_vr16.cu, once for all
// densities. An edge whose slot(3,pairs) is not negative has a nonreal root z
// and takes the 1/R weights at its nodes for every power, and the remainders
// at z, with w for t - conj z and v for t - z:
//   Im(N3(z) sum (w3 - w1) w/R^3)/Im z,
//   Im(N5(z) sum (w5 - w1) w/R^5 + B(z) sum (w3 - w1) |v|^2 w/R^5)/Im z,
//   B = (N5' - Im N5/Im z)/(2i Im z),
// for a third-power numerator N3 and the fifth power's N5 = 3 r_c b.F, with
// b = r x (r x d) and the prime along the edge. r, d and F are interpolated to
// z on their own, r as in swap_projection, and r.r = 0 there. To stay in a
// float's range r(z) is taken over Im z, near one in size, and the fifth
// power's sums in lengths times the power of two sc, near one over the
// distance to the nearest node. Beyond an edge's end z may be real up to
// rounding, and r vanishes there. If |Im z| is under near_real, the imaginary
// parts at z are Im z times the derivatives, which rounding does not reach.
// |Im z| is also kept above lowest times the distance to the end. That changes
// the sums by the square of lowest, and b keeps its term -(r.r) d, no longer
// zero. Out, in the patch frame, with every weight included:
//   cubic(2,3,order,slots), the node's vector T with sum T.F_c for the dot;
//   jacobian(2,9*order+12,slots), D(3,3) with sum_l D(l,c) F_l at each node,
//   then U(3,3) with sum_l U(l,c) l_l and the solid angle's J(3).
// local_deriv holds the setup's tangents in the frame and deriv with
// deriv_low those in the caller's axes; the other arguments are contract's.
constant float near_real = 0x1p-22f, lowest = 0x1p-20f;

// What project_swaps and the Stokes DLPn's edge term take at the root z of a
// swapped edge, in the patch frame. p has the cardinals at z with their common
// scale included, and dy. r and rp are r(z) over Im z and the derivative of r
// at z, dp that of the tangent and slopes those of the cardinals, whose sum is
// zero: anchor is the largest cardinal's node. For numerators N3 = y^2 A and
// N5 = y^3 B with N5' = y^2 C, y = Im z, the remainders are Im(y moment A) and
// three times the fifth power's Im(value5 B + slope5 C), the 3 included.
//
// The moments take the powers of 1/R at the nodes, as project_swaps states
// them. With ratio they take those of 1/|t - z| instead, and the numerators the
// powers of H = R^2/|t - z|^2 at z, interpolated on its own with its
// derivative, as lp16_sto3ddlpn_closepanel_r64 does: H is far smoother along a
// curved edge than H^(-5/2).
struct Fifth {
    Projection p;
    Complex slopes[largest_order], r[3], rp[3], dp[3], moment, value5, slope5;
    Pair y;
    uint anchor;
    bool flat;
};

// 1/sqrt(a) for a with a positive real part of ordinary size: a float's root
// and one Newton step.
static inline Complex inverse_root(Complex a)
{
    const float size = sqrt(a.x.h * a.x.h + a.y.h * a.y.h), x = sqrt(0.5f * (size + a.x.h)), y = 0.5f * a.y.h / x;
    const Complex first = Complex{Pair{x / size, 0}, Pair{-y / size, 0}}, square = a * (first * first);
    return 0.5f * (first * Complex{Pair{3, 0} - square.x, -square.y});
}

static Fifth fifth_projection(bool ratio, int order, uint patch, uint j, uint e, float4 q, const device float2 *w1,
                              const device float2 *w3, const device float2 *w5, const device float2 *local_deriv,
                              const device float2 *frame, const device float2 *line, const device float2 *sx,
                              const device float *sx_low, const device float2 *coeff, const device float *coeff_low,
                              const device float2 *tx, const device float *tx_low, constant Arguments &arguments)
{
    const uint rows = uint(3 * order), n = uint(order), h = rows * j + e * n, row = (3 * patch + e) * 3,
               node = 3 * (rows * patch + e * n);
    const Complex none = Complex{Pair{0, 0}, Pair{0, 0}};
    const Pair alpha = load(frame + 12);
    const float beyond = (fabs(q.x) - 1) + (q.x > 0 ? q.y : -q.y);
    const Complex z = Complex{Pair{q.x, q.y}, fabs(q.z) < lowest * beyond ? Pair{copysign(lowest * beyond, q.z), 0}
                                                                         : Pair{q.z, q.w}};
    Fifth f;
    f.flat = beyond > 0 && fabs(q.z) < near_real;
    f.y = z.y;
    f.p = swap_projection(order, patch, j, e, z, w1, w3, local_deriv, frame, line, sx, sx_low, coeff, coeff_low, tx,
                          tx_low, arguments);
    thread Projection &p = f.p;
    Triple t[3];
    for (uint c = 0; c < 3; ++c) t[c] = wide(load(tx + 3 * j + c), tx_low[3 * j + c]);
    // The fifth power's two moments, the cardinals at z and the sum of
    // cardinal/(z - t).
    Complex m5 = none, m35 = none, slope = none;
    Pair H[largest_order];
    f.anchor = 0;
    float largest = 0, nearest = INFINITY;
    for (uint k = 0; k < n; ++k) {
        float size = 0;
        for (uint c = 0; c < 3; ++c)
            size = max(size, fabs(narrow(wide(load(sx + n * (row + c) + k), sx_low[n * (row + c) + k]) - t[c]).h));
        nearest = min(nearest, ratio ? max(fabs(z.x.h - arguments.gl[k].x), fabs(z.y.h)) : size);
    }
    const float sc = scale_of(nearest);
    for (uint k = 0; k < n; ++k) {
        Triple b[3];
        for (uint c = 0; c < 3; ++c) {
            const uint i = n * (row + c) + k;
            b[c] = wide(load(sx + i), sx_low[i]) - t[c];
        }
        const Three<Triple> wide_r = turned(frame, b[0], b[1], b[2]);
        const Pair r[3] = {narrow(wide_r.x), narrow(wide_r.y), narrow(wide_r.z)},
                   inv = reciprocal(root(r[0] * r[0] + r[1] * r[1] + r[2] * r[2])), first = load(w1 + h + k);
        const Pair v = narrow(wide(z.x, 0) - Triple{arguments.gl[k].x, arguments.gl[k].y, arguments.gl_low[k]});
        const Pair sv = sc * v, sy = sc * z.y,
                   near = ratio ? reciprocal(root(sv * sv + sy * sy)) : (1 / sc) * inv;
        if (ratio) {
            const Pair part = near * reciprocal((1 / sc) * inv);
            H[k] = part * part;
        }
        const Pair five = ((((load(w5 + h + k) - first) * near) * near) * near) * near * near,
                   third = ((((load(w3 + h + k) - first) * near) * near) * near) * ((sv * near) * (sv * near) +
                                                                                    (sy * near) * (sy * near));
        m5 = m5 + Complex{-(sv * five), sy * five};
        m35 = m35 + Complex{-(sv * third), sy * third};
        p.cardinal[k] = p.cardinal[k] * p.scale;
        slope = slope + p.cardinal[k] * reciprocal(Complex{v, z.y});
        const float size = max(fabs(p.cardinal[k].x.h), fabs(p.cardinal[k].y.h));
        if (size > largest) {
            largest = size;
            f.anchor = k;
        }
    }
    // The derivatives of the cardinals, of r and of d at z. They sum
    // to zero: the anchor's, the largest, is less the others', and
    // the samples are taken less the anchor's.
    Complex u[3] = {none, none, none}, last = none;
    for (uint c = 0; c < 3; ++c) f.dp[c] = none;
    for (uint k = 0; k < n; ++k) {
        if (k == f.anchor) continue;
        const Pair v = narrow(wide(z.x, 0) - Triple{arguments.gl[k].x, arguments.gl[k].y, arguments.gl_low[k]});
        const Complex s = p.cardinal[k] * (slope - reciprocal(Complex{v, z.y}));
        f.slopes[k] = s;
        last = last - s;
        for (uint c = 0; c < 3; ++c) {
            const uint i = n * (row + c);
            u[c] = u[c] + (load(line + i + k) - load(line + i + f.anchor)) * s;
            f.dp[c] = f.dp[c] + (load(local_deriv + node + 3 * k + c) - load(local_deriv + node + 3 * f.anchor + c)) * s;
        }
    }
    f.slopes[f.anchor] = last;
    for (uint c = 0; c < 3; ++c) u[c].x = u[c].x + load(coeff + 16 * (row + c) + 1);
    for (uint c = 0; c < 3; ++c)
        f.rp[c] = alpha * (load(frame + c) * u[0] + load(frame + 3 + c) * u[1] + load(frame + 6 + c) * u[2]);
    if (f.flat) {
        for (uint c = 0; c < 3; ++c) {
            p.r[c].y = z.y * f.rp[c].x;
            p.dy[c].y = z.y * f.dp[c].x;
        }
        for (uint k = 0; k < n; ++k) p.cardinal[k].y = z.y * f.slopes[k].x;
    }
    const Pair inv = reciprocal(z.y);
    for (uint c = 0; c < 3; ++c) f.r[c] = inv * p.r[c];
    // The moments with the powers of Im z that r and b leave, and sc^2,
    // which the scaled lengths leave.
    const Pair sy = sc * z.y, back = Pair{3 * sc * sc, 0};
    f.moment = z.y * p.moment;
    f.value5 = back * Complex{sy * (sy * m5.x) + 0.5f * m35.x, sy * (sy * m5.y)};
    f.slope5 = back * Complex{0.5f * m35.y, -(0.5f * m35.x)};
    if (ratio) {
        Complex hz = none, hp = none;
        for (uint k = 0; k < n; ++k) {
            hz = hz + H[k] * p.cardinal[k];
            hp = hp + (H[k] - H[f.anchor]) * f.slopes[k];
        }
        const Complex one = inverse_root(hz), square = one * one, third = one * square, fifth = third * square;
        f.moment = Pair{sc * sc, 0} * (m35 * third);
        f.value5 = fifth * (f.value5 - 2.5f * (z.y * (hp * square * f.slope5)));
        f.slope5 = fifth * f.slope5;
    }
    return f;
}

static void project_swaps(int order, const device int *offsets, const device int *slot, const device float4 *roots,
                          const device float2 *w1, const device float2 *w3, const device float2 *w5,
                          const device float2 *local_deriv, const device float2 *deriv, const device float *deriv_low,
                          const device float2 *frames, const device float2 *line, const device float2 *sx,
                          const device float *sx_low, const device float2 *coeff, const device float *coeff_low,
                          const device float2 *tx, const device float *tx_low, device float2 *cubic,
                          device float2 *jacobian, constant Arguments &arguments, uint patch, uint lane)
{
    const uint rows = uint(3 * order), n = uint(order), end = uint(offsets[patch + 1]);
    const Pair zero = Pair{0, 0};
    const Complex none = Complex{zero, zero};
    const device float2 *frame = frames + 13 * patch;
    for (uint j = uint(offsets[patch]) + lane; j < end; j += THREADS)
        for (uint e = 0; e < 3; ++e) {
            const int id = slot[3 * j + e];
            if (id < 0) continue;
            device float2 *T = cubic + 3 * n * uint(id), *D = jacobian + (9 * n + 12) * uint(id);
            const uint h = rows * j + e * n, row = (3 * patch + e) * 3, node = 3 * (rows * patch + e * n);
            Fifth f = fifth_projection(false, order, patch, j, e, roots[3 * j + e], w1, w3, w5, local_deriv, frame, line, sx,
                                       sx_low, coeff, coeff_low, tx, tx_low, arguments);
            thread Projection &p = f.p;
            const Pair y = f.y;
            Triple t[3];
            for (uint c = 0; c < 3; ++c) t[c] = wide(load(tx + 3 * j + c), tx_low[3 * j + c]);
            // The nodes' own terms.
            Pair U[9] = {zero, zero, zero, zero, zero, zero, zero, zero, zero}, J[3] = {zero, zero, zero};
            for (uint k = 0; k < n; ++k) {
                Triple b[3], g[3];
                for (uint c = 0; c < 3; ++c) {
                    const uint i = n * (row + c) + k;
                    b[c] = wide(load(sx + i), sx_low[i]) - t[c];
                    g[c] = wide(load(deriv + node + 3 * k + c), deriv_low[node + 3 * k + c]);
                }
                const Three<Triple> wide_r = turned(frame, b[0], b[1], b[2]), wide_d = turned(frame, g[0], g[1], g[2]);
                const Three<Pair> product = cross(wide_r, wide_d);
                const Pair r[3] = {narrow(wide_r.x), narrow(wide_r.y), narrow(wide_r.z)},
                           d[3] = {narrow(wide_d.x), narrow(wide_d.y), narrow(wide_d.z)},
                           xd[3] = {product.x, product.y, product.z};
                const Pair rt = r[0] * d[0] + r[1] * d[1] + r[2] * d[2],
                           inv = reciprocal(root(r[0] * r[0] + r[1] * r[1] + r[2] * r[2])),
                           first = load(w1 + h + k), base = ((first * inv) * inv) * inv, base5 = (3.0f * base * inv) * inv;
                // b = r x (r x d), without the cancellation of r (r.d) - R^2 d.
                const Pair bv[3] = {r[1] * xd[2] - r[2] * xd[1], r[2] * xd[0] - r[0] * xd[2], r[0] * xd[1] - r[1] * xd[0]};
                for (uint c = 0; c < 3; ++c) {
                    const Pair own = base * bv[c];
                    T[3 * k + c] = float2(own.h, own.l);
                    J[c] = J[c] + base * xd[c];
                    for (uint l = 0; l < 3; ++l) {
                        Pair third = 2.0f * (r[c] * d[l]) - d[c] * r[l];
                        if (c == l) third = third - rt;
                        const Pair value = base * third + base5 * (r[c] * bv[l]);
                        D[9 * k + 3 * c + l] = float2(value.h, value.l);
                        U[3 * c + l] = U[3 * c + l] + base * (r[c] * d[l]);
                    }
                }
            }
            // r, b and b' over Im z, its square and itself.
            thread const Complex *r = f.r, *rp = f.rp, *dp = f.dp;
            Complex x[3], b[3], db[3], rd = none, rdp = none, rrp = none, rr = none;
            for (uint c = 0; c < 3; ++c) {
                const uint a = (c + 1) % 3, o = (c + 2) % 3;
                x[c] = r[a] * p.dy[o] - r[o] * p.dy[a];
                rd = rd + r[c] * p.dy[c];
                rdp = rdp + rp[c] * p.dy[c] + y * (r[c] * dp[c]);
                rrp = rrp + r[c] * rp[c];
                if (f.flat) rr = rr + r[c] * r[c];
            }
            for (uint c = 0; c < 3; ++c) {
                b[c] = r[c] * rd - rr * p.dy[c];
                db[c] = rp[c] * rd + r[c] * rdp - 2.0f * (rrp * p.dy[c]) - y * (rr * dp[c]);
            }
            Complex P[9], Q[9];
            for (uint c = 0; c < 3; ++c) {
                p.proj[c] = y * (f.moment * b[c]);
                J[c] = J[c] + (f.moment * x[c]).y;
                for (uint l = 0; l < 3; ++l) {
                    Complex third = 2.0f * (r[c] * p.dy[l]) - p.dy[c] * r[l];
                    if (c == l) third = third - rd;
                    P[3 * c + l] = f.moment * third + f.value5 * (r[c] * b[l]) + f.slope5 * (rp[c] * b[l] + r[c] * db[l]);
                    Q[3 * c + l] = y * (f.slope5 * (r[c] * b[l]));
                    U[3 * c + l] = U[3 * c + l] + (f.moment * (r[c] * p.dy[l])).y;
                }
            }
            for (uint k = 0; k < n; ++k) {
                for (uint c = 0; c < 3; ++c) {
                    const Pair value = load(T + 3 * k + c) + (p.cardinal[k] * p.proj[c]).y;
                    T[3 * k + c] = float2(value.h, value.l);
                }
                for (uint c = 0; c < 9; ++c) {
                    const Pair value = load(D + 9 * k + c) + (p.cardinal[k] * P[c] + f.slopes[k] * Q[c]).y;
                    D[9 * k + c] = float2(value.h, value.l);
                }
            }
            for (uint c = 0; c < 9; ++c) D[9 * n + c] = float2(U[c].h, U[c].l);
            for (uint c = 0; c < 3; ++c) D[9 * n + 9 + c] = float2(J[c].h, J[c].l);
        }
}

#define PROJECT_SWAPS_KERNEL(name, order)                                                                   \
    kernel void name(const device int *offsets [[buffer(0)]], const device int *slot [[buffer(1)]],         \
                     const device float4 *roots [[buffer(2)]], const device float2 *w1 [[buffer(3)]],       \
                     const device float2 *w3 [[buffer(4)]], const device float2 *w5 [[buffer(5)]],          \
                     const device float2 *local_deriv [[buffer(6)]], const device float2 *deriv [[buffer(7)]], \
                     const device float *deriv_low [[buffer(8)]], const device float2 *frames [[buffer(9)]], \
                     const device float2 *line [[buffer(10)]], const device float2 *sx [[buffer(11)]],      \
                     const device float *sx_low [[buffer(12)]], const device float2 *coeff [[buffer(13)]],  \
                     const device float *coeff_low [[buffer(14)]], const device float2 *tx [[buffer(15)]],  \
                     const device float *tx_low [[buffer(16)]], device float2 *cubic [[buffer(17)]],        \
                     device float2 *jacobian [[buffer(18)]], constant Arguments &arguments [[buffer(19)]],  \
                     uint patch [[threadgroup_position_in_grid]], uint lane [[thread_index_in_threadgroup]]) \
    {                                                                                                       \
        project_swaps(order, offsets, slot, roots, w1, w3, w5, local_deriv, deriv, deriv_low, frames, line, \
                      sx, sx_low, coeff, coeff_low, tx, tx_low, cubic, jacobian, arguments, patch, lane);   \
    }

PROJECT_SWAPS_KERNEL(project_swaps16, 16)
PROJECT_SWAPS_KERNEL(project_swaps24, 24)
