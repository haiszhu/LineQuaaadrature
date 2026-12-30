// Solid angles of triangular patches from their edges, one source patch per
// threadgroup, after src/linux_cuda/angle.cu and moments.cuh. In the gauge of
// the unit vector q, with d = x(t) - target, r = |d|, a = q.d and Y the
// projection of d on the plane across q as a complex number, an edge adds
//   int_{-1}^{1} d.(q x x')/(r (r - a)) dt = -int (1 + a/r) Im(Y'/Y) dt.
// A target-edge pair at level 0-3 sums the first form on the level's refined
// nodes: eight lanes of a SIMD group share the pair, each taking every eighth
// node. A pair at level 4 is one thread, except the few whose moments need
// quadrature on panels: those cost many pairs each and would hold the other
// lanes of their SIMD group, so they wait for a second pass in which a whole
// SIMD group takes one pair and its lanes share the quadrature nodes. With z
// the root of r^2 beside the edge, w the root of Y that Newton's iteration
// reaches from z, and the base Gauss nodes t_j with Lagrange polynomials L_j,
//   h(t) = Im(Y'/Y - 1/(t - w)),  G(t) = a |t - z|/r,
//   A_j = int L_j/|t - z|,  B_j = int L_j Im(1/(t - w))/|t - z|,
//   edge = -(change of arg Y) - sum_j A_j G_j h_j - sum_j B_j G_j - lift,
// Y from t = -1 to 1 on the edge's polynomial, which misses the vertices, and lift the way from there to them:
// h and G are smooth, and A and B come from the Legendre moments
// H_k = int P_k/|t - z| and F_k = int P_k/((t - w)|t - z|).
//
// Metal has no double. A value is two floats, high then low, about 48 bits,
// or three, about 72. Three things need more than a pair:
//   positions. A target at distance s from an edge sees the patch's angle
//     change by delta/s when it moves by delta across the surface, so each
//     position is three floats, the FP64 value exactly: the pair the other
//     kernels take and one more float;
//   w. An error e in it costs e/Im(w), so the last Newton step takes its
//     residual in three floats from the exact Legendre coefficients of the
//     interpolant through the FP64 nodes;
//   the sum over B. G is small at the root and of size one elsewhere, and B
//     is of size 1/Im(z): the terms cancel to their sum by up to 1/Im(z).
// Level 4 therefore runs in three floats, in the patch's frame (two axes
// across q, then q), where each node is projected once a patch. Compile in
// the safe math mode: the error terms vanish if the compiler reassociates
// them. The host supplies THREADS (threads in a threadgroup, a multiple of
// 32) and BATCH (targets per pass over the queues).
#include <metal_stdlib>
using namespace metal;

constant int width = 8;          // lanes that share one pair of level 0-3
constant int lanes = 32;         // threads in a SIMD group
constant int rows_per_node = 29; // 1 + 4 + 8 + 16 refined nodes per base node

// The square of a short length leaves the float range, so a length that is
// squared carries 2^40 until its root is taken.
constant float up = 1099511627776.0f, down = 9.094947017729282e-13f;

// One value in two floats, high then low, and in three.
struct Pair {
    float h, l;
};

struct Triple {
    float h, m, l;
};

// |a| >= |b| or a == 0
static inline Pair quick(float a, float b)
{
    const float s = a + b;
    return Pair{s, b - (s - a)};
}

static inline Pair sum(float a, float b)
{
    const float s = a + b, d = s - a;
    return Pair{s, (a - (s - d)) + (b - d)};
}

static inline Pair prod(float a, float b)
{
    const float p = a * b;
    return Pair{p, fma(a, b, -p)};
}

static inline Pair operator-(Pair a) { return Pair{-a.h, -a.l}; }

static inline Pair operator+(Pair a, Pair b)
{
    const Pair s = sum(a.h, b.h);
    return quick(s.h, s.l + (a.l + b.l));
}

static inline Pair operator-(Pair a, Pair b) { return a + (-b); }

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

static inline Pair operator/(Pair a, Pair b)
{
    const float q = a.h / b.h;
    const Pair p = prod(q, b.h);
    return quick(q, (((a.h - p.h) - p.l) + a.l - q * b.l) / b.h);
}

// a^(-1/2). With u the FP32 reciprocal root and h = 1 - a u^2,
// a^(-1/2) = u (1 + h/2 + 3h^2/8) up to h^3.
static inline Pair inverse_root(Pair a)
{
    const float u = fast::rsqrt(a.h);
    const Pair u2 = prod(u, u), w = prod(a.h, u2.h);
    const float h = (1.0f - w.h) - (w.l + fma(a.h, u2.l, a.l * u2.h));
    return quick(u, u * h * (0.5f + 0.375f * h));
}

static inline Triple tidy(float a, float b, float c)
{
    const Pair s = sum(b, c), t = sum(a, s.h), u = sum(t.l, s.l);
    return Triple{t.h, u.h, u.l};
}

static inline Triple operator-(Triple a) { return Triple{-a.h, -a.m, -a.l}; }

static inline Triple operator+(Triple x, Triple y)
{
    const Pair a = sum(x.h, y.h), b = sum(x.m, y.m), c = sum(a.l, b.h);
    return tidy(a.h, c.h, c.l + b.l + (x.l + y.l));
}

static inline Triple operator-(Triple x, Triple y) { return x + (-y); }

static inline Triple operator*(Triple x, Triple y)
{
    const Pair a = prod(x.h, y.h), b = prod(x.h, y.m), c = prod(x.m, y.h);
    const Pair d = sum(b.h, c.h), e = sum(a.l, d.h);
    return tidy(a.h, e.h, fma(x.h, y.l, fma(x.m, y.m, x.l * y.h)) + (b.l + c.l) + (d.l + e.l));
}

static inline Triple operator*(float x, Triple y)
{
    const Pair a = prod(x, y.h), b = prod(x, y.m), c = sum(a.l, b.h);
    return tidy(a.h, c.h, fma(x, y.l, b.l) + c.l);
}

static inline Triple operator/(Triple x, Triple y)
{
    const float q0 = x.h / y.h;
    Triple r = x - q0 * y;
    const float q1 = r.h / y.h;
    r = r - q1 * y;
    return tidy(q0, q1, r.h / y.h);
}

static inline Triple root(Triple x)
{
    const float s = sqrt(x.h), step = 0.5f / s;
    const Pair p = prod(s, s);
    Triple r = x - Triple{p.h, p.l, 0};
    const Triple t = tidy(s, r.h * step, 0);
    r = x - t * t;
    return t + Triple{r.h * step, 0, 0};
}

static inline Triple wide(Pair a) { return Triple{a.h, a.l, 0}; }
static inline Pair narrow(Triple a) { return Pair{a.h, a.m + a.l}; }
template <class P> static inline Triple load(P x) { return Triple{x[0], x[1], x[2]}; }

// Positive normal x. x = 2^e m with m in [1/sqrt 2, sqrt 2), then
// log m = 2 atanh((m-1)/(m+1)) through the 29th power: the tail is below
// 2^-75 of the sum. The late terms need fewer bits.
static inline Triple logarithm(Triple x)
{
    const Triple ln2 = Triple{0.693147182f, -1.90465421e-09f, -8.78318374e-17f}, one = Triple{1, 0, 0};
    const uint bits = as_type<uint>(x.h);
    const int e = int(bits >> 23) - 127 + int((bits & 0x7fffffu) >= 0x3504f3u);
    const float scale = as_type<float>(uint(127 - e) << 23);
    const Triple m = Triple{x.h * scale, x.m * scale, x.l * scale};
    const Triple t = (m - one) / (m + one), u = t * t;
    float tail = 1.0f / 29;
    for (int k = 27; k >= 21; k -= 2) tail = fma(tail, u.h, 1.0f / float(k));
    Pair p = Pair{tail, 0};
    const Pair v = Pair{u.h, u.m};
    for (int k = 19; k >= 11; k -= 2) {
        const float r = 1.0f / float(k);
        p = Pair{r, r * fma(-r, float(k), 1.0f)} + v * p;
    }
    Triple q = Triple{p.h, p.l, 0};
    for (int k = 9; k >= 1; k -= 2) q = one / Triple{float(k), 0, 0} + u * q;
    return float(e) * ln2 + 2.0f * (t * q);
}

// atan(i/16), i = 0 to 16, in three floats.
constant float arctangents[51] = {
    0.0f, 0.0f, 0.0f,
    0.062418811f, -1.02727793e-09f, -4.31824378e-17f,
    0.124354996f, -1.24038224e-09f, -3.08808989e-17f,
    0.185347944f, 5.49763257e-09f, 5.96918412e-17f,
    0.244978666f, -3.17867777e-09f, -7.25679728e-17f,
    0.302884877f, -8.35308622e-09f, -2.33055424e-16f,
    0.358770669f, 1.76394988e-09f, 3.08873344e-17f,
    0.412410438f, 3.53662677e-09f, 3.96346304e-17f,
    0.463647604f, 5.01215869e-09f, -3.28123722e-17f,
    0.512389481f, -2.07569197e-08f, -2.54627815e-17f,
    0.558599293f, 2.21115979e-08f, 4.38633577e-16f,
    0.602287352f, -5.95014926e-09f, -8.15179942e-17f,
    0.643501103f, 5.86893734e-09f, 1.26857094e-16f,
    0.682316542f, 1.32029951e-08f, 6.94322337e-18f,
    0.718829989f, 1.01883355e-08f, 4.2261081e-16f,
    0.753151298f, -1.66070802e-08f, -3.5732384e-16f,
    0.785398185f, -2.18556941e-08f, -8.57562255e-16f};

// The angle of (x, y) in (-pi, pi]. In the first half quadrant, with i/16
// the tangent's nearest sixteenth, the angle is atan(i/16) + atan u for
// u = (y - (i/16) x)/(x + (i/16) y), |u| < 1/31, by its series through the
// 13th power: the tail is below 2^-74. The late terms need fewer bits.
static inline Triple arctangent(Triple y, Triple x)
{
    const Triple pi = Triple{3.14159274f, -8.74227766e-08f, -3.43024902e-15f};
    const Triple half_pi = Triple{1.57079637f, -4.37113883e-08f, -1.71512451e-15f}, one = Triple{1, 0, 0};
    const bool left = x.h < 0, below = y.h < 0;
    Triple ax = left ? -x : x, ay = below ? -y : y;
    const bool steep = ay.h > ax.h;
    if (steep) {
        const Triple t = ax;
        ax = ay;
        ay = t;
    }
    if (!(ax.h > 0)) return Triple{0, 0, 0};
    const int i = int(rint(16.0f * (ay.h / ax.h)));
    const float ti = 0.0625f * float(i);
    const Triple u = (ay - ti * ax) / (ax + ti * ay), u2 = u * u;
    const float tail = fma(fma(u2.h, 1.0f / 13, -1.0f / 11), u2.h, 1.0f / 9);
    const Pair v = Pair{u2.h, u2.m}, seventh = Pair{-1.0f / 7, (-1.0f / 7) * fma(-1.0f / 7, 7.0f, 1.0f)};
    const Pair fifth = Pair{0.2f, 0.2f * fma(-0.2f, 5.0f, 1.0f)};
    const Pair p = fifth + v * (seventh + v * Pair{tail, 0});
    Triple angle = load(arctangents + 3 * i) + (u + u * (u2 * (wide(p) * u2 - one / Triple{3, 0, 0})));
    if (steep) angle = half_pi - angle;
    if (left) angle = pi - angle;
    return below ? -angle : angle;
}

// A complex number in pairs or in triples.
template <class T> struct Complex {
    T x, y;
};

template <class T> static inline Complex<T> operator+(Complex<T> a, Complex<T> b)
{
    return Complex<T>{a.x + b.x, a.y + b.y};
}

template <class T> static inline Complex<T> operator-(Complex<T> a, Complex<T> b)
{
    return Complex<T>{a.x - b.x, a.y - b.y};
}

template <class T> static inline Complex<T> operator*(Complex<T> a, Complex<T> b)
{
    return Complex<T>{a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x};
}

template <class T> static inline Complex<T> operator*(T k, Complex<T> z) { return Complex<T>{k * z.x, k * z.y}; }

template <class T> static inline T norm2(Complex<T> z) { return z.x * z.x + z.y * z.y; }

// Smith's division: the square of b could leave the float range.
template <class T> static inline Complex<T> operator/(Complex<T> a, Complex<T> b)
{
    if (fabs(b.x.h) >= fabs(b.y.h)) {
        const T r = b.y / b.x, d = b.x + b.y * r;
        return Complex<T>{(a.x + a.y * r) / d, (a.y - a.x * r) / d};
    }
    const T r = b.x / b.y, d = b.x * r + b.y;
    return Complex<T>{(a.x * r + a.y) / d, (a.y * r - a.x) / d};
}

static inline Complex<Triple> csqrt(Complex<Triple> x)
{
    const Triple zero = Triple{0, 0, 0};
    // The square of a small or a large x would leave the float range.
    const float size = fabs(x.x.h) + fabs(x.y.h);
    const float in = size < 1e-10f ? up * up : (size > 1e10f ? down * down : 1.0f);
    const float out = size < 1e-10f ? down : (size > 1e10f ? up : 1.0f);
    const Triple re = in * x.x, im = in * x.y;
    const Triple t = root(0.5f * (root(re * re + im * im) + (re.h < 0 ? -re : re)));
    if (!(t.h > 0)) return Complex<Triple>{zero, zero};
    const Triple other = (0.5f * (im.h < 0 ? -im : im)) / t;
    if (re.h >= 0) return Complex<Triple>{out * t, out * (im.h < 0 ? -other : other)};
    return Complex<Triple>{out * other, out * (im.h < 0 ? -t : t)};
}

// table, per edge order N: the Gauss nodes (3,N); the Legendre transform of
// the interpolant through them, row k of the inverse of P_k(t_j), for the
// nodes j < N/2 (the mirror node has (-1)^k times it) (3,N/2,N);
// alpha(k) = (2k+1)/(k+1) and beta(k) = k/(k+1) (3,N+1) each; 1/(k+1)^2
// (3,N); 1/(2k+1) (3,10); the Gauss weights (3,N).
template <int N> struct Table {
    const device float *gl, *transform, *alpha, *beta, *square, *odd, *wgl;
};

template <int N> static inline Table<N> table_of(const device float *t)
{
    Table<N> r;
    r.gl = t;
    r.transform = r.gl + 3 * N;
    r.alpha = r.transform + 3 * (N / 2) * N;
    r.beta = r.alpha + 3 * (N + 1);
    r.square = r.beta + 3 * (N + 1);
    r.odd = r.square + 3 * N;
    r.wgl = r.odd + 30;
    return r;
}

// sum_k c_k P_k(w) by Clenshaw's recurrence.
template <int N>
static inline Complex<Pair> legendre(const thread Complex<Pair> *c, Complex<Pair> w, Table<N> table)
{
    Complex<Pair> b1 = Complex<Pair>{Pair{0, 0}, Pair{0, 0}}, b2 = b1;
    for (int k = N - 1; k >= 0; --k) {
        const Pair a = Pair{table.alpha[3 * k], table.alpha[3 * k + 1]};
        const Pair b = Pair{table.beta[3 * k + 3], table.beta[3 * k + 4]};
        const Complex<Pair> b0 = c[k] + a * (w * b1) - b * b2;
        b2 = b1;
        b1 = b0;
    }
    return b1;
}

template <int N>
static inline Complex<Triple> legendre(const thread Complex<Triple> *c, Complex<Triple> w, Table<N> table)
{
    Complex<Triple> b1 = Complex<Triple>{Triple{0, 0, 0}, Triple{0, 0, 0}}, b2 = b1;
    for (int k = N - 1; k >= 0; --k) {
        const Complex<Triple> b0 = c[k] + load(table.alpha + 3 * k) * (w * b1) - load(table.beta + 3 * k + 3) * b2;
        b2 = b1;
        b1 = b0;
    }
    return b1;
}

// v sum_k x^k/(2k+1) through the 16th power for |x| < 0.04: the tail is
// below 2^-80 of the sum. The late terms need fewer bits.
template <int N> static inline Complex<Triple> series(Complex<Triple> v, Complex<Triple> x, Table<N> table)
{
    const float2 f = float2(x.x.h, x.y.h);
    float2 tail = float2(1.0f / 33, 0);
    for (int k = 15; k >= 10; --k)
        tail = float2(f.x * tail.x - f.y * tail.y + 1.0f / float(2 * k + 1), f.x * tail.y + f.y * tail.x);
    const Complex<Pair> y = Complex<Pair>{narrow(x.x), narrow(x.y)};
    Complex<Pair> p = Complex<Pair>{Pair{tail.x, 0}, Pair{tail.y, 0}};
    for (int k = 9; k >= 5; --k) {
        p = y * p;
        p.x = p.x + Pair{table.odd[3 * k], table.odd[3 * k + 1]};
    }
    Complex<Triple> s = Complex<Triple>{wide(p.x), wide(p.y)};
    for (int k = 4; k >= 0; --k) {
        s = x * s;
        s.x = s.x + load(table.odd + 3 * k);
    }
    return v * s;
}

// (s - c)/(b^2 + s c + r delta), in the form whose denominator adds.
static inline Complex<Triple> arg(Triple s, Triple r, Triple b2, Complex<Triple> c, Complex<Triple> delta)
{
    const Complex<Triple> t = Complex<Triple>{s - c.x, -c.y}, u = Complex<Triple>{b2 + s * c.x, s * c.y};
    const Complex<Triple> v = r * delta;
    // The larger of u + v and v - u did not cancel.
    if (max(fabs(u.x.h + v.x.h), fabs(u.y.h + v.y.h)) >= max(fabs(v.x.h - u.x.h), fabs(v.y.h - u.y.h))) return t / (u + v);
    return (v - u) / (b2 * t);
}

// H_k = int P_k/r and I_k, the imaginary part of F_k = int P_k/((t - w) r),
// over [-1,1] for k < N, with r = |t - (a + ib)|, b >= 0 and Im(w) >= 0, by
// Gauss rules in s = t - a on panels a quarter as long as their distance
// from the nearer root: for the roots the closed forms lose bits on.
// The moments by Gauss quadrature on panels a quarter as long as the distance
// to the nearer root, in s = t - a. All lanes of a SIMD group call this with
// the same arguments: lane takes every lanes-th node and the group sums.
template <int N>
static inline int panel_moments(Triple a, Triple b, Complex<Triple> w, Table<N> table, int lane, thread Triple *H,
                                thread Triple *I)
{
    const Triple one = Triple{1, 0, 0}, zero = Triple{0, 0, 0}, b2 = b * b, q2 = w.y * w.y, c = w.x - a, end = one - a;
    for (int k = 0; k < N; ++k) H[k] = I[k] = zero;
    Triple left = -(one + a), reach = zero;
    float size = 0;
    bool last = false;
    int panel = -1, status = 0;
    for (int g = lane;; g += lanes) {
        const int want = g / N;
        while (panel < want && !last) {
            if (panel >= 0) left = left + Triple{size, 0, 0};
            ++panel;
            size = 0.25f * min(length(float2(left.h, b.h)), length(float2(left.h - c.h, w.y.h)));
            const Triple rest = end - left;
            last = !(size < rest.h);
            reach = last ? 0.5f * rest : Triple{0.5f * size, 0, 0};
            if (!(reach.h > 0) || (panel == 1023 && !last)) {
                status = 2;
                last = true;
            }
        }
        if (panel < want || status) break;
        const int j = g - want * N;
        const Triple s = left + reach * (one + load(table.gl + 3 * j)), t = s - c, node = a + s;
        const Triple wr = (reach * load(table.wgl + 3 * j)) / root(s * s + b2), ww = (w.y * wr) / (t * t + q2);
        Triple before = zero, cur = one;
        for (int k = 0; k < N; ++k) {
            H[k] = H[k] + wr * cur;
            I[k] = I[k] + ww * cur;
            const Triple next = load(table.alpha + 3 * k) * (node * cur) - load(table.beta + 3 * k) * before;
            before = cur;
            cur = next;
        }
    }
    // Every lane walks all the panels, so status agrees across the group.
    for (int step = lanes / 2; step > 0; step /= 2) {
        for (int k = 0; k < N; ++k) {
            const float3 h = simd_shuffle_xor(float3(H[k].h, H[k].m, H[k].l), ushort(step));
            const float3 i = simd_shuffle_xor(float3(I[k].h, I[k].m, I[k].l), ushort(step));
            H[k] = H[k] + Triple{h.x, h.y, h.z};
            I[k] = I[k] + Triple{i.x, i.y, i.z};
        }
    }
    return status;
}

// The same moments in closed form. With D_k = int P_k'/r, integrating
// (r P_k)' gives the H recurrence and D_{k+1} = D_{k-1} + (2k+1) H_k
// advances D; t/(t - w) = 1 + w/(t - w) turns Bonnet's recurrence into F's.
// With s = t - a, c = w - a, u = s/(r + b) and v = 1/(b + c u),
// F_0 = 2 [v atanh(delta v)/(delta v)] from the right end to the left,
// delta^2 = (w - z)(w - conj z): its series when the two roots are close,
// else a logarithm. The recurrences hold bits while the focal distances of a
// root sum to at most 2.12, and the seeds lose the square of a root's
// distance from [-1,1] over its height: a root lower than a hundredth of
// that distance, as both are for a target on the continuation of an edge,
// takes panel_moments, with lane the caller's place in a SIMD group that
// shares the pair; lane < 0 is a thread on its own, which returns 4 there
// and leaves the pair to such a group. Returns 2 for a z within 1e-10 of
// [-1,1], where the edge's share is not determined.
template <int N>
static inline int moments(Triple a, Triple b, Complex<Triple> w, Table<N> table, int lane, thread Triple *H,
                          thread Triple *I)
{
    const Triple one = Triple{1, 0, 0}, zero = Triple{0, 0, 0};
    const Triple za = (a.h < 0 ? -a : a) - one, wa = (w.x.h < 0 ? -w.x : w.x) - one;
    const float dz = length(float2(max(za.h, 0.0f), b.h)), dw = length(float2(max(wa.h, 0.0f), w.y.h));
    if (!(dz >= 1e-10f && dw > 0)) return 2;
    if (!(length(float2(1 - a.h, b.h)) + length(float2(1 + a.h, b.h)) <= 2.12f && b.h >= 0.01f * dz &&
          length(float2(1 - w.x.h, w.y.h)) + length(float2(1 + w.x.h, w.y.h)) <= 2.12f && w.y.h >= 0.01f * dw))
        return lane < 0 ? 4 : panel_moments(a, b, w, table, lane, H, I);
    const Triple left = one + a, right = one - a, b2 = b * b;
    const Triple broad = (up * b) * (up * b), far = up * left, close = up * right;
    const Triple u = down * root(far * far + broad), v = down * root(close * close + broad);
    const bool positive = a.h >= 0;
    const Triple outer = (positive ? left : right) + (positive ? u : v);
    const Triple gap = positive ? right : left, near = positive ? v : u;
    // Between the ends, near - gap cancels: (near + gap)/b^2 is its inverse.
    const Triple ratio = gap.h > 0 ? ((outer * (near + gap)) / b) / b : outer / (near - gap);
    if (!(ratio.h >= 1 && ratio.h < 8.5070592e37f)) return 2;
    Triple cur = logarithm(ratio);
    const Triple both = u + v, diff = (-4.0f * a) / both, one_c = one + a * a + b2, two_a = 2.0f * a;
    // Lengths in units of the power of two below b: the squares of a small b
    // and c would lose their low parts under the float range.
    const float scale = as_type<float>((254u - (as_type<uint>(b.h) >> 23)) << 23);
    const Triple bk = Triple{scale * b.h, scale * b.m, scale * b.l}, bk2 = bk * bk;
    const Complex<Triple> c = Complex<Triple>{scale * (w.x - a), scale * w.y}, unit = Complex<Triple>{one, zero};
    const Triple ul = -(left / (u + b)), ur = right / (v + b);
    const Complex<Triple> vl = unit / Complex<Triple>{bk + c.x * ul, c.y * ul};
    const Complex<Triple> vr = unit / Complex<Triple>{bk + c.x * ur, c.y * ur};
    const Complex<Triple> d2 = Complex<Triple>{c.x, c.y - bk} * Complex<Triple>{c.x, c.y + bk};
    const Complex<Triple> xl = d2 * vl * vl, xr = d2 * vr * vr;
    Complex<Triple> pole;
    if (xl.x.h * xl.x.h + xl.y.h * xl.y.h < 0.0016f && xr.x.h * xr.x.h + xr.y.h * xr.y.h < 0.0016f) {
        pole = 2.0f * one * (series(vl, xl, table) - series(vr, xr, table));
    } else {
        const Complex<Triple> delta = csqrt(d2);
        const Complex<Triple> x = arg(scale * right, scale * v, bk2, c, delta) / arg(-(scale * left), scale * u, bk2, c, delta);
        // |x| reaches the square of 2 over a root's distance from [-1,1]:
        // its own square can leave the float range.
        const float size = fabs(x.x.h) + fabs(x.y.h);
        if (!(size > 1e-30f && size < 1e30f)) return 2;
        const float in = size < 1e-9f ? up : (size > 1e9f ? down : 1.0f);
        Triple modulus = 0.5f * logarithm(norm2(Complex<Triple>{in * x.x, in * x.y}));
        if (in != 1.0f) modulus = modulus + logarithm(Triple{in == up ? down : up, 0, 0});
        pole = Complex<Triple>{modulus, arctangent(x.y, x.x)} / delta;
    }
    pole = Complex<Triple>{scale * pole.x, scale * pole.y};
    Complex<Triple> prev = Complex<Triple>{zero, zero};
    Triple last = zero, d0 = zero, d1 = zero;
    for (int k = 0; k < N; ++k) {
        H[k] = cur;
        I[k] = pole.y;
        const float f = float(2 * k + 1);
        const Triple rhs = (k % 2 ? both : diff) + f * (a * cur) + two_a * d0 - one_c * d1;
        const Triple next = (f * rhs + float(k * k) * last) * load(table.square + 3 * k);
        Complex<Triple> following = w * pole;
        following.x = following.x + cur;
        following = load(table.alpha + 3 * k) * following - load(table.beta + 3 * k) * prev;
        const Triple dn = f * cur + d0;
        d0 = d1;
        d1 = dn;
        last = cur;
        cur = next;
        prev = pole;
        pole = following;
    }
    return 0;
}

// edge, in the patch's frame (two axes across q, then q) and in three
// floats: the base nodes (3,3,N); the Legendre coefficients of the nodes'
// first two coordinates as a complex number (3,2,N); the same two
// coordinates of the derivative at the nodes, in pairs (2,2,N); the two
// ends (3,3,2).
template <int N> struct Edge {
    const threadgroup float *nodes, *coefficients, *derivative, *ends;
};

template <int N> static inline Edge<N> edge_of(const threadgroup float *e)
{
    Edge<N> r;
    r.nodes = e;
    r.coefficients = r.nodes + 9 * N;
    r.derivative = r.coefficients + 6 * N;
    r.ends = r.derivative + 4 * N;
    return r;
}

// The edge's share of the solid angle at a target with the frame coordinates
// (ty.x, ty.y, ta), given the root za + i zb of the squared distance. Returns
// 0, 1 for a root that is not finite or a projected root Newton's iteration
// does not reach, 2 for a root or projected root the moments do not cover,
// 3 for a share that is not finite, 4 for a pair left to a SIMD group
// (lane as in moments).
template <int N>
static int ssq(Table<N> table, Edge<N> edge, Complex<Triple> ty, Triple ta, Pair za, Pair zb, int lane,
               thread Pair &value)
{
    const Triple zero = Triple{0, 0, 0};
    if (!(isfinite(za.h) && isfinite(za.l) && isfinite(zb.h) && isfinite(zb.l))) return 1;
    // The projected edge less the projected target, and its derivative:
    // sum_k c_k P_k has the derivative coefficients (2k+1) (c_{k+1} + c_{k+3} + ...).
    Complex<Triple> c[N];
    Complex<Pair> cp[N], dp[N];
    for (int k = 0; k < N; ++k)
        c[k] = Complex<Triple>{load(edge.coefficients + 6 * k), load(edge.coefficients + 6 * k + 3)};
    c[0] = c[0] - ty;
    for (int k = 0; k < N; ++k) cp[k] = Complex<Pair>{narrow(c[k].x), narrow(c[k].y)};
    Complex<Pair> odd = Complex<Pair>{Pair{0, 0}, Pair{0, 0}}, even = odd;
    for (int k = N - 1; k >= 0; --k) {
        const Complex<Pair> above = k % 2 ? even : odd;
        dp[k] = Complex<Pair>{float(2 * k + 1) * above.x, float(2 * k + 1) * above.y};
        if (k % 2)
            odd = odd + cp[k];
        else
            even = even + cp[k];
    }
    // Newton's iteration in pairs from the distance root, then one step whose
    // residual is in three floats.
    Complex<Pair> root2 = Complex<Pair>{za, zb}, slope = odd;
    bool converged = false;
    for (int it = 0; it < 20 && !converged; ++it) {
        slope = legendre(dp, root2, table);
        const Complex<Pair> step = legendre(cp, root2, table) / slope;
        root2 = root2 - step;
        if (!(isfinite(root2.x.h) && isfinite(root2.y.h))) return 1;
        const float tol = max(1e-7f * fabs(root2.y.h), 1e-12f);
        converged = step.x.h * step.x.h + step.y.h * step.y.h <= tol * tol;
    }
    if (!converged) return 1;
    Complex<Triple> w = Complex<Triple>{wide(root2.x), wide(root2.y)};
    const Complex<Triple> residual = legendre(c, w, table);
    const Complex<Pair> polish = Complex<Pair>{narrow(residual.x), narrow(residual.y)} / slope;
    w = w - Complex<Triple>{wide(polish.x), wide(polish.y)};
    if (!(isfinite(w.x.h) && isfinite(w.y.h))) return 1;
    // Right above a straight edge both sides give the same angle, and the moments need one.
    if (fabs(w.y.h) < 1e-15f) w.y = Triple{w.y.h < 0 ? -1e-15f : 1e-15f, 0, 0};

    // Only positive widths enter the moments. The signed root keeps the phase.
    const Triple a = wide(za), b = wide(zb.h < 0 ? -zb : zb);
    const bool lower = w.y.h < 0;
    const Complex<Triple> above = Complex<Triple>{w.x, lower ? -w.y : w.y};
    Triple H[N], I[N];
    const int status = moments(a, b, above, table, lane, H, I);
    if (status) return status;

    // Y = (t-w) Q, with Q(t) = sum_k quotient_k P_k(t), quotient_k = alpha_k b_{k+1} from Clenshaw's b at w.
    const Complex<Pair> v = Complex<Pair>{narrow(w.x), narrow(w.y)}, none = Complex<Pair>{Pair{0, 0}, Pair{0, 0}};
    Complex<Pair> b1 = none, b2 = none, quotient[N - 1], sums[2] = {none, none};
    for (int k = N - 1; k > 0; --k) {
        const Complex<Pair> b0 = cp[k] + narrow(load(table.alpha + 3 * k)) * (v * b1) - narrow(load(table.beta + 3 * k + 3)) * b2;
        b2 = b1;
        b1 = b0;
        quotient[k - 1] = narrow(load(table.alpha + 3 * k - 3)) * b0;
        sums[(k - 1) % 2] = sums[(k - 1) % 2] + quotient[k - 1];
    }

    Triple first = zero, dual = zero;
    float smooth = 0;
    const Triple broad = (up * b) * (up * b);
    const Pair wq = narrow(up * w.y), wq2 = wq * wq;
    for (int j = 0; j < N / 2; ++j) {
        // P_k(-t) = (-1)^k P_k(t): a row of the transform serves both
        // mirrored nodes and both moment families.
        Triple ae = zero, ao = zero, be = zero, bo = zero;
        for (int k = 0; k < N; k += 2) {
            const Triple e = load(table.transform + 3 * (j + (N / 2) * k));
            const Triple o = load(table.transform + 3 * (j + (N / 2) * (k + 1)));
            ae = ae + e * H[k];
            ao = ao + o * H[k + 1];
            be = be + e * I[k];
            bo = bo + o * I[k + 1];
        }
        for (int side = 0; side < 2; ++side) {
            const int node = side ? N - 1 - j : j;
            const Triple A = side ? ae - ao : ae + ao, B = side ? be - bo : be + bo;
            const threadgroup float *at = edge.nodes + 9 * node;
            const Triple y1 = up * (load(at) - ty.x), y2 = up * (load(at + 3) - ty.y), an = load(at + 6) - ta;
            const Triple tall = up * an, t = load(table.gl + 3 * node), off = up * (t - a);
            // G = a |t - z|/r
            const Triple G = an * root((off * off + broad) / (y1 * y1 + y2 * y2 + tall * tall));
            // h = Im(Y'/Y) - Im(1/(t - w)), both of size 1/|t - w| beside the
            // root, where G is of size |t - w|.
            const Pair p1 = narrow(y1), p2 = narrow(y2), gap = narrow(up * (t - w.x));
            const threadgroup float *dy = edge.derivative + 4 * node;
            const Pair turn = (Pair{dy[2], dy[3]} * p1 - Pair{dy[0], dy[1]} * p2) / (p1 * p1 + p2 * p2);
            Pair h = up * (turn - wq / (gap * gap + wq2));
            if (down * down * (gap.h * gap.h + wq.h * wq.h) < 1e-4f) {
                // Next to w both are rounding: Im(Q'/Q) itself.
                Complex<Pair> value = none, slope = none;
                Pair p = Pair{1, 0}, before = Pair{0, 0}, dp = before, dbefore = before;
                for (int k = 0; k < N - 1; ++k) {
                    value = value + p * quotient[k];
                    slope = slope + dp * quotient[k];
                    const Pair next = narrow(load(table.alpha + 3 * k)) * (narrow(t) * p) - narrow(load(table.beta + 3 * k)) * before;
                    const Pair dnext = dbefore + float(2 * k + 1) * p;
                    before = p;
                    p = next;
                    dbefore = dp;
                    dp = dnext;
                }
                h = (slope / value).y;
            }
            smooth += table.wgl[3 * node] * h.h;
            first = first + (A * G) * wide(h);
            dual = dual + B * G;
        }
    }
    // The edge's polynomial misses the vertices a little, and near a vertex the angle feels it. Its own ends are (t-w) Q(t) at
    // t = -1 and 1: right above a vertex, where all of them are rounding, their angle still cancels that of t-w. The way from
    // there to the vertices, lift, has its own 1+a/r.
    const Triple one = Triple{1, 0, 0};
    const Complex<Triple> gap[2] = {{-one - w.x, -w.y}, {one - w.x, -w.y}}; // t-w
    const Complex<Pair> Q[2] = {sums[0] - sums[1], sums[0] + sums[1]};
    Complex<Triple> last[2];
    Triple lift = zero;
    for (int side = 0; side < 2; ++side) {
        const threadgroup float *at = edge.ends + 9 * side;
        last[side] = Complex<Triple>{up * gap[side].x, up * gap[side].y} *
                     Complex<Triple>{wide(Q[side].x), wide(Q[side].y)};
        Complex<Triple> y = Complex<Triple>{up * (load(at) - ty.x), up * (load(at + 3) - ty.y)};
        if (y.x.h == 0 && y.y.h == 0) y = Complex<Triple>{Triple{3e-15f, 0, 0}, Triple{4e-15f, 0, 0}}; // the same for both edges
        const Triple tall = up * (load(at + 6) - ta), size2 = norm2(y), r = root(size2 + tall * tall);
        const Triple weight = tall.h < 0 ? (size2 / r) / (r - tall) : one + tall / r;
        const Triple way = weight * arctangent(y.y * last[side].x - y.x * last[side].y, y.x * last[side].x + y.y * last[side].y);
        lift = side ? lift + way : -way;
    }
    // The change of arg Y is the angle between those ends up to whole
    // turns, which its estimate from h and the root settles.
    const Complex<Triple> from = last[0], to = last[1];
    const Triple ang = arctangent(to.y * from.x - to.x * from.y, to.x * from.x + to.y * from.y);
    const float est = atan2(-w.y.h, gap[0].x.h) - atan2(-w.y.h, gap[1].x.h) - smooth;
    const float turns = rint((-est - ang.h) * 0.159154943f);
    const Triple two_pi = Triple{6.28318548f, -1.74845553e-07f, -6.86049804e-15f};
    const Triple total = -(ang + turns * two_pi) - first - (lower ? -dual : dual) - lift;
    value = narrow(total);
    return isfinite(value.h) && isfinite(value.l) ? 0 : 3;
}

// CPU prototypes stop here.
#ifndef SA16_ARITHMETIC_ONLY

struct Point {
    Triple x, y, z;
};

static inline Triple dot(Point a, Point b) { return a.x * b.x + a.y * b.y + a.z * b.z; }

static inline Point operator*(Triple k, Point a) { return Point{k * a.x, k * a.y, k * a.z}; }

// A position's pair and its third float.
static inline Point point(const device float2 *p, const device float *low)
{
    return Point{Triple{p[0].x, p[0].y, low[0]}, Triple{p[1].x, p[1].y, low[1]}, Triple{p[2].x, p[2].y, low[2]}};
}

// The gauge direction, made a unit vector, and two unit axes across it: the
// first from the coordinate axis of q's smallest component, as the CPU.
struct Frame {
    Point u, v, q;
};

static inline Frame frame_of(const device float2 *gauge)
{
    const Triple one = Triple{1, 0, 0}, zero = Triple{0, 0, 0};
    const Point g = Point{Triple{gauge[0].x, gauge[0].y, 0}, Triple{gauge[1].x, gauge[1].y, 0},
                          Triple{gauge[2].x, gauge[2].y, 0}};
    Frame f;
    f.q = (one / root(dot(g, g))) * g;
    const float x = fabs(f.q.x.h), y = fabs(f.q.y.h), z = fabs(f.q.z.h);
    const int axis = x <= y && x <= z ? 0 : y <= z ? 1 : 2;
    const Triple along = axis == 0 ? f.q.x : axis == 1 ? f.q.y : f.q.z;
    Point e = Point{-(along * f.q.x), -(along * f.q.y), -(along * f.q.z)};
    if (axis == 0) e.x = e.x + one;
    if (axis == 1) e.y = e.y + one;
    if (axis == 2) e.z = e.z + one;
    f.u = (one / root(dot(e, e))) * e;
    f.v = Point{f.q.y * f.u.z - f.q.z * f.u.y, f.q.z * f.u.x - f.q.x * f.u.z, f.q.x * f.u.y - f.q.y * f.u.x};
    (void)zero;
    return f;
}

static inline void store(threadgroup float *at, Triple x)
{
    at[0] = x.h;
    at[1] = x.m;
    at[2] = x.l;
}

struct Vector {
    Pair x, y, z;
};

// a.b: the sum of the high parts of the three exact products is exact.
static inline Pair dot(Vector a, Vector b)
{
    const Pair p = prod(a.x.h, b.x.h), q = prod(a.y.h, b.y.h), r = prod(a.z.h, b.z.h);
    const Pair s = sum(p.h, q.h), t = sum(s.h, r.h);
    const float cross = fma(a.x.h, b.x.l, a.x.l * b.x.h) + fma(a.y.h, b.y.l, a.y.l * b.y.h) +
                        fma(a.z.h, b.z.l, a.z.l * b.z.h);
    return quick(t.h, cross + (((p.l + q.l) + r.l) + (s.l + t.l)));
}

// a - b for FP64 values in three floats, to a few units in the 48th bit of
// the difference itself, however much cancels.
static inline Pair difference(float2 a, float a3, float2 b, float b3)
{
    const Pair s = sum(a.x, -b.x), t = sum(a.y, -b.y), u = sum(s.h, t.h);
    return quick(u.h, u.l + ((s.l + t.l) + (a3 - b3)));
}

// scratch holds the level-4 shares (2,3,BATCH) and then one level's gauge
// vectors w_k q x x'(t_k) (2,3,16 N): SCRATCH floats cover both.
template <int N>
static void evaluate(const device int *offsets, const device float2 *tx, const device float *tx_low,
                     const device float2 *sxbd, const device float *sxbd_low, const device float2 *deriv,
                     const device float2 *wparam, const device float2 *ends, const device float *ends_low,
                     const device float2 *gauge, const device float *constants, const device int *levels,
                     const device float4 *roots, device float2 *ias, device int *info, uint patch, int self, int simd,
                     int lane, threadgroup float *edges, threadgroup float *scratch, threadgroup float2 *sums,
                     threadgroup uchar *error, threadgroup ushort *tasks4, threadgroup ushort *tasks,
                     threadgroup atomic_int *used)
{
    const int start = offsets[patch], count = offsets[patch + 1] - start;
    if (count <= 0) return;
    const int Q = rows_per_node * N, per_edge = 19 * N + 18;
    const Table<N> table = table_of<N>(constants);
    const Frame frame = frame_of(gauge + 3 * patch);
    const Vector q = Vector{narrow(frame.q.x), narrow(frame.q.y), narrow(frame.q.z)};
    const int member = lane % width, slot = simd * (lanes / width) + lane / width;

    // The edges in the frame: nodes, derivatives and ends, then the Legendre
    // coefficients of the nodes.
    for (int u = self; u < 3 * N + 6; u += THREADS) {
        if (u < 3 * N) {
            const int e = u / N, j = u - e * N;
            const uint at = 3 * (uint(Q) * (3 * patch + uint(e)) + uint(j));
            const Point x = point(sxbd + at, sxbd_low + at);
            threadgroup float *out = edges + e * per_edge + 9 * j;
            store(out, dot(frame.u, x));
            store(out + 3, dot(frame.v, x));
            store(out + 6, dot(frame.q, x));
            const Vector d = Vector{Pair{deriv[at].x, deriv[at].y}, Pair{deriv[at + 1].x, deriv[at + 1].y},
                                    Pair{deriv[at + 2].x, deriv[at + 2].y}};
            const Pair d1 = dot(Vector{narrow(frame.u.x), narrow(frame.u.y), narrow(frame.u.z)}, d);
            const Pair d2 = dot(Vector{narrow(frame.v.x), narrow(frame.v.y), narrow(frame.v.z)}, d);
            threadgroup float *dy = edges + e * per_edge + 15 * N + 4 * j;
            dy[0] = d1.h;
            dy[1] = d1.l;
            dy[2] = d2.h;
            dy[3] = d2.l;
        } else {
            const int v = u - 3 * N, e = v / 2, side = v - 2 * e;
            const uint at = 3 * (2 * (3 * patch + uint(e)) + uint(side));
            const Point x = point(ends + at, ends_low + at);
            threadgroup float *out = edges + e * per_edge + 19 * N + 9 * side;
            store(out, dot(frame.u, x));
            store(out + 3, dot(frame.v, x));
            store(out + 6, dot(frame.q, x));
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int u = self; u < 3 * N; u += THREADS) {
        const int e = u / N, k = u - e * N;
        const threadgroup float *nodes = edges + e * per_edge;
        Triple re = Triple{0, 0, 0}, im = re;
        for (int j = 0; j < N / 2; ++j) {
            const Triple row = load(table.transform + 3 * (j + (N / 2) * k));
            const threadgroup float *near = nodes + 9 * j, *far = nodes + 9 * (N - 1 - j);
            if (k % 2) {
                re = re + row * (load(near) - load(far));
                im = im + row * (load(near + 3) - load(far + 3));
            } else {
                re = re + row * (load(near) + load(far));
                im = im + row * (load(near + 3) + load(far + 3));
            }
        }
        threadgroup float *out = edges + e * per_edge + 9 * N + 6 * k;
        store(out, re);
        store(out + 3, im);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int base = 0; base < count; base += BATCH) {
        const int size = min(BATCH, count - base);
        const uint first = uint(start + base);
        // Level 4, the three edges in one queue; tasks holds the pairs left
        // to a SIMD group.
        for (int l = 4 + self; l < 6; l += THREADS) atomic_store_explicit(used + l, 0, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int u = self; u < 3 * size; u += THREADS)
            if (levels[3 * first + uint(u)] == 4)
                tasks4[atomic_fetch_add_explicit(used + 4, 1, memory_order_relaxed)] = ushort(u);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const int queued4 = atomic_load_explicit(used + 4, memory_order_relaxed);
        for (int id = self; id < queued4; id += THREADS) {
            const int u = tasks4[id], j = u / 3, e = u - 3 * j;
            const uint target = first + uint(j);
            const Point x = point(tx + 3 * target, tx_low + 3 * target);
            const float4 z = roots[3 * target + uint(e)];
            Pair share = Pair{0, 0};
            const int status = ssq(table, edge_of<N>(edges + e * per_edge),
                                   Complex<Triple>{dot(frame.u, x), dot(frame.v, x)}, dot(frame.q, x),
                                   Pair{z.x, z.y}, Pair{z.z, z.w}, -1, share);
            if (status == 4) tasks[atomic_fetch_add_explicit(used + 5, 1, memory_order_relaxed)] = ushort(u);
            scratch[2 * u] = status ? as_type<float>(0x7fc00000u) : share.h;
            scratch[2 * u + 1] = status ? float(status) : share.l;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const int shared = atomic_load_explicit(used + 5, memory_order_relaxed);
        for (int id = simd; id < shared; id += THREADS / lanes) {
            const int u = tasks[id], j = u / 3, e = u - 3 * j;
            const uint target = first + uint(j);
            const Point x = point(tx + 3 * target, tx_low + 3 * target);
            const float4 z = roots[3 * target + uint(e)];
            Pair share = Pair{0, 0};
            const int status = ssq(table, edge_of<N>(edges + e * per_edge),
                                   Complex<Triple>{dot(frame.u, x), dot(frame.v, x)}, dot(frame.q, x),
                                   Pair{z.x, z.y}, Pair{z.z, z.w}, lane, share);
            if (lane == 0) {
                scratch[2 * u] = status ? as_type<float>(0x7fc00000u) : share.h;
                scratch[2 * u + 1] = status ? float(status) : share.l;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        // A target takes its edges in order and stops at the first that fails.
        for (int j = self; j < size; j += THREADS) {
            const float2 before = ias[first + uint(j)];
            Pair s = Pair{before.x, before.y};
            int code = 0;
            for (int e = 0; e < 3; ++e) {
                if (levels[3 * (first + uint(j)) + uint(e)] != 4 || code) continue;
                const float h = scratch[2 * (3 * j + e)], l = scratch[2 * (3 * j + e) + 1];
                if (isnan(h))
                    code = int(l);
                else
                    s = s + Pair{h, l};
            }
            sums[j] = float2(s.h, s.l);
            error[j] = uchar(code);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (int e = 0; e < 3; ++e) {
            for (int l = self; l < 4; l += THREADS) atomic_store_explicit(used + l, 0, memory_order_relaxed);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (int j = self; j < size; j += THREADS) {
                const int l = levels[3 * (first + uint(j)) + uint(e)];
                if (l >= 0 && l < 4 && error[j] == 0)
                    tasks[l * BATCH + atomic_fetch_add_explicit(used + l, 1, memory_order_relaxed)] = ushort(j);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const uint edge = 3 * uint(Q) * (3 * patch + uint(e));
            for (int l = 0; l < 4; ++l) {
                // Level l has N (1, 4, 8, 16) nodes after N (0, 1, 5, 13).
                const int nodes = l ? N * (2 << l) : N, begin = l ? N * ((2 << l) - 3) : 0;
                const int queued = atomic_load_explicit(used + l, memory_order_relaxed);
                if (queued > 0) {
                    for (int k = self; k < nodes; k += THREADS) {
                        const uint at = edge + 3 * uint(begin + k);
                        const Vector d = Vector{Pair{deriv[at].x, deriv[at].y}, Pair{deriv[at + 1].x, deriv[at + 1].y},
                                                Pair{deriv[at + 2].x, deriv[at + 2].y}};
                        const Pair w = Pair{wparam[begin + k].x, wparam[begin + k].y};
                        const Pair cx = w * (q.y * d.z - q.z * d.y), cy = w * (q.z * d.x - q.x * d.z);
                        const Pair cz = w * (q.x * d.y - q.y * d.x);
                        threadgroup float *out = scratch + 6 * k;
                        out[0] = cx.h;
                        out[1] = cx.l;
                        out[2] = cy.h;
                        out[3] = cy.l;
                        out[4] = cz.h;
                        out[5] = cz.l;
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                const threadgroup ushort *queue = tasks + l * BATCH;
                for (int head = 0; head < queued; head += THREADS / width) {
                    // A SIMD group runs one loop: its lanes past the queue
                    // repeat the last pair and store nothing.
                    if (head + simd * (lanes / width) >= queued) continue;
                    const int id = head + slot, j = queue[min(id, queued - 1)];
                    const uint target = 3 * (first + uint(j));
                    const float2 t0 = tx[target], t1 = tx[target + 1], t2 = tx[target + 2];
                    const float l0 = tx_low[target], l1 = tx_low[target + 1], l2 = tx_low[target + 2];
                    Pair acc = Pair{0, 0};
                    for (int k = member; k < nodes; k += width) {
                        const uint at = edge + 3 * uint(begin + k);
                        const Vector d = Vector{difference(sxbd[at], sxbd_low[at], t0, l0),
                                                difference(sxbd[at + 1], sxbd_low[at + 1], t1, l1),
                                                difference(sxbd[at + 2], sxbd_low[at + 2], t2, l2)};
                        const threadgroup float *c = scratch + 6 * k;
                        const Vector wc = Vector{Pair{c[0], c[1]}, Pair{c[2], c[3]}, Pair{c[4], c[5]}};
                        const Pair inv = inverse_root(dot(d, d));
                        acc = acc + (dot(d, wc) * (inv * inv)) / (Pair{1, 0} - inv * dot(q, d));
                    }
                    for (int step = width / 2; step > 0; step /= 2) {
                        const float2 other = simd_shuffle_xor(float2(acc.h, acc.l), ushort(step));
                        acc = acc + Pair{other.x, other.y};
                    }
                    if (member == 0 && id < queued) {
                        const float2 before = sums[j];
                        const Pair s = Pair{before.x, before.y} + acc;
                        sums[j] = float2(s.h, s.l);
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
        for (int j = self; j < size; j += THREADS) {
            const float2 s = sums[j];
            int code = error[j];
            if (!code && !(isfinite(s.x) && isfinite(s.y))) code = 3;
            info[first + uint(j)] = code;
            if (!code) ias[first + uint(j)] = s;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

#define ANGLE_KERNEL(name, order)                                                                             \
    kernel void name(const device int *offsets [[buffer(0)]], const device float2 *tx [[buffer(1)]],          \
                     const device float *tx_low [[buffer(2)]], const device float2 *sxbd [[buffer(3)]],       \
                     const device float *sxbd_low [[buffer(4)]], const device float2 *deriv [[buffer(5)]],    \
                     const device float2 *wparam [[buffer(6)]], const device float2 *ends [[buffer(7)]],      \
                     const device float *ends_low [[buffer(8)]], const device float2 *gauge [[buffer(9)]],    \
                     const device float *constants [[buffer(10)]], const device int *levels [[buffer(11)]],   \
                     const device float4 *roots [[buffer(12)]], device float2 *ias [[buffer(13)]],            \
                     device int *info [[buffer(14)]], uint patch [[threadgroup_position_in_grid]],            \
                     uint self [[thread_index_in_threadgroup]], uint simd [[simdgroup_index_in_threadgroup]], \
                     uint lane [[thread_index_in_simdgroup]])                                                 \
    {                                                                                                         \
        threadgroup float edges[3 * (19 * order + 18)];                                                       \
        threadgroup float scratch[6 * (BATCH > 16 * order ? BATCH : 16 * order)];                             \
        threadgroup float2 sums[BATCH];                                                                       \
        threadgroup uchar error[BATCH];                                                                       \
        threadgroup ushort tasks4[3 * BATCH];                                                                 \
        threadgroup ushort tasks[4 * BATCH];                                                                  \
        threadgroup atomic_int used[6];                                                                       \
        evaluate<order>(offsets, tx, tx_low, sxbd, sxbd_low, deriv, wparam, ends, ends_low, gauge, constants, \
                        levels, roots, ias, info, patch, int(self), int(simd), int(lane), edges, scratch,     \
                        sums, error, tasks4, tasks, used);                                                    \
    }

ANGLE_KERNEL(angles16, 16)
ANGLE_KERNEL(angles24, 24)
#endif
