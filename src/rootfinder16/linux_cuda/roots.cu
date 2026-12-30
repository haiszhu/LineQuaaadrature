#include "rf16_cuda.h"
#include <cuda_runtime.h>
#include <math_constants.h>
#include <cmath>
#include <type_traits>

namespace {
template <class T> struct ComplexValue {
    T x, y;
};

template <class T> __device__ inline ComplexValue<T> operator+(ComplexValue<T> a, ComplexValue<T> b) {
    return {a.x + b.x, a.y + b.y};
}
template <class T> __device__ inline ComplexValue<T> operator-(ComplexValue<T> a, ComplexValue<T> b) {
    return {a.x - b.x, a.y - b.y};
}
template <class T> __device__ inline ComplexValue<T> operator*(T a, ComplexValue<T> b) {
    return {a * b.x, a * b.y};
}
template <class T> __device__ inline ComplexValue<T> operator*(ComplexValue<T> a, ComplexValue<T> b) {
    return {a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x};
}
template <class T> __device__ inline ComplexValue<T> operator/(ComplexValue<T> a, ComplexValue<T> b) {
    // Scale by the larger component to avoid squaring a small denominator.
    if (fabs(b.x) < fabs(b.y)) {
        T r = b.x / b.y, d = b.y + b.x * r;
        return {(a.x * r + a.y) / d, (a.y * r - a.x) / d};
    }
    T r = b.y / b.x, d = b.x + b.y * r;
    return {(a.x + a.y * r) / d, (a.y - a.x * r) / d};
}
template <class T> __device__ inline ComplexValue<T> principal_sqrt(ComplexValue<T> a) {
    if (a.x == 0 && a.y == 0) return {0, a.y};
    T d = sqrt(T(0.5) * (hypot(a.x, a.y) + fabs(a.x)));
    if (a.x >= 0) return {d, T(0.5) * a.y / d};
    return {T(0.5) * fabs(a.y) / d, copysign(d, a.y)};
}

template <class T> struct Point3 {
    T x, y, z;
};
template <class T> __device__ inline Point3<T> operator-(Point3<T> a, Point3<T> b) {
    return {a.x - b.x, a.y - b.y, a.z - b.z};
}
template <class T> __device__ inline T dot(Point3<T> a, Point3<T> b) {
    return a.x * b.x + a.y * b.y + a.z * b.z;
}

template <int N, class T> __device__ inline Point3<T> node(const T *s, int k) {
    return {s[k], s[N + k], s[2 * N + k]};
}

// Full unrolling works well for SSQ. In the common-only kernel the
// compiler otherwise spills temporaries across the edge loop.
template <int N, bool ssq = false, class T>
__device__ ComplexValue<T> chord(const T *gl, const T *s, Point3<T> t) {
    // Preserve the first two nodes on ties, including the signed chord.
    T first = T(CUDART_INF), second = T(CUDART_INF);
    int a = 0, b = 0;
    constexpr int width = std::is_same_v<T, float> ? (ssq ? N : 8) : 2;
#pragma unroll width
    for (int k = 0; k < N; ++k) {
        Point3<T> r = node<N>(s, k) - t;
        T d = dot(r, r);
        if constexpr (std::is_same_v<T, float>) {
            bool nearest = d < first;
            b = nearest ? a : (d < second ? k : b);
            a = nearest ? k : a;
            second = fminf(second, fmaxf(d, first));
            first = fminf(first, d);
        } else if (d < first) {
            second = first;
            b = a;
            first = d;
            a = k;
        } else if (d < second) {
            second = d;
            b = k;
        }
    }
    Point3<T> p = node<N>(s, a) - node<N>(s, b), r = t - node<N>(s, a);
    T inv = T(1) / dot(p, p), proj = dot(r, p), dt = gl[a] - gl[b];
    return {gl[a] + dt * proj * inv, sqrt(fmax(T(0), first - proj * proj * inv)) * dt * sqrt(inv)};
}

template <class T>
__device__ inline ComplexValue<T> add_term(ComplexValue<T> a, T c, ComplexValue<T> b) {
    return {fma(c, b.x, a.x), fma(c, b.y, a.y)};
}

// F = r.r with r = x(z)-target, and g = r.r', h = r'.r', all without complex conjugation.
// Shift the constant term first as in the Linux x86-64 reference.
template <bool derivative, int terms = 16, class T>
__device__ ComplexValue<T> evaluate(const T *c, Point3<T> t, ComplexValue<T> z, ComplexValue<T> &g, ComplexValue<T> &h) {
    ComplexValue<T> x = {c[0] - t.x, 0}, y = {c[16] - t.y, 0}, w = {c[32] - t.z, 0};
    x = x + c[1] * z;
    y = y + c[17] * z;
    w = w + c[33] * z;
    ComplexValue<T> dx = {c[1], 0}, dy = {c[17], 0}, dw = {c[33], 0};
    ComplexValue<T> pm = {1, 0}, p = z, dm = {0, 0}, d = {1, 0};
    // Full unrolling makes both rational factors compile-time constants.
#pragma unroll
    for (int k = 2; k < terms; ++k) {
        T a = T(2 * k - 1) / k, b = T(1 - k) / k;
        ComplexValue<T> next = {fma(a, fma(z.x, p.x, -z.y * p.y), b * pm.x),
                                fma(a, fma(z.x, p.y, z.y * p.x), b * pm.y)};
        x = add_term(x, c[k], next);
        y = add_term(y, c[k + 16], next);
        w = add_term(w, c[k + 32], next);
        if (derivative) {
            // P′_k = P′_{k-2} + (2k-1) P_{k-1}.
            ComplexValue<T> dn = add_term(dm, T(2 * k - 1), p);
            dx = add_term(dx, c[k], dn);
            dy = add_term(dy, c[k + 16], dn);
            dw = add_term(dw, c[k + 32], dn);
            dm = d;
            d = dn;
        }
        pm = p;
        p = next;
    }
    if (derivative) {
        g = x * dx + y * dy + w * dw;
        h = dx * dx + dy * dy + dw * dw;
    }
    return x * x + y * y + w * w;
}

using Complex32 = ComplexValue<float>;

// Reuse a refined FP32 reciprocal across the two components of a node
// offset. Correct each quotient with its own residual. Only used in
// the bounded region selected by polish_ssq.
__device__ inline float reciprocal32(float d) {
    float r;
    asm("rcp.approx.f32 %0,%1;" : "=f"(r) : "f"(d));
    return fmaf(r, fmaf(-d, r, 1.f), r);
}

__device__ inline float quotient32(float a, float b, float inverse) {
    float q = a * inverse;
    return fmaf(inverse, fmaf(-b, q, a), q);
}

// Cache the scaled divisor. The six coordinates of the interpolant
// and its derivative all share the same complex normalization.
template <class T> struct Divisor {
    bool swapped;
    T ratio, d;

    __device__ explicit Divisor(ComplexValue<T> b) {
        swapped = fabs(b.x) < fabs(b.y);
        T lo = swapped ? b.x : b.y, hi = swapped ? b.y : b.x;
        ratio = lo / hi;
        d = hi + lo * ratio;
    }
    __device__ ComplexValue<T> divide(ComplexValue<T> a) const {
        T hi = swapped ? a.y : a.x, lo = swapped ? a.x : a.y;
        T re = hi + lo * ratio;
        T im = swapped ? hi * ratio - lo : lo - hi * ratio;
        return {re / d, im / d};
    }
};

template <class T> constexpr T newton_tolerance = std::is_same_v<T, float> ? T(5.e-7) : T(1.e-15);

// A Newton step solves F + 2 r.r' dt + r'.r' dt^2 = 0, as on the CPU and as order 8's does: where a
// target is in line with a straight edge the two roots of F meet, and the plain step only halves the
// error. z keeps the sign of side, and |Im z| >= newton_tolerance.
template <int terms = 16, class T>
__device__ ComplexValue<T> newton(const T *c, Point3<T> t, T side, ComplexValue<T> &z, ComplexValue<T> &f,
                                  ComplexValue<T> &g) {
    ComplexValue<T> h;
    f = evaluate<true, terms>(c, t, z, g, h);
    ComplexValue<T> q = principal_sqrt(g * g - h * f);
    q.y = copysign(fmax(fabs(q.y), T(1.e-30)), q.y);
    if (signbit(q.y) != signbit(z.y)) q = T(-1) * q;
    ComplexValue<T> step = Divisor<T>(g + q).divide(T(-1) * f);
    z = z + step;
    z.y = copysign(fmax(fabs(z.y), newton_tolerance<T>), side);
    return step;
}

// The quadratic leaves out bow |dt|^2 (1+2|dt|/|Im z|). The first step never ends the search.
template <class T> __device__ bool last_step(int k, T bow, ComplexValue<T> step, ComplexValue<T> z) {
    T d = hypot(step.x, step.y);
    return d < newton_tolerance<T> || (k > 1 && bow * d * d * (1 + 2 * d / fabs(z.y)) < newton_tolerance<T>);
}

template <class T> __device__ int refine(const T *c, Point3<T> t, T bow, ComplexValue<T> &z) {
    constexpr T tolerance = newton_tolerance<T>;
    ComplexValue<T> prev = z, old = z, fp = {0, 0}, fo = {0, 0}, g, h;
    T side = z.y;
    z.y = copysign(fmax(fabs(z.y), tolerance), side);
    for (int k = 1; k <= 20; ++k) {
        old = prev;
        fo = fp;
        prev = z;
        ComplexValue<T> step = newton(c, t, side, z, fp, g);
        if (last_step(k, bow, step, z)) return k;
    }
    // Preserve the last two Newton iterates for the Muller fallback.
    for (int k = 21; k <= 40; ++k) {
        ComplexValue<T> f = evaluate<false>(c, t, z, g, h);
        ComplexValue<T> q = (z - prev) / (prev - old), u = q + ComplexValue<T>{1, 0};
        ComplexValue<T> a = q * f - q * u * fp + q * q * fo;
        ComplexValue<T> b = (T(2) * q + ComplexValue<T>{1, 0}) * f - u * u * fp + q * q * fo;
        ComplexValue<T> h = u * f, s = principal_sqrt(b * b - T(4) * a * h);
        ComplexValue<T> d1 = b + s, d2 = b - s;
        ComplexValue<T> den = hypot(d1.x, d1.y) > hypot(d2.x, d2.y) ? d1 : d2;
        ComplexValue<T> step = (T(-2) * (z - prev) * h) / den;
        old = prev;
        fo = fp;
        prev = z;
        fp = f;
        z = z + step;
        if (hypot(step.x, step.y) < tolerance) return k;
    }
    z = {T(CUDART_NAN), T(CUDART_NAN)};
    return 0;
}

using Complex = ComplexValue<double>;
using Point = Point3<double>;
using Point32 = Point3<float>;

// Majorize |P_k| and its first two derivatives on |z| <= radius.
// Replacing subtraction by addition bounds the absolute coefficients.
// The radius controls coverage only. Larger disks give looser bounds.
constexpr double radius = 3.5;
struct Bounds {
    double value, first, second, bow;                  // bow bounds |r''|/(2|r'|) on |t| < 1
};

template <class T> __device__ Bounds edge_bounds(const T *c) {
    double linear = 0, bow = 0;
    Bounds prev = {1, 0, 0}, p = {radius, 1, 0}, sums = {};
#pragma unroll
    for (int k = 1; k < 16; ++k) {
        if (k > 1) {
            double a = double(2 * k - 1) / k, b = double(k - 1) / k;
            Bounds next = {a * radius * p.value + b * prev.value,
                           a * (p.value + radius * p.first) + b * prev.first,
                           a * (2 * p.first + radius * p.second) + b * prev.second};
            prev = p;
            p = next;
        }
        Point term = {c[k], c[k + 16], c[k + 32]};
        double size = sqrt(dot(term, term));
        if (k == 1) linear = size;
        bow += (k - 1) * k * (k + 1) * (k + 2) / 16. * size;
        sums.value = fma(size, p.value, sums.value);
        sums.first = fma(size, p.first, sums.first);
        sums.second = fma(size, p.second, sums.second);
    }
    // Skip the entire edge when the nonlinear derivative bound reaches
    // the linear speed. All threads for this edge then take the same path.
    if (!(sums.first < 2 * linear)) sums = {};
    sums.bow = bow / linear;
    return sums;
}

// Test the disk around the last full evaluation point z containing the
// original chord seed. M bounds |F''| there. See README for the argument.
__device__ bool same_root(const double *c, Point t, Bounds b, Complex seed, Complex z, Complex step, Complex df) {
    Complex diff = z - seed;
    double d = sqrt(diff.x * diff.x + diff.y * diff.y) + 8 * fmax(1.e-15, hypot(step.x, step.y));
    Point center = {c[0] - t.x, c[16] - t.y, c[32] - t.z};
    double m = 2 * (b.first * b.first + (b.value + sqrt(dot(center, center))) * b.second);
    // A lower bound on |F'(z)| avoids another square root.
    double slope = fmax(fabs(df.x), fabs(df.y));
    return isfinite(slope) && m > 0 && m * d < 0.45 * slope &&
           sqrt(z.x * z.x + z.y * z.y) + d < radius && fabs(z.y) > 1.e-12;
}

// Only full 16-term steps can accept a result. Leave the input unchanged
// on rejection so the original solver can restart with its own history.
__device__ int predict(const double *c, Point t, Bounds b, Complex &seed) {
    Complex z = seed, last, step, f, g;
    newton<5>(c, t, seed.y, z, f, g);
    newton<8>(c, t, seed.y, z, f, g);
    int k = 3;
    do {
        last = z;
        step = newton(c, t, seed.y, z, f, g);
    } while (!last_step(k, b.bow, step, z) && ++k <= 7);
    if (k > 7 || !same_root(c, t, b, seed, last, step, 2. * g)) return 0;
    seed = z;
    return k;
}

template <class T> struct Route {
    T major_inv, minor_inv;
    __device__ T metric(ComplexValue<T> z, int panels) const {
        T u = fmax(T(-1), fmin(T(1), z.x));
        int j = min(panels - 1, int(panels * (u + 1) * T(0.5)));
        T x = major_inv * (panels * (z.x + 1) - (2 * j + 1));
        T y = minor_inv * panels * z.y;
        return x * x + y * y;
    }
    __device__ bool inside(ComplexValue<T> z, int panels) const { return metric(z, panels) < 1; }
    // Replay the original Newton sequence near a routing boundary.
    template <bool guard = false> __device__ int level(ComplexValue<T> z) const {
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            constexpr int panels[] = {1, 4, 8, 16};
            T q = metric(z, panels[k]);
            if constexpr (guard) {
                if (fabs(q - 1) < 1.e-11) return -1;
            }
            if (!(q < 1)) return k;
        }
        return 4;
    }
};

// The CPU barycentric loop uses every node of the edge, including all
// 24 nodes at GL24. Preserve its order of summation in both passes.
template <int N, bool reuse, class T>
__device__ __forceinline__ ComplexValue<T> polish_step(const T *gl, const T *lambda, const T *s,
                                                       Point3<T> t, ComplexValue<T> z) {
    // Partial unrolling bounds register pressure at GL24 and in double precision.
    static_assert(!reuse || std::is_same_v<T, float>, "reciprocal reuse is FP32 only");
    ComplexValue<T> weights[N];
    ComplexValue<T> sum = {}, x = {}, y = {}, w = {};
    constexpr int width = std::is_same_v<T, double> ? 4 : (reuse ? (N == 16 ? 16 : 8) : 1);
#pragma unroll width
    for (int j = 0; j < N; ++j) {
        T v = z.x - gl[j], norm = v * v + z.y * z.y;
        ComplexValue<T> inv;
        if constexpr (reuse) {
            float r = reciprocal32(norm);
            inv = {quotient32(v, norm, r), quotient32(-z.y, norm, r)};
        } else {
            inv = {v / norm, -z.y / norm};
        }
        ComplexValue<T> q = lambda[j] * inv;
        weights[j] = q * inv;
        Point3<T> delta = node<N>(s, j) - t;
        sum = sum + q;
        x = x + delta.x * q;
        y = y + delta.y * q;
        w = w + delta.z * q;
    }
    Divisor<T> divisor(sum);
    x = divisor.divide(x);
    y = divisor.divide(y);
    w = divisor.divide(w);
    ComplexValue<T> dx = {}, dy = {}, dw = {};
#pragma unroll width
    for (int j = 0; j < N; ++j) {
        ComplexValue<T> q = weights[j];
        Point3<T> r = node<N>(s, j) - t;
        dx = dx + q * ComplexValue<T>{x.x - r.x, x.y};
        dy = dy + q * ComplexValue<T>{y.x - r.y, y.y};
        dw = dw + q * ComplexValue<T>{w.x - r.z, w.y};
    }
    dx = divisor.divide(dx);
    dy = divisor.divide(dy);
    dw = divisor.divide(dw);
    return Divisor<T>(T(2) * (x * dx + y * dy + w * dw)).divide(x * x + y * y + w * w);
}

// Keep the full-range FP32 division path out of the hot loop.
template <int N>
__device__ __noinline__ Complex32 polish_extreme(const float *gl, const float *lambda, const float *s,
                                                 Point32 t, Complex32 z) {
    return polish_step<N, false>(gl, lambda, s, t, z);
}

template <int N, class T>
__device__ int polish_ssq(const T *gl, const T *lambda, const T *s, Point3<T> t, ComplexValue<T> &z) {
    for (int k = 1; k <= 5; ++k) {
        ComplexValue<T> step;
        if constexpr (std::is_same_v<T, double>) {
            step = polish_step<N, false>(gl, lambda, s, t, z);
        } else {
            // With GL nodes in [-1,1], every squared offset is in [2^-120,41]
            // in this region. Check once per iterate instead of once per node.
            step = (fabsf(z.y) >= 0x1p-60f && fabsf(z.y) <= 4.f && fabsf(z.x) <= 4.f)
                       ? polish_step<N, true>(gl, lambda, s, t, z)
                       : polish_extreme<N>(gl, lambda, s, t, z);
        }
        z = z - step;
        if (hypot(step.x, step.y) <= T(1.e-8) * fabs(z.y)) return k;
    }
    return 5;
}

// Both FP64 progressive paths restart the full solver at the chord on
// rejection, including predictions close to a refinement boundary.
template <bool progressive, class T>
__device__ __forceinline__ int solve_root(const T *c, Point3<T> t, const Bounds *bounds,
                                          Route<T> ellipse, ComplexValue<T> &z, int &level,
                                          int *accepted) {
    if constexpr (progressive) {
        if (bounds->first > 0) {
            ComplexValue<T> seed = z;
            int k = predict(c, t, *bounds, z);
            if (k) {
                level = ellipse.template level<true>(z);
                if (level >= 0) {
                    if (accepted) *accepted = 1;
                    return k;
                }
            }
            z = seed;
        }
        if (accepted) *accepted = 0;
    }
    int k = refine(c, t, T(bounds->bow), z);
    level = k ? ellipse.level(z) : 3;
    return k;
}

enum class Method { full, progressive, ssq };

template <int N, Method method, class T>
__global__ void __launch_bounds__(128, sizeof(T) == sizeof(float)
                                           ? (N == 16 && method == Method::ssq ? 4 : 5)
                                           : (method == Method::full ? 3 : 2))
    solve(const int *offsets, const T *tx, const T *gl, const T *sx, const T *coeff,
          ComplexValue<T> *roots, int *steps, int *levels, ComplexValue<T> *seeds, int *marked,
          int *diagnostic, Route<T> ellipse) {
    constexpr bool polish = method == Method::ssq;
    constexpr bool progressive = method == Method::progressive || (polish && std::is_same_v<T, double>);
    __shared__ T nodes[9 * N], poly[9 * 16], rule[N];
    int lane = threadIdx.x, p = blockIdx.x;
    int start = offsets[p];
    unsigned count = offsets[p + 1] - start;
    for (int j = lane; j < 9 * N; j += blockDim.x)
        nodes[j] = sx[size_t(p) * 9 * N + j];
    for (int j = lane; j < 9 * 16; j += blockDim.x)
        poly[j] = coeff[size_t(p) * 9 * 16 + j];
    if (lane < N) rule[lane] = gl[lane];
    __syncthreads();
    __shared__ Bounds bounds[3];
    if (lane < 3) bounds[lane] = edge_bounds(poly + 48 * lane);
    __syncthreads();
    if constexpr (polish) {
        __shared__ T lambda[N];
        // The same weights serve all three edges of this patch.
        if (lane < N) {
            T product = T(1);
            for (int j = 0; j < N; ++j)
                if (lane != j) product *= rule[lane] - rule[j];
            lambda[lane] = T(1) / product;
        }
        // Bound the queue independently of the caller's patch size. Split
        // large patches into batches inside this block, keeping the patch data.
        constexpr unsigned batch = 512;
        __shared__ unsigned short tasks[3 * batch];
        __shared__ int used;
        for (unsigned base = 0; base < count; base += batch) {
            if (lane == 0) used = 0;
            __syncthreads();
            unsigned size = min(batch, count - base);
            size_t first = 3 * size_t(start + base);
            // Keep adjacent lanes on one edge except at edge boundaries.
            // There are only three edges, so two comparisons suffice.
            for (unsigned u = lane; u < 3 * size; u += blockDim.x) {
                unsigned e = (u >= size) + (u >= 2 * size), j = u - e * size;
                size_t i = first + 3 * j;
                Point3<T> t = {tx[i], tx[i + 1], tx[i + 2]};
                ComplexValue<T> z = chord<N, true>(rule, nodes + 3 * N * e, t);
                if (seeds) seeds[i + e] = z;
                if (marked) marked[i + e] = ellipse.inside(z, 16);
                int level;
                int k =
                    solve_root<progressive>(poly + 48 * e, t, bounds + e, ellipse, z, level, nullptr);
                roots[i + e] = z;
                steps[i + e] = k;
                levels[i + e] = level;
                if (level == 4) {
                    // Index relative to this batch, in the output layout.
                    tasks[atomicAdd(&used, 1)] = 3 * j + e;
                } else if (diagnostic) {
                    diagnostic[i + e] = 0;
                }
            }
            // Each task has a unique output. The order of the queue is immaterial.
            __syncthreads();
            for (int k = lane; k < used; k += blockDim.x) {
                unsigned task = tasks[k], e = task % 3;
                size_t i = first + task, j = i - e;
                Point3<T> t = {tx[j], tx[j + 1], tx[j + 2]};
                ComplexValue<T> z = roots[i];
                int iterations = polish_ssq<N>(rule, lambda, nodes + 3 * N * e, t, z);
                roots[i] = z;
                if (diagnostic) diagnostic[i] = iterations;
            }
            __syncthreads();
        }
    } else {
        // Visit one edge at a time for shared-memory broadcasts. All pairs
        // need a refined root, including those outside the L4 seed ellipse.
        for (int e = 0; e < 3; ++e) {
            for (unsigned j = lane; j < count; j += blockDim.x) {
                size_t i = 3 * size_t(start + j);
                Point3<T> t = {tx[i], tx[i + 1], tx[i + 2]};
                ComplexValue<T> z = chord<N>(rule, nodes + 3 * N * e, t);
                if (seeds) seeds[i + e] = z;
                if (marked) marked[i + e] = ellipse.inside(z, 16);
                int level;
                int k = solve_root<progressive>(poly + 48 * e, t, bounds + e, ellipse, z, level,
                                                diagnostic ? diagnostic + i + e : nullptr);
                roots[i + e] = z;
                steps[i + e] = k;
                levels[i + e] = level;
            }
        }
    }
}

template <Method method, class T>
int launch(int patches, int order, const int *offsets, const T *tx, const T *gl, const T *sx,
           const T *coeff, void *roots, int *steps, int *levels, void *seeds, int *marked,
           int *diagnostic, void *stream) {
    if (patches < 0 || (order != 16 && order != 24)) return cudaErrorInvalidValue;
    if (!patches) return cudaSuccess;
    if (!offsets || !tx || !gl || !sx || !coeff || !roots || !steps || !levels)
        return cudaErrorInvalidValue;
    T rho = std::exp(T(20) / T(order));
    Route<T> ellipse = {T(2) / (rho + T(1) / rho), T(2) / (rho - T(1) / rho)};
    auto kernel = order == 16 ? solve<16, method, T> : solve<24, method, T>;
    kernel<<<patches, 128, 0, static_cast<cudaStream_t>(stream)>>>(
        offsets, tx, gl, sx, coeff, static_cast<ComplexValue<T> *>(roots), steps, levels,
        static_cast<ComplexValue<T> *>(seeds), marked, diagnostic, ellipse);
    return cudaGetLastError();
}
} // namespace

extern "C" int rf16_cuda_roots_r64(int patches, int order, const int *offsets, const double *tx,
                                   const double *gl, const double *sx, const double *coeff, void *roots,
                                   int *steps, int *levels, void *seeds, int *marked, void *stream) {
    return launch<Method::full>(patches, order, offsets, tx, gl, sx, coeff, roots, steps, levels, seeds,
                                marked, nullptr, stream);
}

extern "C" int rf16_cuda_roots_progressive_r64(int patches, int order, const int *offsets,
                                               const double *tx, const double *gl, const double *sx,
                                               const double *coeff, void *roots, int *steps,
                                               int *levels, void *seeds, int *marked, int *accepted,
                                               void *stream) {
    return launch<Method::progressive>(patches, order, offsets, tx, gl, sx, coeff, roots, steps, levels,
                                       seeds, marked, accepted, stream);
}

extern "C" int rf16_cuda_roots_r32(int patches, int order, const int *offsets, const float *tx,
                                   const float *gl, const float *sx, const float *coeff, void *roots,
                                   int *steps, int *levels, void *seeds, int *marked, void *stream) {
    return launch<Method::full>(patches, order, offsets, tx, gl, sx, coeff, roots, steps, levels, seeds,
                                marked, nullptr, stream);
}

extern "C" int rf16_cuda_roots_ssq_r64(int patches, int order, const int *offsets, const double *tx,
                                       const double *gl, const double *sx, const double *coeff,
                                       void *roots, int *steps, int *levels, void *seeds, int *marked,
                                       int *polish_steps, void *stream) {
    return launch<Method::ssq>(patches, order, offsets, tx, gl, sx, coeff, roots, steps, levels, seeds,
                               marked, polish_steps, stream);
}

extern "C" int rf16_cuda_roots_ssq_r32(int patches, int order, const int *offsets, const float *tx,
                                       const float *gl, const float *sx, const float *coeff,
                                       void *roots, int *steps, int *levels, void *seeds, int *marked,
                                       int *polish_steps, void *stream) {
    return launch<Method::ssq>(patches, order, offsets, tx, gl, sx, coeff, roots, steps, levels, seeds,
                               marked, polish_steps, stream);
}
