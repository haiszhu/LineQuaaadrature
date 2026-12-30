// Order 8 on Metal: the root and the level of each edge, seen from a target. Order 4 has its levels in roots_vr4.metal.

// The principal root.
inline float2 csqrt(float2 a)
{
    const float r = length(a), t = sqrt(0.5f * (r + abs(a.x)));
    if (t == 0) return 0;
    const float q = 0.5f * a.y / t;
    return a.x >= 0 ? float2(t, q) : float2(abs(q), a.y < 0 ? -t : t);
}
inline float2 upper(float2 z) { return float2(z.x, max(abs(z.y), 1e-12f)); }

// The parameter t0 of an edge next to the target.
inline float nearest(device const Patch &p, int e, Point x)
{
    device const float (*a)[3] = p.edge[e];
    const float3 c0 = load(a[0]) - x.hi;
    float t0 = 0;
    for (int it = 0; it < 3; ++it) {
        float3 v = load(a[NG - 1]), d = 0;
        for (int i = NG - 2; i >= 0; --i) { d = d * t0 + v; v = v * t0 + (i ? load(a[i]) : c0); }
        t0 = clamp(t0 - dot(v, d) / dot(d, d), -1.5f, 1.5f);
    }
    return t0;
}
// An edge minus the target in powers of t - t0. The constant is as small as the
// distance and its rounding errors are too, so that a root t0 + z, |z| about the
// distance, has all its digits.
inline void recenter(device const Patch &p, int e, Point x, float t0, thread float3 *c)
{
#pragma METAL fp contract(off)
    device const float (*a)[3] = p.edge[e], (*a_lo)[3] = p.edge_lo[e];
    for (int i = 0; i < NG; ++i) c[i] = load(a[i]);
    float3 v = c[NG - 1], error = load(a_lo[NG - 1]);
    for (int i = NG - 2; i >= 0; --i) {
        const float3 q = v * t0, w = q + c[i], b = w - q;
        error = error * t0 + ((fma(v, float3(t0), -q) + ((q - (w - b)) + (c[i] - b))) + load(a_lo[i]));
        v = w;
    }
    for (int k = 0; k < NG - 1; ++k)
        for (int i = NG - 2; i >= k; --i) c[i] = fma(float3(t0), c[i + 1], c[i]);
    c[0] = difference(v, error, x.hi, x.lo).hi;
}

// Value and derivative at z of an edge's polynomial, of degree NG-1.
inline void horner(thread const float3 *c, float2 z, thread float3 &pr, thread float3 &pi, thread float3 &dr,
                   thread float3 &di)
{
    pr = c[NG - 1];
    pi = dr = di = 0;
    for (int i = NG - 2; i >= 0; --i) {
        const float3 s = dr * z.x - di * z.y + pr, v = pr * z.x - pi * z.y + c[i];
        di = dr * z.y + di * z.x + pi;
        dr = s;
        pi = pr * z.y + pi * z.x;
        pr = v;
    }
}

// The root z of R^2 with Im z > 0. A step solves the linear part of the edge
// exactly,
//   dz = -F/(G+S),  S^2 = G^2 - A F,  F = r.r,  G = r.r',  A = r'.r',
// so its error is the curvature times dz^2 however close the two conjugate
// roots are. False if the last step is not small. Then z is the first step's,
// the root of the edge's tangent, which tells whether the edge is close.
inline bool distance_root(thread const float3 *c, thread float2 &z)
{
    float2 step = 0, first = 0;
    z = 0;
    for (int it = 0; it < 5; ++it) {
        float3 pr, pi, dr, di;
        horner(c, z, pr, pi, dr, di);
        const float2 f(dot(pr, pr) - dot(pi, pi), 2 * dot(pr, pi)), g(dot(pr, dr) - dot(pi, di), dot(pr, di) + dot(pi, dr)),
            a(dot(dr, dr) - dot(di, di), 2 * dot(dr, di));
        float2 s = csqrt(cmul(g, g) - cmul(a, f));
        if (s.y < 0) s = -s;
        step = -cdiv(f, g + s);
        z = upper(z + step);
        if (it == 0) first = z;
    }
    const bool found = length(step) <= 1e-3f * z.y + 1e-6f;
    if (!found) z = first;
    return found;
}

// The root t0 + z of an edge, whose powers c are about t0, and its level: 4 inside the ellipse, which takes the
// singularity swap, and 0 outside, which takes the plain Gauss rule, at order 4 0 to 3. failed: the edge needs a root that was not found.
struct Root {
    float t0;
    float2 z;
    int level;
    bool failed;
};
inline Root edge_root(device const Patch &p, constant Tables &t, int e, Point x, thread float3 *c);
#if ORDER == 8
inline Root edge_root(device const Patch &p, constant Tables &t, int e, Point x, thread float3 *c)
{
    Root root;
    root.t0 = nearest(p, e, x);
    recenter(p, e, x, root.t0, c);
    const bool found = distance_root(c, root.z);
    const float b = root.z.y, whole = root.t0 + root.z.x;
    const bool outside = whole * whole * t.ellipse[0] + b * b * t.ellipse[1] >= 1;
    root.level = found && !outside ? 4 : 0;
    root.failed = !found && !outside;
    return root;
}
#endif

#if SEPARATE
// Step 5, a thread an edge of a target near a patch: roots(3,3,m), t0 and z where the level is 4, else 0, and levels(3,m).
kernel void NAME(roots_ssq, ORDER)(device const Patch *patches [[buffer(0)]], device const packed_float3 *x [[buffer(1)]],
                       device const packed_float3 *x_lo [[buffer(2)]], device const int2 *pairs [[buffer(3)]],
                       device const int *group [[buffer(4)]], constant Tables &tables [[buffer(5)]],
                       device packed_float3 *roots [[buffer(6)]], device int *levels [[buffer(7)]],
                       uint q [[thread_position_in_grid]])
{
    const int id = q / 3, e = q % 3;
    if (group[id] < 3) return;
    device const Patch &p = patches[pairs[id].x];
    float3 c[NG];
    const Root root = edge_root(p, tables, e, to_local(p, x[id], x_lo[id]), c);
    roots[q] = root.level == 4 ? float3(root.t0, root.z) : 0;
    levels[q] = root.level;
}
#endif
