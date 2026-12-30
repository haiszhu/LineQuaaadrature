// Order 4 on Metal: the level of each edge and its root, as linepot4_build_ssq_weights_r64 has them. After roots_vr8.metal.

// The level: the coarsest of 1 to 4 panels whose ellipses the root a+ib is outside of, 0 to 3, or 4 for the singularity swap. The
// root is seen from the panel next to it. An ellipse is wider by the edge's bend, and for integrals with 1/R^3 and 1/R^5, depth 1 and 2.
inline int edge_level(float a, float b2, float bend)
{
    const float depth = EQUATION != STOKES ? LAYER == DLPN : LAYER == SLP ? 0 : LAYER == DLPN ? 2 : 1;
    for (int n = 1; n <= 4; ++n) {
        const float local = n * (abs(a) + 1) - 2 * min(floor((abs(a) + 1) * (0.5f * n)), n - 1.f) - 1;
        const float rho = exp((depth > 0 ? 9 + depth : 7.6f) / 8 + n * bend), c = 2 / (rho + 1 / rho), s = 2 * n / (rho - 1 / rho);
        if (local * local * c * c + b2 * s * s >= 1) return n - 1;
    }
    return 4;
}

// The level is that of the root of the edge's linear part, and inside the ellipses that of the root itself. A root that is not
// found leaves the finest level.
inline Root edge_root(device const Patch &p, constant Tables &t, int e, Point x, thread float3 *c)
{
    float3 l[NG];                                   // the edge's powers of t, then its Legendre coefficients up to degree 3
    for (int k = 0; k < NG; ++k) l[k] = load(p.edge[e][k]);
    l[0] += l[2] / 3 + l[4] / 5 + l[6] / 7;
    l[1] += 0.6f * l[3] + (3 / 7.f) * l[5] + l[7] / 3;
    l[2] = (2 / 3.f) * l[2] + (4 / 7.f) * l[4] + (10 / 21.f) * l[6];
    l[3] = 0.4f * l[3] + (4 / 9.f) * l[5] + (14 / 33.f) * l[7];
    const float3 offset = x.hi - l[0];
    const float size2 = dot(l[1], l[1]), a = dot(offset, l[1]) / size2, bend = sqrt((dot(l[2], l[2]) + dot(l[3], l[3])) / size2);
    const float3 off = offset - a * l[1];
    Root root = {0, 0, edge_level(a, dot(off, off) / size2, bend), false};
    if (root.level < 4) return root;
    root.t0 = nearest(p, e, x);
    recenter(p, e, x, root.t0, c);
    root.level = distance_root(c, root.z) ? edge_level(root.t0 + root.z.x, root.z.y * root.z.y, 0) : 3;
    return root;
}

// The nodes of levels 0 to 3 in panel: 8 on each of the level's panels.
inline int first_node(int level) { return 4 * level * (level + 1); }

// An edge less the target in powers of t, and at t with its slope.
inline void shift_edge(device const Patch &p, int e, Point x, thread float3 *c)
{
    for (int k = 0; k < NG; ++k) c[k] = load(p.edge[e][k]);
    c[0] = (c[0] - x.hi) + (load(p.edge_lo[e][0]) - x.lo);
}
inline float3 edge_at(thread const float3 *c, float t, thread float3 &slope)
{
    float3 v = c[NG - 1];
    slope = 0;
    for (int i = NG - 2; i >= 0; --i) { slope = slope * t + v; v = v * t + c[i]; }
    return v;
}
