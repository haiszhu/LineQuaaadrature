// Order 8 on Metal: the singularity swap weights of an edge inside the ellipse. Order 4 has its own kernel in ssq_vr4.metal.

constant bool LINE = LAYER == DLPN && EQUATION != STOKES;   // whether the edges need r/R^3

// The swap 1/R = g/|t-z|: for the factor 1/|t-z| the rule lambda is exact with degree NG-1. tau are the nodes less t0,
// q = |t-z|^2 and h = R^2/q there. The weights of 1/R are lambda/sqrt(h).
inline void swap_moments(constant Tables &t, float t0, float2 z, thread const float *r2, thread float *lambda,
                         thread float *tau, thread float *q, thread float *h)
{
    const float a = z.x, b = z.y, whole = t0 + a;
    // The moments of P_k(t)/|t-z|. That d/dt (P_(k+1)-P_(k-1)) |t-z| integrates to
    // zero gives them upward in k.
    const float u1 = (1 + t0) + a, u2 = (1 - t0) - a, b2 = b * b, r1 = sqrt(u1 * u1 + b2), rr = sqrt(u2 * u2 + b2);
    const float s1 = r1 + abs(u1), s2 = rr + abs(u2), size = whole * whole + b2;
    float m[NG];
    m[0] = log(u1 < 0 ? s2 / s1 : u2 < 0 ? s1 / s2 : s1 * s2 / b2);
    m[1] = -4 * whole / (r1 + rr) + whole * m[0];
    m[2] = 0.75f * (rr + r1 + 3 * whole * m[1] - (size + 2.f / 3) * m[0]);
    for (int k = 1; k < NG - 2; ++k) {
        const float middle = (k + 1) * (k + 2) / (2 * k + 3.f) + k * (k - 1) / (2 * k - 1.f) + (2 * k + 1) * size;
        const float old = k > 1 ? (k - 1) * (k - 1) / (2 * k - 1.f) * m[k - 2] : 0;
        m[k + 2] = (2 * k + 3.f) / ((k + 2) * (k + 2)) *
                   (whole * ((2 * k + 3) * m[k + 1] + (2 * k - 1) * m[k - 1]) - middle * m[k] - old);
    }
    for (int i = 0; i < NG; ++i) {
        lambda[i] = 0;
        for (int k = 0; k < NG; ++k) lambda[i] += t.leg[i][k] * m[k];
        tau[i] = (t.t[i] - t0) + t.t_lo[i];
        q[i] = (tau[i] - a) * (tau[i] - a) + b2;
        h[i] = r2[i] / q[i];
    }
}
// The weights of r/R^3, for LINE, at order 4 those of r x tau/R^3 with tau the slope. r has it at the nodes.
inline void swap_line(constant Tables &t, float t0, float2 z, thread const float3 *c, thread const float3 *r,
                      thread const float *r2, thread const float *lambda, thread const float *tau, thread const float *q,
                      thread const float *h, thread const float *w1, thread float3 *line)
{
    const float a = z.x, b = z.y, whole = t0 + a, u1 = (1 + t0) + a, u2 = (1 - t0) - a, b2 = b * b,
                r1 = sqrt(u1 * u1 + b2), rr = sqrt(u2 * u2 + b2);
    // r/R^3: the nodal term and the remainder Im(k3 l_i(z) r(z)/H(z)^(3/2))/Im z,
    //   k3 = int (t-conj(z))/|t-z|^3 dt - sum lambda (t-conj(z))/|t-z|^2,
    // H = R^2/|t-z|^2 and l_i the Lagrange functions. The powers give r(z), as
    // small as the distance, to all digits.
    float2 k3(-4 * whole / ((r1 + rr) * r1 * rr),
              u1 < 0 || u2 < 0 ? -4 * whole / (r1 * rr * (u2 * r1 - u1 * rr)) : (u2 * r1 + u1 * rr) / (r1 * rr * b2));
    float2 l[NG], one = 0, hz = 0;
    float3 rz, iz, dr, di;
    horner(c, z, rz, iz, dr, di);
    if (ORDER == 4) {
        const float3 turn = cross(rz, dr) - cross(iz, di);
        iz = cross(rz, di) + cross(iz, dr);
        rz = turn;
    }
    for (int i = 0; i < NG; ++i) {
        k3 -= (lambda[i] / q[i]) * float2(tau[i] - a, 1);
        l[i] = (t.lambda[i] / q[i]) * float2(a - tau[i], -b);
        one += l[i];
        hz += h[i] * l[i];
    }
    k3.y *= b;
    hz = cdiv(hz, one);
    const float2 f = cdiv(k3, cmul(one, cmul(hz, csqrt(hz)))) / b;
    const float3 fr = f.x * rz - f.y * iz, fi = f.x * iz + f.y * rz;
    for (int i = 0; i < NG; ++i) line[i] = (w1[i] / r2[i]) * r[i] + l[i].x * fi + l[i].y * fr;
}

#if SEPARATE && ORDER == 8
// Step 5, where the level is 4: w1(8,3,m), and line(3,8,3,m) for LINE.
kernel void weights8(device const Patch *patches [[buffer(0)]], device const packed_float3 *x [[buffer(1)]],
                     device const packed_float3 *x_lo [[buffer(2)]], device const int2 *pairs [[buffer(3)]],
                     device const int *group [[buffer(4)]], constant Tables &tables [[buffer(5)]],
                     device const packed_float3 *roots [[buffer(6)]], device const int *levels [[buffer(7)]],
                     device float *w1 [[buffer(8)]], device packed_float3 *line [[buffer(9)]],
                     uint q [[thread_position_in_grid]])
{
    const int id = q / 3, e = q % 3;
    if (group[id] < 3 || levels[q] != 4) return;
    device const Patch &p = patches[pairs[id].x];
    const Point t = to_local(p, x[id], x_lo[id]);
    const float3 root = roots[q];
    float3 r[8], c[8], l[8];
    float r2[8], lambda[8], tau[8], d2[8], h[8], w[8];
    edge_nodes(p, e, t, r, r2);
    swap_moments(tables, root.x, root.yz, r2, lambda, tau, d2, h);
    for (int i = 0; i < 8; ++i) w1[8 * q + i] = w[i] = lambda[i] / sqrt(h[i]);
    if (!LINE) return;
    recenter(p, e, t, root.x, c);
    swap_line(tables, root.x, root.yz, c, r, r2, lambda, tau, d2, h, w, l);
    for (int i = 0; i < 8; ++i) line[8 * q + i] = l[i];
}
#endif
