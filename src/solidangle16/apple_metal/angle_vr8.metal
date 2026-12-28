// Order 8 on Metal: the solid angle of a patch from its three edges.

// The argument of a, as quarter turns and the rest: a sum of these has the
// error of its small parts only.
inline float whole_angle(float2 a, float sign, thread int &quarters)
{
    int n = 0;
    if (abs(a.y) > abs(a.x)) { n = a.y > 0 ? 1 : -1; a = a.y > 0 ? float2(a.y, -a.x) : float2(-a.y, a.x); }
    else if (a.x < 0) { n = a.y < 0 ? -2 : 2; a = -a; }
    quarters += sign < 0 ? -n : n;
    return sign * atan(a.y / a.x);
}

// The angle: with the target's gauge along e3 the edge is gamma = X+iY at
// height Z, and adds
//   -int Im(gamma'/gamma) (1+Z/R) dt.
// The first part is the change of arg gamma, exact from the ends. The second
// has the poles w and conj(w) of the projected root gamma(w) = 0. With H =
// R^2/|t-z|^2, G = Z/sqrt(H) and c = G(w) it gives
//   -sum lambda (G Im(gamma'/gamma) - Im(c/(t-w))) - Im(c J),
//   J = int dt/((t-w)|t-z|),
// where c J is the change of log((P+c|t-z|)/(t-w)), P = (w-a)(t-a)+b^2 and
// z = a+ib. t and the roots here are less t0.
//
// Next to w both terms of a node are large. With gamma = (t-w) Q they are
//   G Im(Q'/Q) + Im((G-G(w))/(t-w)),
// and the divided differences of the polynomials Z and H have no difference of
// close numbers. Nor has H itself, the quotient of R^2 by (t-z)(t-conj(z)).
inline bool swapped_angle(thread const float3 *c, float2 z, float t0, thread const float *t, float2 first, float2 last,
                          thread const float *lambda, thread const float *h, thread const float *slope,
                          thread const float3 *r, thread float &omega, thread int &quarters)
{
    const float a = z.x, b = z.y;
    const float2 along = last - first;
    float2 w(a, first.y * along.x - first.x * along.y > 0 ? -b : b), step = 0;
    float3 pr, pi, dr, di;
    // On the side of the chord on which the target lies, w starts at z or conj(z).
    for (int it = 0; it < 5; ++it) {
        horner(c, w, pr, pi, dr, di);
        step = -cdiv(float2(pr.x - pi.y, pi.x + pr.y), float2(dr.x - di.y, di.x + dr.y));
        w += step;
    }
    // Right above a straight edge both sides give the same angle.
    if (abs(w.y) < 1e-12f) w.y = w.y < 0 ? -1e-12f : 1e-12f;

    float quotient[15];
    float2 hw = 0, zw = c[7].z;
    quotient[13] = quotient[14] = 0;
    for (int k = 12; k >= 0; --k) {
        float f = 0;
        for (int i = max(k - 5, 0); i <= min(k + 2, 7); ++i) f += dot(c[i], c[k + 2 - i]);
        quotient[k] = f + 2 * a * quotient[k + 1] - (a * a + b * b) * quotient[k + 2];
        hw = cmul(hw, w) + float2(quotient[k], 0);
    }
    for (int k = 6; k >= 0; --k) zw = cmul(zw, w) + float2(c[k].z, 0);
    const float2 root = csqrt(hw), cz = cdiv(zw, root);

    float sum = 0;
    for (int i = 0; i < 8; ++i) {
        const float2 delta(t[i] - w.x, -w.y);
        const float s = sqrt(h[i]), g = r[i].z / s, d2 = dot(delta, delta);
        if (d2 > 0.1f) {
            sum -= lambda[i] * (slope[i] * g - cmul(cz, conj(delta)).y / d2);
            continue;
        }
        float2 q = 0, value = 0, dq = 0, dz = 0, p = c[7].z, dh = 0, v = quotient[12];
        for (int k = 6; k >= 0; --k) {
            q = cmul(q, w) + c[k + 1].xy;
            dq = dq * t[i] + value;
            value = value * t[i] + q;
            dz = dz * t[i] + p;
            p = cmul(p, w) + float2(c[k].z, 0);
        }
        for (int k = 11; k >= 0; --k) {
            dh = dh * t[i] + v;
            v = cmul(v, w) + float2(quotient[k], 0);
        }
        dz = (dz - cdiv(cmul(zw, dh), cmul(root, root + float2(s, 0)))) / s;
        sum -= lambda[i] * (g * cdiv(dq, value).y + dz.y);
    }

    const float s = cz.x < 0 ? -1 : 1;
    const float2 d(w.x - a, w.y);
    const float u1 = (1 + t0) + a, u2 = (1 - t0) - a, r1 = length(float2(u1, b)), r2 = length(float2(u2, b));
    const float2 p1 = -u1 * d + float2(b * b, 0) + (s * r1) * cz, p2 = u2 * d + float2(b * b, 0) + (s * r2) * cz;
    float2 turn = cmul(cmul(p1, conj(p2)), cmul(float2((t0 - 1) + w.x, w.y), float2((t0 + 1) + w.x, -w.y)));
    float theta = whole_angle(turn, s, quarters);
    turn = cmul(last, conj(first));
    theta += whole_angle(turn, 1, quarters);
    if (turn.x < 0 && (turn.y < 0) != (w.y < 0)) quarters += w.y < 0 ? -4 : 4;
    // The angle jumps by 4 pi right under an edge, where the face beyond a right
    // angle has its targets. They take the outer side whatever the rounding.
    if (turn.x < 0 && s > 0 && w.y > 0 && w.y < 1e-5f * b) quarters -= 8;
    omega += sum - theta;
    return length(step) <= 1e-3f * abs(w.y) + 1e-6f;
}

// An edge's part of the angle, omega less quarters times pi/2. lambda, tau and h are the swap's, for level 4. false if the
// root of the projected edge was not found.
inline bool edge_angle(device const Patch &p, constant Tables &t, int e, Point x, int level, float t0, float2 z,
                       thread const float3 *c, thread const float3 *r, thread const float *r2, thread const float *lambda,
                       thread const float *tau, thread const float *h, thread float &omega, thread int &quarters)
{
    float slope[8];
    for (int i = 0; i < 8; ++i) {
        device const float *d = p.dy[8 * e + i];
        slope[i] = d[1] * r[i].x - d[0] * r[i].y;
    }
    omega = 0;
    quarters = 0;
    if (level == 0) {
        for (int i = 0; i < 8; ++i) {
            // (1+Z/R)/|gamma|^2, for Z < 0 without the difference.
            const float height = r[i].z, distance = sqrt(r2[i]), w = t.w[i] / distance;
            omega -= slope[i] * w * (height < 0 ? 1 / (distance - height)
                                                : (distance + height) / dot(r[i].xy, r[i].xy));
        }
        return true;
    }
    for (int i = 0; i < 8; ++i) slope[i] /= dot(r[i].xy, r[i].xy);
    const int from = (e + 2) % 3;
    const float3 first = (load(p.corner[from]) - x.hi) + (load(p.corner_lo[from]) - x.lo),
                 last = (load(p.corner[e]) - x.hi) + (load(p.corner_lo[e]) - x.lo);
    return swapped_angle(c, z, t0, tau, first.xy, last.xy, lambda, h, slope, r, omega, quarters);
}

#if SEPARATE
// Step 6: omega(m). A target on the patch, group 4, has the mean of the two sides. One that is on another piece of a cut patch,
// self but not in group 4, has it only where the angle came out on the far side.
kernel void angles8(device const Patch *patches [[buffer(0)]], device const packed_float3 *x [[buffer(1)]],
                    device const packed_float3 *x_lo [[buffer(2)]], device const int2 *pairs [[buffer(3)]],
                    device const int *group [[buffer(4)]], constant Tables &tables [[buffer(5)]],
                    device const int *self [[buffer(6)]], device const packed_float3 *roots [[buffer(7)]],
                    device const int *levels [[buffer(8)]], device float *angle [[buffer(9)]],
                    uint id [[thread_position_in_grid]])
{
    if (group[id] < 3) return;
    device const Patch &p = patches[pairs[id].x];
    const Point t = to_local(p, x[id], x_lo[id]);
    float sum = 0;
    int turns = group[id] == 4 ? -4 : 0;
    for (int e = 0; e < 3; ++e) {
        const int level = levels[3 * id + e];
        const float3 root = roots[3 * id + e];
        float3 r[8], c[8];
        float r2[8], lambda[8], tau[8], d2[8], h[8], omega;
        int quarters;
        edge_nodes(p, e, t, r, r2);
        if (level == 4) {
            recenter(p, e, t, root.x, c);
            swap_moments(tables, root.x, root.yz, r2, lambda, tau, d2, h);
        }
        edge_angle(p, tables, e, t, level, root.x, root.yz, c, r, r2, lambda, tau, h, omega, quarters);
        sum += omega;
        turns += quarters;
    }
    sum -= turns * M_PI_2_F;
    angle[id] = self[id] && group[id] != 4 && sum < -M_PI_F ? sum + 2 * M_PI_F : sum;
}
#endif
