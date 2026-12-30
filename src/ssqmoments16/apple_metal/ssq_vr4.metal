// Order 4 on Metal: the weights of an edge at level 4, w1(4,3,m) for the four nodes of the fit. 1/R takes the singularity swap at
// the NG nodes, and the numerator is a cubic through its values at the four. For LINE also line(3,4,3,m) of r x tau/R^3, tau the
// edge's slope, and for Stokes, but for its SLP, line(8,3,m), the weights of 1/R at the NG nodes. After ssq_vr8.metal.
kernel void weights4(device const Patch *patches [[buffer(0)]], device const packed_float3 *x [[buffer(1)]],
                     device const packed_float3 *x_lo [[buffer(2)]], device const int2 *pairs [[buffer(3)]],
                     device const int *group [[buffer(4)]], constant Tables &tables [[buffer(5)]],
                     device const packed_float3 *roots [[buffer(6)]], device const int *levels [[buffer(7)]],
                     device packed_float4 *w1 [[buffer(8)]], device float *line [[buffer(9)]],
                     uint q [[thread_position_in_grid]])
{
    const int id = q / 3, e = q % 3;
    if (group[id] < 3 || levels[q] != 4) return;
    device const Patch &p = patches[pairs[id].x];
    const float3 root = roots[q];
    float3 r[NG];
    float r2[NG], lambda[NG], tau[NG], d2[NG], h[NG], one[NG];     // one: the weights of 1/R at the nodes
    float4 w = 0;
    const Point t = to_local(p, x[id], x_lo[id]);
    edge_nodes(p, e, t, r, r2);
    swap_moments(tables, root.x, root.yz, r2, lambda, tau, d2, h);
    for (int i = 0; i < NG; ++i) { one[i] = lambda[i] / sqrt(h[i]); w += one[i] * load4(tables.cubic[80 + i]); }
    w1[q] = w;
    if (EQUATION == STOKES && LAYER != SLP) for (int i = 0; i < NG; ++i) line[NG * q + i] = one[i];
    if (!LINE) return;
    float3 c[NG], l[NG], w3[4] = {0, 0, 0, 0};
    for (int i = 0; i < NG; ++i) r[i] = cross(r[i], load(p.dy[NG * e + i]));
    recenter(p, e, t, root.x, c);
    swap_line(tables, root.x, root.yz, c, r, r2, lambda, tau, d2, h, one, l);
    for (int i = 0; i < NG; ++i) for (int k = 0; k < 4; ++k) w3[k] += tables.cubic[80 + i][k] * l[i];
    for (int k = 0; k < 12; ++k) line[12 * q + k] = w3[k / 3][k % 3];
}
