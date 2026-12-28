// Order 8 on Metal: the plain Gauss weights of an edge outside the ellipse. Order 8 has no levels 1 to 3 there.

// w1 of 1/R and, for LINE, line of r/R^3.
inline void uniform_weights(constant Tables &t, thread const float3 *r, thread const float *r2, thread float *w1,
                            thread float3 *line)
{
    for (int i = 0; i < 8; ++i) {
        const float w = t.w[i] / sqrt(r2[i]);
        w1[i] = w;
        if (LINE) line[i] = (w / r2[i]) * r[i];
    }
}

#if SEPARATE
// Step 5, where the level is 0, into the arrays of weights8.
kernel void uniform8(device const Patch *patches [[buffer(0)]], device const packed_float3 *x [[buffer(1)]],
                     device const packed_float3 *x_lo [[buffer(2)]], device const int2 *pairs [[buffer(3)]],
                     device const int *group [[buffer(4)]], constant Tables &tables [[buffer(5)]],
                     device const int *levels [[buffer(6)]], device float *w1 [[buffer(7)]],
                     device packed_float3 *line [[buffer(8)]], uint q [[thread_position_in_grid]])
{
    const int id = q / 3, e = q % 3;
    if (group[id] < 3 || levels[q] != 0) return;
    device const Patch &p = patches[pairs[id].x];
    float3 r[8], l[8];
    float r2[8], w[8];
    edge_nodes(p, e, to_local(p, x[id], x_lo[id]), r, r2);
    uniform_weights(tables, r, r2, w, l);
    for (int i = 0; i < 8; ++i) w1[8 * q + i] = w[i];
    if (LINE) for (int i = 0; i < 8; ++i) line[8 * q + i] = l[i];
}
#endif
