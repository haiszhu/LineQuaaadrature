// Order 4 on Metal: the weights of an edge at levels 0 to 3, into the array of weights4. 1/R at the level's nodes, and the numerator
// a cubic through its values at the four nodes of the fit. For LINE those of r x tau/R^3 too, as weights4 has them.
kernel void uniform4(device const Patch *patches [[buffer(0)]], device const packed_float3 *x [[buffer(1)]],
                     device const packed_float3 *x_lo [[buffer(2)]], device const int2 *pairs [[buffer(3)]],
                     device const int *group [[buffer(4)]], constant Tables &tables [[buffer(5)]],
                     device const int *levels [[buffer(6)]], device packed_float4 *w1 [[buffer(7)]],
                     device float *line [[buffer(8)]], uint q [[thread_position_in_grid]])
{
    const int id = q / 3, e = q % 3, level = levels[q];
    if (group[id] < 3 || level == 4) return;
    device const Patch &p = patches[pairs[id].x];
    float3 c[NG], slope, w3[4] = {0, 0, 0, 0};
    float4 w = 0;
    shift_edge(p, e, to_local(p, x[id], x_lo[id]), c);
    for (int i = first_node(level); i < first_node(level + 1); ++i)
    {
        const float3 r = edge_at(c, tables.panel[i][0], slope);
        const float one = tables.panel[i][1] / length(r);
        w += one * load4(tables.cubic[i]);
        if (LINE) for (int k = 0; k < 4; ++k) w3[k] += one / dot(r, r) * tables.cubic[i][k] * cross(r, slope);
    }
    w1[q] = w;
    if (LINE) for (int k = 0; k < 12; ++k) line[12 * q + k] = w3[k / 3][k % 3];
}
