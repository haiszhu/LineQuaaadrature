// Order 4 on Metal: the angle of an edge at levels 0 to 3, on the level's nodes. After angle_vr8.metal, which has the rest.
inline float plain_angle(device const Patch &p, constant Tables &t, int e, Point x, int level, thread const float3 *,
                         thread const float *)
{
    float3 c[NG], d;
    float omega = 0;
    shift_edge(p, e, x, c);
    for (int i = first_node(level); i < first_node(level + 1); ++i) {
        const float3 r = edge_at(c, t.panel[i][0], d);
        const float distance = length(r);
        omega -= (d.y * r.x - d.x * r.y) * (t.panel[i][1] / distance) * above(r, distance);
    }
    return omega;
}
