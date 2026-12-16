#include <metal_stdlib>
using namespace metal;

// Board coordinates, in units of one file. A single template covers boxes
// and wedges. Vertices are generated from the footprint and endpoint heights.
struct Camera {
    float4 right, up, axis, light;
};
struct Instance {
    float4 origin, shape, style;
};
struct Vertex {
    float4 position [[position]];
    float3 world;
    float2 uv;
    float3 normal;
    float2 flags [[flat]];
};
float4 sun(float3 p, float3 light) {
    return float4((p.xy - p.z * light.xy / light.z) / 14., .5 - p.z / 48., 1.);
}
vertex Vertex project(uint id [[vertex_id]], constant Camera &c [[buffer(0)]],
                      constant Instance &o [[buffer(1)]], constant uint &shadow [[buffer(2)]]) {
    uint n = uint(o.style.x), cap = 3 * (n - 2);
    bool side = id >= cap * 2, top = id < cap;
    uint k = id % cap, i = k % 3 == 0 ? 0 : k / 3 + k % 3;
    uint edge = 0;
    if (side) {
        k = id - 2 * cap;
        edge = k / 6;
        constexpr uint indices[] = {0, 1, 2, 0, 2, 3};
        uint v = indices[k % 6];
        top = v >= 2;
        i = (edge + uint(v == 1 || v == 2)) % n;
    }
    constexpr float2 box[] = {{-.5, -.5}, {.5, -.5}, {.5, .5}, {-.5, .5}};
    constexpr float2 piece[] = {{-.5, -.5}, {.5, -.5}, {.37, .32}, {0, .5}, {-.37, .32}};
    float2 xy = n == 4 ? box[i] : piece[i];
    float2x2 rot = float2x2(float2(cos(o.origin.w), sin(o.origin.w)),
                            float2(-sin(o.origin.w), cos(o.origin.w)));
    float z = top ? mix(o.shape.z, o.shape.w, xy.y + .5) : 0;
    float3 p = o.origin.xyz + float3(rot * (xy * o.shape.xy), z);
    float d = c.axis.w - dot(c.axis.xyz, p);
    bool ortho = c.light.w > 0;
    Vertex v;
    v.position = shadow ? sun(p, c.light.xyz)
                        : float4(dot(p, c.right.xyz) * c.right.w, dot(p, c.up.xyz) * c.up.w,
                                 ortho ? d / 256. : d - .1, ortho ? 1. : d);
    v.world = p;
    v.flags = float2(o.style.y, (top && !side ? 1. : -1.) * o.style.z);
    v.uv = (float2(.5, .5) + xy * float2(1, -1)) * o.style.w;
    v.normal = normalize(float3(rot * float2(0, (o.shape.z - o.shape.w) / o.shape.y), 1));
    if (side) {
        uint j = (edge + 1) % n;
        float2 delta = ((n == 4 ? box[j] - box[edge] : piece[j] - piece[edge])) * o.shape.xy;
        v.normal = float3(rot * normalize(float2(delta.y, -delta.x)), 0);
        v.uv = float2(.5 + .4 * (xy.x + xy.y), .998 - .002 * z / o.shape.z);
    } else if (!top)
        v.normal = float3(0, 0, -1);
    return v;
}
struct Output {
    float4 color [[color(0)]];
    float2 info [[color(1)]];
};
fragment Output shade(Vertex v [[stage_in]], texture2d<float> tex [[texture(0)]],
                      depth2d<float> depth [[texture(1)]], constant Camera &c [[buffer(0)]]) {
    constexpr sampler linearSampler(address::repeat, filter::linear, mip_filter::linear,
                                    max_anisotropy(4));
    float3 rgb = tex.sample(linearSampler, v.uv).rgb;
    if (v.flags.x < .5) {
        constexpr sampler cmp(address::clamp_to_edge, filter::linear, compare_func::less_equal);
        float3 l = normalize(c.light.xyz);
        float3 q = sun(v.world, l).xyz;
        float2 uv = .5 + q.xy * float2(.5, -.5);
        float illum = 0;
        for (int i = -1; i <= 1; i++)
            for (int j = -1; j <= 1; j++)
                illum += depth.sample_compare(cmp, uv + float2(i, j) / 1536., q.z - .00036);
        float3 eye = c.light.w > 0 ? c.axis.xyz : normalize(c.axis.xyz * c.axis.w - v.world);
        float spec = pow(saturate(dot(v.normal, normalize(l + eye))), 36.);
        float diffuse = saturate(dot(l, v.normal));
        rgb = rgb * sqrt(.38 + .78 * diffuse * illum / 9.) + .065 * spec * illum / 9.;
    }
    return {float4(rgb, 1), float2(v.flags.y, c.axis.w - dot(v.world, c.axis.xyz))};
}
