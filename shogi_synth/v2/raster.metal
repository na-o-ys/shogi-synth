#include <metal_stdlib>
using namespace metal;

// Board coordinates, in units of one file. A single template covers boxes
// and wedges. Vertices are generated from the footprint and endpoint heights.
struct Camera {
    float4 right, up, axis, light;
};
struct Instance {
    float4 origin, shape, style, surface; // normal.xy, gloss (-1 = legacy), mesh width
};
struct Vertex {
    float4 position [[position]];
    float3 world;
    float2 uv [[sample_perspective]];
    float3 normal;
    float3 flags [[flat]];
};
// Project from the window centre onto the z=0 plane. Reversed height
// encoded as z/w lets the filter reconstruct the shadow caster height.
float4 sun(float3 p, float3 light) {
    float w = 1. - p.z / light.z;
    return float4((p.xy - p.z * light.xy / light.z) / 14., .5 * w - p.z / 48., w);
}

// Estimate the penumbra from the gap between the surface and its blockers.
// Distances in this function are measured in board squares.
float visibility(depth2d<float> depth, float3 p, float3 light) {
    constexpr sampler nearest(address::clamp_to_edge, filter::nearest);
    constexpr sampler cmp(address::clamp_to_edge, filter::linear, compare_func::less_equal);
    float4 clip = sun(p, light);
    float3 q = clip.xyz / clip.w;
    float2 uv = .5 + q.xy * float2(.5, -.5);
    if (any(abs(q.xy) >= 1.))
        return 1.;
    float gap = 0.;
    for (int i = -1; i <= 1; ++i)
        for (int j = -1; j <= 1; ++j) {
            float z = depth.sample(nearest, uv + float2(i, j) * (.30 / 28.));
            gap = max(gap, 48. * (q.z - z));
        }
    float radius = clamp(3.5 * gap / light.z, .018, .55);
    float sum = 0.;
    // A sunflower disk avoids repeated horizontal and vertical shadow edges.
    float2 ray = float2(1., 0.);
    for (int i = 0; i < 25; ++i) {
        float2 offset = ray * sqrt((i + .5) / 25.) * (radius / 28.);
        sum += depth.sample_compare(cmp, uv + offset, q.z - .00035);
        ray = -.73736888 * ray + .67549029 * float2(-ray.y, ray.x);
    }
    return sum / 25.;
}
// Rotate +Z to the supporting normal without introducing additional yaw.
float3 tilt(float3 p, float2 n) {
    float z = sqrt(max(0., 1. - dot(n, n)));
    float k = dot(n, p.xy);
    return float3(p.xy + n * (p.z - k / (1. + z)), z * p.z - k);
}

void prismVertex(uint id, constant Instance &o, thread Vertex &v) {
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
    float3 local = float3(rot * (xy * o.shape.xy), z);
    v.flags = float3(o.style.y, (top && !side ? 1. : -1.) * o.style.z, o.surface.z);
    v.uv = (float2(.5, .5) + xy * float2(1, -1)) * o.style.w;
    v.normal = normalize(float3(rot * float2(0, (o.shape.z - o.shape.w) / o.shape.y), 1));
    if (side) {
        uint j = (edge + 1) % n;
        float2 delta = ((n == 4 ? box[j] - box[edge] : piece[j] - piece[edge])) * o.shape.xy;
        v.normal = float3(rot * normalize(float2(delta.y, -delta.x)), 0);
        v.uv = float2(.5 + .4 * (xy.x + xy.y), .998 - .002 * z / o.shape.z);
    } else if (!top)
        v.normal = float3(0, 0, -1);
    if (any(o.surface.xy != 0.)) {
        local = tilt(local, o.surface.xy);
        v.normal = tilt(v.normal, o.surface.xy);
    }
    v.world = o.origin.xyz + local;
}

// The last four strips are the exposed thin edges, excluded from the top mask.
void paperVertex(uint id, constant Instance &o, device const float *sheet, thread Vertex &v) {
    constexpr uint2 quad[] = {{0,0}, {1,0}, {1,1}, {0,0}, {1,1}, {0,1}};
    uint n = uint(o.surface.w) - 1, cell = id / 6;
    uint2 corner = quad[id % 6];
    bool back = cell >= n * n && cell < 2 * n * n;
    if (cell >= n * n)
        cell -= n * n;
    bool edge = cell >= n * n;
    uint2 ij = uint2(cell % n, cell / n) + corner;
    if (edge) {
        uint side = cell / n - n;
        uint t = cell % n + corner.x;
        ij = side < 2 ? uint2(t, n * side) : uint2(n * (side - 2), t);
        constexpr float3 normals[] = {{0,-1,0}, {0,1,0}, {-1,0,0}, {1,0,0}};
        v.normal = normals[side];
    }
    device const float *q = sheet + 5 * (ij.y * (n + 1) + ij.x);
    v.world = float3(q[0], q[1], q[2]);
    if (edge)
        v.world.z -= o.shape.z * (1 - corner.y);
    else
        v.normal = normalize(float3(q[3], q[4], 1));
    v.uv = .5 + v.world.xy / o.shape.xy * float2(1, -1);
    if (back) {
        v.world.z -= o.shape.z;
        v.normal = -v.normal;
        v.uv = float2(.01, .01); // unprinted reverse of the sheet
    }
    v.flags = float3(0, edge || back ? -o.style.z : o.style.z, o.surface.z);
}

void meshVertex(uint id, constant Instance &o, device const float *vertices, thread Vertex &v) {
    device const float *q = vertices + 8 * id;
    float2x2 rot = float2x2(float2(cos(o.origin.w), sin(o.origin.w)),
                            float2(-sin(o.origin.w), cos(o.origin.w)));
    v.world = o.origin.xyz + o.shape.x * float3(rot * float2(q[0], q[1]), q[2]);
    v.normal = float3(rot * float2(q[3], q[4]), q[5]);
    v.uv = float2(q[6], q[7]); // Packed UVs already use the texture's top-left origin.
    v.flags = float3(-1, -o.style.z, o.surface.z);
}

vertex Vertex project(uint id [[vertex_id]], constant Camera &c [[buffer(0)]],
                      constant Instance &o [[buffer(1)]], constant uint &shadow [[buffer(2)]],
                      device const float *vertices [[buffer(3)]]) {
    Vertex v;
    if (o.surface.w > 0.)
        paperVertex(id, o, vertices, v);
    else if (o.surface.w < 0.)
        meshVertex(id, o, vertices, v);
    else
        prismVertex(id, o, v);
    float3 p = v.world;
    float d = c.axis.w - dot(c.axis.xyz, p);
    bool ortho = c.light.w > 0;
    v.position = shadow ? sun(p, c.light.xyz)
                        : float4(dot(p, c.right.xyz) * c.right.w, dot(p, c.up.xyz) * c.up.w,
                                 ortho ? d / 256. : d - .1, ortho ? 1. : d);
    if (shadow == 2)
        v.position = float4(p.xy / 14., .5 - p.z / 48., 1.);
    return v;
}
// Sample the horizon around a point in an overhead height map. Nearby
// taller objects block both the ambient sky and the glossy reflection.
float ambientOcclusion(depth2d<float> heights, float3 p) {
    constexpr sampler point(address::clamp_to_edge, filter::nearest);
    float2 uv = .5 + p.xy * float2(1., -1.) / 28.;
    if (any(abs(uv - .5) > .48))
        return 0.;
    float occ = 0.;
    constexpr float2 dirs[] = {{1, 0},  {.707, .707},   {0, 1},  {-.707, .707},
                               {-1, 0}, {-.707, -.707}, {0, -1}, {.707, -.707}};
    for (int i = 0; i < 8; ++i) {
        float horizon = 0.;
        for (int j = 0; j < 5; ++j) {
            float r = .06 + .06 * j * j;
            float h = 48. * (.5 - heights.sample(point, uv + dirs[i] * r / 28.)) - p.z;
            horizon += smoothstep(.20, 1.8, h / r) * .29;
        }
        occ += saturate(horizon);
    }
    return occ / 8.;
}
fragment float2 labels(Vertex v [[stage_in]], constant Camera &c [[buffer(0)]]) {
    return float2(v.flags.y, c.axis.w - dot(v.world, c.axis.xyz));
}

// Sample the mipmapped glyphs and grid at each covered subpixel as well
// as resolving geometry coverage at the board and piece silhouettes.
fragment float4 shade(Vertex v [[stage_in]], texture2d<float> tex [[texture(0)]],
                      depth2d<float> depth [[texture(1)]], depth2d<float> heights [[texture(2)]],
                      constant Camera &c [[buffer(0)]], constant float &reflection [[buffer(1)]]) {
    constexpr sampler linearSampler(address::repeat, filter::linear, mip_filter::linear,
                                    max_anisotropy(4));
    float3 rgb = tex.sample(linearSampler, v.uv, bias(-.5)).rgb;
    if (v.flags.x < 0.)
        v.normal = normalize(v.normal);
    if (v.flags.x < .5) {
        float3 delta = c.light.xyz - v.world;
        float3 l = normalize(delta);
        float3 eye = c.light.w > 0 ? c.axis.xyz : normalize(c.axis.xyz * c.axis.w - v.world);
        float ndl = saturate(dot(l, v.normal));
        float ndv = saturate(dot(eye, v.normal));
        float vis = visibility(depth, v.world, c.light.xyz);
        // Approximate Cycles' square area light (energy 1250, side 7),
        // environment reflection and rough dielectric highlight in linear RGB.
        float direct = (1250. / (M_PI_F * M_PI_F)) * saturate(dot(l, normalize(c.light.xyz))) /
                       (dot(delta, delta) + 12.);
        float fresnel = .04 + .35 * pow(1. - ndv, 5.);
        float spec = pow(saturate(dot(v.normal, normalize(l + eye))), 24.);
        float strength = reflection;
        if (v.flags.z >= 0.) {
            float polish = v.flags.z;
            fresnel *= mix(.12, .8, polish);
            spec = pow(saturate(dot(v.normal, normalize(l + eye))), mix(10., 68., polish));
            // Limit window glare on ink, including at low grazing angles.
            strength = min(reflection * mix(.14, 1.18, polish), 1.5) * max(ndv, .35);
        }
        float3 albedo = pow((rgb + .055) / 1.055, float3(2.4));
        float occ = v.normal.z > .5 ? ambientOcclusion(heights, v.world) : .15;
        float sky = 1. - .86 * occ;
        float gloss = sky * mix(.32, 1., vis);
        float3 linear = albedo * (.40 * sky + direct * ndl * vis) + .43 * fresnel * gloss +
                        strength * direct * vis * spec * .105 / max(ndv, .35);
        rgb = 1.055 * pow(linear, float3(1. / 2.4)) - .055;
    }
    return float4(rgb, 1);
}

// Stateless pixel hash: changing batch order or worker count has no effect.
uint mixBits(uint x) {
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    x *= 0x846ca68bu;
    return x ^ (x >> 16);
}

kernel void sensorNoise(texture2d<float, access::read> src [[texture(0)]],
                        texture2d<float, access::write> dst [[texture(1)]],
                        constant float &sigma [[buffer(0)]], constant uint &seed [[buffer(1)]],
                        uint2 p [[thread_position_in_grid]]) {
    if (p.x >= src.get_width() || p.y >= src.get_height())
        return;
    uint key = mixBits(seed) ^ (p.y * src.get_width() + p.x);
    // Two Box-Muller pairs, shared luminance noise plus weaker color noise.
    uint2 h = uint2(mixBits(key), mixBits(key + 0x9e3779b9u));
    float2 radius = sqrt(-2. * log((float2(h >> 16) + .5) / 65536.));
    float2 angle = float2(h & 65535u) * (2. * M_PI_F / 65536.);
    float2 a = radius * cos(angle), b = radius * sin(angle);
    float3 n = .9 * a.x + sqrt(.19) * float3(a.y, b.x, b.y);
    float3 rgb = src.read(p).rgb;
    // Approximate signal-dependent shot noise and a constant read floor.
    // sigma is the pre-JPEG standard deviation at sRGB 0.5, in 8-bit levels.
    float3 signal = pow((rgb + .055) / 1.055, float3(2.4));
    float3 gain = sqrt((signal + .012) / .226) * pow(.555 / (rgb + .055), float3(1.4));
    dst.write(float4(rgb + n * min(gain, 2.) * (sigma / 255.), 1.), p);
}

// Signed radius in output pixels. Uncovered background is at infinity.
float coc(float z, float focus, float scale) { return .5 * scale * (z > 0 ? 1. - focus / z : 1.); }

kernel void defocus(texture2d<float, access::sample> src [[texture(0)]],
                    texture2d<float, access::write> dst [[texture(1)]],
                    texture2d<float, access::sample> info [[texture(2)]],
                    constant float &focus [[buffer(0)]], constant float &scale [[buffer(1)]],
                    uint2 p [[thread_position_in_grid]]) {
    if (p.x >= src.get_width() || p.y >= src.get_height())
        return;
    constexpr sampler point(coord::pixel, address::clamp_to_edge, filter::nearest);
    constexpr sampler linear(coord::pixel, address::clamp_to_edge, filter::linear);
    float2 center = float2(p) + .5;
    float signedRadius = coc(info.read(p).y, focus, scale);
    float r = abs(signedRadius);
    if (r < .04) {
        dst.write(src.read(p), p);
        return;
    }
    // Work in approximate linear light. A disk has per-axis variance r²/4.
    // Match this with a compact kernel to avoid overblurring subpixel CoCs.
    float3 sum = 0.;
    float weights = 0.;
    if (r <= 1.5) {
        float w = r * r * .125;
        for (int i = -1; i <= 1; i++)
            for (int j = -1; j <= 1; j++) {
                float2 uv = center + float2(i, j);
                float weight = (i == 0 ? 1. - 2. * w : w) * (j == 0 ? 1. - 2. * w : w);
                float other = coc(info.sample(point, uv).y, focus, scale);
                if (signedRadius > 0 && other < signedRadius - .5)
                    continue;
                float3 rgb = src.sample(point, uv).rgb;
                sum += weight * rgb * rgb;
                weights += weight;
            }
    } else {
        // Sample a disk, rejecting foreground intrusions behind sharp edges.
        float2 ray = float2(1., 0.);
        float3 rgb = src.read(p).rgb;
        sum = rgb * rgb;
        weights = 1.;
        int taps = r < 4. ? 24 : 64;
        for (int i = 0; i < taps; i++) {
            float2 uv = center + ray * sqrt((i + .5) / taps) * r;
            ray = -.73736888 * ray + .67549029 * float2(-ray.y, ray.x);
            float other = coc(info.sample(point, uv).y, focus, scale);
            if (signedRadius > 0 && other < signedRadius - max(.5, r * .25))
                continue;
            rgb = src.sample(linear, uv).rgb;
            sum += rgb * rgb;
            weights++;
        }
    }
    dst.write(float4(sqrt(sum / weights), 1.), p);
}
