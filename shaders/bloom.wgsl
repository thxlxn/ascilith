struct PostUniforms {
    bloom_exposure: vec4<f32>, // x = threshold, y = knee, z = bloom_gain, w = exposure
    grade_params: vec4<f32>,   // x = vignette_strength, y = saturation
    shadow_tint: vec4<f32>,    // rgb = cool_shadow_tint
    status: vec4<f32>,         // x = contrast_spike, y = tunnel_vision, z = blur_strength
    mode_flags: vec4<u32>,     // x = mode, y = flags
};

@group(0) @binding(0) var src_tex: texture_2d<f32>;
@group(0) @binding(1) var lin_sampler: sampler;
@group(0) @binding(2) var<uniform> post: PostUniforms;
@group(0) @binding(3) var bloom_tex: texture_2d<f32>;

var<private> BLUR_WEIGHTS: array<f32, 5> = array<f32, 5>(
    0.227027,
    0.1945946,
    0.1216216,
    0.054054,
    0.016216,
);

struct VsOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn vs_main(@builtin(vertex_index) idx: u32) -> VsOut {
    let x = f32(i32(idx & 1u) * 4 - 1);
    let y = f32(i32(idx & 2u) * 2 - 1);
    var out: VsOut;
    out.pos = vec4<f32>(x, y, 0.0, 1.0);
    out.uv = vec2<f32>(x * 0.5 + 0.5, 0.5 - y * 0.5);
    return out;
}

@fragment
fn fs_extract(in: VsOut) -> @location(0) vec4<f32> {
    let c = textureSample(src_tex, lin_sampler, in.uv).rgb;
    let br = max(c.r, max(c.g, c.b));
    let threshold = post.bloom_exposure.x;
    let knee = max(post.bloom_exposure.y, 0.0001);
    let soft = clamp(br - threshold + knee, 0.0, 2.0 * knee);
    let soft_contrib = (soft * soft) / (4.0 * knee + 0.0001);
    let contrib = max(soft_contrib, br - threshold) / max(br, 0.0001);
    return vec4<f32>(c * max(contrib, 0.0), 1.0);
}

@fragment
fn fs_blur_h(in: VsOut) -> @location(0) vec4<f32> {
    let dims = vec2<f32>(textureDimensions(src_tex));
    let spread = 1.65 * (1.0 + max(post.status.z, 0.0) * 0.60);
    let step_x = spread / max(dims.x, 1.0);
    var acc = textureSample(src_tex, lin_sampler, in.uv).rgb * BLUR_WEIGHTS[0];
    for (var i = 1; i < 5; i++) {
        let off = vec2<f32>(f32(i) * step_x, 0.0);
        acc += textureSample(src_tex, lin_sampler, in.uv + off).rgb * BLUR_WEIGHTS[i];
        acc += textureSample(src_tex, lin_sampler, in.uv - off).rgb * BLUR_WEIGHTS[i];
    }
    return vec4<f32>(acc, 1.0);
}

@fragment
fn fs_blur_v(in: VsOut) -> @location(0) vec4<f32> {
    let dims = vec2<f32>(textureDimensions(src_tex));
    let spread = 1.65 * (1.0 + max(post.status.z, 0.0) * 0.60);
    let step_y = spread / max(dims.y, 1.0);
    var acc = textureSample(src_tex, lin_sampler, in.uv).rgb * BLUR_WEIGHTS[0];
    for (var i = 1; i < 5; i++) {
        let off = vec2<f32>(0.0, f32(i) * step_y);
        acc += textureSample(src_tex, lin_sampler, in.uv + off).rgb * BLUR_WEIGHTS[i];
        acc += textureSample(src_tex, lin_sampler, in.uv - off).rgb * BLUR_WEIGHTS[i];
    }
    return vec4<f32>(acc, 1.0);
}

fn aces_tonemap(x: vec3<f32>) -> vec3<f32> {
    let a = 2.51;
    let b = 0.03;
    let c = 2.43;
    let d = 0.59;
    let e = 0.14;
    return clamp((x * (a * x + b)) / (x * (c * x + d) + e), vec3<f32>(0.0), vec3<f32>(1.0));
}

@fragment
fn fs_composite(in: VsOut) -> @location(0) vec4<f32> {
    var base = textureSample(src_tex, lin_sampler, in.uv).rgb;
    let glow = textureSample(bloom_tex, lin_sampler, in.uv).rgb;
    if post.mode_flags.x == 3u {
        return vec4<f32>(base, 1.0);
    }

    let blur_s = clamp(post.status.z, 0.0, 1.0);
    if blur_s > 0.0001 {
        let dims = vec2<f32>(textureDimensions(src_tex));
        let radius = (vec2<f32>(1.0) / max(dims, vec2<f32>(1.0))) * (blur_s * 6.5);
        var blur_acc = base * 0.20;
        blur_acc += textureSampleLevel(src_tex, lin_sampler, in.uv + vec2<f32>( radius.x,  0.0), 0.0).rgb * 0.10;
        blur_acc += textureSampleLevel(src_tex, lin_sampler, in.uv + vec2<f32>(-radius.x,  0.0), 0.0).rgb * 0.10;
        blur_acc += textureSampleLevel(src_tex, lin_sampler, in.uv + vec2<f32>( 0.0,  radius.y), 0.0).rgb * 0.10;
        blur_acc += textureSampleLevel(src_tex, lin_sampler, in.uv + vec2<f32>( 0.0, -radius.y), 0.0).rgb * 0.10;
        let d = radius * 0.7071;
        blur_acc += textureSampleLevel(src_tex, lin_sampler, in.uv + vec2<f32>( d.x,  d.y), 0.0).rgb * 0.10;
        blur_acc += textureSampleLevel(src_tex, lin_sampler, in.uv + vec2<f32>(-d.x,  d.y), 0.0).rgb * 0.10;
        blur_acc += textureSampleLevel(src_tex, lin_sampler, in.uv + vec2<f32>( d.x, -d.y), 0.0).rgb * 0.10;
        blur_acc += textureSampleLevel(src_tex, lin_sampler, in.uv + vec2<f32>(-d.x, -d.y), 0.0).rgb * 0.10;
        base = mix(base, blur_acc, blur_s);
    }

    let fog_on = (post.mode_flags.y & 1u) != 0u;
    let exposure = select(post.bloom_exposure.w * (1.02 / 0.94), post.bloom_exposure.w, fog_on);
    let bloom_gain = select(post.bloom_exposure.z * (0.58 / 0.62), post.bloom_exposure.z, fog_on);
    var hdr = (base + glow * bloom_gain) * exposure;

    if post.status.x > 0.0001 {
        let pivot = 0.18;
        let power = 1.0 + post.status.x * 0.85;
        hdr = pow(max(hdr, vec3<f32>(0.0)) / pivot, vec3<f32>(power)) * pivot;
    }

    if fog_on {
        let lum = dot(hdr, vec3<f32>(0.2126, 0.7152, 0.0722));
        hdr *= mix(post.shadow_tint.rgb, vec3<f32>(1.0), smoothstep(0.02, 0.35, lum));
    }

    let centered = in.uv * 2.0 - 1.0;
    let vig_str = select(post.grade_params.x * (0.26 / 0.34), post.grade_params.x, fog_on);
    let vig = 1.0 - dot(centered, centered) * vig_str;
    hdr *= clamp(vig, 0.35, 1.0);

    if post.status.y > 0.0001 {
        let dist = length(centered);
        let tv = clamp(post.status.y, 0.0, 1.0);
        let inner = mix(1.35, 0.28, tv);
        let outer = inner + mix(0.45, 0.32, tv);
        let tunnel_mask = 1.0 - smoothstep(inner, outer, dist);
        hdr *= mix(1.0, tunnel_mask, tv);
    }

    let mapped = aces_tonemap(hdr);
    let m_lum = dot(mapped, vec3<f32>(0.2126, 0.7152, 0.0722));
    let final_col = clamp(
        mix(vec3<f32>(m_lum), mapped, post.grade_params.y),
        vec3<f32>(0.0),
        vec3<f32>(1.0),
    );
    return vec4<f32>(final_col, 1.0);
}
