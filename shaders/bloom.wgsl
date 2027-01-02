struct PostUniforms {
    bloom_exposure: vec4<f32>, // x = threshold, y = knee, z = bloom_gain, w = exposure
    grade_params: vec4<f32>,   // x = vignette_strength, y = saturation, z = black_crush, w = contrast
    shadow_tint: vec4<f32>,    // rgb = cool_shadow_tint, w = midtone_desaturation
    status: vec4<f32>,         // x = contrast_spike, y = tunnel_vision, z = blur_strength, w = elapsed_time
    grit_params: vec4<f32>,    // x = grain, y = dither_strength (0 = off), z = target_is_srgb (0/1), w = 0.0
    mode_flags: vec4<u32>,     // x = mode, y = flags, z = ascii_bypass (0/1), w = 0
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

var<private> BAYER4: array<f32, 16> = array<f32, 16>(
     0.0,  8.0,  2.0, 10.0,
    12.0,  4.0, 14.0,  6.0,
     3.0, 11.0,  1.0,  9.0,
    15.0,  7.0, 13.0,  5.0,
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

fn soft_threshold(c: vec3<f32>, threshold: f32, knee: f32) -> vec3<f32> {
    let br = max(c.r, max(c.g, c.b));
    let soft = clamp(br - threshold + knee, 0.0, 2.0 * knee);
    let soft_contrib = (soft * soft) / (4.0 * knee + 0.0001);
    let contrib = max(soft_contrib, br - threshold) / max(br, 0.0001);
    return min(c * max(contrib, 0.0), vec3<f32>(12.0));
}

@fragment
fn fs_extract(in: VsOut) -> @location(0) vec4<f32> {
    // 4-tap bilinear box downsample into half-res bloom target to suppress firefly flicker
    let dims = vec2<f32>(textureDimensions(src_tex));
    let half_px = vec2<f32>(0.5) / max(dims, vec2<f32>(1.0));
    let threshold = post.bloom_exposure.x;
    let knee = max(post.bloom_exposure.y, 0.0001);

    let c0 = soft_threshold(textureSample(src_tex, lin_sampler, in.uv + vec2<f32>(-half_px.x, -half_px.y)).rgb, threshold, knee);
    let c1 = soft_threshold(textureSample(src_tex, lin_sampler, in.uv + vec2<f32>( half_px.x, -half_px.y)).rgb, threshold, knee);
    let c2 = soft_threshold(textureSample(src_tex, lin_sampler, in.uv + vec2<f32>(-half_px.x,  half_px.y)).rgb, threshold, knee);
    let c3 = soft_threshold(textureSample(src_tex, lin_sampler, in.uv + vec2<f32>( half_px.x,  half_px.y)).rgb, threshold, knee);
    return vec4<f32>((c0 + c1 + c2 + c3) * 0.25, 1.0);
}

@fragment
fn fs_blur_h(in: VsOut) -> @location(0) vec4<f32> {
    let dims = vec2<f32>(textureDimensions(src_tex));
    let spread = 1.85 * (1.0 + max(post.status.z, 0.0) * 0.55);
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
    let spread = 1.85 * (1.0 + max(post.status.z, 0.0) * 0.55);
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

fn lin_to_srgb_ch(v: f32) -> f32 {
    let c = clamp(v, 0.0, 1.0);
    if c <= 0.0031308 {
        return c * 12.92;
    }
    return 1.055 * pow(c, 1.0 / 2.4) - 0.055;
}

fn srgb_to_lin_ch(v: f32) -> f32 {
    let c = clamp(v, 0.0, 1.0);
    if c <= 0.04045 {
        return c / 12.92;
    }
    return pow((c + 0.055) / 1.055, 2.4);
}

fn lin_to_srgb(rgb: vec3<f32>) -> vec3<f32> {
    return vec3<f32>(lin_to_srgb_ch(rgb.r), lin_to_srgb_ch(rgb.g), lin_to_srgb_ch(rgb.b));
}

fn srgb_to_lin(rgb: vec3<f32>) -> vec3<f32> {
    return vec3<f32>(srgb_to_lin_ch(rgb.r), srgb_to_lin_ch(rgb.g), srgb_to_lin_ch(rgb.b));
}

fn grain_hash(px: vec2<f32>, frame_seed: f32) -> f32 {
    let p3 = fract(vec3<f32>(px.x, px.y, frame_seed) * vec3<f32>(0.1031, 0.1030, 0.0973));
    let q = p3 + dot(p3, p3.yzx + vec3<f32>(33.33));
    return fract((q.x + q.y) * q.z);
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
    let exposure = post.bloom_exposure.w;
    let bloom_gain = post.bloom_exposure.z;
    var hdr = max(base + glow * bloom_gain, vec3<f32>(0.0)) * exposure;
    let hdr_peak = max(hdr.r, max(hdr.g, hdr.b));
    let glow_peak = max(glow.r, max(glow.g, glow.b)) * bloom_gain;

    if post.status.x > 0.0001 {
        let pivot = 0.18;
        let power = 1.0 + post.status.x * 0.85;
        hdr = pow(hdr / pivot, vec3<f32>(power)) * pivot;
    }

    if fog_on {
        let lum = dot(hdr, vec3<f32>(0.2126, 0.7152, 0.0722));
        hdr *= mix(post.shadow_tint.rgb, vec3<f32>(1.0), smoothstep(0.015, 0.32, lum));
    }

    // Soft radial edge vignette leaving the screen center completely clean
    let centered = in.uv * 2.0 - 1.0;
    let rad_dist = length(centered);
    let vig_str = clamp(post.grade_params.x, 0.0, 1.2);
    let vig = 1.0 - smoothstep(0.32, 1.55, rad_dist) * vig_str;
    hdr *= clamp(vig, 0.25, 1.0);

    if post.status.y > 0.0001 {
        let tv = clamp(post.status.y, 0.0, 1.0);
        let inner = mix(1.35, 0.28, tv);
        let outer = inner + mix(0.45, 0.32, tv);
        let tunnel_mask = 1.0 - smoothstep(inner, outer, rad_dist);
        hdr *= mix(1.0, tunnel_mask, tv);
    }

    // 1. ACES filmic tonemapping (linear)
    let mapped_lin = aces_tonemap(hdr);

    // 2. Perceptual color grading: slightly crushed blacks, lifted contrast, cold desaturated midtones
    //    while preserving vivid saturated colored lights (red/green/orange/cyan)
    var srgb = lin_to_srgb(mapped_lin);

    let crush = clamp(post.grade_params.z, 0.0, 0.12);
    if crush > 0.0001 {
        srgb = max(srgb - vec3<f32>(crush), vec3<f32>(0.0)) / max(1.0 - crush, 0.001);
    }

    let contrast = max(post.grade_params.w, 0.5);
    if abs(contrast - 1.0) > 0.001 {
        srgb = clamp((srgb - vec3<f32>(0.42)) * contrast + vec3<f32>(0.42), vec3<f32>(0.0), vec3<f32>(1.0));
    }

    let midtone_desat = clamp(post.shadow_tint.w, 0.0, 1.0);
    if midtone_desat > 0.001 {
        let max_c = max(srgb.r, max(srgb.g, srgb.b));
        let min_c = min(srgb.r, min(srgb.g, srgb.b));
        let chroma = (max_c - min_c) / max(max_c, 0.001);
        // Protect vivid colored lights/emissives while desaturating concrete/fog/steel midtones
        let chroma_protect = smoothstep(0.18, 0.58, chroma);
        let desat_amt = midtone_desat * (1.0 - chroma_protect * 0.88);
        let srgb_lum = dot(srgb, vec3<f32>(0.2126, 0.7152, 0.0722));
        let cold_neutral = vec3<f32>(srgb_lum) * vec3<f32>(0.96, 0.99, 0.97);
        srgb = mix(srgb, cold_neutral, clamp(desat_amt, 0.0, 1.0));
    }

    let sat = post.grade_params.y;
    if abs(sat - 1.0) > 0.001 {
        let g_lum = dot(srgb, vec3<f32>(0.2126, 0.7152, 0.0722));
        var eff_sat = sat;
        if sat < 1.0 {
            // Preserve high-luminance colored emissives (green chest status LED, muzzle flashes,
            // sparks) and their immediate bloom glow while unifying concrete, fog, and gear
            // into a bleak desaturated charcoal/olive-ash palette.
            let s_max = max(srgb.r, max(srgb.g, srgb.b));
            let s_min = min(srgb.r, min(srgb.g, srgb.b));
            let s_chroma = (s_max - s_min) / max(s_max, 0.001);
            let hdr_em = smoothstep(0.80, 1.85, hdr_peak);
            let bloom_em = smoothstep(0.08, 0.45, glow_peak);
            let em_mask = max(hdr_em, bloom_em) * smoothstep(0.22, 0.52, s_chroma);
            let preserve_gate = smoothstep(0.0, 0.12, sat);
            eff_sat = mix(sat, max(sat, 0.94), em_mask * preserve_gate);
        }
        srgb = clamp(mix(vec3<f32>(g_lum), srgb, eff_sat), vec3<f32>(0.0), vec3<f32>(1.0));
    }

    // 3. Subtle grit finish: animated 24Hz film grain + light 4x4 Bayer dithering against 8-bit fog banding
    let grain_amp = post.grit_params.x;
    if grain_amp > 0.0001 {
        let step_t = floor(post.status.w * 24.0);
        let px_xy = floor(in.pos.xy);
        let n1 = grain_hash(px_xy, step_t);
        let n2 = grain_hash(px_xy + vec2<f32>(19.3, 47.1), step_t + 1.0);
        let tri_noise = (n1 + n2) - 1.0; // zero-mean triangular [-1, 1]
        let cur_lum = dot(srgb, vec3<f32>(0.2126, 0.7152, 0.0722));
        let grain_mask = smoothstep(0.01, 0.14, cur_lum) * (1.0 - smoothstep(0.75, 1.0, cur_lum) * 0.55);
        srgb += vec3<f32>(tri_noise * grain_amp * grain_mask);
    }

    let dither_str = post.grit_params.y;
    if dither_str > 0.0001 {
        let px = vec2<u32>(in.pos.xy);
        let b_idx = (px.y & 3u) * 4u + (px.x & 3u);
        let dither = ((BAYER4[b_idx] + 0.5) / 16.0 - 0.5) * (dither_str * (2.5 / 255.0));
        srgb += vec3<f32>(dither);
    }

    srgb = clamp(srgb, vec3<f32>(0.0), vec3<f32>(1.0));
    let out_rgb = select(srgb, srgb_to_lin(srgb), post.grit_params.z > 0.5);
    return vec4<f32>(out_rgb, 1.0);
}

@fragment
fn fs_blit(in: VsOut) -> @location(0) vec4<f32> {
    return vec4<f32>(textureSample(src_tex, lin_sampler, in.uv).rgb, 1.0);
}

@fragment
fn fs_blit_sharp_nearest(in: VsOut) -> @location(0) vec4<f32> {
    let tex_size = vec2<f32>(textureDimensions(src_tex));
    let texel = in.uv * tex_size;
    let fw = max(fwidth(texel), vec2<f32>(1e-5));
    let boundary = floor(texel + vec2<f32>(0.5));
    let alpha = clamp((texel - boundary) / fw + vec2<f32>(0.5), vec2<f32>(0.0), vec2<f32>(1.0));
    let sample_texel = clamp(
        boundary - vec2<f32>(0.5) + alpha,
        vec2<f32>(0.5),
        tex_size - vec2<f32>(0.5),
    );
    let sample_uv = sample_texel / tex_size;
    return vec4<f32>(textureSample(src_tex, lin_sampler, sample_uv).rgb, 1.0);
}
