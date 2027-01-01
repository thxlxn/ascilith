struct SceneUniforms {
    view_proj: mat4x4<f32>,
    inv_view_proj: mat4x4<f32>,
    spot_shadow_vp: array<mat4x4<f32>, 2>,
    dir_shadow_vp: mat4x4<f32>,
    dir_shadow_params: vec4<f32>, // x = enabled (0/1), y = 1/DIR_SHADOW_SIZE, z = shadow_min, w = 0.0
    exp_fog_color: vec4<f32>,     // rgb = exp2 fog color, w = ambient_strength
    exp_fog_params: vec4<f32>,    // x = density, y = start_dist, z = radial_fog_mix, w = light_haze_strength
    height_fog_params: vec4<f32>, // x = height_fog_density, y = height_fog_base_y, z = height_fog_falloff, w = sky_gradient_enabled
    sky_zenith_bounce: vec4<f32>, // rgb = sky_zenith_color, w = point_bounce_strength
    bounce_rim_params: vec4<f32>, // x = point_bounce_radius_scale, y = rim_strength, zw = 0.0
    cam_pos: vec4<f32>,           // xyz = camera eye, w = elapsed time
    fog_motion: vec4<f32>,        // xy = lagging wake (xz), zw = player pos (xz)
    env_params: vec4<f32>,        // x = fog_enabled, y = los_enabled, z = shadow_near, w = shadow_far
    counts: vec4<u32>,            // x = light_count, y = shadow_box_count, z = interior_volume_count, w = 0
    fog_base_near: vec4<f32>,     // rgb = fog_base_color, w = fog_near
    fog_rim_far: vec4<f32>,       // rgb = fog_rim_color, w = fog_far
    fog_height: vec4<f32>,        // x = start_y, y = end_y, z = top_density (1.0 - fade)
    ambient_ground: vec4<f32>,    // rgb = hemisphere ground ambient
    ambient_sky: vec4<f32>,       // rgb = hemisphere sky ambient
    key_dir: vec4<f32>,           // xyz = normalized directional key fill dir
    key_color: vec4<f32>,         // rgb = directional key fill color
    rim_color: vec4<f32>,         // rgb = legacy fresnel rim color override
    los_origin_range: vec4<f32>,  // xyz = origin, w = max_range
    los_aim_cone: vec4<f32>,      // xy = aim_dir_xz, z = cone_inner_cos, w = cone_outer_cos
    los_params: vec4<f32>,        // x = peripheral_radius, yzw = 0.0
    cutaway_target: vec4<f32>,    // xyz = target_pos, w = capsule_radius
    cutaway_params: vec4<f32>,    // x = enabled (0/1), y = min_opacity, zw = 0.0
    group_opacity: array<vec4<f32>, 8>, // 32 per-group opacity weights packed into 8 vec4s
};

struct InteriorVolume {
    bmin: vec4<f32>, // xyz = min, w = fade_margin
    bmax: vec4<f32>, // xyz = max, w = reserved
};

struct PointLight {
    pos_radius: vec4<f32>, // offset 0:  xyz = world pos, w = attenuation radius
    color_fog: vec4<f32>,  // offset 16: rgb = HDR color, w = radial fog clear radius
    params: vec4<f32>,     // offset 32: x = cast_shadows (0/1), y = fog_pocket_strength (0..1), z = spot_near
    direction: vec3<f32>,  // offset 48: normalized spotlight forward dir (0 = point light)
    fog_cone_length: f32,  // offset 60: spotlight forward fog clear length
    inner_cos: f32,        // offset 64: spotlight inner cone cos
    outer_cos: f32,        // offset 68: spotlight outer cone cos
    shadow_kind: u32,      // offset 72: 0 = none, 1 = point cube array, 2 = spot 2D array
    shadow_slot: u32,      // offset 76: layer/cube index in shadow array
};

struct PropMaterialUniforms {
    base_color_factor: vec4<f32>,
    emissive_factor: vec4<f32>, // rgb = emissive factor, w = alpha_cutoff if Mask else -1.0
    flags: vec4<f32>,           // x = has_emissive, y = roughness, z = metallic, w = 0.0
};

@group(0) @binding(0) var<uniform> uniforms: SceneUniforms;
@group(0) @binding(2) var<storage, read> point_lights: array<PointLight>;
@group(0) @binding(3) var shadow_cube: texture_depth_cube_array;
@group(0) @binding(4) var shadow_sampler: sampler_comparison;
@group(0) @binding(5) var shadow_spot: texture_depth_2d_array;
@group(0) @binding(6) var<storage, read> interior_volumes: array<InteriorVolume>;
@group(0) @binding(7) var<storage, read> los_table: array<f32>;
@group(0) @binding(8) var shadow_dir: texture_depth_2d;

@group(1) @binding(0) var<uniform> mat: PropMaterialUniforms;
@group(1) @binding(1) var albedo_tex: texture_2d<f32>;
@group(1) @binding(2) var emissive_tex: texture_2d<f32>;
@group(1) @binding(3) var mat_sampler: sampler;

const TAU: f32 = 6.28318530718;

var<private> POISSON8: array<vec2<f32>, 8> = array<vec2<f32>, 8>(
    vec2<f32>(-0.7071,  0.7071),
    vec2<f32>(-0.0000, -0.8750),
    vec2<f32>( 0.5303,  0.5303),
    vec2<f32>(-0.6250, -0.0000),
    vec2<f32>( 0.3536, -0.3536),
    vec2<f32>(-0.0000,  0.3750),
    vec2<f32>(-0.1768, -0.1768),
    vec2<f32>( 0.8750,  0.0000),
);

var<private> BAYER4: array<f32, 16> = array<f32, 16>(
     0.0,  8.0,  2.0, 10.0,
    12.0,  4.0, 14.0,  6.0,
     3.0, 11.0,  1.0,  9.0,
    15.0,  7.0, 13.0,  5.0,
);

struct VertexIn {
    @location(0) position: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) uv: vec2<f32>,
    @location(3) model_0: vec4<f32>,
    @location(4) model_1: vec4<f32>,
    @location(5) model_2: vec4<f32>,
    @location(6) model_3: vec4<f32>,
    @location(7) normal_0: vec3<f32>,
    @location(8) normal_1: vec3<f32>,
    @location(9) normal_2: vec3<f32>,
    @location(10) cutaway_flags: u32,
};

struct VertexOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) world_pos: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) uv: vec2<f32>,
    @location(3) @interpolate(flat) cutaway_info: vec2<f32>,
};

struct FragOut {
    @location(0) color: vec4<f32>,
    @location(1) normal_mask: vec4<f32>,
};

fn get_group_opacity(group_id: u32) -> f32 {
    if group_id == 0u || group_id >= 32u {
        return 1.0;
    }
    let v = uniforms.group_opacity[group_id >> 2u];
    let lane = group_id & 3u;
    if lane == 0u { return v.x; }
    if lane == 1u { return v.y; }
    if lane == 2u { return v.z; }
    return v.w;
}

fn bayer_dither_px(screen_xy: vec2<f32>) -> f32 {
    let px = vec2<u32>(screen_xy);
    let idx = (px.y & 3u) * 4u + (px.x & 3u);
    return (BAYER4[idx] + 0.5) / 16.0;
}

fn compute_ray_cutaway_opacity(world_pos: vec3<f32>) -> f32 {
    if uniforms.cutaway_params.x <= 0.5 {
        return 1.0;
    }
    let radius = uniforms.cutaway_target.w;
    if radius <= 0.001 {
        return 1.0;
    }
    let cam = uniforms.cam_pos.xyz;
    let cut_target = uniforms.cutaway_target.xyz;
    let seg = cut_target - cam;
    let seg_len = length(seg);
    if seg_len <= 0.001 {
        return 1.0;
    }
    let ray_dir = seg / seg_len;
    let to_frag = world_pos - cam;
    let proj = dot(to_frag, ray_dir);
    let dist_before_target = seg_len - proj;
    if proj <= 0.0 || dist_before_target <= 0.0 {
        return 1.0;
    }

    let perp = to_frag - ray_dir * proj;
    let perp_dist = length(perp);
    if perp_dist >= radius {
        return 1.0;
    }

    let inner_r = radius * 0.30;
    let radial = 1.0 - smoothstep(inner_r, radius, perp_dist);
    let depth_fade = smoothstep(0.0, max(0.35, radius * 0.25), dist_before_target);
    let cut = radial * depth_fade;
    let min_op = clamp(uniforms.cutaway_params.y, 0.0, 1.0);
    return mix(1.0, min_op, cut);
}

@vertex
fn vs_main(in: VertexIn) -> VertexOut {
    let model = mat4x4<f32>(in.model_0, in.model_1, in.model_2, in.model_3);
    let normal_mat = mat3x3<f32>(in.normal_0, in.normal_1, in.normal_2);
    let world_pos4 = model * vec4<f32>(in.position, 1.0);
    let raw_n = normal_mat * in.normal;
    let n_len = length(raw_n);
    let world_n = select(vec3<f32>(0.0, 1.0, 0.0), raw_n / max(n_len, 0.0001), n_len > 0.0001);
    let group_id = in.cutaway_flags & 0xFFFFu;
    let allow_ray = f32((in.cutaway_flags >> 16u) & 1u);

    var out: VertexOut;
    out.clip_pos = uniforms.view_proj * world_pos4;
    out.world_pos = world_pos4.xyz;
    out.normal = world_n;
    out.uv = in.uv;
    out.cutaway_info = vec2<f32>(get_group_opacity(group_id), allow_ray);
    return out;
}

fn hash21(p: vec2<f32>) -> f32 {
    let q = fract(p * vec2<f32>(123.34, 456.21));
    let d = dot(q, q + vec2<f32>(45.32));
    return fract((q.x + q.y) * d);
}

fn value_noise(p: vec2<f32>) -> f32 {
    let i = floor(p);
    let f = fract(p);
    let u = f * f * (3.0 - 2.0 * f);
    let a = hash21(i);
    let b = hash21(i + vec2<f32>(1.0, 0.0));
    let c = hash21(i + vec2<f32>(0.0, 1.0));
    let d = hash21(i + vec2<f32>(1.0, 1.0));
    return mix(mix(a, b, u.x), mix(c, d, u.x), u.y);
}

fn fbm(p: vec2<f32>) -> f32 {
    return value_noise(p) * 0.60
        + value_noise(p * 2.15 + vec2<f32>(17.4, 9.2)) * 0.28
        + value_noise(p * 4.70 + vec2<f32>(3.1, 21.8)) * 0.12;
}

fn smin(a: f32, b: f32, k: f32) -> f32 {
    let h = clamp(0.5 + 0.5 * (b - a) / k, 0.0, 1.0);
    return mix(b, a, h) - k * h * (1.0 - h);
}

fn sample_dir_shadow(world_pos: vec3<f32>, geo_n: vec3<f32>) -> f32 {
    if uniforms.dir_shadow_params.x <= 0.5 {
        return 1.0;
    }
    let l_dir = uniforms.key_dir.xyz;
    let ndl = max(dot(geo_n, l_dir), 0.0);
    if ndl <= 0.0001 {
        return uniforms.dir_shadow_params.z;
    }

    let normal_bias = 0.025 + 0.055 * (1.0 - ndl);
    let p_biased = world_pos + geo_n * normal_bias;
    let clip = uniforms.dir_shadow_vp * vec4<f32>(p_biased, 1.0);
    let ndc = clip.xyz / max(clip.w, 0.0001);
    let base_uv = vec2<f32>(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);

    let edge_x = min(base_uv.x, 1.0 - base_uv.x);
    let edge_y = min(base_uv.y, 1.0 - base_uv.y);
    let edge_fade = smoothstep(0.0, 0.06, min(edge_x, edge_y));
    if edge_fade <= 0.001 || ndc.z <= 0.0 || ndc.z >= 1.0 {
        return 1.0;
    }

    let slope_bias = 0.00035 + 0.00115 * (1.0 - ndl);
    let depth_ref = clamp(ndc.z - slope_bias, 0.0, 1.0);
    let texel = uniforms.dir_shadow_params.y * 1.15;

    var lit = 0.0;
    for (var dy = -1; dy <= 1; dy++) {
        for (var dx = -1; dx <= 1; dx++) {
            let off = vec2<f32>(f32(dx), f32(dy)) * texel;
            let suv = clamp(base_uv + off, vec2<f32>(0.0005), vec2<f32>(0.9995));
            lit += textureSampleCompareLevel(shadow_dir, shadow_sampler, suv, depth_ref);
        }
    }
    let shadow_val = mix(uniforms.dir_shadow_params.z, 1.0, lit * (1.0 / 9.0));
    return mix(1.0, shadow_val, edge_fade);
}

fn sample_point_shadow(
    world_pos: vec3<f32>,
    geo_n: vec3<f32>,
    light_pos: vec3<f32>,
    shadow_slot: u32,
    screen_xy: vec2<f32>,
) -> f32 {
    let to_light = light_pos - world_pos;
    let dist = length(to_light);
    let near_p = uniforms.env_params.z;
    let far_p = uniforms.env_params.w;
    if dist >= far_p - 0.15 {
        return 1.0;
    }

    let l_dir = to_light / max(dist, 0.0001);
    let ndl = max(dot(geo_n, l_dir), 0.0);
    if ndl <= 0.0001 {
        return 0.03;
    }

    let bias_scale = 0.028 + 0.042 * (1.0 - ndl);
    let p_biased = world_pos + geo_n * bias_scale;

    let up_ref = select(vec3<f32>(0.0, 1.0, 0.0), vec3<f32>(1.0, 0.0, 0.0), abs(geo_n.y) > 0.92);
    let surf_t = normalize(cross(up_ref, geo_n));
    let surf_b = cross(geo_n, surf_t);

    let disk_r = 0.045 + dist * 0.018;
    let ign = fract(52.9829189 * fract(dot(screen_xy, vec2<f32>(0.06711056, 0.00583715))));
    let angle = ign * TAU;
    let ca = cos(angle);
    let sa = sin(angle);
    let layer = i32(min(shadow_slot, 3u));

    var lit = 0.0;
    for (var s = 0; s < 8; s++) {
        let p = POISSON8[s];
        let rx = p.x * ca - p.y * sa;
        let ry = p.x * sa + p.y * ca;
        let p_sample = p_biased + (surf_t * rx + surf_b * ry) * disk_r;
        let sd = p_sample - light_pos;
        let sz = max(abs(sd.x), max(abs(sd.y), abs(sd.z)));
        if sz <= near_p + 0.001 || sz >= far_p {
            lit += 1.0;
        } else {
            let s_ref = clamp((far_p * (sz - near_p)) / (sz * (far_p - near_p)), 0.0, 1.0);
            let cube_dir = vec3<f32>(sd.x, sd.y, -sd.z);
            lit += textureSampleCompareLevel(shadow_cube, shadow_sampler, cube_dir, layer, s_ref);
        }
    }

    return mix(0.03, 1.0, lit * 0.125);
}

fn sample_spot_shadow(
    world_pos: vec3<f32>,
    geo_n: vec3<f32>,
    light_pos: vec3<f32>,
    shadow_slot: u32,
) -> f32 {
    let to_light = light_pos - world_pos;
    let dist = length(to_light);
    let l_dir = to_light / max(dist, 0.0001);
    let ndl = max(dot(geo_n, l_dir), 0.0);
    if ndl <= 0.0001 {
        return 0.03;
    }

    let p_biased = world_pos + geo_n * (0.016 + 0.032 * (1.0 - ndl));
    let slot = min(shadow_slot, 1u);
    let clip = uniforms.spot_shadow_vp[slot] * vec4<f32>(p_biased, 1.0);
    if clip.w <= 0.0001 {
        return 1.0;
    }

    let ndc = clip.xyz / clip.w;
    let base_uv = vec2<f32>(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
    if base_uv.x <= 0.001 || base_uv.x >= 0.999 || base_uv.y <= 0.001 || base_uv.y >= 0.999
        || ndc.z <= 0.0 || ndc.z >= 1.0
    {
        return 1.0;
    }

    let slope_bias = 0.00035 + 0.0013 * (1.0 - ndl);
    let depth_ref = clamp(ndc.z - slope_bias, 0.0, 1.0);
    let texel = (1.15 + dist * 0.04) / 1024.0;
    let layer = i32(slot);

    var lit = 0.0;
    for (var dy = -1; dy <= 1; dy++) {
        for (var dx = -1; dx <= 1; dx++) {
            let off = vec2<f32>(f32(dx), f32(dy)) * texel;
            let suv = clamp(base_uv + off, vec2<f32>(0.001), vec2<f32>(0.999));
            lit += textureSampleCompareLevel(shadow_spot, shadow_sampler, suv, layer, depth_ref);
        }
    }

    return mix(0.03, 1.0, lit * (1.0 / 9.0));
}

struct LightEval {
    direct: vec3<f32>,
    bounce: vec3<f32>,
};

fn eval_light_shaded(
    pos: vec3<f32>,
    n: vec3<f32>,
    view_dir: vec3<f32>,
    l: PointLight,
    albedo: vec3<f32>,
    roughness: f32,
    metallic: f32,
) -> LightEval {
    let to_light = l.pos_radius.xyz - pos;
    let dist_sq = dot(to_light, to_light);
    let radius = max(l.pos_radius.w, 0.05);
    let core_max_r = radius * 4.5;
    let is_spot = dot(l.direction, l.direction) > 0.5;
    let bounce_str = select(max(uniforms.sky_zenith_bounce.w, 0.0), 0.0, is_spot);
    let bounce_scale = clamp(uniforms.bounce_rim_params.x, 1.0, 5.0);
    let max_eval_r = select(core_max_r, core_max_r * bounce_scale, bounce_str > 0.0001);
    if dist_sq > max_eval_r * max_eval_r {
        return LightEval(vec3<f32>(0.0), vec3<f32>(0.0));
    }
    let dist = sqrt(dist_sq);
    let dir = to_light / max(dist, 0.0001);

    var cone_gain = 1.0;
    if is_spot {
        let spot_dir = normalize(l.direction);
        let cos_theta = dot(-dir, spot_dir);
        if cos_theta <= l.outer_cos {
            return LightEval(vec3<f32>(0.0), vec3<f32>(0.0));
        }
        let inner_c = max(l.inner_cos, l.outer_cos + 0.0005);
        let spill = smoothstep(l.outer_cos, mix(l.outer_cos, inner_c, 0.58), cos_theta);
        let hotspot = smoothstep(mix(l.outer_cos, inner_c, 0.45), inner_c, cos_theta);
        cone_gain = spill * 0.30 + hotspot * hotspot * 0.88;
    }

    var direct_out = vec3<f32>(0.0);
    if dist < core_max_r {
        let u = dist / core_max_r;
        let win = clamp(1.0 - u * u, 0.0, 1.0);
        let atten = (win * win) / (1.0 + (dist / radius) * (dist / radius) * 1.85 + 0.08 * dist);

        let ndl = max(dot(n, dir), 0.0);
        let ndv = max(dot(n, view_dir), 0.0);
        let smooth_f = clamp(1.0 - roughness, 0.0, 1.0);
        let spec_exp = mix(20.0, 76.0, smooth_f * smooth_f);

        var spec_term = 0.0;
        if ndl > 0.0 {
            let h = dir + view_dir;
            let h_len = length(h);
            if h_len > 0.0001 {
                let half_vec = h / h_len;
                let ndh = max(dot(n, half_vec), 0.0);
                // Subtle non-plastic specular response for weathered concrete and dark metal
                let base_spec = mix(0.035, 0.24, smooth_f * smooth_f);
                let metal_spec = mix(base_spec, 0.42, metallic);
                spec_term = pow(ndh, spec_exp) * metal_spec;
            }
        }

        // Grazing harsh rim highlights caught from local light sources
        let fresnel = pow(1.0 - ndv, 3.4);
        let rim_wrap = smoothstep(-0.18, 0.45, dot(n, dir));
        let local_rim = fresnel * rim_wrap * mix(0.11, 0.26, metallic * 0.65 + smooth_f * 0.35);

        let diff_col = albedo * (1.0 - metallic * 0.45) * ndl;
        let spec_tint = mix(vec3<f32>(0.85, 0.88, 0.90), max(albedo, vec3<f32>(0.18)), metallic * 0.75);
        let spec_col = spec_tint * (spec_term + local_rim);
        direct_out = l.color_fog.rgb * (diff_col + spec_col) * atten * cone_gain;
    }

    var bounce_out = vec3<f32>(0.0);
    if bounce_str > 0.0001 {
        let ub = min(dist / max_eval_r, 1.0);
        let bwin = clamp(1.0 - ub * ub, 0.0, 1.0);
        let br = radius * bounce_scale;
        let bounce_atten = (bwin * bwin) / (1.0 + (dist / br) * (dist / br) * 1.15);
        let wrap_ndl = clamp((dot(n, dir) + 0.42) / 1.42, 0.0, 1.0);
        bounce_out = l.color_fog.rgb * albedo * (1.0 - metallic * 0.35) * wrap_ndl * (bounce_atten * bounce_str);
    }

    return LightEval(direct_out, bounce_out);
}

fn compute_fresnel_rim(n: vec3<f32>, view_dir: vec3<f32>, scale: f32) -> vec3<f32> {
    let ndv = max(dot(n, view_dir), 0.0);
    let fresnel = pow(1.0 - ndv, 3.4);
    if uniforms.exp_fog_params.z > 0.5 {
        return uniforms.rim_color.rgb * fresnel * (0.18 * scale) * uniforms.exp_fog_color.w;
    }
    let rim_str = uniforms.bounce_rim_params.y;
    if rim_str <= 0.0001 || scale <= 0.0001 {
        return vec3<f32>(0.0);
    }
    let up_bias = 0.42 + 0.58 * (n.y * 0.5 + 0.5);
    let atm_mix = uniforms.exp_fog_color.rgb * 0.60 + uniforms.ambient_sky.rgb * 0.40;
    let safe_tint = max(atm_mix, vec3<f32>(0.024, 0.028, 0.025));
    let peak = max(safe_tint.r, max(safe_tint.g, safe_tint.b));
    let norm_tint = safe_tint / max(peak, 0.0001);
    let env_lift = clamp(0.42 + uniforms.exp_fog_color.w * 0.58, 0.30, 1.25);
    return norm_tint * (0.26 * rim_str * scale * env_lift) * fresnel * up_bias;
}

// Returns vec4(haze_inscatter_rgb, fog_amt)
fn compute_exp2_fog(world_pos: vec3<f32>, t: f32) -> vec4<f32> {
    let density = uniforms.exp_fog_params.x;
    let hf_density = uniforms.height_fog_params.x;
    let haze_str = uniforms.exp_fog_params.w;
    if density <= 0.00001 && hf_density <= 0.00001 && haze_str <= 0.00001 {
        return vec4<f32>(0.0);
    }
    let cam_vec = world_pos - uniforms.cam_pos.xyz;
    let cam_dist = length(cam_vec);
    let fog_start = uniforms.exp_fog_params.y;
    let d = max(cam_dist - fog_start, 0.0);
    let dd = d * density;
    let tau_dist = dd * dd;

    var tau_height = 0.0;
    if hf_density > 0.00001 {
        let h_above = max(world_pos.y - uniforms.height_fog_params.y, 0.0);
        let h_weight = exp(-h_above * max(uniforms.height_fog_params.z, 0.001));
        let d_h = max(cam_dist - fog_start * 0.45, 0.0);
        tau_height = d_h * hf_density * 0.045 * h_weight;
    }

    var fog = 1.0 - exp(-(tau_dist + tau_height));
    let drift = value_noise(world_pos.xz * 0.075 + vec2<f32>(t * 0.022, -t * 0.016));
    fog = clamp(fog * (0.93 + drift * 0.14), 0.0, 1.0);

    var pierce = 0.0;
    var haze_rgb = vec3<f32>(0.0);
    let view_ray = cam_vec / max(cam_dist, 0.0001);
    let air_dist = min(cam_dist * 0.52, 8.5);
    let air_pos = uniforms.cam_pos.xyz + view_ray * air_dist;

    let light_count = uniforms.counts.x;
    for (var i = 0u; i < light_count; i++) {
        let l = point_lights[i];
        if dot(l.direction, l.direction) > 0.5 && l.fog_cone_length > 0.01 {
            let spot_dir = normalize(l.direction);
            let rel = world_pos - l.pos_radius.xyz;
            let along = dot(rel, spot_dir);
            if along > 0.25 && along < l.fog_cone_length {
                let to_p = rel / max(length(rel), 0.0001);
                let cos_t = dot(to_p, spot_dir);
                let cone = smoothstep(l.outer_cos, max(l.inner_cos, l.outer_cos + 0.001), cos_t);
                let axial = smoothstep(0.25, 2.0, along)
                    * (1.0 - smoothstep(l.fog_cone_length * 0.28, l.fog_cone_length, along));
                pierce = max(pierce, cone * axial * 0.16);
                if haze_str > 0.0001 {
                    let dust_mod = 0.78 + 0.22 * drift;
                    let haze_w = cone * axial * haze_str * dust_mod * (0.010 + 0.022 * fog);
                    haze_rgb += l.color_fog.rgb * haze_w;
                }
            }
            if haze_str > 0.0001 && cam_dist > 1.8 {
                let air_rel = air_pos - l.pos_radius.xyz;
                let air_along = dot(air_rel, spot_dir);
                if air_along > 0.35 && air_along < l.fog_cone_length * 0.85 {
                    let air_to = air_rel / max(length(air_rel), 0.0001);
                    let air_cos = dot(air_to, spot_dir);
                    let air_cone = smoothstep(l.outer_cos, max(l.inner_cos, l.outer_cos + 0.001), air_cos);
                    let air_axial = smoothstep(0.35, 1.8, air_along)
                        * (1.0 - smoothstep(l.fog_cone_length * 0.20, l.fog_cone_length * 0.85, air_along));
                    let air_w = air_cone * air_axial * haze_str * (0.005 + 0.014 * fog);
                    haze_rgb += l.color_fog.rgb * air_w;
                }
            }
        }
    }
    fog *= (1.0 - pierce);
    return vec4<f32>(haze_rgb, clamp(fog, 0.0, 1.0));
}

// Legacy radial player-anchored fog (only evaluated when radial_fog_mix > 0)
fn compute_radial_fog(world_pos: vec3<f32>, t: f32) -> vec3<f32> {
    let flow_a = vec2<f32>(t * 0.075, -t * 0.032);
    let flow_b = vec2<f32>(-t * 0.048, t * 0.058);
    let warp_q = vec2<f32>(
        fbm(world_pos.xz * 0.18 + flow_a),
        fbm(world_pos.xz * 0.18 + flow_b + vec2<f32>(5.2, 1.3)),
    );
    let billow = fbm(world_pos.xz * 0.34 + (warp_q - 0.5) * 1.55 - flow_a * 0.55);

    let player_xz = uniforms.fog_motion.zw;
    let wake_xz = uniforms.fog_motion.xy;
    let d_player = length(world_pos.xz - player_xz);
    let d_wake = length(world_pos.xz - wake_xz) + 0.45;
    let combined_d = smin(d_player, d_wake, 1.45);

    let warped_d = combined_d + (billow - 0.5) * 3.1;
    var fog = smoothstep(uniforms.fog_base_near.w, uniforms.fog_rim_far.w, warped_d);

    var pocket = 0.0;
    let light_count = uniforms.counts.x;
    for (var i = 0u; i < light_count; i++) {
        let l = point_lights[i];
        let clear_r = l.color_fog.w;
        if clear_r > 0.01 {
            let d_l = length(world_pos.xz - l.pos_radius.xz);
            if d_l < clear_r + 2.0 {
                let inner_r = clear_r * 0.35;
                let p = (1.0 - smoothstep(inner_r, clear_r, d_l + (billow - 0.5) * 1.15)) * l.params.y;
                pocket = max(pocket, p);
            }
        }
        if dot(l.direction, l.direction) > 0.5 && l.fog_cone_length > 0.01 {
            let rel = world_pos - l.pos_radius.xyz;
            let spot_dir = normalize(l.direction);
            let along = dot(rel, spot_dir);
            if along > -0.4 && along < l.fog_cone_length + 3.0 {
                let perp = rel - spot_dir * along;
                let radial_d = length(vec3<f32>(perp.x, perp.y * 0.55, perp.z));
                let inner_tan = sqrt(max(1.0 - l.inner_cos * l.inner_cos, 0.0)) / max(l.inner_cos, 0.08);
                let outer_tan = sqrt(max(1.0 - l.outer_cos * l.outer_cos, 0.0)) / max(l.outer_cos, 0.08);
                let d_ax = max(along, 0.35);
                let r_inner = d_ax * inner_tan + 0.18;
                let r_outer = max(d_ax * outer_tan + 0.60, r_inner + 0.15);

                let edge_warp = ((billow - 0.5) * 1.35 + (warp_q.x - 0.5) * 0.65)
                    * clamp(0.35 + along * 0.10, 0.35, 1.85);
                let tip_warp = (billow - 0.5) * 2.4 + (warp_q.y - 0.5) * 1.1;
                let lateral_clear = 1.0 - smoothstep(r_inner, r_outer, radial_d + edge_warp);
                let axial_clear = smoothstep(-0.15, 0.45, along)
                    * (1.0 - smoothstep(l.fog_cone_length * 0.58, l.fog_cone_length, along + tip_warp));
                let cone_strength = select(0.90, l.params.y, l.params.y > 0.001);
                pocket = max(pocket, lateral_clear * axial_clear * cone_strength);
            }
        }
    }
    fog *= (1.0 - pocket);

    let height_fade = mix(
        1.0,
        uniforms.fog_height.z,
        smoothstep(uniforms.fog_height.x, uniforms.fog_height.y, world_pos.y),
    );

    var interior_supp = 0.0;
    let vol_count = uniforms.counts.z;
    for (var v_idx = 0u; v_idx < vol_count; v_idx++) {
        let vol = interior_volumes[v_idx];
        let fade = max(vol.bmin.w, 0.02);
        if world_pos.y < vol.bmin.y - 0.35 {
            continue;
        }
        let d_vec = max(max(vol.bmin.xyz - world_pos, world_pos - vol.bmax.xyz), vec3<f32>(0.0));
        let d_box = length(d_vec);
        if d_box < fade * 1.35 {
            let thresh_warp = (billow - 0.5) * fade * 0.22 * smoothstep(0.0, fade * 0.4, d_box);
            let supp = 1.0 - smoothstep(0.0, fade, d_box + thresh_warp);
            interior_supp = max(interior_supp, supp);
        }
    }

    let final_fog = clamp(fog * height_fade * (1.0 - interior_supp), 0.0, 1.0);
    let rim = 4.0 * final_fog * (1.0 - final_fog);
    let rim_wisp = rim * smoothstep(0.32, 0.78, billow);
    return vec3<f32>(final_fog, billow, rim_wisp);
}

// Returns vec2(wall_vis, fov_vis)
fn compute_los_factors(world_pos: vec3<f32>, billow: f32) -> vec2<f32> {
    if uniforms.env_params.y <= 0.5 {
        return vec2<f32>(1.0, 1.0);
    }
    let delta_xz = world_pos.xz - uniforms.los_origin_range.xz;
    let dist = length(delta_xz);
    let max_range = max(uniforms.los_origin_range.w, 0.1);
    if dist < 0.001 {
        return vec2<f32>(1.0, 1.0);
    }

    var angle = atan2(delta_xz.y, delta_xz.x);
    if angle < 0.0 {
        angle += TAU;
    }
    let bin_f = angle * (512.0 / TAU);
    let b0 = u32(floor(bin_f)) & 511u;
    let b1 = (b0 + 1u) & 511u;
    let frac = bin_f - floor(bin_f);
    let occ_dist = mix(los_table[b0], los_table[b1], frac);

    let wall_warp = billow * 0.85;
    let wall_vis = 1.0 - smoothstep(occ_dist + 0.16 + wall_warp * 0.4, occ_dist + 0.92 + wall_warp, dist);

    let dir_xz = delta_xz / max(dist, 0.0001);
    let cos_a = dot(dir_xz, uniforms.los_aim_cone.xy) + (billow - 0.5) * 0.07;
    let cone_vis = smoothstep(
        uniforms.los_aim_cone.w,
        max(uniforms.los_aim_cone.z, uniforms.los_aim_cone.w + 0.002),
        cos_a,
    ) * (1.0 - smoothstep(max_range * 0.82, max_range, dist + (billow - 0.5) * 1.4));

    let periph_r = uniforms.los_params.x;
    let periph_vis = 1.0 - smoothstep(periph_r * 0.60, max(periph_r, 0.1), dist + (billow - 0.5) * 0.55);
    return vec2<f32>(wall_vis, max(cone_vis, periph_vis));
}

@fragment
fn fs_main(in: VertexOut, @builtin(front_facing) front_facing: bool) -> FragOut {
    // Sample textures in uniform control flow before any alpha-mask discard.
    let base_sample = textureSample(albedo_tex, mat_sampler, in.uv);
    let em_sample = textureSample(emissive_tex, mat_sampler, in.uv);

    if mat.emissive_factor.w >= 0.0 && (base_sample.a * mat.base_color_factor.a) < mat.emissive_factor.w {
        discard;
    }

    var eff_opacity = in.cutaway_info.x;
    if in.cutaway_info.y > 0.5 {
        eff_opacity = min(eff_opacity, compute_ray_cutaway_opacity(in.world_pos));
    }
    if eff_opacity < 0.999 && eff_opacity <= bayer_dither_px(in.clip_pos.xy) {
        discard;
    }

    let raw_n_len = length(in.normal);
    let unit_n = select(vec3<f32>(0.0, 1.0, 0.0), in.normal / max(raw_n_len, 0.0001), raw_n_len > 0.0001);
    let geo_n = select(-unit_n, unit_n, front_facing);
    let packed_n = geo_n * 0.5 + vec3<f32>(0.5);

    let t = uniforms.cam_pos.w;
    let fog_on = uniforms.env_params.x;
    let los_on = uniforms.env_params.y;
    let radial_mix = uniforms.exp_fog_params.z;

    var fog_amt = 0.0;
    var haze_rgb = vec3<f32>(0.0);
    var billow = 0.5;
    var rim_wisp = 0.0;
    if fog_on > 0.5 {
        let exp_fog = compute_exp2_fog(in.world_pos, t);
        haze_rgb = exp_fog.rgb;
        if radial_mix > 0.001 {
            let rad = compute_radial_fog(in.world_pos, t);
            fog_amt = max(exp_fog.a, rad.x * radial_mix);
            billow = rad.y;
            rim_wisp = rad.z * radial_mix;
        } else {
            fog_amt = exp_fog.a;
            if los_on > 0.5 {
                billow = value_noise(in.world_pos.xz * 0.34);
            }
        }
    } else if los_on > 0.5 {
        billow = value_noise(in.world_pos.xz * 0.34);
    }

    let fog_base = uniforms.exp_fog_color.rgb;
    let fog_col = mix(fog_base, fog_base * (0.60 + billow * 0.80), radial_mix);
    let rim_sheen = uniforms.fog_rim_far.rgb * rim_wisp;

    let los = compute_los_factors(in.world_pos, billow);
    let sky_keep = smoothstep(
        uniforms.los_origin_range.y + 4.5,
        uniforms.los_origin_range.y + 9.0,
        in.world_pos.y,
    );
    let eff_wall = mix(los.x, 1.0, sky_keep);
    let eff_fov = mix(los.y, 1.0, sky_keep);
    let shroud_col = fog_base * 0.16;
    let los_mask = select(0.0, 1.0 - eff_wall * mix(0.45, 1.0, eff_fov), uniforms.env_params.y > 0.5);

    let view_dir = normalize(uniforms.cam_pos.xyz - in.world_pos);
    let albedo = base_sample.rgb * mat.base_color_factor.rgb * 0.82;
    let roughness = clamp(mat.flags.y, 0.08, 1.0);
    let metallic = clamp(mat.flags.z, 0.0, 1.0);

    let amb_scale = uniforms.exp_fog_color.w;
    let hemi = mix(uniforms.ambient_ground.rgb, uniforms.ambient_sky.rgb, geo_n.y * 0.5 + 0.5) * amb_scale;
    let key_dir = uniforms.key_dir.xyz;
    let dir_ndl = max(dot(geo_n, key_dir), 0.0);
    let dir_shadow = select(1.0, sample_dir_shadow(in.world_pos, geo_n), dir_ndl > 0.0001);
    let dir_fill = uniforms.key_color.rgb * dir_ndl * dir_shadow;

    var direct_light = vec3<f32>(0.0);
    let light_count = uniforms.counts.x;
    for (var i = 0u; i < light_count; i++) {
        let l = point_lights[i];
        let ev = eval_light_shaded(in.world_pos, geo_n, view_dir, l, albedo, roughness, metallic);
        var contrib = ev.direct;
        var bounce = ev.bounce;
        if dot(contrib, contrib) > 0.00001 || dot(bounce, bounce) > 0.00001 {
            if l.shadow_kind == 1u {
                let sh = sample_point_shadow(in.world_pos, geo_n, l.pos_radius.xyz, l.shadow_slot, in.clip_pos.xy);
                contrib *= sh;
                bounce *= mix(0.18, 1.0, sh);
            } else if l.shadow_kind == 2u {
                let sh = sample_spot_shadow(in.world_pos, geo_n, l.pos_radius.xyz, l.shadow_slot);
                contrib *= sh;
                bounce *= sh;
            }
        }
        direct_light += contrib + bounce;
    }

    let rim_col = compute_fresnel_rim(geo_n, view_dir, 0.85);

    let emissive = select(
        vec3<f32>(0.0),
        em_sample.rgb * mat.emissive_factor.rgb * 2.40,
        mat.flags.x > 0.5,
    );
    let emissive_luma = clamp(dot(emissive, vec3<f32>(0.299, 0.587, 0.114)), 0.0, 1.0);

    var lit = albedo * (hemi + dir_fill) + direct_light + rim_col;

    if fog_on > 0.5 {
        lit = mix(lit, fog_col, fog_amt) + haze_rgb + rim_sheen;
    }
    lit += emissive * (1.0 - fog_amt * 0.72);

    if uniforms.env_params.y > 0.5 {
        lit *= mix(0.32, 1.0, eff_fov);
        lit = mix(shroud_col, lit, eff_wall);
    }

    return FragOut(
        vec4<f32>(lit, 1.0),
        vec4<f32>(packed_n, max(fog_amt * mix(1.0, 0.22, emissive_luma), los_mask)),
    );
}
