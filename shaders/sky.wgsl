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
    group_opacity: array<vec4<f32>, 8>,
};

@group(0) @binding(0) var<uniform> uniforms: SceneUniforms;

struct VsOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

struct FragOut {
    @location(0) color: vec4<f32>,
    @location(1) normal_mask: vec4<f32>,
};

@vertex
fn vs_main(@builtin(vertex_index) idx: u32) -> VsOut {
    let x = f32(i32(idx & 1u) * 4 - 1);
    let y = f32(i32(idx & 2u) * 2 - 1);
    var out: VsOut;
    // Rendered at z = 1.0 with CompareFunction::LessEqual and depth_write = false
    // so only background sky/void pixels (depth == 1.0) shade with zero overdraw.
    out.pos = vec4<f32>(x, y, 1.0, 1.0);
    out.uv = vec2<f32>(x * 0.5 + 0.5, 0.5 - y * 0.5);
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

fn cloud_fbm(p: vec2<f32>) -> f32 {
    return value_noise(p) * 0.58
        + value_noise(p * 2.18 + vec2<f32>(11.7, 5.3)) * 0.28
        + value_noise(p * 4.65 + vec2<f32>(3.4, 19.1)) * 0.14;
}

@fragment
fn fs_main(in: VsOut) -> FragOut {
    let ndc = vec2<f32>(in.uv.x * 2.0 - 1.0, 1.0 - in.uv.y * 2.0);
    let near_clip = uniforms.inv_view_proj * vec4<f32>(ndc, 0.0, 1.0);
    let far_clip = uniforms.inv_view_proj * vec4<f32>(ndc, 1.0, 1.0);
    let nw = select(near_clip.w, 0.0001, abs(near_clip.w) < 0.0001);
    let fw = select(far_clip.w, 0.0001, abs(far_clip.w) < 0.0001);
    let p0 = near_clip.xyz / nw;
    let p1 = far_clip.xyz / fw;
    let ray_dir = normalize(p1 - p0);

    let fog_on = uniforms.env_params.x > 0.5;
    let fog_col = uniforms.exp_fog_color.rgb;
    let zenith_col = uniforms.sky_zenith_bounce.rgb;

    let horizon_col = select(mix(zenith_col, fog_col * 0.50, 0.55), fog_col, fog_on);
    let top_col = select(zenith_col * 0.65, zenith_col, fog_on);

    // Smooth overcast sky gradient matching fog_color cleanly at the horizon
    let elev_t = pow(smoothstep(-0.015, 0.55, ray_dir.y), 0.72);
    var sky = mix(horizon_col, top_col, elev_t);

    // Below horizon: settle gently into thick murky horizon haze so edges never clip to void
    if ray_dir.y < -0.015 {
        let lower_t = smoothstep(-0.015, -0.35, ray_dir.y);
        sky = mix(horizon_col, horizon_col * 0.82, lower_t);
    }

    // Subtle slow-drifting bruised overcast cloud strata overhead (fades cleanly to zero at horizon)
    let cloud_mask = smoothstep(0.03, 0.34, ray_dir.y) * (1.0 - smoothstep(0.84, 1.0, ray_dir.y) * 0.30);
    if cloud_mask > 0.001 {
        let dome_uv = ray_dir.xz / (max(ray_dir.y, 0.05) + 0.24);
        let t = uniforms.cam_pos.w;
        let drift_a = vec2<f32>(t * 0.011, -t * 0.006);
        let drift_b = vec2<f32>(-t * 0.016, t * 0.009);
        let c1 = cloud_fbm(dome_uv * 1.10 + drift_a);
        let c2 = value_noise(dome_uv * 2.55 + drift_b);
        let wisp = clamp((c1 * 0.68 + c2 * 0.32 - 0.35) * 1.45, 0.0, 1.0);
        let cloud_tint = mix(top_col * 0.82, horizon_col * 1.16, wisp);
        sky = mix(sky, cloud_tint, 0.42 * cloud_mask);
    }

    // Faint directional sky-scatter brighten near the overcast sun azimuth
    let sun_dir = uniforms.key_dir.xyz;
    let sun_luma = dot(uniforms.key_color.rgb, vec3<f32>(0.2126, 0.7152, 0.0722));
    if sun_luma > 0.002 && ray_dir.y > -0.05 {
        let sun_dot = max(dot(ray_dir, sun_dir), 0.0);
        let scatter = pow(sun_dot, 5.0) * smoothstep(-0.05, 0.22, ray_dir.y);
        sky += uniforms.key_color.rgb * (scatter * 0.055);
    }

    return FragOut(
        vec4<f32>(max(sky, vec3<f32>(0.0)), 1.0),
        vec4<f32>(0.5, 0.5, 1.0, 1.0),
    );
}
