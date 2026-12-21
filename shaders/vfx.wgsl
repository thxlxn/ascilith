struct VfxUniforms {
    view_proj: mat4x4<f32>,
    cam_pos: vec4<f32>,       // xyz = camera eye, w = elapsed time
    cam_right: vec4<f32>,     // xyz = camera right, w = min_beam_px
    cam_up: vec4<f32>,        // xyz = camera up, w = min_quad_px
    screen_params: vec4<f32>, // x = vp_w, y = vp_h, z = tan(fov/2) / vp_h, w = 0.0
};

@group(0) @binding(0) var<uniform> vfx: VfxUniforms;

// Two-triangle quad corners: u in [0, 1] (or [-1, 1]), v in [-1, 1]
var<private> QUAD_CORNERS: array<vec2<f32>, 6> = array<vec2<f32>, 6>(
    vec2<f32>(-1.0, -1.0),
    vec2<f32>( 1.0, -1.0),
    vec2<f32>( 1.0,  1.0),
    vec2<f32>(-1.0, -1.0),
    vec2<f32>( 1.0,  1.0),
    vec2<f32>(-1.0,  1.0),
);

struct BeamInstance {
    @location(0) start_width: vec4<f32>, // xyz = start, w = world width
    @location(1) end_pad: vec4<f32>,     // xyz = end
    @location(2) color: vec4<f32>,       // rgba (HDR rgb, alpha)
};

struct BeamOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) local_uv: vec2<f32>, // x = 0..1 along beam, y = -1..1 across width
    @location(1) color: vec4<f32>,
};

@vertex
fn vs_beam(
    @builtin(vertex_index) vid: u32,
    inst: BeamInstance,
) -> BeamOut {
    let corner = QUAD_CORNERS[vid % 6u];
    let along = corner.x * 0.5 + 0.5;
    let across = corner.y;

    let p0 = inst.start_width.xyz;
    let p1 = inst.end_pad.xyz;
    let seg = p1 - p0;
    let seg_len = length(seg);

    var out: BeamOut;
    if seg_len < 0.00001 {
        out.clip_pos = vec4<f32>(0.0, 0.0, 2.0, 1.0);
        out.local_uv = vec2<f32>(along, across);
        out.color = vec4<f32>(0.0);
        return out;
    }

    let seg_dir = seg / seg_len;
    let center_pos = mix(p0, p1, along);
    let to_cam_raw = vfx.cam_pos.xyz - center_pos;
    let to_cam_len_sq = dot(to_cam_raw, to_cam_raw);
    let to_cam = select(
        vec3<f32>(0.0, 1.0, 0.0),
        to_cam_raw * inverseSqrt(max(to_cam_len_sq, 0.000001)),
        to_cam_len_sq > 0.000001,
    );

    var side_raw = cross(seg_dir, to_cam);
    if dot(side_raw, side_raw) < 0.000001 {
        side_raw = cross(seg_dir, vfx.cam_up.xyz);
    }
    let side_len_sq = dot(side_raw, side_raw);
    let side = select(
        vfx.cam_right.xyz,
        side_raw * inverseSqrt(max(side_len_sq, 0.000001)),
        side_len_sq > 0.000001,
    );

    // Enforce minimum screen-space pixel width so thin tracers/arcs stay readable across zoom.
    let clip_center = vfx.view_proj * vec4<f32>(center_pos, 1.0);
    let world_per_px = 2.0 * max(clip_center.w, 0.05) * vfx.screen_params.z;
    let min_world_w = vfx.cam_right.w * world_per_px;
    let eff_width = max(inst.start_width.w, min_world_w);

    let world_pos = center_pos + side * (across * eff_width * 0.5);
    out.clip_pos = vfx.view_proj * vec4<f32>(world_pos, 1.0);
    out.local_uv = vec2<f32>(along, across);
    out.color = inst.color;
    return out;
}

@fragment
fn fs_beam(in: BeamOut) -> @location(0) vec4<f32> {
    let across = abs(in.local_uv.y);
    if across >= 1.0 {
        discard;
    }
    let edge = 1.0 - smoothstep(0.18, 1.0, across);
    let core = mix(0.45, 1.0, edge * edge);
    let alpha = clamp(in.color.a * edge, 0.0, 1.0);
    if alpha <= 0.001 {
        discard;
    }
    return vec4<f32>(in.color.rgb * core, alpha);
}

struct QuadInstance {
    @location(0) pos_rot: vec4<f32>,     // xyz = position, w = rotation (rad)
    @location(1) normal_mode: vec4<f32>, // xyz = normal, w = 1.0 billboard / 0.0 world decal
    @location(2) size_flags: vec4<f32>,  // xy = size, z = 1.0 additive / 0.0 alpha
    @location(3) color: vec4<f32>,       // rgba (HDR rgb, alpha)
};

struct QuadOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) local_uv: vec2<f32>, // -1..1
    @location(1) color: vec4<f32>,
    @location(2) @interpolate(flat) flags: vec2<f32>, // x = billboard, y = additive
};

@vertex
fn vs_quad(
    @builtin(vertex_index) vid: u32,
    inst: QuadInstance,
) -> QuadOut {
    let corner = QUAD_CORNERS[vid % 6u];
    let pos = inst.pos_rot.xyz;
    let rot = inst.pos_rot.w;
    let is_billboard = inst.normal_mode.w > 0.5;
    let ca = cos(rot);
    let sa = sin(rot);

    var right: vec3<f32>;
    var up: vec3<f32>;
    var base_pos = pos;
    var eff_size = inst.size_flags.xy;

    if is_billboard {
        right = vfx.cam_right.xyz * ca - vfx.cam_up.xyz * sa;
        up = vfx.cam_right.xyz * sa + vfx.cam_up.xyz * ca;

        // Keep tiny billboarded particles (sparks, rain, ash) readable when zoomed out.
        let clip_center = vfx.view_proj * vec4<f32>(pos, 1.0);
        let world_per_px = 2.0 * max(clip_center.w, 0.05) * vfx.screen_params.z;
        let min_world_sz = vfx.cam_up.w * world_per_px;
        eff_size = max(eff_size, vec2<f32>(min_world_sz));
    } else {
        let raw_n = inst.normal_mode.xyz;
        let raw_n_len_sq = dot(raw_n, raw_n);
        let n = select(
            vec3<f32>(0.0, 1.0, 0.0),
            raw_n * inverseSqrt(max(raw_n_len_sq, 0.000001)),
            raw_n_len_sq > 0.000001,
        );
        let ref_up = select(
            vec3<f32>(0.0, 1.0, 0.0),
            vec3<f32>(0.0, 0.0, 1.0),
            abs(n.y) > 0.92,
        );
        let base_t = normalize(cross(ref_up, n));
        let base_b = cross(n, base_t);
        right = base_t * ca - base_b * sa;
        up = base_t * sa + base_b * ca;
        // Slight normal offset paired with hardware depth bias eliminates ground z-fighting.
        base_pos = pos + n * 0.004;
    }

    let world_pos = base_pos
        + right * (corner.x * eff_size.x * 0.5)
        + up * (corner.y * eff_size.y * 0.5);

    var out: QuadOut;
    out.clip_pos = vfx.view_proj * vec4<f32>(world_pos, 1.0);
    out.local_uv = corner;
    out.color = inst.color;
    out.flags = vec2<f32>(inst.normal_mode.w, inst.size_flags.z);
    return out;
}

@fragment
fn fs_quad(in: QuadOut) -> @location(0) vec4<f32> {
    let r = length(in.local_uv);
    if r >= 1.0 {
        discard;
    }

    let is_billboard = in.flags.x > 0.5;
    let is_additive = in.flags.y > 0.5;

    var shape: f32;
    if is_billboard {
        let radial = 1.0 - smoothstep(0.12, 1.0, r);
        shape = select(radial * radial, pow(radial, 1.25), is_additive);
    } else {
        // Firmer soft-edged disc for world-aligned ground scorch/blood/puddle decals.
        shape = 1.0 - smoothstep(0.52, 1.0, r);
    }

    let alpha = clamp(in.color.a * shape, 0.0, 1.0);
    if alpha <= 0.001 {
        discard;
    }
    return vec4<f32>(in.color.rgb, alpha);
}
