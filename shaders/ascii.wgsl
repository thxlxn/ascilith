struct AsciiParams {
    cell_w: u32,
    cell_h: u32,
    ramp_count: u32,
    mode: u32,
    flags: u32,
    time: f32,
    near: f32,
    far: f32,
    glyph_jitter: f32,
    contrast_spike: f32,
    pad0: f32,
    pad1: f32,
};

@group(0) @binding(0) var scene_tex: texture_2d<f32>;
@group(0) @binding(1) var normal_mask_tex: texture_2d<f32>;
@group(0) @binding(2) var depth_tex: texture_depth_2d;
@group(0) @binding(3) var atlas_tex: texture_2d<f32>;
@group(0) @binding(4) var<uniform> params: AsciiParams;

var<private> BAYER4: array<f32, 16> = array<f32, 16>(
     0.0,  8.0,  2.0, 10.0,
    12.0,  4.0, 14.0,  6.0,
     3.0, 11.0,  1.0,  9.0,
    15.0,  7.0, 13.0,  5.0,
);

@vertex
fn vs_main(@builtin(vertex_index) idx: u32) -> @builtin(position) vec4<f32> {
    let x = f32(i32(idx & 1u) * 4 - 1);
    let y = f32(i32(idx & 2u) * 2 - 1);
    return vec4<f32>(x, y, 0.0, 1.0);
}

fn luma(c: vec3<f32>) -> f32 {
    return dot(c, vec3<f32>(0.2126, 0.7152, 0.0722));
}

fn clamp_coord(c: vec2<i32>, max_c: vec2<i32>) -> vec2<i32> {
    return clamp(c, vec2<i32>(0), max_c);
}

fn load_color(c: vec2<i32>, max_c: vec2<i32>) -> vec3<f32> {
    return textureLoad(scene_tex, clamp_coord(c, max_c), 0).rgb;
}

fn load_cell_color(c: vec2<i32>, cell_min: vec2<i32>, cell_max: vec2<i32>) -> vec3<f32> {
    return textureLoad(scene_tex, clamp(c, cell_min, cell_max), 0).rgb;
}

fn load_nm(c: vec2<i32>, max_c: vec2<i32>) -> vec4<f32> {
    return textureLoad(normal_mask_tex, clamp_coord(c, max_c), 0);
}

fn linear_depth(d: f32) -> f32 {
    let near_p = params.near;
    let far_p = params.far;
    return (near_p * far_p) / max(far_p - d * (far_p - near_p), 0.0001);
}

fn load_depth(c: vec2<i32>, max_c: vec2<i32>) -> f32 {
    return linear_depth(textureLoad(depth_tex, clamp_coord(c, max_c), 0));
}

fn hash21(p: vec2<f32>) -> f32 {
    let q = fract(p * vec2<f32>(123.34, 456.21));
    let d = dot(q, q + vec2<f32>(45.32));
    return fract((q.x + q.y) * d);
}

fn bayer_dither(cell_id: vec2<u32>) -> f32 {
    let idx = (cell_id.y & 3u) * 4u + (cell_id.x & 3u);
    return (BAYER4[idx] + 0.5) / 16.0;
}

@fragment
fn fs_main(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
    let dims = textureDimensions(scene_tex);
    let max_c = vec2<i32>(dims) - vec2<i32>(1);
    let px = vec2<u32>(pos.xy);
    let px_i = clamp_coord(vec2<i32>(px), max_c);

    if params.mode == 2u {
        return vec4<f32>(load_color(px_i, max_c), 1.0);
    }

    let fog_on = (params.flags & 1u) != 0u;
    let edges_on = (params.flags & 2u) != 0u;

    let cell_size = vec2<u32>(params.cell_w, params.cell_h);
    let cell_id = px / cell_size;
    let cell_f = vec2<f32>(cell_id);
    let center = vec2<i32>(cell_id * cell_size + cell_size / 2u);

    let q = max(vec2<i32>(cell_size / 4u), vec2<i32>(1));
    let qx_odd = q.x | 1;
    let qx_even = select(q.x, q.x + 1, (q.x & 1) != 0);
    let qy_odd = q.y | 1;
    let qy_even = select(q.y, q.y + 1, (q.y & 1) != 0);
    let cell_min = clamp_coord(vec2<i32>(cell_id * cell_size), max_c);
    let cell_max = clamp_coord(vec2<i32>(cell_id * cell_size + cell_size) - vec2<i32>(1), max_c);
    let c0 = load_cell_color(center, cell_min, cell_max);
    let c1 = load_cell_color(center + vec2<i32>(-qx_odd, -qy_odd), cell_min, cell_max);
    let c2 = load_cell_color(center + vec2<i32>( qx_odd, -qy_even), cell_min, cell_max);
    let c3 = load_cell_color(center + vec2<i32>(-qx_even,  qy_odd), cell_min, cell_max);
    let c4 = load_cell_color(center + vec2<i32>( qx_even,  qy_even), cell_min, cell_max);

    let avg_col = (c0 * 2.0 + c1 + c2 + c3 + c4) / 6.0;
    let peak_col = max(c0, max(max(c1, c2), max(c3, c4)));
    var cell_color = mix(avg_col, peak_col, 0.30);

    let cell_nm = load_nm(center, max_c);
    let cell_d = load_depth(center, max_c);
    let cell_fog = cell_nm.a;

    let cell_step = vec2<i32>(cell_size);
    let n_l = load_nm(center + vec2<i32>(-cell_step.x, 0), max_c).rgb * 2.0 - 1.0;
    let n_r = load_nm(center + vec2<i32>( cell_step.x, 0), max_c).rgb * 2.0 - 1.0;
    let n_t = load_nm(center + vec2<i32>(0, -cell_step.y), max_c).rgb * 2.0 - 1.0;
    let n_b = load_nm(center + vec2<i32>(0,  cell_step.y), max_c).rgb * 2.0 - 1.0;

    let d_l = load_depth(center + vec2<i32>(-cell_step.x, 0), max_c);
    let d_r = load_depth(center + vec2<i32>( cell_step.x, 0), max_c);
    let d_t = load_depth(center + vec2<i32>(0, -cell_step.y), max_c);
    let d_b = load_depth(center + vec2<i32>(0,  cell_step.y), max_c);

    let n_diff_x = length(n_r - n_l);
    let n_diff_y = length(n_b - n_t);
    let normal_edge = smoothstep(0.30, 0.85, max(n_diff_x, n_diff_y));

    let inv_d = 1.0 / max(cell_d, 0.5);
    let d_diff_x = abs(d_r - d_l) * inv_d;
    let d_diff_y = abs(d_b - d_t) * inv_d;
    let depth_edge = smoothstep(0.07, 0.24, max(d_diff_x, d_diff_y));

    let min_d = min(cell_d, min(min(d_l, d_r), min(d_t, d_b)));
    let is_fg = select(0.0, 1.0, cell_d <= min_d + 0.35);
    let geom_edge = max(normal_edge, depth_edge * is_fg);

    if params.mode == 3u {
        return vec4<f32>(depth_edge * is_fg, cell_fog, normal_edge, 1.0);
    }

    let contrast_k = 1.0 + max(params.contrast_spike, 0.0) * 1.10;
    let edge_boost = select(0.0, geom_edge * 0.28 * contrast_k * (1.0 - cell_fog * 0.85), edges_on);
    cell_color *= (1.0 + edge_boost);

    let cell_luma = luma(cell_color);
    let adj = max(cell_luma - 0.004, 0.0);
    var tone = pow(adj / (0.38 + adj), 0.64);
    if params.contrast_spike > 0.0001 {
        let spike = 1.0 + params.contrast_spike * 0.65;
        tone = clamp((tone - 0.35) * spike + 0.35, 0.0, 1.0);
    }
    let hot = smoothstep(0.24, 0.95, cell_luma);

    let max_ramp = f32(params.ramp_count - 1u);
    let continuous_idx = tone * 1.12 * max_ramp;
    let ordered = floor(continuous_idx + bayer_dither(cell_id));
    let varied = clamp(continuous_idx + (hash21(cell_f) - 0.5) * 1.7, 0.0, max_ramp);
    let blend_v = smoothstep(1.8, 3.6, continuous_idx);
    let j_step = floor(params.time * 18.0);
    var glyph_f = mix(ordered, varied, blend_v);
    if params.glyph_jitter > 0.0001 {
        let j_rand = hash21(cell_f + vec2<f32>(j_step * 0.37, j_step * 0.71)) - 0.5;
        glyph_f += j_rand * params.glyph_jitter * 6.0;
    }
    let glyph_idx = u32(clamp(glyph_f, 0.0, max_ramp));

    let fog_dim = select(1.0, mix(1.0, 0.72, smoothstep(0.55, 1.0, cell_fog)), fog_on);
    let ink = cell_color * mix(1.85, 2.40, hot) * fog_dim;
    let backdrop = cell_color * mix(0.26, 0.06, hot) * mix(1.0, 0.45, cell_fog);

    var local = px % cell_size;
    if params.glyph_jitter > 0.0001 {
        let row_seed = hash21(vec2<f32>(f32(cell_id.y), j_step * 1.31));
        if row_seed > 0.65 {
            let shift_f = (hash21(vec2<f32>(f32(cell_id.x), j_step)) - 0.5)
                * 2.0
                * params.glyph_jitter
                * f32(params.cell_w)
                * 0.35;
            let max_lx = i32(params.cell_w) - 1;
            local.x = u32(clamp(i32(local.x) + i32(round(shift_f)), 0, max_lx));
        }
    }
    let atlas_coord = vec2<i32>(i32(glyph_idx * params.cell_w + local.x), i32(local.y));
    let mask = textureLoad(atlas_tex, atlas_coord, 0).r;

    if params.mode == 1u {
        return vec4<f32>(ink * mask, 1.0);
    }

    return vec4<f32>(mix(backdrop, ink, mask), 1.0);
}