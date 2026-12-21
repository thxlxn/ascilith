struct UiUniforms {
    screen_size: vec2<f32>,
    target_is_srgb: u32,
    pad0: u32,
};

@group(0) @binding(0) var<uniform> ui_uni: UiUniforms;
@group(0) @binding(1) var ui_tex: texture_2d<f32>;
@group(0) @binding(2) var ui_sampler: sampler;

struct VertexIn {
    @location(0) pos: vec2<f32>,
    @location(1) uv: vec2<f32>,
    @location(2) color: vec4<f32>,
    @location(3) mode: u32,
};

struct VertexOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
    @location(1) color: vec4<f32>,
    @location(2) @interpolate(flat) mode: u32,
};

fn srgb_to_linear_channel(c: f32) -> f32 {
    if c <= 0.04045 {
        return c / 12.92;
    }
    return pow((c + 0.055) / 1.055, 2.4);
}

fn srgb_to_linear(rgb: vec3<f32>) -> vec3<f32> {
    return vec3<f32>(
        srgb_to_linear_channel(clamp(rgb.r, 0.0, 1.0)),
        srgb_to_linear_channel(clamp(rgb.g, 0.0, 1.0)),
        srgb_to_linear_channel(clamp(rgb.b, 0.0, 1.0)),
    );
}

@vertex
fn vs_main(in: VertexIn) -> VertexOut {
    let vw = max(ui_uni.screen_size.x, 1.0);
    let vh = max(ui_uni.screen_size.y, 1.0);
    let ndc_x = (in.pos.x / vw) * 2.0 - 1.0;
    let ndc_y = 1.0 - (in.pos.y / vh) * 2.0;

    var out: VertexOut;
    out.clip_pos = vec4<f32>(ndc_x, ndc_y, 0.0, 1.0);
    out.uv = in.uv;
    let rgb = select(in.color.rgb, srgb_to_linear(in.color.rgb), ui_uni.target_is_srgb != 0u);
    out.color = vec4<f32>(rgb, clamp(in.color.a, 0.0, 1.0));
    out.mode = in.mode;
    return out;
}

@fragment
fn fs_main(in: VertexOut) -> @location(0) vec4<f32> {
    let tex_val = textureSample(ui_tex, ui_sampler, in.uv);
    var out_col: vec4<f32>;
    if in.mode == 0u {
        out_col = in.color;
    } else if in.mode == 1u {
        out_col = vec4<f32>(in.color.rgb, in.color.a * tex_val.r);
    } else {
        out_col = vec4<f32>(in.color.rgb * tex_val.rgb, in.color.a * tex_val.a);
    }
    if out_col.a <= 0.001 {
        discard;
    }
    return out_col;
}
