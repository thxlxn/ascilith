struct SkinnedInstance {
    model: mat4x4<f32>,
    tint: vec4<f32>,
    joint_offset: u32,
    joint_count: u32,
    pad0: u32,
    pad1: u32,
};

@group(0) @binding(0) var<uniform> shadow_vp: mat4x4<f32>;
@group(1) @binding(0) var<storage, read> skinned_instances: array<SkinnedInstance>;
@group(1) @binding(1) var<storage, read> joint_palette: array<mat4x4<f32>>;

fn palette_joint(inst: SkinnedInstance, j: u32) -> mat4x4<f32> {
    return joint_palette[inst.joint_offset + min(j, max(inst.joint_count, 1u) - 1u)];
}

struct StaticVertexIn {
    @location(0) position: vec3<f32>,
};

struct PropShadowVertexIn {
    @location(0) position: vec3<f32>,
    @location(3) model_0: vec4<f32>,
    @location(4) model_1: vec4<f32>,
    @location(5) model_2: vec4<f32>,
    @location(6) model_3: vec4<f32>,
};

struct SkinnedVertexIn {
    @location(0) position: vec3<f32>,
    @location(3) joints: vec4<u32>,
    @location(4) weights: vec4<f32>,
};

@vertex
fn vs_static(in: StaticVertexIn) -> @builtin(position) vec4<f32> {
    return shadow_vp * vec4<f32>(in.position, 1.0);
}

@vertex
fn vs_prop(in: PropShadowVertexIn) -> @builtin(position) vec4<f32> {
    let model = mat4x4<f32>(in.model_0, in.model_1, in.model_2, in.model_3);
    let world_pos = model * vec4<f32>(in.position, 1.0);
    return shadow_vp * world_pos;
}

@vertex
fn vs_skinned(in: SkinnedVertexIn, @builtin(instance_index) instance_idx: u32) -> @builtin(position) vec4<f32> {
    let inst = skinned_instances[instance_idx];
    let w_sum = in.weights.x + in.weights.y + in.weights.z + in.weights.w;
    var skin_mat = mat4x4<f32>(
        vec4<f32>(1.0, 0.0, 0.0, 0.0),
        vec4<f32>(0.0, 1.0, 0.0, 0.0),
        vec4<f32>(0.0, 0.0, 1.0, 0.0),
        vec4<f32>(0.0, 0.0, 0.0, 1.0),
    );
    if w_sum > 0.0001 {
        skin_mat = (
            in.weights.x * palette_joint(inst, in.joints.x) +
            in.weights.y * palette_joint(inst, in.joints.y) +
            in.weights.z * palette_joint(inst, in.joints.z) +
            in.weights.w * palette_joint(inst, in.joints.w)
        ) * (1.0 / w_sum);
    }
    let world_pos = (inst.model * skin_mat) * vec4<f32>(in.position, 1.0);
    return shadow_vp * world_pos;
}