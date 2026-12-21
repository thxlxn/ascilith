use crate::prop::{build_gltf_materials, GltfMaterialSet, PropBounds, PropMaterial};
use bytemuck::{Pod, Zeroable};
use glam::{Mat4, Quat, Vec3};
use gltf::animation::Interpolation;
use std::ops::Range;
use std::path::Path;
use wgpu::util::DeviceExt;

/// Maximum number of joint matrices supported per [`SkinnedModel`] palette.
pub const MAX_JOINTS: usize = 128;

/// Vertex format for GPU-skinned meshes rendered by `character.wgsl`.
#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
pub struct SkinnedVertex {
    /// Bind-pose position.
    pub position: [f32; 3],
    /// Bind-pose normal.
    pub normal: [f32; 3],
    /// Texture coordinates.
    pub uv: [f32; 2],
    /// Up to four joint palette indices influencing this vertex.
    pub joints: [u32; 4],
    /// Blend weights corresponding to [`Self::joints`].
    pub weights: [f32; 4],
}

impl SkinnedVertex {
    /// `wgpu` vertex buffer layout matching `character.wgsl` locations `0..=4`.
    pub const LAYOUT: wgpu::VertexBufferLayout<'static> = wgpu::VertexBufferLayout {
        array_stride: size_of::<Self>() as wgpu::BufferAddress,
        step_mode: wgpu::VertexStepMode::Vertex,
        attributes: &wgpu::vertex_attr_array![
            0 => Float32x3,
            1 => Float32x3,
            2 => Float32x2,
            3 => Uint32x4,
            4 => Float32x4,
        ],
    };
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
pub(crate) struct SkinnedInstanceGpu {
    pub model: [[f32; 4]; 4],
    pub tint: [f32; 4],
    pub joint_offset: u32,
    pub joint_count: u32,
    pub _pad: [u32; 2],
}

impl SkinnedInstanceGpu {
    pub fn new(model: Mat4, tint: Vec3, joint_offset: u32, joint_count: u32) -> Self {
        Self {
            model: model.to_cols_array_2d(),
            tint: [tint.x, tint.y, tint.z, 1.0],
            joint_offset,
            joint_count,
            _pad: [0; 2],
        }
    }
}

struct NodeData {
    name: String,
    base_matrix: Mat4,
    base_t: Vec3,
    base_r: Quat,
    base_s: Vec3,
    children: Vec<usize>,
}

struct PaletteEntry {
    node: usize,
    inv_bind: Mat4,
}

enum ChannelValues {
    Translations(Vec<Vec3>),
    Rotations(Vec<Quat>),
    Scales(Vec<Vec3>),
}

struct AnimChannel {
    target_node: usize,
    interpolation: Interpolation,
    times: Vec<f32>,
    values: ChannelValues,
}

/// Named skeletal animation clip loaded from a glTF asset.
pub struct AnimClip {
    /// Clip name from the glTF file (or synthesized `clip_N`).
    pub name: String,
    /// Total duration of the clip in seconds.
    pub duration: f32,
    channels: Vec<AnimChannel>,
}

pub(crate) struct Skeleton {
    nodes: Vec<NodeData>,
    roots: Vec<usize>,
    palette: Vec<PaletteEntry>,
    clips: Vec<AnimClip>,
    bounds_pad: f32,
}

pub(crate) struct SkinnedPrimitive {
    pub index_start: u32,
    pub index_count: u32,
    pub material_index: usize,
}

pub(crate) struct SkinnedSubmesh {
    pub name: String,
    pub mesh_name: String,
    #[allow(dead_code)]
    pub node: usize,
    pub primitives: Range<usize>,
}

/// Reusable per-entity skeletal pose scratch and evaluated joint palette.
/// After the first evaluation for a given model, subsequent evaluations perform
/// zero heap allocations.
#[derive(Clone, Default)]
pub struct SkinnedPose {
    t: Vec<Vec3>,
    r: Vec<Quat>,
    s: Vec<Vec3>,
    touched: Vec<bool>,
    prev_t: Vec<Vec3>,
    prev_r: Vec<Quat>,
    prev_s: Vec<Vec3>,
    prev_touched: Vec<bool>,
    locals: Vec<Mat4>,
    globals: Vec<Mat4>,
    stack: Vec<(usize, Mat4)>,
    joint_globals: Vec<Mat4>,
    palette: Vec<Mat4>,
    local_bounds: PropBounds,
}

impl SkinnedPose {
    /// Creates an empty pose buffer ready to be populated by [`SkinnedModel::evaluate_pose`].
    pub fn new() -> Self {
        Self::default()
    }

    fn ensure_size(&mut self, node_count: usize, palette_len: usize) {
        if self.t.len() != node_count {
            self.t.resize(node_count, Vec3::ZERO);
            self.r.resize(node_count, Quat::IDENTITY);
            self.s.resize(node_count, Vec3::ONE);
            self.touched.resize(node_count, false);
            self.prev_t.resize(node_count, Vec3::ZERO);
            self.prev_r.resize(node_count, Quat::IDENTITY);
            self.prev_s.resize(node_count, Vec3::ONE);
            self.prev_touched.resize(node_count, false);
            self.locals.resize(node_count, Mat4::IDENTITY);
            self.globals.resize(node_count, Mat4::IDENTITY);
        }
        if self.stack.capacity() < node_count {
            self.stack.reserve(node_count - self.stack.len());
        }
        if self.joint_globals.len() != palette_len {
            self.joint_globals.resize(palette_len, Mat4::IDENTITY);
            self.palette.resize(palette_len, Mat4::IDENTITY);
        }
    }

    /// Number of evaluated joints in this pose.
    pub fn joint_count(&self) -> usize {
        self.palette.len()
    }

    /// Returns `true` after the pose has been evaluated at least once.
    pub fn is_evaluated(&self) -> bool {
        !self.palette.is_empty()
    }

    /// Model-space transform of a palette joint. Includes any bone scale.
    pub fn joint_model_matrix(&self, joint_idx: usize) -> Mat4 {
        self.joint_globals
            .get(joint_idx)
            .copied()
            .unwrap_or(Mat4::IDENTITY)
    }

    /// World-space transform of a palette joint for the given instance transform.
    /// Includes any bone scale inherited from the skeleton or instance transform.
    pub fn joint_world_matrix(&self, instance_transform: Mat4, joint_idx: usize) -> Mat4 {
        instance_transform * self.joint_model_matrix(joint_idx)
    }

    /// Conservative local-space bounding box around the evaluated skeleton.
    pub fn local_bounds(&self) -> PropBounds {
        self.local_bounds
    }

    pub(crate) fn palette(&self) -> &[Mat4] {
        &self.palette
    }
}

/// Per-entity draw parameters referencing a shared [`SkinnedPose`].
#[derive(Copy, Clone)]
pub struct SkinnedInstance<'a> {
    /// World-space transform matrix.
    pub transform: Mat4,
    /// Evaluated pose scratch buffer matching the batch's [`SkinnedModel`].
    pub pose: &'a SkinnedPose,
    /// 64-bit visibility mask selecting which submeshes to draw.
    pub submesh_mask: u64,
    /// Whether this instance writes into dynamic shadow maps.
    pub cast_shadows: bool,
    /// Linear RGB color tint multiplied with material albedo.
    pub tint: Vec3,
}

impl<'a> SkinnedInstance<'a> {
    /// Creates a visible, shadow-casting instance with neutral tint.
    pub fn new(transform: Mat4, pose: &'a SkinnedPose) -> Self {
        Self {
            transform,
            pose,
            submesh_mask: u64::MAX,
            cast_shadows: true,
            tint: Vec3::ONE,
        }
    }

    /// Sets the 64-bit submesh visibility mask.
    pub fn with_submesh_mask(mut self, submesh_mask: u64) -> Self {
        self.submesh_mask = submesh_mask;
        self
    }

    /// Enables or disables dynamic shadow casting for this instance.
    pub fn with_cast_shadows(mut self, cast_shadows: bool) -> Self {
        self.cast_shadows = cast_shadows;
        self
    }

    /// Sets the linear RGB albedo tint.
    pub fn with_tint(mut self, tint: Vec3) -> Self {
        self.tint = tint;
        self
    }
}

/// Batch of [`SkinnedInstance`]s sharing a single [`SkinnedModel`].
#[derive(Copy, Clone)]
pub struct SkinnedBatch<'a> {
    /// Shared GPU skinned asset.
    pub model: &'a SkinnedModel,
    /// Instance slice drawn with `model`.
    pub instances: &'a [SkinnedInstance<'a>],
    /// Maximum camera cull distance for instances in this batch.
    pub max_distance: f32,
}

impl<'a> SkinnedBatch<'a> {
    /// Creates an uncapped draw batch for `model` and `instances`.
    pub fn new(model: &'a SkinnedModel, instances: &'a [SkinnedInstance<'a>]) -> Self {
        Self {
            model,
            instances,
            max_distance: f32::INFINITY,
        }
    }

    /// Sets the maximum camera cull distance for this batch.
    pub fn with_max_distance(mut self, max_distance: f32) -> Self {
        self.max_distance = if max_distance.is_nan() {
            f32::INFINITY
        } else {
            max_distance.max(0.0)
        };
        self
    }
}

/// Immutable shared GPU skeletal asset. Pair with per-entity [`SkinnedPose`]
/// instances and submit via [`SkinnedBatch`] to draw many characters with GPU instancing.
pub struct SkinnedModel {
    pub(crate) vertex_buffer: wgpu::Buffer,
    pub(crate) index_buffer: wgpu::Buffer,
    pub(crate) primitives: Vec<SkinnedPrimitive>,
    pub(crate) submeshes: Vec<SkinnedSubmesh>,
    pub(crate) materials: Vec<PropMaterial>,
    skeleton: Skeleton,
    name: String,
    rest_bounds: PropBounds,
    vertex_count: u32,
}

struct ParsedSkinned {
    skeleton: Skeleton,
    vertices: Vec<SkinnedVertex>,
    indices: Vec<u32>,
    primitives: Vec<SkinnedPrimitive>,
    submeshes: Vec<SkinnedSubmesh>,
    rest_bounds: PropBounds,
}

fn safe_quat(q: [f32; 4]) -> Quat {
    let quat = Quat::from_xyzw(q[0], q[1], q[2], q[3]);
    let len_sq = quat.length_squared();
    if len_sq.is_finite() && len_sq > 1e-12 {
        quat / len_sq.sqrt()
    } else {
        Quat::IDENTITY
    }
}

fn find_keyframe(times: &[f32], t: f32) -> (usize, usize, f32) {
    if times.len() <= 1 || t <= times[0] {
        return (0, 0, 0.0);
    }
    let last = times.len() - 1;
    if t >= times[last] {
        return (last, last, 0.0);
    }
    let i1 = times.partition_point(|&kt| kt <= t).clamp(1, last);
    let i0 = i1 - 1;
    let span = (times[i1] - times[i0]).max(1e-6);
    (i0, i1, (t - times[i0]) / span)
}

fn sample_vec3(vals: &[Vec3], times: &[f32], t: f32, interp: Interpolation) -> Vec3 {
    if vals.is_empty() {
        return Vec3::ZERO;
    }
    let (i0, i1, alpha) = find_keyframe(times, t);
    let (stride, off) = if interp == Interpolation::CubicSpline {
        (3, 1)
    } else {
        (1, 0)
    };
    let a = vals[(i0 * stride + off).min(vals.len() - 1)];
    let b = vals[(i1 * stride + off).min(vals.len() - 1)];
    a.lerp(b, alpha)
}

fn sample_quat(vals: &[Quat], times: &[f32], t: f32, interp: Interpolation) -> Quat {
    if vals.is_empty() {
        return Quat::IDENTITY;
    }
    let (i0, i1, alpha) = find_keyframe(times, t);
    let (stride, off) = if interp == Interpolation::CubicSpline {
        (3, 1)
    } else {
        (1, 0)
    };
    let a = vals[(i0 * stride + off).min(vals.len() - 1)];
    let b = vals[(i1 * stride + off).min(vals.len() - 1)];
    a.slerp(b, alpha)
}

fn sample_clip_into(
    nodes: &[NodeData],
    clip: Option<&AnimClip>,
    anim_time: f32,
    t_out: &mut [Vec3],
    r_out: &mut [Quat],
    s_out: &mut [Vec3],
    touched_out: &mut [bool],
) {
    let n = nodes.len();
    for i in 0..n {
        t_out[i] = nodes[i].base_t;
        r_out[i] = nodes[i].base_r;
        s_out[i] = nodes[i].base_s;
        touched_out[i] = false;
    }

    let Some(clip) = clip else {
        return;
    };

    let t = if clip.duration > 0.0001 {
        anim_time.rem_euclid(clip.duration)
    } else {
        0.0
    };

    for ch in &clip.channels {
        if ch.target_node >= n {
            continue;
        }
        touched_out[ch.target_node] = true;
        match &ch.values {
            ChannelValues::Translations(v) => {
                t_out[ch.target_node] = sample_vec3(v, &ch.times, t, ch.interpolation);
            }
            ChannelValues::Rotations(v) => {
                r_out[ch.target_node] = sample_quat(v, &ch.times, t, ch.interpolation);
            }
            ChannelValues::Scales(v) => {
                s_out[ch.target_node] = sample_vec3(v, &ch.times, t, ch.interpolation);
            }
        }
    }
}

fn match_name<'a, I>(names: I, needle: &str) -> Option<usize>
where
    I: Iterator<Item = &'a str> + Clone,
{
    if needle.is_empty() {
        return None;
    }
    let needle_lower = needle.to_ascii_lowercase();
    let mut suffix_hit = None;
    let mut contains_hit = None;
    for (idx, name) in names.enumerate() {
        if name.is_empty() {
            continue;
        }
        let lower = name.to_ascii_lowercase();
        if lower == needle_lower {
            return Some(idx);
        }
        if suffix_hit.is_none() && lower.ends_with(&needle_lower) {
            suffix_hit = Some(idx);
        }
        if contains_hit.is_none() && lower.contains(&needle_lower) {
            contains_hit = Some(idx);
        }
    }
    suffix_hit.or(contains_hit)
}

impl Skeleton {
    fn joint_name(&self, idx: usize) -> Option<&str> {
        let entry = self.palette.get(idx)?;
        if entry.node < self.nodes.len() {
            Some(self.nodes[entry.node].name.as_str())
        } else {
            Some("")
        }
    }

    fn find_joint(&self, needle: &str) -> Option<usize> {
        let names = self.palette.iter().map(|e| {
            if e.node < self.nodes.len() {
                self.nodes[e.node].name.as_str()
            } else {
                ""
            }
        });
        match_name(names, needle)
    }

    fn evaluate(
        &self,
        clip_index: usize,
        anim_time: f32,
        prev_clip: Option<(usize, f32)>,
        blend: f32,
        pose: &mut SkinnedPose,
    ) {
        let n = self.nodes.len();
        pose.ensure_size(n, self.palette.len());

        sample_clip_into(
            &self.nodes,
            self.clips.get(clip_index),
            anim_time,
            &mut pose.t,
            &mut pose.r,
            &mut pose.s,
            &mut pose.touched,
        );

        let alpha = blend.clamp(0.0, 1.0);
        if let Some((prev_idx, prev_time)) = prev_clip
            && alpha < 0.999
        {
            sample_clip_into(
                &self.nodes,
                self.clips.get(prev_idx),
                prev_time,
                &mut pose.prev_t,
                &mut pose.prev_r,
                &mut pose.prev_s,
                &mut pose.prev_touched,
            );
            for i in 0..n {
                if pose.touched[i] || pose.prev_touched[i] {
                    let t = pose.prev_t[i].lerp(pose.t[i], alpha);
                    let r = pose.prev_r[i].slerp(pose.r[i], alpha);
                    let s = pose.prev_s[i].lerp(pose.s[i], alpha);
                    pose.locals[i] = Mat4::from_scale_rotation_translation(s, r, t);
                } else {
                    pose.locals[i] = self.nodes[i].base_matrix;
                }
            }
        } else {
            for i in 0..n {
                pose.locals[i] = if pose.touched[i] {
                    Mat4::from_scale_rotation_translation(pose.s[i], pose.r[i], pose.t[i])
                } else {
                    self.nodes[i].base_matrix
                };
            }
        }

        pose.globals.fill(Mat4::IDENTITY);
        pose.stack.clear();
        for &r in &self.roots {
            pose.stack.push((r, Mat4::IDENTITY));
        }

        while let Some((idx, parent_m)) = pose.stack.pop() {
            if idx >= n {
                continue;
            }
            let g = parent_m * pose.locals[idx];
            pose.globals[idx] = g;
            for &child in &self.nodes[idx].children {
                pose.stack.push((child, g));
            }
        }

        let mut bmin = Vec3::splat(f32::INFINITY);
        let mut bmax = Vec3::splat(f32::NEG_INFINITY);
        for (i, entry) in self.palette.iter().enumerate() {
            let g = if entry.node < n {
                pose.globals[entry.node]
            } else {
                Mat4::IDENTITY
            };
            pose.joint_globals[i] = g;
            pose.palette[i] = g * entry.inv_bind;
            let p = g.w_axis.truncate();
            bmin = bmin.min(p);
            bmax = bmax.max(p);
        }
        if !(bmin.is_finite() && bmax.is_finite()) {
            bmin = Vec3::ZERO;
            bmax = Vec3::ZERO;
        }
        let pad = Vec3::splat(self.bounds_pad);
        pose.local_bounds = PropBounds {
            min: bmin - pad,
            max: bmax + pad,
        };
    }
}

fn parse_gltf(
    doc: &gltf::Document,
    buffers: &[gltf::buffer::Data],
    label: &str,
) -> Result<ParsedSkinned, String> {
    let mut nodes: Vec<NodeData> = Vec::with_capacity(doc.nodes().len());
    for node in doc.nodes() {
        let (t, r, s) = node.transform().decomposed();
        let base_matrix = Mat4::from_cols_array_2d(&node.transform().matrix());
        nodes.push(NodeData {
            name: node.name().unwrap_or("").to_string(),
            base_matrix,
            base_t: Vec3::from_array(t),
            base_r: safe_quat(r),
            base_s: Vec3::from_array(s),
            children: node.children().map(|c| c.index()).collect(),
        });
    }

    let roots: Vec<usize> = doc
        .default_scene()
        .or_else(|| doc.scenes().next())
        .map(|sc| sc.nodes().map(|n| n.index()).collect())
        .unwrap_or_else(|| if nodes.is_empty() { vec![] } else { vec![0] });

    let mut palette: Vec<PaletteEntry> = Vec::new();
    let mut skin_offsets: Vec<usize> = Vec::with_capacity(doc.skins().len());
    for skin in doc.skins() {
        skin_offsets.push(palette.len());
        let joint_nodes: Vec<usize> = skin.joints().map(|j| j.index()).collect();
        let reader = skin.reader(|b| Some(buffers[b.index()].0.as_slice()));
        let inv_binds: Vec<Mat4> = reader
            .read_inverse_bind_matrices()
            .map(|it| it.map(|m| Mat4::from_cols_array_2d(&m)).collect())
            .unwrap_or_else(|| vec![Mat4::IDENTITY; joint_nodes.len()]);
        for (j, node_idx) in joint_nodes.into_iter().enumerate() {
            palette.push(PaletteEntry {
                node: node_idx,
                inv_bind: inv_binds.get(j).copied().unwrap_or(Mat4::IDENTITY),
            });
        }
    }

    let mut reachable = vec![false; nodes.len()];
    let mut stack = roots.clone();
    while let Some(idx) = stack.pop() {
        if idx >= nodes.len() || reachable[idx] {
            continue;
        }
        reachable[idx] = true;
        for &child in &nodes[idx].children {
            stack.push(child);
        }
    }

    let has_reachable_mesh = doc
        .nodes()
        .any(|node| node.mesh().is_some() && reachable.get(node.index()).copied().unwrap_or(false));

    let default_mat_idx = doc.materials().len();
    let mut vertices = Vec::new();
    let mut indices = Vec::new();
    let mut primitives = Vec::new();
    let mut submeshes = Vec::new();

    for node in doc.nodes() {
        let Some(mesh) = node.mesh() else {
            continue;
        };
        if has_reachable_mesh && !reachable.get(node.index()).copied().unwrap_or(false) {
            continue;
        }

        let rigid_joint = if let Some(skin) = node.skin() {
            let _ = skin;
            None
        } else {
            let idx = palette.len();
            palette.push(PaletteEntry {
                node: node.index(),
                inv_bind: Mat4::IDENTITY,
            });
            Some(idx as u32)
        };

        let skin_offset = node
            .skin()
            .and_then(|s| skin_offsets.get(s.index()).copied())
            .unwrap_or(0) as u32;

        let prim_start = primitives.len();
        for prim in mesh.primitives() {
            if prim.mode() != gltf::mesh::Mode::Triangles {
                continue;
            }
            let reader = prim.reader(|b| Some(buffers[b.index()].0.as_slice()));
            let Some(positions) = reader.read_positions() else {
                continue;
            };
            let pos_vec: Vec<[f32; 3]> = positions.collect();
            if pos_vec.is_empty() {
                continue;
            }
            let count = pos_vec.len();

            let norm_vec: Vec<[f32; 3]> = reader
                .read_normals()
                .map(|it| it.collect())
                .unwrap_or_else(|| vec![[0.0, 1.0, 0.0]; count]);

            let uv_vec: Vec<[f32; 2]> = reader
                .read_tex_coords(0)
                .map(|tc| tc.into_f32().collect())
                .unwrap_or_else(|| vec![[0.0, 0.0]; count]);

            let (joints_vec, weights_vec) = if let Some(rj) = rigid_joint {
                (
                    vec![[rj, 0, 0, 0]; count],
                    vec![[1.0, 0.0, 0.0, 0.0]; count],
                )
            } else {
                let j_vec = reader
                    .read_joints(0)
                    .map(|j| {
                        j.into_u16()
                            .map(|a| {
                                [
                                    skin_offset + a[0] as u32,
                                    skin_offset + a[1] as u32,
                                    skin_offset + a[2] as u32,
                                    skin_offset + a[3] as u32,
                                ]
                            })
                            .collect()
                    })
                    .unwrap_or_else(|| vec![[skin_offset; 4]; count]);
                let w_vec = reader
                    .read_weights(0)
                    .map(|w| w.into_f32().collect())
                    .unwrap_or_else(|| vec![[1.0, 0.0, 0.0, 0.0]; count]);
                (j_vec, w_vec)
            };

            let base = vertices.len() as u32;
            let idx_start = indices.len() as u32;
            for i in 0..count {
                vertices.push(SkinnedVertex {
                    position: pos_vec[i],
                    normal: norm_vec[i],
                    uv: uv_vec[i],
                    joints: joints_vec[i],
                    weights: weights_vec[i],
                });
            }

            if let Some(idx_reader) = reader.read_indices() {
                indices.extend(idx_reader.into_u32().map(|idx| base + idx));
            } else {
                indices.extend(base..base + count as u32);
            }

            let idx_count = indices.len() as u32 - idx_start;
            if idx_count == 0 {
                vertices.truncate(base as usize);
                continue;
            }

            let material_index = prim.material().index().unwrap_or(default_mat_idx);
            primitives.push(SkinnedPrimitive {
                index_start: idx_start,
                index_count: idx_count,
                material_index,
            });
        }

        if primitives.len() > prim_start {
            let sub_idx = submeshes.len();
            let mesh_name = mesh.name().unwrap_or("").to_string();
            let name = match node.name() {
                Some(n) if !n.is_empty() => n.to_string(),
                _ if !mesh_name.is_empty() => mesh_name.clone(),
                _ => format!("submesh_{sub_idx}"),
            };
            submeshes.push(SkinnedSubmesh {
                name,
                mesh_name,
                node: node.index(),
                primitives: prim_start..primitives.len(),
            });
        }
    }

    if palette.is_empty() {
        palette.push(PaletteEntry {
            node: usize::MAX,
            inv_bind: Mat4::IDENTITY,
        });
    }
    if palette.len() > MAX_JOINTS {
        eprintln!(
            "Warning: {label} has {} palette entries (max {MAX_JOINTS}); extra entries will be clamped.",
            palette.len()
        );
        palette.truncate(MAX_JOINTS);
    }
    let max_j = (palette.len() - 1) as u32;
    for v in &mut vertices {
        for j in &mut v.joints {
            *j = (*j).min(max_j);
        }
    }

    if submeshes.len() > 64 {
        eprintln!(
            "Warning: {label} has {} submeshes (>64); submeshes 63 and up share mask bit 63.",
            submeshes.len()
        );
    }

    let mut clips = Vec::new();
    for (idx, anim) in doc.animations().enumerate() {
        let mut channels = Vec::new();
        let mut duration: f32 = 0.0;
        for ch in anim.channels() {
            let reader = ch.reader(|b| Some(buffers[b.index()].0.as_slice()));
            let Some(inputs) = reader.read_inputs() else {
                continue;
            };
            let times: Vec<f32> = inputs.collect();
            if times.is_empty() {
                continue;
            }
            duration = duration.max(*times.last().unwrap());

            let Some(outputs) = reader.read_outputs() else {
                continue;
            };
            let values = match outputs {
                gltf::animation::util::ReadOutputs::Translations(it) => {
                    let v: Vec<Vec3> = it.map(Vec3::from_array).collect();
                    if v.is_empty() {
                        continue;
                    }
                    ChannelValues::Translations(v)
                }
                gltf::animation::util::ReadOutputs::Rotations(rots) => {
                    let v: Vec<Quat> = rots.into_f32().map(safe_quat).collect();
                    if v.is_empty() {
                        continue;
                    }
                    ChannelValues::Rotations(v)
                }
                gltf::animation::util::ReadOutputs::Scales(it) => {
                    let v: Vec<Vec3> = it.map(Vec3::from_array).collect();
                    if v.is_empty() {
                        continue;
                    }
                    ChannelValues::Scales(v)
                }
                gltf::animation::util::ReadOutputs::MorphTargetWeights(_) => continue,
            };

            channels.push(AnimChannel {
                target_node: ch.target().node().index(),
                interpolation: ch.sampler().interpolation(),
                times,
                values,
            });
        }
        let name = anim
            .name()
            .map(str::to_string)
            .unwrap_or_else(|| format!("clip_{idx}"));
        clips.push(AnimClip {
            name,
            duration,
            channels,
        });
    }

    let mut skeleton = Skeleton {
        nodes,
        roots,
        palette,
        clips,
        bounds_pad: 0.0,
    };

    let mut pose = SkinnedPose::new();
    skeleton.evaluate(usize::MAX, 0.0, None, 1.0, &mut pose);

    let mut rest_min = Vec3::splat(f32::INFINITY);
    let mut rest_max = Vec3::splat(f32::NEG_INFINITY);
    let mut pad = 0.0_f32;
    for v in &vertices {
        let w = v.weights;
        let w_sum = w[0] + w[1] + w[2] + w[3];
        let skin_mat = if w_sum > 1e-4 {
            (pose.palette[v.joints[0] as usize] * w[0]
                + pose.palette[v.joints[1] as usize] * w[1]
                + pose.palette[v.joints[2] as usize] * w[2]
                + pose.palette[v.joints[3] as usize] * w[3])
                * (1.0 / w_sum)
        } else {
            Mat4::IDENTITY
        };
        let p = skin_mat.transform_point3(Vec3::from_array(v.position));
        rest_min = rest_min.min(p);
        rest_max = rest_max.max(p);

        let mut best_k = 0usize;
        for k in 1..4 {
            if w[k] > w[best_k] {
                best_k = k;
            }
        }
        let primary = v.joints[best_k] as usize;
        let j_pos = pose.joint_globals[primary].w_axis.truncate();
        pad = pad.max(p.distance(j_pos));
    }

    let rest_bounds = if vertices.is_empty() || !(rest_min.is_finite() && rest_max.is_finite()) {
        PropBounds::default()
    } else {
        PropBounds {
            min: rest_min,
            max: rest_max,
        }
    };
    skeleton.bounds_pad = pad * 1.1 + 0.05;

    Ok(ParsedSkinned {
        skeleton,
        vertices,
        indices,
        primitives,
        submeshes,
        rest_bounds,
    })
}

impl SkinnedModel {
    /// Finds the first animation clip whose name contains `needle` (case-insensitive).
    pub fn find_clip(&self, needle: &str) -> Option<usize> {
        let needle = needle.to_ascii_lowercase();
        self.skeleton
            .clips
            .iter()
            .position(|c| c.name.to_ascii_lowercase().contains(&needle))
    }

    /// All animation clips loaded from the asset.
    pub fn clips(&self) -> &[AnimClip] {
        &self.skeleton.clips
    }

    /// Asset name derived from its filename.
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Total vertex count across all submeshes.
    pub fn vertex_count(&self) -> u32 {
        self.vertex_count
    }

    /// Rest-pose local-space bounding box.
    pub fn rest_bounds(&self) -> PropBounds {
        self.rest_bounds
    }

    /// Number of joint entries in the skeleton palette.
    pub fn joint_count(&self) -> usize {
        self.skeleton.palette.len()
    }

    /// Returns the name of palette joint `idx`, if in range.
    pub fn joint_name(&self, idx: usize) -> Option<&str> {
        self.skeleton.joint_name(idx)
    }

    /// Finds a palette joint index by exact, suffix, or substring match (case-insensitive).
    pub fn find_joint(&self, needle: &str) -> Option<usize> {
        self.skeleton.find_joint(needle)
    }

    /// Number of toggleable submeshes in this model.
    pub fn submesh_count(&self) -> usize {
        self.submeshes.len()
    }

    /// Returns the name of submesh `idx`, if in range.
    pub fn submesh_name(&self, idx: usize) -> Option<&str> {
        self.submeshes.get(idx).map(|s| s.name.as_str())
    }

    /// Finds a submesh index by node or mesh name (case-insensitive).
    pub fn submesh_index(&self, name: &str) -> Option<u32> {
        match_name(self.submeshes.iter().map(|s| s.name.as_str()), name)
            .or_else(|| match_name(self.submeshes.iter().map(|s| s.mesh_name.as_str()), name))
            .map(|i| i as u32)
    }

    /// Returns the visibility mask bit corresponding to submesh `index`.
    pub fn submesh_bit(index: u32) -> u64 {
        1u64 << index.min(63)
    }

    pub(crate) fn all_submesh_bits(&self) -> u64 {
        let mut bits = 0u64;
        for i in 0..self.submeshes.len() {
            bits |= Self::submesh_bit(i as u32);
        }
        bits
    }

    /// Allocates a [`SkinnedPose`] initialized to the model's rest pose.
    pub fn new_pose(&self) -> SkinnedPose {
        let mut pose = SkinnedPose::new();
        self.evaluate_rest_pose(&mut pose);
        pose
    }

    /// Evaluates the skeleton's rest pose into `out_pose`.
    pub fn evaluate_rest_pose(&self, out_pose: &mut SkinnedPose) {
        self.skeleton.evaluate(usize::MAX, 0.0, None, 1.0, out_pose);
    }

    /// Evaluates `clip_index` at `anim_time`, optionally blending from `prev_clip` by `blend`.
    pub fn evaluate_pose(
        &self,
        clip_index: usize,
        anim_time: f32,
        prev_clip: Option<(usize, f32)>,
        blend: f32,
        out_pose: &mut SkinnedPose,
    ) {
        self.skeleton
            .evaluate(clip_index, anim_time, prev_clip, blend, out_pose);
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn load_glb(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        material_layout: &wgpu::BindGroupLayout,
        sampler: &wgpu::Sampler,
        white_view: &wgpu::TextureView,
        black_view: &wgpu::TextureView,
        path: &Path,
    ) -> Result<Self, String> {
        let (doc, buffers, images) =
            gltf::import(path).map_err(|e| format!("Failed to load {}: {e}", path.display()))?;

        let name = path
            .file_stem()
            .map(|s| s.to_string_lossy().into_owned())
            .unwrap_or_else(|| path.display().to_string());

        let ParsedSkinned {
            skeleton,
            vertices,
            indices,
            primitives,
            submeshes,
            rest_bounds,
        } = parse_gltf(&doc, &buffers, &path.display().to_string())?;

        if vertices.is_empty() || submeshes.is_empty() {
            return Err(format!(
                "Skinned model {} contains no visual triangle primitives",
                path.display()
            ));
        }

        let GltfMaterialSet {
            materials,
            albedo_texture_count,
            emissive_texture_count,
        } = build_gltf_materials(
            device,
            queue,
            material_layout,
            sampler,
            white_view,
            black_view,
            &doc,
            &images,
            &name,
            true,
        );

        let vertex_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some(&format!("{name}_skinned_vertices")),
            contents: bytemuck::cast_slice(&vertices),
            usage: wgpu::BufferUsages::VERTEX,
        });
        let index_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some(&format!("{name}_skinned_indices")),
            contents: bytemuck::cast_slice(&indices),
            usage: wgpu::BufferUsages::INDEX,
        });

        let sub_names: Vec<&str> = submeshes.iter().map(|s| s.name.as_str()).collect();
        println!(
            "Loaded {}: {} verts, {} joints, submeshes={:?}, {} mats ({} albedo, {} emissive), {} clips:",
            path.display(),
            vertices.len(),
            skeleton.palette.len(),
            sub_names,
            materials.len(),
            albedo_texture_count,
            emissive_texture_count,
            skeleton.clips.len(),
        );
        for (i, clip) in skeleton.clips.iter().enumerate() {
            let max_keys = clip.channels.iter().map(|c| c.times.len()).max().unwrap_or(0);
            let has_step = clip
                .channels
                .iter()
                .any(|c| c.interpolation == Interpolation::Step);
            let interp_tag = if has_step { "STEP" } else { "Smooth" };
            println!(
                "  [{i}] {:?} ({:.2}s, {max_keys} keys, {interp_tag})",
                clip.name, clip.duration
            );
        }

        let vertex_count = vertices.len() as u32;
        Ok(Self {
            vertex_buffer,
            index_buffer,
            primitives,
            submeshes,
            materials,
            skeleton,
            name,
            rest_bounds,
            vertex_count,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gpu_instance_struct_is_96_bytes() {
        assert_eq!(size_of::<SkinnedInstanceGpu>(), 96);
    }

    #[test]
    fn parses_joints_submeshes_sockets_bounds_and_reuses_pose_allocs() {
        let positions: [[f32; 3]; 3] = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]];
        let raw_bytes: Vec<u8> = bytemuck::cast_slice(&positions).to_vec();
        let byte_len = raw_bytes.len();
        let json = format!(
            r#"{{
                "asset": {{ "version": "2.0" }},
                "scene": 0,
                "scenes": [{{ "nodes": [0, 2] }}],
                "nodes": [
                    {{ "name": "Hips", "translation": [0.0, 1.0, 0.0], "children": [1, 4] }},
                    {{ "name": "mixamorig:RightHand", "translation": [0.5, 0.0, 0.0], "children": [3] }},
                    {{ "name": "Body", "mesh": 0, "skin": 0 }},
                    {{ "name": "mixamorig:RightHandIndex1", "translation": [0.1, 0.0, 0.0] }},
                    {{ "name": "Visor", "mesh": 1, "translation": [0.0, 0.2, 0.0] }}
                ],
                "skins": [{{ "joints": [0, 3, 1] }}],
                "meshes": [
                    {{
                        "name": "BodyMesh",
                        "primitives": [{{ "attributes": {{ "POSITION": 0 }} }}]
                    }},
                    {{
                        "name": "VisorMesh",
                        "primitives": [{{ "attributes": {{ "POSITION": 0 }} }}]
                    }}
                ],
                "buffers": [{{ "byteLength": {byte_len} }}],
                "bufferViews": [{{ "buffer": 0, "byteOffset": 0, "byteLength": {byte_len} }}],
                "accessors": [{{
                    "bufferView": 0,
                    "componentType": 5126,
                    "count": 3,
                    "type": "VEC3",
                    "min": [0.0, 0.0, 0.0],
                    "max": [1.0, 1.0, 0.0]
                }}]
            }}"#
        );

        let doc = gltf::Gltf::from_slice(json.as_bytes())
            .expect("valid gltf json")
            .document;
        let buffers = vec![gltf::buffer::Data(raw_bytes)];
        let parsed = parse_gltf(&doc, &buffers, "test_agent").expect("parse_gltf succeeds");

        let skel = &parsed.skeleton;
        assert_eq!(skel.find_joint("hips"), Some(0));
        assert_eq!(skel.find_joint("RightHand"), Some(2));
        assert_eq!(skel.find_joint("visor"), Some(3));
        assert_eq!(skel.find_joint("nope"), None);

        let sub_names: Vec<&str> = parsed.submeshes.iter().map(|s| s.name.as_str()).collect();
        assert_eq!(sub_names, vec!["Body", "Visor"]);
        assert_eq!(
            match_name(parsed.submeshes.iter().map(|s| s.name.as_str()), "visor"),
            Some(1)
        );

        // Visor vertices (indices 3..6) must be rigidly bound to palette entry 3.
        for v in &parsed.vertices[3..6] {
            assert_eq!(v.joints[0], 3);
            assert_eq!(v.weights, [1.0, 0.0, 0.0, 0.0]);
        }

        let mut pose = SkinnedPose::new();
        skel.evaluate(usize::MAX, 0.0, None, 1.0, &mut pose);

        let world_rh = pose
            .joint_world_matrix(Mat4::from_translation(Vec3::new(10.0, 0.0, 0.0)), 2)
            .w_axis
            .truncate();
        assert!((world_rh - Vec3::new(10.5, 1.0, 0.0)).length() < 1e-4);

        let model_visor = pose.joint_model_matrix(3).w_axis.truncate();
        assert!((model_visor - Vec3::new(0.0, 1.2, 0.0)).length() < 1e-4);

        assert!((skel.bounds_pad - 1.15).abs() < 1e-3);

        let lb = pose.local_bounds();
        for g in &pose.joint_globals {
            let p = g.w_axis.truncate();
            assert!(p.x >= lb.min.x && p.x <= lb.max.x);
            assert!(p.y >= lb.min.y && p.y <= lb.max.y);
            assert!(p.z >= lb.min.z && p.z <= lb.max.z);
        }

        let pal_ptr = pose.palette.as_ptr();
        let glob_ptr = pose.globals.as_ptr();
        skel.evaluate(usize::MAX, 0.5, Some((usize::MAX, 0.0)), 0.5, &mut pose);
        assert_eq!(pose.palette.as_ptr(), pal_ptr);
        assert_eq!(pose.globals.as_ptr(), glob_ptr);
    }
}
