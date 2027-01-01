use crate::prop::{build_gltf_materials, GltfMaterialSet, PropBounds, PropMaterial};
use bytemuck::{Pod, Zeroable};
use glam::{Mat4, Quat, Vec3};
use gltf::animation::Interpolation;
use std::ops::Range;
use std::path::Path;
use wgpu::util::DeviceExt;

/// Maximum number of joint matrices supported per [`SkinnedModel`] palette.
pub const MAX_JOINTS: usize = 128;

/// Maximum number of concurrent one-shot additive impulses on Layer 3 of [`PoseStack`].
pub const MAX_ADDITIVE_IMPULSES: usize = 3;

/// Default fade-in duration (seconds) for Layer 3 additive impulses.
pub const DEFAULT_ADDITIVE_FADE_IN: f32 = 0.04;

/// Default fade-out duration (seconds) for Layer 3 additive impulses.
pub const DEFAULT_ADDITIVE_FADE_OUT: f32 = 0.15;

const MAX_CROSSFADE_SLOTS: usize = 3;

#[inline]
fn smoothstep01(x: f32) -> f32 {
    let u = x.clamp(0.0, 1.0);
    u * u * (3.0 - 2.0 * u)
}

/// Spherical linear interpolation between unit quaternions along the shortest arc.
///
/// Flips `q2` when `q1.dot(q2) < 0.0` so bones never take the long 360-degree path.
#[inline]
pub fn slerp_shortest(q1: Quat, mut q2: Quat, t: f32) -> Quat {
    if q1.dot(q2) < 0.0 {
        q2 = -q2;
    }
    q1.slerp(q2, t.clamp(0.0, 1.0)).normalize()
}

/// Local-space translation, rotation, and scale of a single skeleton joint or node.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct JointTrs {
    /// Local translation relative to the parent node.
    pub translation: Vec3,
    /// Unit quaternion local rotation relative to the parent node.
    pub rotation: Quat,
    /// Local scale relative to the parent node.
    pub scale: Vec3,
}

impl Default for JointTrs {
    fn default() -> Self {
        Self::IDENTITY
    }
}

impl JointTrs {
    /// Identity local transform (`ZERO` translation, `IDENTITY` rotation, `ONE` scale).
    pub const IDENTITY: Self = Self {
        translation: Vec3::ZERO,
        rotation: Quat::IDENTITY,
        scale: Vec3::ONE,
    };

    /// Constructs a local [`JointTrs`] from translation, rotation, and scale components.
    #[inline]
    pub fn new(translation: Vec3, rotation: Quat, scale: Vec3) -> Self {
        Self {
            translation,
            rotation: rotation.normalize(),
            scale,
        }
    }

    /// Blends from `self` toward `other` by `alpha` (`0.0..=1.0`) using hemisphere-aligned [`slerp_shortest`].
    #[inline]
    pub fn blend(self, other: Self, alpha: f32) -> Self {
        let a = alpha.clamp(0.0, 1.0);
        Self {
            translation: self.translation.lerp(other.translation, a),
            rotation: slerp_shortest(self.rotation, other.rotation, a),
            scale: self.scale.lerp(other.scale, a),
        }
    }

    /// Composes this local TRS transform into an affine [`Mat4`].
    #[inline]
    pub fn to_mat4(self) -> Mat4 {
        Mat4::from_scale_rotation_translation(self.scale, self.rotation, self.translation)
    }
}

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
    base_trs: JointTrs,
    parent: Option<usize>,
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
    pose_trs: Vec<JointTrs>,
    scratch_trs: Vec<JointTrs>,
    layer_trs: Vec<JointTrs>,
    ref_rot: Vec<Quat>,
    sample_rot: Vec<Quat>,
    locals: Vec<Mat4>,
    globals: Vec<Mat4>,
    stack: Vec<(usize, Mat4)>,
    joint_globals: Vec<Mat4>,
    palette: Vec<Mat4>,
    local_bounds: PropBounds,
}

impl SkinnedPose {
    /// Creates an empty pose buffer ready to be populated by [`SkinnedModel::evaluate_pose`]
    /// or [`PoseStack::evaluate`].
    pub fn new() -> Self {
        Self::default()
    }

    fn ensure_size(&mut self, node_count: usize, palette_len: usize) {
        if self.pose_trs.len() != node_count {
            self.pose_trs.resize(node_count, JointTrs::IDENTITY);
            self.scratch_trs.resize(node_count, JointTrs::IDENTITY);
            self.layer_trs.resize(node_count, JointTrs::IDENTITY);
            self.ref_rot.resize(node_count, Quat::IDENTITY);
            self.sample_rot.resize(node_count, Quat::IDENTITY);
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

    /// Returns the evaluated local [`JointTrs`] of palette joint `joint_idx`, if in range.
    pub fn joint_local_trs(&self, model: &SkinnedModel, joint_idx: usize) -> Option<JointTrs> {
        self.joint_local_trs_in_skeleton(&model.skeleton, joint_idx)
    }

    pub(crate) fn joint_local_trs_in_skeleton(
        &self,
        skeleton: &Skeleton,
        joint_idx: usize,
    ) -> Option<JointTrs> {
        let entry = skeleton.palette.get(joint_idx)?;
        self.pose_trs.get(entry.node).copied()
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

/// Per-joint blend weight mask (`0.0..=1.0`) built over a [`SkinnedModel`] skeleton hierarchy.
///
/// Supports both `mixamorig:Bone` and `mixamorig_Bone` naming variants (as well as unprefixed
/// bone names) and optional soft torso weight ramps across `Spine -> Spine1 -> Spine2`.
#[derive(Clone, Debug, Default)]
pub struct BoneMask {
    node_weights: Vec<f32>,
    matched_root: Option<String>,
}

impl BoneMask {
    /// Creates an all-zero mask sized for `model`.
    pub fn empty(model: &SkinnedModel) -> Self {
        Self::empty_for_skeleton(&model.skeleton)
    }

    pub(crate) fn empty_for_skeleton(skeleton: &Skeleton) -> Self {
        Self {
            node_weights: vec![0.0; skeleton.nodes.len()],
            matched_root: None,
        }
    }

    /// Creates an all-one (`1.0`) mask sized for `model`.
    pub fn full(model: &SkinnedModel) -> Self {
        Self::full_for_skeleton(&model.skeleton)
    }

    pub(crate) fn full_for_skeleton(skeleton: &Skeleton) -> Self {
        let matched_root = skeleton
            .roots
            .first()
            .and_then(|&idx| skeleton.nodes.get(idx))
            .map(|n| n.name.clone());
        Self {
            node_weights: vec![1.0; skeleton.nodes.len()],
            matched_root,
        }
    }

    /// Builds a mask marking `root_joint_name` and all of its descendants with `1.0`.
    ///
    /// Automatically matches `mixamorig:Spine`, `mixamorig_Spine`, and `Spine` interchangeably.
    /// If `root_joint_name` is not present on `model`, returns an empty (all-zero) mask.
    pub fn from_root(model: &SkinnedModel, root_joint_name: &str) -> Self {
        Self::from_root_in_skeleton(&model.skeleton, root_joint_name)
    }

    pub(crate) fn from_root_in_skeleton(skeleton: &Skeleton, root_joint_name: &str) -> Self {
        let mut mask = Self::empty_for_skeleton(skeleton);
        if let Some(root_node) = skeleton.find_node(root_joint_name) {
            mask.matched_root = Some(skeleton.nodes[root_node].name.clone());
            mask.set_subtree_node_weight(skeleton, root_node, 1.0);
        }
        mask
    }

    fn set_subtree_node_weight(&mut self, skeleton: &Skeleton, root_node: usize, weight: f32) {
        let w = weight.clamp(0.0, 1.0);
        let mut stack = vec![root_node];
        while let Some(idx) = stack.pop() {
            if idx >= skeleton.nodes.len() {
                continue;
            }
            self.node_weights[idx] = w;
            for &child in &skeleton.nodes[idx].children {
                stack.push(child);
            }
        }
    }

    /// Overrides the weight (`0.0..=1.0`) of a single named joint without altering its descendants.
    pub fn with_joint_weight(self, model: &SkinnedModel, joint_name: &str, weight: f32) -> Self {
        self.with_joint_weight_in_skeleton(&model.skeleton, joint_name, weight)
    }

    pub(crate) fn with_joint_weight_in_skeleton(
        mut self,
        skeleton: &Skeleton,
        joint_name: &str,
        weight: f32,
    ) -> Self {
        if let Some(node_idx) = skeleton.find_node(joint_name)
            && node_idx < self.node_weights.len()
        {
            self.node_weights[node_idx] = weight.clamp(0.0, 1.0);
        }
        self
    }

    /// Overrides the weight (`0.0..=1.0`) of `root_joint_name` and all of its descendants.
    pub fn with_subtree_weight(
        self,
        model: &SkinnedModel,
        root_joint_name: &str,
        weight: f32,
    ) -> Self {
        self.with_subtree_weight_in_skeleton(&model.skeleton, root_joint_name, weight)
    }

    pub(crate) fn with_subtree_weight_in_skeleton(
        mut self,
        skeleton: &Skeleton,
        root_joint_name: &str,
        weight: f32,
    ) -> Self {
        if let Some(node_idx) = skeleton.find_node(root_joint_name) {
            if self.matched_root.is_none() && weight > 0.0 {
                self.matched_root = Some(skeleton.nodes[node_idx].name.clone());
            }
            self.set_subtree_node_weight(skeleton, node_idx, weight);
        }
        self
    }

    /// Applies a soft torso weight ramp across `Spine -> Spine1 -> Spine2` (for whichever of those
    /// joints are already active in this mask) so upper-body twists blend organically.
    pub fn with_spine_soft_ramp(
        self,
        model: &SkinnedModel,
        spine_weight: f32,
        spine1_weight: f32,
        spine2_weight: f32,
    ) -> Self {
        self.with_spine_soft_ramp_in_skeleton(
            &model.skeleton,
            spine_weight,
            spine1_weight,
            spine2_weight,
        )
    }

    pub(crate) fn with_spine_soft_ramp_in_skeleton(
        mut self,
        skeleton: &Skeleton,
        spine_weight: f32,
        spine1_weight: f32,
        spine2_weight: f32,
    ) -> Self {
        if let Some(s2) = skeleton.find_node("Spine2")
            && self.node_weight(s2) > 0.0
        {
            self.set_subtree_node_weight(skeleton, s2, spine2_weight);
        }
        if let Some(s0) = skeleton.find_node("Spine")
            && self.node_weight(s0) > 0.0
        {
            self.node_weights[s0] = spine_weight.clamp(0.0, 1.0);
        }
        if let Some(s1) = skeleton.find_node("Spine1")
            && self.node_weight(s1) > 0.0
        {
            self.node_weights[s1] = spine1_weight.clamp(0.0, 1.0);
        }
        self
    }

    /// Returns `true` if the root joint query matched a bone in the skeleton.
    pub fn is_matched(&self) -> bool {
        self.matched_root.is_some()
    }

    /// Exact skeleton node name matched by [`Self::from_root`], if any.
    pub fn matched_root(&self) -> Option<&str> {
        self.matched_root.as_deref()
    }

    #[inline]
    fn node_weight(&self, node_idx: usize) -> f32 {
        self.node_weights.get(node_idx).copied().unwrap_or(0.0)
    }

    /// Returns the mask weight (`0.0..=1.0`) for palette joint `joint_idx`.
    pub fn joint_weight(&self, model: &SkinnedModel, joint_idx: usize) -> f32 {
        self.joint_weight_in_skeleton(&model.skeleton, joint_idx)
    }

    pub(crate) fn joint_weight_in_skeleton(&self, skeleton: &Skeleton, joint_idx: usize) -> f32 {
        skeleton
            .palette
            .get(joint_idx)
            .map(|e| self.node_weight(e.node))
            .unwrap_or(0.0)
    }

    /// Looks up a joint by name (supporting `mixamorig:` and `mixamorig_` variants) and returns its mask weight.
    pub fn weight_by_name(&self, model: &SkinnedModel, joint_name: &str) -> f32 {
        self.weight_by_name_in_skeleton(&model.skeleton, joint_name)
    }

    pub(crate) fn weight_by_name_in_skeleton(&self, skeleton: &Skeleton, joint_name: &str) -> f32 {
        skeleton
            .find_node(joint_name)
            .map(|n| self.node_weight(n))
            .unwrap_or(0.0)
    }

    /// Returns `(joint_name, weight)` for every palette joint with a positive weight (`> 0.0`).
    pub fn active_joints<'a>(&self, model: &'a SkinnedModel) -> Vec<(&'a str, f32)> {
        self.active_joints_in_skeleton(&model.skeleton)
    }

    pub(crate) fn active_joints_in_skeleton<'a>(
        &self,
        skeleton: &'a Skeleton,
    ) -> Vec<(&'a str, f32)> {
        let mut out = Vec::new();
        for (idx, entry) in skeleton.palette.iter().enumerate() {
            let w = self.node_weight(entry.node);
            if w > 0.0 {
                let name = skeleton.joint_name(idx).unwrap_or("");
                out.push((name, w));
            }
        }
        out
    }
}

#[derive(Copy, Clone, Debug)]
struct ClipCursor {
    clip: usize,
    time: f32,
    speed: f32,
    looping: bool,
    blend: f32,
    blend_duration: f32,
    sync_clip: Option<usize>,
    sync_weight: f32,
    sync_phase: f32,
}

#[derive(Clone, Debug, Default)]
struct CrossfadeTrack {
    slots: [Option<ClipCursor>; MAX_CROSSFADE_SLOTS],
    len: usize,
    active_speed: f32,
}

impl CrossfadeTrack {
    fn new() -> Self {
        Self {
            slots: [None; MAX_CROSSFADE_SLOTS],
            len: 0,
            active_speed: 1.0,
        }
    }

    fn is_active(&self) -> bool {
        self.len > 0
    }

    fn current_clip(&self) -> Option<usize> {
        if self.len == 0 {
            None
        } else {
            self.slots[self.len - 1].map(|s| s.clip)
        }
    }

    fn current_sync_clip(&self) -> Option<usize> {
        if self.len == 0 {
            None
        } else {
            self.slots[self.len - 1].and_then(|s| s.sync_clip)
        }
    }

    fn current_sync_weight(&self) -> f32 {
        if self.len == 0 {
            0.0
        } else {
            self.slots[self.len - 1]
                .map(|s| if s.sync_clip.is_some() { s.sync_weight } else { 0.0 })
                .unwrap_or(0.0)
        }
    }

    fn current_sync_phase(&self) -> f32 {
        if self.len == 0 {
            0.0
        } else {
            self.slots[self.len - 1].map(|s| s.sync_phase).unwrap_or(0.0)
        }
    }

    fn current_time(&self) -> f32 {
        if self.len == 0 {
            0.0
        } else {
            self.slots[self.len - 1].map(|s| s.time).unwrap_or(0.0)
        }
    }

    fn fading_count(&self) -> usize {
        self.len.saturating_sub(1)
    }

    fn clear(&mut self) {
        self.slots = [None; MAX_CROSSFADE_SLOTS];
        self.len = 0;
    }

    fn set_speed(&mut self, speed: f32) {
        let s = if speed.is_finite() { speed.max(0.0) } else { 1.0 };
        self.active_speed = s;
        if self.len > 0
            && let Some(cur) = self.slots[self.len - 1].as_mut()
        {
            cur.speed = s;
        }
    }

    fn push_slot(&mut self, cursor: ClipCursor) {
        if self.len == MAX_CROSSFADE_SLOTS {
            for i in 1..MAX_CROSSFADE_SLOTS {
                self.slots[i - 1] = self.slots[i];
            }
            if let Some(first) = self.slots[0].as_mut() {
                first.blend = 1.0;
            }
            self.len = MAX_CROSSFADE_SLOTS - 1;
        }
        self.slots[self.len] = Some(cursor);
        self.len += 1;
    }

    fn transition_to(
        &mut self,
        clip: usize,
        looping: bool,
        blend_duration: f32,
        force_restart: bool,
    ) {
        if self.len == 0 || blend_duration <= 1e-4 {
            self.slots = [None; MAX_CROSSFADE_SLOTS];
            self.slots[0] = Some(ClipCursor {
                clip,
                time: 0.0,
                speed: self.active_speed,
                looping,
                blend: 1.0,
                blend_duration: blend_duration.max(1e-4),
                sync_clip: None,
                sync_weight: 0.0,
                sync_phase: 0.0,
            });
            self.len = 1;
            return;
        }

        let mut start_time = 0.0_f32;
        if let Some(cur) = self.slots[self.len - 1] {
            if !force_restart
                && cur.clip == clip
                && cur.looping == looping
                && cur.sync_clip.is_none()
            {
                return;
            }
            // Preserve stride continuity when returning from a phase-synced pair `(clip, _)`
            // back to the primary single clip `clip` (e.g. entering ADS while walking forward).
            if !force_restart && cur.clip == clip && cur.looping == looping && cur.sync_clip.is_some()
            {
                start_time = cur.time;
            }
        }

        self.push_slot(ClipCursor {
            clip,
            time: start_time,
            speed: self.active_speed,
            looping,
            blend: 0.0,
            blend_duration: blend_duration.max(1e-4),
            sync_clip: None,
            sync_weight: 0.0,
            sync_phase: 0.0,
        });
    }

    fn transition_to_blend_pair(
        &mut self,
        clip_a: usize,
        clip_b: usize,
        weight_b: f32,
        blend_duration: f32,
        clips: &[AnimClip],
    ) {
        let w = weight_b.clamp(0.0, 1.0);
        if clip_a == clip_b {
            self.transition_to(clip_a, true, blend_duration, false);
            return;
        }

        if self.len > 0
            && let Some(cur) = self.slots[self.len - 1].as_mut()
            && cur.clip == clip_a
            && cur.sync_clip == Some(clip_b)
        {
            cur.sync_weight = w;
            return;
        }

        let dur_a = clips.get(clip_a).map(|c| c.duration).unwrap_or(0.0);
        let start_phase = if self.len > 0
            && let Some(cur) = self.slots[self.len - 1]
            && cur.clip == clip_a
            && dur_a > 1e-4
        {
            (cur.time / dur_a).rem_euclid(1.0)
        } else {
            0.0
        };
        let start_time = start_phase * dur_a;

        if self.len == 0 || blend_duration <= 1e-4 {
            self.slots = [None; MAX_CROSSFADE_SLOTS];
            self.slots[0] = Some(ClipCursor {
                clip: clip_a,
                time: start_time,
                speed: self.active_speed,
                looping: true,
                blend: 1.0,
                blend_duration: blend_duration.max(1e-4),
                sync_clip: Some(clip_b),
                sync_weight: w,
                sync_phase: start_phase,
            });
            self.len = 1;
            return;
        }

        self.push_slot(ClipCursor {
            clip: clip_a,
            time: start_time,
            speed: self.active_speed,
            looping: true,
            blend: 0.0,
            blend_duration: blend_duration.max(1e-4),
            sync_clip: Some(clip_b),
            sync_weight: w,
            sync_phase: start_phase,
        });
    }

    fn advance(&mut self, clips: &[AnimClip], dt: f32) {
        if self.len == 0 {
            return;
        }
        let mut prune_before = 0usize;
        for i in 0..self.len {
            if let Some(slot) = self.slots[i].as_mut() {
                let dur_a = clips.get(slot.clip).map(|c| c.duration).unwrap_or(0.0);
                if let Some(clip_b) = slot.sync_clip {
                    let dur_b = clips.get(clip_b).map(|c| c.duration).unwrap_or(dur_a);
                    let blended_dur = dur_a + (dur_b - dur_a) * slot.sync_weight.clamp(0.0, 1.0);
                    if blended_dur > 1e-4 {
                        slot.sync_phase =
                            (slot.sync_phase + dt * slot.speed / blended_dur).rem_euclid(1.0);
                    } else {
                        slot.sync_phase = 0.0;
                    }
                    slot.time = slot.sync_phase * dur_a;
                } else {
                    let next_t = slot.time + dt * slot.speed;
                    slot.time = if slot.looping {
                        if dur_a > 1e-4 {
                            next_t.rem_euclid(dur_a)
                        } else {
                            0.0
                        }
                    } else {
                        next_t.clamp(0.0, dur_a.max(0.0))
                    };
                    slot.sync_phase = if dur_a > 1e-4 {
                        (slot.time / dur_a).clamp(0.0, 1.0)
                    } else {
                        0.0
                    };
                }

                if i > 0 {
                    slot.blend = (slot.blend + dt / slot.blend_duration.max(1e-4)).min(1.0);
                    if slot.blend >= 0.9999 {
                        prune_before = i;
                    }
                }
            }
        }

        if prune_before > 0 {
            let new_len = self.len - prune_before;
            for i in 0..new_len {
                self.slots[i] = self.slots[i + prune_before];
            }
            self.slots[new_len..MAX_CROSSFADE_SLOTS].fill(None);
            if let Some(first) = self.slots[0].as_mut() {
                first.blend = 1.0;
            }
            self.len = new_len;
        }
    }

    fn evaluate_slot_into(
        slot: ClipCursor,
        nodes: &[NodeData],
        clips: &[AnimClip],
        dst_trs: &mut [JointTrs],
        aux_trs: Option<&mut [JointTrs]>,
    ) {
        if let Some(clip_b) = slot.sync_clip {
            let w = slot.sync_weight.clamp(0.0, 1.0);
            let clip_a_ref = clips.get(slot.clip);
            let clip_b_ref = clips.get(clip_b);
            let dur_a = clip_a_ref.map(|c| c.duration).unwrap_or(0.0);
            let dur_b = clip_b_ref.map(|c| c.duration).unwrap_or(0.0);
            let t_a = slot.sync_phase * dur_a;
            let t_b = slot.sync_phase * dur_b;

            if w <= 1e-5 {
                sample_clip_trs(nodes, clip_a_ref, t_a, true, dst_trs);
            } else if w >= 1.0 - 1e-5 {
                sample_clip_trs(nodes, clip_b_ref, t_b, true, dst_trs);
            } else if let Some(aux) = aux_trs {
                sample_clip_trs(nodes, clip_a_ref, t_a, true, dst_trs);
                sample_clip_trs(nodes, clip_b_ref, t_b, true, aux);
                for (dst, &src) in dst_trs.iter_mut().zip(aux.iter()) {
                    *dst = dst.blend(src, w);
                }
            } else {
                sample_clip_trs(nodes, clip_a_ref, t_a, true, dst_trs);
            }
        } else {
            sample_clip_trs(
                nodes,
                clips.get(slot.clip),
                slot.time,
                slot.looping,
                dst_trs,
            );
        }
    }

    fn evaluate_into(
        &self,
        nodes: &[NodeData],
        clips: &[AnimClip],
        out_trs: &mut [JointTrs],
        scratch_trs: &mut [JointTrs],
        mut pair_aux_trs: Option<&mut [JointTrs]>,
    ) {
        if self.len == 0 {
            for (dst, node) in out_trs.iter_mut().zip(nodes.iter()) {
                *dst = node.base_trs;
            }
            return;
        }

        if let Some(first) = self.slots[0] {
            Self::evaluate_slot_into(first, nodes, clips, out_trs, Some(scratch_trs));
        }

        for slot in self.slots[1..self.len].iter().flatten() {
            let alpha = smoothstep01(slot.blend);
            if alpha <= 1e-5 {
                continue;
            }
            Self::evaluate_slot_into(
                *slot,
                nodes,
                clips,
                scratch_trs,
                pair_aux_trs.as_deref_mut(),
            );
            for (dst, &src) in out_trs.iter_mut().zip(scratch_trs.iter()) {
                *dst = dst.blend(src, alpha);
            }
        }
    }
}

#[derive(Copy, Clone, Debug)]
struct OneShotAction {
    clip: usize,
    elapsed: f32,
    speed: f32,
    reverse: bool,
    fade_in: f32,
    fade_out: f32,
    current_weight: f32,
    cancelling: bool,
    cancel_start_weight: f32,
    cancel_elapsed: f32,
}

/// Read-only snapshot of an active Layer 3 additive impulse.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct AdditiveImpulseInfo {
    /// Clip index in [`SkinnedModel::clips`].
    pub clip: usize,
    /// Current playback timestamp in seconds.
    pub time: f32,
    /// Current envelope weight (`0.0..=1.0`) including fade-in, fade-out, and strength.
    pub weight: f32,
}

#[derive(Copy, Clone, Debug)]
struct AdditiveImpulseState {
    clip: usize,
    time: f32,
    speed: f32,
    strength: f32,
    fade_in: f32,
    fade_out: f32,
    current_weight: f32,
}

#[derive(Copy, Clone, Debug)]
struct FullBodyOverrideState {
    clip: usize,
    time: f32,
    speed: f32,
    weight: f32,
    target_weight: f32,
    blend_rate: f32,
    hold_final_frame: bool,
    releasing: bool,
}

/// Mutable view passed to Layer 4's procedural delta hook right before forward kinematics
/// and GPU skinning palette generation.
pub struct ProceduralPoseContext<'a> {
    skeleton: &'a Skeleton,
    pose_trs: &'a mut [JointTrs],
}

impl<'a> ProceduralPoseContext<'a> {
    /// Number of joints in the skeleton palette.
    pub fn joint_count(&self) -> usize {
        self.skeleton.palette.len()
    }

    /// Finds a palette joint index by name (supporting `mixamorig:` and `mixamorig_` variants).
    pub fn find_joint(&self, needle: &str) -> Option<usize> {
        self.skeleton.find_joint(needle)
    }

    /// Reads the current blended local [`JointTrs`] of palette joint `joint_idx`.
    pub fn joint_trs(&self, joint_idx: usize) -> Option<JointTrs> {
        let entry = self.skeleton.palette.get(joint_idx)?;
        self.pose_trs.get(entry.node).copied()
    }

    /// Computes the current model-space rotation of `joint_idx`'s parent node
    /// (`Quat::IDENTITY` for root joints), reflecting all Layer 0..3 blends and any
    /// prior Layer 4 edits already applied to ancestor joints.
    pub fn joint_parent_model_rotation(&self, joint_idx: usize) -> Option<Quat> {
        let entry = self.skeleton.palette.get(joint_idx)?;
        if entry.node >= self.skeleton.nodes.len() || entry.node >= self.pose_trs.len() {
            return None;
        }
        let mut parent_rot = Quat::IDENTITY;
        let mut cur = self.skeleton.nodes[entry.node].parent;
        let mut guard = self.skeleton.nodes.len();
        while let Some(p) = cur {
            if guard == 0 || p >= self.skeleton.nodes.len() || p >= self.pose_trs.len() {
                break;
            }
            guard -= 1;
            parent_rot = self.pose_trs[p].rotation * parent_rot;
            cur = self.skeleton.nodes[p].parent;
        }
        Some(parent_rot.normalize())
    }

    /// Computes the current model-space rotation of palette joint `joint_idx`,
    /// reflecting all Layer 0..3 blends and any prior Layer 4 edits.
    pub fn joint_model_rotation(&self, joint_idx: usize) -> Option<Quat> {
        let parent_rot = self.joint_parent_model_rotation(joint_idx)?;
        let local_rot = self.joint_trs(joint_idx)?.rotation;
        Some((parent_rot * local_rot).normalize())
    }

    /// Applies a local rotation offset `delta_rotation` to palette joint `joint_idx`
    /// (`local_rot = local_rot * delta_rotation`).
    pub fn apply_local_rotation(&mut self, joint_idx: usize, delta_rotation: Quat) {
        if let Some(entry) = self.skeleton.palette.get(joint_idx)
            && let Some(trs) = self.pose_trs.get_mut(entry.node)
        {
            trs.rotation = (trs.rotation * delta_rotation).normalize();
        }
    }

    /// Applies a rotation offset `model_delta` expressed in **model space** (character-root
    /// space) outside `joint_idx`'s current orientation (`G_new = model_delta * G_old`).
    ///
    /// Useful for vertical aim pitch or look-at rotations along character-facing axes so
    /// twisted parent animations (such as yaw-rotated spine poses) do not induce sideways roll.
    pub fn apply_model_rotation(&mut self, joint_idx: usize, model_delta: Quat) {
        let Some(parent_rot) = self.joint_parent_model_rotation(joint_idx) else {
            return;
        };
        if let Some(entry) = self.skeleton.palette.get(joint_idx)
            && let Some(trs) = self.pose_trs.get_mut(entry.node)
        {
            let parent_local_delta =
                (parent_rot.conjugate() * model_delta * parent_rot).normalize();
            trs.rotation = (parent_local_delta * trs.rotation).normalize();
        }
    }

    /// Applies a local translation offset `delta_translation` to palette joint `joint_idx`.
    pub fn apply_local_translation(&mut self, joint_idx: usize, delta_translation: Vec3) {
        if let Some(entry) = self.skeleton.palette.get(joint_idx)
            && let Some(trs) = self.pose_trs.get_mut(entry.node)
        {
            trs.translation += delta_translation;
        }
    }
}

/// 4-layer local-TRS skeletal pose blender with bone masks, additive impulse stacking,
/// full-body overrides, and a per-frame procedural delta hook:
///
/// - **Layer 0 (Base Locomotion):** Full-body clip playback with smooth multi-slot crossfading
///   and per-clip playback speed multipliers.
/// - **Layer 1 (Upper-Body Stance / Weapon):** Masked override layer (default rooted at `Spine`
///   with soft torso ramp) with smooth `0.0..=1.0` weight and internal stance crossfading.
/// - **Layer 2 (Upper-Body Action):** Masked one-shot override layer (default rooted at `Spine1`)
///   with smooth `0 -> 1 -> 0` ease-in/ease-out envelope that fades back automatically on completion.
/// - **Layer 3 (Additive Impulse Stack):** Up to [`MAX_ADDITIVE_IMPULSES`] (3) concurrent
///   rotation-only additive clips relative to each clip's frame-0 pose, masked to upper body +
///   subtle pelvis flinch so locomotion legs never slide.
/// - **Layer 4 (Procedural Delta Hook):** Per-frame local joint rotation offset hook applied
///   immediately before computing final world and skinning matrices.
#[derive(Clone, Debug)]
pub struct PoseStack {
    base_track: CrossfadeTrack,
    upper_stance_track: CrossfadeTrack,
    upper_stance_mask: BoneMask,
    upper_stance_weight: f32,
    upper_stance_target_weight: f32,
    upper_stance_blend_rate: f32,
    upper_action: Option<OneShotAction>,
    upper_action_mask: BoneMask,
    additive_impulses: [Option<AdditiveImpulseState>; MAX_ADDITIVE_IMPULSES],
    additive_count: usize,
    additive_mask: BoneMask,
    full_body_override: Option<FullBodyOverrideState>,
    procedural_rotations: Vec<Quat>,
    has_procedural_rotations: bool,
}

impl PoseStack {
    /// Creates a layered pose stack configured with default humanoid/Mixamo bone masks for `model`:
    /// - Layer 1 (`upper_stance_mask`): rooted at `Spine` with soft ramp `(0.40, 0.75, 1.0)`.
    /// - Layer 2 (`upper_action_mask`): rooted at `Spine1` with soft ramp `(0.40, 0.85, 1.0)`.
    /// - Layer 3 (`additive_mask`): rooted at `Spine` with soft ramp `(0.65, 0.90, 1.0)` plus
    ///   `0.16` subtle rotation-only influence on `Hips`.
    pub fn new(model: &SkinnedModel) -> Self {
        Self::new_for_skeleton(&model.skeleton)
    }

    pub(crate) fn new_for_skeleton(skeleton: &Skeleton) -> Self {
        let upper_stance_mask = BoneMask::from_root_in_skeleton(skeleton, "mixamorig:Spine")
            .with_spine_soft_ramp_in_skeleton(skeleton, 0.40, 0.75, 1.0);
        let upper_action_mask = BoneMask::from_root_in_skeleton(skeleton, "mixamorig:Spine1")
            .with_spine_soft_ramp_in_skeleton(skeleton, 0.40, 0.85, 1.0);
        let additive_mask = BoneMask::from_root_in_skeleton(skeleton, "mixamorig:Spine")
            .with_spine_soft_ramp_in_skeleton(skeleton, 0.65, 0.90, 1.0)
            .with_joint_weight_in_skeleton(skeleton, "mixamorig:Hips", 0.16);

        Self {
            base_track: CrossfadeTrack::new(),
            upper_stance_track: CrossfadeTrack::new(),
            upper_stance_mask,
            upper_stance_weight: 0.0,
            upper_stance_target_weight: 0.0,
            upper_stance_blend_rate: 1.0 / 0.14,
            upper_action: None,
            upper_action_mask,
            additive_impulses: [None; MAX_ADDITIVE_IMPULSES],
            additive_count: 0,
            additive_mask,
            full_body_override: None,
            procedural_rotations: vec![Quat::IDENTITY; skeleton.palette.len()],
            has_procedural_rotations: false,
        }
    }

    // --- Mask Accessors & Customization ---

    /// Layer 1 (Upper-Body Stance) bone mask.
    pub fn upper_stance_mask(&self) -> &BoneMask {
        &self.upper_stance_mask
    }

    /// Replaces the Layer 1 (Upper-Body Stance) bone mask.
    pub fn set_upper_stance_mask(&mut self, mask: BoneMask) {
        self.upper_stance_mask = mask;
    }

    /// Layer 2 (Upper-Body Action) bone mask.
    pub fn upper_action_mask(&self) -> &BoneMask {
        &self.upper_action_mask
    }

    /// Replaces the Layer 2 (Upper-Body Action) bone mask.
    pub fn set_upper_action_mask(&mut self, mask: BoneMask) {
        self.upper_action_mask = mask;
    }

    /// Layer 3 (Additive Impulse Stack) bone mask.
    pub fn additive_mask(&self) -> &BoneMask {
        &self.additive_mask
    }

    /// Replaces the Layer 3 (Additive Impulse Stack) bone mask.
    pub fn set_additive_mask(&mut self, mask: BoneMask) {
        self.additive_mask = mask;
    }

    // --- Layer 0: Base Locomotion ---

    /// Transitions Layer 0 to `clip`, crossfading smoothly over `blend_duration` seconds.
    /// Does nothing if Layer 0 is already playing `clip` with the same `looping` flag.
    pub fn set_base_clip(&mut self, clip: usize, looping: bool, blend_duration: f32) {
        self.base_track
            .transition_to(clip, looping, blend_duration, false);
    }

    /// Restarts `clip` on Layer 0 from `t = 0.0`, crossfading from the previous pose over `blend_duration`.
    pub fn force_base_clip(&mut self, clip: usize, looping: bool, blend_duration: f32) {
        self.base_track
            .transition_to(clip, looping, blend_duration, true);
    }

    /// Transitions Layer 0 to a phase-synchronized 2-clip continuous blend pair (`clip_a` at
    /// `1.0 - weight_b` and `clip_b` at `weight_b`), sharing a single normalized cycle phase
    /// (`0.0..1.0`) so cyclical strides (such as `walk` <-> `run`) stay locked in stride across
    /// speed transitions. If Layer 0 is already playing this pair, updates `weight_b` in place
    /// with zero restart or crossfade pop.
    pub fn set_base_blend_pair(
        &mut self,
        model: &SkinnedModel,
        clip_a: usize,
        clip_b: usize,
        weight_b: f32,
        blend_duration: f32,
    ) {
        self.set_base_blend_pair_in_skeleton(
            &model.skeleton,
            clip_a,
            clip_b,
            weight_b,
            blend_duration,
        );
    }

    pub(crate) fn set_base_blend_pair_in_skeleton(
        &mut self,
        skeleton: &Skeleton,
        clip_a: usize,
        clip_b: usize,
        weight_b: f32,
        blend_duration: f32,
    ) {
        self.base_track.transition_to_blend_pair(
            clip_a,
            clip_b,
            weight_b,
            blend_duration,
            &skeleton.clips,
        );
    }

    /// Sets the playback speed multiplier for the active Layer 0 locomotion clip or blend pair.
    pub fn set_base_speed(&mut self, speed: f32) {
        self.base_track.set_speed(speed);
    }

    /// Currently active primary clip index on Layer 0, if set.
    pub fn base_clip(&self) -> Option<usize> {
        self.base_track.current_clip()
    }

    /// Secondary clip index if Layer 0 is currently playing a phase-synced blend pair.
    pub fn base_sync_clip(&self) -> Option<usize> {
        self.base_track.current_sync_clip()
    }

    /// Blend weight (`0.0..=1.0`) of the secondary clip in an active Layer 0 blend pair.
    pub fn base_blend_weight(&self) -> f32 {
        self.base_track.current_sync_weight()
    }

    /// Normalized cycle phase (`0.0..=1.0`) of the active Layer 0 locomotion track.
    pub fn base_phase(&self) -> f32 {
        self.base_track.current_sync_phase()
    }

    /// Playback time (seconds) of the primary Layer 0 clip.
    pub fn base_time(&self) -> f32 {
        self.base_track.current_time()
    }

    /// Current playback speed multiplier on Layer 0.
    pub fn base_speed(&self) -> f32 {
        self.base_track.active_speed
    }

    /// Number of previous Layer 0 clips currently fading out behind the active clip.
    pub fn base_fading_count(&self) -> usize {
        self.base_track.fading_count()
    }

    // --- Layer 1: Upper-Body Stance / Weapon ---

    /// Sets or crossfades the active stance clip on Layer 1 (`None` ramps stance weight down to `0.0`).
    pub fn set_upper_stance(&mut self, clip: Option<usize>, looping: bool, blend_duration: f32) {
        if let Some(clip_idx) = clip {
            let fade = if self.upper_stance_weight <= 1e-4 {
                0.0
            } else {
                blend_duration
            };
            self.upper_stance_track
                .transition_to(clip_idx, looping, fade, false);
        } else {
            self.set_upper_stance_target_weight(0.0, blend_duration);
        }
    }

    /// Smoothly ramps Layer 1's overall blend weight toward `target_weight` (`0.0..=1.0`)
    /// over `blend_duration` seconds.
    pub fn set_upper_stance_target_weight(&mut self, target_weight: f32, blend_duration: f32) {
        self.upper_stance_target_weight = target_weight.clamp(0.0, 1.0);
        self.upper_stance_blend_rate = 1.0 / blend_duration.max(1e-4);
    }

    /// Immediately sets Layer 1's blend weight (`0.0..=1.0`) without ramping.
    pub fn set_upper_stance_weight_immediate(&mut self, weight: f32) {
        let w = weight.clamp(0.0, 1.0);
        self.upper_stance_weight = w;
        self.upper_stance_target_weight = w;
    }

    /// Sets the playback speed multiplier for Layer 1's active stance clip.
    pub fn set_upper_stance_speed(&mut self, speed: f32) {
        self.upper_stance_track.set_speed(speed);
    }

    /// Currently active stance clip index on Layer 1, if any.
    pub fn upper_stance_clip(&self) -> Option<usize> {
        self.upper_stance_track.current_clip()
    }

    /// Current smoothed Layer 1 weight (`0.0..=1.0`).
    pub fn upper_stance_weight(&self) -> f32 {
        self.upper_stance_weight
    }

    // --- Layer 2: Upper-Body One-Shot Action ---

    fn trigger_upper_action_internal(
        &mut self,
        clip: usize,
        fade_in: f32,
        fade_out: f32,
        speed: f32,
        reverse: bool,
    ) {
        let rate = if speed.is_finite() {
            speed.max(0.01)
        } else {
            1.0
        };
        let fi = fade_in.max(1e-4);
        let fo = fade_out.max(1e-4);
        let start_w = self.upper_action.map(|a| a.current_weight).unwrap_or(0.0);
        self.upper_action = Some(OneShotAction {
            clip,
            elapsed: 0.0,
            speed: rate,
            reverse,
            fade_in: fi,
            fade_out: fo,
            current_weight: start_w,
            cancelling: false,
            cancel_start_weight: 0.0,
            cancel_elapsed: 0.0,
        });
    }

    /// Triggers a non-looping upper-body action on Layer 2 with a smooth `0 -> 1 -> 0`
    /// ease-in (`fade_in`) and ease-out (`fade_out`) envelope.
    pub fn trigger_upper_action(&mut self, clip: usize, fade_in: f32, fade_out: f32, speed: f32) {
        self.trigger_upper_action_internal(clip, fade_in, fade_out, speed, false);
    }

    /// Triggers a non-looping upper-body action on Layer 2 playing backwards from the clip's end
    /// (`duration`) to `0.0`, with a smooth `0 -> 1 -> 0` ease-in (`fade_in`) and ease-out
    /// (`fade_out`) envelope.
    pub fn trigger_upper_action_reverse(
        &mut self,
        clip: usize,
        fade_in: f32,
        fade_out: f32,
        speed: f32,
    ) {
        self.trigger_upper_action_internal(clip, fade_in, fade_out, speed, true);
    }

    /// Smoothly cancels any active Layer 2 upper-body action over `fade_out` seconds.
    pub fn cancel_upper_action(&mut self, fade_out: f32) {
        if let Some(act) = self.upper_action.as_mut()
            && !act.cancelling
        {
            act.cancelling = true;
            act.cancel_start_weight = act.current_weight;
            act.cancel_elapsed = 0.0;
            act.fade_out = fade_out.max(1e-4);
        }
    }

    /// Active clip index on Layer 2, if a one-shot action is playing.
    pub fn upper_action_clip(&self) -> Option<usize> {
        self.upper_action.map(|a| a.clip)
    }

    /// Current envelope weight (`0.0..=1.0`) of Layer 2.
    pub fn upper_action_weight(&self) -> f32 {
        self.upper_action.map(|a| a.current_weight).unwrap_or(0.0)
    }

    /// Returns `true` while a Layer 2 one-shot action is active.
    pub fn is_upper_action_active(&self) -> bool {
        self.upper_action.is_some()
    }

    /// Returns `true` if the active Layer 2 one-shot action is playing in reverse.
    pub fn upper_action_is_reverse(&self) -> bool {
        self.upper_action.map(|a| a.reverse).unwrap_or(false)
    }

    /// Normalized playback progress (`0.0..=1.0`) of the active Layer 2 one-shot action
    /// from start (`0.0`) to completion (`1.0`), regardless of forward or reverse playback.
    pub fn upper_action_progress(&self, model: &SkinnedModel) -> Option<f32> {
        self.upper_action_progress_in_skeleton(&model.skeleton)
    }

    pub(crate) fn upper_action_progress_in_skeleton(&self, skeleton: &Skeleton) -> Option<f32> {
        let act = self.upper_action?;
        let dur = skeleton.clips.get(act.clip)?.duration;
        if dur <= 1e-4 {
            Some(1.0)
        } else {
            Some((act.elapsed / dur).clamp(0.0, 1.0))
        }
    }

    // --- Layer 3: Additive Impulse Stack ---

    /// Pushes a rotation-only one-shot additive impulse onto Layer 3 using default fade timings
    /// ([`DEFAULT_ADDITIVE_FADE_IN`] = `0.04s`, [`DEFAULT_ADDITIVE_FADE_OUT`] = `0.15s`).
    pub fn push_additive(&mut self, clip: usize, strength: f32) {
        self.push_additive_impulse(
            clip,
            strength,
            DEFAULT_ADDITIVE_FADE_IN,
            DEFAULT_ADDITIVE_FADE_OUT,
            1.0,
        );
    }

    /// Pushes a customized rotation-only additive impulse onto Layer 3 (up to
    /// [`MAX_ADDITIVE_IMPULSES`] concurrent impulses; replaces the weakest impulse when full).
    pub fn push_additive_impulse(
        &mut self,
        clip: usize,
        strength: f32,
        fade_in: f32,
        fade_out: f32,
        speed: f32,
    ) {
        let s = strength.clamp(0.0, 2.0);
        if s <= 1e-4 {
            return;
        }
        let rate = if speed.is_finite() {
            speed.max(0.01)
        } else {
            1.0
        };
        let impulse = AdditiveImpulseState {
            clip,
            time: 0.0,
            speed: rate,
            strength: s,
            fade_in: fade_in.max(1e-4),
            fade_out: fade_out.max(1e-4),
            current_weight: 0.0,
        };

        if self.additive_count >= MAX_ADDITIVE_IMPULSES {
            let mut evict_idx = 0usize;
            let mut min_w = f32::INFINITY;
            for (i, slot) in self.additive_impulses[..self.additive_count]
                .iter()
                .enumerate()
            {
                let w = slot.map(|imp| imp.current_weight).unwrap_or(0.0);
                if w < min_w {
                    min_w = w;
                    evict_idx = i;
                }
            }
            for i in (evict_idx + 1)..self.additive_count {
                self.additive_impulses[i - 1] = self.additive_impulses[i];
            }
            self.additive_count -= 1;
        }

        self.additive_impulses[self.additive_count] = Some(impulse);
        self.additive_count += 1;
    }

    /// Clears all active Layer 3 additive impulses immediately.
    pub fn clear_additive_impulses(&mut self) {
        self.additive_impulses = [None; MAX_ADDITIVE_IMPULSES];
        self.additive_count = 0;
    }

    /// Number of currently active Layer 3 additive impulses (`0..=MAX_ADDITIVE_IMPULSES`).
    pub fn active_additive_count(&self) -> usize {
        self.additive_count
    }

    /// Returns snapshots of all currently active Layer 3 additive impulses.
    pub fn active_additive_impulses(&self) -> Vec<AdditiveImpulseInfo> {
        let mut out = Vec::with_capacity(self.additive_count);
        for imp in self.additive_impulses[..self.additive_count].iter().flatten() {
            out.push(AdditiveImpulseInfo {
                clip: imp.clip,
                time: imp.time,
                weight: imp.current_weight,
            });
        }
        out
    }

    // --- Full-Body Override (e.g. Death / Vault) ---

    /// Triggers a full-body non-looping override clip that blends over all layers across `blend_in` seconds.
    ///
    /// When `hold_final_frame` is `true` (e.g. `death`), the pose stays locked on the final frame
    /// until [`Self::clear_full_body_override`] is called. When `false` (e.g. vaulting), it
    /// automatically blends back out to Layers 0..3 as the clip finishes.
    pub fn trigger_full_body_override(
        &mut self,
        clip: usize,
        blend_in: f32,
        hold_final_frame: bool,
    ) {
        let start_w = self.full_body_override.map(|o| o.weight).unwrap_or(0.0);
        let immediate = blend_in <= 1e-4;
        self.full_body_override = Some(FullBodyOverrideState {
            clip,
            time: 0.0,
            speed: 1.0,
            weight: if immediate { 1.0 } else { start_w },
            target_weight: 1.0,
            blend_rate: 1.0 / blend_in.max(1e-4),
            hold_final_frame,
            releasing: false,
        });
    }

    /// Smoothly releases an active full-body override back to Layers 0..3 over `blend_out` seconds.
    pub fn clear_full_body_override(&mut self, blend_out: f32) {
        if blend_out <= 1e-4 {
            self.full_body_override = None;
            return;
        }
        if let Some(ov) = self.full_body_override.as_mut() {
            ov.target_weight = 0.0;
            ov.blend_rate = 1.0 / blend_out.max(1e-4);
            ov.releasing = true;
        }
    }

    /// Returns `true` while a non-releasing full-body override owns the character state.
    pub fn is_full_body_override_active(&self) -> bool {
        self.full_body_override
            .map(|ov| !ov.releasing)
            .unwrap_or(false)
    }

    /// Clip index of the current full-body override (including while blending out), if any.
    pub fn full_body_override_clip(&self) -> Option<usize> {
        self.full_body_override.map(|ov| ov.clip)
    }

    /// Current blend weight (`0.0..=1.0`) of the full-body override.
    pub fn full_body_override_weight(&self) -> f32 {
        self.full_body_override.map(|ov| ov.weight).unwrap_or(0.0)
    }

    // --- Layer 4: Procedural Delta Hook ---

    /// Sets a persistent local procedural rotation offset for palette joint `joint_idx`.
    pub fn set_procedural_rotation(&mut self, joint_idx: usize, local_delta: Quat) {
        if joint_idx >= self.procedural_rotations.len() {
            self.procedural_rotations
                .resize(joint_idx + 1, Quat::IDENTITY);
        }
        self.procedural_rotations[joint_idx] = local_delta.normalize();
        self.has_procedural_rotations = true;
    }

    /// Resets all persistent Layer 4 procedural joint rotation offsets to [`Quat::IDENTITY`].
    pub fn clear_procedural_rotations(&mut self) {
        if self.has_procedural_rotations {
            self.procedural_rotations.fill(Quat::IDENTITY);
            self.has_procedural_rotations = false;
        }
    }

    // --- Simulation & Evaluation ---

    /// Advances all active layer clocks, crossfade weights, action envelopes, and additive impulses by `dt` seconds.
    pub fn advance(&mut self, model: &SkinnedModel, dt: f32) {
        self.advance_with_skeleton(&model.skeleton, dt);
    }

    pub(crate) fn advance_with_skeleton(&mut self, skeleton: &Skeleton, dt: f32) {
        let dt = if dt.is_finite() { dt.max(0.0) } else { 0.0 };
        let clips = &skeleton.clips;

        // Layer 0: Base locomotion
        self.base_track.advance(clips, dt);

        // Layer 1: Upper-body stance weight ramp & internal crossfade
        if (self.upper_stance_weight - self.upper_stance_target_weight).abs() > 1e-6 {
            let step = self.upper_stance_blend_rate * dt;
            if self.upper_stance_weight < self.upper_stance_target_weight {
                self.upper_stance_weight =
                    (self.upper_stance_weight + step).min(self.upper_stance_target_weight);
            } else {
                self.upper_stance_weight =
                    (self.upper_stance_weight - step).max(self.upper_stance_target_weight);
            }
        }
        if self.upper_stance_weight > 1e-5 {
            self.upper_stance_track.advance(clips, dt);
        } else if self.upper_stance_target_weight <= 1e-5 {
            self.upper_stance_track.clear();
        }

        // Layer 2: Upper-body one-shot action (0 -> 1 -> 0 envelope; forward or reverse)
        if let Some(mut act) = self.upper_action {
            let dur = clips.get(act.clip).map(|c| c.duration).unwrap_or(0.0);
            if dur <= 1e-4 {
                self.upper_action = None;
            } else if act.cancelling {
                act.elapsed = (act.elapsed + dt * act.speed).min(dur);
                act.cancel_elapsed += dt;
                let u = (act.cancel_elapsed / act.fade_out.max(1e-4)).clamp(0.0, 1.0);
                act.current_weight = act.cancel_start_weight * (1.0 - smoothstep01(u));
                if u >= 1.0 || act.current_weight <= 1e-4 {
                    self.upper_action = None;
                } else {
                    self.upper_action = Some(act);
                }
            } else {
                act.elapsed += dt * act.speed;
                if act.elapsed >= dur {
                    self.upper_action = None;
                } else {
                    let fi = act.fade_in.min(dur * 0.45).max(1e-4);
                    let fo = act.fade_out.min(dur * 0.45).max(1e-4);
                    let in_w = if act.elapsed < fi {
                        smoothstep01(act.elapsed / fi)
                    } else {
                        1.0
                    };
                    let out_w = if act.elapsed > dur - fo {
                        smoothstep01((dur - act.elapsed) / fo)
                    } else {
                        1.0
                    };
                    act.current_weight = (in_w * out_w).clamp(0.0, 1.0);
                    self.upper_action = Some(act);
                }
            }
        }

        // Layer 3: Additive impulse stack
        let mut write_idx = 0usize;
        for read_idx in 0..self.additive_count {
            let Some(mut imp) = self.additive_impulses[read_idx] else {
                continue;
            };
            let dur = clips.get(imp.clip).map(|c| c.duration).unwrap_or(0.0);
            imp.time += dt * imp.speed;
            if dur <= 1e-4 || imp.time >= dur {
                continue;
            }
            let fi = imp.fade_in.min(dur * 0.35).max(1e-4);
            let fo = imp.fade_out.min(dur * 0.50).max(1e-4);
            let in_w = if imp.time < fi {
                smoothstep01(imp.time / fi)
            } else {
                1.0
            };
            let out_w = if imp.time > dur - fo {
                smoothstep01((dur - imp.time) / fo)
            } else {
                1.0
            };
            imp.current_weight = (in_w * out_w * imp.strength).clamp(0.0, 2.0);
            self.additive_impulses[write_idx] = Some(imp);
            write_idx += 1;
        }
        self.additive_impulses[write_idx..MAX_ADDITIVE_IMPULSES].fill(None);
        self.additive_count = write_idx;

        // Full-body override
        if let Some(mut ov) = self.full_body_override {
            let dur = clips.get(ov.clip).map(|c| c.duration).unwrap_or(0.0);
            ov.time = (ov.time + dt * ov.speed).min(dur.max(0.0));

            if !ov.hold_final_frame && !ov.releasing && dur > 1e-4 {
                let fade_window = (1.0 / ov.blend_rate).min(dur * 0.5);
                if ov.time >= dur - fade_window {
                    ov.target_weight = 0.0;
                    ov.releasing = true;
                }
            }

            let step = ov.blend_rate * dt;
            if ov.weight < ov.target_weight {
                ov.weight = (ov.weight + step).min(ov.target_weight);
            } else if ov.weight > ov.target_weight {
                ov.weight = (ov.weight - step).max(ov.target_weight);
            }

            if ov.releasing && ov.weight <= 1e-4 {
                self.full_body_override = None;
            } else {
                self.full_body_override = Some(ov);
            }
        }
    }

    /// Evaluates all active pose layers into `out_pose` with the default empty procedural hook.
    pub fn evaluate(&self, model: &SkinnedModel, out_pose: &mut SkinnedPose) {
        self.evaluate_with_procedural(model, out_pose, |_| {});
    }

    /// Evaluates all active pose layers into `out_pose`, invoking `procedural_hook` (Layer 4)
    /// right before forward kinematics and skinning matrix generation.
    pub fn evaluate_with_procedural<F>(
        &self,
        model: &SkinnedModel,
        out_pose: &mut SkinnedPose,
        procedural_hook: F,
    ) where
        F: FnOnce(&mut ProceduralPoseContext<'_>),
    {
        self.evaluate_skeleton_with_procedural(&model.skeleton, out_pose, procedural_hook);
    }

    pub(crate) fn evaluate_skeleton_with_procedural<F>(
        &self,
        skel: &Skeleton,
        out_pose: &mut SkinnedPose,
        procedural_hook: F,
    ) where
        F: FnOnce(&mut ProceduralPoseContext<'_>),
    {
        let nodes = &skel.nodes;
        let clips = &skel.clips;
        let n = nodes.len();
        out_pose.ensure_size(n, skel.palette.len());

        let full_override_only = self
            .full_body_override
            .map(|ov| ov.weight >= 0.9999)
            .unwrap_or(false);

        if full_override_only {
            let ov = self.full_body_override.unwrap();
            sample_clip_trs(
                nodes,
                clips.get(ov.clip),
                ov.time,
                false,
                &mut out_pose.pose_trs,
            );
        } else {
            // Layer 0: Base locomotion
            self.base_track.evaluate_into(
                nodes,
                clips,
                &mut out_pose.pose_trs,
                &mut out_pose.scratch_trs,
                Some(&mut out_pose.layer_trs),
            );

            // Layer 1: Masked upper-body stance override
            if self.upper_stance_weight > 1e-4 && self.upper_stance_track.is_active() {
                let layer_w = smoothstep01(self.upper_stance_weight);
                self.upper_stance_track.evaluate_into(
                    nodes,
                    clips,
                    &mut out_pose.layer_trs,
                    &mut out_pose.scratch_trs,
                    None,
                );
                for i in 0..n {
                    let eff = (layer_w * self.upper_stance_mask.node_weight(i)).clamp(0.0, 1.0);
                    if eff > 1e-4 {
                        out_pose.pose_trs[i] =
                            out_pose.pose_trs[i].blend(out_pose.layer_trs[i], eff);
                    }
                }
            }

            // Layer 2: Masked upper-body one-shot action override (0 -> 1 -> 0)
            if let Some(act) = self.upper_action
                && act.current_weight > 1e-4
            {
                let clip_ref = clips.get(act.clip);
                let dur = clip_ref.map(|c| c.duration).unwrap_or(0.0);
                let sample_time = if act.reverse {
                    (dur - act.elapsed).clamp(0.0, dur)
                } else {
                    act.elapsed.clamp(0.0, dur)
                };
                sample_clip_trs(
                    nodes,
                    clip_ref,
                    sample_time,
                    false,
                    &mut out_pose.layer_trs,
                );
                for i in 0..n {
                    let eff =
                        (act.current_weight * self.upper_action_mask.node_weight(i)).clamp(0.0, 1.0);
                    if eff > 1e-4 {
                        out_pose.pose_trs[i] =
                            out_pose.pose_trs[i].blend(out_pose.layer_trs[i], eff);
                    }
                }
            }

            // Layer 3: Rotation-only additive impulse stack (relative to frame 0 reference pose)
            for imp in self.additive_impulses[..self.additive_count].iter().flatten() {
                if imp.current_weight <= 1e-4 {
                    continue;
                }
                let Some(clip) = clips.get(imp.clip) else {
                    continue;
                };
                sample_clip_rotations(nodes, clip, 0.0, false, &mut out_pose.ref_rot);
                sample_clip_rotations(nodes, clip, imp.time, false, &mut out_pose.sample_rot);
                for i in 0..n {
                    let w =
                        (imp.current_weight * self.additive_mask.node_weight(i)).clamp(0.0, 1.0);
                    if w > 1e-4 {
                        let mut delta_q =
                            (out_pose.ref_rot[i].conjugate() * out_pose.sample_rot[i]).normalize();
                        if delta_q.w < 0.0 {
                            delta_q = -delta_q;
                        }
                        out_pose.pose_trs[i].rotation = (out_pose.pose_trs[i].rotation
                            * Quat::IDENTITY.slerp(delta_q, w))
                        .normalize();
                    }
                }
            }

            // Partial full-body override blend-in / blend-out
            if let Some(ov) = self.full_body_override
                && ov.weight > 1e-4
            {
                let alpha = smoothstep01(ov.weight);
                sample_clip_trs(
                    nodes,
                    clips.get(ov.clip),
                    ov.time,
                    false,
                    &mut out_pose.layer_trs,
                );
                for i in 0..n {
                    out_pose.pose_trs[i] = out_pose.pose_trs[i].blend(out_pose.layer_trs[i], alpha);
                }
            }
        }

        // Layer 4: Persistent + per-frame procedural local joint offsets
        if self.has_procedural_rotations {
            for (joint_idx, &delta_q) in self.procedural_rotations.iter().enumerate() {
                if let Some(entry) = skel.palette.get(joint_idx)
                    && let Some(trs) = out_pose.pose_trs.get_mut(entry.node)
                {
                    trs.rotation = (trs.rotation * delta_q).normalize();
                }
            }
        }
        {
            let mut ctx = ProceduralPoseContext {
                skeleton: skel,
                pose_trs: &mut out_pose.pose_trs,
            };
            procedural_hook(&mut ctx);
        }

        skel.finalize_fk(out_pose);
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
    if interp == Interpolation::Step || i0 == i1 {
        return a;
    }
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
    if interp == Interpolation::Step || i0 == i1 {
        return a.normalize();
    }
    let b = vals[(i1 * stride + off).min(vals.len() - 1)];
    slerp_shortest(a, b, alpha)
}

fn resolve_clip_time(clip: &AnimClip, anim_time: f32, looping: bool) -> f32 {
    if clip.duration <= 1e-4 {
        0.0
    } else if looping {
        anim_time.rem_euclid(clip.duration)
    } else {
        anim_time.clamp(0.0, clip.duration)
    }
}

fn sample_clip_trs(
    nodes: &[NodeData],
    clip: Option<&AnimClip>,
    anim_time: f32,
    looping: bool,
    trs_out: &mut [JointTrs],
) {
    let n = nodes.len().min(trs_out.len());
    for i in 0..n {
        trs_out[i] = nodes[i].base_trs;
    }

    let Some(clip) = clip else {
        return;
    };
    let t = resolve_clip_time(clip, anim_time, looping);

    for ch in &clip.channels {
        if ch.target_node >= n {
            continue;
        }
        match &ch.values {
            ChannelValues::Translations(v) => {
                trs_out[ch.target_node].translation =
                    sample_vec3(v, &ch.times, t, ch.interpolation);
            }
            ChannelValues::Rotations(v) => {
                trs_out[ch.target_node].rotation = sample_quat(v, &ch.times, t, ch.interpolation);
            }
            ChannelValues::Scales(v) => {
                trs_out[ch.target_node].scale = sample_vec3(v, &ch.times, t, ch.interpolation);
            }
        }
    }
}

fn sample_clip_rotations(
    nodes: &[NodeData],
    clip: &AnimClip,
    anim_time: f32,
    looping: bool,
    rot_out: &mut [Quat],
) {
    let n = nodes.len().min(rot_out.len());
    for i in 0..n {
        rot_out[i] = nodes[i].base_trs.rotation;
    }
    let t = resolve_clip_time(clip, anim_time, looping);
    for ch in &clip.channels {
        if ch.target_node >= n {
            continue;
        }
        if let ChannelValues::Rotations(v) = &ch.values {
            rot_out[ch.target_node] = sample_quat(v, &ch.times, t, ch.interpolation);
        }
    }
}

/// Strips armature path prefixes and Mixamo namespace prefixes (`mixamorig:` or `mixamorig_`)
/// so `mixamorig:Spine`, `mixamorig_Spine`, and `Spine` normalize to the same canonical stem.
fn canonical_bone_stem(name: &str) -> &str {
    let after_path = name
        .rsplit_once(['|', '/'])
        .map(|(_, tail)| tail)
        .unwrap_or(name);
    if let Some((_, tail)) = after_path.rsplit_once(':') {
        return tail;
    }
    if after_path.len() > 10 && after_path[..10].eq_ignore_ascii_case("mixamorig_") {
        return &after_path[10..];
    }
    after_path
}

fn match_bone_name<'a, I>(names: I, needle: &str) -> Option<usize>
where
    I: Iterator<Item = &'a str> + Clone,
{
    if needle.is_empty() {
        return None;
    }
    let needle_stem = canonical_bone_stem(needle);
    let mut stem_hit = None;
    for (idx, name) in names.clone().enumerate() {
        if name.is_empty() {
            continue;
        }
        if name.eq_ignore_ascii_case(needle) {
            return Some(idx);
        }
        if stem_hit.is_none()
            && !needle_stem.is_empty()
            && canonical_bone_stem(name).eq_ignore_ascii_case(needle_stem)
        {
            stem_hit = Some(idx);
        }
    }
    stem_hit.or_else(|| match_name(names, needle))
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

    fn find_node(&self, needle: &str) -> Option<usize> {
        match_bone_name(self.nodes.iter().map(|n| n.name.as_str()), needle)
    }

    fn find_joint(&self, needle: &str) -> Option<usize> {
        let names = self.palette.iter().map(|e| {
            if e.node < self.nodes.len() {
                self.nodes[e.node].name.as_str()
            } else {
                ""
            }
        });
        match_bone_name(names, needle)
    }

    fn finalize_fk(&self, pose: &mut SkinnedPose) {
        let n = self.nodes.len();
        for i in 0..n {
            pose.locals[i] = pose.pose_trs[i].to_mat4();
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

        sample_clip_trs(
            &self.nodes,
            self.clips.get(clip_index),
            anim_time,
            true,
            &mut pose.pose_trs,
        );

        let alpha = blend.clamp(0.0, 1.0);
        if let Some((prev_idx, prev_time)) = prev_clip
            && alpha < 0.999
        {
            sample_clip_trs(
                &self.nodes,
                self.clips.get(prev_idx),
                prev_time,
                true,
                &mut pose.scratch_trs,
            );
            for i in 0..n {
                pose.pose_trs[i] = pose.scratch_trs[i].blend(pose.pose_trs[i], alpha);
            }
        }

        self.finalize_fk(pose);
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
        nodes.push(NodeData {
            name: node.name().unwrap_or("").to_string(),
            base_trs: JointTrs {
                translation: Vec3::from_array(t),
                rotation: safe_quat(r),
                scale: Vec3::from_array(s),
            },
            parent: None,
            children: node.children().map(|c| c.index()).collect(),
        });
    }
    for parent_idx in 0..nodes.len() {
        let child_indices = nodes[parent_idx].children.clone();
        for child_idx in child_indices {
            if let Some(child) = nodes.get_mut(child_idx) {
                child.parent = Some(parent_idx);
            }
        }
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
    /// Finds an animation clip by exact, suffix, or substring match (case-insensitive).
    pub fn find_clip(&self, needle: &str) -> Option<usize> {
        match_name(self.skeleton.clips.iter().map(|c| c.name.as_str()), needle)
    }

    /// Finds an animation clip by exact case-insensitive name match only (no substring fallback).
    pub fn find_clip_exact(&self, name: &str) -> Option<usize> {
        if name.is_empty() {
            return None;
        }
        self.skeleton
            .clips
            .iter()
            .position(|c| c.name.eq_ignore_ascii_case(name))
    }

    /// Builds a [`BoneMask`] marking `root_joint_name` and all of its descendants with `1.0`.
    pub fn bone_mask(&self, root_joint_name: &str) -> BoneMask {
        BoneMask::from_root(self, root_joint_name)
    }

    /// Creates a 4-layer [`PoseStack`] configured with default humanoid/Mixamo masks for this model.
    pub fn new_pose_stack(&self) -> PoseStack {
        PoseStack::new(self)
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

    #[test]
    fn match_name_prefers_exact_over_substring_for_clips() {
        let names = ["walk_back", "walk", "idle_smoking", "strafe_left"];
        assert_eq!(match_name(names.into_iter(), "walk"), Some(1));
        assert_eq!(match_name(names.into_iter(), "walk_back"), Some(0));
        assert_eq!(match_name(names.into_iter(), "idle"), Some(2));
        assert_eq!(match_name(names.into_iter(), "STRAFE_LEFT"), Some(3));
        assert_eq!(match_name(names.into_iter(), "missing"), None);
    }

    fn build_mixamo_test_skeleton(prefix: &str, clips: Vec<AnimClip>) -> Skeleton {
        // Node indices intentionally place Spine2 before Spine to ensure matching never
        // confuses Spine2 with Spine when node order is reversed.
        let names = [
            "Armature",
            &format!("{prefix}Spine2"),
            &format!("{prefix}Spine1"),
            &format!("{prefix}Spine"),
            &format!("{prefix}Hips"),
            &format!("{prefix}Neck"),
            &format!("{prefix}Head"),
            &format!("{prefix}RightArm"),
            &format!("{prefix}LeftUpLeg"),
            &format!("{prefix}RightUpLeg"),
        ];
        // Hierarchy:
        // 0 Armature -> 4 Hips -> { 3 Spine -> 2 Spine1 -> 1 Spine2 -> { 5 Neck -> 6 Head, 7 RightArm }, 8 LeftUpLeg, 9 RightUpLeg }
        let children: [Vec<usize>; 10] = [
            vec![4],
            vec![5, 7],
            vec![1],
            vec![2],
            vec![3, 8, 9],
            vec![6],
            vec![],
            vec![],
            vec![],
            vec![],
        ];
        let mut nodes: Vec<NodeData> = names
            .iter()
            .zip(children)
            .map(|(n, ch)| NodeData {
                name: (*n).to_string(),
                base_trs: JointTrs::IDENTITY,
                parent: None,
                children: ch,
            })
            .collect();
        for parent_idx in 0..nodes.len() {
            let ch = nodes[parent_idx].children.clone();
            for child_idx in ch {
                if let Some(child) = nodes.get_mut(child_idx) {
                    child.parent = Some(parent_idx);
                }
            }
        }
        // Palette joints: 0=Hips(4), 1=Spine(3), 2=Spine1(2), 3=Spine2(1), 4=Neck(5), 5=Head(6), 6=RightArm(7), 7=LeftUpLeg(8), 8=RightUpLeg(9)
        let palette_nodes = [4usize, 3, 2, 1, 5, 6, 7, 8, 9];
        let palette = palette_nodes
            .into_iter()
            .map(|node| PaletteEntry {
                node,
                inv_bind: Mat4::IDENTITY,
            })
            .collect();
        Skeleton {
            nodes,
            roots: vec![0],
            palette,
            clips,
            bounds_pad: 0.5,
        }
    }

    #[test]
    fn slerp_shortest_flips_antipodal_hemisphere() {
        let q1 = Quat::from_rotation_y(0.15);
        // Antipodal representation (-q2) represents the exact same 3D orientation as +q2,
        // but naive slerp without dot-check spins ~345 degrees the long way around.
        let q2_pos = Quat::from_rotation_y(0.35);
        let q2_neg = -q2_pos;
        assert!(q1.dot(q2_neg) < 0.0);

        let mid = slerp_shortest(q1, q2_neg, 0.5);
        let expected = Quat::from_rotation_y(0.25);
        assert!(
            mid.dot(expected).abs() > 0.9999,
            "slerp_shortest took long path: mid={mid:?} expected={expected:?}"
        );
    }

    #[test]
    fn bone_mask_handles_colon_and_underscore_mixamo_variants_with_soft_ramp() {
        for prefix in ["mixamorig:", "mixamorig_"] {
            let skel = build_mixamo_test_skeleton(prefix, Vec::new());

            // Querying with colon prefix must match underscore rigs and vice versa,
            // and never confuse Spine2 (node 1) with Spine (node 3).
            let mask_colon = BoneMask::from_root_in_skeleton(&skel, "mixamorig:Spine")
                .with_spine_soft_ramp_in_skeleton(&skel, 0.40, 0.75, 1.0);
            let mask_under = BoneMask::from_root_in_skeleton(&skel, "mixamorig_Spine")
                .with_spine_soft_ramp_in_skeleton(&skel, 0.40, 0.75, 1.0);

            for mask in [&mask_colon, &mask_under] {
                assert!(mask.is_matched());
                assert_eq!(mask.weight_by_name_in_skeleton(&skel, "Hips"), 0.0);
                assert_eq!(mask.weight_by_name_in_skeleton(&skel, "LeftUpLeg"), 0.0);
                assert_eq!(mask.weight_by_name_in_skeleton(&skel, "RightUpLeg"), 0.0);
                assert!((mask.weight_by_name_in_skeleton(&skel, "Spine") - 0.40).abs() < 1e-5);
                assert!((mask.weight_by_name_in_skeleton(&skel, "Spine1") - 0.75).abs() < 1e-5);
                assert!((mask.weight_by_name_in_skeleton(&skel, "Spine2") - 1.0).abs() < 1e-5);
                assert!((mask.weight_by_name_in_skeleton(&skel, "RightArm") - 1.0).abs() < 1e-5);
                assert!((mask.weight_by_name_in_skeleton(&skel, "Head") - 1.0).abs() < 1e-5);
            }

            // Spine1-rooted action mask leaves Spine at 0.0 while masking Spine1 and descendants.
            let act_mask = BoneMask::from_root_in_skeleton(&skel, "mixamorig:Spine1")
                .with_spine_soft_ramp_in_skeleton(&skel, 0.40, 0.85, 1.0);
            assert_eq!(act_mask.weight_by_name_in_skeleton(&skel, "Spine"), 0.0);
            assert!((act_mask.weight_by_name_in_skeleton(&skel, "Spine1") - 0.85).abs() < 1e-5);
            assert!((act_mask.weight_by_name_in_skeleton(&skel, "Spine2") - 1.0).abs() < 1e-5);
        }
    }

    #[test]
    fn pose_stack_layers_locomotion_stance_action_additive_override_and_procedural_zero_alloc() {
        // Clip 0 (walk): LeftUpLeg (node 8) pitches +0.6 rad, RightArm (node 7) pitches -0.4 rad.
        let clip_walk = AnimClip {
            name: "walk".to_string(),
            duration: 1.0,
            channels: vec![
                AnimChannel {
                    target_node: 8,
                    interpolation: Interpolation::Linear,
                    times: vec![0.0, 1.0],
                    values: ChannelValues::Rotations(vec![
                        Quat::from_rotation_x(0.6),
                        Quat::from_rotation_x(0.6),
                    ]),
                },
                AnimChannel {
                    target_node: 7,
                    interpolation: Interpolation::Linear,
                    times: vec![0.0, 1.0],
                    values: ChannelValues::Rotations(vec![
                        Quat::from_rotation_x(-0.4),
                        Quat::from_rotation_x(-0.4),
                    ]),
                },
            ],
        };

        // Clip 1 (weapon_aim): RightArm (node 7) pitches +1.2 rad, LeftUpLeg (node 8) pitches -0.9 rad (must be masked out!).
        let clip_aim = AnimClip {
            name: "weapon_aim".to_string(),
            duration: 1.0,
            channels: vec![
                AnimChannel {
                    target_node: 7,
                    interpolation: Interpolation::Linear,
                    times: vec![0.0, 1.0],
                    values: ChannelValues::Rotations(vec![
                        Quat::from_rotation_x(1.2),
                        Quat::from_rotation_x(1.2),
                    ]),
                },
                AnimChannel {
                    target_node: 8,
                    interpolation: Interpolation::Linear,
                    times: vec![0.0, 1.0],
                    values: ChannelValues::Rotations(vec![
                        Quat::from_rotation_x(-0.9),
                        Quat::from_rotation_x(-0.9),
                    ]),
                },
            ],
        };

        // Clip 2 (weapon_reload): one-shot 0.6s, RightArm rotates around Y by +1.0 rad.
        let clip_reload = AnimClip {
            name: "weapon_reload".to_string(),
            duration: 0.6,
            channels: vec![AnimChannel {
                target_node: 7,
                interpolation: Interpolation::Linear,
                times: vec![0.0, 0.6],
                values: ChannelValues::Rotations(vec![
                    Quat::from_rotation_y(1.0),
                    Quat::from_rotation_y(1.0),
                ]),
            }],
        };

        // Clip 3 (hit): 0.5s additive flinch — Spine2 (node 1) bends +0.2 -> +0.7 rad around X
        // (delta = +0.5 rad at peak), AND Hips (node 4) has XZ root translation drift that MUST be ignored!
        let clip_hit = AnimClip {
            name: "hit".to_string(),
            duration: 0.5,
            channels: vec![
                AnimChannel {
                    target_node: 1,
                    interpolation: Interpolation::Linear,
                    times: vec![0.0, 0.25, 0.5],
                    values: ChannelValues::Rotations(vec![
                        Quat::from_rotation_x(0.2),
                        Quat::from_rotation_x(0.7),
                        Quat::from_rotation_x(0.2),
                    ]),
                },
                AnimChannel {
                    target_node: 4,
                    interpolation: Interpolation::Linear,
                    times: vec![0.0, 0.5],
                    values: ChannelValues::Translations(vec![
                        Vec3::new(0.0, 1.0, 0.0),
                        Vec3::new(3.5, 1.0, -2.0),
                    ]),
                },
            ],
        };

        // Clip 4 (death): 0.4s full-body override pitching Hips (node 4) +1.5 rad by end frame.
        let clip_death = AnimClip {
            name: "death".to_string(),
            duration: 0.4,
            channels: vec![AnimChannel {
                target_node: 4,
                interpolation: Interpolation::Linear,
                times: vec![0.0, 0.4],
                values: ChannelValues::Rotations(vec![
                    Quat::IDENTITY,
                    Quat::from_rotation_x(1.5),
                ]),
            }],
        };

        let skel = build_mixamo_test_skeleton(
            "mixamorig:",
            vec![clip_walk, clip_aim, clip_reload, clip_hit, clip_death],
        );
        let mut stack = PoseStack::new_for_skeleton(&skel);
        let mut pose = SkinnedPose::new();

        // 1. Layer 0 (Walk) + Layer 1 (Aim): legs keep Walk (+0.6 X), RightArm overrides to Aim (+1.2 X).
        stack.set_base_clip(0, true, 0.15);
        stack.set_upper_stance(Some(1), true, 0.12);
        stack.set_upper_stance_weight_immediate(1.0);
        stack.advance_with_skeleton(&skel, 0.1);
        stack.evaluate_skeleton_with_procedural(&skel, &mut pose, |_| {});

        let pal_ptr = pose.palette.as_ptr();
        let trs_ptr = pose.pose_trs.as_ptr();

        let leg_rot = pose.joint_local_trs_in_skeleton(&skel, 7).unwrap().rotation;
        let arm_rot = pose.joint_local_trs_in_skeleton(&skel, 6).unwrap().rotation;
        assert!(leg_rot.dot(Quat::from_rotation_x(0.6)).abs() > 0.9999);
        assert!(arm_rot.dot(Quat::from_rotation_x(1.2)).abs() > 0.9999);

        // 2. Layer 2 (One-shot reload): eases in, overrides RightArm at mid-clip, and auto-clears after 0.6s.
        stack.trigger_upper_action(2, 0.1, 0.1, 1.0);
        stack.advance_with_skeleton(&skel, 0.3);
        assert!(stack.is_upper_action_active());
        assert!((stack.upper_action_weight() - 1.0).abs() < 1e-4);
        stack.evaluate_skeleton_with_procedural(&skel, &mut pose, |_| {});
        let arm_reload = pose.joint_local_trs_in_skeleton(&skel, 6).unwrap().rotation;
        assert!(arm_reload.dot(Quat::from_rotation_y(1.0)).abs() > 0.9999);

        stack.advance_with_skeleton(&skel, 0.35);
        assert!(!stack.is_upper_action_active());

        // 3. Layer 3 (Stacked additive impulses): push 2 rapid consecutive hits; legs & Hips XZ never drift!
        stack.push_additive(3, 0.8);
        stack.advance_with_skeleton(&skel, 0.10);
        stack.push_additive(3, 0.8);
        stack.advance_with_skeleton(&skel, 0.12);
        assert_eq!(stack.active_additive_count(), 2);
        stack.evaluate_skeleton_with_procedural(&skel, &mut pose, |_| {});

        let hips_trs = pose.joint_local_trs_in_skeleton(&skel, 0).unwrap();
        assert!(
            hips_trs.translation.length() < 1e-5,
            "Additive hit leaked root translation: {:?}",
            hips_trs.translation
        );
        let leg_after_hit = pose.joint_local_trs_in_skeleton(&skel, 7).unwrap().rotation;
        assert!(leg_after_hit.dot(Quat::from_rotation_x(0.6)).abs() > 0.9999);
        let spine2_rot = pose.joint_local_trs_in_skeleton(&skel, 3).unwrap().rotation;
        assert!(
            spine2_rot.angle_between(Quat::IDENTITY) > 0.45,
            "Stacked additive hits should bend Spine2 significantly"
        );

        // 4. Layer 4 (Procedural delta hook): rotate Head (palette joint 5) by +0.35 rad Y.
        stack.evaluate_skeleton_with_procedural(&skel, &mut pose, |ctx| {
            let head = ctx.find_joint("Head").unwrap();
            ctx.apply_local_rotation(head, Quat::from_rotation_y(0.35));
        });
        let head_rot = pose.joint_local_trs_in_skeleton(&skel, 5).unwrap().rotation;
        assert!(head_rot.dot(Quat::from_rotation_y(0.35)).abs() > 0.9999);

        // 5. Full-body override (death): blends to 1.0 and holds final frame (+1.5 rad X on Hips).
        stack.trigger_full_body_override(4, 0.10, true);
        stack.advance_with_skeleton(&skel, 0.60);
        assert!(stack.is_full_body_override_active());
        stack.evaluate_skeleton_with_procedural(&skel, &mut pose, |_| {});
        let hips_dead = pose.joint_local_trs_in_skeleton(&skel, 0).unwrap().rotation;
        assert!(hips_dead.dot(Quat::from_rotation_x(1.5)).abs() > 0.9999);

        // Confirm zero heap reallocations occurred across all layered pose evaluations.
        assert_eq!(pose.palette.as_ptr(), pal_ptr);
        assert_eq!(pose.pose_trs.as_ptr(), trs_ptr);
    }

    #[test]
    fn pose_stack_upper_action_reverse_playback_samples_backwards_and_tracks_progress() {
        // Clip 0 (base): RightArm (node 7) stays at identity.
        let clip_idle = AnimClip {
            name: "idle".to_string(),
            duration: 1.0,
            channels: vec![AnimChannel {
                target_node: 7,
                interpolation: Interpolation::Linear,
                times: vec![0.0, 1.0],
                values: ChannelValues::Rotations(vec![Quat::IDENTITY, Quat::IDENTITY]),
            }],
        };

        // Clip 1 (holster): 1.0s linear rotation of RightArm (node 7) from 0.0 rad -> +1.0 rad around Y.
        let clip_holster = AnimClip {
            name: "weapon_holster".to_string(),
            duration: 1.0,
            channels: vec![AnimChannel {
                target_node: 7,
                interpolation: Interpolation::Linear,
                times: vec![0.0, 1.0],
                values: ChannelValues::Rotations(vec![
                    Quat::from_rotation_y(0.0),
                    Quat::from_rotation_y(1.0),
                ]),
            }],
        };

        let skel = build_mixamo_test_skeleton("mixamorig:", vec![clip_idle, clip_holster]);
        let mut stack = PoseStack::new_for_skeleton(&skel);
        let mut pose = SkinnedPose::new();
        stack.set_base_clip(0, true, 0.0);

        stack.trigger_upper_action_reverse(1, 0.10, 0.10, 1.0);
        assert!(stack.is_upper_action_active());
        assert!(stack.upper_action_is_reverse());
        assert_eq!(stack.upper_action_progress_in_skeleton(&skel), Some(0.0));

        // At 25% progress (elapsed=0.25s), reverse sample_time = 0.75s -> +0.75 rad Y.
        stack.advance_with_skeleton(&skel, 0.25);
        assert!((stack.upper_action_progress_in_skeleton(&skel).unwrap() - 0.25).abs() < 1e-4);
        assert!((stack.upper_action_weight() - 1.0).abs() < 1e-4);
        stack.evaluate_skeleton_with_procedural(&skel, &mut pose, |_| {});
        let rot_25 = pose.joint_local_trs_in_skeleton(&skel, 6).unwrap().rotation;
        assert!(
            rot_25.dot(Quat::from_rotation_y(0.75)).abs() > 0.9999,
            "expected +0.75 rad Y at 25% reverse progress, got {rot_25:?}"
        );

        // At 75% progress (elapsed=0.75s), reverse sample_time = 0.25s -> +0.25 rad Y.
        stack.advance_with_skeleton(&skel, 0.50);
        assert!((stack.upper_action_progress_in_skeleton(&skel).unwrap() - 0.75).abs() < 1e-4);
        stack.evaluate_skeleton_with_procedural(&skel, &mut pose, |_| {});
        let rot_75 = pose.joint_local_trs_in_skeleton(&skel, 6).unwrap().rotation;
        assert!(
            rot_75.dot(Quat::from_rotation_y(0.25)).abs() > 0.9999,
            "expected +0.25 rad Y at 75% reverse progress, got {rot_75:?}"
        );

        // Completing past 1.0s clears the Layer 2 action cleanly.
        stack.advance_with_skeleton(&skel, 0.30);
        assert!(!stack.is_upper_action_active());
        assert!(!stack.upper_action_is_reverse());
        assert_eq!(stack.upper_action_progress_in_skeleton(&skel), None);
    }

    #[test]
    fn procedural_apply_model_rotation_pitches_purely_vertically_outside_spine_yaw_twist() {
        // Reproduce Mixamo's Armature (+90° X) -> Hips (-90° X) -> yaw-twisted spine (~43° Y)
        // and verify that model-space X pitch tilts RightArm purely in the model YZ plane
        // with zero sideways roll and zero X-drift on forward/up axes.
        let mut skel = build_mixamo_test_skeleton("mixamorig:", Vec::new());
        skel.nodes[0].base_trs.rotation = Quat::from_rotation_x(std::f32::consts::FRAC_PI_2);
        skel.nodes[4].base_trs.rotation = Quat::from_rotation_x(-std::f32::consts::FRAC_PI_2);
        // Simulate Mixamo Rifle Aiming Idle twisting Spine/Spine1/Spine2 in yaw (+43° total)
        // while RightArm counter-rotates (-43°) to point straight along model +Z when yaw is compensated.
        let yaw_twist_rad = 43.0_f32.to_radians();
        skel.nodes[3].base_trs.rotation = Quat::from_rotation_y(yaw_twist_rad * 0.30);
        skel.nodes[2].base_trs.rotation = Quat::from_rotation_y(yaw_twist_rad * 0.35);
        skel.nodes[1].base_trs.rotation = Quat::from_rotation_y(yaw_twist_rad * 0.35);
        // RightArm has a residual counter-rotation so after -43° local yaw compensation on spine,
        // wait: if Spine has +43° and Layer 4 applies -43° local yaw, RightArm is aligned with +Z.
        let stack = PoseStack::new_for_skeleton(&skel);
        let mut pose = SkinnedPose::new();

        for aim_pitch_deg in [60.0_f32, -55.0_f32] {
            let aim_pitch_rad = aim_pitch_deg.to_radians();
            stack.evaluate_skeleton_with_procedural(&skel, &mut pose, |ctx| {
                let chain = [
                    (ctx.find_joint("Spine").unwrap(), 0.30_f32),
                    (ctx.find_joint("Spine1").unwrap(), 0.35_f32),
                    (ctx.find_joint("Spine2").unwrap(), 0.35_f32),
                ];
                // Pass 1: apply local yaw compensation (just like aim_spine_yaw_offset_deg)
                for (j, frac) in chain {
                    ctx.apply_local_rotation(j, Quat::from_rotation_y(-yaw_twist_rad * frac));
                }
                // Pass 2: apply model-space pitch outside the twisted spine
                // (negative rotation around model +X tilts +Z UP)
                for (j, frac) in chain {
                    ctx.apply_model_rotation(j, Quat::from_rotation_x(-aim_pitch_rad * frac));
                }
            });

            let right_arm_idx = skel.find_joint("RightArm").unwrap();
            let arm_mat = pose.joint_model_matrix(right_arm_idx);
            let fwd = arm_mat.transform_vector3(Vec3::Z).normalize();
            let up = arm_mat.transform_vector3(Vec3::Y).normalize();
            let left = arm_mat.transform_vector3(Vec3::X).normalize();

            assert!(
                fwd.x.abs() < 1e-4,
                "aim_pitch={aim_pitch_deg}deg induced yaw/horizontal drift: fwd={fwd:?}"
            );
            assert!(
                (fwd.y - aim_pitch_rad.sin()).abs() < 1e-4
                    && (fwd.z - aim_pitch_rad.cos()).abs() < 1e-4,
                "aim_pitch={aim_pitch_deg}deg vertical pitch mismatch: fwd={fwd:?}"
            );
            assert!(
                left.y.abs() < 1e-4 && up.x.abs() < 1e-4,
                "aim_pitch={aim_pitch_deg}deg induced sideways roll: up={up:?} left={left:?}"
            );
        }

        // Verify zero-roll Neck/Head model-space look-at (Ry(yaw) * Rx(-pitch))
        let yaw = 45.0_f32.to_radians();
        let pitch = 25.0_f32.to_radians();
        stack.evaluate_skeleton_with_procedural(&skel, &mut pose, |ctx| {
            let head_chain = [
                (ctx.find_joint("Neck").unwrap(), 0.40_f32),
                (ctx.find_joint("Head").unwrap(), 0.60_f32),
            ];
            // Reset spine twist on this check via model-space yaw cancel
            for (j, frac) in [
                (ctx.find_joint("Spine").unwrap(), 0.30_f32),
                (ctx.find_joint("Spine1").unwrap(), 0.35_f32),
                (ctx.find_joint("Spine2").unwrap(), 0.35_f32),
            ] {
                ctx.apply_local_rotation(j, Quat::from_rotation_y(-yaw_twist_rad * frac));
            }
            for (j, frac) in head_chain {
                ctx.apply_model_rotation(j, Quat::from_rotation_x(-pitch * frac));
            }
            for (j, frac) in head_chain {
                ctx.apply_model_rotation(j, Quat::from_rotation_y(yaw * frac));
            }
        });
        let head_mat = pose.joint_model_matrix(skel.find_joint("Head").unwrap());
        let h_left = head_mat.transform_vector3(Vec3::X).normalize();
        let h_fwd = head_mat.transform_vector3(Vec3::Z).normalize();
        assert!(
            h_left.y.abs() < 1e-4,
            "Head look-at induced roll: left={h_left:?}"
        );
        assert!(
            (h_fwd.y - pitch.sin()).abs() < 1e-4
                && (h_fwd.x - yaw.sin() * pitch.cos()).abs() < 1e-4,
            "Head look-at direction mismatch: fwd={h_fwd:?}"
        );
    }

    #[test]
    fn pose_stack_phase_synced_base_blend_pair_syncs_different_durations_with_zero_allocs() {
        // Clip 0 (walk): 2.0s duration, LeftUpLeg (node 8) sweeps 0.0 -> +0.4 rad across cycle.
        let clip_walk = AnimClip {
            name: "walk".to_string(),
            duration: 2.0,
            channels: vec![AnimChannel {
                target_node: 8,
                interpolation: Interpolation::Linear,
                times: vec![0.0, 2.0],
                values: ChannelValues::Rotations(vec![
                    Quat::from_rotation_x(0.0),
                    Quat::from_rotation_x(0.4),
                ]),
            }],
        };
        // Clip 1 (run): 1.0s duration, LeftUpLeg (node 8) sweeps 0.0 -> +1.2 rad across cycle.
        let clip_run = AnimClip {
            name: "run".to_string(),
            duration: 1.0,
            channels: vec![AnimChannel {
                target_node: 8,
                interpolation: Interpolation::Linear,
                times: vec![0.0, 1.0],
                values: ChannelValues::Rotations(vec![
                    Quat::from_rotation_x(0.0),
                    Quat::from_rotation_x(1.2),
                ]),
            }],
        };
        // Clip 2 (idle): 1.0s duration, LeftUpLeg (node 8) at identity.
        let clip_idle = AnimClip {
            name: "idle".to_string(),
            duration: 1.0,
            channels: vec![AnimChannel {
                target_node: 8,
                interpolation: Interpolation::Linear,
                times: vec![0.0, 1.0],
                values: ChannelValues::Rotations(vec![Quat::IDENTITY, Quat::IDENTITY]),
            }],
        };

        let skel = build_mixamo_test_skeleton("mixamorig:", vec![clip_walk, clip_run, clip_idle]);
        let mut stack = PoseStack::new_for_skeleton(&skel);
        let mut pose = SkinnedPose::new();

        // Start in idle, then crossfade into 50/50 phase-synced walk<->run blend pair.
        stack.set_base_clip(2, true, 0.0);
        stack.evaluate_skeleton_with_procedural(&skel, &mut pose, |_| {});
        let pal_ptr = pose.palette.as_ptr();
        let trs_ptr = pose.pose_trs.as_ptr();

        // Blended duration at w=0.5 is 0.5*2.0 + 0.5*1.0 = 1.5s.
        stack.set_base_blend_pair_in_skeleton(&skel, 0, 1, 0.5, 0.2);
        assert_eq!(stack.base_clip(), Some(0));
        assert_eq!(stack.base_sync_clip(), Some(1));
        assert!((stack.base_blend_weight() - 0.5).abs() < 1e-5);

        // Advance 0.75s -> completes 0.2s crossfade AND reaches exact phase 0.5 (0.75 / 1.5)!
        // At phase 0.5: walk = +0.2 rad, run = +0.6 rad -> 50/50 blend = +0.4 rad.
        stack.advance_with_skeleton(&skel, 0.75);
        assert!((stack.base_phase() - 0.5).abs() < 1e-4);
        stack.evaluate_skeleton_with_procedural(&skel, &mut pose, |_| {});
        let leg_mid = pose.joint_local_trs_in_skeleton(&skel, 7).unwrap().rotation;
        assert!(
            leg_mid.dot(Quat::from_rotation_x(0.4)).abs() > 0.9999,
            "expected +0.4 rad X at 50/50 phase=0.5, got {leg_mid:?}"
        );

        // Updating weight in place to 1.0 must NOT restart phase or trigger a new crossfade slot!
        stack.set_base_blend_pair_in_skeleton(&skel, 0, 1, 1.0, 0.2);
        assert_eq!(stack.base_fading_count(), 0);
        assert!((stack.base_phase() - 0.5).abs() < 1e-4);
        stack.evaluate_skeleton_with_procedural(&skel, &mut pose, |_| {});
        let leg_run = pose.joint_local_trs_in_skeleton(&skel, 7).unwrap().rotation;
        assert!(
            leg_run.dot(Quat::from_rotation_x(0.6)).abs() > 0.9999,
            "expected +0.6 rad X at run w=1.0 phase=0.5, got {leg_run:?}"
        );

        // Confirm zero heap reallocations across blend-pair crossfades and evaluations.
        assert_eq!(pose.palette.as_ptr(), pal_ptr);
        assert_eq!(pose.pose_trs.as_ptr(), trs_ptr);
    }

    #[test]
    fn aim_strafe_hips_normalization_and_spine_counter_twist_keep_upper_body_locked_without_roll() {
        // Reproduce Mixamo Armature (+90° X) -> Hips (-90° X + baked ±84° strafe yaw)
        // + residual Spine/Spine1 leak (-9.5° / +8.7°), then verify:
        // 1. Pass 1 normalizes Hips to target ±30° pelvis turn
        // 2. Pass 2 counter-twists Spine (40%) / Spine1 (35%) / Spine2 (25%) so Spine2 hits 0.0°
        // 3. Pass 3 applies -43° weapon aim yaw offset -> Spine2 sits at exact -43°
        // 4. Pass 4 pitches vertically ±50° with ZERO roll and ZERO horizontal aim drift!
        let mut skel = build_mixamo_test_skeleton("mixamorig:", Vec::new());
        skel.nodes[0].base_trs.rotation = Quat::from_rotation_x(std::f32::consts::FRAC_PI_2);
        let stack = PoseStack::new_for_skeleton(&skel);
        let mut pose = SkinnedPose::new();

        for (baked_hips_deg, residual_deg, target_pelvis_deg, aim_pitch_deg) in [
            (83.4_f32, -9.5_f32, 30.0_f32, 50.0_f32),
            (-84.2_f32, 8.7_f32, -30.0_f32, -45.0_f32),
        ] {
            // Hips base rotation: undo Armature +90°X and apply baked strafe yaw in model space
            skel.nodes[4].base_trs.rotation = Quat::from_rotation_x(-std::f32::consts::FRAC_PI_2)
                * Quat::from_rotation_y(baked_hips_deg.to_radians());
            // Residual lower-body strafe spine leak on Spine (node 3) and Spine1 (node 2)
            skel.nodes[3].base_trs.rotation =
                Quat::from_rotation_y((residual_deg * 0.4).to_radians());
            skel.nodes[2].base_trs.rotation =
                Quat::from_rotation_y((residual_deg * 0.6).to_radians());
            skel.nodes[1].base_trs.rotation = Quat::IDENTITY;
            // RightArm (node 7) points +43° left of Spine2 so -43° aim_spine_yaw_offset_deg aims straight +Z
            skel.nodes[7].base_trs.rotation = Quat::from_rotation_y(43.0_f32.to_radians());

            let aim_pitch_rad = aim_pitch_deg.to_radians();
            stack.evaluate_skeleton_with_procedural(&skel, &mut pose, |ctx| {
                let hips = ctx.find_joint("Hips").unwrap();
                let spine = ctx.find_joint("Spine").unwrap();
                let spine1 = ctx.find_joint("Spine1").unwrap();
                let spine2 = ctx.find_joint("Spine2").unwrap();

                // Pass 1: Normalize Hips to target pelvis angle
                let hf = ctx.joint_model_rotation(hips).unwrap() * Vec3::Z;
                let baked_yaw = hf.x.atan2(hf.z);
                let delta = target_pelvis_deg.to_radians() - baked_yaw;
                ctx.apply_model_rotation(hips, Quat::from_rotation_y(delta));

                // Pass 2: 40/35/25 Spine counter-twist canceling net Hips + residual leak
                let s2f = ctx.joint_model_rotation(spine2).unwrap() * Vec3::Z;
                let pre_aim_s2_yaw = s2f.x.atan2(s2f.z);
                for (j, frac) in [(spine, 0.40_f32), (spine1, 0.35_f32), (spine2, 0.25_f32)] {
                    ctx.apply_model_rotation(j, Quat::from_rotation_y(-pre_aim_s2_yaw * frac));
                }

                // Pass 3: -43° weapon aim yaw offset
                for (j, frac) in [(spine, 0.30_f32), (spine1, 0.35_f32), (spine2, 0.35_f32)] {
                    ctx.apply_local_rotation(j, Quat::from_rotation_y(-43.0_f32.to_radians() * frac));
                }

                // Pass 4: Model-space vertical aim pitch
                for (j, frac) in [(spine, 0.30_f32), (spine1, 0.35_f32), (spine2, 0.35_f32)] {
                    ctx.apply_model_rotation(j, Quat::from_rotation_x(-aim_pitch_rad * frac));
                }
            });

            // Verify Hips sits at exact target pelvis angle (±30°)
            let hips_mat = pose.joint_model_matrix(skel.find_joint("Hips").unwrap());
            let hips_fwd = hips_mat.transform_vector3(Vec3::Z).normalize();
            let final_hips_deg = hips_fwd.x.atan2(hips_fwd.z).to_degrees();
            assert!(
                (final_hips_deg - target_pelvis_deg).abs() < 1e-3,
                "Hips yaw mismatch: got {final_hips_deg} expected {target_pelvis_deg}"
            );

            // Verify RightArm (aim vector) points dead center along YZ aim plane with ZERO drift & ZERO roll!
            let arm_mat = pose.joint_model_matrix(skel.find_joint("RightArm").unwrap());
            let fwd = arm_mat.transform_vector3(Vec3::Z).normalize();
            let left = arm_mat.transform_vector3(Vec3::X).normalize();
            let up = arm_mat.transform_vector3(Vec3::Y).normalize();
            assert!(
                fwd.x.abs() < 1e-4,
                "Strafe + pitch induced horizontal aim drift: fwd={fwd:?}"
            );
            assert!(
                (fwd.y - aim_pitch_rad.sin()).abs() < 1e-4
                    && (fwd.z - aim_pitch_rad.cos()).abs() < 1e-4,
                "Strafe + pitch vertical angle mismatch: fwd={fwd:?}"
            );
            assert!(
                left.y.abs() < 1e-4 && up.x.abs() < 1e-4,
                "Strafe + pitch induced sideways roll: up={up:?} left={left:?}"
            );
        }
    }
}
