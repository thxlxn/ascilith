use bytemuck::{Pod, Zeroable};
use glam::{Mat4, Vec2, Vec3, Vec4};

/// Default minimum screen-space width in pixels for [`VfxBeam`] ribbons.
pub const DEFAULT_MIN_BEAM_PX: f32 = 1.5;
/// Default minimum screen-space size in pixels for billboarded [`VfxQuad`] particles.
pub const DEFAULT_MIN_QUAD_PX: f32 = 1.25;

/// Procedural fragment shape for [`VfxQuad`] billboards and world-aligned planes.
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub enum VfxQuadShape {
    /// Soft radial disc (default for smoke, soft glows, and surface decals).
    #[default]
    SoftDisc = 0,
    /// Jagged asymmetric multi-ray star/cross burst with an incandescent hot core.
    StarBurst = 1,
}

/// Camera-aligned HDR ribbon quad for gun tracers, laser sights, and electrical arcs.
#[derive(Copy, Clone, Debug)]
pub struct VfxBeam {
    /// World-space starting endpoint (tail when `tail_fade > 0.0`).
    pub start: Vec3,
    /// World-space ending endpoint (leading head when `tail_fade > 0.0`).
    pub end: Vec3,
    /// World-space ribbon width.
    pub width: f32,
    /// Linear HDR RGBA color and alpha.
    pub color: Vec4,
    /// Optional `[0.0, 1.0]` taper from `start` (tail) to `end` (hot leading head)
    /// for moving tracers, spark streaks, and directional flame plumes.
    pub tail_fade: f32,
}

impl VfxBeam {
    /// Creates a new HDR ribbon beam from `start` to `end`.
    pub fn new(start: Vec3, end: Vec3, width: f32, color: Vec4) -> Self {
        Self {
            start,
            end,
            width,
            color,
            tail_fade: 0.0,
        }
    }

    /// Configures directional tail-to-head taper (`0.0` = uniform beam, `1.0` = faded tail, hot leading head).
    pub fn with_tail_fade(mut self, tail_fade: f32) -> Self {
        self.tail_fade = tail_fade.clamp(0.0, 1.0);
        self
    }

    /// Computes a conservative world-space AABB for frustum culling.
    pub fn aabb(&self) -> (Vec3, Vec3) {
        let pad = Vec3::splat(self.width.abs().max(0.05));
        (self.start.min(self.end) - pad, self.start.max(self.end) + pad)
    }
}

/// Camera-facing billboard (`billboard == true`: muzzle flashes, sparks, smoke, rain/ash)
/// or world-aligned surface quad (`billboard == false`: ground scorch/blood/puddle decals
/// rendered with small depth bias).
#[derive(Copy, Clone, Debug)]
pub struct VfxQuad {
    /// World-space center position.
    pub position: Vec3,
    /// Surface normal used when `billboard` is `false`.
    pub normal: Vec3,
    /// Quad width and height in world units.
    pub size: Vec2,
    /// In-plane rotation in radians.
    pub rotation: f32,
    /// Linear HDR RGBA color and alpha.
    pub color: Vec4,
    /// `true` for camera-facing particles, `false` for world-aligned decals.
    pub billboard: bool,
    /// `true` for additive blending, `false` for standard alpha blending.
    pub additive: bool,
    /// Procedural fragment mask shape (`SoftDisc` by default, or `StarBurst`).
    pub shape: VfxQuadShape,
}

impl VfxQuad {
    /// Creates a camera-facing billboard quad.
    pub fn billboard(
        position: Vec3,
        size: Vec2,
        rotation: f32,
        color: Vec4,
        additive: bool,
    ) -> Self {
        Self {
            position,
            normal: Vec3::Y,
            size,
            rotation,
            color,
            billboard: true,
            additive,
            shape: VfxQuadShape::SoftDisc,
        }
    }

    /// Creates a world-aligned surface decal quad oriented by `normal`.
    pub fn decal(
        position: Vec3,
        normal: Vec3,
        size: Vec2,
        rotation: f32,
        color: Vec4,
        additive: bool,
    ) -> Self {
        Self {
            position,
            normal,
            size,
            rotation,
            color,
            billboard: false,
            additive,
            shape: VfxQuadShape::SoftDisc,
        }
    }

    /// Sets the procedural fragment mask shape for this quad.
    pub fn with_shape(mut self, shape: VfxQuadShape) -> Self {
        self.shape = shape;
        self
    }

    /// Computes a conservative world-space AABB for frustum culling.
    pub fn aabb(&self) -> (Vec3, Vec3) {
        let half_diag = (self.size.abs().length() * 0.5).max(0.05);
        let pad = Vec3::splat(half_diag);
        (self.position - pad, self.position + pad)
    }
}

/// Reusable per-frame list of pre-ASCII HDR beams, particles, and decals.
/// Hold one across frames and call [`Self::clear`] to avoid per-frame heap allocations.
#[derive(Clone, Debug)]
pub struct VfxDrawList {
    /// Ribbon beams submitted for this frame.
    pub beams: Vec<VfxBeam>,
    /// Billboard particles and world decals submitted for this frame.
    pub quads: Vec<VfxQuad>,
    /// Minimum screen-space pixel width for [`VfxBeam`] ribbons across the zoom range.
    /// Set to `0.0` to disable screen-space minimum width clamping.
    pub min_beam_px: f32,
    /// Minimum screen-space pixel size for billboarded [`VfxQuad`] particles (sparks, rain/ash).
    /// World-aligned decals (`billboard == false`) are not screen-clamped.
    /// Set to `0.0` to disable screen-space minimum size clamping.
    pub min_quad_px: f32,
}

impl Default for VfxDrawList {
    fn default() -> Self {
        Self {
            beams: Vec::new(),
            quads: Vec::new(),
            min_beam_px: DEFAULT_MIN_BEAM_PX,
            min_quad_px: DEFAULT_MIN_QUAD_PX,
        }
    }
}

impl VfxDrawList {
    /// Creates an empty VFX draw list.
    pub fn new() -> Self {
        Self::default()
    }

    /// Creates an empty VFX draw list with pre-allocated capacities.
    pub fn with_capacity(beams: usize, quads: usize) -> Self {
        Self {
            beams: Vec::with_capacity(beams),
            quads: Vec::with_capacity(quads),
            min_beam_px: DEFAULT_MIN_BEAM_PX,
            min_quad_px: DEFAULT_MIN_QUAD_PX,
        }
    }

    /// Clears all queued beams and quads while preserving capacity.
    pub fn clear(&mut self) {
        self.beams.clear();
        self.quads.clear();
    }

    /// Returns `true` if no beams or quads are queued.
    pub fn is_empty(&self) -> bool {
        self.beams.is_empty() && self.quads.is_empty()
    }

    /// Queues a ribbon beam.
    pub fn push_beam(&mut self, beam: VfxBeam) {
        self.beams.push(beam);
    }

    /// Queues a billboard or decal quad.
    pub fn push_quad(&mut self, quad: VfxQuad) {
        self.quads.push(quad);
    }

    /// Convenience helper to queue a camera-facing billboard particle.
    pub fn push_billboard(
        &mut self,
        position: Vec3,
        size: Vec2,
        rotation: f32,
        color: Vec4,
        additive: bool,
    ) {
        self.quads
            .push(VfxQuad::billboard(position, size, rotation, color, additive));
    }

    /// Convenience helper to queue an additive camera-facing star-burst billboard (e.g. flash/spark core).
    pub fn push_star_burst(
        &mut self,
        position: Vec3,
        size: Vec2,
        rotation: f32,
        color: Vec4,
    ) {
        self.quads.push(
            VfxQuad::billboard(position, size, rotation, color, true)
                .with_shape(VfxQuadShape::StarBurst),
        );
    }

    /// Convenience helper to queue an alpha-blended world-aligned surface decal.
    pub fn push_decal(
        &mut self,
        position: Vec3,
        normal: Vec3,
        size: Vec2,
        rotation: f32,
        color: Vec4,
    ) {
        self.quads
            .push(VfxQuad::decal(position, normal, size, rotation, color, false));
    }
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
pub(crate) struct VfxUniforms {
    pub view_proj: [[f32; 4]; 4],
    pub cam_pos: [f32; 4],       // xyz = camera eye, w = elapsed time
    pub cam_right: [f32; 4],     // xyz = camera right, w = min_beam_px
    pub cam_up: [f32; 4],        // xyz = camera up, w = min_quad_px
    pub screen_params: [f32; 4], // x = vp_w, y = vp_h, z = tan(fov/2) / vp_h, w = 0.0
}

impl VfxUniforms {
    pub fn initial() -> Self {
        Self::new(
            Mat4::IDENTITY,
            Vec3::new(0.0, 9.6, 9.4),
            Vec3::X,
            Vec3::Y,
            1920.0,
            1080.0,
            42.0,
            0.0,
            DEFAULT_MIN_BEAM_PX,
            DEFAULT_MIN_QUAD_PX,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn new(
        view_proj: Mat4,
        cam_pos: Vec3,
        cam_right: Vec3,
        cam_up: Vec3,
        viewport_w: f32,
        viewport_h: f32,
        fov_deg: f32,
        elapsed: f32,
        min_beam_px: f32,
        min_quad_px: f32,
    ) -> Self {
        let vh = viewport_h.max(1.0);
        let vw = viewport_w.max(1.0);
        let half_fov = fov_deg.clamp(5.0, 150.0).to_radians() * 0.5;
        let tan_half_fov_over_h = half_fov.tan() / vh;
        Self {
            view_proj: view_proj.to_cols_array_2d(),
            cam_pos: [cam_pos.x, cam_pos.y, cam_pos.z, elapsed],
            cam_right: [cam_right.x, cam_right.y, cam_right.z, min_beam_px.max(0.0)],
            cam_up: [cam_up.x, cam_up.y, cam_up.z, min_quad_px.max(0.0)],
            screen_params: [vw, vh, tan_half_fov_over_h, 0.0],
        }
    }
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
pub(crate) struct VfxBeamGpu {
    pub start_width: [f32; 4], // xyz = start, w = width
    pub end_pad: [f32; 4],     // xyz = end, w = tail_fade (0..1)
    pub color: [f32; 4],       // rgba
}

impl VfxBeamGpu {
    pub const LAYOUT: wgpu::VertexBufferLayout<'static> = wgpu::VertexBufferLayout {
        array_stride: size_of::<Self>() as wgpu::BufferAddress,
        step_mode: wgpu::VertexStepMode::Instance,
        attributes: &wgpu::vertex_attr_array![
            0 => Float32x4,
            1 => Float32x4,
            2 => Float32x4,
        ],
    };

    pub fn from_beam(b: &VfxBeam) -> Self {
        Self {
            start_width: [b.start.x, b.start.y, b.start.z, b.width.max(0.0)],
            end_pad: [b.end.x, b.end.y, b.end.z, b.tail_fade.clamp(0.0, 1.0)],
            color: b.color.to_array(),
        }
    }
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
pub(crate) struct VfxQuadGpu {
    pub pos_rot: [f32; 4],     // xyz = position, w = rotation (rad)
    pub normal_mode: [f32; 4], // xyz = normal, w = 1.0 if billboard else 0.0
    pub size_flags: [f32; 4],  // xy = size, z = 1.0 if additive else 0.0, w = shape (0=disc, 1=star)
    pub color: [f32; 4],       // rgba
}

impl VfxQuadGpu {
    pub const LAYOUT: wgpu::VertexBufferLayout<'static> = wgpu::VertexBufferLayout {
        array_stride: size_of::<Self>() as wgpu::BufferAddress,
        step_mode: wgpu::VertexStepMode::Instance,
        attributes: &wgpu::vertex_attr_array![
            0 => Float32x4,
            1 => Float32x4,
            2 => Float32x4,
            3 => Float32x4,
        ],
    };

    pub fn from_quad(q: &VfxQuad) -> Self {
        Self {
            pos_rot: [q.position.x, q.position.y, q.position.z, q.rotation],
            normal_mode: [
                q.normal.x,
                q.normal.y,
                q.normal.z,
                if q.billboard { 1.0 } else { 0.0 },
            ],
            size_flags: [
                q.size.x.max(0.0),
                q.size.y.max(0.0),
                if q.additive { 1.0 } else { 0.0 },
                q.shape as u8 as f32,
            ],
            color: q.color.to_array(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vfx_gpu_structs_are_16_byte_aligned() {
        assert_eq!(size_of::<VfxUniforms>(), 128);
        assert_eq!(size_of::<VfxUniforms>() % 16, 0);
        assert_eq!(size_of::<VfxBeamGpu>(), 48);
        assert_eq!(size_of::<VfxBeamGpu>() % 16, 0);
        assert_eq!(size_of::<VfxQuadGpu>(), 64);
        assert_eq!(size_of::<VfxQuadGpu>() % 16, 0);
    }

    #[test]
    fn vfx_draw_list_reuses_capacity_on_clear() {
        let mut list = VfxDrawList::with_capacity(8, 16);
        list.push_beam(VfxBeam::new(
            Vec3::ZERO,
            Vec3::X * 5.0,
            0.04,
            Vec4::new(3.0, 2.0, 0.5, 1.0),
        ));
        list.push_billboard(
            Vec3::Y,
            Vec2::splat(0.2),
            0.3,
            Vec4::new(2.0, 1.0, 0.2, 0.9),
            true,
        );
        list.push_decal(
            Vec3::ZERO,
            Vec3::Y,
            Vec2::splat(1.2),
            0.0,
            Vec4::new(0.1, 0.1, 0.1, 0.8),
        );
        assert_eq!(list.beams.len(), 1);
        assert_eq!(list.quads.len(), 2);
        let beam_cap = list.beams.capacity();
        let quad_cap = list.quads.capacity();
        list.clear();
        assert!(list.is_empty());
        assert_eq!(list.beams.capacity(), beam_cap);
        assert_eq!(list.quads.capacity(), quad_cap);
    }

    #[test]
    fn vfx_tail_fade_and_star_burst_pack_into_gpu_structs() {
        let beam = VfxBeam::new(Vec3::ZERO, Vec3::Z * 4.0, 0.03, Vec4::ONE).with_tail_fade(1.5);
        let beam_gpu = VfxBeamGpu::from_beam(&beam);
        assert!((beam_gpu.end_pad[3] - 1.0).abs() < 1e-6);

        let quad = VfxQuad::billboard(Vec3::Y, Vec2::splat(0.5), 0.7, Vec4::ONE, true)
            .with_shape(VfxQuadShape::StarBurst);
        let quad_gpu = VfxQuadGpu::from_quad(&quad);
        assert!((quad_gpu.size_flags[3] - 1.0).abs() < 1e-6);

        let mut list = VfxDrawList::new();
        list.push_star_burst(Vec3::ZERO, Vec2::splat(0.4), 1.2, Vec4::ONE);
        assert_eq!(list.quads.len(), 1);
        assert_eq!(list.quads[0].shape, VfxQuadShape::StarBurst);
        assert!(list.quads[0].additive);
        assert!(list.quads[0].billboard);
    }
}
