//! Offscreen 3D inspection render targets for inventory, workbench, and portrait panels.
//!
//! Each preview target owns its own G-buffer, bloom/composite intermediates, uniform buffers,
//! and output texture registered as a [`UiTextureId`](crate::ui::UiTextureId), allowing rotatable 3D props or animated
//! skinned models to render independently of the main world camera's zoom-linked ASCII scale.

use crate::atlas::{FontAtlas, DEFAULT_CLOSE_ZOOM};
use crate::camera::OrbitCamera;
use crate::light::{PointLight, MAX_POINT_LIGHTS};
use crate::mesh::{StaticDrawInstanceRaw, StaticMeshDraw};
use crate::prop::{PropBounds, PropDraw, PropInstanceRaw, PropModel};
use crate::renderer::targets::{
    create_scene_bind_group, create_skinned_instance_bind_group, is_srgb_format, FrameTargets,
    Layouts, ShadowResources, TargetBuffers, SHADOW_FAR, SHADOW_NEAR,
};
use crate::renderer::{
    CameraOverride, InteriorVolume, PostFxConfig, SceneUniforms, MAX_INTERIOR_VOLUMES,
};
use crate::skinned::{SkinnedBatch, SkinnedInstance, SkinnedInstanceGpu, SkinnedModel, MAX_JOINTS};
use crate::ui::UiTextureId;
use crate::visibility::VISIBILITY_RAY_COUNT;
use bytemuck::Zeroable;
use glam::{Mat4, Vec3};
use wgpu::util::DeviceExt;

const INITIAL_PREVIEW_STATIC_CAPACITY: usize = 8;
const INITIAL_PREVIEW_PROP_CAPACITY: usize = 32;
const INITIAL_PREVIEW_SKINNED_CAPACITY: usize = 8;
const INITIAL_PREVIEW_PALETTE_CAPACITY: usize = INITIAL_PREVIEW_SKINNED_CAPACITY * MAX_JOINTS;

/// Camera configuration for [`crate::renderer::Renderer::render_preview`].
#[derive(Copy, Clone, Debug)]
pub struct PreviewCamera {
    /// Camera eye position in world space.
    pub eye: Vec3,
    /// Point the camera looks at in world space.
    pub target: Vec3,
    /// Up vector (falls back to `-Z` when nearly parallel to the view axis).
    pub up: Vec3,
    /// Vertical field of view in degrees.
    pub fov_deg: f32,
    /// Near clipping plane distance.
    pub near: f32,
    /// Far clipping plane distance.
    pub far: f32,
    /// Linear clear color behind the previewed subject.
    pub clear_color: Vec3,
    /// Post-processing and tone-mapping settings for this preview target.
    pub post_fx: PostFxConfig,
}

impl PreviewCamera {
    /// Creates a preview camera looking from `eye` toward `target`.
    pub fn new(eye: Vec3, target: Vec3) -> Self {
        Self {
            eye,
            target,
            up: Vec3::Y,
            fov_deg: 36.0,
            near: 0.05,
            far: 80.0,
            clear_color: Vec3::new(0.012, 0.016, 0.020),
            post_fx: PostFxConfig {
                vignette_strength: 0.0,
                bloom_gain: 0.28,
                exposure: 1.12,
                black_crush: 0.0,
                contrast: 1.04,
                midtone_desaturation: 0.0,
                grain: 0.0,
                bayer_dither: false,
                ..PostFxConfig::default()
            },
        }
    }

    /// Creates an orbital preview camera around `target` at the given distance, yaw, and pitch.
    pub fn orbit(target: Vec3, distance: f32, yaw_rad: f32, pitch_rad: f32) -> Self {
        let d = distance.max(0.2);
        let pitch = pitch_rad.clamp(-1.4, 1.4);
        let horiz = d * pitch.cos();
        let eye = target
            + Vec3::new(
                yaw_rad.sin() * horiz,
                d * pitch.sin(),
                yaw_rad.cos() * horiz,
            );
        Self::new(eye, target)
    }

    /// Frames an axis-aligned bounding box cleanly with comfortable margin.
    pub fn fit_bounds(bounds: PropBounds, yaw_rad: f32, pitch_rad: f32, fov_deg: f32) -> Self {
        let center = bounds.center();
        let radius = (bounds.size().length() * 0.5).max(0.25);
        let half_fov = (fov_deg.clamp(12.0, 95.0) * 0.5).to_radians();
        let dist = (radius / half_fov.sin()) * 1.25;
        let mut cam = Self::orbit(center, dist, yaw_rad, pitch_rad);
        cam.fov_deg = fov_deg.clamp(12.0, 95.0);
        cam.near = (dist * 0.02).clamp(0.01, 0.5);
        cam.far = (dist * 8.0).max(20.0);
        cam
    }

    /// Overrides the linear background clear color.
    pub fn with_clear_color(mut self, clear_color: Vec3) -> Self {
        self.clear_color = clear_color;
        self
    }

    /// Overrides the vertical field of view in degrees.
    pub fn with_fov_deg(mut self, fov_deg: f32) -> Self {
        self.fov_deg = fov_deg.clamp(10.0, 110.0);
        self
    }
}

impl From<&PreviewCamera> for PreviewCamera {
    fn from(value: &PreviewCamera) -> Self {
        *value
    }
}

impl From<OrbitCamera> for PreviewCamera {
    fn from(cam: OrbitCamera) -> Self {
        let mut pc = Self::new(cam.eye_position(), cam.target);
        pc.fov_deg = cam.fov_deg;
        pc.near = cam.near;
        pc.far = cam.far;
        pc
    }
}

impl From<&OrbitCamera> for PreviewCamera {
    fn from(cam: &OrbitCamera) -> Self {
        Self::from(cam.clone())
    }
}

impl From<CameraOverride> for PreviewCamera {
    fn from(ov: CameraOverride) -> Self {
        Self::new(ov.eye, ov.target).with_fov_deg(ov.fov_deg)
    }
}

/// Geometry submitted to [`crate::renderer::Renderer::render_preview`].
#[derive(Copy, Clone)]
pub enum PreviewSubject<'a> {
    /// A single static or procedural [`PropModel`] rendered at `transform`.
    Prop {
        /// Model to inspect.
        model: &'a PropModel,
        /// World transform applied to the model.
        transform: Mat4,
    },
    /// Multiple instanced [`PropDraw`] batches.
    Props(&'a [PropDraw<'a>]),
    /// A single posed [`SkinnedModel`] instance.
    Skinned {
        /// Skinned asset to inspect.
        model: &'a SkinnedModel,
        /// Instance transform, pose, submesh mask, and tint.
        instance: SkinnedInstance<'a>,
    },
    /// Multiple [`SkinnedBatch`] groups.
    SkinnedBatches(&'a [SkinnedBatch<'a>]),
    /// One or more [`StaticMeshDraw`] meshes.
    Static(&'a [StaticMeshDraw<'a>]),
    /// Combined static, prop, and skinned geometry rendered together in one preview.
    Scene {
        /// Static meshes to include.
        static_draws: &'a [StaticMeshDraw<'a>],
        /// Prop batches to include.
        prop_draws: &'a [PropDraw<'a>],
        /// Skinned batches to include.
        skinned_batches: &'a [SkinnedBatch<'a>],
    },
}

impl<'a> PreviewSubject<'a> {
    /// Convenience constructor for inspecting a single [`PropModel`].
    pub fn prop(model: &'a PropModel, transform: Mat4) -> Self {
        Self::Prop { model, transform }
    }

    /// Convenience constructor for inspecting a single [`SkinnedModel`] instance.
    pub fn skinned(model: &'a SkinnedModel, instance: SkinnedInstance<'a>) -> Self {
        Self::Skinned { model, instance }
    }

    /// Convenience constructor for inspecting one or more [`StaticMeshDraw`] meshes.
    pub fn static_draws(draws: &'a [StaticMeshDraw<'a>]) -> Self {
        Self::Static(draws)
    }
}

fn create_output_view(
    device: &wgpu::Device,
    label: &str,
    width: u32,
    height: u32,
    format: wgpu::TextureFormat,
) -> wgpu::TextureView {
    let tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        size: wgpu::Extent3d {
            width: width.max(1),
            height: height.max(1),
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
        view_formats: &[],
        texture_binding_view_dimension: None,
    });
    tex.create_view(&wgpu::TextureViewDescriptor::default())
}

pub(crate) struct PreviewTarget {
    pub texture_id: UiTextureId,
    pub width: u32,
    pub height: u32,
    pub format: wgpu::TextureFormat,
    pub output_view: wgpu::TextureView,
    pub targets: FrameTargets,
    pub ascii_params_buffer: wgpu::Buffer,
    pub post_uniform_buffer: wgpu::Buffer,
    pub scene_uniform_buffer: wgpu::Buffer,
    pub light_buffer: wgpu::Buffer,
    pub scene_bind_group: wgpu::BindGroup,
    pub static_draw_buffer: wgpu::Buffer,
    pub static_draw_capacity: usize,
    pub prop_instance_buffer: wgpu::Buffer,
    pub prop_instance_capacity: usize,
    pub skinned_instance_buffer: wgpu::Buffer,
    pub skinned_instance_capacity: usize,
    pub skinned_palette_buffer: wgpu::Buffer,
    pub skinned_palette_capacity: usize,
    pub skinned_instance_bg: wgpu::BindGroup,
}

impl PreviewTarget {
    /// Computes the preview target's default ASCII cell scale strictly from its own
    /// pixel dimensions, completely independent of the main world camera's zoom.
    pub(crate) fn auto_ascii_scale(width: u32, height: u32) -> f32 {
        let base = FontAtlas::compute_auto_scale_for_zoom(
            width.max(1),
            height.max(1),
            1.0,
            DEFAULT_CLOSE_ZOOM,
        );
        base.clamp(0.45, 1.5)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn new(
        device: &wgpu::Device,
        layouts: &Layouts,
        shadow: &ShadowResources,
        linear_sampler: &wgpu::Sampler,
        nearest_sampler: &wgpu::Sampler,
        atlas: &mut FontAtlas,
        queue: &wgpu::Queue,
        texture_id: UiTextureId,
        width: u32,
        height: u32,
        format: wgpu::TextureFormat,
    ) -> Self {
        let w = width.max(1);
        let h = height.max(1);
        let output_view = create_output_view(device, "preview_output", w, h, format);

        let scale = Self::auto_ascii_scale(w, h);
        let cell_dims = FontAtlas::scaled_cell_dims(scale);
        let (atlas_view, ramp_count) =
            atlas.view_for_cell_dims(device, queue, cell_dims.0, cell_dims.1);
        let mut init_ascii = atlas.params;
        init_ascii.cell_w = cell_dims.0;
        init_ascii.cell_h = cell_dims.1;
        init_ascii.ramp_count = ramp_count;
        init_ascii.mode = 0;
        init_ascii.flags = 2; // subtle lit edges, fog off

        let ascii_params_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("preview_ascii_params"),
            contents: bytemuck::bytes_of(&init_ascii),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });

        let init_post = crate::renderer::PostUniforms::from_frame(
            &PostFxConfig::default(),
            &crate::renderer::StatusFxConfig::default(),
            2,
            2,
            0.0,
            is_srgb_format(format),
            true,
        );
        let post_uniform_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("preview_post_uniforms"),
            contents: bytemuck::bytes_of(&init_post),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });

        let cached_for_preview = [(cell_dims, atlas_view.clone())];
        let targets = FrameTargets::new(
            device,
            layouts,
            w,
            h,
            &TargetBuffers {
                atlas_view: &atlas_view,
                cell_dims,
                cached_atlas_views: &cached_for_preview,
                ascii_params_buffer: &ascii_params_buffer,
                post_uniform_buffer: &post_uniform_buffer,
                linear_sampler,
                nearest_sampler,
                output_format: format,
            },
        );

        let init_scene = SceneUniforms::initial(SHADOW_NEAR, SHADOW_FAR);
        let scene_uniform_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("preview_scene_uniforms"),
            contents: bytemuck::bytes_of(&init_scene),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        let init_lights = [PointLight::zeroed(); MAX_POINT_LIGHTS];
        let light_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("preview_lights"),
            contents: bytemuck::cast_slice(&init_lights),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        });
        let init_interiors = [InteriorVolume::new(Vec3::ZERO, Vec3::ZERO, 1.0).to_gpu(); MAX_INTERIOR_VOLUMES];
        let interior_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("preview_interiors"),
            contents: bytemuck::cast_slice(&init_interiors),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        });
        let init_los = [1000.0_f32; VISIBILITY_RAY_COUNT];
        let los_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("preview_los"),
            contents: bytemuck::cast_slice(&init_los),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        });
        let scene_bind_group = create_scene_bind_group(
            device,
            &layouts.scene_bgl,
            &scene_uniform_buffer,
            &[],
            &light_buffer,
            shadow,
            &interior_buffer,
            &los_buffer,
        );

        let static_draw_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("preview_static_draws"),
            size: (INITIAL_PREVIEW_STATIC_CAPACITY * size_of::<StaticDrawInstanceRaw>())
                as wgpu::BufferAddress,
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let prop_instance_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("preview_prop_instances"),
            size: (INITIAL_PREVIEW_PROP_CAPACITY * size_of::<PropInstanceRaw>())
                as wgpu::BufferAddress,
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let skinned_instance_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("preview_skinned_instances"),
            size: (INITIAL_PREVIEW_SKINNED_CAPACITY * size_of::<SkinnedInstanceGpu>())
                as wgpu::BufferAddress,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let skinned_palette_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("preview_skinned_palette"),
            size: (INITIAL_PREVIEW_PALETTE_CAPACITY * size_of::<[[f32; 4]; 4]>())
                as wgpu::BufferAddress,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let skinned_instance_bg = create_skinned_instance_bind_group(
            device,
            &layouts.skinned_instance_bgl,
            &skinned_instance_buffer,
            &skinned_palette_buffer,
        );

        Self {
            texture_id,
            width: w,
            height: h,
            format,
            output_view,
            targets,
            ascii_params_buffer,
            post_uniform_buffer,
            scene_uniform_buffer,
            light_buffer,
            scene_bind_group,
            static_draw_buffer,
            static_draw_capacity: INITIAL_PREVIEW_STATIC_CAPACITY,
            prop_instance_buffer,
            prop_instance_capacity: INITIAL_PREVIEW_PROP_CAPACITY,
            skinned_instance_buffer,
            skinned_instance_capacity: INITIAL_PREVIEW_SKINNED_CAPACITY,
            skinned_palette_buffer,
            skinned_palette_capacity: INITIAL_PREVIEW_PALETTE_CAPACITY,
            skinned_instance_bg,
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn resize(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        layouts: &Layouts,
        linear_sampler: &wgpu::Sampler,
        nearest_sampler: &wgpu::Sampler,
        atlas: &mut FontAtlas,
        width: u32,
        height: u32,
        format: wgpu::TextureFormat,
    ) {
        let w = width.max(1);
        let h = height.max(1);
        self.width = w;
        self.height = h;
        self.format = format;
        self.output_view = create_output_view(device, "preview_output", w, h, format);

        let scale = Self::auto_ascii_scale(w, h);
        let cell_dims = FontAtlas::scaled_cell_dims(scale);
        let (atlas_view, _) = atlas.view_for_cell_dims(device, queue, cell_dims.0, cell_dims.1);
        let cached = [(cell_dims, atlas_view.clone())];
        self.targets = FrameTargets::new(
            device,
            layouts,
            w,
            h,
            &TargetBuffers {
                atlas_view: &atlas_view,
                cell_dims,
                cached_atlas_views: &cached,
                ascii_params_buffer: &self.ascii_params_buffer,
                post_uniform_buffer: &self.post_uniform_buffer,
                linear_sampler,
                nearest_sampler,
                output_format: format,
            },
        );
    }

    pub fn refresh_ascii_cache(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        layouts: &Layouts,
        atlas: &mut FontAtlas,
    ) {
        let scale = Self::auto_ascii_scale(self.width, self.height);
        let cell_dims = FontAtlas::scaled_cell_dims(scale);
        let (atlas_view, _) = atlas.view_for_cell_dims(device, queue, cell_dims.0, cell_dims.1);
        let cached = [(cell_dims, atlas_view.clone())];
        self.targets.rebuild_ascii_bg_cache(
            device,
            layouts,
            cell_dims,
            &atlas_view,
            &cached,
            &self.ascii_params_buffer,
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn preview_auto_scale_depends_only_on_target_size() {
        let s_small = PreviewTarget::auto_ascii_scale(160, 120);
        let s_med = PreviewTarget::auto_ascii_scale(320, 240);
        let s_large = PreviewTarget::auto_ascii_scale(640, 480);
        assert!(s_small <= s_med);
        assert!(s_med <= s_large);
        assert!((0.45..=1.5).contains(&s_small));
        assert!((0.45..=1.5).contains(&s_large));
        // Repeatable and independent of any external camera zoom state.
        assert_eq!(s_med, PreviewTarget::auto_ascii_scale(320, 240));
    }

    #[test]
    fn fit_bounds_handles_normal_and_degenerate_aabbs() {
        let b = PropBounds {
            min: Vec3::new(-1.0, 0.0, -0.5),
            max: Vec3::new(1.0, 2.0, 0.5),
        };
        let cam = PreviewCamera::fit_bounds(b, 0.5, 0.35, 40.0);
        assert!((cam.target - b.center()).length() < 1e-5);
        assert!(cam.eye.distance(cam.target) > 2.5);

        let zero = PropBounds::default();
        let cam_zero = PreviewCamera::fit_bounds(zero, 0.0, 0.2, 36.0);
        assert!(cam_zero.eye.is_finite());
        assert!(cam_zero.eye.distance(cam_zero.target) > 0.5);
    }
}
