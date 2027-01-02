mod config;
mod passes;
mod pipelines;
pub(crate) mod targets;

pub use config::{
    AtmosphereConfig, CameraOverride, CutawayConfig, DisplayConfig, EnvironmentConfig, FrameParams,
    FrameStats, InteriorVolume, PostFxConfig, RenderResolution, StatusFxConfig, UpscaleFilter,
    WindowMode, MAX_CUTAWAY_GROUPS, MAX_INTERIOR_VOLUMES,
};
pub(crate) use config::{pack_cutaway_flags, PostUniforms, SceneFrameData, SceneUniforms};
pub use targets::{DIR_SHADOW_SIZE, POINT_SHADOW_SIZE, SPOT_SHADOW_SIZE};

use crate::atlas::{FontAtlas, FontSource};
use crate::camera::{aabb_intersects_frustum, extract_frustum_planes};
use crate::light::{
    PointLight, MAX_POINT_LIGHTS, SHADOW_KIND_NONE, SHADOW_KIND_POINT, SHADOW_KIND_SPOT,
};
use crate::mesh::{ShadowBox, StaticDrawInstanceRaw, StaticMesh, StaticMeshData, StaticMeshDraw};
use crate::preview::{PreviewCamera, PreviewSubject, PreviewTarget};
use crate::prop::{
    upload_rgba_texture, PropDraw, PropInstanceRaw, PropMaterialDesc, PropMeshData, PropModel,
    PropTexturedMaterial, SceneMarker,
};
use crate::skinned::{SkinnedBatch, SkinnedInstanceGpu, SkinnedModel, MAX_JOINTS};
use crate::ui::{UiDrawList, UiRenderer, UiTextureId};
use crate::vfx::{VfxBeamGpu, VfxDrawList, VfxQuadGpu, VfxUniforms};
use crate::visibility::{VisibilityField, VISIBILITY_RAY_COUNT};
use bytemuck::Zeroable;
use config::{InteriorVolumeGpu, LosUniformState};
use glam::{Mat4, Quat, Vec2, Vec3};
use passes::{
    run_post_passes, run_scene_pass, run_shadow_pass, run_ui_pass, run_vfx_pass, PropBatchSlice,
    ScenePassInputs, ShadowPassInputs, SkinnedGroupSlice, VfxPassInputs, VfxPassRanges,
};
use pipelines::Pipelines;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use targets::{
    create_scene_bind_group, create_skinned_instance_bind_group, create_vfx_bind_group,
    is_srgb_format, scaled_target_dims, FrameTargets, Layouts, ShadowResources, TargetBuffers,
    MAX_SHADOW_POINT_LIGHTS, MAX_SHADOW_SPOT_LIGHTS, SHADOW_FAR, SHADOW_NEAR,
};
use wgpu::util::DeviceExt;
use winit::dpi::{PhysicalPosition, PhysicalSize};
use winit::monitor::{MonitorHandle, VideoModeHandle};
use winit::window::{CursorGrabMode, Fullscreen, Window};

pub(crate) fn select_present_mode(
    supported: &[wgpu::PresentMode],
    vsync: bool,
) -> wgpu::PresentMode {
    let prefs: &[wgpu::PresentMode] = if vsync {
        &[
            wgpu::PresentMode::AutoVsync,
            wgpu::PresentMode::Fifo,
            wgpu::PresentMode::FifoRelaxed,
        ]
    } else {
        &[
            wgpu::PresentMode::AutoNoVsync,
            wgpu::PresentMode::Immediate,
            wgpu::PresentMode::Mailbox,
            wgpu::PresentMode::FifoRelaxed,
            wgpu::PresentMode::Fifo,
        ]
    };
    for &mode in prefs {
        if supported.contains(&mode) {
            return mode;
        }
    }
    supported.first().copied().unwrap_or(wgpu::PresentMode::Fifo)
}

pub(crate) fn best_exclusive_video_mode(monitor: &MonitorHandle) -> Option<VideoModeHandle> {
    let native = monitor.size();
    let mut best_native: Option<VideoModeHandle> = None;
    let mut best_any: Option<VideoModeHandle> = None;

    for mode in monitor.video_modes() {
        let size = mode.size();
        let rate = mode.refresh_rate_millihertz();
        let depth = mode.bit_depth();
        if size == native {
            let replace = match &best_native {
                None => true,
                Some(cur) => {
                    (rate, depth) > (cur.refresh_rate_millihertz(), cur.bit_depth())
                }
            };
            if replace {
                best_native = Some(mode);
            }
        } else {
            let area = size.width as u64 * size.height as u64;
            let replace = match &best_any {
                None => true,
                Some(cur) => {
                    let cur_area = cur.size().width as u64 * cur.size().height as u64;
                    (area, rate, depth)
                        > (cur_area, cur.refresh_rate_millihertz(), cur.bit_depth())
                }
            };
            if replace {
                best_any = Some(mode);
            }
        }
    }
    best_native.or(best_any)
}

const INITIAL_PROP_INSTANCE_CAPACITY: usize = 256;
const INITIAL_STATIC_DRAW_CAPACITY: usize = 32;
const INITIAL_SKINNED_INSTANCE_CAPACITY: usize = 64;
const INITIAL_SKINNED_PALETTE_CAPACITY: usize = INITIAL_SKINNED_INSTANCE_CAPACITY * MAX_JOINTS;
const INITIAL_VFX_BEAM_CAPACITY: usize = 128;
const INITIAL_VFX_QUAD_CAPACITY: usize = 512;

fn emit_skinned_groups(
    batch_idx: usize,
    sorted: &mut [(u64, SkinnedInstanceGpu)],
    out_instances: &mut Vec<SkinnedInstanceGpu>,
    out_groups: &mut Vec<SkinnedGroupSlice>,
) {
    if sorted.is_empty() {
        return;
    }
    sorted.sort_unstable_by_key(|e| e.0);
    let mut i = 0usize;
    while i < sorted.len() {
        let mask = sorted[i].0;
        let inst_start = out_instances.len() as u32;
        while i < sorted.len() && sorted[i].0 == mask {
            out_instances.push(sorted[i].1);
            i += 1;
        }
        let inst_end = out_instances.len() as u32;
        out_groups.push(SkinnedGroupSlice {
            batch_idx,
            mask,
            inst_start,
            inst_end,
        });
    }
}

struct ResolvedCamera {
    eye: Vec3,
    view_proj: Mat4,
    cam_right: Vec3,
    cam_up: Vec3,
    fov_deg: f32,
}

fn resolve_camera(frame: &FrameParams, aspect: f32) -> ResolvedCamera {
    let (eye, view, fov_deg) = if let Some(ov) = frame.camera_override {
        let dir = (ov.target - ov.eye).normalize_or_zero();
        let base_up = if dir.dot(Vec3::Y).abs() > 0.999 {
            Vec3::NEG_Z
        } else {
            Vec3::Y
        };
        let up = if ov.roll_rad.is_finite()
            && ov.roll_rad.abs() > 1e-6
            && dir.length_squared() > 1e-6
        {
            Quat::from_axis_angle(dir, ov.roll_rad) * base_up
        } else {
            base_up
        };
        let view = glam::camera::rh::view::look_at_mat4(ov.eye, ov.target, up);
        (ov.eye, view, ov.fov_deg)
    } else {
        (
            frame.camera.eye_position(),
            frame.camera.view_matrix(),
            frame.camera.fov_deg,
        )
    };

    let proj = glam::camera::rh::proj::directx::perspective(
        fov_deg.to_radians(),
        aspect,
        frame.camera.near,
        frame.camera.far,
    );
    let cam_right = Vec3::new(view.x_axis.x, view.y_axis.x, view.z_axis.x).normalize_or_zero();
    let cam_up = Vec3::new(view.x_axis.y, view.y_axis.y, view.z_axis.y).normalize_or_zero();
    ResolvedCamera {
        eye,
        view_proj: proj * view,
        cam_right,
        cam_up,
        fov_deg,
    }
}

fn effective_camera_zoom(frame: &FrameParams) -> f32 {
    if let Some(ov) = frame.camera_override {
        let base = frame.camera.base_distance.max(0.001);
        ((ov.eye - ov.target).length() / base).clamp(0.25, 5.0)
    } else {
        frame.camera.zoom
    }
}

struct PreparedShadowLights {
    light_count: usize,
    gpu_lights: [PointLight; MAX_POINT_LIGHTS],
    active_point_shadows: usize,
    active_spot_shadows: usize,
    spot_shadow_vp: [[[f32; 4]; 4]; MAX_SHADOW_SPOT_LIGHTS],
    shadow_spheres: [(Vec3, f32); MAX_SHADOW_POINT_LIGHTS + MAX_SHADOW_SPOT_LIGHTS + 1],
    shadow_sphere_count: usize,
}

fn orthographic_rh_zo(left: f32, right: f32, bottom: f32, top: f32, near: f32, far: f32) -> Mat4 {
    let inv_w = 1.0 / (right - left);
    let inv_h = 1.0 / (top - bottom);
    let inv_d = 1.0 / (far - near);
    Mat4::from_cols_array_2d(&[
        [2.0 * inv_w, 0.0, 0.0, 0.0],
        [0.0, 2.0 * inv_h, 0.0, 0.0],
        [0.0, 0.0, -inv_d, 0.0],
        [
            -(right + left) * inv_w,
            -(top + bottom) * inv_h,
            -near * inv_d,
            1.0,
        ],
    ])
}

fn compute_dir_shadow_vp(key_dir: Vec3, focus_pos: Vec3, half_extent: f32) -> [[f32; 4]; 4] {
    let extent = half_extent.clamp(6.0, 120.0);
    let light_dir = key_dir
        .try_normalize()
        .unwrap_or_else(|| Vec3::new(-0.38, 0.82, 0.42).normalize());
    let up = if light_dir.dot(Vec3::Y).abs() > 0.98 {
        Vec3::Z
    } else {
        Vec3::Y
    };
    let dist = (extent * 1.85).max(40.0);
    // Texel-snap the orthographic center in light space so shadows never shimmer as the focus moves.
    let base_view = glam::camera::rh::view::look_at_mat4(light_dir * dist, Vec3::ZERO, up);
    let focus_ls = base_view.transform_point3(focus_pos);
    let texel_world = (extent * 2.0) / (DIR_SHADOW_SIZE as f32);
    let snapped_ls = Vec3::new(
        (focus_ls.x / texel_world).floor() * texel_world,
        (focus_ls.y / texel_world).floor() * texel_world,
        focus_ls.z,
    );
    let snapped_focus = base_view.inverse().transform_point3(snapped_ls);
    let eye = snapped_focus + light_dir * dist;
    let view = glam::camera::rh::view::look_at_mat4(eye, snapped_focus, up);
    let proj = orthographic_rh_zo(-extent, extent, -extent, extent, 0.5, dist * 2.5);
    (proj * view).to_cols_array_2d()
}

fn prepare_shadow_lights(
    queue: &wgpu::Queue,
    shadow: &ShadowResources,
    lights: &[PointLight],
    focus_pos: Vec3,
) -> PreparedShadowLights {
    let light_count = lights.len().min(MAX_POINT_LIGHTS);
    let mut gpu_lights = [PointLight::zeroed(); MAX_POINT_LIGHTS];
    for (dst, src) in gpu_lights[..light_count].iter_mut().zip(&lights[..light_count]) {
        let mut l = *src;
        l.shadow_kind = SHADOW_KIND_NONE;
        l.shadow_slot = 0;
        *dst = l;
    }

    let mut point_candidates = [(0usize, f32::INFINITY); MAX_POINT_LIGHTS];
    let mut point_cand_count = 0usize;
    let mut spot_candidates = [(0usize, f32::INFINITY); MAX_POINT_LIGHTS];
    let mut spot_cand_count = 0usize;

    for (i, l) in gpu_lights[..light_count].iter().enumerate() {
        if !l.casts_shadows() {
            continue;
        }
        let dist_sq = l.position().distance_squared(focus_pos);
        if l.is_spot() {
            spot_candidates[spot_cand_count] = (i, dist_sq);
            spot_cand_count += 1;
        } else {
            point_candidates[point_cand_count] = (i, dist_sq);
            point_cand_count += 1;
        }
    }

    point_candidates[..point_cand_count].sort_unstable_by(|a, b| a.1.total_cmp(&b.1));
    spot_candidates[..spot_cand_count].sort_unstable_by(|a, b| a.1.total_cmp(&b.1));

    let active_point_shadows = point_cand_count.min(MAX_SHADOW_POINT_LIGHTS);
    let active_spot_shadows = spot_cand_count.min(MAX_SHADOW_SPOT_LIGHTS);
    let mut shadow_spheres =
        [(Vec3::ZERO, 0.0_f32); MAX_SHADOW_POINT_LIGHTS + MAX_SHADOW_SPOT_LIGHTS + 1];
    let mut shadow_sphere_count = 0usize;

    if active_point_shadows > 0 {
        let shadow_proj = glam::camera::rh::proj::directx::perspective(
            std::f32::consts::FRAC_PI_2,
            1.0,
            SHADOW_NEAR,
            SHADOW_FAR,
        );
        let faces: [(Vec3, Vec3); 6] = [
            (Vec3::X, Vec3::Y),
            (Vec3::NEG_X, Vec3::Y),
            (Vec3::Y, Vec3::Z),
            (Vec3::NEG_Y, Vec3::NEG_Z),
            (Vec3::NEG_Z, Vec3::Y),
            (Vec3::Z, Vec3::Y),
        ];
        for (slot, &(light_idx, _)) in point_candidates[..active_point_shadows].iter().enumerate() {
            gpu_lights[light_idx].shadow_kind = SHADOW_KIND_POINT;
            gpu_lights[light_idx].shadow_slot = slot as u32;
            let lp = gpu_lights[light_idx].position();
            shadow_spheres[shadow_sphere_count] = (lp, SHADOW_FAR * SHADOW_FAR);
            shadow_sphere_count += 1;
            let base_layer = slot * 6;
            for (face, (dir, up)) in faces.iter().enumerate() {
                let view = glam::camera::rh::view::look_at_mat4(lp, lp + *dir, *up);
                let vp = (shadow_proj * view).to_cols_array_2d();
                queue.write_buffer(
                    &shadow.point_face_buffers[base_layer + face],
                    0,
                    bytemuck::bytes_of(&vp),
                );
            }
        }
    }

    let mut spot_shadow_vp = [Mat4::IDENTITY.to_cols_array_2d(); MAX_SHADOW_SPOT_LIGHTS];
    for (slot, &(light_idx, _)) in spot_candidates[..active_spot_shadows].iter().enumerate() {
        gpu_lights[light_idx].shadow_kind = SHADOW_KIND_SPOT;
        gpu_lights[light_idx].shadow_slot = slot as u32;
        let l = gpu_lights[light_idx];
        let lp = l.position();
        let dir = l.direction_vec().try_normalize().unwrap_or(Vec3::NEG_Z);
        let up = if dir.dot(Vec3::Y).abs() > 0.98 {
            Vec3::Z
        } else {
            Vec3::Y
        };
        let fov = (l.outer_cos.clamp(-0.99, 0.9999).acos() * 2.0 + 0.05).clamp(0.15, 2.95);
        let far = (l.radius() * 4.5).clamp(6.0, 48.0);
        let near = l
            .shadow_near_override()
            .unwrap_or(SHADOW_NEAR)
            .clamp(0.05, far * 0.25);
        shadow_spheres[shadow_sphere_count] = (lp, far * far);
        shadow_sphere_count += 1;
        let proj = glam::camera::rh::proj::directx::perspective(fov, 1.0, near, far);
        let view = glam::camera::rh::view::look_at_mat4(lp, lp + dir, up);
        let vp = (proj * view).to_cols_array_2d();
        spot_shadow_vp[slot] = vp;
        queue.write_buffer(
            &shadow.spot_buffers[slot],
            0,
            bytemuck::bytes_of(&vp),
        );
    }

    PreparedShadowLights {
        light_count,
        gpu_lights,
        active_point_shadows,
        active_spot_shadows,
        spot_shadow_vp,
        shadow_spheres,
        shadow_sphere_count,
    }
}

/// Multi-pass `wgpu` renderer owning GPU pipelines, shadow maps, ASCII/UI atlases, and preview targets.
pub struct Renderer {
    window: Arc<Window>,
    surface: wgpu::Surface<'static>,
    device: wgpu::Device,
    queue: wgpu::Queue,
    config: wgpu::SurfaceConfiguration,
    supported_present_modes: Vec<wgpu::PresentMode>,
    window_mode: WindowMode,
    windowed_size: (u32, u32),
    vsync: bool,
    render_resolution: Option<RenderResolution>,
    upscale_filter: UpscaleFilter,
    ui_scale: f32,
    layouts: Layouts,
    linear_sampler: wgpu::Sampler,
    nearest_sampler: wgpu::Sampler,
    repeat_sampler: wgpu::Sampler,
    render_scale: f32,
    atlas: FontAtlas,
    ascii_auto_scale: bool,
    ascii_manual_scale: f32,
    ascii_current_scale: f32,
    ascii_last_zoom: f32,
    ascii_params_buffer: wgpu::Buffer,
    post_uniform_buffer: wgpu::Buffer,
    shader_dir: Option<PathBuf>,
    shadow: ShadowResources,
    targets: FrameTargets,
    pipelines: Pipelines,
    scene_uniform_buffer: wgpu::Buffer,
    light_buffer: wgpu::Buffer,
    interior_buffer: wgpu::Buffer,
    interior_volume_count: u32,
    los_buffer: wgpu::Buffer,
    los_state: Option<LosUniformState>,
    shadow_box_count: u32,
    scene_bind_group: wgpu::BindGroup,
    prop_white_view: wgpu::TextureView,
    prop_black_view: wgpu::TextureView,
    static_draw_buffer: wgpu::Buffer,
    static_draw_capacity: usize,
    static_draws_scratch: Vec<StaticDrawInstanceRaw>,
    static_scene_indices_scratch: Vec<(usize, u32)>,
    static_shadow_indices_scratch: Vec<usize>,
    prop_instance_buffer: wgpu::Buffer,
    prop_instance_capacity: usize,
    prop_instances_scratch: Vec<PropInstanceRaw>,
    prop_scene_batches_scratch: Vec<PropBatchSlice>,
    prop_shadow_batches_scratch: Vec<PropBatchSlice>,
    prop_lod_buckets_scratch: Vec<Vec<PropInstanceRaw>>,
    prop_shadow_lod_buckets_scratch: Vec<Vec<PropInstanceRaw>>,
    skinned_instance_buffer: wgpu::Buffer,
    skinned_instance_capacity: usize,
    skinned_palette_buffer: wgpu::Buffer,
    skinned_palette_capacity: usize,
    skinned_instance_bg: wgpu::BindGroup,
    skinned_instances_scratch: Vec<SkinnedInstanceGpu>,
    skinned_palette_scratch: Vec<[[f32; 4]; 4]>,
    skinned_scene_sort_scratch: Vec<(u64, SkinnedInstanceGpu)>,
    skinned_shadow_sort_scratch: Vec<(u64, SkinnedInstanceGpu)>,
    skinned_scene_groups_scratch: Vec<SkinnedGroupSlice>,
    skinned_shadow_groups_scratch: Vec<SkinnedGroupSlice>,
    vfx_uniform_buffer: wgpu::Buffer,
    vfx_bind_group: wgpu::BindGroup,
    vfx_beam_buffer: wgpu::Buffer,
    vfx_beam_capacity: usize,
    vfx_quad_buffer: wgpu::Buffer,
    vfx_quad_capacity: usize,
    vfx_beams_scratch: Vec<VfxBeamGpu>,
    vfx_quads_scratch: Vec<VfxQuadGpu>,
    vfx_decal_alpha_scratch: Vec<VfxQuadGpu>,
    vfx_decal_add_scratch: Vec<VfxQuadGpu>,
    vfx_billboard_alpha_scratch: Vec<(f32, VfxQuadGpu)>,
    vfx_billboard_add_scratch: Vec<VfxQuadGpu>,
    ui_renderer: UiRenderer,
    queued_ui: UiDrawList,
    previews: Vec<PreviewTarget>,
    last_frame_stats: FrameStats,
    cursor_captured: bool,
}

impl Renderer {
    pub(crate) async fn new_with_display(
        window: Arc<Window>,
        initial_display: Option<DisplayConfig>,
    ) -> Self {
        let size = window.inner_size();
        let instance = wgpu::Instance::default();
        let surface = instance
            .create_surface(window.clone())
            .expect("Failed to create wgpu surface");

        let adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                compatible_surface: Some(&surface),
                force_fallback_adapter: false,
                apply_limit_buckets: false,
            })
            .await
            .expect("Failed to find a suitable GPU adapter");

        let (device, queue) = adapter
            .request_device(&wgpu::DeviceDescriptor::default())
            .await
            .expect("Failed to create logical GPU device");

        let mut config = surface
            .get_default_config(&adapter, size.width.max(1), size.height.max(1))
            .expect("Surface is not supported by the chosen adapter");
        let caps = surface.get_capabilities(&adapter);
        if let Some(&srgb_fmt) = caps.formats.iter().find(|f| {
            matches!(
                f,
                wgpu::TextureFormat::Bgra8UnormSrgb | wgpu::TextureFormat::Rgba8UnormSrgb
            )
        }) {
            config.format = srgb_fmt;
        }
        let supported_present_modes = caps.present_modes.clone();
        let vsync = initial_display.map_or(true, |d| d.vsync);
        config.present_mode = select_present_mode(&supported_present_modes, vsync);
        surface.configure(&device, &config);

        let window_mode = initial_display.map_or(WindowMode::Windowed, |d| d.window_mode);
        let windowed_size = initial_display.map_or(
            (size.width.max(320), size.height.max(240)),
            |d| (d.window_width.max(320), d.window_height.max(240)),
        );
        let render_resolution = initial_display.map(|d| d.render_resolution);
        let upscale_filter = initial_display.map_or(UpscaleFilter::SharpNearest, |d| d.upscale_filter);
        let (initial_target_w, initial_target_h) = match render_resolution {
            Some(res) => res.resolve_dimensions(config.width, config.height),
            None => (config.width, config.height),
        };

        let linear_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("linear_sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });

        let nearest_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("nearest_clamp_sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Nearest,
            min_filter: wgpu::FilterMode::Nearest,
            ..Default::default()
        });

        // Enforce point-sampled (nearest-neighbor) filtering for all world, prop, character, and
        // weapon albedo/emissive textures so low-res PSX texels stay razor-sharp and chunky.
        let repeat_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("nearest_repeat_sampler"),
            address_mode_u: wgpu::AddressMode::Repeat,
            address_mode_v: wgpu::AddressMode::Repeat,
            address_mode_w: wgpu::AddressMode::Repeat,
            mag_filter: wgpu::FilterMode::Nearest,
            min_filter: wgpu::FilterMode::Nearest,
            ..Default::default()
        });

        let layouts = Layouts::new(&device);
        let shadow = ShadowResources::new(&device, &layouts.shadow_bgl);

        let initial_scale = FontAtlas::compute_auto_scale_for_zoom(
            initial_target_w,
            initial_target_h,
            window.scale_factor(),
            1.0,
        );
        let mut atlas =
            FontAtlas::try_new(&device, &queue, FontSource::SystemFallback, initial_scale)
                .expect("Failed to initialize FontAtlas");
        atlas.prewarm_zoom_range(
            &device,
            &queue,
            initial_target_w,
            initial_target_h,
            window.scale_factor(),
        );

        let ascii_params_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("ascii_params"),
            contents: bytemuck::bytes_of(&atlas.params),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });

        let initial_post = PostUniforms::from_frame(
            &PostFxConfig::default(),
            &StatusFxConfig::default(),
            atlas.params.mode,
            atlas.params.flags,
            0.0,
            is_srgb_format(config.format),
            atlas.params.mode == 2,
        );
        let post_uniform_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("post_uniforms"),
            contents: bytemuck::bytes_of(&initial_post),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });

        let targets = FrameTargets::new(
            &device,
            &layouts,
            initial_target_w,
            initial_target_h,
            &TargetBuffers {
                atlas_view: &atlas.view,
                cell_dims: (atlas.params.cell_w, atlas.params.cell_h),
                cached_atlas_views: atlas.cached_views(),
                ascii_params_buffer: &ascii_params_buffer,
                post_uniform_buffer: &post_uniform_buffer,
                linear_sampler: &linear_sampler,
                nearest_sampler: &nearest_sampler,
                output_format: config.format,
            },
        );

        let initial_uniforms = SceneUniforms::initial(SHADOW_NEAR, SHADOW_FAR);
        let scene_uniform_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("scene_uniforms"),
            contents: bytemuck::bytes_of(&initial_uniforms),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });

        let init_lights = [PointLight::zeroed(); MAX_POINT_LIGHTS];
        let light_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("point_lights"),
            contents: bytemuck::cast_slice(&init_lights),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        });

        let init_interiors = [InteriorVolumeGpu::zeroed(); MAX_INTERIOR_VOLUMES];
        let interior_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("interior_volumes"),
            contents: bytemuck::cast_slice(&init_interiors),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        });

        let init_los = [1000.0_f32; VISIBILITY_RAY_COUNT];
        let los_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("los_table"),
            contents: bytemuck::cast_slice(&init_los),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        });

        let scene_bind_group = create_scene_bind_group(
            &device,
            &layouts.scene_bgl,
            &scene_uniform_buffer,
            &[],
            &light_buffer,
            &shadow,
            &interior_buffer,
            &los_buffer,
        );

        let pipelines = Pipelines::build_all(&device, &layouts, config.format, None)
            .expect("Embedded shader pipeline build failed");

        let prop_white_view = upload_rgba_texture(
            &device,
            &queue,
            "prop_white_fallback",
            1,
            1,
            &[255, 255, 255, 255],
        );
        let prop_black_view = upload_rgba_texture(
            &device,
            &queue,
            "prop_black_fallback",
            1,
            1,
            &[0, 0, 0, 255],
        );
        let static_draw_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("static_draw_instances"),
            size: (INITIAL_STATIC_DRAW_CAPACITY * size_of::<StaticDrawInstanceRaw>())
                as wgpu::BufferAddress,
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let prop_instance_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("prop_instances"),
            size: (INITIAL_PROP_INSTANCE_CAPACITY * size_of::<PropInstanceRaw>())
                as wgpu::BufferAddress,
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let skinned_instance_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("skinned_instances"),
            size: (INITIAL_SKINNED_INSTANCE_CAPACITY * size_of::<SkinnedInstanceGpu>())
                as wgpu::BufferAddress,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let skinned_palette_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("skinned_joint_palette"),
            size: (INITIAL_SKINNED_PALETTE_CAPACITY * size_of::<[[f32; 4]; 4]>())
                as wgpu::BufferAddress,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let skinned_instance_bg = create_skinned_instance_bind_group(
            &device,
            &layouts.skinned_instance_bgl,
            &skinned_instance_buffer,
            &skinned_palette_buffer,
        );

        let initial_vfx = VfxUniforms::initial();
        let vfx_uniform_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("vfx_uniforms"),
            contents: bytemuck::bytes_of(&initial_vfx),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        let vfx_bind_group =
            create_vfx_bind_group(&device, &layouts.vfx_bgl, &vfx_uniform_buffer);
        let vfx_beam_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("vfx_beams"),
            size: (INITIAL_VFX_BEAM_CAPACITY * size_of::<VfxBeamGpu>()) as wgpu::BufferAddress,
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let vfx_quad_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("vfx_quads"),
            size: (INITIAL_VFX_QUAD_CAPACITY * size_of::<VfxQuadGpu>()) as wgpu::BufferAddress,
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let ui_renderer = UiRenderer::new(
            &device,
            &layouts.ui_bgl,
            atlas.font().clone(),
            config.format,
            (config.width, config.height),
        );

        Self {
            window,
            surface,
            device,
            queue,
            config,
            supported_present_modes,
            window_mode,
            windowed_size,
            vsync,
            render_resolution,
            upscale_filter,
            ui_scale: 1.0,
            layouts,
            linear_sampler,
            nearest_sampler,
            repeat_sampler,
            render_scale: 1.0,
            atlas,
            ascii_auto_scale: true,
            ascii_manual_scale: initial_scale,
            ascii_current_scale: initial_scale,
            ascii_last_zoom: 1.0,
            ascii_params_buffer,
            post_uniform_buffer,
            shader_dir: None,
            shadow,
            targets,
            pipelines,
            scene_uniform_buffer,
            light_buffer,
            interior_buffer,
            interior_volume_count: 0,
            los_buffer,
            los_state: None,
            shadow_box_count: 0,
            scene_bind_group,
            prop_white_view,
            prop_black_view,
            static_draw_buffer,
            static_draw_capacity: INITIAL_STATIC_DRAW_CAPACITY,
            static_draws_scratch: Vec::with_capacity(INITIAL_STATIC_DRAW_CAPACITY),
            static_scene_indices_scratch: Vec::with_capacity(INITIAL_STATIC_DRAW_CAPACITY),
            static_shadow_indices_scratch: Vec::with_capacity(INITIAL_STATIC_DRAW_CAPACITY),
            prop_instance_buffer,
            prop_instance_capacity: INITIAL_PROP_INSTANCE_CAPACITY,
            prop_instances_scratch: Vec::with_capacity(INITIAL_PROP_INSTANCE_CAPACITY),
            prop_scene_batches_scratch: Vec::new(),
            prop_shadow_batches_scratch: Vec::new(),
            prop_lod_buckets_scratch: Vec::new(),
            prop_shadow_lod_buckets_scratch: Vec::new(),
            skinned_instance_buffer,
            skinned_instance_capacity: INITIAL_SKINNED_INSTANCE_CAPACITY,
            skinned_palette_buffer,
            skinned_palette_capacity: INITIAL_SKINNED_PALETTE_CAPACITY,
            skinned_instance_bg,
            skinned_instances_scratch: Vec::with_capacity(INITIAL_SKINNED_INSTANCE_CAPACITY),
            skinned_palette_scratch: Vec::with_capacity(INITIAL_SKINNED_PALETTE_CAPACITY),
            skinned_scene_sort_scratch: Vec::with_capacity(INITIAL_SKINNED_INSTANCE_CAPACITY),
            skinned_shadow_sort_scratch: Vec::with_capacity(INITIAL_SKINNED_INSTANCE_CAPACITY),
            skinned_scene_groups_scratch: Vec::new(),
            skinned_shadow_groups_scratch: Vec::new(),
            vfx_uniform_buffer,
            vfx_bind_group,
            vfx_beam_buffer,
            vfx_beam_capacity: INITIAL_VFX_BEAM_CAPACITY,
            vfx_quad_buffer,
            vfx_quad_capacity: INITIAL_VFX_QUAD_CAPACITY,
            vfx_beams_scratch: Vec::with_capacity(INITIAL_VFX_BEAM_CAPACITY),
            vfx_quads_scratch: Vec::with_capacity(INITIAL_VFX_QUAD_CAPACITY),
            vfx_decal_alpha_scratch: Vec::with_capacity(64),
            vfx_decal_add_scratch: Vec::with_capacity(32),
            vfx_billboard_alpha_scratch: Vec::with_capacity(128),
            vfx_billboard_add_scratch: Vec::with_capacity(128),
            ui_renderer,
            queued_ui: UiDrawList::new(),
            previews: Vec::new(),
            last_frame_stats: FrameStats::default(),
            cursor_captured: false,
        }
    }

    /// Returns `true` when the OS cursor is currently grabbed and hidden for mouselook.
    pub fn is_cursor_captured(&self) -> bool {
        self.cursor_captured
    }

    /// Locks and hides the OS cursor (`CursorGrabMode::Locked`, falling back to
    /// `CursorGrabMode::Confined`), or releases and shows it when `captured` is `false`.
    /// Returns the resulting capture state.
    pub fn set_cursor_captured(&mut self, captured: bool) -> bool {
        if captured == self.cursor_captured {
            return self.cursor_captured;
        }
        if captured {
            let grabbed = self
                .window
                .set_cursor_grab(CursorGrabMode::Locked)
                .or_else(|_| self.window.set_cursor_grab(CursorGrabMode::Confined))
                .is_ok();
            if grabbed {
                self.window.set_cursor_visible(false);
                self.cursor_captured = true;
            } else {
                let _ = self.window.set_cursor_grab(CursorGrabMode::None);
                self.window.set_cursor_visible(true);
                self.cursor_captured = false;
            }
        } else {
            let _ = self.window.set_cursor_grab(CursorGrabMode::None);
            self.window.set_cursor_visible(true);
            self.cursor_captured = false;
        }
        self.cursor_captured
    }

    /// Moves the OS cursor to the center of the window client area (best-effort).
    pub fn center_cursor(&self) {
        let cx = self.config.width as f64 * 0.5;
        let cy = self.config.height as f64 * 0.5;
        let _ = self
            .window
            .set_cursor_position(PhysicalPosition::new(cx, cy));
    }

    /// Returns per-frame rendering counters from the most recently submitted frame.
    pub fn last_frame_stats(&self) -> FrameStats {
        self.last_frame_stats
    }

    pub(crate) fn window(&self) -> &Window {
        &self.window
    }

    pub(crate) fn is_minimized(&self) -> bool {
        let size = self.window.inner_size();
        size.width == 0 || size.height == 0
    }

    /// Current swapchain surface size `(width, height)` in physical pixels.
    pub fn viewport_size(&self) -> (u32, u32) {
        (self.config.width, self.config.height)
    }

    /// Current OS monitor DPI scale factor (`window.scale_factor()`).
    pub fn window_scale_factor(&self) -> f64 {
        self.window.scale_factor()
    }

    /// Active user UI scale multiplier (`0.75..=1.50`), multiplied on top of monitor DPI.
    pub fn ui_scale(&self) -> f32 {
        self.ui_scale
    }

    /// Sets the user UI scale multiplier (`0.75..=1.50`), applied on top of `window.scale_factor()`.
    pub fn set_ui_scale(&mut self, scale: f32) {
        self.ui_scale = if scale.is_finite() {
            scale.clamp(0.75, 1.50)
        } else {
            1.0
        };
    }

    /// Effective UI pixels-per-point (`window.scale_factor() * ui_scale`).
    pub fn ui_pixels_per_point(&self) -> f32 {
        let dpi = (self.window.scale_factor() as f32).clamp(0.5, 4.0);
        (dpi * self.ui_scale).clamp(0.5, 4.0)
    }

    /// Logical UI viewport size `(width, height)` in UI points (`physical_size / ui_pixels_per_point()`).
    pub fn ui_viewport_size(&self) -> (f32, f32) {
        let ppp = self.ui_pixels_per_point();
        (
            self.config.width.max(1) as f32 / ppp,
            self.config.height.max(1) as f32 / ppp,
        )
    }

    /// Current internal 3D/post render target dimensions `(width, height)` in physical pixels.
    pub fn internal_render_size(&self) -> (u32, u32) {
        (self.targets.width, self.targets.height)
    }

    /// Returns the active [`WindowMode`].
    pub fn window_mode(&self) -> WindowMode {
        self.window_mode
    }

    /// Returns the configured physical window size used in [`WindowMode::Windowed`].
    pub fn windowed_size(&self) -> (u32, u32) {
        self.windowed_size
    }

    /// Returns `true` when vertical synchronization is enabled.
    pub fn vsync(&self) -> bool {
        self.vsync
    }

    /// Returns the active fixed-height [`RenderResolution`], if configured.
    pub fn render_resolution(&self) -> Option<RenderResolution> {
        self.render_resolution
    }

    /// Returns the active [`UpscaleFilter`].
    pub fn upscale_filter(&self) -> UpscaleFilter {
        self.upscale_filter
    }

    fn resolve_internal_target_size(&self, fallback_scale: f32) -> (u32, u32) {
        match self.render_resolution {
            Some(res) => res.resolve_dimensions(self.config.width, self.config.height),
            None => scaled_target_dims(self.config.width, self.config.height, fallback_scale),
        }
    }

    /// Applies a complete [`DisplayConfig`] live at runtime (window mode, windowed size, VSync,
    /// internal 3D resolution, and upscale filter).
    pub fn apply_display_config(&mut self, cfg: DisplayConfig) {
        self.set_window_mode(cfg.window_mode, (cfg.window_width, cfg.window_height));
        self.set_vsync(cfg.vsync);
        self.set_upscale_filter(cfg.upscale_filter);
        self.set_render_resolution(cfg.render_resolution);
    }

    /// Switches window presentation mode live at runtime (`Borderless`, `Windowed`, or `Fullscreen`).
    ///
    /// In [`WindowMode::Windowed`], requests `windowed_size` in physical pixels.
    /// In [`WindowMode::Fullscreen`], selects the best matching exclusive video mode on the current
    /// monitor and gracefully falls back to [`WindowMode::Borderless`] if exclusive mode is unavailable.
    pub fn set_window_mode(&mut self, mode: WindowMode, windowed_size: (u32, u32)) {
        let clamped_size = (windowed_size.0.clamp(320, 7680), windowed_size.1.clamp(240, 4320));
        let mode_changed = self.window_mode != mode;
        let size_changed = self.windowed_size != clamped_size;
        if !mode_changed && (mode != WindowMode::Windowed || !size_changed) {
            return;
        }
        self.windowed_size = clamped_size;

        match mode {
            WindowMode::Borderless => {
                if mode_changed || self.window.fullscreen().is_none() {
                    self.window
                        .set_fullscreen(Some(Fullscreen::Borderless(None)));
                }
                self.window_mode = WindowMode::Borderless;
            }
            WindowMode::Windowed => {
                if self.window.fullscreen().is_some() {
                    self.window.set_fullscreen(None);
                }
                if mode_changed || size_changed {
                    let _ = self.window.request_inner_size(PhysicalSize::new(
                        clamped_size.0,
                        clamped_size.1,
                    ));
                }
                self.window_mode = WindowMode::Windowed;
            }
            WindowMode::Fullscreen => {
                if mode_changed || !matches!(self.window.fullscreen(), Some(Fullscreen::Exclusive(_))) {
                    let exclusive = self
                        .window
                        .current_monitor()
                        .or_else(|| self.window.primary_monitor())
                        .and_then(|m| best_exclusive_video_mode(&m));
                    if let Some(video_mode) = exclusive {
                        self.window
                            .set_fullscreen(Some(Fullscreen::Exclusive(video_mode)));
                    } else {
                        self.window
                            .set_fullscreen(Some(Fullscreen::Borderless(None)));
                    }
                }
                self.window_mode = WindowMode::Fullscreen;
            }
        }

        // Sync swapchain immediately if the OS applied the new physical size synchronously.
        let cur = self.window.inner_size();
        if cur.width > 0
            && cur.height > 0
            && (cur.width != self.config.width || cur.height != self.config.height)
        {
            self.resize(cur);
        } else {
            self.window.request_redraw();
        }
    }

    /// Toggles quickly between [`WindowMode::Borderless`] and [`WindowMode::Windowed`]
    /// (standard `Alt+Enter` behavior) and returns the resulting [`WindowMode`].
    pub fn toggle_borderless_windowed(&mut self) -> WindowMode {
        let next = match self.window_mode {
            WindowMode::Windowed => WindowMode::Borderless,
            WindowMode::Borderless | WindowMode::Fullscreen => WindowMode::Windowed,
        };
        let win_size = self.windowed_size;
        self.set_window_mode(next, win_size);
        self.window_mode
    }

    /// Enables or disables VSync live by reconfiguring the `wgpu` surface present mode.
    pub fn set_vsync(&mut self, enabled: bool) {
        self.vsync = enabled;
        let next_mode = select_present_mode(&self.supported_present_modes, enabled);
        if self.config.present_mode != next_mode {
            self.config.present_mode = next_mode;
            if self.config.width > 0 && self.config.height > 0 {
                self.surface.configure(&self.device, &self.config);
            }
        }
    }

    /// Sets the fixed-height internal 3D [`RenderResolution`] and reallocates 3D targets cleanly
    /// if the resolved internal pixel dimensions changed.
    pub fn set_render_resolution(&mut self, resolution: RenderResolution) {
        self.render_resolution = Some(resolution);
        let (target_w, target_h) = resolution.resolve_dimensions(self.config.width, self.config.height);
        if self.targets.width != target_w || self.targets.height != target_h {
            self.rebuild_frame_targets(target_w, target_h, true);
        }
    }

    /// Sets the [`UpscaleFilter`] used when blitting the internal 3D scene up to the native swapchain.
    pub fn set_upscale_filter(&mut self, filter: UpscaleFilter) {
        self.upscale_filter = filter;
    }

    fn rebuild_frame_targets(&mut self, target_w: u32, target_h: u32, prewarm_ascii: bool) {
        if self.ascii_auto_scale {
            if prewarm_ascii {
                self.atlas.prewarm_zoom_range(
                    &self.device,
                    &self.queue,
                    target_w,
                    target_h,
                    self.window.scale_factor(),
                );
            }
            let scale = FontAtlas::compute_auto_scale_for_zoom(
                target_w,
                target_h,
                self.window.scale_factor(),
                self.ascii_last_zoom,
            );
            self.apply_ascii_scale(scale);
        }
        self.targets = FrameTargets::new(
            &self.device,
            &self.layouts,
            target_w,
            target_h,
            &TargetBuffers {
                atlas_view: &self.atlas.view,
                cell_dims: self.ascii_cell_size(),
                cached_atlas_views: self.atlas.cached_views(),
                ascii_params_buffer: &self.ascii_params_buffer,
                post_uniform_buffer: &self.post_uniform_buffer,
                linear_sampler: &self.linear_sampler,
                nearest_sampler: &self.nearest_sampler,
                output_format: self.config.format,
            },
        );
    }

    /// Configures an optional filesystem directory for live WGSL shader hot-reloading (`F5`).
    pub fn set_shader_dir(&mut self, dir: Option<PathBuf>) {
        self.shader_dir = dir;
    }

    /// Current world ASCII cell scale factor.
    pub fn ascii_scale(&self) -> f32 {
        self.ascii_current_scale
    }

    /// Current world ASCII glyph cell dimensions `(cell_w, cell_h)` in pixels.
    pub fn ascii_cell_size(&self) -> (u32, u32) {
        (self.atlas.params.cell_w, self.atlas.params.cell_h)
    }

    fn apply_ascii_scale(&mut self, scale: f32) -> bool {
        let s = scale.clamp(0.35, 4.0);
        self.ascii_current_scale = s;
        let (cw, ch) = FontAtlas::scaled_cell_dims(s);
        self.atlas.set_cell_dims(&self.device, &self.queue, cw, ch)
    }

    fn apply_auto_ascii_scale_hysteresis(&mut self, scale: f32) -> bool {
        let s = scale.clamp(0.35, 4.0);
        self.ascii_current_scale = s;
        let (cw, ch) = FontAtlas::scaled_cell_dims_hysteresis(
            s,
            self.atlas.params.cell_w,
            self.atlas.params.cell_h,
        );
        self.atlas.set_cell_dims(&self.device, &self.queue, cw, ch)
    }

    /// Overrides world ASCII cell scaling with a fixed manual scale factor.
    pub fn set_ascii_scale(&mut self, scale: f32) {
        self.ascii_auto_scale = false;
        self.ascii_manual_scale = scale.clamp(0.35, 4.0);
        if self.apply_ascii_scale(self.ascii_manual_scale) {
            self.targets.select_or_build_ascii_bg(
                &self.device,
                &self.layouts,
                self.ascii_cell_size(),
                &self.atlas.view,
                &self.ascii_params_buffer,
            );
        }
    }

    /// Enables or disables resolution-, DPI-, and zoom-adaptive world ASCII cell scaling.
    pub fn set_ascii_auto_scale(&mut self, enabled: bool) {
        self.ascii_auto_scale = enabled;
        if enabled {
            self.refresh_auto_ascii_scale();
        }
    }

    pub(crate) fn refresh_auto_ascii_scale(&mut self) {
        if !self.ascii_auto_scale {
            return;
        }
        let target_w = self.targets.width.max(1);
        let target_h = self.targets.height.max(1);
        self.atlas.prewarm_zoom_range(
            &self.device,
            &self.queue,
            target_w,
            target_h,
            self.window.scale_factor(),
        );
        let scale = FontAtlas::compute_auto_scale_for_zoom(
            target_w,
            target_h,
            self.window.scale_factor(),
            self.ascii_last_zoom,
        );
        self.apply_ascii_scale(scale);
        self.targets.rebuild_ascii_bg_cache(
            &self.device,
            &self.layouts,
            self.ascii_cell_size(),
            &self.atlas.view,
            self.atlas.cached_views(),
            &self.ascii_params_buffer,
        );
    }

    /// Replaces the world ASCII ramp font from in-memory font bytes.
    pub fn set_font_bytes(&mut self, bytes: &[u8]) -> Result<(), String> {
        self.atlas
            .set_font(&self.device, &self.queue, FontSource::Bytes(bytes))?;
        self.atlas.prewarm_zoom_range(
            &self.device,
            &self.queue,
            self.config.width,
            self.config.height,
            self.window.scale_factor(),
        );
        self.targets.rebuild_ascii_bg_cache(
            &self.device,
            &self.layouts,
            self.ascii_cell_size(),
            &self.atlas.view,
            self.atlas.cached_views(),
            &self.ascii_params_buffer,
        );
        for preview in &mut self.previews {
            preview.refresh_ascii_cache(&self.device, &self.queue, &self.layouts, &mut self.atlas);
        }
        Ok(())
    }

    /// Replaces the world ASCII ramp font from a file path on disk.
    pub fn set_font_path(&mut self, path: impl AsRef<Path>) -> Result<(), String> {
        self.atlas.set_font(
            &self.device,
            &self.queue,
            FontSource::Path(path.as_ref()),
        )?;
        self.atlas.prewarm_zoom_range(
            &self.device,
            &self.queue,
            self.config.width,
            self.config.height,
            self.window.scale_factor(),
        );
        self.targets.rebuild_ascii_bg_cache(
            &self.device,
            &self.layouts,
            self.ascii_cell_size(),
            &self.atlas.view,
            self.atlas.cached_views(),
            &self.ascii_params_buffer,
        );
        for preview in &mut self.previews {
            preview.refresh_ascii_cache(&self.device, &self.queue, &self.layouts, &mut self.atlas);
        }
        Ok(())
    }

    /// Replaces the post-ASCII 2D UI font from in-memory font bytes.
    pub fn set_ui_font_bytes(&mut self, bytes: &[u8]) -> Result<(), String> {
        self.ui_renderer.set_font(FontSource::Bytes(bytes))
    }

    /// Replaces the post-ASCII 2D UI font from a file path on disk.
    pub fn set_ui_font_path(&mut self, path: impl AsRef<Path>) -> Result<(), String> {
        self.ui_renderer.set_font(FontSource::Path(path.as_ref()))
    }

    /// Measures UI text bounds in logical UI points using the active UI font and DPI/UI scale.
    pub fn measure_ui_text(&self, size_px: f32, text: &str) -> Vec2 {
        self.ui_renderer
            .measure_text_scaled(size_px, text, self.ui_pixels_per_point())
    }

    /// Registers a custom RGBA8 texture for rendering via [`UiDrawList::textured_rect`].
    pub fn create_ui_texture(
        &mut self,
        label: &str,
        width: u32,
        height: u32,
        rgba: &[u8],
    ) -> UiTextureId {
        self.ui_renderer.register_rgba_texture(
            &self.device,
            &self.queue,
            &self.layouts.ui_bgl,
            label,
            width,
            height,
            rgba,
        )
    }

    /// Uploads updated RGBA8 pixel bytes into a texture created by [`Self::create_ui_texture`].
    pub fn update_ui_texture(&self, id: UiTextureId, rgba: &[u8]) -> Result<(), String> {
        self.ui_renderer.update_rgba_texture(&self.queue, id, rgba)
    }

    /// Queues a [`UiDrawList`] to be drawn on the next [`Self::render`] call.
    pub fn submit_ui(&mut self, ui: &UiDrawList) {
        self.queued_ui = ui.clone();
    }

    /// Uploads procedural prop geometry as a GPU-instanced [`PropModel`].
    pub fn upload_prop_mesh(
        &self,
        label: &str,
        data: &PropMeshData,
        material: PropMaterialDesc,
    ) -> Result<PropModel, String> {
        PropModel::from_mesh_data(
            &self.device,
            &self.layouts.prop_material_bgl,
            &self.repeat_sampler,
            &self.prop_white_view,
            &self.prop_black_view,
            label,
            data,
            material,
        )
    }

    /// Uploads a multi-material, procedurally textured [`PropModel`] with optional scene markers.
    ///
    /// Textures are bound with the engine's nearest-neighbor repeat sampler so low-resolution
    /// pixel textures remain razor-sharp.
    pub fn upload_prop_parts(
        &self,
        label: &str,
        parts: &[(&PropMeshData, &PropTexturedMaterial)],
        markers: Vec<SceneMarker>,
    ) -> Result<PropModel, String> {
        PropModel::from_parts(
            &self.device,
            &self.queue,
            &self.layouts.prop_material_bgl,
            &self.repeat_sampler,
            &self.prop_white_view,
            &self.prop_black_view,
            label,
            parts,
            markers,
        )
    }

    /// Allocates an offscreen 3D inspection render target registered as a [`UiTextureId`].
    pub fn create_preview_target(&mut self, width: u32, height: u32) -> UiTextureId {
        let w = width.max(1);
        let h = height.max(1);
        let dummy_tex = self.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("preview_placeholder"),
            size: wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: self.config.format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        let dummy_view = dummy_tex.create_view(&wgpu::TextureViewDescriptor::default());
        let id = self.ui_renderer.register_external_view(
            &self.device,
            &self.layouts.ui_bgl,
            "preview_target",
            dummy_view,
            (w, h),
            self.config.format,
        );
        let target = PreviewTarget::new(
            &self.device,
            &self.layouts,
            &self.shadow,
            &self.linear_sampler,
            &self.nearest_sampler,
            &mut self.atlas,
            &self.queue,
            id,
            w,
            h,
            self.config.format,
        );
        self.ui_renderer.update_external_view(
            &self.device,
            &self.layouts.ui_bgl,
            id,
            "preview_target",
            target.output_view.clone(),
            (w, h),
            self.config.format,
        );
        self.previews.push(target);
        id
    }

    /// Resizes an existing offscreen preview target while keeping its [`UiTextureId`] stable.
    pub fn resize_preview_target(&mut self, target: UiTextureId, width: u32, height: u32) -> bool {
        let w = width.max(1);
        let h = height.max(1);
        let Some(preview) = self.previews.iter_mut().find(|p| p.texture_id == target) else {
            return false;
        };
        if preview.width == w && preview.height == h {
            return true;
        }
        preview.resize(
            &self.device,
            &self.queue,
            &self.layouts,
            &self.linear_sampler,
            &self.nearest_sampler,
            &mut self.atlas,
            w,
            h,
            self.config.format,
        );
        self.ui_renderer.update_external_view(
            &self.device,
            &self.layouts.ui_bgl,
            target,
            "preview_target",
            preview.output_view.clone(),
            (w, h),
            self.config.format,
        );
        true
    }

    /// Renders a 3D prop, skinned character, or mini-scene into an offscreen preview target.
    ///
    /// When `ascii_cell_scale` is `None`, the ASCII cell scale is automatically computed from
    /// the preview target's dimensions rather than the main world camera's zoom.
    pub fn render_preview(
        &mut self,
        target: UiTextureId,
        camera: impl Into<PreviewCamera>,
        subject: PreviewSubject<'_>,
        lights: &[PointLight],
        apply_ascii: bool,
        ascii_cell_scale: Option<f32>,
    ) {
        let Some(preview_idx) = self.previews.iter().position(|p| p.texture_id == target) else {
            return;
        };
        let cam: PreviewCamera = camera.into();
        let (pw, ph) = {
            let p = &self.previews[preview_idx];
            (p.width.max(1), p.height.max(1))
        };
        let aspect = pw as f32 / ph as f32;
        let dir = (cam.target - cam.eye).normalize_or_zero();
        let up = if dir.dot(cam.up.normalize_or_zero()).abs() > 0.999 {
            Vec3::NEG_Z
        } else {
            cam.up.normalize_or_zero()
        };
        let view = glam::camera::rh::view::look_at_mat4(cam.eye, cam.target, up);
        let proj = glam::camera::rh::proj::directx::perspective(
            cam.fov_deg.clamp(5.0, 150.0).to_radians(),
            aspect,
            cam.near.max(0.01),
            cam.far.max(cam.near + 0.1),
        );
        let view_proj = proj * view;
        let frustum_planes = extract_frustum_planes(view_proj);

        let prepared = prepare_shadow_lights(&self.queue, &self.shadow, lights, cam.target);
        let has_active_shadows = prepared.shadow_sphere_count > 0;

        let single_prop_inst: [Mat4; 1];
        let single_prop_draw: [PropDraw<'_>; 1];
        let single_skinned_inst: [crate::skinned::SkinnedInstance<'_>; 1];
        let single_skinned_batch: [SkinnedBatch<'_>; 1];

        let (static_draws, prop_draws, skinned_batches): (
            &[StaticMeshDraw<'_>],
            &[PropDraw<'_>],
            &[SkinnedBatch<'_>],
        ) = match subject {
            PreviewSubject::Prop { model, transform } => {
                single_prop_inst = [transform];
                single_prop_draw = [PropDraw::new(model, &single_prop_inst)];
                (&[], &single_prop_draw, &[])
            }
            PreviewSubject::Props(draws) => (&[], draws, &[]),
            PreviewSubject::Skinned { model, instance } => {
                single_skinned_inst = [instance];
                single_skinned_batch = [SkinnedBatch::new(model, &single_skinned_inst)];
                (&[], &[], &single_skinned_batch)
            }
            PreviewSubject::SkinnedBatches(batches) => (&[], &[], batches),
            PreviewSubject::Static(draws) => (draws, &[], &[]),
            PreviewSubject::Scene {
                static_draws,
                prop_draws,
                skinned_batches,
            } => (static_draws, prop_draws, skinned_batches),
        };

        let preview = &mut self.previews[preview_idx];
        if prepared.light_count > 0 {
            self.queue.write_buffer(
                &preview.light_buffer,
                0,
                bytemuck::cast_slice(&prepared.gpu_lights[..prepared.light_count]),
            );
        }

        let mut orbit_stub = crate::camera::OrbitCamera::new(cam.target);
        orbit_stub.near = cam.near.max(0.01);
        orbit_stub.far = cam.far.max(orbit_stub.near + 0.1);
        orbit_stub.fov_deg = cam.fov_deg;
        let mut frame_params = FrameParams::new(orbit_stub, cam.target, Vec2::new(cam.target.x, cam.target.z), 0.0);
        frame_params.environment.clear_color = cam.clear_color;
        frame_params.environment.los_enabled = false;
        frame_params.environment.dir_shadows_enabled = false;
        frame_params.environment.sky_gradient_enabled = false;
        frame_params.environment.fog_density = 0.0;
        frame_params.environment.height_fog_density = 0.0;
        frame_params.environment.light_haze_strength = 0.0;
        frame_params.environment.point_bounce_strength = 0.0;
        frame_params.environment.rim_strength = 0.14;
        frame_params.environment.ambient_strength = 1.0;
        frame_params.environment.ambient_ground = Vec3::new(0.08, 0.095, 0.11);
        frame_params.environment.ambient_sky = Vec3::new(0.22, 0.25, 0.29);
        frame_params.environment.key_color = Vec3::new(0.30, 0.33, 0.38);
        frame_params.environment.rim_color = Vec3::new(0.22, 0.30, 0.34);
        frame_params.cutaway.enabled = false;

        let scene_uniforms = SceneUniforms::from_frame(
            &frame_params,
            &SceneFrameData {
                view_proj,
                spot_shadow_vp: prepared.spot_shadow_vp,
                dir_shadow_vp: Mat4::IDENTITY.to_cols_array_2d(),
                dir_shadow_enabled: false,
                eye: cam.eye,
                fog_enabled: 0.0,
                los_enabled: 0.0,
                shadow_near: SHADOW_NEAR,
                shadow_far: SHADOW_FAR,
                counts: [prepared.light_count as u32, 0, 0, 0],
                los: LosUniformState::default(),
            },
        );
        self.queue.write_buffer(
            &preview.scene_uniform_buffer,
            0,
            bytemuck::bytes_of(&scene_uniforms),
        );

        self.static_draws_scratch.clear();
        self.static_scene_indices_scratch.clear();
        self.static_shadow_indices_scratch.clear();
        for (draw_idx, draw) in static_draws.iter().enumerate() {
            let slot = self.static_draws_scratch.len() as u32;
            self.static_draws_scratch
                .push(StaticDrawInstanceRaw::new(0, false));
            self.static_scene_indices_scratch.push((draw_idx, slot));
            if has_active_shadows && draw.cast_shadows {
                self.static_shadow_indices_scratch.push(draw_idx);
            }
        }
        if !self.static_draws_scratch.is_empty() {
            let needed = self.static_draws_scratch.len();
            if needed > preview.static_draw_capacity {
                let new_cap = needed.next_power_of_two().max(preview.static_draw_capacity * 2);
                preview.static_draw_buffer = self.device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("preview_static_draws"),
                    size: (new_cap * size_of::<StaticDrawInstanceRaw>()) as wgpu::BufferAddress,
                    usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                });
                preview.static_draw_capacity = new_cap;
            }
            self.queue.write_buffer(
                &preview.static_draw_buffer,
                0,
                bytemuck::cast_slice(&self.static_draws_scratch),
            );
        }

        self.prop_instances_scratch.clear();
        self.prop_scene_batches_scratch.clear();
        self.prop_shadow_batches_scratch.clear();
        for (draw_idx, draw) in prop_draws.iter().enumerate() {
            if draw.instances.is_empty() || draw.model.lods.is_empty() {
                continue;
            }
            let start = self.prop_instances_scratch.len() as u32;
            let bounds = draw.model.bounds();
            for &m in draw.instances {
                let (aabb_min, aabb_max) = bounds.transformed_aabb(m);
                if aabb_intersects_frustum(&frustum_planes, aabb_min, aabb_max) {
                    self.prop_instances_scratch
                        .push(PropInstanceRaw::from_matrix(m, 0, false));
                }
            }
            let end = self.prop_instances_scratch.len() as u32;
            if end > start {
                let slice = PropBatchSlice {
                    draw_idx,
                    lod_idx: 0,
                    inst_start: start,
                    inst_end: end,
                };
                self.prop_scene_batches_scratch.push(slice);
                if has_active_shadows && draw.cast_shadows {
                    self.prop_shadow_batches_scratch.push(slice);
                }
            }
        }
        if !self.prop_instances_scratch.is_empty() {
            let needed = self.prop_instances_scratch.len();
            if needed > preview.prop_instance_capacity {
                let new_cap = needed.next_power_of_two().max(preview.prop_instance_capacity * 2);
                preview.prop_instance_buffer = self.device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("preview_prop_instances"),
                    size: (new_cap * size_of::<PropInstanceRaw>()) as wgpu::BufferAddress,
                    usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                });
                preview.prop_instance_capacity = new_cap;
            }
            self.queue.write_buffer(
                &preview.prop_instance_buffer,
                0,
                bytemuck::cast_slice(&self.prop_instances_scratch),
            );
        }

        self.skinned_instances_scratch.clear();
        self.skinned_palette_scratch.clear();
        self.skinned_scene_groups_scratch.clear();
        self.skinned_shadow_groups_scratch.clear();
        for (batch_idx, batch) in skinned_batches.iter().enumerate() {
            let palette_len = batch.model.joint_count();
            let all_bits = batch.model.all_submesh_bits();
            if batch.instances.is_empty() || palette_len == 0 || all_bits == 0 {
                continue;
            }
            self.skinned_scene_sort_scratch.clear();
            self.skinned_shadow_sort_scratch.clear();
            for inst in batch.instances {
                let mask = inst.submesh_mask & all_bits;
                if mask == 0 || inst.pose.palette().len() != palette_len {
                    continue;
                }
                let joint_offset = self.skinned_palette_scratch.len() as u32;
                self.skinned_palette_scratch
                    .extend(inst.pose.palette().iter().map(|m| m.to_cols_array_2d()));
                let gpu = SkinnedInstanceGpu::new(
                    inst.transform,
                    inst.tint,
                    joint_offset,
                    palette_len as u32,
                );
                self.skinned_scene_sort_scratch.push((mask, gpu));
                if has_active_shadows && inst.cast_shadows {
                    self.skinned_shadow_sort_scratch.push((mask, gpu));
                }
            }
            emit_skinned_groups(
                batch_idx,
                &mut self.skinned_scene_sort_scratch,
                &mut self.skinned_instances_scratch,
                &mut self.skinned_scene_groups_scratch,
            );
            emit_skinned_groups(
                batch_idx,
                &mut self.skinned_shadow_sort_scratch,
                &mut self.skinned_instances_scratch,
                &mut self.skinned_shadow_groups_scratch,
            );
        }

        let mut rebuild_sk_bg = false;
        if !self.skinned_instances_scratch.is_empty() {
            let needed = self.skinned_instances_scratch.len();
            if needed > preview.skinned_instance_capacity {
                let new_cap = needed
                    .next_power_of_two()
                    .max(preview.skinned_instance_capacity * 2);
                preview.skinned_instance_buffer =
                    self.device.create_buffer(&wgpu::BufferDescriptor {
                        label: Some("preview_skinned_instances"),
                        size: (new_cap * size_of::<SkinnedInstanceGpu>()) as wgpu::BufferAddress,
                        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                        mapped_at_creation: false,
                    });
                preview.skinned_instance_capacity = new_cap;
                rebuild_sk_bg = true;
            }
            self.queue.write_buffer(
                &preview.skinned_instance_buffer,
                0,
                bytemuck::cast_slice(&self.skinned_instances_scratch),
            );
        }
        if !self.skinned_palette_scratch.is_empty() {
            let needed = self.skinned_palette_scratch.len();
            if needed > preview.skinned_palette_capacity {
                let new_cap = needed
                    .next_power_of_two()
                    .max(preview.skinned_palette_capacity * 2);
                preview.skinned_palette_buffer =
                    self.device.create_buffer(&wgpu::BufferDescriptor {
                        label: Some("preview_skinned_palette"),
                        size: (new_cap * size_of::<[[f32; 4]; 4]>()) as wgpu::BufferAddress,
                        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                        mapped_at_creation: false,
                    });
                preview.skinned_palette_capacity = new_cap;
                rebuild_sk_bg = true;
            }
            self.queue.write_buffer(
                &preview.skinned_palette_buffer,
                0,
                bytemuck::cast_slice(&self.skinned_palette_scratch),
            );
        }
        if rebuild_sk_bg {
            preview.skinned_instance_bg = create_skinned_instance_bind_group(
                &self.device,
                &self.layouts.skinned_instance_bgl,
                &preview.skinned_instance_buffer,
                &preview.skinned_palette_buffer,
            );
        }

        // Independent ASCII cell scale strictly from parameter or preview target dimensions;
        // never reads or mutates the main world camera's zoom-linked atlas state.
        let eff_scale = ascii_cell_scale
            .map(|s| s.clamp(0.35, 4.0))
            .unwrap_or_else(|| PreviewTarget::auto_ascii_scale(pw, ph));
        let cell_dims = FontAtlas::scaled_cell_dims(eff_scale);
        let (atlas_view, ramp_count) =
            self.atlas
                .view_for_cell_dims(&self.device, &self.queue, cell_dims.0, cell_dims.1);
        preview.targets.select_or_build_ascii_bg(
            &self.device,
            &self.layouts,
            cell_dims,
            &atlas_view,
            &preview.ascii_params_buffer,
        );

        let mode = if apply_ascii { 0u32 } else { 2u32 };
        let flags = if apply_ascii { 2u32 } else { 0u32 };
        let ascii_params = crate::atlas::AsciiParams {
            cell_w: cell_dims.0,
            cell_h: cell_dims.1,
            ramp_count,
            mode,
            flags,
            time: 0.0,
            near: cam.near.max(0.01),
            far: cam.far.max(cam.near + 0.1),
            glyph_jitter: 0.0,
            contrast_spike: 0.0,
            cell_bg_fill: cam.post_fx.cell_bg_fill.max(0.0),
            glyph_contrast: cam.post_fx.glyph_contrast.max(0.0),
        };
        self.queue.write_buffer(
            &preview.ascii_params_buffer,
            0,
            bytemuck::bytes_of(&ascii_params),
        );

        let post_uniforms = PostUniforms::from_frame(
            &cam.post_fx,
            &StatusFxConfig::default(),
            mode,
            flags,
            0.0,
            is_srgb_format(self.config.format),
            !apply_ascii,
        );
        self.queue.write_buffer(
            &preview.post_uniform_buffer,
            0,
            bytemuck::bytes_of(&post_uniforms),
        );

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("preview_encoder"),
            });

        if prepared.active_point_shadows > 0 || prepared.active_spot_shadows > 0 {
            run_shadow_pass(
                &mut encoder,
                &ShadowPassInputs {
                    shadow: &self.shadow,
                    pipelines: &self.pipelines,
                    dir_shadow_active: false,
                    active_point_shadows: prepared.active_point_shadows,
                    active_spot_shadows: prepared.active_spot_shadows,
                    static_draws,
                    static_shadow_indices: &self.static_shadow_indices_scratch,
                    prop_draws,
                    prop_instance_buffer: &preview.prop_instance_buffer,
                    prop_shadow_batches: &self.prop_shadow_batches_scratch,
                    skinned_batches,
                    skinned_instance_bg: &preview.skinned_instance_bg,
                    skinned_shadow_groups: &self.skinned_shadow_groups_scratch,
                },
            );
        }

        run_scene_pass(
            &mut encoder,
            &ScenePassInputs {
                targets: &preview.targets,
                pipelines: &self.pipelines,
                scene_bind_group: &preview.scene_bind_group,
                clear_color: cam.clear_color,
                draw_sky: false,
                static_draws,
                static_draw_buffer: &preview.static_draw_buffer,
                static_scene_indices: &self.static_scene_indices_scratch,
                prop_draws,
                prop_instance_buffer: &preview.prop_instance_buffer,
                prop_scene_batches: &self.prop_scene_batches_scratch,
                skinned_batches,
                skinned_instance_bg: &preview.skinned_instance_bg,
                skinned_scene_groups: &self.skinned_scene_groups_scratch,
            },
        );

        run_post_passes(
            &mut encoder,
            &preview.targets,
            &self.pipelines,
            &preview.output_view,
            apply_ascii,
            None,
        );

        self.queue.submit(std::iter::once(encoder.finish()));
    }

    pub(crate) fn resize(&mut self, new_size: PhysicalSize<u32>) {
        if new_size.width > 0 && new_size.height > 0 {
            self.config.width = new_size.width;
            self.config.height = new_size.height;
            self.surface.configure(&self.device, &self.config);
            let (target_w, target_h) = self.resolve_internal_target_size(self.render_scale);
            self.rebuild_frame_targets(target_w, target_h, true);
            self.window.request_redraw();
        }
    }

    pub(crate) fn on_scale_factor_changed(&mut self) {
        let cur = self.window.inner_size();
        if cur.width > 0
            && cur.height > 0
            && (cur.width != self.config.width || cur.height != self.config.height)
        {
            self.resize(cur);
        } else {
            self.refresh_auto_ascii_scale();
            self.window.request_redraw();
        }
    }

    /// Uploads a [`StaticMeshData`] builder into a GPU-resident [`StaticMesh`].
    pub fn upload_static_mesh(&self, label: &str, data: &StaticMeshData) -> StaticMesh {
        StaticMesh::upload(&self.device, label, data)
    }

    /// Uploads axis-aligned contact ambient occlusion boxes used by `scene.wgsl`.
    pub fn set_shadow_boxes(&mut self, boxes: &[ShadowBox]) {
        self.shadow_box_count = boxes.len() as u32;
        self.scene_bind_group = create_scene_bind_group(
            &self.device,
            &self.layouts.scene_bgl,
            &self.scene_uniform_buffer,
            boxes,
            &self.light_buffer,
            &self.shadow,
            &self.interior_buffer,
            &self.los_buffer,
        );
    }

    /// Uploads fog-suppressing interior volumes (up to [`MAX_INTERIOR_VOLUMES`]).
    pub fn set_interior_volumes(&mut self, volumes: &[InteriorVolume]) {
        let count = volumes.len().min(MAX_INTERIOR_VOLUMES);
        let mut gpu = [InteriorVolumeGpu::zeroed(); MAX_INTERIOR_VOLUMES];
        for (dst, src) in gpu[..count].iter_mut().zip(&volumes[..count]) {
            *dst = src.to_gpu();
        }
        self.interior_volume_count = count as u32;
        if count > 0 {
            self.queue.write_buffer(
                &self.interior_buffer,
                0,
                bytemuck::cast_slice(&gpu[..count]),
            );
        }
    }

    /// Uploads the latest 512-ray line-of-sight [`VisibilityField`] to the GPU.
    pub fn set_visibility(&mut self, field: &VisibilityField) {
        self.queue.write_buffer(
            &self.los_buffer,
            0,
            bytemuck::cast_slice(field.distances()),
        );
        let origin = field.origin();
        let aim = field.aim_dir_xz();
        let (inner_cos, outer_cos) = field.cone_cos();
        self.los_state = Some(LosUniformState {
            origin_range: [origin.x, origin.y, origin.z, field.max_range()],
            aim_cone: [aim.x, aim.y, inner_cos, outer_cos],
            params: [field.peripheral_radius(), 0.0, 0.0, 0.0],
        });
    }

    /// Loads a multi-material `.glb` static prop asset.
    pub fn load_prop_model(&self, path: impl AsRef<Path>) -> Result<PropModel, String> {
        PropModel::load_glb(
            &self.device,
            &self.queue,
            &self.layouts.prop_material_bgl,
            &self.repeat_sampler,
            &self.prop_white_view,
            &self.prop_black_view,
            path.as_ref(),
        )
    }

    /// Loads a `.glb` prop asset with multiple `(path, max_distance)` LOD levels.
    pub fn load_prop_model_with_lods<P: AsRef<Path>>(
        &self,
        lods: &[(P, f32)],
    ) -> Result<PropModel, String> {
        PropModel::load_glb_with_lods(
            &self.device,
            &self.queue,
            &self.layouts.prop_material_bgl,
            &self.repeat_sampler,
            &self.prop_white_view,
            &self.prop_black_view,
            lods,
        )
    }

    /// Loads an additional `.glb` LOD level and attaches it to an existing [`PropModel`].
    pub fn attach_prop_lod(
        &self,
        base: &mut PropModel,
        transition_distance: f32,
        lod_path: impl AsRef<Path>,
        lod_max_distance: f32,
    ) -> Result<(), String> {
        let lod = self.load_prop_model(lod_path)?;
        base.attach_lod(transition_distance, lod, lod_max_distance);
        Ok(())
    }

    /// Loads a multi-material rigged/animated `.glb` asset as a shared [`SkinnedModel`].
    pub fn load_skinned_model(&self, path: impl AsRef<Path>) -> Result<SkinnedModel, String> {
        SkinnedModel::load_glb(
            &self.device,
            &self.queue,
            &self.layouts.prop_material_bgl,
            &self.repeat_sampler,
            &self.prop_white_view,
            &self.prop_black_view,
            path.as_ref(),
        )
    }

    /// Returns the active render mode index (`0` Hybrid ASCII, `1` Heavy ASCII, `2` Raw 3D, `3` G-Buffer Debug).
    pub fn render_mode(&self) -> u32 {
        self.atlas.params.mode
    }

    /// Explicitly selects a render mode (`0..=3`) and returns its human-readable label.
    pub fn set_render_mode(&mut self, mode: u32) -> &'static str {
        self.atlas.params.mode = mode % 4;
        match self.atlas.params.mode {
            0 => "Hybrid G-Buffer ASCII + Bloom",
            1 => "Heavy ASCII + Bloom",
            2 => "Atmospheric 3D + HDR Post",
            _ => "G-Buffer Debug (R=Edge, G=FogMask, B=NormalEdge)",
        }
    }

    /// Returns `true` when the `ascii.wgsl` visor/debug filter pass is active (`mode != 2`).
    pub fn is_ascii_enabled(&self) -> bool {
        self.atlas.params.mode != 2
    }

    /// Enables (`Hybrid ASCII`, mode `0`) or bypasses (`Atmospheric 3D`, mode `2`) `ascii.wgsl`.
    pub fn set_ascii_enabled(&mut self, enabled: bool) {
        self.atlas.params.mode = if enabled { 0 } else { 2 };
    }

    /// Toggles the `ascii.wgsl` pass on/off as a visor/camera effect and returns the new enabled state.
    pub fn toggle_ascii(&mut self) -> bool {
        let next = !self.is_ascii_enabled();
        self.set_ascii_enabled(next);
        next
    }

    /// Cycles between Hybrid ASCII, Heavy ASCII, Atmospheric 3D (ASCII bypassed), and G-Buffer Debug modes.
    pub fn cycle_mode(&mut self) -> &'static str {
        self.set_render_mode(self.atlas.params.mode + 1)
    }

    /// Toggles world-space volumetric fog shading and returns the new enabled state.
    pub fn toggle_fog(&mut self) -> bool {
        self.atlas.params.flags ^= 1;
        (self.atlas.params.flags & 1) != 0
    }

    /// Toggles subtle G-buffer lit-edge accents in the ASCII pass and returns the new state.
    pub fn toggle_edge_accent(&mut self) -> bool {
        self.atlas.params.flags ^= 2;
        (self.atlas.params.flags & 2) != 0
    }

    /// Reloads all WGSL shaders (including `ui.wgsl`) from the configured shader directory.
    pub fn reload_shaders(&mut self) -> bool {
        self.pipelines.reload(
            &self.device,
            &self.layouts,
            self.config.format,
            self.shader_dir.as_deref(),
        )
    }

    /// Renders a full frame plus any [`UiDrawList`] previously queued via [`Self::submit_ui`].
    pub fn render(
        &mut self,
        frame_params: &FrameParams,
        lights: &[PointLight],
        static_draws: &[StaticMeshDraw<'_>],
        prop_draws: &[PropDraw<'_>],
        skinned_batches: &[SkinnedBatch<'_>],
        vfx: &VfxDrawList,
    ) {
        let queued = std::mem::take(&mut self.queued_ui);
        self.render_with_ui(
            frame_params,
            lights,
            static_draws,
            prop_draws,
            skinned_batches,
            vfx,
            &queued,
        );
        self.queued_ui = queued;
        self.queued_ui.clear();
    }

    /// Renders a full frame followed by the crisp native-resolution post-ASCII `ui` overlay pass.
    #[allow(clippy::too_many_arguments)]
    pub fn render_with_ui(
        &mut self,
        frame_params: &FrameParams,
        lights: &[PointLight],
        static_draws: &[StaticMeshDraw<'_>],
        prop_draws: &[PropDraw<'_>],
        skinned_batches: &[SkinnedBatch<'_>],
        vfx: &VfxDrawList,
        ui: &UiDrawList,
    ) {
        let cur_size = self.window.inner_size();
        if cur_size.width == 0 || cur_size.height == 0 {
            return;
        }
        if cur_size.width != self.config.width || cur_size.height != self.config.height {
            self.resize(cur_size);
        }
        let req_scale = if frame_params.render_scale.is_finite() {
            frame_params.render_scale.clamp(0.5, 1.0)
        } else {
            1.0
        };
        self.render_scale = req_scale;
        let (target_w, target_h) = self.resolve_internal_target_size(req_scale);
        if self.targets.width != target_w || self.targets.height != target_h {
            self.rebuild_frame_targets(target_w, target_h, false);
        }
        let upscale_filter = if target_w != self.config.width || target_h != self.config.height {
            Some(self.upscale_filter)
        } else {
            None
        };

        let aspect = self.config.width as f32 / self.config.height as f32;
        let cam = resolve_camera(frame_params, aspect);
        let eye = cam.eye;
        let view_proj = cam.view_proj;
        let zoom = effective_camera_zoom(frame_params);

        let focus_pos = frame_params
            .camera_override
            .map_or(frame_params.player_pos, |ov| ov.target);

        let prepared = prepare_shadow_lights(&self.queue, &self.shadow, lights, focus_pos);
        let light_count = prepared.light_count;
        let active_point_shadows = prepared.active_point_shadows;
        let active_spot_shadows = prepared.active_spot_shadows;
        let spot_shadow_vp = prepared.spot_shadow_vp;
        let mut shadow_spheres = prepared.shadow_spheres;
        let mut shadow_sphere_count = prepared.shadow_sphere_count;

        let dir_shadow_active = frame_params.environment.dir_shadows_enabled
            && frame_params.environment.key_color.length_squared() > 1e-6;
        let dir_shadow_vp = if dir_shadow_active {
            let extent = frame_params.environment.dir_shadow_extent.max(6.0);
            let vp = compute_dir_shadow_vp(frame_params.environment.key_dir, focus_pos, extent);
            self.queue
                .write_buffer(&self.shadow.dir_buffer, 0, bytemuck::bytes_of(&vp));
            let cover_r = extent * 1.65;
            shadow_spheres[shadow_sphere_count] = (focus_pos, cover_r * cover_r);
            shadow_sphere_count += 1;
            vp
        } else {
            Mat4::IDENTITY.to_cols_array_2d()
        };

        if light_count > 0 {
            self.queue.write_buffer(
                &self.light_buffer,
                0,
                bytemuck::cast_slice(&prepared.gpu_lights[..light_count]),
            );
        }

        let fog_f = if (self.atlas.params.flags & 1) != 0 {
            1.0
        } else {
            0.0
        };
        let los_f = if frame_params.environment.los_enabled && self.los_state.is_some() {
            1.0
        } else {
            0.0
        };
        let los_uniform = self.los_state.unwrap_or_default();
        let scene_uniforms = SceneUniforms::from_frame(
            frame_params,
            &SceneFrameData {
                view_proj,
                spot_shadow_vp,
                dir_shadow_vp,
                dir_shadow_enabled: dir_shadow_active,
                eye,
                fog_enabled: fog_f,
                los_enabled: los_f,
                shadow_near: SHADOW_NEAR,
                shadow_far: SHADOW_FAR,
                counts: [
                    light_count as u32,
                    self.shadow_box_count,
                    self.interior_volume_count,
                    0,
                ],
                los: los_uniform,
            },
        );
        self.queue.write_buffer(
            &self.scene_uniform_buffer,
            0,
            bytemuck::bytes_of(&scene_uniforms),
        );

        self.static_draws_scratch.clear();
        self.static_scene_indices_scratch.clear();
        self.static_shadow_indices_scratch.clear();
        for (draw_idx, draw) in static_draws.iter().enumerate() {
            let group_op = frame_params.cutaway_group_opacity(draw.cutaway_group);
            if group_op > 0.001 {
                let inst_slot = self.static_draws_scratch.len() as u32;
                self.static_draws_scratch.push(StaticDrawInstanceRaw::new(
                    draw.cutaway_group,
                    draw.allow_ray_cutaway,
                ));
                self.static_scene_indices_scratch.push((draw_idx, inst_slot));
            }
            let casts_shadow =
                draw.cast_shadows && (draw.keep_shadow_when_cut || group_op >= 0.99);
            if casts_shadow {
                self.static_shadow_indices_scratch.push(draw_idx);
            }
        }
        if !self.static_draws_scratch.is_empty() {
            let needed = self.static_draws_scratch.len();
            if needed > self.static_draw_capacity {
                let new_cap = needed
                    .next_power_of_two()
                    .max(self.static_draw_capacity * 2);
                self.static_draw_buffer = self.device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("static_draw_instances"),
                    size: (new_cap * size_of::<StaticDrawInstanceRaw>()) as wgpu::BufferAddress,
                    usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                });
                self.static_draw_capacity = new_cap;
            }
            self.queue.write_buffer(
                &self.static_draw_buffer,
                0,
                bytemuck::cast_slice(&self.static_draws_scratch),
            );
        }

        let frustum_planes = extract_frustum_planes(view_proj);
        self.prop_instances_scratch.clear();
        self.prop_scene_batches_scratch.clear();
        self.prop_shadow_batches_scratch.clear();
        let has_active_shadows = shadow_sphere_count > 0;
        let mut visible_prop_instances = 0u32;
        for (draw_idx, draw) in prop_draws.iter().enumerate() {
            if draw.instances.is_empty() || draw.model.lods.is_empty() {
                continue;
            }
            let lod_count = draw.model.lods.len();
            let group_op = frame_params.cutaway_group_opacity(draw.cutaway_group);
            let draw_scene = group_op > 0.001;
            let draw_shadow = has_active_shadows
                && draw.cast_shadows
                && (draw.keep_shadow_when_cut || group_op >= 0.99);
            if !draw_scene && !draw_shadow {
                continue;
            }

            if self.prop_lod_buckets_scratch.len() < lod_count {
                self.prop_lod_buckets_scratch
                    .resize_with(lod_count, Vec::new);
            }
            for bucket in &mut self.prop_lod_buckets_scratch[..lod_count] {
                bucket.clear();
            }
            if draw_shadow {
                if self.prop_shadow_lod_buckets_scratch.len() < lod_count {
                    self.prop_shadow_lod_buckets_scratch
                        .resize_with(lod_count, Vec::new);
                }
                for bucket in &mut self.prop_shadow_lod_buckets_scratch[..lod_count] {
                    bucket.clear();
                }
            }

            let bounds = draw.model.bounds();
            for &m in draw.instances {
                let (aabb_min, aabb_max) = bounds.transformed_aabb(m);
                let closest_eye = eye.clamp(aabb_min, aabb_max);
                let cam_dist = eye.distance(closest_eye);
                let mut raw_cached: Option<PropInstanceRaw> = None;

                if draw_scene
                    && cam_dist <= draw.max_distance
                    && aabb_intersects_frustum(&frustum_planes, aabb_min, aabb_max)
                    && let Some(lod_idx) = draw.model.select_lod_for_view(cam_dist, zoom, cam.fov_deg)
                {
                    let raw = *raw_cached.get_or_insert_with(|| {
                        PropInstanceRaw::from_matrix(m, draw.cutaway_group, draw.allow_ray_cutaway)
                    });
                    self.prop_lod_buckets_scratch[lod_idx].push(raw);
                    visible_prop_instances += 1;
                }

                if draw_shadow {
                    let in_shadow_range = shadow_spheres[..shadow_sphere_count]
                        .iter()
                        .any(|&(lp, r_sq)| {
                            lp.distance_squared(lp.clamp(aabb_min, aabb_max)) <= r_sq
                        });
                    if in_shadow_range {
                        let lod_idx = draw
                            .model
                            .select_lod_for_view(cam_dist, zoom, cam.fov_deg)
                            .unwrap_or(lod_count - 1);
                        let raw = *raw_cached.get_or_insert_with(|| {
                            PropInstanceRaw::from_matrix(
                                m,
                                draw.cutaway_group,
                                draw.allow_ray_cutaway,
                            )
                        });
                        self.prop_shadow_lod_buckets_scratch[lod_idx].push(raw);
                    }
                }
            }

            if draw_scene {
                for (lod_idx, bucket) in
                    self.prop_lod_buckets_scratch[..lod_count].iter().enumerate()
                {
                    if bucket.is_empty() {
                        continue;
                    }
                    let inst_start = self.prop_instances_scratch.len() as u32;
                    self.prop_instances_scratch.extend_from_slice(bucket);
                    let inst_end = self.prop_instances_scratch.len() as u32;
                    self.prop_scene_batches_scratch.push(PropBatchSlice {
                        draw_idx,
                        lod_idx,
                        inst_start,
                        inst_end,
                    });
                }
            }
            if draw_shadow {
                for (lod_idx, bucket) in self.prop_shadow_lod_buckets_scratch[..lod_count]
                    .iter()
                    .enumerate()
                {
                    if bucket.is_empty() {
                        continue;
                    }
                    let inst_start = self.prop_instances_scratch.len() as u32;
                    self.prop_instances_scratch.extend_from_slice(bucket);
                    let inst_end = self.prop_instances_scratch.len() as u32;
                    self.prop_shadow_batches_scratch.push(PropBatchSlice {
                        draw_idx,
                        lod_idx,
                        inst_start,
                        inst_end,
                    });
                }
            }
        }
        if !self.prop_instances_scratch.is_empty() {
            let needed = self.prop_instances_scratch.len();
            if needed > self.prop_instance_capacity {
                let new_cap = needed
                    .next_power_of_two()
                    .max(self.prop_instance_capacity * 2);
                self.prop_instance_buffer = self.device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("prop_instances"),
                    size: (new_cap * size_of::<PropInstanceRaw>()) as wgpu::BufferAddress,
                    usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                });
                self.prop_instance_capacity = new_cap;
            }
            self.queue.write_buffer(
                &self.prop_instance_buffer,
                0,
                bytemuck::cast_slice(&self.prop_instances_scratch),
            );
        }

        self.skinned_instances_scratch.clear();
        self.skinned_palette_scratch.clear();
        self.skinned_scene_groups_scratch.clear();
        self.skinned_shadow_groups_scratch.clear();
        let mut visible_skinned_instances = 0u32;
        for (batch_idx, batch) in skinned_batches.iter().enumerate() {
            let model = batch.model;
            let palette_len = model.joint_count();
            let all_bits = model.all_submesh_bits();
            if batch.instances.is_empty() || palette_len == 0 || all_bits == 0 {
                continue;
            }
            self.skinned_scene_sort_scratch.clear();
            self.skinned_shadow_sort_scratch.clear();
            for inst in batch.instances {
                let mask = inst.submesh_mask & all_bits;
                if mask == 0 {
                    continue;
                }
                let pal = inst.pose.palette();
                if pal.len() != palette_len {
                    continue;
                }
                let (aabb_min, aabb_max) = inst.pose.local_bounds().transformed_aabb(inst.transform);
                let cam_dist = eye.distance(eye.clamp(aabb_min, aabb_max));
                let in_view = cam_dist <= batch.max_distance
                    && aabb_intersects_frustum(&frustum_planes, aabb_min, aabb_max);
                let in_shadow = has_active_shadows
                    && inst.cast_shadows
                    && shadow_spheres[..shadow_sphere_count]
                        .iter()
                        .any(|&(lp, r_sq)| {
                            lp.distance_squared(lp.clamp(aabb_min, aabb_max)) <= r_sq
                        });
                if !in_view && !in_shadow {
                    continue;
                }
                let joint_offset = self.skinned_palette_scratch.len() as u32;
                self.skinned_palette_scratch
                    .extend(pal.iter().map(|m| m.to_cols_array_2d()));
                let gpu = SkinnedInstanceGpu::new(
                    inst.transform,
                    inst.tint,
                    joint_offset,
                    palette_len as u32,
                );
                if in_view {
                    self.skinned_scene_sort_scratch.push((mask, gpu));
                    visible_skinned_instances += 1;
                }
                if in_shadow {
                    self.skinned_shadow_sort_scratch.push((mask, gpu));
                }
            }
            emit_skinned_groups(
                batch_idx,
                &mut self.skinned_scene_sort_scratch,
                &mut self.skinned_instances_scratch,
                &mut self.skinned_scene_groups_scratch,
            );
            emit_skinned_groups(
                batch_idx,
                &mut self.skinned_shadow_sort_scratch,
                &mut self.skinned_instances_scratch,
                &mut self.skinned_shadow_groups_scratch,
            );
        }

        let mut rebuild_skinned_bg = false;
        if !self.skinned_instances_scratch.is_empty() {
            let needed = self.skinned_instances_scratch.len();
            if needed > self.skinned_instance_capacity {
                let new_cap = needed
                    .next_power_of_two()
                    .max(self.skinned_instance_capacity * 2);
                self.skinned_instance_buffer = self.device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("skinned_instances"),
                    size: (new_cap * size_of::<SkinnedInstanceGpu>()) as wgpu::BufferAddress,
                    usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                });
                self.skinned_instance_capacity = new_cap;
                rebuild_skinned_bg = true;
            }
            self.queue.write_buffer(
                &self.skinned_instance_buffer,
                0,
                bytemuck::cast_slice(&self.skinned_instances_scratch),
            );
        }
        if !self.skinned_palette_scratch.is_empty() {
            let needed = self.skinned_palette_scratch.len();
            if needed > self.skinned_palette_capacity {
                let new_cap = needed
                    .next_power_of_two()
                    .max(self.skinned_palette_capacity * 2);
                self.skinned_palette_buffer = self.device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("skinned_joint_palette"),
                    size: (new_cap * size_of::<[[f32; 4]; 4]>()) as wgpu::BufferAddress,
                    usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                });
                self.skinned_palette_capacity = new_cap;
                rebuild_skinned_bg = true;
            }
            self.queue.write_buffer(
                &self.skinned_palette_buffer,
                0,
                bytemuck::cast_slice(&self.skinned_palette_scratch),
            );
        }
        if rebuild_skinned_bg {
            self.skinned_instance_bg = create_skinned_instance_bind_group(
                &self.device,
                &self.layouts.skinned_instance_bgl,
                &self.skinned_instance_buffer,
                &self.skinned_palette_buffer,
            );
        }

        // Frustum-cull and pack pre-ASCII HDR VFX beams, decals, and billboards (zero per-frame allocs)
        self.vfx_beams_scratch.clear();
        self.vfx_quads_scratch.clear();
        self.vfx_decal_alpha_scratch.clear();
        self.vfx_decal_add_scratch.clear();
        self.vfx_billboard_alpha_scratch.clear();
        self.vfx_billboard_add_scratch.clear();

        if !vfx.is_empty() {
            let vfx_uniforms = VfxUniforms::new(
                view_proj,
                eye,
                cam.cam_right,
                cam.cam_up,
                target_w as f32,
                target_h as f32,
                cam.fov_deg,
                frame_params.elapsed,
                vfx.min_beam_px,
                vfx.min_quad_px,
            );
            self.queue.write_buffer(
                &self.vfx_uniform_buffer,
                0,
                bytemuck::bytes_of(&vfx_uniforms),
            );

            for beam in &vfx.beams {
                if beam.color.w <= 1e-4 {
                    continue;
                }
                let (bmin, bmax) = beam.aabb();
                if aabb_intersects_frustum(&frustum_planes, bmin, bmax) {
                    self.vfx_beams_scratch.push(VfxBeamGpu::from_beam(beam));
                }
            }

            for quad in &vfx.quads {
                if quad.color.w <= 1e-4 {
                    continue;
                }
                let (qmin, qmax) = quad.aabb();
                if !aabb_intersects_frustum(&frustum_planes, qmin, qmax) {
                    continue;
                }
                let gpu = VfxQuadGpu::from_quad(quad);
                match (quad.billboard, quad.additive) {
                    (false, false) => self.vfx_decal_alpha_scratch.push(gpu),
                    (false, true) => self.vfx_decal_add_scratch.push(gpu),
                    (true, false) => {
                        let dist_sq = quad.position.distance_squared(eye);
                        self.vfx_billboard_alpha_scratch.push((dist_sq, gpu));
                    }
                    (true, true) => self.vfx_billboard_add_scratch.push(gpu),
                }
            }

            // Sort alpha-blended billboards (smoke/ash) back-to-front for clean layering
            if self.vfx_billboard_alpha_scratch.len() > 1 {
                self.vfx_billboard_alpha_scratch
                    .sort_unstable_by(|a, b| b.0.total_cmp(&a.0));
            }
        }

        let decal_alpha_start = 0u32;
        self.vfx_quads_scratch
            .extend_from_slice(&self.vfx_decal_alpha_scratch);
        let decal_alpha_end = self.vfx_quads_scratch.len() as u32;

        let decal_add_start = decal_alpha_end;
        self.vfx_quads_scratch
            .extend_from_slice(&self.vfx_decal_add_scratch);
        let decal_add_end = self.vfx_quads_scratch.len() as u32;

        let billboard_alpha_start = decal_add_end;
        self.vfx_quads_scratch
            .extend(self.vfx_billboard_alpha_scratch.iter().map(|e| e.1));
        let billboard_alpha_end = self.vfx_quads_scratch.len() as u32;

        let billboard_add_start = billboard_alpha_end;
        self.vfx_quads_scratch
            .extend_from_slice(&self.vfx_billboard_add_scratch);
        let billboard_add_end = self.vfx_quads_scratch.len() as u32;

        if !self.vfx_beams_scratch.is_empty() {
            let needed = self.vfx_beams_scratch.len();
            if needed > self.vfx_beam_capacity {
                let new_cap = needed
                    .next_power_of_two()
                    .max(self.vfx_beam_capacity * 2);
                self.vfx_beam_buffer = self.device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("vfx_beams"),
                    size: (new_cap * size_of::<VfxBeamGpu>()) as wgpu::BufferAddress,
                    usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                });
                self.vfx_beam_capacity = new_cap;
            }
            self.queue.write_buffer(
                &self.vfx_beam_buffer,
                0,
                bytemuck::cast_slice(&self.vfx_beams_scratch),
            );
        }
        if !self.vfx_quads_scratch.is_empty() {
            let needed = self.vfx_quads_scratch.len();
            if needed > self.vfx_quad_capacity {
                let new_cap = needed
                    .next_power_of_two()
                    .max(self.vfx_quad_capacity * 2);
                self.vfx_quad_buffer = self.device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("vfx_quads"),
                    size: (new_cap * size_of::<VfxQuadGpu>()) as wgpu::BufferAddress,
                    usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                });
                self.vfx_quad_capacity = new_cap;
            }
            self.queue.write_buffer(
                &self.vfx_quad_buffer,
                0,
                bytemuck::cast_slice(&self.vfx_quads_scratch),
            );
        }

        let vfx_ranges = VfxPassRanges {
            decal_alpha: (decal_alpha_start, decal_alpha_end),
            decal_additive: (decal_add_start, decal_add_end),
            billboard_alpha: (billboard_alpha_start, billboard_alpha_end),
            billboard_additive: (billboard_add_start, billboard_add_end),
            beam_count: self.vfx_beams_scratch.len() as u32,
        };

        let run_ascii = self.atlas.params.mode != 2;
        if run_ascii {
            self.ascii_last_zoom = zoom;
            if self.ascii_auto_scale {
                let scale = FontAtlas::compute_auto_scale_for_zoom(
                    target_w,
                    target_h,
                    self.window.scale_factor(),
                    zoom,
                );
                if self.apply_auto_ascii_scale_hysteresis(scale) {
                    self.targets.select_or_build_ascii_bg(
                        &self.device,
                        &self.layouts,
                        self.ascii_cell_size(),
                        &self.atlas.view,
                        &self.ascii_params_buffer,
                    );
                }
            }

            self.atlas.params.time = frame_params.elapsed;
            self.atlas.params.near = frame_params.camera.near;
            self.atlas.params.far = frame_params.camera.far;
            self.atlas.params.glyph_jitter = frame_params.status_fx.glyph_jitter;
            self.atlas.params.contrast_spike = frame_params.status_fx.contrast_spike;
            self.atlas.params.cell_bg_fill = frame_params.post_fx.cell_bg_fill.max(0.0);
            self.atlas.params.glyph_contrast = frame_params.post_fx.glyph_contrast.max(0.0);
            self.queue.write_buffer(
                &self.ascii_params_buffer,
                0,
                bytemuck::bytes_of(&self.atlas.params),
            );
        }

        let post_uniforms = PostUniforms::from_frame(
            &frame_params.post_fx,
            &frame_params.status_fx,
            self.atlas.params.mode,
            self.atlas.params.flags,
            frame_params.elapsed,
            is_srgb_format(self.config.format),
            !run_ascii,
        );
        self.queue.write_buffer(
            &self.post_uniform_buffer,
            0,
            bytemuck::bytes_of(&post_uniforms),
        );

        let (frame, needs_reconfigure) = match self.surface.get_current_texture() {
            wgpu::CurrentSurfaceTexture::Success(frame) => (frame, false),
            wgpu::CurrentSurfaceTexture::Suboptimal(frame) => (frame, true),
            wgpu::CurrentSurfaceTexture::Timeout | wgpu::CurrentSurfaceTexture::Occluded => return,
            wgpu::CurrentSurfaceTexture::Outdated | wgpu::CurrentSurfaceTexture::Lost => {
                self.surface.configure(&self.device, &self.config);
                return;
            }
            wgpu::CurrentSurfaceTexture::Validation => {
                panic!("Validation error while acquiring surface texture");
            }
        };

        let frame_view = frame
            .texture
            .create_view(&wgpu::TextureViewDescriptor::default());

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("frame_encoder"),
            });

        // Pass 0: Real-time shadows (2048x2048 directional key + up to 4 point cubemaps + up to 2 spotlights)
        let shadow_draw_calls =
            if dir_shadow_active || active_point_shadows > 0 || active_spot_shadows > 0 {
                run_shadow_pass(
                    &mut encoder,
                    &ShadowPassInputs {
                        shadow: &self.shadow,
                        pipelines: &self.pipelines,
                        dir_shadow_active,
                        active_point_shadows,
                        active_spot_shadows,
                        static_draws,
                        static_shadow_indices: &self.static_shadow_indices_scratch,
                        prop_draws,
                        prop_instance_buffer: &self.prop_instance_buffer,
                        prop_shadow_batches: &self.prop_shadow_batches_scratch,
                        skinned_batches,
                        skinned_instance_bg: &self.skinned_instance_bg,
                        skinned_shadow_groups: &self.skinned_shadow_groups_scratch,
                    },
                )
            } else {
                0
            };

        // Pass 1: 3D Static Meshes + Props + Skinned Models + Procedural Overcast Sky -> HDR Color + Normal/Fog G-Buffer + Depth
        let scene_draw_calls = run_scene_pass(
            &mut encoder,
            &ScenePassInputs {
                targets: &self.targets,
                pipelines: &self.pipelines,
                scene_bind_group: &self.scene_bind_group,
                clear_color: frame_params.environment.clear_color,
                draw_sky: frame_params.environment.sky_gradient_enabled,
                static_draws,
                static_draw_buffer: &self.static_draw_buffer,
                static_scene_indices: &self.static_scene_indices_scratch,
                prop_draws,
                prop_instance_buffer: &self.prop_instance_buffer,
                prop_scene_batches: &self.prop_scene_batches_scratch,
                skinned_batches,
                skinned_instance_bg: &self.skinned_instance_bg,
                skinned_scene_groups: &self.skinned_scene_groups_scratch,
            },
        );

        // Pass 1b: Pre-post HDR VFX & decals -> HDR Color only (preserves G-Buffer normal/fog) against Scene Depth
        let vfx_draw_calls = run_vfx_pass(
            &mut encoder,
            &VfxPassInputs {
                targets: &self.targets,
                pipelines: &self.pipelines,
                vfx_bind_group: &self.vfx_bind_group,
                vfx_beam_buffer: &self.vfx_beam_buffer,
                vfx_quad_buffer: &self.vfx_quad_buffer,
                vfx_ranges,
            },
        );

        // Passes 2-4: (Optional ASCII visor) -> HDR Bloom -> Composite + ACES + Grit (-> Upscale Blit if scaled) -> swapchain
        let post_draw_calls = run_post_passes(
            &mut encoder,
            &self.targets,
            &self.pipelines,
            &frame_view,
            run_ascii,
            upscale_filter,
        );

        // Pass 5: Crisp native-resolution 2D UI & text overlay directly onto swapchain
        let ui_ppp = self.ui_pixels_per_point();
        self.ui_renderer.prepare(
            &self.device,
            &self.queue,
            &self.layouts.ui_bgl,
            ui,
            (self.config.width, self.config.height),
            self.config.format,
            ui_ppp,
        );
        let ui_draw_calls = run_ui_pass(
            &mut encoder,
            &frame_view,
            (self.config.width, self.config.height),
            &self.pipelines.ui,
            &self.ui_renderer,
        );

        self.last_frame_stats = FrameStats {
            visible_prop_instances,
            visible_skinned_instances,
            visible_vfx_beams: self.vfx_beams_scratch.len() as u32,
            visible_vfx_quads: self.vfx_quads_scratch.len() as u32,
            draw_calls: shadow_draw_calls
                + scene_draw_calls
                + vfx_draw_calls
                + post_draw_calls
                + ui_draw_calls,
            shadow_draw_calls,
            ui_draw_calls,
            active_lights: light_count as u32,
            active_shadow_lights: (active_point_shadows
                + active_spot_shadows
                + usize::from(dir_shadow_active)) as u32,
        };

        self.queue.submit(std::iter::once(encoder.finish()));
        self.window.pre_present_notify();
        self.queue.present(frame);

        if needs_reconfigure {
            self.surface.configure(&self.device, &self.config);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn frustum_culling_accepts_visible_and_rejects_outside_aabbs() {
        let view = glam::camera::rh::view::look_at_mat4(
            Vec3::new(0.0, 5.0, 10.0),
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::Y,
        );
        let proj = glam::camera::rh::proj::directx::perspective(
            45.0_f32.to_radians(),
            16.0 / 9.0,
            0.5,
            100.0,
        );
        let planes = extract_frustum_planes(proj * view);

        // Target center box -> visible
        assert!(aabb_intersects_frustum(
            &planes,
            Vec3::new(-1.0, -1.0, -1.0),
            Vec3::new(1.0, 1.0, 1.0)
        ));
        // Far behind camera -> culled
        assert!(!aabb_intersects_frustum(
            &planes,
            Vec3::new(-1.0, 4.0, 20.0),
            Vec3::new(1.0, 6.0, 22.0)
        ));
        // Far to the right -> culled
        assert!(!aabb_intersects_frustum(
            &planes,
            Vec3::new(40.0, -1.0, -1.0),
            Vec3::new(42.0, 1.0, 1.0)
        ));
        // Past far plane -> culled
        assert!(!aabb_intersects_frustum(
            &planes,
            Vec3::new(-1.0, -50.0, -150.0),
            Vec3::new(1.0, -48.0, -140.0)
        ));
    }

    #[test]
    fn headless_frame_with_vfx_passes_wgpu_validation() {
        use crate::vfx::{VfxBeam, VfxQuad};
        use glam::Vec4;

        let instance = wgpu::Instance::default();
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::LowPower,
            compatible_surface: None,
            force_fallback_adapter: false,
            apply_limit_buckets: false,
        }))
        .or_else(|_| {
            pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::LowPower,
                compatible_surface: None,
                force_fallback_adapter: true,
                apply_limit_buckets: false,
            }))
        });
        let Ok(adapter) = adapter else {
            eprintln!("Skipping headless VFX frame validation test: no GPU adapter available");
            return;
        };

        let (device, queue) =
            pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor::default()))
                .expect("Failed to create headless device");

        let surface_format = wgpu::TextureFormat::Bgra8UnormSrgb;
        let width = 128u32;
        let height = 128u32;

        let layouts = Layouts::new(&device);
        let shadow = ShadowResources::new(&device, &layouts.shadow_bgl);
        let atlas = FontAtlas::try_new(&device, &queue, FontSource::SystemFallback, 1.0)
            .expect("Failed to initialize FontAtlas for headless test");

        let linear_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("test_linear_sampler"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        let nearest_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("test_nearest_sampler"),
            mag_filter: wgpu::FilterMode::Nearest,
            min_filter: wgpu::FilterMode::Nearest,
            ..Default::default()
        });
        let ascii_params_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("test_ascii_params"),
            contents: bytemuck::bytes_of(&atlas.params),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        let init_post = PostUniforms::from_frame(
            &PostFxConfig::default(),
            &StatusFxConfig::default(),
            atlas.params.mode,
            atlas.params.flags,
            0.0,
            is_srgb_format(surface_format),
            atlas.params.mode == 2,
        );
        let post_uniform_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("test_post_uniforms"),
            contents: bytemuck::bytes_of(&init_post),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });

        let mut targets = FrameTargets::new(
            &device,
            &layouts,
            width,
            height,
            &TargetBuffers {
                atlas_view: &atlas.view,
                cell_dims: (atlas.params.cell_w, atlas.params.cell_h),
                cached_atlas_views: atlas.cached_views(),
                ascii_params_buffer: &ascii_params_buffer,
                post_uniform_buffer: &post_uniform_buffer,
                linear_sampler: &linear_sampler,
                nearest_sampler: &nearest_sampler,
                output_format: surface_format,
            },
        );

        let mut pipelines = Pipelines::build_all(&device, &layouts, surface_format, None)
            .expect("Embedded pipelines must validate");
        let shader_dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("shaders");
        assert!(
            pipelines.reload(&device, &layouts, surface_format, Some(&shader_dir)),
            "Hot-reloading WGSL shaders (including vfx.wgsl) from disk must succeed"
        );

        let scene_uniform_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("test_scene_uniforms"),
            contents: bytemuck::bytes_of(&SceneUniforms::initial(SHADOW_NEAR, SHADOW_FAR)),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        let light_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("test_lights"),
            contents: bytemuck::cast_slice(&[PointLight::zeroed(); MAX_POINT_LIGHTS]),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        });
        let interior_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("test_interiors"),
            contents: bytemuck::cast_slice(&[InteriorVolumeGpu::zeroed(); MAX_INTERIOR_VOLUMES]),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        });
        let los_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("test_los"),
            contents: bytemuck::cast_slice(&[1000.0_f32; VISIBILITY_RAY_COUNT]),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        });
        let scene_bind_group = create_scene_bind_group(
            &device,
            &layouts.scene_bgl,
            &scene_uniform_buffer,
            &[],
            &light_buffer,
            &shadow,
            &interior_buffer,
            &los_buffer,
        );

        let mut mesh_data = StaticMeshData::default();
        mesh_data.push_box([0.0, -0.5, 0.0], [2.0, 0.5, 2.0], [0.4, 0.45, 0.5], 0.0);
        let static_mesh = StaticMesh::upload(&device, "test_floor", &mesh_data);
        let static_draws = [StaticMeshDraw::new(&static_mesh)];
        let static_draw_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("test_static_draws"),
            contents: bytemuck::bytes_of(&StaticDrawInstanceRaw::new(0, false)),
            usage: wgpu::BufferUsages::VERTEX,
        });
        let prop_instance_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("test_prop_instances"),
            size: size_of::<PropInstanceRaw>() as wgpu::BufferAddress,
            usage: wgpu::BufferUsages::VERTEX,
            mapped_at_creation: false,
        });
        let skinned_instance_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("test_skinned_instances"),
            size: size_of::<SkinnedInstanceGpu>() as wgpu::BufferAddress,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let skinned_palette_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("test_skinned_palette"),
            size: size_of::<[[f32; 4]; 4]>() as wgpu::BufferAddress,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let skinned_instance_bg = create_skinned_instance_bind_group(
            &device,
            &layouts.skinned_instance_bgl,
            &skinned_instance_buffer,
            &skinned_palette_buffer,
        );

        let vfx_uniform_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("test_vfx_uniforms"),
            contents: bytemuck::bytes_of(&VfxUniforms::initial()),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let vfx_bind_group =
            create_vfx_bind_group(&device, &layouts.vfx_bgl, &vfx_uniform_buffer);

        let beam = VfxBeam::new(
            Vec3::new(-1.0, 1.0, 0.0),
            Vec3::new(1.0, 1.0, 0.0),
            0.08,
            Vec4::new(3.0, 1.5, 0.4, 1.0),
        );
        let vfx_beam_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("test_vfx_beams"),
            contents: bytemuck::bytes_of(&VfxBeamGpu::from_beam(&beam)),
            usage: wgpu::BufferUsages::VERTEX,
        });

        let quads = [
            VfxQuadGpu::from_quad(&VfxQuad::decal(
                Vec3::new(0.0, 0.02, 0.0),
                Vec3::Y,
                Vec2::splat(0.8),
                0.0,
                Vec4::new(0.1, 0.1, 0.12, 0.85),
                false,
            )),
            VfxQuadGpu::from_quad(&VfxQuad::decal(
                Vec3::new(0.5, 0.02, 0.0),
                Vec3::Y,
                Vec2::splat(0.6),
                0.2,
                Vec4::new(0.4, 1.8, 2.2, 0.9),
                true,
            )),
            VfxQuadGpu::from_quad(&VfxQuad::billboard(
                Vec3::new(-0.4, 0.8, 0.0),
                Vec2::splat(0.5),
                0.4,
                Vec4::new(0.35, 0.38, 0.42, 0.6),
                false,
            )),
            VfxQuadGpu::from_quad(&VfxQuad::billboard(
                Vec3::new(0.4, 0.8, 0.0),
                Vec2::splat(0.35),
                0.0,
                Vec4::new(2.5, 1.6, 0.5, 0.95),
                true,
            )),
        ];
        let vfx_quad_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("test_vfx_quads"),
            contents: bytemuck::cast_slice(&quads),
            usage: wgpu::BufferUsages::VERTEX,
        });
        let vfx_ranges = VfxPassRanges {
            decal_alpha: (0, 1),
            decal_additive: (1, 2),
            billboard_alpha: (2, 3),
            billboard_additive: (3, 4),
            beam_count: 1,
        };

        let output_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("test_frame_output"),
            size: wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: surface_format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        let output_view = output_tex.create_view(&wgpu::TextureViewDescriptor::default());

        let mut ui_renderer = UiRenderer::new(
            &device,
            &layouts.ui_bgl,
            atlas.font().clone(),
            surface_format,
            (width, height),
        );
        let mut ui_list = UiDrawList::new();
        ui_list.rect(Vec2::new(4.0, 4.0), Vec2::new(40.0, 20.0), Vec4::ONE);
        ui_list.text(Vec2::new(6.0, 6.0), 12.0, Vec4::ONE, "HUD");
        ui_renderer.prepare(
            &device,
            &queue,
            &layouts.ui_bgl,
            &ui_list,
            (width, height),
            surface_format,
            1.25,
        );

        let guard = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("test_vfx_frame_encoder"),
        });

        let shadow_draws = run_shadow_pass(
            &mut encoder,
            &ShadowPassInputs {
                shadow: &shadow,
                pipelines: &pipelines,
                dir_shadow_active: true,
                active_point_shadows: 0,
                active_spot_shadows: 1,
                static_draws: &static_draws,
                static_shadow_indices: &[0],
                prop_draws: &[],
                prop_instance_buffer: &prop_instance_buffer,
                prop_shadow_batches: &[],
                skinned_batches: &[],
                skinned_instance_bg: &skinned_instance_bg,
                skinned_shadow_groups: &[],
            },
        );
        assert_eq!(shadow_draws, 2);

        let scene_draws = run_scene_pass(
            &mut encoder,
            &ScenePassInputs {
                targets: &targets,
                pipelines: &pipelines,
                scene_bind_group: &scene_bind_group,
                clear_color: Vec3::new(0.02, 0.025, 0.03),
                draw_sky: true,
                static_draws: &static_draws,
                static_draw_buffer: &static_draw_buffer,
                static_scene_indices: &[(0, 0)],
                prop_draws: &[],
                prop_instance_buffer: &prop_instance_buffer,
                prop_scene_batches: &[],
                skinned_batches: &[],
                skinned_instance_bg: &skinned_instance_bg,
                skinned_scene_groups: &[],
            },
        );
        assert_eq!(scene_draws, 2); // 1 static mesh + 1 procedural overcast sky pass

        let vfx_draws = run_vfx_pass(
            &mut encoder,
            &VfxPassInputs {
                targets: &targets,
                pipelines: &pipelines,
                vfx_bind_group: &vfx_bind_group,
                vfx_beam_buffer: &vfx_beam_buffer,
                vfx_quad_buffer: &vfx_quad_buffer,
                vfx_ranges,
            },
        );
        assert_eq!(vfx_draws, 5);

        // Validate both the bypassed default 3D post path and the optional ASCII visor path at 1.0 scale.
        let direct_post_draws =
            run_post_passes(&mut encoder, &targets, &pipelines, &output_view, false, None);
        assert_eq!(direct_post_draws, 8);
        let ascii_post_draws =
            run_post_passes(&mut encoder, &targets, &pipelines, &output_view, true, None);
        assert_eq!(ascii_post_draws, 9);
        let ui_draws = run_ui_pass(&mut encoder, &output_view, (width, height), &pipelines.ui, &ui_renderer);
        assert!(ui_draws >= 1);

        // Dynamically switch internal resolution & validate both SharpNearest and Nearest blit passes + native UI.
        for (scale, filter) in [
            (0.70_f32, UpscaleFilter::SharpNearest),
            (0.50_f32, UpscaleFilter::Nearest),
            (1.0_f32, UpscaleFilter::SharpNearest),
        ] {
            let (rw, rh) = scaled_target_dims(width, height, scale);
            targets = FrameTargets::new(
                &device,
                &layouts,
                rw,
                rh,
                &TargetBuffers {
                    atlas_view: &atlas.view,
                    cell_dims: (atlas.params.cell_w, atlas.params.cell_h),
                    cached_atlas_views: atlas.cached_views(),
                    ascii_params_buffer: &ascii_params_buffer,
                    post_uniform_buffer: &post_uniform_buffer,
                    linear_sampler: &linear_sampler,
                    nearest_sampler: &nearest_sampler,
                    output_format: surface_format,
                },
            );
            assert_eq!((targets.width, targets.height), (rw, rh));
            let s_draws = run_scene_pass(
                &mut encoder,
                &ScenePassInputs {
                    targets: &targets,
                    pipelines: &pipelines,
                    scene_bind_group: &scene_bind_group,
                    clear_color: Vec3::new(0.03, 0.036, 0.031),
                    draw_sky: true,
                    static_draws: &static_draws,
                    static_draw_buffer: &static_draw_buffer,
                    static_scene_indices: &[(0, 0)],
                    prop_draws: &[],
                    prop_instance_buffer: &prop_instance_buffer,
                    prop_scene_batches: &[],
                    skinned_batches: &[],
                    skinned_instance_bg: &skinned_instance_bg,
                    skinned_scene_groups: &[],
                },
            );
            assert_eq!(s_draws, 2);
            let upscale = if rw != width || rh != height {
                Some(filter)
            } else {
                None
            };
            let p_draws =
                run_post_passes(&mut encoder, &targets, &pipelines, &output_view, false, upscale);
            assert_eq!(p_draws, if upscale.is_some() { 9 } else { 8 });
            let u_draws =
                run_ui_pass(&mut encoder, &output_view, (width, height), &pipelines.ui, &ui_renderer);
            assert!(u_draws >= 1);
        }

        queue.submit(std::iter::once(encoder.finish()));
        let _ = device.poll(wgpu::PollType::wait_indefinitely());

        if let Some(err) = pollster::block_on(guard.pop()) {
            panic!("wgpu validation error while encoding VFX/render_scale frame: {err}");
        }
    }

    #[test]
    fn orthographic_rh_zo_maps_depth_to_zero_one() {
        let proj = orthographic_rh_zo(-10.0, 10.0, -10.0, 10.0, 1.0, 51.0);
        let near_ndc = proj.project_point3(Vec3::new(0.0, 0.0, -1.0));
        let far_ndc = proj.project_point3(Vec3::new(0.0, 0.0, -51.0));
        let corner_ndc = proj.project_point3(Vec3::new(10.0, -10.0, -26.0));
        assert!(near_ndc.z.abs() < 1e-5, "near_ndc.z={}", near_ndc.z);
        assert!((far_ndc.z - 1.0).abs() < 1e-5, "far_ndc.z={}", far_ndc.z);
        assert!((corner_ndc.x - 1.0).abs() < 1e-5);
        assert!((corner_ndc.y + 1.0).abs() < 1e-5);
        assert!((corner_ndc.z - 0.5).abs() < 1e-5);
    }

    #[test]
    fn camera_override_roll_banks_up_and_right_axes() {
        let mut frame = FrameParams::new(
            crate::camera::OrbitCamera::new(Vec3::ZERO),
            Vec3::ZERO,
            Vec2::ZERO,
            0.0,
        );
        frame.camera_override = Some(
            CameraOverride::new(Vec3::new(0.0, 1.5, 3.0), Vec3::new(0.0, 1.5, 0.0), 60.0)
                .with_roll(0.25),
        );
        let cam = resolve_camera(&frame, 16.0 / 9.0);
        // Looking along -Z with positive roll banks camera top toward +X (right) and right axis slightly down (-Y).
        assert!(cam.cam_up.x > 0.20, "expected rolled up.x > 0.20, got {:?}", cam.cam_up);
        assert!(cam.cam_right.y < -0.20, "expected rolled right.y < -0.20, got {:?}", cam.cam_right);
        assert!((cam.cam_up.dot(cam.cam_right)).abs() < 1e-4);
    }
}
