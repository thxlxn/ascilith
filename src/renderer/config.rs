use crate::atlas::{DEFAULT_CELL_BG_FILL, DEFAULT_GLYPH_CONTRAST};
use crate::camera::OrbitCamera;
use bytemuck::{Pod, Zeroable};
use glam::{Mat4, Vec2, Vec3};

/// Maximum number of fog-suppressing interior AABB volumes.
pub const MAX_INTERIOR_VOLUMES: usize = 64;
/// Maximum number of independent cutaway opacity groups (`0` is always opaque).
pub const MAX_CUTAWAY_GROUPS: usize = 32;

/// Camera-to-target capsule cutaway configuration for seeing through occluding foreground geometry.
#[derive(Copy, Clone, Debug)]
pub struct CutawayConfig {
    /// Whether ray-capsule cutaway dithering is active.
    pub enabled: bool,
    /// World-space target point (usually actor chest height) kept clear.
    pub target_pos: Vec3,
    /// Capsule radius in world units around the camera-to-target ray.
    pub capsule_radius: f32,
    /// Minimum dithered opacity in `[0.0, 1.0]` inside the capsule core.
    pub min_opacity: f32,
}

impl Default for CutawayConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            target_pos: Vec3::ZERO,
            capsule_radius: 1.35,
            min_opacity: 0.14,
        }
    }
}

pub(crate) fn pack_cutaway_flags(cutaway_group: u16, allow_ray_cutaway: bool) -> u32 {
    (cutaway_group as u32) | (u32::from(allow_ray_cutaway) << 16)
}

/// World-space AABB where volumetric fog is smoothly suppressed (e.g. sheltered interiors).
#[derive(Copy, Clone, Debug)]
pub struct InteriorVolume {
    /// Minimum world-space corner.
    pub min: Vec3,
    /// Maximum world-space corner.
    pub max: Vec3,
    /// Smooth fade transition margin outside the volume bounds.
    pub fade_margin: f32,
}

impl InteriorVolume {
    /// Creates an interior fog-suppression volume clamped to valid min/max corners.
    pub fn new(min: Vec3, max: Vec3, fade_margin: f32) -> Self {
        Self {
            min: min.min(max),
            max: min.max(max),
            fade_margin: fade_margin.max(0.02),
        }
    }

    pub(crate) fn to_gpu(self) -> InteriorVolumeGpu {
        let lo = self.min.min(self.max);
        let hi = self.min.max(self.max);
        InteriorVolumeGpu {
            bmin: [lo.x, lo.y, lo.z, self.fade_margin.max(0.02)],
            bmax: [hi.x, hi.y, hi.z, 0.0],
        }
    }
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
pub(crate) struct InteriorVolumeGpu {
    pub bmin: [f32; 4], // xyz = min, w = fade_margin
    pub bmax: [f32; 4], // xyz = max, w = reserved
}

/// Explicit camera pose overriding [`FrameParams::camera`] for cutscenes or fixed angles.
#[derive(Copy, Clone, Debug)]
pub struct CameraOverride {
    /// World-space eye position.
    pub eye: Vec3,
    /// World-space look-at target.
    pub target: Vec3,
    /// Vertical field of view in degrees.
    pub fov_deg: f32,
}

/// Atmosphere, fog, ambient lighting, and line-of-sight settings for a rendered frame.
#[derive(Copy, Clone, Debug)]
pub struct EnvironmentConfig {
    /// Linear clear color behind scene geometry.
    pub clear_color: Vec3,
    /// Base neutral fog color.
    pub fog_base_color: Vec3,
    /// Subtle rim sheen color along fog transitions.
    pub fog_rim_color: Vec3,
    /// Distance around the player/wake where fog begins ramping in.
    pub fog_near: f32,
    /// Distance around the player/wake where fog reaches full density.
    pub fog_far: f32,
    /// World Y height where vertical fog thinning begins.
    pub fog_height_start: f32,
    /// World Y height where vertical fog thinning reaches maximum fade.
    pub fog_height_end: f32,
    /// Fraction of fog removed above [`Self::fog_height_end`].
    pub fog_height_fade: f32,
    /// Lower-hemisphere ambient fill color.
    pub ambient_ground: Vec3,
    /// Upper-hemisphere ambient fill color.
    pub ambient_sky: Vec3,
    /// Directional fill light vector.
    pub key_dir: Vec3,
    /// Directional fill light linear color.
    pub key_color: Vec3,
    /// Fresnel silhouette rim light linear color.
    pub rim_color: Vec3,
    /// Enables the 2D line-of-sight occlusion mask.
    pub los_enabled: bool,
}

impl Default for EnvironmentConfig {
    fn default() -> Self {
        Self {
            clear_color: Vec3::new(0.003, 0.0035, 0.0045),
            fog_base_color: Vec3::new(0.0046, 0.0052, 0.0068),
            fog_rim_color: Vec3::new(0.032, 0.036, 0.045),
            fog_near: 4.4,
            fog_far: 11.2,
            fog_height_start: 2.5,
            fog_height_end: 14.0,
            fog_height_fade: 0.28,
            ambient_ground: Vec3::new(0.012, 0.014, 0.018),
            ambient_sky: Vec3::new(0.048, 0.054, 0.066),
            key_dir: Vec3::new(-0.45, 0.80, 0.38),
            key_color: Vec3::new(0.062, 0.068, 0.080),
            rim_color: Vec3::new(0.085, 0.105, 0.125),
            los_enabled: false,
        }
    }
}

/// Bloom, exposure, vignette, and color-grading settings for the composite pass.
#[derive(Copy, Clone, Debug)]
pub struct PostFxConfig {
    /// Final exposure multiplier before ACES tone mapping.
    pub exposure: f32,
    /// Soft bloom extraction luminance threshold.
    pub bloom_threshold: f32,
    /// Soft bloom extraction knee width.
    pub bloom_knee: f32,
    /// Additive bloom contribution multiplier.
    pub bloom_gain: f32,
    /// Radial corner vignette darkening strength.
    pub vignette_strength: f32,
    /// Post-tonemap saturation multiplier.
    pub saturation: f32,
    /// Subtle RGB multiplier applied to low-luminance shadows when fog is enabled.
    pub cool_shadow_tint: Vec3,
    /// Luminance-ramped tinted cell background fill strength in Hybrid ASCII mode (`0.0` = black cutouts).
    pub cell_bg_fill: f32,
    /// Foreground glyph luminance multiplier in Hybrid ASCII mode.
    pub glyph_contrast: f32,
}

impl Default for PostFxConfig {
    fn default() -> Self {
        Self {
            exposure: 0.94,
            bloom_threshold: 0.52,
            bloom_knee: 0.35,
            bloom_gain: 0.62,
            vignette_strength: 0.34,
            saturation: 1.05,
            cool_shadow_tint: Vec3::new(0.96, 0.98, 1.03),
            cell_bg_fill: DEFAULT_CELL_BG_FILL,
            glyph_contrast: DEFAULT_GLYPH_CONTRAST,
        }
    }
}

/// Transient screen/glyph status effect intensities (e.g. damage, EMP, or low-oxygen distortion).
#[derive(Copy, Clone, Debug, Default)]
pub struct StatusFxConfig {
    /// Animated glyph selection/horizontal row jitter strength.
    pub glyph_jitter: f32,
    /// Contrast boost applied in both ASCII and composite passes.
    pub contrast_spike: f32,
    /// Radial tunnel-vision darkening factor in `[0.0, 1.0]`.
    pub tunnel_vision: f32,
    /// Soft blur blend factor in `[0.0, 1.0]`.
    pub blur_strength: f32,
}

/// Lightweight per-frame rendering counters returned by [`super::Renderer::last_frame_stats`].
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct FrameStats {
    /// Prop instances surviving frustum culling this frame.
    pub visible_prop_instances: u32,
    /// Skinned character instances surviving frustum culling this frame.
    pub visible_skinned_instances: u32,
    /// Pre-ASCII VFX beams drawn this frame.
    pub visible_vfx_beams: u32,
    /// Pre-ASCII VFX billboards/decals drawn this frame.
    pub visible_vfx_quads: u32,
    /// Total draw calls across shadow, scene, post, and UI passes.
    pub draw_calls: u32,
    /// Draw calls recorded in the shadow pass.
    pub shadow_draw_calls: u32,
    /// Draw calls recorded in the post-ASCII 2D UI pass.
    pub ui_draw_calls: u32,
    /// Active lights uploaded to the GPU buffer.
    pub active_lights: u32,
    /// Lights assigned dynamic shadow slots this frame.
    pub active_shadow_lights: u32,
}

/// Per-frame parameters passed to [`super::Renderer::render`] and [`super::Renderer::render_with_ui`].
pub struct FrameParams {
    /// Primary orbital camera.
    pub camera: OrbitCamera,
    /// Optional explicit camera override.
    pub camera_override: Option<CameraOverride>,
    /// World-space position of the player/focus entity (anchors radial fog clearing).
    pub player_pos: Vec3,
    /// Lagging XZ trail point carving a movement wake through the fog.
    pub fog_wake_xz: Vec2,
    /// Total elapsed runtime in seconds.
    pub elapsed: f32,
    /// Environment, fog, ambient, and LoS settings.
    pub environment: EnvironmentConfig,
    /// Post-processing and bloom settings.
    pub post_fx: PostFxConfig,
    /// Optional status-effect distortion settings.
    pub status_fx: StatusFxConfig,
    /// Ray-capsule cutaway configuration.
    pub cutaway: CutawayConfig,
    /// Per-group cutaway opacities indexed by group ID (`0` is locked to `1.0`).
    pub group_opacity: [f32; MAX_CUTAWAY_GROUPS],
}

impl FrameParams {
    /// Constructs default frame parameters centered on `player_pos`.
    pub fn new(camera: OrbitCamera, player_pos: Vec3, fog_wake_xz: Vec2, elapsed: f32) -> Self {
        Self {
            camera,
            camera_override: None,
            player_pos,
            fog_wake_xz,
            elapsed,
            environment: EnvironmentConfig::default(),
            post_fx: PostFxConfig::default(),
            status_fx: StatusFxConfig::default(),
            cutaway: CutawayConfig {
                target_pos: player_pos + Vec3::new(0.0, 1.0, 0.0),
                ..CutawayConfig::default()
            },
            group_opacity: [1.0; MAX_CUTAWAY_GROUPS],
        }
    }

    /// Sets the target opacity for cutaway `group` (groups `0` and `>= MAX_CUTAWAY_GROUPS` are ignored).
    pub fn set_cutaway_group_opacity(&mut self, group: u16, opacity: f32) {
        let idx = group as usize;
        if idx > 0 && idx < MAX_CUTAWAY_GROUPS {
            self.group_opacity[idx] = opacity.clamp(0.0, 1.0);
        }
    }

    /// Returns the clamped opacity for cutaway `group` (`1.0` for group `0` or out-of-range IDs).
    pub fn cutaway_group_opacity(&self, group: u16) -> f32 {
        let idx = group as usize;
        if idx == 0 || idx >= MAX_CUTAWAY_GROUPS {
            1.0
        } else {
            self.group_opacity[idx].clamp(0.0, 1.0)
        }
    }
}

#[derive(Copy, Clone, Debug)]
pub(crate) struct LosUniformState {
    pub origin_range: [f32; 4], // xyz = origin, w = max_range
    pub aim_cone: [f32; 4],     // xy = aim_dir_xz, z = cone_inner_cos, w = cone_outer_cos
    pub params: [f32; 4],       // x = peripheral_radius, yzw = 0.0
}

impl Default for LosUniformState {
    fn default() -> Self {
        Self {
            origin_range: [0.0, 0.0, 0.0, 1000.0],
            aim_cone: [0.0, -1.0, -1.0, -1.0],
            params: [4.0, 0.0, 0.0, 0.0],
        }
    }
}

pub(crate) struct SceneFrameData {
    pub view_proj: Mat4,
    pub spot_shadow_vp: [[[f32; 4]; 4]; 2],
    pub eye: Vec3,
    pub fog_enabled: f32,
    pub los_enabled: f32,
    pub shadow_near: f32,
    pub shadow_far: f32,
    pub counts: [u32; 4], // x = light_count, y = shadow_box_count, z = interior_volume_count, w = 0
    pub los: LosUniformState,
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
pub(crate) struct SceneUniforms {
    pub view_proj: [[f32; 4]; 4],            // offset 0
    pub spot_shadow_vp: [[[f32; 4]; 4]; 2],  // offset 64
    pub cam_pos: [f32; 4],                   // offset 192: xyz = camera eye, w = elapsed time
    pub fog_motion: [f32; 4],                // offset 208: xy = lagging wake (xz), zw = player pos (xz)
    pub env_params: [f32; 4],                // offset 224: x = fog_enabled, y = los_enabled, z = shadow_near, w = shadow_far
    pub counts: [u32; 4],                    // offset 240: x = light_count, y = shadow_box_count, z = interior_volume_count, w = 0
    pub fog_base_near: [f32; 4],             // offset 256: rgb = fog_base_color, w = fog_near
    pub fog_rim_far: [f32; 4],               // offset 272: rgb = fog_rim_color, w = fog_far
    pub fog_height: [f32; 4],                // offset 288: x = start_y, y = end_y, z = top_density (1.0 - fade)
    pub ambient_ground: [f32; 4],            // offset 304: rgb = hemisphere ground ambient
    pub ambient_sky: [f32; 4],               // offset 320: rgb = hemisphere sky ambient
    pub key_dir: [f32; 4],                   // offset 336: xyz = normalized directional key fill dir
    pub key_color: [f32; 4],                 // offset 352: rgb = directional key fill color
    pub rim_color: [f32; 4],                 // offset 368: rgb = fresnel rim color
    pub los_origin_range: [f32; 4],          // offset 384: xyz = origin, w = max_range
    pub los_aim_cone: [f32; 4],              // offset 400: xy = aim_dir_xz, z = cone_inner_cos, w = cone_outer_cos
    pub los_params: [f32; 4],                // offset 416: x = peripheral_radius, yzw = 0.0
    pub cutaway_target: [f32; 4],            // offset 432: xyz = target_pos, w = capsule_radius
    pub cutaway_params: [f32; 4],            // offset 448: x = enabled (0/1), y = min_opacity, zw = 0.0
    pub group_opacity: [[f32; 4]; 8],        // offset 464: 32 cutaway group opacity weights packed into 8 vec4s
}

impl SceneUniforms {
    pub fn initial(shadow_near: f32, shadow_far: f32) -> Self {
        let env = EnvironmentConfig::default();
        let data = SceneFrameData {
            view_proj: Mat4::IDENTITY,
            spot_shadow_vp: [Mat4::IDENTITY.to_cols_array_2d(); 2],
            eye: Vec3::new(0.0, 9.6, 9.4),
            fog_enabled: 1.0,
            los_enabled: 0.0,
            shadow_near,
            shadow_far,
            counts: [0, 0, 0, 0],
            los: LosUniformState::default(),
        };
        let params = FrameParams::new(
            OrbitCamera::new(Vec3::ZERO),
            Vec3::new(0.0, 0.0, 2.2),
            Vec2::new(0.0, 2.2),
            0.0,
        );
        Self::from_parts(&params, &env, &data)
    }

    pub fn from_frame(frame: &FrameParams, data: &SceneFrameData) -> Self {
        Self::from_parts(frame, &frame.environment, data)
    }

    fn from_parts(frame: &FrameParams, env: &EnvironmentConfig, data: &SceneFrameData) -> Self {
        let key_dir = env.key_dir.try_normalize().unwrap_or(Vec3::Y);
        let top_density = (1.0 - env.fog_height_fade).clamp(0.0, 1.0);
        let mut group_opacity = [[1.0; 4]; 8];
        for (chunk_idx, dst) in group_opacity.iter_mut().enumerate() {
            for (lane, slot) in dst.iter_mut().enumerate() {
                let g = chunk_idx * 4 + lane;
                *slot = if g == 0 {
                    1.0
                } else {
                    frame.group_opacity[g].clamp(0.0, 1.0)
                };
            }
        }
        Self {
            view_proj: data.view_proj.to_cols_array_2d(),
            spot_shadow_vp: data.spot_shadow_vp,
            cam_pos: [data.eye.x, data.eye.y, data.eye.z, frame.elapsed],
            fog_motion: [
                frame.fog_wake_xz.x,
                frame.fog_wake_xz.y,
                frame.player_pos.x,
                frame.player_pos.z,
            ],
            env_params: [
                data.fog_enabled,
                data.los_enabled,
                data.shadow_near,
                data.shadow_far,
            ],
            counts: data.counts,
            fog_base_near: [
                env.fog_base_color.x,
                env.fog_base_color.y,
                env.fog_base_color.z,
                env.fog_near,
            ],
            fog_rim_far: [
                env.fog_rim_color.x,
                env.fog_rim_color.y,
                env.fog_rim_color.z,
                env.fog_far,
            ],
            fog_height: [env.fog_height_start, env.fog_height_end, top_density, 0.0],
            ambient_ground: [env.ambient_ground.x, env.ambient_ground.y, env.ambient_ground.z, 0.0],
            ambient_sky: [env.ambient_sky.x, env.ambient_sky.y, env.ambient_sky.z, 0.0],
            key_dir: [key_dir.x, key_dir.y, key_dir.z, 0.0],
            key_color: [env.key_color.x, env.key_color.y, env.key_color.z, 0.0],
            rim_color: [env.rim_color.x, env.rim_color.y, env.rim_color.z, 0.0],
            los_origin_range: data.los.origin_range,
            los_aim_cone: data.los.aim_cone,
            los_params: data.los.params,
            cutaway_target: [
                frame.cutaway.target_pos.x,
                frame.cutaway.target_pos.y,
                frame.cutaway.target_pos.z,
                frame.cutaway.capsule_radius.max(0.0),
            ],
            cutaway_params: [
                if frame.cutaway.enabled { 1.0 } else { 0.0 },
                frame.cutaway.min_opacity.clamp(0.0, 1.0),
                0.0,
                0.0,
            ],
            group_opacity,
        }
    }
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
pub(crate) struct PostUniforms {
    pub bloom_exposure: [f32; 4], // x = threshold, y = knee, z = bloom_gain, w = exposure
    pub grade_params: [f32; 4],   // x = vignette_strength, y = saturation
    pub shadow_tint: [f32; 4],    // rgb = cool_shadow_tint
    pub status: [f32; 4],         // x = contrast_spike, y = tunnel_vision, z = blur_strength
    pub mode_flags: [u32; 4],     // x = mode, y = flags
}

impl PostUniforms {
    pub fn from_frame(post: &PostFxConfig, status: &StatusFxConfig, mode: u32, flags: u32) -> Self {
        Self {
            bloom_exposure: [
                post.bloom_threshold,
                post.bloom_knee,
                post.bloom_gain,
                post.exposure,
            ],
            grade_params: [post.vignette_strength, post.saturation, 0.0, 0.0],
            shadow_tint: [
                post.cool_shadow_tint.x,
                post.cool_shadow_tint.y,
                post.cool_shadow_tint.z,
                0.0,
            ],
            status: [
                status.contrast_spike,
                status.tunnel_vision,
                status.blur_strength,
                0.0,
            ],
            mode_flags: [mode, flags, 0, 0],
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::atlas::AsciiParams;

    #[test]
    fn uniform_sizes_are_16_byte_aligned() {
        assert_eq!(size_of::<SceneUniforms>(), 592);
        assert_eq!(size_of::<SceneUniforms>() % 16, 0);
        assert_eq!(size_of::<InteriorVolumeGpu>(), 32);
        assert_eq!(size_of::<InteriorVolumeGpu>() % 16, 0);
        assert_eq!(size_of::<PostUniforms>(), 80);
        assert_eq!(size_of::<PostUniforms>() % 16, 0);
        assert_eq!(size_of::<AsciiParams>(), 48);
        assert_eq!(size_of::<AsciiParams>() % 16, 0);
    }

    #[test]
    fn cutaway_group_zero_is_always_opaque() {
        let mut frame = FrameParams::new(
            OrbitCamera::new(Vec3::ZERO),
            Vec3::ZERO,
            Vec2::ZERO,
            0.0,
        );
        frame.group_opacity[0] = 0.0;
        frame.set_cutaway_group_opacity(0, 0.0);
        frame.set_cutaway_group_opacity(5, 0.35);
        assert_eq!(frame.cutaway_group_opacity(0), 1.0);
        assert_eq!(frame.cutaway_group_opacity(5), 0.35);
        assert_eq!(frame.cutaway_group_opacity(99), 1.0);

        let uni = SceneUniforms::from_frame(
            &frame,
            &SceneFrameData {
                view_proj: Mat4::IDENTITY,
                spot_shadow_vp: [Mat4::IDENTITY.to_cols_array_2d(); 2],
                eye: Vec3::Z,
                fog_enabled: 1.0,
                los_enabled: 0.0,
                shadow_near: 0.1,
                shadow_far: 24.0,
                counts: [0; 4],
                los: LosUniformState::default(),
            },
        );
        assert_eq!(uni.group_opacity[0][0], 1.0);
        assert_eq!(uni.group_opacity[1][1], 0.35);
    }

    #[test]
    fn status_fx_defaults_to_zero() {
        let s = StatusFxConfig::default();
        assert_eq!(s.glyph_jitter, 0.0);
        assert_eq!(s.contrast_spike, 0.0);
        assert_eq!(s.tunnel_vision, 0.0);
        assert_eq!(s.blur_strength, 0.0);
    }

    #[test]
    fn post_fx_hybrid_ascii_comfort_defaults() {
        let p = PostFxConfig::default();
        assert_eq!(p.cell_bg_fill, 0.62);
        assert_eq!(p.glyph_contrast, 1.15);
    }
}
