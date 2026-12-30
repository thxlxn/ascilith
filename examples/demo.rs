//! Standalone Ascilith engine demo using only procedural geometry and embedded defaults.
//!
//! Run with:
//! ```text
//! cargo run --example demo --release
//! ```

use ascilith::camera::OrbitCamera;
use ascilith::glam::{Mat4, Quat, Vec2, Vec3, Vec4};
use ascilith::light::PointLight;
use ascilith::mesh::{ShadowBox, StaticMesh, StaticMeshData, StaticMeshDraw};
use ascilith::preview::{PreviewCamera, PreviewSubject};
use ascilith::prop::{PropMaterialDesc, PropMeshData, PropModel};
use ascilith::renderer::{CutawayConfig, FrameParams, InteriorVolume, Renderer};
use ascilith::ui::{UiDrawList, UiRect, UiTextureId, UiTheme};
use ascilith::vfx::{VfxBeam, VfxDrawList, VfxQuad};
use ascilith::visibility::{OccluderSegment, VisibilityField, VisibilityParams};
use ascilith::{EngineContext, GameApp, KeyCode, MouseButton};
use std::path::Path;

const BRIDGE_CUTAWAY_GROUP: u16 = 1;
const MEZZ_Y: f32 = 2.6;
const RAMP_X0: f32 = -6.0;
const RAMP_X1: f32 = -3.4;
const RAMP_Z0: f32 = 1.5;
const RAMP_Z1: f32 = -4.5;
const PREVIEW_W: u32 = 220;
const PREVIEW_H: u32 = 156;
const SPARK_COUNT: usize = 24;

#[derive(Copy, Clone)]
struct Spark {
    pos: Vec3,
    vel: Vec3,
    life: f32,
    max_life: f32,
}

impl Spark {
    fn respawn(idx: usize, seed: f32) -> Self {
        let base = Vec3::new(3.6, 1.35, -1.8);
        let a = seed * 3.17 + idx as f32 * 2.399_963;
        let speed = 1.2 + ((a * 7.13).sin() * 0.5 + 0.5) * 2.6;
        let up = 1.4 + ((a * 4.91).cos() * 0.5 + 0.5) * 2.4;
        Self {
            pos: base,
            vel: Vec3::new(a.cos() * speed, up, a.sin() * speed),
            life: (idx as f32 / SPARK_COUNT as f32) * 0.85,
            max_life: 0.65 + ((a * 2.71).sin() * 0.5 + 0.5) * 0.55,
        }
    }
}

struct DemoRoom {
    floor_mesh: StaticMesh,
    structure_mesh: StaticMesh,
    bridge_mesh: StaticMesh,
    ao_boxes: Vec<ShadowBox>,
    interiors: Vec<InteriorVolume>,
    occluders: Vec<OccluderSegment>,
    static_lights: Vec<PointLight>,
}

fn build_demo_room(renderer: &Renderer) -> DemoRoom {
    let mut floor = StaticMeshData::default();
    floor.push_box([-14.0, -0.5, -14.0], [14.0, 0.0, 14.0], [0.22, 0.24, 0.27], 0.0);

    let mut structure = StaticMeshData::default();
    let mut ao_boxes = Vec::new();
    let mut occluders = Vec::new();

    let mut add_solid = |min: [f32; 3], max: [f32; 3], color: [f32; 3], mat_id: f32, occ: bool| {
        structure.push_box(min, max, color, mat_id);
        ao_boxes.push(ShadowBox::from_aabb(min, max));
        if occ {
            occluders.extend_from_slice(&OccluderSegment::from_aabb_xz(
                Vec3::from_array(min),
                Vec3::from_array(max),
            ));
        }
    };

    // Perimeter brutalist walls
    add_solid([-13.5, 0.0, -13.5], [13.5, 4.2, -12.8], [0.24, 0.25, 0.28], 1.0, true);
    add_solid([-13.5, 0.0, 12.8], [13.5, 1.8, 13.5], [0.20, 0.21, 0.24], 1.0, true);
    add_solid([-13.5, 0.0, -13.5], [-12.8, 4.2, 13.5], [0.22, 0.23, 0.26], 1.0, true);
    add_solid([12.8, 0.0, -13.5], [13.5, 4.2, 13.5], [0.22, 0.23, 0.26], 1.0, true);

    // Support pillars casting dramatic shadows & LoS occlusion
    for (px, pz) in [(-8.0, -5.0), (1.0, -5.0), (-2.2, 4.2), (6.5, 3.2)] {
        add_solid(
            [px - 0.45, 0.0, pz - 0.45],
            [px + 0.45, 4.4, pz + 0.45],
            [0.28, 0.29, 0.32],
            1.0,
            true,
        );
    }

    // Sheltered interior alcove (fog suppressed inside InteriorVolume)
    add_solid([5.2, 0.0, -9.8], [11.2, 3.8, -9.2], [0.22, 0.24, 0.27], 1.0, true);
    add_solid([10.6, 0.0, -9.8], [11.2, 3.8, -3.5], [0.22, 0.24, 0.27], 1.0, true);
    add_solid([5.2, 0.0, -9.8], [5.8, 3.8, -6.2], [0.22, 0.24, 0.27], 1.0, true);

    // Sparking power conduit pedestal
    add_solid([3.2, 0.0, -2.2], [4.0, 1.35, -1.4], [0.20, 0.22, 0.25], 2.0, false);

    // Mezzanine deck (y = 2.6) + access ramp along Z + rails + alcove roof
    structure.push_box([-8.5, MEZZ_Y - 0.35, -10.5], [1.5, MEZZ_Y, -4.5], [0.26, 0.28, 0.31], 2.0);
    structure.push_ramp_z(
        RAMP_X0,
        RAMP_X1,
        RAMP_Z0,
        RAMP_Z1,
        0.0,
        MEZZ_Y,
        0.0,
        [0.24, 0.27, 0.30],
        2.0,
    );
    structure.push_box([-8.5, MEZZ_Y, -10.5], [1.5, MEZZ_Y + 0.85, -10.2], [0.30, 0.32, 0.35], 2.0);
    structure.push_box([1.2, MEZZ_Y, -10.5], [1.5, MEZZ_Y + 0.85, -4.5], [0.30, 0.32, 0.35], 2.0);
    structure.push_box([5.2, 3.5, -9.8], [11.2, 3.9, -3.5], [0.19, 0.21, 0.24], 2.0);

    // Glowing architectural strips (mat_id = 3.0)
    structure.push_box([-12.6, 2.2, -12.75], [-6.5, 2.38, -12.62], [0.15, 0.92, 0.98], 3.0);
    structure.push_box([2.2, 2.2, -12.75], [8.5, 2.38, -12.62], [1.0, 0.58, 0.16], 3.0);
    structure.push_box([5.85, 2.9, -9.1], [10.55, 3.05, -8.95], [0.18, 0.95, 0.92], 3.0);
    structure.push_box([3.32, 1.05, -1.39], [3.88, 1.18, -1.36], [0.22, 0.96, 1.0], 3.0);

    // Overhead cutaway bridge (group 1)
    let mut bridge = StaticMeshData::default();
    bridge.push_box([-7.5, 3.2, 1.8], [7.5, 3.65, 5.2], [0.22, 0.24, 0.28], 2.0);
    bridge.push_box([-7.5, 3.65, 1.8], [7.5, 4.15, 2.05], [0.26, 0.28, 0.32], 2.0);
    bridge.push_box([-7.5, 3.65, 4.95], [7.5, 4.15, 5.2], [0.26, 0.28, 0.32], 2.0);

    let interiors = vec![InteriorVolume::new(
        Vec3::new(5.6, 0.0, -9.3),
        Vec3::new(10.8, 3.6, -3.5),
        1.1,
    )];

    let static_lights = vec![
        // Warm sodium-amber mezzanine beacon (shadow-casting)
        PointLight::new(Vec3::new(-4.8, 4.9, -7.6), Vec3::new(3.4, 2.0, 0.85), 9.5)
            .with_shadows(true)
            .with_fog_pocket(5.2, 0.85),
        // Cold cyan interior alcove strip light (shadow-casting)
        PointLight::new(Vec3::new(8.2, 2.75, -6.5), Vec3::new(0.65, 3.1, 3.6), 7.8)
            .with_shadows(true)
            .with_fog_pocket(4.8, 0.92),
        // Warm rim lamp near foreground bridge
        PointLight::new(Vec3::new(-5.8, 2.6, 6.4), Vec3::new(2.8, 1.55, 0.6), 7.0)
            .with_fog_pocket(4.2, 0.72),
    ];

    DemoRoom {
        floor_mesh: renderer.upload_static_mesh("demo_floor", &floor),
        structure_mesh: renderer.upload_static_mesh("demo_structure", &structure),
        bridge_mesh: renderer.upload_static_mesh("demo_bridge", &bridge),
        ao_boxes,
        interiors,
        occluders,
        static_lights,
    }
}

fn build_agent_prop(renderer: &Renderer) -> PropModel {
    let mut data = PropMeshData::new();
    // Chassis + armored shoulders + visor bar
    data.push_box([-0.36, 0.0, -0.26], [0.36, 0.92, 0.26]);
    data.push_box([-0.48, 0.72, -0.22], [0.48, 1.18, 0.22]);
    data.push_box([-0.26, 1.18, -0.22], [0.26, 1.62, 0.22]);
    data.push_box([-0.18, 1.38, 0.20], [0.18, 1.48, 0.29]);
    let mat = PropMaterialDesc::new([0.70, 0.78, 0.84, 1.0])
        .with_emissive([0.12, 0.55, 0.62])
        .with_surface(0.45, 0.55);
    renderer
        .upload_prop_mesh("demo_agent", &data, mat)
        .expect("procedural agent prop")
}

fn build_artifact_prop(renderer: &Renderer) -> PropModel {
    let mut data = PropMeshData::new();
    // Layered industrial core module for the offscreen 3D inspection viewport
    data.push_box([-0.55, -0.55, -0.55], [0.55, 0.55, 0.55]);
    data.push_box([-0.72, -0.18, -0.18], [0.72, 0.18, 0.18]);
    data.push_box([-0.18, -0.78, -0.18], [0.18, 0.78, 0.18]);
    data.push_box([-0.18, -0.18, -0.72], [0.18, 0.18, 0.72]);
    data.push_box([-0.36, 0.55, -0.36], [0.36, 0.90, 0.36]);
    let mat = PropMaterialDesc::new([0.38, 0.72, 0.82, 1.0])
        .with_emissive([0.18, 0.65, 0.72])
        .with_surface(0.32, 0.78);
    renderer
        .upload_prop_mesh("demo_artifact", &data, mat)
        .expect("procedural artifact prop")
}

fn sample_floor_y(x: f32, z: f32) -> f32 {
    if (RAMP_X0..=RAMP_X1).contains(&x) && (RAMP_Z1..=RAMP_Z0).contains(&z) {
        let t = ((z - RAMP_Z0) / (RAMP_Z1 - RAMP_Z0)).clamp(0.0, 1.0);
        return MEZZ_Y * t;
    }
    if (-8.5..=1.5).contains(&x) && (-10.5..=-4.5).contains(&z) {
        return MEZZ_Y;
    }
    0.0
}

fn draw_wireframe_status(ui: &mut UiDrawList, origin: Vec2, size: Vec2, color: Vec4, pulse: f32) {
    let c = origin + size * 0.5;
    let hx = size.x * 0.24;
    let hy = size.y * 0.42;
    let p_col = Vec4::new(0.95, 0.68, 0.24, 0.55 + pulse * 0.45);

    // Outer frame + crosshair grid
    ui.rect_outline(origin, origin + size, 1.0, Vec4::new(color.x, color.y, color.z, 0.35));
    ui.line(Vec2::new(c.x, origin.y + 4.0), Vec2::new(c.x, origin.y + size.y - 4.0), 1.0, Vec4::new(color.x, color.y, color.z, 0.22));
    ui.line(Vec2::new(origin.x + 4.0, c.y), Vec2::new(origin.x + size.x - 4.0, c.y), 1.0, Vec4::new(color.x, color.y, color.z, 0.22));

    // Wireframe diamond torso + head + limbs
    let head_top = Vec2::new(c.x, c.y - hy);
    let neck = Vec2::new(c.x, c.y - hy * 0.52);
    let sh_l = Vec2::new(c.x - hx, c.y - hy * 0.34);
    let sh_r = Vec2::new(c.x + hx, c.y - hy * 0.34);
    let hip = Vec2::new(c.x, c.y + hy * 0.22);
    let ft_l = Vec2::new(c.x - hx * 0.72, c.y + hy);
    let ft_r = Vec2::new(c.x + hx * 0.72, c.y + hy);
    let hd_l = Vec2::new(c.x - hx * 1.45, c.y + hy * 0.08);
    let hd_r = Vec2::new(c.x + hx * 1.45, c.y + hy * 0.08);

    ui.line(head_top, neck, 1.0, color);
    ui.line(Vec2::new(c.x - 7.0, c.y - hy * 0.76), Vec2::new(c.x + 7.0, c.y - hy * 0.76), 1.0, p_col);
    ui.line(sh_l, sh_r, 1.0, color);
    ui.line(sh_l, hip, 1.0, color);
    ui.line(sh_r, hip, 1.0, color);
    ui.line(sh_l, hd_l, 1.0, color);
    ui.line(sh_r, hd_r, 1.0, color);
    ui.line(hip, ft_l, 1.0, color);
    ui.line(hip, ft_r, 1.0, color);
    ui.rect_outline(c - Vec2::splat(5.0), c + Vec2::splat(5.0), 1.0, p_col);
}

struct DemoApp {
    room: DemoRoom,
    agent_model: PropModel,
    artifact_model: PropModel,
    preview_id: UiTextureId,
    preview_ascii: bool,
    camera: OrbitCamera,
    agent_pos: Vec3,
    agent_vel_xz: Vec2,
    agent_yaw: f32,
    aim_dir: Vec3,
    fog_wake_xz: Vec2,
    visibility: VisibilityField,
    lights_buf: Vec<PointLight>,
    vfx: VfxDrawList,
    sparks: Vec<Spark>,
    ui: UiDrawList,
    theme: UiTheme,
    los_enabled: bool,
    fog_enabled: bool,
    edge_accent: bool,
    flashlight_on: bool,
    cutaway_enabled: bool,
    bridge_opacity: f32,
    mode_label: &'static str,
    cmd_buf: String,
    cmd_focused: bool,
    log_lines: Vec<String>,
    log_scroll: f32,
    smooth_fps: f32,
    cursor_px: Option<Vec2>,
    aiming: bool,
    viewport: (u32, u32),
}

impl DemoApp {
    fn push_log(&mut self, msg: impl Into<String>) {
        self.log_lines.push(msg.into());
        if self.log_lines.len() > 24 {
            self.log_lines.remove(0);
        }
    }

    fn execute_command(&mut self, cmd: &str, renderer: &mut Renderer) {
        match cmd.trim().to_ascii_lowercase().as_str() {
            "mode" => {
                self.mode_label = renderer.cycle_mode();
                self.push_log(format!("mode -> {}", self.mode_label));
            }
            "fog" => {
                self.fog_enabled = renderer.toggle_fog();
                self.push_log(format!("fog -> {}", self.fog_enabled));
            }
            "los" => {
                self.los_enabled = !self.los_enabled;
                self.push_log(format!("los -> {}", self.los_enabled));
            }
            "cut" | "cutaway" => {
                self.cutaway_enabled = !self.cutaway_enabled;
                self.push_log(format!("cutaway -> {}", self.cutaway_enabled));
            }
            "close" | "1" => {
                self.camera.target_zoom = 0.48;
                self.push_log("zoom -> 0.48x (large glyphs)");
            }
            "mid" | "2" => {
                self.camera.target_zoom = 1.15;
                self.push_log("zoom -> 1.15x (medium)");
            }
            "far" | "3" => {
                self.camera.target_zoom = 2.45;
                self.push_log("zoom -> 2.45x (micro-glyphs)");
            }
            "help" => self.push_log("cmds: mode fog los cut 1 2 3"),
            "" => {}
            other => self.push_log(format!("unknown: {other}")),
        }
    }
}

impl GameApp for DemoApp {
    fn init(renderer: &mut Renderer) -> Self {
        let dev_shaders = Path::new(env!("CARGO_MANIFEST_DIR")).join("shaders");
        if dev_shaders.is_dir() {
            renderer.set_shader_dir(Some(dev_shaders));
        }
        renderer.set_ascii_enabled(true);

        let room = build_demo_room(renderer);
        renderer.set_shadow_boxes(&room.ao_boxes);
        renderer.set_interior_volumes(&room.interiors);

        let agent_model = build_agent_prop(renderer);
        let artifact_model = build_artifact_prop(renderer);
        let preview_id = renderer.create_preview_target(PREVIEW_W, PREVIEW_H);

        let spawn = Vec3::new(0.0, 0.0, 7.2);
        let mut camera = OrbitCamera::new(spawn + Vec3::new(0.0, 1.0, 0.0));
        camera.max_zoom = 2.8;
        camera.far = 140.0;

        let mut visibility = VisibilityField::new();
        visibility.compute(
            VisibilityParams {
                origin: spawn + Vec3::new(0.0, 1.4, 0.0),
                aim_dir: Vec2::new(0.0, -1.0),
                cone_half_angle_deg: 55.0,
                peripheral_radius: 4.5,
                max_range: 26.0,
            },
            &room.occluders,
        );
        renderer.set_visibility(&visibility);

        let sparks = (0..SPARK_COUNT).map(|i| Spark::respawn(i, 1.0)).collect();

        Self {
            room,
            agent_model,
            artifact_model,
            preview_id,
            preview_ascii: true,
            camera,
            agent_pos: spawn,
            agent_vel_xz: Vec2::ZERO,
            agent_yaw: std::f32::consts::PI,
            aim_dir: Vec3::new(0.0, -0.15, -1.0).normalize(),
            fog_wake_xz: Vec2::new(spawn.x, spawn.z),
            visibility,
            lights_buf: Vec::with_capacity(16),
            vfx: VfxDrawList::with_capacity(8, SPARK_COUNT + 4),
            sparks,
            ui: UiDrawList::with_capacity(96, 1024),
            theme: UiTheme::default(),
            los_enabled: true,
            fog_enabled: true,
            edge_accent: true,
            flashlight_on: true,
            cutaway_enabled: true,
            bridge_opacity: 1.0,
            mode_label: "Hybrid G-Buffer ASCII + Bloom",
            cmd_buf: String::new(),
            cmd_focused: false,
            log_lines: vec![
                "ASCILITH DEMO INITIALIZED".to_string(),
                "Zoom 1/2/3 or scroll wheel".to_string(),
                "UI text stays fixed px size".to_string(),
                "Preview uses auto-scale".to_string(),
                "Unicode: Ångström / КИР-Д".to_string(),
                "Hold RMB to aim cone".to_string(),
                "Type 'help' below...".to_string(),
            ],
            log_scroll: 0.0,
            smooth_fps: 60.0,
            cursor_px: None,
            aiming: false,
            viewport: renderer.viewport_size(),
        }
    }

    fn update(&mut self, ctx: &mut EngineContext<'_>) {
        self.viewport = ctx.viewport_size();
        self.cursor_px = ctx.input.cursor_pos();
        let vw = self.viewport.0.max(1) as f32;
        let vh = self.viewport.1.max(1) as f32;
        if ctx.dt > 1e-4 {
            let inst_fps = 1.0 / ctx.dt;
            self.smooth_fps += (inst_fps - self.smooth_fps) * (1.0 - (-6.0 * ctx.dt).exp());
        }

        // Build crisp post-ASCII CRT overlay first so interactive widgets consume clicks/focus.
        self.ui.clear();
        let theme = self.theme.clone();
        let right_w = 248.0_f32;
        let margin = 14.0_f32;

        // Left telemetry + zoom-scaling comparison panel
        let hud_rect = UiRect::from_pos_size(Vec2::new(margin, margin), Vec2::new(288.0, 224.0));
        let hud_body = self.ui.panel(hud_rect, Some("ASCILITH // TELEMETRY"), &theme);
        let (cw, ch) = ctx.renderer.ascii_cell_size();
        let stats = ctx.renderer.last_frame_stats();
        let line_h = 18.0_f32;
        let text_col = theme.text;
        let dim_col = theme.text_dim;
        let acc_col = theme.accent;
        let mut ty = hud_body.min.y;

        self.ui.text(
            Vec2::new(hud_body.min.x, ty),
            theme.font_size,
            text_col,
            &format!("FPS {:>3.0}   DRAWS {:>2}  UI {:>1}", self.smooth_fps, stats.draw_calls, stats.ui_draw_calls),
        );
        ty += line_h;
        self.ui.text(
            Vec2::new(hud_body.min.x, ty),
            theme.font_size,
            acc_col,
            &format!("ZOOM {:.2}x  WORLD CELL {}x{}", self.camera.zoom, cw, ch),
        );
        ty += line_h;
        self.ui.text(
            Vec2::new(hud_body.min.x, ty),
            theme.font_size,
            dim_col,
            &format!("UI FONT FIXED {:.0}px  [1/2/3]", theme.font_size),
        );
        ty += line_h;
        self.ui.text(
            Vec2::new(hud_body.min.x, ty),
            theme.font_size,
            text_col,
            &format!("MODE {}", self.mode_label),
        );
        ty += line_h;
        self.ui.text(
            Vec2::new(hud_body.min.x, ty),
            theme.font_size,
            dim_col,
            "GLYPHS: ASCII / café / СИСТЕМА",
        );
        ty += line_h + 6.0;
        let pulse = (ctx.elapsed * 3.0).sin() * 0.5 + 0.5;
        draw_wireframe_status(
            &mut self.ui,
            Vec2::new(hud_body.min.x, ty),
            Vec2::new(96.0, 82.0),
            theme.border_focus,
            pulse,
        );
        self.ui.text(
            Vec2::new(hud_body.min.x + 108.0, ty + 6.0),
            13.0,
            text_col,
            &format!("FOG: {}\nLOS: {}\nCUT: {}\nLGT: {}", if self.fog_enabled { "ON" } else { "OFF" }, if self.los_enabled { "ON" } else { "OFF" }, if self.cutaway_enabled { "ON" } else { "OFF" }, if self.flashlight_on { "ON" } else { "OFF" }),
        );

        // Right inspection viewport + interactive widgets panel
        let panel_h = (vh - margin * 2.0).clamp(320.0, 560.0);
        let insp_rect = UiRect::from_pos_size(
            Vec2::new((vw - right_w - margin).max(margin), margin),
            Vec2::new(right_w, panel_h),
        );
        let insp_body = self.ui.panel(insp_rect, Some("INSPECT // PREVIEW"), &theme);
        let pv_min = insp_body.min;
        let pv_max = Vec2::new(pv_min.x + PREVIEW_W as f32, pv_min.y + PREVIEW_H as f32);
        self.ui.textured_rect(
            pv_min,
            pv_max,
            self.preview_id,
            Vec2::ZERO,
            Vec2::ONE,
            Vec4::ONE,
        );
        self.ui
            .rect_outline(pv_min, pv_max, 1.0, theme.border_focus);
        self.ui.text(
            Vec2::new(pv_min.x + 6.0, pv_max.y - 18.0),
            12.0,
            acc_col,
            if self.preview_ascii {
                "AUTO-SCALE ASCII"
            } else {
                "RAW 3D PREVIEW"
            },
        );

        let mut cy = pv_max.y + 8.0;
        let half_w = (insp_body.width() - 6.0) * 0.5;
        let b_mode = UiRect::from_pos_size(Vec2::new(insp_body.min.x, cy), Vec2::new(half_w, 24.0));
        let b_pv = UiRect::from_pos_size(
            Vec2::new(insp_body.min.x + half_w + 6.0, cy),
            Vec2::new(half_w, 24.0),
        );
        if self.ui.button(b_mode, "MODE", ctx.input, &theme) {
            self.mode_label = ctx.renderer.cycle_mode();
            self.push_log(format!("mode -> {}", self.mode_label));
        }
        if self.ui.button(b_pv, "PV ASCII", ctx.input, &theme) {
            self.preview_ascii = !self.preview_ascii;
            self.push_log(format!("preview_ascii -> {}", self.preview_ascii));
        }
        cy += 30.0;

        let z_w = (insp_body.width() - 12.0) / 3.0;
        for (i, (label, z)) in [("Z:CLOSE", 0.48_f32), ("Z:MID", 1.15), ("Z:FAR", 2.45)]
            .into_iter()
            .enumerate()
        {
            let r = UiRect::from_pos_size(
                Vec2::new(insp_body.min.x + i as f32 * (z_w + 6.0), cy),
                Vec2::new(z_w, 24.0),
            );
            if self.ui.button(r, label, ctx.input, &theme) {
                self.camera.target_zoom = z;
                self.push_log(format!("zoom -> {z:.2}x"));
            }
        }
        cy += 30.0;

        let b_fog = UiRect::from_pos_size(Vec2::new(insp_body.min.x, cy), Vec2::new(z_w, 24.0));
        let b_los = UiRect::from_pos_size(Vec2::new(insp_body.min.x + z_w + 6.0, cy), Vec2::new(z_w, 24.0));
        let b_cut = UiRect::from_pos_size(Vec2::new(insp_body.min.x + (z_w + 6.0) * 2.0, cy), Vec2::new(z_w, 24.0));
        if self.ui.button(b_fog, "FOG", ctx.input, &theme) {
            self.fog_enabled = ctx.renderer.toggle_fog();
        }
        if self.ui.button(b_los, "LOS", ctx.input, &theme) {
            self.los_enabled = !self.los_enabled;
        }
        if self.ui.button(b_cut, "CUT", ctx.input, &theme) {
            self.cutaway_enabled = !self.cutaway_enabled;
        }
        cy += 32.0;

        let cmd_rect = UiRect::from_pos_size(
            Vec2::new(insp_body.min.x, cy),
            Vec2::new(insp_body.width(), 24.0),
        );
        let cmd_out = self.ui.text_field(
            cmd_rect,
            &mut self.cmd_buf,
            &mut self.cmd_focused,
            "cmd: help / 1 / 2 / 3",
            ctx.input,
            &theme,
        );
        if cmd_out.submitted {
            let cmd = std::mem::take(&mut self.cmd_buf);
            self.execute_command(&cmd, ctx.renderer);
        }
        cy += 30.0;

        let log_h = (insp_body.max.y - cy).max(40.0);
        let log_rect = UiRect::from_pos_size(
            Vec2::new(insp_body.min.x, cy),
            Vec2::new(insp_body.width(), log_h),
        );
        let row_h = 16.0_f32;
        let content_h = self.log_lines.len() as f32 * row_h + 6.0;
        let lines = self.log_lines.clone();
        self.ui.scroll_area(
            log_rect,
            content_h,
            &mut self.log_scroll,
            ctx.input,
            &theme,
            |ui, inner, offset| {
                ui.rect(inner.min, inner.max, Vec4::new(0.02, 0.03, 0.04, 0.72));
                for (i, line) in lines.iter().enumerate() {
                    let y = inner.min.y + 3.0 + i as f32 * row_h - offset;
                    ui.text(Vec2::new(inner.min.x + 4.0, y), 12.5, text_col, line);
                }
            },
        );

        // Keyboard shortcuts ignored while typing in the command text field
        if !self.cmd_focused {
            if ctx.input.key_pressed(KeyCode::Space) {
                self.mode_label = ctx.renderer.cycle_mode();
                self.push_log(format!("mode -> {}", self.mode_label));
            }
            if ctx.input.key_pressed(KeyCode::KeyF) {
                self.fog_enabled = ctx.renderer.toggle_fog();
            }
            if ctx.input.key_pressed(KeyCode::KeyE) {
                self.edge_accent = ctx.renderer.toggle_edge_accent();
            }
            if ctx.input.key_pressed(KeyCode::KeyL) {
                self.los_enabled = !self.los_enabled;
            }
            if ctx.input.key_pressed(KeyCode::KeyT) {
                self.flashlight_on = !self.flashlight_on;
            }
            if ctx.input.key_pressed(KeyCode::KeyC) {
                self.cutaway_enabled = !self.cutaway_enabled;
            }
            if ctx.input.key_pressed(KeyCode::Digit1) {
                self.camera.target_zoom = 0.48;
                self.push_log("zoom -> 0.48x (large glyphs)");
            }
            if ctx.input.key_pressed(KeyCode::Digit2) {
                self.camera.target_zoom = 1.15;
                self.push_log("zoom -> 1.15x (medium)");
            }
            if ctx.input.key_pressed(KeyCode::Digit3) {
                self.camera.target_zoom = 2.45;
                self.push_log("zoom -> 2.45x (micro-glyphs)");
            }
            if ctx.input.key_pressed(KeyCode::F5) && ctx.renderer.reload_shaders() {
                self.push_log("Shaders reloaded");
            }

            let fwd = self.camera.forward_xz();
            let right = self.camera.right_xz();
            let mut move_dir = Vec3::ZERO;
            if ctx.input.key_held(KeyCode::KeyW) {
                move_dir += fwd;
            }
            if ctx.input.key_held(KeyCode::KeyS) {
                move_dir -= fwd;
            }
            if ctx.input.key_held(KeyCode::KeyD) {
                move_dir += right;
            }
            if ctx.input.key_held(KeyCode::KeyA) {
                move_dir -= right;
            }
            let speed = if ctx.input.key_held(KeyCode::ShiftLeft) {
                5.4
            } else {
                3.0
            };
            let target_vel = move_dir.normalize_or_zero() * speed;
            let desired = Vec2::new(target_vel.x, target_vel.z);
            let alpha = 1.0 - (-10.0 * ctx.dt).exp();
            self.agent_vel_xz += (desired - self.agent_vel_xz) * alpha;
            self.agent_pos.x = (self.agent_pos.x + self.agent_vel_xz.x * ctx.dt).clamp(-11.8, 11.8);
            self.agent_pos.z = (self.agent_pos.z + self.agent_vel_xz.y * ctx.dt).clamp(-11.8, 11.8);
            self.agent_pos.y = sample_floor_y(self.agent_pos.x, self.agent_pos.z);
        }

        if ctx.input.mouse_held(MouseButton::Middle) {
            self.camera.orbit_yaw(-ctx.input.mouse_delta().x * 0.006);
        }
        let cursor_over_ui = self
            .cursor_px
            .is_some_and(|p| hud_rect.contains(p) || insp_rect.contains(p));
        let scroll = ctx.input.scroll_delta();
        if !cursor_over_ui && scroll.abs() > 0.0 {
            self.camera.zoom_by(-scroll * 0.14);
        }
        if !self.cmd_focused && ctx.input.key_held(KeyCode::ArrowUp) {
            self.camera.zoom_by(-ctx.dt);
        }
        if !self.cmd_focused && ctx.input.key_held(KeyCode::ArrowDown) {
            self.camera.zoom_by(ctx.dt);
        }

        self.aiming = ctx.input.mouse_held(MouseButton::Right);
        if self.aiming
            && let Some(cursor) = self.cursor_px
            && let Some(hit) = self
                .camera
                .screen_to_plane(cursor, Vec2::new(vw, vh), self.agent_pos.y + 1.0)
        {
            let d = hit - (self.agent_pos + Vec3::new(0.0, 1.0, 0.0));
            if d.length_squared() > 0.01 {
                let dir_xz = Vec2::new(d.x, d.z).normalize_or_zero();
                self.aim_dir = Vec3::new(dir_xz.x, -0.16, dir_xz.y).normalize();
                self.agent_yaw = dir_xz.x.atan2(dir_xz.y);
            }
        } else if self.agent_vel_xz.length_squared() > 0.05 {
            let dir_xz = self.agent_vel_xz.normalize();
            self.agent_yaw = dir_xz.x.atan2(dir_xz.y);
            self.aim_dir = Vec3::new(dir_xz.x, -0.16, dir_xz.y).normalize();
        }

        // Aim reticle drawn in crisp native pixels when aiming
        if self.aiming
            && let Some(p) = self.cursor_px
        {
            let rc = theme.border_focus;
            self.ui.line(p + Vec2::new(-12.0, 0.0), p + Vec2::new(-4.0, 0.0), 1.0, rc);
            self.ui.line(p + Vec2::new(4.0, 0.0), p + Vec2::new(12.0, 0.0), 1.0, rc);
            self.ui.line(p + Vec2::new(0.0, -12.0), p + Vec2::new(0.0, -4.0), 1.0, rc);
            self.ui.line(p + Vec2::new(0.0, 4.0), p + Vec2::new(0.0, 12.0), 1.0, rc);
        }

        let wake_alpha = 1.0 - (-2.8 * ctx.dt).exp();
        self.fog_wake_xz = self
            .fog_wake_xz
            .lerp(Vec2::new(self.agent_pos.x, self.agent_pos.z), wake_alpha);

        self.camera.update(
            self.agent_pos + Vec3::new(0.0, 1.0, 0.0),
            self.agent_vel_xz,
            (self.agent_vel_xz.length() / 5.4).clamp(0.0, 1.0),
            ctx.dt,
        );

        let under_bridge = (-7.5..=7.5).contains(&self.agent_pos.x)
            && (1.5..=5.4).contains(&self.agent_pos.z)
            && self.agent_pos.y < 3.0;
        let bridge_target = if under_bridge { 0.0 } else { 1.0 };
        let step = 3.2 * ctx.dt;
        if self.bridge_opacity < bridge_target {
            self.bridge_opacity = (self.bridge_opacity + step).min(bridge_target);
        } else {
            self.bridge_opacity = (self.bridge_opacity - step).max(bridge_target);
        }

        self.visibility.compute(
            VisibilityParams {
                origin: self.agent_pos + Vec3::new(0.0, 1.4, 0.0),
                aim_dir: Vec2::new(self.aim_dir.x, self.aim_dir.z),
                cone_half_angle_deg: 55.0,
                peripheral_radius: 4.5,
                max_range: 26.0,
            },
            &self.room.occluders,
        );
        ctx.renderer.set_visibility(&self.visibility);

        // Update animated sparking conduit VFX
        self.vfx.clear();
        let conduit = Vec3::new(3.6, 1.35, -1.8);
        let wobble = Vec3::new(
            (ctx.elapsed * 21.0).sin() * 0.28,
            0.55 + (ctx.elapsed * 17.0).cos() * 0.18,
            (ctx.elapsed * 13.0).cos() * 0.28,
        );
        self.vfx.push_beam(VfxBeam::new(
            conduit,
            conduit + wobble,
            0.045,
            Vec4::new(1.1, 3.6, 4.2, 0.92),
        ));
        for (i, sp) in self.sparks.iter_mut().enumerate() {
            sp.life += ctx.dt;
            if sp.life >= sp.max_life || sp.pos.y < 0.04 {
                *sp = Spark::respawn(i, ctx.elapsed);
            } else {
                sp.vel.y -= 9.5 * ctx.dt;
                sp.pos += sp.vel * ctx.dt;
            }
            let fade = (1.0 - sp.life / sp.max_life).clamp(0.0, 1.0);
            self.vfx.push_quad(VfxQuad::billboard(
                sp.pos,
                Vec2::splat(0.11),
                0.0,
                Vec4::new(3.8, 2.3, 0.65, fade),
                true,
            ));
        }
    }

    fn render(&mut self, renderer: &mut Renderer, elapsed: f32) {
        // Render offscreen rotating 3D artifact preview with independent auto-scaled ASCII
        let preview_cam = PreviewCamera::fit_bounds(
            self.artifact_model.bounds(),
            elapsed * 0.85,
            0.42,
            38.0,
        );
        let preview_lights = [
            PointLight::new(Vec3::new(2.2, 2.6, 2.2), Vec3::new(2.4, 3.4, 3.8), 8.0),
            PointLight::new(Vec3::new(-2.4, 1.4, -1.8), Vec3::new(3.6, 1.8, 0.6), 7.5),
        ];
        renderer.render_preview(
            self.preview_id,
            preview_cam,
            PreviewSubject::prop(&self.artifact_model, Mat4::IDENTITY),
            &preview_lights,
            self.preview_ascii,
            None, // auto-scale from preview dimensions, unaffected by world camera zoom
        );

        self.lights_buf.clear();
        if self.flashlight_on {
            let origin = self.agent_pos + Vec3::new(0.0, 1.35, 0.0) + self.aim_dir * 0.45;
            self.lights_buf.push(
                PointLight::new(origin, Vec3::new(3.2, 3.7, 3.9), 9.5)
                    .with_spot(self.aim_dir, 14.0, 29.0)
                    .with_fog_cone(12.5, 0.92)
                    .with_shadows(true),
            );
        }
        self.lights_buf.push(
            PointLight::new(
                self.agent_pos + Vec3::new(0.0, 2.1, 0.0),
                Vec3::new(0.95, 1.25, 1.45),
                4.8,
            )
            .with_fog_pocket(3.2, 0.68),
        );
        self.lights_buf.extend_from_slice(&self.room.static_lights);

        let mut params = FrameParams::new(
            self.camera.clone(),
            self.agent_pos,
            self.fog_wake_xz,
            elapsed,
        );
        params.environment.los_enabled = self.los_enabled;
        params.cutaway = CutawayConfig {
            enabled: self.cutaway_enabled,
            target_pos: self.agent_pos + Vec3::new(0.0, 1.0, 0.0),
            capsule_radius: 1.4,
            min_opacity: 0.14,
        };
        params.set_cutaway_group_opacity(BRIDGE_CUTAWAY_GROUP, self.bridge_opacity);

        let static_draws = [
            StaticMeshDraw {
                allow_ray_cutaway: false,
                ..StaticMeshDraw::new(&self.room.floor_mesh)
            },
            StaticMeshDraw::new(&self.room.structure_mesh),
            StaticMeshDraw {
                cutaway_group: BRIDGE_CUTAWAY_GROUP,
                keep_shadow_when_cut: true,
                ..StaticMeshDraw::new(&self.room.bridge_mesh)
            },
        ];

        let agent_inst = [Mat4::from_rotation_translation(
            Quat::from_rotation_y(self.agent_yaw),
            self.agent_pos,
        )];
        let prop_draws = [ascilith::prop::PropDraw {
            cast_shadows: false,
            allow_ray_cutaway: false,
            ..ascilith::prop::PropDraw::new(&self.agent_model, &agent_inst)
        }];

        renderer.render_with_ui(
            &params,
            &self.lights_buf,
            &static_draws,
            &prop_draws,
            &[],
            &self.vfx,
            &self.ui,
        );
    }
}

fn main() {
    ascilith::run::<DemoApp>("Ascilith Standalone Demo");
}
