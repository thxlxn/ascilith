//! Standalone 16:9 promotional hero scene rendering 3D brutalist `"ASCILITH"` typography
//! in-engine for clean README screenshots and short looping captures.
//!
//! Run with:
//! ```text
//! cargo run --example banner --release
//! ```
//!
//! Capture-friendly keyboard controls (not drawn on screen):
//! - `P`: Freeze / unfreeze fog, lighting breath, and particle simulation time
//! - `H`: Hide / show the minimal post-ASCII subtitle and CRT corner brackets
//! - `V`: Cycle camera presets (Straight-On Hero, Low-Angle 3D, Wider Atmospheric)
//! - `[` / `]`: Nudge ASCII glyph scale finer / coarser live
//! - `Space`: Cycle Ascilith render modes (`0..=3`)
//! - `F`: Toggle volumetric fog
//! - `F5`: Hot-reload WGSL shaders from `shaders/` when running from the repo root

use ascilith::atlas::FontAtlas;
use ascilith::camera::OrbitCamera;
use ascilith::glam::{Vec2, Vec3, Vec4};
use ascilith::light::PointLight;
use ascilith::mesh::{ShadowBox, StaticMesh, StaticMeshData, StaticMeshDraw};
use ascilith::renderer::{CameraOverride, EnvironmentConfig, FrameParams, PostFxConfig, Renderer};
use ascilith::ui::UiDrawList;
use ascilith::vfx::{VfxDrawList, VfxQuad};
use ascilith::{EngineContext, GameApp, KeyCode};
use std::path::Path;

const TARGET_ASPECT: f32 = 16.0 / 9.0;
const SUBTITLE: &str = "3D-TO-ASCII HYBRID ENGINE // RUST & WGPU";

// Condensed brutalist 5x7 typography grid (3x7 for 'I')
const GLYPH_ROWS: usize = 7;
const CELL_X: f32 = 0.40;
const CELL_Y: f32 = 0.54;
const LETTER_GAP: f32 = 0.54;

// Structural extrusion depths along Z (front faces +Z toward camera)
const CONCRETE_Z_MIN: f32 = -0.88;
const CONCRETE_Z_MAX: f32 = -0.10;
const STEEL_Z_MIN: f32 = -0.10;
const STEEL_Z_MAX: f32 = 0.62;
const INLAY_Z_MIN: f32 = 0.62;
const INLAY_Z_MAX: f32 = 0.68;
const INLAY_INSET_X: f32 = 0.08;
const INLAY_INSET_Y: f32 = 0.08;
const BASE_FOOT_H: f32 = 0.09;

// Ambient atmospheric particle volume
const MOTE_COUNT: usize = 44;
const MOTE_X_HALF: f32 = 15.5;
const MOTE_Y_MIN: f32 = 0.25;
const MOTE_Y_MAX: f32 = 6.8;

const MIN_ASCII_SCALE: f32 = 0.35;
const MAX_ASCII_SCALE: f32 = 3.0;

#[derive(Copy, Clone)]
struct GlyphSpec {
    width: usize,
    rows: [&'static str; GLYPH_ROWS],
}

const GLYPH_A: GlyphSpec = GlyphSpec {
    width: 5,
    rows: [
        ".###.",
        "#...#",
        "#...#",
        "#####",
        "#...#",
        "#...#",
        "#...#",
    ],
};

const GLYPH_S: GlyphSpec = GlyphSpec {
    width: 5,
    rows: [
        ".####",
        "#....",
        "#....",
        ".###.",
        "....#",
        "....#",
        "####.",
    ],
};

const GLYPH_C: GlyphSpec = GlyphSpec {
    width: 5,
    rows: [
        ".####",
        "#....",
        "#....",
        "#....",
        "#....",
        "#....",
        ".####",
    ],
};

const GLYPH_I: GlyphSpec = GlyphSpec {
    width: 3,
    rows: [
        "###",
        ".#.",
        ".#.",
        ".#.",
        ".#.",
        ".#.",
        "###",
    ],
};

const GLYPH_L: GlyphSpec = GlyphSpec {
    width: 5,
    rows: [
        "#....",
        "#....",
        "#....",
        "#....",
        "#....",
        "#....",
        "#####",
    ],
};

const GLYPH_T: GlyphSpec = GlyphSpec {
    width: 5,
    rows: [
        "#####",
        "..#..",
        "..#..",
        "..#..",
        "..#..",
        "..#..",
        "..#..",
    ],
};

const GLYPH_H: GlyphSpec = GlyphSpec {
    width: 5,
    rows: [
        "#...#",
        "#...#",
        "#...#",
        "#####",
        "#...#",
        "#...#",
        "#...#",
    ],
};

const WORD_GLYPHS: [GlyphSpec; 8] = [
    GLYPH_A, GLYPH_S, GLYPH_C, GLYPH_I, GLYPH_L, GLYPH_I, GLYPH_T, GLYPH_H,
];

#[derive(Copy, Clone)]
struct CameraPreset {
    name: &'static str,
    eye: Vec3,
    target: Vec3,
    fov_deg: f32,
}

const CAMERA_PRESETS: [CameraPreset; 3] = [
    CameraPreset {
        name: "Straight-On Hero",
        eye: Vec3::new(0.0, 2.25, 22.0),
        target: Vec3::new(0.0, 1.55, 0.0),
        fov_deg: 34.0,
    },
    CameraPreset {
        name: "Low-Angle 3D Hero",
        eye: Vec3::new(-6.8, 1.45, 20.6),
        target: Vec3::new(0.4, 1.75, 0.0),
        fov_deg: 35.0,
    },
    CameraPreset {
        name: "Wider Atmospheric",
        eye: Vec3::new(4.8, 3.60, 28.5),
        target: Vec3::new(0.0, 2.05, -1.5),
        fov_deg: 38.0,
    },
];

fn glyph_filled(spec: &GlyphSpec, col: isize, row: isize) -> bool {
    if col < 0 || row < 0 || col >= spec.width as isize || row >= GLYPH_ROWS as isize {
        return false;
    }
    spec.rows[row as usize].as_bytes()[col as usize] == b'#'
}

struct BannerScene {
    floor_mesh: StaticMesh,
    letters_mesh: StaticMesh,
    backdrop_mesh: StaticMesh,
    ao_boxes: Vec<ShadowBox>,
}

fn build_banner_scene(renderer: &Renderer) -> BannerScene {
    let mut floor = StaticMeshData::default();
    floor.push_box(
        [-65.0, -0.5, -60.0],
        [65.0, 0.0, 48.0],
        [0.20, 0.24, 0.29],
        0.0,
    );

    let mut letters = StaticMeshData::default();
    let mut ao_boxes = Vec::with_capacity(64);

    let total_cols: usize = WORD_GLYPHS.iter().map(|g| g.width).sum();
    let total_width =
        total_cols as f32 * CELL_X + (WORD_GLYPHS.len() - 1) as f32 * LETTER_GAP;
    let mut cursor_x = -total_width * 0.5;

    let concrete_col = [0.22, 0.25, 0.30];
    let steel_col = [0.25, 0.29, 0.35];
    let foot_col = [0.16, 0.19, 0.24];
    let cyan_emissive = [0.09, 0.84, 0.98];

    for glyph in &WORD_GLYPHS {
        // Structural backing (concrete) and armored shell (steel), merged horizontally per row
        for row in 0..GLYPH_ROWS {
            let y_row = (GLYPH_ROWS - 1 - row) as f32;
            let y0 = y_row * CELL_Y;
            let y1 = y0 + CELL_Y;

            let mut col = 0usize;
            while col < glyph.width {
                if !glyph_filled(glyph, col as isize, row as isize) {
                    col += 1;
                    continue;
                }
                let run_start = col;
                while col < glyph.width && glyph_filled(glyph, col as isize, row as isize) {
                    col += 1;
                }
                let run_end = col;

                let x0 = cursor_x + run_start as f32 * CELL_X;
                let x1 = cursor_x + run_end as f32 * CELL_X;

                // Rear brutalist concrete monolith backing (mat_id = 1.0)
                letters.push_box(
                    [x0, y0, CONCRETE_Z_MIN],
                    [x1, y1, CONCRETE_Z_MAX],
                    concrete_col,
                    1.0,
                );
                // Front armored steel shell (mat_id = 2.0)
                letters.push_box(
                    [x0, y0, STEEL_Z_MIN],
                    [x1, y1, STEEL_Z_MAX],
                    steel_col,
                    2.0,
                );

                // Grounded steel flange footing + floor contact AO on bottom row
                if row == GLYPH_ROWS - 1 {
                    let foot_min = [x0 - 0.045, 0.0, CONCRETE_Z_MIN - 0.045];
                    let foot_max = [x1 + 0.045, BASE_FOOT_H, STEEL_Z_MAX + 0.045];
                    letters.push_box(foot_min, foot_max, foot_col, 2.0);
                    ao_boxes.push(ShadowBox::from_aabb(
                        [x0 - 0.04, 0.0, CONCRETE_Z_MIN],
                        [x1 + 0.04, CELL_Y * 2.0, STEEL_Z_MAX],
                    ));
                }
            }

            // Continuous neighbor-aware glowing cyan front inlay (mat_id = 3.0)
            for c in 0..glyph.width {
                let ci = c as isize;
                let ri = row as isize;
                if !glyph_filled(glyph, ci, ri) {
                    continue;
                }
                let mut ix0 = cursor_x + c as f32 * CELL_X;
                let mut ix1 = ix0 + CELL_X;
                let mut iy0 = y0;
                let mut iy1 = y1;

                if !glyph_filled(glyph, ci - 1, ri) {
                    ix0 += INLAY_INSET_X;
                }
                if !glyph_filled(glyph, ci + 1, ri) {
                    ix1 -= INLAY_INSET_X;
                }
                if !glyph_filled(glyph, ci, ri - 1) {
                    iy1 -= INLAY_INSET_Y;
                }
                if !glyph_filled(glyph, ci, ri + 1) {
                    iy0 += INLAY_INSET_Y;
                }

                letters.push_box(
                    [ix0, iy0, INLAY_Z_MIN],
                    [ix1, iy1, INLAY_Z_MAX],
                    cyan_emissive,
                    3.0,
                );
            }
        }

        cursor_x += glyph.width as f32 * CELL_X + LETTER_GAP;
    }

    // Subtle background brutalist concrete slabs, pillars, and distant viaduct girders
    let mut backdrop = StaticMeshData::default();
    let slab_col = [0.17, 0.19, 0.23];
    let pillar_col = [0.20, 0.23, 0.27];
    let girder_col = [0.16, 0.19, 0.24];

    let mut add_backdrop_box =
        |min: [f32; 3], max: [f32; 3], color: [f32; 3], mat_id: f32, grounded: bool| {
            backdrop.push_box(min, max, color, mat_id);
            if grounded {
                ao_boxes.push(ShadowBox::from_aabb(min, max));
            }
        };

    // Mid-far vertical concrete pillars flanking and framing the word
    let pillars: [(f32, f32, f32, f32); 8] = [
        (-15.5, -8.5, 1.5, 11.5),
        (-11.2, -10.8, 1.3, 13.5),
        (-6.2, -12.6, 1.2, 10.2),
        (-1.4, -14.8, 1.4, 14.5),
        (3.8, -13.2, 1.2, 11.8),
        (8.6, -11.4, 1.3, 13.0),
        (12.6, -9.2, 1.4, 12.2),
        (16.8, -8.0, 1.6, 10.6),
    ];
    for (px, pz, half_w, height) in pillars {
        let hw = half_w * 0.5;
        add_backdrop_box(
            [px - hw, 0.0, pz - hw],
            [px + hw, height, pz + hw],
            pillar_col,
            1.0,
            true,
        );
    }

    // Towering distant brutalist concrete monolith walls separated by fog canyons
    let monoliths: [([f32; 3], [f32; 3]); 5] = [
        ([-28.0, 0.0, -19.5], [-16.5, 15.0, -16.5]),
        ([-13.8, 0.0, -21.5], [-4.5, 16.8, -18.2]),
        ([-2.2, 0.0, -23.0], [6.2, 15.5, -19.8]),
        ([8.8, 0.0, -20.5], [17.5, 17.2, -17.4]),
        ([20.0, 0.0, -18.8], [30.0, 14.2, -15.8]),
    ];
    for (bmin, bmax) in monoliths {
        add_backdrop_box(bmin, bmax, slab_col, 1.0, true);
    }

    // High weathered steel viaduct lintels emerging faintly through upper haze
    add_backdrop_box(
        [-22.0, 8.6, -13.6],
        [22.0, 9.45, -12.4],
        girder_col,
        2.0,
        false,
    );
    add_backdrop_box(
        [-26.0, 11.8, -18.2],
        [26.0, 12.6, -16.8],
        girder_col,
        2.0,
        false,
    );

    // Low concrete side plinths far off-axis for the wider atmospheric shot
    add_backdrop_box(
        [-24.0, 0.0, -12.0],
        [-19.5, 1.2, 6.0],
        slab_col,
        1.0,
        true,
    );
    add_backdrop_box(
        [19.5, 0.0, -12.0],
        [24.0, 1.2, 6.0],
        slab_col,
        1.0,
        true,
    );

    BannerScene {
        floor_mesh: renderer.upload_static_mesh("banner_floor", &floor),
        letters_mesh: renderer.upload_static_mesh("banner_letters", &letters),
        backdrop_mesh: renderer.upload_static_mesh("banner_backdrop", &backdrop),
        ao_boxes,
    }
}

#[derive(Copy, Clone)]
enum MoteKind {
    Ash,
    CyanSpark,
    AmberEmber,
}

#[derive(Copy, Clone)]
struct Mote {
    base_x: f32,
    base_y: f32,
    base_z: f32,
    drift_x: f32,
    rise_y: f32,
    sway_freq: f32,
    sway_amp: f32,
    phase: f32,
    size: f32,
    kind: MoteKind,
}

fn hash01(seed: u32) -> f32 {
    let mut x = seed.wrapping_mul(747_796_405).wrapping_add(2_891_336_453);
    x = ((x >> ((x >> 28).wrapping_add(4))) ^ x).wrapping_mul(277_803_737);
    x = (x >> 22) ^ x;
    (x as f32) / (u32::MAX as f32)
}

fn build_motes() -> Vec<Mote> {
    (0..MOTE_COUNT)
        .map(|i| {
            let s = (i as u32 + 1) * 17;
            let r0 = hash01(s);
            let r1 = hash01(s + 1);
            let r2 = hash01(s + 2);
            let r3 = hash01(s + 3);
            let r4 = hash01(s + 4);
            let r5 = hash01(s + 5);

            let kind = if i % 7 == 0 {
                MoteKind::AmberEmber
            } else if i % 3 == 0 {
                MoteKind::CyanSpark
            } else {
                MoteKind::Ash
            };

            let (base_z, drift_x, rise_y, size) = match kind {
                MoteKind::Ash => (
                    -7.5 + r2 * 16.0,
                    0.22 + r3 * 0.32,
                    0.06 + r4 * 0.12,
                    0.08 + r5 * 0.06,
                ),
                MoteKind::CyanSpark => (
                    -2.5 + r2 * 8.5,
                    0.18 + r3 * 0.28,
                    0.18 + r4 * 0.24,
                    0.055 + r5 * 0.045,
                ),
                MoteKind::AmberEmber => (
                    -6.5 + r2 * 7.5,
                    0.26 + r3 * 0.30,
                    0.22 + r4 * 0.22,
                    0.055 + r5 * 0.04,
                ),
            };

            Mote {
                base_x: -MOTE_X_HALF + r0 * (MOTE_X_HALF * 2.0),
                base_y: MOTE_Y_MIN + r1 * (MOTE_Y_MAX - MOTE_Y_MIN),
                base_z,
                drift_x,
                rise_y,
                sway_freq: 0.35 + r3 * 0.55,
                sway_amp: 0.14 + r4 * 0.24,
                phase: r5 * std::f32::consts::TAU,
                size,
                kind,
            }
        })
        .collect()
}

fn wrap_range(val: f32, min: f32, max: f32) -> f32 {
    let span = max - min;
    min + (val - min).rem_euclid(span)
}

fn edge_fade(val: f32, min: f32, max: f32, margin: f32) -> f32 {
    let lo = ((val - min) / margin).clamp(0.0, 1.0);
    let hi = ((max - val) / margin).clamp(0.0, 1.0);
    let t = lo.min(hi);
    t * t * (3.0 - 2.0 * t)
}

fn aspect_preserving_fov(preset_fov_deg: f32, viewport: (u32, u32)) -> f32 {
    let aspect = viewport.0.max(1) as f32 / viewport.1.max(1) as f32;
    if aspect >= TARGET_ASPECT {
        return preset_fov_deg;
    }
    let half_tan = (preset_fov_deg.to_radians() * 0.5).tan() * (TARGET_ASPECT / aspect);
    (2.0 * half_tan.atan()).to_degrees().min(66.0)
}

fn nudge_ascii_scale(renderer: &mut Renderer, coarser: bool) {
    let cur_scale = renderer.ascii_scale();
    let cur_dims = renderer.ascii_cell_size();
    let dir = if coarser { 1.0_f32 } else { -1.0_f32 };

    // Step until the quantized glyph cell size actually changes (or hits clamp bounds).
    let mut next = cur_scale;
    for _ in 0..8 {
        let candidate = (next + dir * 0.06).clamp(MIN_ASCII_SCALE, MAX_ASCII_SCALE);
        next = candidate;
        if FontAtlas::scaled_cell_dims(candidate) != cur_dims
            || candidate <= MIN_ASCII_SCALE + 1e-4
            || candidate >= MAX_ASCII_SCALE - 1e-4
        {
            break;
        }
    }
    renderer.set_ascii_scale(next);
    let (cw, ch) = renderer.ascii_cell_size();
    println!(
        "[banner] ascii scale -> {:.2} ({}x{} px cells)",
        renderer.ascii_scale(),
        cw,
        ch
    );
}

fn draw_minimal_overlay(ui: &mut UiDrawList, renderer: &Renderer, viewport: (u32, u32)) {
    let vw = viewport.0.max(1) as f32;
    let vh = viewport.1.max(1) as f32;

    // Subtle CRT corner framing ticks
    let margin = (vh * 0.044).clamp(18.0, 48.0);
    let arm = (vh * 0.026).clamp(14.0, 30.0);
    let thick = (vh * 0.0014).clamp(1.0, 2.0);
    let tick_col = Vec4::new(0.24, 0.78, 0.86, 0.44);
    let dot_col = Vec4::new(0.45, 0.96, 1.0, 0.72);

    let corners = [
        (Vec2::new(margin, margin), Vec2::new(1.0, 1.0)),
        (Vec2::new(vw - margin, margin), Vec2::new(-1.0, 1.0)),
        (Vec2::new(margin, vh - margin), Vec2::new(1.0, -1.0)),
        (Vec2::new(vw - margin, vh - margin), Vec2::new(-1.0, -1.0)),
    ];
    for (p, dir) in corners {
        ui.line(p, p + Vec2::new(dir.x * arm, 0.0), thick, tick_col);
        ui.line(p, p + Vec2::new(0.0, dir.y * arm), thick, tick_col);
        ui.rect(p - Vec2::splat(1.0), p + Vec2::splat(1.5), dot_col);
    }

    // Tasteful centered post-ASCII subtitle beneath the 3D word
    let font_size = (vh * 0.0165).clamp(12.0, 22.0);
    let text_size = renderer.measure_ui_text(font_size, SUBTITLE);
    let text_pos = Vec2::new((vw - text_size.x) * 0.5, vh * 0.842 - text_size.y * 0.5);
    let text_col = Vec4::new(0.76, 0.94, 0.96, 0.88);
    ui.text(text_pos, font_size, text_col, SUBTITLE);

    // Delicate flanking hairline rules around the subtitle
    let mid_y = text_pos.y + text_size.y * 0.5;
    let gap = (vh * 0.018).clamp(12.0, 22.0);
    let rule_len = (vw * 0.038).clamp(20.0, 64.0);
    let rule_col = Vec4::new(0.22, 0.72, 0.80, 0.40);

    let left_end = text_pos.x - gap;
    let left_start = (left_end - rule_len).max(margin + arm + 8.0);
    if left_end > left_start + 4.0 {
        ui.line(
            Vec2::new(left_start, mid_y),
            Vec2::new(left_end, mid_y),
            1.0,
            rule_col,
        );
    }

    let right_start = text_pos.x + text_size.x + gap;
    let right_end = (right_start + rule_len).min(vw - margin - arm - 8.0);
    if right_end > right_start + 4.0 {
        ui.line(
            Vec2::new(right_start, mid_y),
            Vec2::new(right_end, mid_y),
            1.0,
            rule_col,
        );
    }
}

struct BannerApp {
    scene: BannerScene,
    camera_stub: OrbitCamera,
    preset_idx: usize,
    sim_time: f32,
    paused: bool,
    show_ui: bool,
    motes: Vec<Mote>,
    lights_buf: Vec<PointLight>,
    vfx: VfxDrawList,
    ui: UiDrawList,
    viewport: (u32, u32),
}

impl BannerApp {
    fn populate_vfx(&mut self) {
        self.vfx.clear();
        let t = self.sim_time;

        for m in &self.motes {
            let x = wrap_range(m.base_x + t * m.drift_x, -MOTE_X_HALF, MOTE_X_HALF);
            let y = wrap_range(m.base_y + t * m.rise_y, MOTE_Y_MIN, MOTE_Y_MAX);
            let sway_z = (t * m.sway_freq + m.phase).sin() * m.sway_amp;
            let sway_y = (t * m.sway_freq * 0.7 + m.phase * 1.3).cos() * (m.sway_amp * 0.35);
            let pos = Vec3::new(x, (y + sway_y).max(0.15), m.base_z + sway_z);

            let fade = edge_fade(x, -MOTE_X_HALF, MOTE_X_HALF, 2.2)
                * edge_fade(y, MOTE_Y_MIN, MOTE_Y_MAX, 0.85);
            let shimmer = 0.72 + 0.28 * (t * 1.45 + m.phase * 2.0).sin();
            let alpha = fade * shimmer;

            let (color, additive) = match m.kind {
                MoteKind::Ash => (Vec4::new(0.46, 0.60, 0.70, alpha * 0.42), false),
                MoteKind::CyanSpark => (Vec4::new(0.42, 2.70, 3.25, alpha * 0.86), true),
                MoteKind::AmberEmber => (Vec4::new(3.10, 1.55, 0.42, alpha * 0.78), true),
            };

            self.vfx.push_quad(VfxQuad::billboard(
                pos,
                Vec2::splat(m.size),
                t * 0.35 + m.phase,
                color,
                additive,
            ));
        }
    }

    fn populate_lights(&mut self) {
        self.lights_buf.clear();
        let t = self.sim_time;
        let breath_l = 1.0 + 0.04 * (t * 0.85).sin();
        let breath_c = 1.0 + 0.035 * (t * 0.72 + 1.4).sin();
        let breath_r = 1.0 + 0.04 * (t * 0.90 + 2.8).sin();

        // 3 front shadow-casting cyan key lights illuminating the letters, wet floor,
        // and carving organic fog_pockets around "ASCILITH"
        self.lights_buf.push(
            PointLight::new(
                Vec3::new(-6.0, 4.4, 3.7),
                Vec3::new(0.42, 2.65, 3.30) * breath_l,
                9.6,
            )
            .with_shadows(true)
            .with_fog_pocket(6.8, 0.84),
        );
        self.lights_buf.push(
            PointLight::new(
                Vec3::new(0.0, 4.8, 4.2),
                Vec3::new(0.38, 2.50, 3.15) * breath_c,
                9.8,
            )
            .with_shadows(true)
            .with_fog_pocket(7.4, 0.86),
        );
        self.lights_buf.push(
            PointLight::new(
                Vec3::new(6.0, 4.4, 3.7),
                Vec3::new(0.42, 2.65, 3.30) * breath_r,
                9.6,
            )
            .with_shadows(true)
            .with_fog_pocket(6.8, 0.84),
        );

        // Rear-left warm sodium-amber rim light (4th shadow-casting point light)
        // for silhouette separation and forward floor shadow projection
        self.lights_buf.push(
            PointLight::new(
                Vec3::new(-7.4, 2.6, -4.4),
                Vec3::new(3.05, 1.40, 0.40),
                9.5,
            )
            .with_shadows(true)
            .with_fog_pocket(5.2, 0.62),
        );

        // Rear-right cold steel-cyan rim spotlight (shadow-casting spot slot)
        self.lights_buf.push(
            PointLight::new(
                Vec3::new(7.6, 3.3, -4.6),
                Vec3::new(0.75, 2.40, 3.30),
                10.5,
            )
            .with_spot(Vec3::new(-0.34, -0.22, 0.91), 28.0, 52.0)
            .with_shadows(true)
            .with_fog_cone(11.5, 0.58),
        );

        // Subtle warm industrial rim grazing the distant brutalist concrete monoliths
        self.lights_buf.push(
            PointLight::new(
                Vec3::new(0.6, 5.4, -10.8),
                Vec3::new(1.55, 0.82, 0.34),
                13.5,
            )
            .with_fog_pocket(5.0, 0.42),
        );

        // Low front cyan bounce lights kissing the wet floor puddles beneath the letters
        self.lights_buf.push(
            PointLight::new(
                Vec3::new(-4.1, 0.95, 1.95),
                Vec3::new(0.16, 1.25, 1.55),
                5.6,
            )
            .with_fog_pocket(4.4, 0.76),
        );
        self.lights_buf.push(
            PointLight::new(
                Vec3::new(4.1, 0.95, 1.95),
                Vec3::new(0.16, 1.25, 1.55),
                5.6,
            )
            .with_fog_pocket(4.4, 0.76),
        );
    }
}

impl GameApp for BannerApp {
    fn init(renderer: &mut Renderer) -> Self {
        let dev_shaders = Path::new(env!("CARGO_MANIFEST_DIR")).join("shaders");
        if dev_shaders.is_dir() {
            renderer.set_shader_dir(Some(dev_shaders));
        }
        renderer.set_ascii_enabled(true);

        let scene = build_banner_scene(renderer);
        renderer.set_shadow_boxes(&scene.ao_boxes);

        // Tune base_distance so default auto-scale selects crisp readable ASCII glyphs
        // at hero banner framing distance while still letting `[` / `]` take manual control.
        let mut camera_stub = OrbitCamera::new(Vec3::new(0.0, 1.55, 0.0));
        camera_stub.base_distance = 26.0;
        camera_stub.near = 0.2;
        camera_stub.far = 140.0;

        println!("ASCILITH Banner Capture Scene");
        println!("  P       : Freeze / unfreeze fog & particle time");
        println!("  H       : Hide / show subtitle & CRT corner brackets");
        println!("  V       : Cycle camera presets (Straight-On / Low-Angle 3D / Wider)");
        println!("  [ / ]   : Nudge ASCII glyph scale finer / coarser");
        println!("  Space   : Cycle render mode (0..=3)");
        println!("  F       : Toggle volumetric fog");
        println!("  F5      : Reload WGSL shaders");

        Self {
            scene,
            camera_stub,
            preset_idx: 0,
            sim_time: 12.5,
            paused: false,
            show_ui: true,
            motes: build_motes(),
            lights_buf: Vec::with_capacity(12),
            vfx: VfxDrawList::with_capacity(0, MOTE_COUNT),
            ui: UiDrawList::with_capacity(32, 128),
            viewport: renderer.viewport_size(),
        }
    }

    fn update(&mut self, ctx: &mut EngineContext<'_>) {
        self.viewport = ctx.viewport_size();

        if ctx.input.key_pressed(KeyCode::KeyP) {
            self.paused = !self.paused;
            println!(
                "[banner] time -> {}",
                if self.paused { "FROZEN" } else { "RUNNING" }
            );
        }
        if ctx.input.key_pressed(KeyCode::KeyH) {
            self.show_ui = !self.show_ui;
            println!(
                "[banner] overlay -> {}",
                if self.show_ui { "VISIBLE" } else { "HIDDEN" }
            );
        }
        if ctx.input.key_pressed(KeyCode::KeyV) {
            self.preset_idx = (self.preset_idx + 1) % CAMERA_PRESETS.len();
            println!("[banner] camera -> {}", CAMERA_PRESETS[self.preset_idx].name);
        }
        if ctx.input.key_pressed_or_repeated(KeyCode::BracketLeft) {
            nudge_ascii_scale(ctx.renderer, false);
        }
        if ctx.input.key_pressed_or_repeated(KeyCode::BracketRight) {
            nudge_ascii_scale(ctx.renderer, true);
        }
        if ctx.input.key_pressed(KeyCode::Space) {
            let mode = ctx.renderer.cycle_mode();
            println!("[banner] mode -> {mode}");
        }
        if ctx.input.key_pressed(KeyCode::KeyF) {
            let fog = ctx.renderer.toggle_fog();
            println!("[banner] fog -> {}", if fog { "ON" } else { "OFF" });
        }
        if ctx.input.key_pressed(KeyCode::F5) && ctx.renderer.reload_shaders() {
            println!("[banner] shaders reloaded");
        }

        if !self.paused {
            self.sim_time += ctx.dt;
        }

        self.populate_vfx();

        self.ui.clear();
        if self.show_ui {
            draw_minimal_overlay(&mut self.ui, ctx.renderer, self.viewport);
        }
    }

    fn render(&mut self, renderer: &mut Renderer, _elapsed: f32) {
        self.populate_lights();

        let preset = CAMERA_PRESETS[self.preset_idx];
        let eff_fov = aspect_preserving_fov(preset.fov_deg, self.viewport);

        let mut params = FrameParams::new(
            self.camera_stub.clone(),
            Vec3::new(0.0, 0.0, 0.4),
            Vec2::new(0.0, 0.4),
            self.sim_time,
        );
        params.camera_override = Some(CameraOverride {
            eye: preset.eye,
            target: preset.target,
            fov_deg: eff_fov,
        });
        params.environment = EnvironmentConfig {
            clear_color: Vec3::new(0.0025, 0.0032, 0.0046),
            fog_base_color: Vec3::new(0.0065, 0.0085, 0.0115),
            fog_rim_color: Vec3::new(0.036, 0.056, 0.072),
            fog_near: 4.8,
            fog_far: 14.2,
            fog_height_start: 0.55,
            fog_height_end: 4.6,
            fog_height_fade: 0.42,
            ambient_ground: Vec3::new(0.010, 0.014, 0.020),
            ambient_sky: Vec3::new(0.034, 0.044, 0.058),
            key_dir: Vec3::new(-0.32, 0.78, 0.54),
            key_color: Vec3::new(0.045, 0.058, 0.075),
            rim_color: Vec3::new(0.10, 0.16, 0.21),
            los_enabled: false,
            fog_density: 0.0,
            radial_fog_mix: 1.0,
            ambient_strength: 1.0,
            ..EnvironmentConfig::default()
        };
        params.post_fx = PostFxConfig {
            exposure: 0.98,
            bloom_threshold: 0.48,
            bloom_knee: 0.34,
            bloom_gain: 0.68,
            vignette_strength: 0.36,
            saturation: 1.08,
            cool_shadow_tint: Vec3::new(0.94, 0.98, 1.05),
            ..PostFxConfig::default()
        };
        params.cutaway.enabled = false;

        let static_draws = [
            StaticMeshDraw {
                cast_shadows: false,
                allow_ray_cutaway: false,
                ..StaticMeshDraw::new(&self.scene.floor_mesh)
            },
            StaticMeshDraw {
                allow_ray_cutaway: false,
                ..StaticMeshDraw::new(&self.scene.letters_mesh)
            },
            StaticMeshDraw {
                allow_ray_cutaway: false,
                ..StaticMeshDraw::new(&self.scene.backdrop_mesh)
            },
        ];

        renderer.render_with_ui(
            &params,
            &self.lights_buf,
            &static_draws,
            &[],
            &[],
            &self.vfx,
            &self.ui,
        );
    }
}

fn main() {
    ascilith::run::<BannerApp>("ASCILITH — Hero Banner");
}
