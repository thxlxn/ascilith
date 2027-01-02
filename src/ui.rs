//! Post-ASCII crisp 2D overlay pass, dynamic `fontdue` glyph cache, and lightweight CRT widgets.
//!
//! All coordinates are in native screen pixels (`(0, 0)` at top-left) and text rasterization is
//! completely decoupled from the world ASCII pass's zoom-linked cell scale so HUD, terminal, and
//! wireframe elements stay crisp at fixed screen sizes regardless of camera zoom.

use crate::atlas::{load_font, FontSource};
use crate::input::InputState;
use bytemuck::{Pod, Zeroable};
use fontdue::Font;
use glam::{Vec2, Vec4};
use std::collections::HashMap;
use wgpu::util::DeviceExt;
use winit::keyboard::KeyCode;

const INITIAL_ATLAS_SIZE: u32 = 1024;
const MAX_ATLAS_SIZE: u32 = 4096;
const GLYPH_PAD: u32 = 1;
const MIN_TEXT_SIZE_PX: f32 = 4.0;
const MAX_TEXT_SIZE_PX: f32 = 256.0;
const GLYPH_ATLAS_TEX_ID: UiTextureId = UiTextureId(0);
const INITIAL_VERTEX_CAPACITY: usize = 1024;
const INITIAL_INDEX_CAPACITY: usize = 1536;
const DEFAULT_SCROLL_STEP_PX: f32 = 28.0;

/// Opaque handle referencing a texture registered with the 2D UI renderer
/// (custom RGBA texture or offscreen 3D preview target).
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub struct UiTextureId(pub(crate) u32);

impl UiTextureId {
    /// Raw internal slot index for diagnostic or serialization use.
    pub fn raw(self) -> u32 {
        self.0
    }
}

/// Axis-aligned rectangle in native screen pixels (`(0, 0)` at top-left).
#[derive(Copy, Clone, Debug, Default, PartialEq)]
pub struct UiRect {
    /// Top-left corner in screen pixels.
    pub min: Vec2,
    /// Bottom-right corner in screen pixels.
    pub max: Vec2,
}

impl UiRect {
    /// Creates a normalized rectangle ensuring `min <= max` component-wise.
    pub fn new(min: Vec2, max: Vec2) -> Self {
        Self {
            min: min.min(max),
            max: min.max(max),
        }
    }

    /// Creates a rectangle from a top-left position and non-negative size.
    pub fn from_pos_size(pos: Vec2, size: Vec2) -> Self {
        let s = size.max(Vec2::ZERO);
        Self {
            min: pos,
            max: pos + s,
        }
    }

    /// Width in pixels.
    pub fn width(self) -> f32 {
        (self.max.x - self.min.x).max(0.0)
    }

    /// Height in pixels.
    pub fn height(self) -> f32 {
        (self.max.y - self.min.y).max(0.0)
    }

    /// Dimensions `(width, height)` in pixels.
    pub fn size(self) -> Vec2 {
        Vec2::new(self.width(), self.height())
    }

    /// Geometric center of the rectangle.
    pub fn center(self) -> Vec2 {
        (self.min + self.max) * 0.5
    }

    /// Insets every edge by `pad` pixels, clamping cleanly if collapsed.
    pub fn shrink(self, pad: f32) -> Self {
        let p = pad.max(0.0);
        let lo = self.min + Vec2::splat(p);
        let hi = self.max - Vec2::splat(p);
        if lo.x >= hi.x || lo.y >= hi.y {
            let c = self.center();
            Self { min: c, max: c }
        } else {
            Self { min: lo, max: hi }
        }
    }

    /// Returns the overlapping region with `other`, or a zero-area rect if disjoint.
    pub fn intersect(self, other: Self) -> Self {
        let lo = self.min.max(other.min);
        let hi = self.max.min(other.max);
        if lo.x >= hi.x || lo.y >= hi.y {
            Self { min: lo, max: lo }
        } else {
            Self { min: lo, max: hi }
        }
    }

    /// Returns `true` if `pt` lies within the half-open bounds `[min, max)`.
    pub fn contains(self, pt: Vec2) -> bool {
        pt.x >= self.min.x && pt.x < self.max.x && pt.y >= self.min.y && pt.y < self.max.y
    }

    /// Returns `true` if either width or height is zero.
    pub fn is_empty(self) -> bool {
        self.max.x <= self.min.x || self.max.y <= self.min.y
    }
}

/// Visual styling for [`UiDrawList`]'s lightweight immediate-mode CRT widgets.
/// Colors are specified in sRGB `[0.0, 1.0]` RGBA.
#[derive(Clone, Debug)]
pub struct UiTheme {
    /// Translucent panel background fill.
    pub panel_bg: Vec4,
    /// Panel header strip fill.
    pub header_bg: Vec4,
    /// Standard border color.
    pub border: Vec4,
    /// Border color when a widget is focused.
    pub border_focus: Vec4,
    /// Primary readable foreground text color.
    pub text: Vec4,
    /// Dimmed label or placeholder text color.
    pub text_dim: Vec4,
    /// Secondary accent color (e.g. headers, indicators, cursor).
    pub accent: Vec4,
    /// Button fill when idle.
    pub button_bg: Vec4,
    /// Button fill when hovered.
    pub button_hover: Vec4,
    /// Button fill when actively pressed.
    pub button_active: Vec4,
    /// Text-field background fill.
    pub input_bg: Vec4,
    /// Scrollbar track fill.
    pub scroll_track: Vec4,
    /// Scrollbar thumb fill.
    pub scroll_thumb: Vec4,
    /// Default fixed text size in screen pixels (independent of world zoom).
    pub font_size: f32,
    /// Default border line width in screen pixels.
    pub border_thickness: f32,
    /// Default interior padding in screen pixels.
    pub padding: f32,
    /// Header bar height in screen pixels when a panel displays a title.
    pub header_height: f32,
    /// Vertical scrollbar width in screen pixels.
    pub scrollbar_width: f32,
}

impl Default for UiTheme {
    fn default() -> Self {
        Self {
            panel_bg: Vec4::new(0.035, 0.045, 0.058, 0.88),
            header_bg: Vec4::new(0.060, 0.088, 0.112, 0.94),
            border: Vec4::new(0.18, 0.56, 0.62, 0.82),
            border_focus: Vec4::new(0.42, 0.95, 0.92, 0.98),
            text: Vec4::new(0.84, 0.96, 0.94, 1.0),
            text_dim: Vec4::new(0.44, 0.58, 0.62, 0.92),
            accent: Vec4::new(0.95, 0.68, 0.24, 1.0),
            button_bg: Vec4::new(0.075, 0.11, 0.135, 0.92),
            button_hover: Vec4::new(0.11, 0.22, 0.26, 0.96),
            button_active: Vec4::new(0.20, 0.44, 0.48, 0.98),
            input_bg: Vec4::new(0.02, 0.03, 0.04, 0.96),
            scroll_track: Vec4::new(0.05, 0.07, 0.09, 0.72),
            scroll_thumb: Vec4::new(0.26, 0.68, 0.74, 0.85),
            font_size: 14.0,
            border_thickness: 1.0,
            padding: 8.0,
            header_height: 24.0,
            scrollbar_width: 6.0,
        }
    }
}

/// Interaction flags returned by [`UiDrawList::text_field`].
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct UiTextFieldOutput {
    /// `true` if the text buffer was modified this frame.
    pub changed: bool,
    /// `true` if the user pressed `Enter` while the field was focused.
    pub submitted: bool,
}

#[derive(Copy, Clone, Debug)]
enum UiCommandKind {
    Rect {
        min: Vec2,
        max: Vec2,
        color: Vec4,
    },
    Line {
        a: Vec2,
        b: Vec2,
        thickness: f32,
        color: Vec4,
    },
    TexturedRect {
        min: Vec2,
        max: Vec2,
        texture_id: UiTextureId,
        uv_min: Vec2,
        uv_max: Vec2,
        tint: Vec4,
    },
    Text {
        pos: Vec2,
        size_px: f32,
        color: Vec4,
        text_start: usize,
        text_len: usize,
    },
}

#[derive(Copy, Clone, Debug)]
struct UiCommand {
    clip: Option<UiRect>,
    kind: UiCommandKind,
}

/// Reusable per-frame immediate-mode 2D draw list rendered in crisp native resolution
/// after the ASCII and bloom/ACES composite passes.
///
/// Colors are specified in sRGB `[0.0, 1.0]` RGBA and converted automatically when
/// rendering to an sRGB swapchain target.
#[derive(Clone, Debug, Default)]
pub struct UiDrawList {
    commands: Vec<UiCommand>,
    text_arena: String,
    clip_stack: Vec<UiRect>,
}

impl UiDrawList {
    /// Creates an empty draw list.
    pub fn new() -> Self {
        Self::default()
    }

    /// Creates an empty draw list with pre-allocated command and text capacities.
    pub fn with_capacity(commands: usize, text_bytes: usize) -> Self {
        Self {
            commands: Vec::with_capacity(commands),
            text_arena: String::with_capacity(text_bytes),
            clip_stack: Vec::with_capacity(8),
        }
    }

    /// Clears all queued primitives and clip state while retaining heap capacity.
    pub fn clear(&mut self) {
        self.commands.clear();
        self.text_arena.clear();
        self.clip_stack.clear();
    }

    /// Returns `true` if no commands have been queued for this frame.
    pub fn is_empty(&self) -> bool {
        self.commands.is_empty()
    }

    /// Returns the number of queued draw commands.
    pub fn command_count(&self) -> usize {
        self.commands.len()
    }

    /// Returns the currently active scissor clip rectangle, if any.
    pub fn current_clip(&self) -> Option<UiRect> {
        self.clip_stack.last().copied()
    }

    /// Pushes a scissor clip rectangle intersected with any enclosing clip rectangle.
    pub fn push_clip(&mut self, min: Vec2, max: Vec2) {
        let next = UiRect::new(min, max);
        let merged = match self.clip_stack.last().copied() {
            Some(parent) => parent.intersect(next),
            None => next,
        };
        self.clip_stack.push(merged);
    }

    /// Pops the most recently pushed scissor clip rectangle.
    pub fn pop_clip(&mut self) {
        self.clip_stack.pop();
    }

    fn is_clipped_out(&self) -> bool {
        self.clip_stack.last().is_some_and(|c| c.is_empty())
    }

    /// Draws a filled axis-aligned rectangle.
    pub fn rect(&mut self, min: Vec2, max: Vec2, color: Vec4) {
        if color.w <= 0.001 || self.is_clipped_out() {
            return;
        }
        let r = UiRect::new(min, max);
        if r.is_empty() {
            return;
        }
        self.commands.push(UiCommand {
            clip: self.current_clip(),
            kind: UiCommandKind::Rect {
                min: r.min,
                max: r.max,
                color,
            },
        });
    }

    /// Draws a hollow rectangle outline using four non-overlapping edges so translucent
    /// borders remain uniform at corners.
    pub fn rect_outline(&mut self, min: Vec2, max: Vec2, thickness: f32, color: Vec4) {
        if color.w <= 0.001 || thickness <= 0.0 || self.is_clipped_out() {
            return;
        }
        let r = UiRect::new(min, max);
        if r.is_empty() {
            return;
        }
        let t = thickness.max(1.0).min(r.width() * 0.5).min(r.height() * 0.5);
        // Top and bottom span full width; left and right fill strictly between them.
        self.rect(r.min, Vec2::new(r.max.x, r.min.y + t), color);
        self.rect(Vec2::new(r.min.x, r.max.y - t), r.max, color);
        if r.height() > t * 2.0 {
            self.rect(
                Vec2::new(r.min.x, r.min.y + t),
                Vec2::new(r.min.x + t, r.max.y - t),
                color,
            );
            self.rect(
                Vec2::new(r.max.x - t, r.min.y + t),
                Vec2::new(r.max.x, r.max.y - t),
                color,
            );
        }
    }

    /// Draws a straight line segment with pixel-snapped crispness for wireframes, grids,
    /// and reticles. Sub-pixel widths (`0 < thickness < 1`) are rendered at 1px width with
    /// proportionally attenuated alpha.
    pub fn line(&mut self, a: Vec2, b: Vec2, thickness: f32, color: Vec4) {
        if color.w <= 0.001 || thickness <= 0.0 || self.is_clipped_out() {
            return;
        }
        if (b - a).length_squared() < 1e-4 {
            return;
        }
        self.commands.push(UiCommand {
            clip: self.current_clip(),
            kind: UiCommandKind::Line {
                a,
                b,
                thickness,
                color,
            },
        });
    }

    /// Draws a textured quad referencing a registered [`UiTextureId`] (such as a minimap,
    /// icon, or offscreen 3D preview target) multiplied by `tint`.
    pub fn textured_rect(
        &mut self,
        min: Vec2,
        max: Vec2,
        texture_id: UiTextureId,
        uv_min: Vec2,
        uv_max: Vec2,
        tint: Vec4,
    ) {
        if tint.w <= 0.001 || self.is_clipped_out() {
            return;
        }
        let r = UiRect::new(min, max);
        if r.is_empty() {
            return;
        }
        self.commands.push(UiCommand {
            clip: self.current_clip(),
            kind: UiCommandKind::TexturedRect {
                min: r.min,
                max: r.max,
                texture_id,
                uv_min,
                uv_max,
                tint,
            },
        });
    }

    /// Draws crisp monospace text anchored at top-left pixel position `pos` at a fixed
    /// logical size `size_px` (completely independent of world camera zoom or ASCII cell size).
    /// Supports ASCII, Latin Extended, and Cyrillic glyphs via the dynamic `fontdue` cache.
    pub fn text(&mut self, pos: Vec2, size_px: f32, color: Vec4, text: &str) {
        if text.is_empty() || color.w <= 0.001 || self.is_clipped_out() {
            return;
        }
        let start = self.text_arena.len();
        self.text_arena.push_str(text);
        self.commands.push(UiCommand {
            clip: self.current_clip(),
            kind: UiCommandKind::Text {
                pos,
                size_px: size_px.clamp(MIN_TEXT_SIZE_PX, MAX_TEXT_SIZE_PX),
                color,
                text_start: start,
                text_len: text.len(),
            },
        });
    }

    /// Draws a framed CRT panel with an optional header bar and returns the padded content area.
    pub fn panel(&mut self, rect: UiRect, title: Option<&str>, theme: &UiTheme) -> UiRect {
        self.rect(rect.min, rect.max, theme.panel_bg);
        self.rect_outline(rect.min, rect.max, theme.border_thickness, theme.border);

        let mut body_top = rect.min.y;
        if let Some(title) = title {
            let hdr_h = theme.header_height.min(rect.height());
            let hdr = UiRect::from_pos_size(rect.min, Vec2::new(rect.width(), hdr_h));
            self.rect(hdr.min, hdr.max, theme.header_bg);
            self.line(
                Vec2::new(hdr.min.x, hdr.max.y),
                hdr.max,
                theme.border_thickness,
                theme.border,
            );
            let text_y = hdr.min.y + ((hdr_h - theme.font_size) * 0.5).max(0.0);
            self.push_clip(hdr.min, hdr.max);
            self.text(
                Vec2::new(hdr.min.x + theme.padding, text_y),
                theme.font_size,
                theme.accent,
                title,
            );
            self.pop_clip();
            body_top = hdr.max.y;
        }

        UiRect::new(Vec2::new(rect.min.x, body_top), rect.max).shrink(theme.padding)
    }

    fn pointer_in_rect(&self, rect: UiRect, input: &InputState) -> bool {
        let Some(cursor) = input.cursor_pos() else {
            return false;
        };
        let hit = match self.current_clip() {
            Some(clip) => rect.intersect(clip),
            None => rect,
        };
        !hit.is_empty() && hit.contains(cursor)
    }

    /// Immediate-mode clickable button with hover/press feedback. Returns `true` on left click.
    pub fn button(
        &mut self,
        rect: UiRect,
        label: &str,
        input: &InputState,
        theme: &UiTheme,
    ) -> bool {
        let hovered = self.pointer_in_rect(rect, input);
        let held = hovered && input.mouse_held(winit::event::MouseButton::Left);
        let clicked = hovered && input.mouse_pressed(winit::event::MouseButton::Left);

        let bg = if held {
            theme.button_active
        } else if hovered {
            theme.button_hover
        } else {
            theme.button_bg
        };
        let border = if hovered {
            theme.border_focus
        } else {
            theme.border
        };

        self.rect(rect.min, rect.max, bg);
        self.rect_outline(rect.min, rect.max, theme.border_thickness, border);

        let est_w = approx_mono_text_width(label, theme.font_size);
        let tx = (rect.min.x + (rect.width() - est_w) * 0.5).max(rect.min.x + 4.0);
        let ty = rect.min.y + ((rect.height() - theme.font_size) * 0.5).max(0.0);
        self.push_clip(rect.min, rect.max);
        self.text(Vec2::new(tx, ty), theme.font_size, theme.text, label);
        self.pop_clip();

        clicked
    }

    /// Clipped scrollable container responding to mouse wheel input when hovered.
    ///
    /// Passes the inner content rectangle (minus scrollbar space if overflowing) and the
    /// clamped vertical scroll offset in pixels to `add_contents`.
    pub fn scroll_area<R>(
        &mut self,
        rect: UiRect,
        content_height: f32,
        scroll_offset: &mut f32,
        input: &InputState,
        theme: &UiTheme,
        add_contents: impl FnOnce(&mut Self, UiRect, f32) -> R,
    ) -> R {
        let max_scroll = (content_height - rect.height()).max(0.0);
        if self.pointer_in_rect(rect, input) {
            let wheel = input.scroll_delta();
            if wheel.abs() > 0.0 {
                *scroll_offset -= wheel * DEFAULT_SCROLL_STEP_PX;
            }
        }
        *scroll_offset = scroll_offset.clamp(0.0, max_scroll);

        let has_bar = max_scroll > 0.5;
        let bar_w = if has_bar {
            theme.scrollbar_width + 2.0
        } else {
            0.0
        };
        let content_rect = UiRect::new(
            rect.min,
            Vec2::new((rect.max.x - bar_w).max(rect.min.x), rect.max.y),
        );

        self.push_clip(content_rect.min, content_rect.max);
        let out = add_contents(self, content_rect, *scroll_offset);
        self.pop_clip();

        if has_bar && rect.width() > theme.scrollbar_width {
            let track_min = Vec2::new(rect.max.x - theme.scrollbar_width, rect.min.y);
            let track_max = rect.max;
            self.rect(track_min, track_max, theme.scroll_track);

            let view_frac = (rect.height() / content_height.max(1.0)).clamp(0.08, 1.0);
            let thumb_h = (rect.height() * view_frac).max(12.0).min(rect.height());
            let travel = (rect.height() - thumb_h).max(0.0);
            let t = if max_scroll > 0.0 {
                *scroll_offset / max_scroll
            } else {
                0.0
            };
            let ty = rect.min.y + travel * t;
            self.rect(
                Vec2::new(track_min.x, ty),
                Vec2::new(track_max.x, ty + thumb_h),
                theme.scroll_thumb,
            );
        }

        out
    }

    /// Lightweight single-line immediate-mode text input field backed by [`InputState`].
    pub fn text_field(
        &mut self,
        rect: UiRect,
        buffer: &mut String,
        focused: &mut bool,
        placeholder: &str,
        input: &InputState,
        theme: &UiTheme,
    ) -> UiTextFieldOutput {
        let mut out = UiTextFieldOutput::default();
        let hovered = self.pointer_in_rect(rect, input);
        if input.mouse_pressed(winit::event::MouseButton::Left) {
            *focused = hovered;
        }

        if *focused {
            if input.key_pressed(KeyCode::Escape) {
                *focused = false;
            } else {
                let incoming = input.text_input();
                if !incoming.is_empty() {
                    buffer.push_str(incoming);
                    out.changed = true;
                }
                if input.key_pressed_or_repeated(KeyCode::Backspace) && buffer.pop().is_some() {
                    out.changed = true;
                }
                if input.key_pressed(KeyCode::Enter) {
                    out.submitted = true;
                }
            }
        }

        let border = if *focused {
            theme.border_focus
        } else {
            theme.border
        };
        self.rect(rect.min, rect.max, theme.input_bg);
        self.rect_outline(rect.min, rect.max, theme.border_thickness, border);

        let inner = rect.shrink(4.0);
        let text_y = rect.min.y + ((rect.height() - theme.font_size) * 0.5).max(0.0);
        let (display, color) = if buffer.is_empty() && !*focused {
            (placeholder, theme.text_dim)
        } else {
            (buffer.as_str(), theme.text)
        };

        self.push_clip(inner.min, inner.max);
        let est_w = approx_mono_text_width(display, theme.font_size);
        let scroll_x = (est_w + 8.0 - inner.width()).max(0.0);
        let text_x = inner.min.x - scroll_x;
        self.text(Vec2::new(text_x, text_y), theme.font_size, color, display);
        if *focused {
            let caret_x = (text_x + est_w + 1.0).min(inner.max.x - 2.0);
            self.rect(
                Vec2::new(caret_x, text_y),
                Vec2::new(caret_x + 2.0, text_y + theme.font_size),
                theme.accent,
            );
        }
        self.pop_clip();

        out
    }
}

fn approx_mono_text_width(text: &str, size_px: f32) -> f32 {
    let char_w = size_px * 0.56;
    let max_line = text
        .lines()
        .map(|l| l.chars().count())
        .max()
        .unwrap_or(0);
    max_line as f32 * char_w
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
pub(crate) struct UiUniforms {
    pub screen_size: [f32; 2],
    pub target_is_srgb: u32,
    pub pad0: u32,
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
pub(crate) struct UiVertex {
    pub pos: [f32; 2],
    pub uv: [f32; 2],
    pub color: [f32; 4],
    pub mode: u32,
}

impl UiVertex {
    pub const LAYOUT: wgpu::VertexBufferLayout<'static> = wgpu::VertexBufferLayout {
        array_stride: size_of::<Self>() as wgpu::BufferAddress,
        step_mode: wgpu::VertexStepMode::Vertex,
        attributes: &wgpu::vertex_attr_array![
            0 => Float32x2,
            1 => Float32x2,
            2 => Float32x4,
            3 => Uint32,
        ],
    };
}

#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
struct GlyphKey {
    ch: char,
    size_half_px: u16,
}

#[derive(Copy, Clone, Debug)]
struct CachedGlyph {
    atlas_x: u32,
    atlas_y: u32,
    width: u32,
    height: u32,
    xmin: i32,
    ymin: i32,
    advance: f32,
}

struct UiGlyphAtlas {
    font: Font,
    width: u32,
    height: u32,
    pixels: Vec<u8>,
    shelf_x: u32,
    shelf_y: u32,
    shelf_h: u32,
    glyphs: HashMap<GlyphKey, CachedGlyph>,
    dirty_min_y: u32,
    dirty_max_y: u32,
    resized: bool,
}

impl UiGlyphAtlas {
    fn new(font: Font) -> Self {
        let size = INITIAL_ATLAS_SIZE;
        Self {
            font,
            width: size,
            height: size,
            pixels: vec![0u8; (size * size) as usize],
            shelf_x: GLYPH_PAD,
            shelf_y: GLYPH_PAD,
            shelf_h: 0,
            glyphs: HashMap::with_capacity(256),
            dirty_min_y: 0,
            dirty_max_y: 0,
            resized: false,
        }
    }

    fn set_font(&mut self, font: Font) {
        self.font = font;
        self.pixels.fill(0);
        self.shelf_x = GLYPH_PAD;
        self.shelf_y = GLYPH_PAD;
        self.shelf_h = 0;
        self.glyphs.clear();
        self.dirty_min_y = 0;
        self.dirty_max_y = self.height;
    }

    fn quantize_size(size_px: f32) -> (u16, f32) {
        let clamped = size_px.clamp(MIN_TEXT_SIZE_PX, MAX_TEXT_SIZE_PX);
        let key = (clamped * 2.0).round().max(1.0) as u16;
        (key, key as f32 * 0.5)
    }

    fn grow(&mut self) -> bool {
        if self.width >= MAX_ATLAS_SIZE && self.height >= MAX_ATLAS_SIZE {
            return false;
        }
        let new_w = (self.width * 2).min(MAX_ATLAS_SIZE);
        let new_h = (self.height * 2).min(MAX_ATLAS_SIZE);
        let mut next = vec![0u8; (new_w * new_h) as usize];
        for y in 0..self.height as usize {
            let src = y * self.width as usize;
            let dst = y * new_w as usize;
            next[dst..dst + self.width as usize].copy_from_slice(&self.pixels[src..src + self.width as usize]);
        }
        self.pixels = next;
        self.width = new_w;
        self.height = new_h;
        self.dirty_min_y = 0;
        self.dirty_max_y = new_h;
        self.resized = true;
        true
    }

    fn ensure_glyph(&mut self, ch: char, size_px: f32) -> CachedGlyph {
        let (size_half_px, raster_size) = Self::quantize_size(size_px);
        let key = GlyphKey { ch, size_half_px };
        if let Some(&cached) = self.glyphs.get(&key) {
            return cached;
        }

        let (metrics, bitmap) = self.font.rasterize(ch, raster_size);
        let gw = metrics.width as u32;
        let gh = metrics.height as u32;

        if gw == 0 || gh == 0 {
            let entry = CachedGlyph {
                atlas_x: 0,
                atlas_y: 0,
                width: 0,
                height: 0,
                xmin: metrics.xmin,
                ymin: metrics.ymin,
                advance: metrics.advance_width,
            };
            self.glyphs.insert(key, entry);
            return entry;
        }

        let (ax, ay) = loop {
            if self.shelf_x + gw + GLYPH_PAD <= self.width
                && self.shelf_y + gh + GLYPH_PAD <= self.height
            {
                break (self.shelf_x, self.shelf_y);
            }
            if self.shelf_x > GLYPH_PAD
                && self.shelf_y + self.shelf_h + GLYPH_PAD + gh + GLYPH_PAD <= self.height
                && GLYPH_PAD + gw + GLYPH_PAD <= self.width
            {
                self.shelf_x = GLYPH_PAD;
                self.shelf_y += self.shelf_h + GLYPH_PAD;
                self.shelf_h = 0;
                break (self.shelf_x, self.shelf_y);
            }
            if !self.grow() {
                // Atlas maxed out: degrade gracefully to blank advance without crashing.
                let entry = CachedGlyph {
                    atlas_x: 0,
                    atlas_y: 0,
                    width: 0,
                    height: 0,
                    xmin: metrics.xmin,
                    ymin: metrics.ymin,
                    advance: metrics.advance_width,
                };
                self.glyphs.insert(key, entry);
                return entry;
            }
        };

        for gy in 0..gh {
            let dst_row = (ay + gy) * self.width + ax;
            let src_row = gy * gw;
            self.pixels[dst_row as usize..(dst_row + gw) as usize]
                .copy_from_slice(&bitmap[src_row as usize..(src_row + gw) as usize]);
        }

        self.shelf_x = ax + gw + GLYPH_PAD;
        self.shelf_h = self.shelf_h.max(gh);
        let y0 = ay;
        let y1 = ay + gh;
        if self.dirty_max_y <= self.dirty_min_y {
            self.dirty_min_y = y0;
            self.dirty_max_y = y1;
        } else {
            self.dirty_min_y = self.dirty_min_y.min(y0);
            self.dirty_max_y = self.dirty_max_y.max(y1);
        }

        let entry = CachedGlyph {
            atlas_x: ax,
            atlas_y: ay,
            width: gw,
            height: gh,
            xmin: metrics.xmin,
            ymin: metrics.ymin,
            advance: metrics.advance_width,
        };
        self.glyphs.insert(key, entry);
        entry
    }

    fn line_height(&self, size_px: f32) -> (f32, f32) {
        let (_, raster_size) = Self::quantize_size(size_px);
        if let Some(lm) = self.font.horizontal_line_metrics(raster_size) {
            (lm.ascent, lm.new_line_size.max(raster_size))
        } else {
            (raster_size * 0.8, raster_size * 1.2)
        }
    }

    fn measure_text(&self, size_px: f32, text: &str) -> Vec2 {
        let (_, raster_size) = Self::quantize_size(size_px);
        let (_, line_h) = self.line_height(raster_size);
        let mut max_w = 0.0_f32;
        let mut cur_w = 0.0_f32;
        let mut lines = 1usize;

        for ch in text.chars() {
            if ch == '\n' {
                max_w = max_w.max(cur_w);
                cur_w = 0.0;
                lines += 1;
                continue;
            }
            if ch == '\r' {
                continue;
            }
            cur_w += self.font.metrics(ch, raster_size).advance_width;
        }
        max_w = max_w.max(cur_w);
        Vec2::new(max_w, lines as f32 * line_h)
    }

    #[cfg(test)]
    fn cached_count(&self) -> usize {
        self.glyphs.len()
    }
}

pub(crate) struct UiBatch {
    pub index_start: u32,
    pub index_count: u32,
    pub texture_id: UiTextureId,
    pub clip: Option<UiRect>,
}

struct RegisteredTexture {
    _texture: Option<wgpu::Texture>,
    view: wgpu::TextureView,
    bind_group: wgpu::BindGroup,
    size: (u32, u32),
    format: wgpu::TextureFormat,
}

fn create_ui_bind_group(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    uniform_buffer: &wgpu::Buffer,
    view: &wgpu::TextureView,
    sampler: &wgpu::Sampler,
    label: &str,
) -> wgpu::BindGroup {
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some(label),
        layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: uniform_buffer.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: wgpu::BindingResource::TextureView(view),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: wgpu::BindingResource::Sampler(sampler),
            },
        ],
    })
}

fn create_glyph_texture(
    device: &wgpu::Device,
    width: u32,
    height: u32,
) -> (wgpu::Texture, wgpu::TextureView) {
    let tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("ui_glyph_atlas"),
        size: wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::R8Unorm,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
        texture_binding_view_dimension: None,
    });
    let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
    (tex, view)
}

fn is_srgb_format(format: wgpu::TextureFormat) -> bool {
    matches!(
        format,
        wgpu::TextureFormat::Rgba8UnormSrgb | wgpu::TextureFormat::Bgra8UnormSrgb
    )
}

pub(crate) struct UiRenderer {
    atlas: UiGlyphAtlas,
    uniform_buffer: wgpu::Buffer,
    glyph_sampler: wgpu::Sampler,
    linear_sampler: wgpu::Sampler,
    textures: Vec<RegisteredTexture>,
    vertex_buffer: wgpu::Buffer,
    vertex_capacity: usize,
    index_buffer: wgpu::Buffer,
    index_capacity: usize,
    vertices: Vec<UiVertex>,
    indices: Vec<u32>,
    batches: Vec<UiBatch>,
    surface_format: wgpu::TextureFormat,
}

impl UiRenderer {
    pub fn new(
        device: &wgpu::Device,
        ui_bgl: &wgpu::BindGroupLayout,
        font: Font,
        surface_format: wgpu::TextureFormat,
        viewport_size: (u32, u32),
    ) -> Self {
        let initial_uni = UiUniforms {
            screen_size: [viewport_size.0.max(1) as f32, viewport_size.1.max(1) as f32],
            target_is_srgb: u32::from(is_srgb_format(surface_format)),
            pad0: 0,
        };
        let uniform_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("ui_uniforms"),
            contents: bytemuck::bytes_of(&initial_uni),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });

        let glyph_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("ui_glyph_sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Nearest,
            min_filter: wgpu::FilterMode::Nearest,
            ..Default::default()
        });
        let linear_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("ui_linear_sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });

        let atlas = UiGlyphAtlas::new(font);
        let (atlas_tex, atlas_view) = create_glyph_texture(device, atlas.width, atlas.height);
        let atlas_bg = create_ui_bind_group(
            device,
            ui_bgl,
            &uniform_buffer,
            &atlas_view,
            &glyph_sampler,
            "ui_glyph_atlas_bg",
        );

        let textures = vec![RegisteredTexture {
            _texture: Some(atlas_tex),
            view: atlas_view,
            bind_group: atlas_bg,
            size: (atlas.width, atlas.height),
            format: wgpu::TextureFormat::R8Unorm,
        }];

        let vertex_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("ui_vertices"),
            size: (INITIAL_VERTEX_CAPACITY * size_of::<UiVertex>()) as wgpu::BufferAddress,
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let index_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("ui_indices"),
            size: (INITIAL_INDEX_CAPACITY * size_of::<u32>()) as wgpu::BufferAddress,
            usage: wgpu::BufferUsages::INDEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        Self {
            atlas,
            uniform_buffer,
            glyph_sampler,
            linear_sampler,
            textures,
            vertex_buffer,
            vertex_capacity: INITIAL_VERTEX_CAPACITY,
            index_buffer,
            index_capacity: INITIAL_INDEX_CAPACITY,
            vertices: Vec::with_capacity(INITIAL_VERTEX_CAPACITY),
            indices: Vec::with_capacity(INITIAL_INDEX_CAPACITY),
            batches: Vec::with_capacity(16),
            surface_format,
        }
    }

    pub fn set_font(&mut self, source: FontSource<'_>) -> Result<(), String> {
        let font = load_font(source)?;
        self.atlas.set_font(font);
        Ok(())
    }

    pub fn measure_text_scaled(&self, size_px: f32, text: &str, pixels_per_point: f32) -> Vec2 {
        let ppp = if pixels_per_point.is_finite() {
            pixels_per_point.clamp(0.5, 4.0)
        } else {
            1.0
        };
        let phys_size = (size_px * ppp).clamp(MIN_TEXT_SIZE_PX, MAX_TEXT_SIZE_PX);
        self.atlas.measure_text(phys_size, text) / ppp
    }

    #[allow(clippy::too_many_arguments)]
    pub fn register_rgba_texture(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        ui_bgl: &wgpu::BindGroupLayout,
        label: &str,
        width: u32,
        height: u32,
        rgba: &[u8],
    ) -> UiTextureId {
        let w = width.max(1);
        let h = height.max(1);
        let format = if is_srgb_format(self.surface_format) {
            wgpu::TextureFormat::Rgba8UnormSrgb
        } else {
            wgpu::TextureFormat::Rgba8Unorm
        };
        let size = wgpu::Extent3d {
            width: w,
            height: h,
            depth_or_array_layers: 1,
        };
        let tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some(label),
            size,
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        if rgba.len() >= (w * h * 4) as usize {
            queue.write_texture(
                wgpu::TexelCopyTextureInfo {
                    texture: &tex,
                    mip_level: 0,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::All,
                },
                &rgba[..(w * h * 4) as usize],
                wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(4 * w),
                    rows_per_image: Some(h),
                },
                size,
            );
        }
        let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
        let bind_group = create_ui_bind_group(
            device,
            ui_bgl,
            &self.uniform_buffer,
            &view,
            &self.linear_sampler,
            label,
        );
        let id = UiTextureId(self.textures.len() as u32);
        self.textures.push(RegisteredTexture {
            _texture: Some(tex),
            view,
            bind_group,
            size: (w, h),
            format,
        });
        id
    }

    pub fn update_rgba_texture(
        &self,
        queue: &wgpu::Queue,
        id: UiTextureId,
        rgba: &[u8],
    ) -> Result<(), String> {
        if id == GLYPH_ATLAS_TEX_ID {
            return Err("Cannot overwrite internal UI glyph atlas texture".to_string());
        }
        let Some(entry) = self.textures.get(id.0 as usize) else {
            return Err(format!("Unknown UiTextureId({})", id.0));
        };
        let Some(tex) = entry._texture.as_ref() else {
            return Err(format!(
                "UiTextureId({}) is an external render target and cannot accept RGBA uploads",
                id.0
            ));
        };
        let (w, h) = entry.size;
        let expected = (w * h * 4) as usize;
        if rgba.len() != expected {
            return Err(format!(
                "Expected {expected} bytes for {w}x{h} RGBA texture, got {}",
                rgba.len()
            ));
        }
        let _ = entry.format;
        let size = wgpu::Extent3d {
            width: w,
            height: h,
            depth_or_array_layers: 1,
        };
        queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            rgba,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(4 * w),
                rows_per_image: Some(h),
            },
            size,
        );
        Ok(())
    }

    pub fn register_external_view(
        &mut self,
        device: &wgpu::Device,
        ui_bgl: &wgpu::BindGroupLayout,
        label: &str,
        view: wgpu::TextureView,
        size: (u32, u32),
        format: wgpu::TextureFormat,
    ) -> UiTextureId {
        let bind_group = create_ui_bind_group(
            device,
            ui_bgl,
            &self.uniform_buffer,
            &view,
            &self.linear_sampler,
            label,
        );
        let id = UiTextureId(self.textures.len() as u32);
        self.textures.push(RegisteredTexture {
            _texture: None,
            view,
            bind_group,
            size,
            format,
        });
        id
    }

    #[allow(clippy::too_many_arguments)]
    pub fn update_external_view(
        &mut self,
        device: &wgpu::Device,
        ui_bgl: &wgpu::BindGroupLayout,
        id: UiTextureId,
        label: &str,
        view: wgpu::TextureView,
        size: (u32, u32),
        format: wgpu::TextureFormat,
    ) {
        if let Some(slot) = self.textures.get_mut(id.0 as usize) {
            let bind_group = create_ui_bind_group(
                device,
                ui_bgl,
                &self.uniform_buffer,
                &view,
                &self.linear_sampler,
                label,
            );
            slot.view = view;
            slot.bind_group = bind_group;
            slot.size = size;
            slot.format = format;
        }
    }

    fn flush_atlas(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        ui_bgl: &wgpu::BindGroupLayout,
    ) {
        if self.atlas.resized {
            let (tex, view) = create_glyph_texture(device, self.atlas.width, self.atlas.height);
            let bg = create_ui_bind_group(
                device,
                ui_bgl,
                &self.uniform_buffer,
                &view,
                &self.glyph_sampler,
                "ui_glyph_atlas_bg",
            );
            self.textures[0] = RegisteredTexture {
                _texture: Some(tex),
                view,
                bind_group: bg,
                size: (self.atlas.width, self.atlas.height),
                format: wgpu::TextureFormat::R8Unorm,
            };
            self.atlas.resized = false;
            self.atlas.dirty_min_y = 0;
            self.atlas.dirty_max_y = self.atlas.height;
        }

        if self.atlas.dirty_max_y <= self.atlas.dirty_min_y {
            return;
        }
        let y0 = self.atlas.dirty_min_y.min(self.atlas.height);
        let y1 = self.atlas.dirty_max_y.min(self.atlas.height);
        let rows = y1 - y0;
        if rows == 0 {
            return;
        }
        let w = self.atlas.width;
        let offset_px = (y0 * w) as usize;
        let len_px = (rows * w) as usize;
        if let Some(tex) = self.textures[0]._texture.as_ref() {
            queue.write_texture(
                wgpu::TexelCopyTextureInfo {
                    texture: tex,
                    mip_level: 0,
                    origin: wgpu::Origin3d { x: 0, y: y0, z: 0 },
                    aspect: wgpu::TextureAspect::All,
                },
                &self.atlas.pixels[offset_px..offset_px + len_px],
                wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(w),
                    rows_per_image: Some(rows),
                },
                wgpu::Extent3d {
                    width: w,
                    height: rows,
                    depth_or_array_layers: 1,
                },
            );
        }
        self.atlas.dirty_min_y = 0;
        self.atlas.dirty_max_y = 0;
    }

    #[allow(clippy::too_many_arguments)]
    fn push_quad(
        vertices: &mut Vec<UiVertex>,
        indices: &mut Vec<u32>,
        p0: Vec2,
        p1: Vec2,
        p2: Vec2,
        p3: Vec2,
        uv0: Vec2,
        uv1: Vec2,
        uv2: Vec2,
        uv3: Vec2,
        color: Vec4,
        mode: u32,
    ) {
        let base = vertices.len() as u32;
        let c = color.to_array();
        vertices.push(UiVertex {
            pos: p0.to_array(),
            uv: uv0.to_array(),
            color: c,
            mode,
        });
        vertices.push(UiVertex {
            pos: p1.to_array(),
            uv: uv1.to_array(),
            color: c,
            mode,
        });
        vertices.push(UiVertex {
            pos: p2.to_array(),
            uv: uv2.to_array(),
            color: c,
            mode,
        });
        vertices.push(UiVertex {
            pos: p3.to_array(),
            uv: uv3.to_array(),
            color: c,
            mode,
        });
        indices.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
    }

    fn push_batch(
        batches: &mut Vec<UiBatch>,
        texture_id: UiTextureId,
        clip: Option<UiRect>,
        start: u32,
        end: u32,
    ) {
        let count = end - start;
        if count == 0 {
            return;
        }
        if let Some(last) = batches.last_mut()
            && last.texture_id == texture_id
            && last.clip == clip
            && last.index_start + last.index_count == start
        {
            last.index_count += count;
            return;
        }
        batches.push(UiBatch {
            index_start: start,
            index_count: count,
            texture_id,
            clip,
        });
    }

    #[allow(clippy::too_many_arguments)]
    pub fn prepare(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        ui_bgl: &wgpu::BindGroupLayout,
        draw_list: &UiDrawList,
        surface_size: (u32, u32),
        surface_format: wgpu::TextureFormat,
        pixels_per_point: f32,
    ) {
        self.surface_format = surface_format;
        self.vertices.clear();
        self.indices.clear();
        self.batches.clear();
        if draw_list.commands.is_empty() {
            return;
        }

        let ppp = if pixels_per_point.is_finite() {
            pixels_per_point.clamp(0.5, 4.0)
        } else {
            1.0
        };

        let uni = UiUniforms {
            screen_size: [surface_size.0.max(1) as f32, surface_size.1.max(1) as f32],
            target_is_srgb: u32::from(is_srgb_format(surface_format)),
            pad0: 0,
        };
        queue.write_buffer(&self.uniform_buffer, 0, bytemuck::bytes_of(&uni));

        // Pass 1: ensure every referenced glyph is packed into the atlas at native physical size
        // before computing UVs (avoids stale UVs if the atlas doubles in size mid-frame).
        for cmd in &draw_list.commands {
            if let UiCommandKind::Text {
                size_px,
                text_start,
                text_len,
                ..
            } = cmd.kind
            {
                let phys_size = (size_px * ppp).clamp(MIN_TEXT_SIZE_PX, MAX_TEXT_SIZE_PX);
                let text = &draw_list.text_arena[text_start..text_start + text_len];
                for ch in text.chars() {
                    if ch != '\n' && ch != '\r' {
                        self.atlas.ensure_glyph(ch, phys_size);
                    }
                }
            }
        }
        self.flush_atlas(device, queue, ui_bgl);

        let inv_aw = 1.0 / self.atlas.width.max(1) as f32;
        let inv_ah = 1.0 / self.atlas.height.max(1) as f32;
        let tex_count = self.textures.len();

        // Pass 2: emit physical-pixel vertices & coalesced batches in strict painter's order.
        for cmd in &draw_list.commands {
            let idx_start = self.indices.len() as u32;
            let scaled_clip = cmd.clip.map(|r| UiRect::new(r.min * ppp, r.max * ppp));
            match cmd.kind {
                UiCommandKind::Rect { min, max, color } => {
                    let x0 = (min.x * ppp).round();
                    let y0 = (min.y * ppp).round();
                    let mut x1 = (max.x * ppp).round();
                    let mut y1 = (max.y * ppp).round();
                    if max.x > min.x && x1 <= x0 {
                        x1 = x0 + 1.0;
                    }
                    if max.y > min.y && y1 <= y0 {
                        y1 = y0 + 1.0;
                    }
                    if x1 <= x0 || y1 <= y0 {
                        continue;
                    }
                    Self::push_quad(
                        &mut self.vertices,
                        &mut self.indices,
                        Vec2::new(x0, y0),
                        Vec2::new(x1, y0),
                        Vec2::new(x1, y1),
                        Vec2::new(x0, y1),
                        Vec2::ZERO,
                        Vec2::ZERO,
                        Vec2::ZERO,
                        Vec2::ZERO,
                        color,
                        0,
                    );
                    let idx_end = self.indices.len() as u32;
                    Self::push_batch(
                        &mut self.batches,
                        GLYPH_ATLAS_TEX_ID,
                        scaled_clip,
                        idx_start,
                        idx_end,
                    );
                }
                UiCommandKind::Line {
                    a,
                    b,
                    thickness,
                    mut color,
                } => {
                    let mut a = a * ppp;
                    let mut b = b * ppp;
                    let phys_thick = thickness * ppp;
                    let draw_w = if phys_thick < 1.0 {
                        color.w *= phys_thick.clamp(0.0, 1.0);
                        1.0
                    } else {
                        phys_thick
                    };
                    if color.w <= 0.001 {
                        continue;
                    }
                    // Snap axis-aligned 1px lines onto pixel centers to avoid sub-pixel dropout.
                    if draw_w <= 1.05 {
                        if (a.x - b.x).abs() < 0.01 {
                            let sx = a.x.floor() + 0.5;
                            a.x = sx;
                            b.x = sx;
                        } else if (a.y - b.y).abs() < 0.01 {
                            let sy = a.y.floor() + 0.5;
                            a.y = sy;
                            b.y = sy;
                        }
                    }
                    let delta = b - a;
                    let len = delta.length();
                    if len < 1e-3 {
                        continue;
                    }
                    let normal = Vec2::new(-delta.y / len, delta.x / len) * (draw_w * 0.5);
                    Self::push_quad(
                        &mut self.vertices,
                        &mut self.indices,
                        a + normal,
                        b + normal,
                        b - normal,
                        a - normal,
                        Vec2::ZERO,
                        Vec2::ZERO,
                        Vec2::ZERO,
                        Vec2::ZERO,
                        color,
                        0,
                    );
                    let idx_end = self.indices.len() as u32;
                    Self::push_batch(
                        &mut self.batches,
                        GLYPH_ATLAS_TEX_ID,
                        scaled_clip,
                        idx_start,
                        idx_end,
                    );
                }
                UiCommandKind::TexturedRect {
                    min,
                    max,
                    texture_id,
                    uv_min,
                    uv_max,
                    tint,
                } => {
                    if texture_id.0 as usize >= tex_count {
                        continue;
                    }
                    let smin = (min * ppp).round();
                    let smax = (max * ppp).round();
                    if smax.x <= smin.x || smax.y <= smin.y {
                        continue;
                    }
                    Self::push_quad(
                        &mut self.vertices,
                        &mut self.indices,
                        smin,
                        Vec2::new(smax.x, smin.y),
                        smax,
                        Vec2::new(smin.x, smax.y),
                        uv_min,
                        Vec2::new(uv_max.x, uv_min.y),
                        uv_max,
                        Vec2::new(uv_min.x, uv_max.y),
                        tint,
                        2,
                    );
                    let idx_end = self.indices.len() as u32;
                    Self::push_batch(&mut self.batches, texture_id, scaled_clip, idx_start, idx_end);
                }
                UiCommandKind::Text {
                    pos,
                    size_px,
                    color,
                    text_start,
                    text_len,
                } => {
                    let phys_size = (size_px * ppp).clamp(MIN_TEXT_SIZE_PX, MAX_TEXT_SIZE_PX);
                    let text = &draw_list.text_arena[text_start..text_start + text_len];
                    let (ascent, line_h) = self.atlas.line_height(phys_size);
                    let origin_x = (pos.x * ppp).round();
                    let mut pen_x = origin_x;
                    let mut baseline_y = (pos.y * ppp + ascent).round();

                    for ch in text.chars() {
                        if ch == '\n' {
                            pen_x = origin_x;
                            baseline_y = (baseline_y + line_h).round();
                            continue;
                        }
                        if ch == '\r' {
                            continue;
                        }
                        let g = self.atlas.ensure_glyph(ch, phys_size);
                        if g.width > 0 && g.height > 0 {
                            let gx = pen_x.round() + g.xmin as f32;
                            let gy = baseline_y - g.ymin as f32 - g.height as f32;
                            let gw = g.width as f32;
                            let gh = g.height as f32;

                            let u0 = g.atlas_x as f32 * inv_aw;
                            let v0 = g.atlas_y as f32 * inv_ah;
                            let u1 = (g.atlas_x + g.width) as f32 * inv_aw;
                            let v1 = (g.atlas_y + g.height) as f32 * inv_ah;

                            Self::push_quad(
                                &mut self.vertices,
                                &mut self.indices,
                                Vec2::new(gx, gy),
                                Vec2::new(gx + gw, gy),
                                Vec2::new(gx + gw, gy + gh),
                                Vec2::new(gx, gy + gh),
                                Vec2::new(u0, v0),
                                Vec2::new(u1, v0),
                                Vec2::new(u1, v1),
                                Vec2::new(u0, v1),
                                color,
                                1,
                            );
                        }
                        pen_x += g.advance;
                    }
                    let idx_end = self.indices.len() as u32;
                    Self::push_batch(
                        &mut self.batches,
                        GLYPH_ATLAS_TEX_ID,
                        scaled_clip,
                        idx_start,
                        idx_end,
                    );
                }
            }
        }

        if !self.vertices.is_empty() {
            let needed = self.vertices.len();
            if needed > self.vertex_capacity {
                let new_cap = needed.next_power_of_two().max(self.vertex_capacity * 2);
                self.vertex_buffer = device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("ui_vertices"),
                    size: (new_cap * size_of::<UiVertex>()) as wgpu::BufferAddress,
                    usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                });
                self.vertex_capacity = new_cap;
            }
            queue.write_buffer(
                &self.vertex_buffer,
                0,
                bytemuck::cast_slice(&self.vertices),
            );
        }

        if !self.indices.is_empty() {
            let needed = self.indices.len();
            if needed > self.index_capacity {
                let new_cap = needed.next_power_of_two().max(self.index_capacity * 2);
                self.index_buffer = device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("ui_indices"),
                    size: (new_cap * size_of::<u32>()) as wgpu::BufferAddress,
                    usage: wgpu::BufferUsages::INDEX | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                });
                self.index_capacity = new_cap;
            }
            queue.write_buffer(&self.index_buffer, 0, bytemuck::cast_slice(&self.indices));
        }
    }

    pub fn batches(&self) -> &[UiBatch] {
        &self.batches
    }

    pub fn vertex_buffer(&self) -> &wgpu::Buffer {
        &self.vertex_buffer
    }

    pub fn index_buffer(&self) -> &wgpu::Buffer {
        &self.index_buffer
    }

    pub fn bind_group(&self, texture_id: UiTextureId) -> Option<&wgpu::BindGroup> {
        self.textures
            .get(texture_id.0 as usize)
            .map(|t| &t.bind_group)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::atlas::FontAtlas;
    use winit::event::{ElementState, MouseButton, MouseScrollDelta};
    use winit::keyboard::PhysicalKey;

    #[test]
    fn ui_gpu_structs_are_aligned() {
        assert_eq!(size_of::<UiUniforms>(), 16);
        assert_eq!(size_of::<UiUniforms>() % 16, 0);
        assert_eq!(size_of::<UiVertex>(), 36);
    }

    #[test]
    fn glyph_atlas_caches_ascii_latin_and_cyrillic_independent_of_zoom() {
        let Ok(font) = load_font(FontSource::SystemFallback) else {
            return;
        };
        let mut atlas = UiGlyphAtlas::new(font);
        let sample = "HUD 100% // Ångström café // СИСТЕМА СВЯЗЬ";

        for ch in sample.chars() {
            let g = atlas.ensure_glyph(ch, 14.0);
            assert!(g.advance > 0.0, "char {ch:?} should have positive advance");
        }
        let cached_after_first = atlas.cached_count();
        assert!(cached_after_first >= 15);

        // Re-requesting the exact same characters at the same size must hit cache.
        for ch in sample.chars() {
            let _ = atlas.ensure_glyph(ch, 14.0);
        }
        assert_eq!(atlas.cached_count(), cached_after_first);

        // Decoupled from world ASCII zoom scaling:
        let m_base = atlas.measure_text(14.0, sample);
        let _zoom_close = FontAtlas::compute_auto_scale_for_zoom(1920, 1080, 1.0, 0.45);
        let _zoom_far = FontAtlas::compute_auto_scale_for_zoom(1920, 1080, 1.0, 2.80);
        let m_after = atlas.measure_text(14.0, sample);
        assert_eq!(m_base, m_after);
        assert!(m_base.x > 80.0 && m_base.y >= 14.0);
    }

    #[test]
    fn clip_stack_intersects_and_handles_empty() {
        let mut ui = UiDrawList::new();
        assert!(ui.current_clip().is_none());

        ui.push_clip(Vec2::new(10.0, 20.0), Vec2::new(110.0, 120.0));
        ui.push_clip(Vec2::new(50.0, 60.0), Vec2::new(200.0, 90.0));
        assert_eq!(
            ui.current_clip(),
            Some(UiRect::new(Vec2::new(50.0, 60.0), Vec2::new(110.0, 90.0)))
        );

        ui.push_clip(Vec2::new(300.0, 300.0), Vec2::new(400.0, 400.0));
        assert!(ui.current_clip().unwrap().is_empty());
        ui.rect(Vec2::ZERO, Vec2::splat(50.0), Vec4::ONE);
        assert!(ui.is_empty());

        ui.pop_clip();
        ui.pop_clip();
        ui.pop_clip();
        assert!(ui.current_clip().is_none());
    }

    #[test]
    fn draw_list_clear_reuses_capacity() {
        let mut ui = UiDrawList::with_capacity(16, 64);
        ui.rect(Vec2::ZERO, Vec2::new(100.0, 40.0), Vec4::ONE);
        ui.rect_outline(Vec2::ZERO, Vec2::new(100.0, 40.0), 1.0, Vec4::ONE);
        ui.line(Vec2::ZERO, Vec2::new(50.0, 50.0), 1.0, Vec4::ONE);
        ui.text(Vec2::new(8.0, 8.0), 14.0, Vec4::ONE, "STATUS OK");
        assert!(ui.command_count() >= 4);
        let cmd_cap = ui.commands.capacity();
        let text_cap = ui.text_arena.capacity();
        ui.clear();
        assert!(ui.is_empty());
        assert_eq!(ui.commands.capacity(), cmd_cap);
        assert_eq!(ui.text_arena.capacity(), text_cap);
    }

    #[test]
    fn widgets_handle_click_scroll_and_text_input() {
        let theme = UiTheme::default();
        let mut ui = UiDrawList::new();
        let mut input = InputState::default();
        let btn_rect = UiRect::from_pos_size(Vec2::new(10.0, 10.0), Vec2::new(100.0, 28.0));

        // Click inside clip hits button.
        input.on_cursor_moved(40.0, 20.0);
        input.on_mouse_button(MouseButton::Left, ElementState::Pressed);
        assert!(ui.button(btn_rect, "GO", &input, &theme));

        // Same cursor excluded by clip does not hit button.
        ui.push_clip(Vec2::new(200.0, 200.0), Vec2::new(300.0, 300.0));
        assert!(!ui.button(btn_rect, "GO", &input, &theme));
        ui.pop_clip();

        // Scroll area clamps wheel input within [0, max_scroll].
        input.end_frame();
        let mut scroll = 0.0_f32;
        let scroll_rect = UiRect::from_pos_size(Vec2::new(0.0, 0.0), Vec2::new(120.0, 100.0));
        input.on_cursor_moved(20.0, 20.0);
        input.on_scroll(MouseScrollDelta::LineDelta(0.0, -10.0));
        ui.scroll_area(scroll_rect, 180.0, &mut scroll, &input, &theme, |_, _, _| {});
        assert!((scroll - 80.0).abs() < 1e-4);

        // Text field focuses on click, accepts text, pops on backspace, submits on enter.
        input.on_mouse_button(MouseButton::Left, ElementState::Released);
        input.end_frame();
        let field_rect = UiRect::from_pos_size(Vec2::new(10.0, 50.0), Vec2::new(160.0, 24.0));
        let mut text = String::new();
        let mut focused = false;
        input.on_cursor_moved(30.0, 60.0);
        input.on_mouse_button(MouseButton::Left, ElementState::Pressed);
        input.on_text_commit("abc");
        let o1 = ui.text_field(field_rect, &mut text, &mut focused, "cmd", &input, &theme);
        assert!(focused);
        assert!(o1.changed);
        assert_eq!(text, "abc");

        input.end_frame();
        input.on_key(
            PhysicalKey::Code(KeyCode::Backspace),
            ElementState::Pressed,
            true,
            None,
        );
        input.on_key(
            PhysicalKey::Code(KeyCode::Enter),
            ElementState::Pressed,
            false,
            None,
        );
        let o2 = ui.text_field(field_rect, &mut text, &mut focused, "cmd", &input, &theme);
        assert!(o2.changed && o2.submitted);
        assert_eq!(text, "ab");
    }
}
