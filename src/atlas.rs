use bytemuck::{Pod, Zeroable};
use fontdue::{Font, FontSettings};
use std::fs;
use std::path::{Path, PathBuf};

/// Reference ASCII glyph cell width in pixels at scale `1.0`.
pub const CELL_W: u32 = 10;
/// Reference ASCII glyph cell height in pixels at scale `1.0`.
pub const CELL_H: u32 = 13;
/// Minimum allowed ASCII glyph cell width in pixels when zoomed far out.
pub const MIN_CELL_W: u32 = 4;
/// Minimum allowed ASCII glyph cell height in pixels when zoomed far out.
pub const MIN_CELL_H: u32 = 5;
/// Reference `fontdue` rasterization size matching [`CELL_W`] × [`CELL_H`].
pub const FONT_SIZE: f32 = 15.5;
/// Ordered luminance glyph ramp from darkest (`' '`) to brightest (`'@'`).
pub const RAMP: &str = " .,:;-=+*xXSR8#%@";
/// Default closest camera zoom used as the anchor for adaptive ASCII scaling.
pub const DEFAULT_CLOSE_ZOOM: f32 = 0.45;
/// Baseline ASCII scale at 1080p and [`DEFAULT_CLOSE_ZOOM`].
pub const BASE_CLOSE_SCALE_1080P: f32 = 0.80;
/// Exponent controlling how rapidly cell size shrinks as camera zoom increases.
pub const ZOOM_SCALE_EXPONENT: f32 = 0.36;
/// Minimum default auto-scaled ASCII factor at 1.0 DPI (keeps auto-scaled cells at least `5×7` px).
pub const MIN_AUTO_SCALE: f32 = 0.54;
/// Default luminance-ramped tinted cell background fill strength in Hybrid ASCII mode.
pub const DEFAULT_CELL_BG_FILL: f32 = 0.62;
/// Default foreground glyph luminance multiplier in Hybrid ASCII mode.
pub const DEFAULT_GLYPH_CONTRAST: f32 = 1.15;

// 3x4 pixel micro-glyphs for sub-5x7 cells (4x5, 4x6, 5x6) leaving >= 1px right/bottom gutter.
// Luminance sums increase strictly across all 17 slots of RAMP.
const MICRO_GLYPHS_3X4: [[u8; 12]; 17] = [
    [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],           // ' ' (0)
    [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 255, 0],         // '.' (255)
    [0, 0, 0, 0, 0, 0, 0, 230, 0, 165, 0, 0],       // ',' (395)
    [0, 0, 0, 0, 255, 0, 0, 0, 0, 0, 255, 0],       // ':' (510)
    [0, 230, 0, 0, 0, 0, 0, 230, 0, 180, 0, 0],     // ';' (640)
    [0, 0, 0, 0, 0, 0, 230, 255, 230, 0, 0, 0],     // '-' (715)
    [0, 0, 0, 160, 210, 160, 0, 0, 0, 160, 210, 160], // '=' (1060)
    [0, 0, 0, 0, 230, 0, 230, 255, 230, 0, 230, 0], // '+' (1175)
    [140, 0, 140, 0, 255, 0, 200, 255, 200, 140, 0, 140], // '*' (1470)
    [0, 0, 0, 255, 60, 255, 60, 255, 60, 255, 60, 255],   // 'x' (1515)
    [245, 0, 245, 50, 235, 50, 50, 235, 50, 245, 0, 245], // 'X' (1650)
    [0, 245, 235, 245, 140, 0, 0, 140, 245, 235, 245, 0], // 'S' (1730)
    [240, 225, 0, 240, 40, 215, 240, 220, 0, 240, 0, 225], // 'R' (1885)
    [80, 245, 80, 230, 110, 230, 80, 245, 80, 230, 210, 230], // '8' (2050)
    [70, 225, 70, 245, 175, 245, 245, 175, 245, 70, 225, 70], // '#' (2060)
    [255, 115, 245, 115, 220, 235, 235, 220, 115, 245, 115, 255], // '%' (2370)
    [180, 255, 180, 255, 235, 255, 255, 245, 210, 180, 255, 220], // '@' (2725)
];

#[cfg(target_os = "windows")]
const PLATFORM_FONT_FILES: &[&str] = &[
    "consolab.ttf",
    "consola.ttf",
    "lucon.ttf",
    "cour.ttf",
];

#[cfg(target_os = "macos")]
const PLATFORM_FONT_PATHS: &[&str] = &[
    "/System/Library/Fonts/SFNSMono.ttf",
    "/System/Library/Fonts/Menlo.ttc",
    "/System/Library/Fonts/Monaco.ttf",
    "/System/Library/Fonts/Supplemental/Courier New.ttf",
    "/System/Library/Fonts/Supplemental/Andale Mono.ttf",
    "/Library/Fonts/Courier New.ttf",
];

#[cfg(not(any(target_os = "windows", target_os = "macos")))]
const PLATFORM_FONT_PATHS: &[&str] = &[
    "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
    "/usr/share/fonts/TTF/DejaVuSansMono-Bold.ttf",
    "/usr/share/fonts/TTF/DejaVuSansMono.ttf",
    "/usr/share/fonts/dejavu-sans-mono-fonts/DejaVuSansMono-Bold.ttf",
    "/usr/share/fonts/TTF/JetBrainsMonoNerdFontMono-Bold.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationMono-Bold.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationMono-Regular.ttf",
    "/usr/share/fonts/liberation-mono-fonts/LiberationMono-Bold.ttf",
    "/usr/share/fonts/truetype/ubuntu/UbuntuMono-B.ttf",
    "/usr/share/fonts/truetype/noto/NotoSansMono-Bold.ttf",
    "/usr/share/fonts/noto/NotoSansMono-Bold.ttf",
    "/usr/share/fonts/truetype/freefont/FreeMonoBold.ttf",
    "/usr/share/fonts/gnu-free/FreeMonoBold.ttf",
    "/usr/share/fonts/truetype/adwaita/AdwaitaMono-Regular.ttf",
];

fn system_fallback_candidates() -> Vec<PathBuf> {
    let mut candidates = vec![PathBuf::from("assets/font.ttf")];
    #[cfg(target_os = "windows")]
    {
        let windir = std::env::var_os("WINDIR")
            .map(PathBuf::from)
            .unwrap_or_else(|| PathBuf::from(r"C:\Windows"));
        let fonts_dir = windir.join("Fonts");
        for file in PLATFORM_FONT_FILES {
            candidates.push(fonts_dir.join(file));
        }
    }
    #[cfg(not(target_os = "windows"))]
    {
        candidates.extend(PLATFORM_FONT_PATHS.iter().map(PathBuf::from));
    }
    candidates
}

/// Source used to load a TrueType/OpenType monospace font for ASCII or UI rendering.
#[derive(Copy, Clone, Debug, Default)]
pub enum FontSource<'a> {
    /// Probes common platform system monospace font paths.
    #[default]
    SystemFallback,
    /// Reads font data from a file path on disk.
    Path(&'a Path),
    /// Uses caller-provided in-memory font bytes.
    Bytes(&'a [u8]),
}

/// GPU uniform parameters consumed by `ascii.wgsl`.
#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
pub struct AsciiParams {
    /// Active glyph cell width in pixels.
    pub cell_w: u32,
    /// Active glyph cell height in pixels.
    pub cell_h: u32,
    /// Number of glyphs in [`RAMP`].
    pub ramp_count: u32,
    /// Render mode (`0` hybrid, `1` heavy ASCII, `2` raw 3D, `3` G-buffer debug).
    pub mode: u32,
    /// Feature bitflags (bit 0: fog shading, bit 1: subtle lit-edge accent).
    pub flags: u32,
    /// Elapsed runtime in seconds.
    pub time: f32,
    /// Camera near plane distance used to linearize depth.
    pub near: f32,
    /// Camera far plane distance used to linearize depth.
    pub far: f32,
    /// Optional status-effect glyph jitter strength (`0.0` disabled).
    pub glyph_jitter: f32,
    /// Optional status-effect contrast spike strength (`0.0` disabled).
    pub contrast_spike: f32,
    /// Luminance-ramped tinted cell background fill strength in Hybrid ASCII mode.
    pub cell_bg_fill: f32,
    /// Foreground glyph luminance multiplier in Hybrid ASCII mode.
    pub glyph_contrast: f32,
}

/// Cached multi-resolution `R8Unorm` glyph ramp atlas for the world ASCII pass.
pub struct FontAtlas {
    font: Font,
    /// Active GPU texture view matching `params.cell_w` × `params.cell_h`.
    pub view: wgpu::TextureView,
    /// Active shader parameters synchronized to the GPU uniform buffer.
    pub params: AsciiParams,
    cache: Vec<((u32, u32), wgpu::TextureView)>,
}

pub(crate) fn load_font(source: FontSource<'_>) -> Result<Font, String> {
    match source {
        FontSource::Bytes(bytes) => {
            Font::from_bytes(bytes, FontSettings::default()).map_err(|e| format!("Invalid font: {e}"))
        }
        FontSource::Path(p) => {
            let bytes = fs::read(p)
                .map_err(|e| format!("Failed to read font {}: {e}", p.display()))?;
            Font::from_bytes(bytes, FontSettings::default())
                .map_err(|e| format!("Invalid font {}: {e}", p.display()))
        }
        FontSource::SystemFallback => {
            let mut last_err: Option<String> = None;
            for path in system_fallback_candidates() {
                if !path.is_file() {
                    continue;
                }
                match fs::read(&path) {
                    Ok(bytes) => match Font::from_bytes(bytes, FontSettings::default()) {
                        Ok(font) => return Ok(font),
                        Err(e) => {
                            last_err = Some(format!("Invalid font {}: {e}", path.display()));
                        }
                    },
                    Err(e) => {
                        last_err = Some(format!("Failed to read font {}: {e}", path.display()));
                    }
                }
            }
            Err(match last_err {
                Some(err) => format!(
                    "No usable monospace system font found ({err}). Provide a font via FontSource::Path / FontSource::Bytes or place one at assets/font.ttf."
                ),
                None => "No monospace system font found. Provide a font via FontSource::Path / FontSource::Bytes or place one at assets/font.ttf.".to_string(),
            })
        }
    }
}

fn rasterize_atlas_pixels(font: &Font, cell_w: u32, cell_h: u32) -> (Vec<u8>, u32) {
    let chars: Vec<char> = RAMP.chars().collect();
    let ramp_count = chars.len() as u32;
    let atlas_w = cell_w * ramp_count;
    let atlas_h = cell_h;
    let mut pixels = vec![0u8; (atlas_w * atlas_h) as usize];

    if (cell_w < 5 || cell_h < 7) && chars.len() == MICRO_GLYPHS_3X4.len() {
        let x_off = ((cell_w as i32 - 1) - 3).max(0) / 2;
        let y_off = ((cell_h as i32 - 1) - 4).max(0) / 2;
        for (slot, glyph) in MICRO_GLYPHS_3X4.iter().enumerate() {
            for gy in 0..4usize {
                let dst_y = y_off + gy as i32;
                if dst_y < 0 || dst_y >= cell_h as i32 {
                    continue;
                }
                for gx in 0..3usize {
                    let dst_x = x_off + gx as i32;
                    if dst_x < 0 || dst_x >= cell_w as i32 {
                        continue;
                    }
                    let ax = slot * cell_w as usize + dst_x as usize;
                    let ay = dst_y as usize;
                    pixels[ay * atlas_w as usize + ax] = glyph[gy * 3 + gx];
                }
            }
        }
        return (pixels, ramp_count);
    }

    let font_size = FONT_SIZE * (cell_h as f32 / CELL_H as f32);
    let baseline = ((cell_h as f32) * 0.84).round() as i32;
    let small_t = ((12.0 - cell_h as f32) / 5.0).clamp(0.0, 1.0);
    let low = 0.14 - 0.06 * small_t;
    let span = 0.62 - 0.12 * small_t;

    for (slot, ch) in chars.iter().enumerate() {
        let (metrics, bitmap) = font.rasterize(*ch, font_size);
        let peak = bitmap.iter().copied().max().unwrap_or(0) as f32 / 255.0;
        let inv_peak = if !ch.is_whitespace() && small_t > 0.0 && peak > 0.05 {
            1.0 / peak.clamp(0.35, 1.0)
        } else {
            1.0
        };
        let x_off = (cell_w as i32 - metrics.width as i32) / 2;
        let y_off = baseline - metrics.height as i32 - metrics.ymin;

        for gy in 0..metrics.height {
            let dst_y = y_off + gy as i32;
            if dst_y < 0 || dst_y >= cell_h as i32 {
                continue;
            }
            for gx in 0..metrics.width {
                let dst_x = x_off + gx as i32;
                if dst_x < 0 || dst_x >= cell_w as i32 {
                    continue;
                }
                let v = bitmap[gy * metrics.width + gx] as f32 / 255.0;
                let v_eff = v + (v * inv_peak - v) * small_t;
                let solid = ((v_eff - low) / span).clamp(0.0, 1.0);
                let ax = slot * cell_w as usize + dst_x as usize;
                let ay = dst_y as usize;
                pixels[ay * atlas_w as usize + ax] = (solid * 255.0) as u8;
            }
        }
    }

    (pixels, ramp_count)
}

fn rasterize_atlas_view(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    font: &Font,
    cell_w: u32,
    cell_h: u32,
) -> (wgpu::TextureView, u32) {
    let (pixels, ramp_count) = rasterize_atlas_pixels(font, cell_w, cell_h);
    let atlas_w = cell_w * ramp_count;
    let atlas_h = cell_h;

    let size = wgpu::Extent3d {
        width: atlas_w,
        height: atlas_h,
        depth_or_array_layers: 1,
    };

    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("font_atlas"),
        size,
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::R8Unorm,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
        texture_binding_view_dimension: None,
    });

    queue.write_texture(
        wgpu::TexelCopyTextureInfo {
            texture: &texture,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        &pixels,
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(atlas_w),
            rows_per_image: Some(atlas_h),
        },
        size,
    );

    let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
    (view, ramp_count)
}

fn step_axis_with_deadband(exact: f32, cur: u32, min_val: u32) -> u32 {
    let cur_c = cur.max(min_val);
    if (exact - cur_c as f32).abs() <= 0.62 {
        cur_c
    } else {
        (exact.round() as u32).max(min_val)
    }
}

impl FontAtlas {
    /// Computes the resolution-, DPI-, and zoom-adaptive ASCII scale factor.
    pub fn compute_auto_scale_for_zoom(width: u32, height: u32, dpi_scale: f64, zoom: f32) -> f32 {
        let res_ratio = (width.max(1) as f32 / 1920.0).min(height.max(1) as f32 / 1080.0);
        let res_curve = if res_ratio < 1.0 {
            res_ratio.powf(0.75)
        } else {
            res_ratio
        };
        let z = if zoom.is_finite() {
            zoom.clamp(0.25, 5.0)
        } else {
            1.0
        };
        let zoom_factor = (DEFAULT_CLOSE_ZOOM / z).powf(ZOOM_SCALE_EXPONENT);
        let raw = BASE_CLOSE_SCALE_1080P * res_curve * zoom_factor;
        let dpi = (dpi_scale as f32).clamp(1.0, 2.5);
        let min_scale = MIN_AUTO_SCALE * dpi.powf(0.40);
        raw.clamp(min_scale, 3.5)
    }

    /// Computes the resolution- and DPI-adaptive ASCII scale factor at zoom `1.0`.
    pub fn compute_auto_scale(width: u32, height: u32, dpi_scale: f64) -> f32 {
        Self::compute_auto_scale_for_zoom(width, height, dpi_scale, 1.0)
    }

    /// Converts a continuous scale factor into clamped pixel cell dimensions `(cell_w, cell_h)`.
    pub fn scaled_cell_dims(scale: f32) -> (u32, u32) {
        let s = scale.clamp(0.35, 4.0);
        let cw = ((CELL_W as f32 * s).round() as u32).max(MIN_CELL_W);
        let ch = ((CELL_H as f32 * s).round() as u32).max(MIN_CELL_H);
        (cw, ch)
    }

    /// Converts a scale factor to cell dimensions using a deadband around `(cur_w, cur_h)` to prevent jitter.
    pub fn scaled_cell_dims_hysteresis(scale: f32, cur_w: u32, cur_h: u32) -> (u32, u32) {
        let s = scale.clamp(0.35, 4.0);
        let cw = step_axis_with_deadband(CELL_W as f32 * s, cur_w, MIN_CELL_W);
        let ch = step_axis_with_deadband(CELL_H as f32 * s, cur_h, MIN_CELL_H);
        (cw, ch)
    }

    /// Loads `source` and creates an initial cached glyph atlas at `scale`.
    pub fn try_new(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        source: FontSource<'_>,
        scale: f32,
    ) -> Result<Self, String> {
        let font = load_font(source)?;
        let (cell_w, cell_h) = Self::scaled_cell_dims(scale);
        let (view, ramp_count) = rasterize_atlas_view(device, queue, &font, cell_w, cell_h);

        let params = AsciiParams {
            cell_w,
            cell_h,
            ramp_count,
            mode: 2, // Raw 3D by default (ascii.wgsl bypassed until toggled as visor/camera effect)
            flags: 3, // Fog ON + subtle lit-edge accent ON when ASCII visor is toggled
            time: 0.0,
            near: 0.1,
            far: 140.0,
            glyph_jitter: 0.0,
            contrast_spike: 0.0,
            cell_bg_fill: DEFAULT_CELL_BG_FILL,
            glyph_contrast: DEFAULT_GLYPH_CONTRAST,
        };

        let cache = vec![((cell_w, cell_h), view.clone())];
        Ok(Self {
            font,
            view,
            params,
            cache,
        })
    }

    /// Returns all currently cached `(cell_w, cell_h)` atlas texture views.
    pub fn cached_views(&self) -> &[((u32, u32), wgpu::TextureView)] {
        &self.cache
    }

    /// Returns a reference to the loaded `fontdue::Font` backing this atlas.
    pub(crate) fn font(&self) -> &Font {
        &self.font
    }

    /// Returns a cached glyph atlas view for `(cell_w, cell_h)` and its ramp count
    /// without mutating the main world atlas's active cell dimensions or view.
    pub(crate) fn view_for_cell_dims(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        cell_w: u32,
        cell_h: u32,
    ) -> (wgpu::TextureView, u32) {
        let view = self.ensure_cached(device, queue, cell_w, cell_h);
        (view, self.params.ramp_count)
    }

    /// Computes all `(cell_w, cell_h)` pairs reachable across the full camera zoom sweep
    /// (covering every direct and hysteresis zoom-in/zoom-out trajectory) for a given viewport and DPI.
    pub fn reachable_zoom_cell_dims(width: u32, height: u32, dpi_scale: f64) -> Vec<(u32, u32)> {
        let mut dims = Vec::new();
        let mut push_unique = |d: (u32, u32)| {
            if !dims.contains(&d) {
                dims.push(d);
            }
        };

        const STEPS: usize = 64;
        let min_z = 0.25_f32;
        let max_z = 3.5_f32;

        for i in 0..=STEPS {
            let t = i as f32 / STEPS as f32;
            let z = min_z + (max_z - min_z) * t;
            let s = Self::compute_auto_scale_for_zoom(width, height, dpi_scale, z).clamp(0.35, 4.0);
            let exact_w = CELL_W as f32 * s;
            let exact_h = CELL_H as f32 * s;
            let w_candidates = [
                (exact_w.floor() as u32).max(MIN_CELL_W),
                (exact_w.ceil() as u32).max(MIN_CELL_W),
            ];
            let h_candidates = [
                (exact_h.floor() as u32).max(MIN_CELL_H),
                (exact_h.ceil() as u32).max(MIN_CELL_H),
            ];
            for cw in w_candidates {
                if (exact_w - cw as f32).abs() <= 0.62 || cw == (exact_w.round() as u32).max(MIN_CELL_W) {
                    for ch in h_candidates {
                        if (exact_h - ch as f32).abs() <= 0.62
                            || ch == (exact_h.round() as u32).max(MIN_CELL_H)
                        {
                            push_unique((cw, ch));
                        }
                    }
                }
            }
        }

        dims
    }

    fn ensure_cached(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        cell_w: u32,
        cell_h: u32,
    ) -> wgpu::TextureView {
        let cw = cell_w.max(MIN_CELL_W);
        let ch = cell_h.max(MIN_CELL_H);
        if let Some((_, cached)) = self.cache.iter().find(|(dims, _)| *dims == (cw, ch)) {
            return cached.clone();
        }
        let (new_view, ramp_count) = rasterize_atlas_view(device, queue, &self.font, cw, ch);
        self.params.ramp_count = ramp_count;
        self.cache.push(((cw, ch), new_view.clone()));
        new_view
    }

    /// Pre-rasterizes and caches every glyph atlas size reachable during damped camera zooming
    /// for the current viewport so zooming never hitches on font rasterization or GPU uploads.
    pub fn prewarm_zoom_range(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        width: u32,
        height: u32,
        dpi_scale: f64,
    ) {
        for (cw, ch) in Self::reachable_zoom_cell_dims(width, height, dpi_scale) {
            self.ensure_cached(device, queue, cw, ch);
        }
    }

    /// Convenience constructor using `font_path` when it exists or falling back to system fonts.
    pub fn build(device: &wgpu::Device, queue: &wgpu::Queue, font_path: Option<&Path>) -> Self {
        let source = match font_path {
            Some(p) if p.exists() => FontSource::Path(p),
            _ => FontSource::SystemFallback,
        };
        Self::try_new(device, queue, source, 1.0).expect("Failed to build FontAtlas")
    }

    /// Switches the active glyph atlas view to `(cell_w, cell_h)`, rasterizing on cache miss.
    /// Returns `true` if the active dimensions changed.
    pub fn set_cell_dims(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        cell_w: u32,
        cell_h: u32,
    ) -> bool {
        let cw = cell_w.max(MIN_CELL_W);
        let ch = cell_h.max(MIN_CELL_H);
        if (cw, ch) == (self.params.cell_w, self.params.cell_h) {
            return false;
        }
        self.view = self.ensure_cached(device, queue, cw, ch);
        self.params.cell_w = cw;
        self.params.cell_h = ch;
        true
    }

    /// Replaces the backing font and clears cached atlas textures.
    pub fn set_font(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        source: FontSource<'_>,
    ) -> Result<(), String> {
        let font = load_font(source)?;
        let (view, ramp_count) = rasterize_atlas_view(
            device,
            queue,
            &font,
            self.params.cell_w,
            self.params.cell_h,
        );
        self.cache.clear();
        self.cache
            .push(((self.params.cell_w, self.params.cell_h), view.clone()));
        self.font = font;
        self.view = view;
        self.params.ramp_count = ramp_count;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn auto_scale_and_cell_dims_across_resolutions() {
        let s1080 = FontAtlas::compute_auto_scale_for_zoom(1920, 1080, 1.0, 0.45);
        assert_eq!(FontAtlas::scaled_cell_dims(s1080), (8, 10));

        let s1440 = FontAtlas::compute_auto_scale_for_zoom(2560, 1440, 1.0, 0.45);
        assert_eq!(FontAtlas::scaled_cell_dims(s1440), (11, 14));

        let s720 = FontAtlas::compute_auto_scale_for_zoom(1280, 720, 1.0, 0.45);
        assert_eq!(FontAtlas::scaled_cell_dims(s720), (6, 8));

        let s4k = FontAtlas::compute_auto_scale_for_zoom(3840, 2160, 1.0, 0.45);
        assert_eq!(FontAtlas::scaled_cell_dims(s4k), (16, 21));

        let zooms = [0.45_f32, 1.0, 1.8, 2.8];
        for (w, h, far_dims) in [
            (1920, 1080, (5, 7)),
            (1280, 720, (5, 7)),
            (2560, 1440, (6, 7)),
        ] {
            let mut prev_s = f32::INFINITY;
            let mut prev_d = (u32::MAX, u32::MAX);
            for z in zooms {
                let s = FontAtlas::compute_auto_scale_for_zoom(w, h, 1.0, z);
                let d = FontAtlas::scaled_cell_dims(s);
                assert!(s <= prev_s + 1e-6);
                assert!(d.0 <= prev_d.0 && d.1 <= prev_d.1);
                assert!(d.1 >= 7, "default auto-scaled cell height {d:?} should stay >= 7px");
                prev_s = s;
                prev_d = d;
            }
            assert_eq!(prev_d, far_dims);
        }
    }

    #[test]
    fn ascii_params_layout_is_aligned() {
        assert_eq!(size_of::<AsciiParams>(), 48);
        assert_eq!(size_of::<AsciiParams>() % 16, 0);
    }

    #[test]
    fn dpi_floor_prevents_tiny_cells() {
        let low_dpi = FontAtlas::compute_auto_scale_for_zoom(640, 360, 1.0, 2.8);
        let high_dpi = FontAtlas::compute_auto_scale_for_zoom(640, 360, 2.0, 2.8);
        assert!(high_dpi > low_dpi);
        let (cw, ch) = FontAtlas::scaled_cell_dims(high_dpi);
        assert!(cw >= MIN_CELL_W && ch >= MIN_CELL_H);
        assert!((cw, ch) >= (5, 7));
    }

    #[test]
    fn hysteresis_prevents_boundary_chatter() {
        // Near the 0.5 boundary around (7, 9): deadband holds (7, 9).
        assert_eq!(FontAtlas::scaled_cell_dims_hysteresis(0.73, 7, 9), (7, 9));
        assert_eq!(FontAtlas::scaled_cell_dims_hysteresis(0.65, 7, 9), (7, 9));
        // Once past the 0.62 deadband, each axis steps cleanly.
        assert_eq!(FontAtlas::scaled_cell_dims_hysteresis(0.75, 7, 9), (7, 10));
        assert_eq!(FontAtlas::scaled_cell_dims_hysteresis(0.80, 7, 9), (8, 10));
        assert_eq!(FontAtlas::scaled_cell_dims_hysteresis(0.55, 7, 9), (6, 7));
    }

    #[test]
    fn prewarm_zoom_range_covers_smooth_damped_zoom_sweeps() {
        let reachable = FontAtlas::reachable_zoom_cell_dims(1920, 1080, 1.0);
        assert!(
            reachable.len() >= 4 && reachable.len() <= 24,
            "unexpected reachable zoom cell count: {}",
            reachable.len()
        );
        // Simulate damped zoom sweep out and back in at 200 micro-steps
        let mut cur = FontAtlas::scaled_cell_dims(FontAtlas::compute_auto_scale_for_zoom(
            1920, 1080, 1.0, 0.45,
        ));
        for i in 0..=200 {
            let z = 0.45 + (2.8 - 0.45) * (i as f32 / 200.0);
            let s = FontAtlas::compute_auto_scale_for_zoom(1920, 1080, 1.0, z);
            cur = FontAtlas::scaled_cell_dims_hysteresis(s, cur.0, cur.1);
            assert!(
                reachable.contains(&cur),
                "zoom-out cell {cur:?} at z={z} missing from prewarm set {reachable:?}"
            );
        }
        for i in (0..=200).rev() {
            let z = 0.45 + (2.8 - 0.45) * (i as f32 / 200.0);
            let s = FontAtlas::compute_auto_scale_for_zoom(1920, 1080, 1.0, z);
            cur = FontAtlas::scaled_cell_dims_hysteresis(s, cur.0, cur.1);
            assert!(
                reachable.contains(&cur),
                "zoom-in cell {cur:?} at z={z} missing from prewarm set {reachable:?}"
            );
        }
    }

    #[test]
    fn micro_and_small_glyphs_stay_bright_and_monotonic() {
        let mut prev_sum = -1i32;
        for (slot, glyph) in MICRO_GLYPHS_3X4.iter().enumerate() {
            let sum: i32 = glyph.iter().map(|&v| v as i32).sum();
            assert!(
                sum > prev_sum,
                "micro-glyph slot {slot} sum {sum} must exceed previous {prev_sum}"
            );
            prev_sum = sum;
        }

        if let Ok(font) = load_font(FontSource::SystemFallback) {
            // Verify guaranteed 1px right/bottom gutter in (4, 5).
            let (pixels, ramp_count) = rasterize_atlas_pixels(&font, 4, 5);
            let atlas_w = (4 * ramp_count) as usize;
            for slot in 0..ramp_count as usize {
                for y in 0..5usize {
                    assert_eq!(pixels[y * atlas_w + slot * 4 + 3], 0);
                }
                for x in 0..4usize {
                    assert_eq!(pixels[4 * atlas_w + slot * 4 + x], 0);
                }
            }

            let chars: Vec<char> = RAMP.chars().collect();
            for (cw, ch) in [(4, 5), (4, 6), (5, 7), (6, 8), (7, 9), (10, 13)] {
                let (pixels, ramp_count) = rasterize_atlas_pixels(&font, cw, ch);
                let atlas_w = (cw * ramp_count) as usize;
                for (slot, ch_val) in chars.iter().enumerate() {
                    if ch_val.is_whitespace() {
                        continue;
                    }
                    let mut peak = 0u8;
                    for y in 0..ch as usize {
                        for x in 0..cw as usize {
                            peak = peak.max(pixels[y * atlas_w + slot * cw as usize + x]);
                        }
                    }
                    assert!(
                        peak >= 200,
                        "glyph {ch_val:?} (slot {slot}) too dim at {cw}x{ch}: peak={peak}"
                    );
                }
            }
        }
    }
}
