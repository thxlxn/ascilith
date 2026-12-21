![Banner](assets/banner.png)

> **Early Alpha (`v0.1.0`):** Ascilith is in active early development. Public APIs, shader layouts, and configuration structs are unstable and may change between alpha releases.

A standalone, game-agnostic **3D-to-ASCII hybrid rendering engine** built on `wgpu 31`, `winit 0.30`, `glam`, `gltf`, and `fontdue`.

Ascilith renders full 3D worlds—with multi-light shadows, volumetric world-space fog, 2D line-of-sight occlusion, GPU-instanced props and skinned characters, and HDR VFX—through a geometry-aware, zoom-adaptive ASCII G-Buffer pass and bloom/ACES tone mapper, then composites crisp native-resolution 2D UI, vector wireframes, monospace text, and offscreen 3D preview viewports directly on top.

## Key Features

- **Multi-light dynamic shadows:** Up to 64 active point/spot lights with shadow maps for the closest 4 point lights (cubemap arrays) and 2 spotlights (2D arrays) using 8-tap tangent-plane Poisson PCF.
- **Volumetric fog & visibility:** World-space domain-warped fog with movement wakes, light pockets/cones, interior fog suppression volumes, 512-ray elevation-filtered 2D line-of-sight occlusion, and ray/group cutaway dithering.
- **Instanced 3D geometry & animation:** Static world meshes, multi-material `.glb` and procedural GPU-instanced props with LODs and scene markers, 128-joint GPU-instanced skeletal animation with zero-alloc reusable poses and bone sockets, and pre-ASCII HDR beams/billboards/decals.
- **Geometry-aware ASCII + HDR bloom:** Zoom- and DPI-adaptive `fontdue` glyph ramp atlas with hysteresis, prewarmed caches, `3×4` micro-glyphs for sub-`5×7` cells, optional lit-edge accents, 4×4 Bayer fog dithering, quarter-res separable Gaussian bloom, and ACES filmic tone mapping.
- **Crisp post-ASCII UI & 3D previews:** Fixed-pixel 2D overlay (`UiDrawList`) with dynamic ASCII/Latin Extended/Cyrillic glyph caching, immediate-mode CRT widgets (`panel`, `button`, `scroll_area`, `text_field`), and isolated offscreen 3D preview targets (`PreviewTarget`).
- **Embedded shaders with optional live reload:** All WGSL shaders are embedded at compile time via `include_str!` and can optionally hot-reload from disk (`F5` in the demo).

## Architecture & Render Pipeline

1. **Multi-light shadow pass (`shadow.wgsl`):** Up to 4 closest shadow-casting point lights (512×512 cubemap arrays) and 2 closest spotlights (1024×1024 2D arrays) across static, prop, and skinned geometry.
2. **MRT G-Buffer pass (`scene.wgsl`, `prop.wgsl`, `character.wgsl`, `vfx.wgsl`):** Renders lit HDR color, world normals, fog/LoS masks, 8-tap tangent-plane Poisson PCF shadows, domain-warped fog with light pockets and interior suppression volumes, cutaway dithering, and pre-ASCII HDR beams/billboards/decals.
3. **Geometry-aware ASCII pass (`ascii.wgsl`):** Samples color/normal/depth per cell, applies optional lit-edge accents and 4×4 Bayer ordered dithering in dark/fog zones, and maps luminance onto a cached `fontdue` ramp atlas (`4×5` micro-glyphs when zoomed out up to larger cells zoomed in).
4. **Bloom & ACES composite (`bloom.wgsl`):** Quarter-res soft-threshold extract, 2× separable Gaussian blur, vignette, status FX, and ACES filmic tone mapping.
5. **Crisp post-ASCII 2D overlay (`ui.rs`, `ui.wgsl`):** Native-resolution immediate-mode `UiDrawList` rendered directly onto the swapchain after tonemapping. Supports solid rects, uniform-corner outlines, pixel-snapped lines, scissor clip stacks, registered RGBA textures, offscreen 3D previews, and a dynamic shelf-packed `fontdue` glyph cache covering ASCII, Latin Extended, and Cyrillic glyphs.

## Zoom-Adaptive World vs. Fixed-Pixel UI & Previews

- **World ASCII grid:** Scales smoothly with viewport resolution, DPI, and camera zoom with hysteresis and prewarmed atlas caches so zooming never hitches.
- **Post-ASCII 2D UI (`UiDrawList`):** Completely decoupled from camera zoom. Text sizes are specified directly in logical screen pixels (`size_px`) and stay fixed and crisp while zooming in and out.
- **Offscreen 3D previews (`PreviewTarget`):** Each preview created with `Renderer::create_preview_target(w, h)` owns isolated G-buffer/bloom targets and accepts `ascii_cell_scale: Option<f32>`. Passing `None` auto-scales the preview's ASCII cells from the preview target's own dimensions rather than the main world camera's zoom.

## Quickstart

### Run the Standalone Demo

The included demo uses only procedural meshes and embedded shaders (zero external `.glb` assets required):

```bash
cargo run --example demo --release
```

#### Demo Controls

- `WASD` (+ `Shift` sprint): Move procedural rover across ground, ramp, and mezzanine
- `RMB` hold: Aim shadow-casting spotlight flashlight / LoS cone
- `MMB` drag: Orbit camera yaw
- Mouse wheel / `ArrowUp` / `ArrowDown`: Smooth zoom showcasing live ASCII glyph scaling
- `1` / `2` / `3`: Jump between Close (`0.48x`), Medium (`1.15x`), and Tactical Far (`2.45x`) zoom presets
- `Space`: Cycle render mode (Hybrid ASCII, Heavy ASCII, Raw 3D, G-Buffer Debug)
- `F` / `E` / `L` / `T` / `C`: Toggle Fog, Edge Accent, Line-of-Sight, Flashlight, and Cutaway
- `F5`: Hot-reload WGSL shaders from disk (when `shaders/` is present in the crate root)

### Minimal Application

```rust
use ascilith::camera::OrbitCamera;
use ascilith::glam::{Vec2, Vec3, Vec4};
use ascilith::light::PointLight;
use ascilith::mesh::{StaticMesh, StaticMeshData, StaticMeshDraw};
use ascilith::renderer::{FrameParams, Renderer};
use ascilith::ui::UiDrawList;
use ascilith::vfx::VfxDrawList;
use ascilith::{EngineContext, GameApp};

struct MyApp {
    mesh: StaticMesh,
    camera: OrbitCamera,
    ui: UiDrawList,
    vfx: VfxDrawList,
}

impl GameApp for MyApp {
    fn init(renderer: &mut Renderer) -> Self {
        let mut data = StaticMeshData::default();
        data.push_box([-8.0, -0.5, -8.0], [8.0, 0.0, 8.0], [0.22, 0.24, 0.28], 0.0);
        Self {
            mesh: renderer.upload_static_mesh("floor", &data),
            camera: OrbitCamera::new(Vec3::ZERO),
            ui: UiDrawList::new(),
            vfx: VfxDrawList::new(),
        }
    }

    fn update(&mut self, ctx: &mut EngineContext<'_>) {
        self.camera.update(Vec3::ZERO, Vec2::ZERO, 0.0, ctx.dt);
    }

    fn render(&mut self, renderer: &mut Renderer, elapsed: f32) {
        self.ui.clear();
        self.ui.text(Vec2::new(16.0, 16.0), 14.0, Vec4::new(0.84, 0.96, 0.94, 1.0), "ASCILITH READY");
        let params = FrameParams::new(self.camera.clone(), Vec3::ZERO, Vec2::ZERO, elapsed);
        let lights = [PointLight::new(Vec3::new(0.0, 4.0, 0.0), Vec3::new(2.0, 3.0, 3.5), 8.0)];
        let draws = [StaticMeshDraw::new(&self.mesh)];
        renderer.render_with_ui(&params, &lights, &draws, &[], &[], &self.vfx, &self.ui);
    }
}

fn main() {
    ascilith::run::<MyApp>("Ascilith App");
}
```

### Font Resolution

By default, Ascilith probes `assets/font.ttf` (if present) and then standard monospace system fonts on Windows, macOS, and Linux. Applications shipping a bundled font can override either atlas at runtime via `Renderer::set_font_bytes` / `Renderer::set_font_path` and `Renderer::set_ui_font_bytes` / `Renderer::set_ui_font_path`.

## Optional `egui` Integration Status

Ascilith currently pins **`wgpu = "31.0.1"`** and **`winit = "0.30.13"`**. Because published `egui-wgpu` releases lag behind `wgpu 31`, `egui` is not enabled by default. Instead, `UiDrawList` provides lightweight immediate-mode CRT widgets (`panel`, `button`, `scroll_area`, `text_field`) styled by `UiTheme`. Once a `wgpu 31`-compatible `egui-wgpu` release is available, it can be added behind an optional `egui` feature flag.

## License

Dual-licensed under either of:

- Apache License, Version 2.0 ([LICENSE-APACHE](LICENSE-APACHE))
- MIT License ([LICENSE-MIT](LICENSE-MIT))

at your option.
