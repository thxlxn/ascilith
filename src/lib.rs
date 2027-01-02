//! Ascilith — game-agnostic 3D-to-ASCII hybrid rendering engine.
//!
//! Renders lit 3D worlds with multi-light shadows, volumetric fog, 2D line-of-sight occlusion,
//! GPU-instanced props and skinned characters, and HDR VFX through a zoom-adaptive ASCII G-Buffer
//! pass, followed by a crisp native-resolution post-ASCII 2D overlay pass and offscreen 3D
//! inspection preview targets.

#![warn(missing_docs)]

/// Zoom-adaptive monospace font atlas and ASCII pass parameters.
pub mod atlas;
/// Reusable 2D/3D game audio engine with mixer buses, spatial tracking, and shared reverb send.
pub mod audio;
/// Damped orbital top-down camera, frustum extraction, and ray/plane projection.
pub mod camera;
/// Frame-scoped keyboard, text, mouse button, cursor, and scroll input state.
pub mod input;
/// Point and spotlight GPU structures and builder helpers.
pub mod light;
/// Procedural static world mesh builders and contact-AO shadow box definitions.
pub mod mesh;
/// Offscreen 3D inspection render targets for inventory and workbench panels.
pub mod preview;
/// Multi-material `.glb` and procedural GPU-instanced static props with LODs and markers.
pub mod prop;
/// Main multi-pass `wgpu` renderer, environment settings, and frame configuration.
pub mod renderer;
/// GPU-instanced skeletal models, zero-alloc reusable poses, and bone sockets.
pub mod skinned;
/// Crisp post-ASCII 2D overlay draw list, dynamic glyph cache, and lightweight CRT widgets.
pub mod ui;
/// Pre-ASCII HDR beams, billboard particles, and world-aligned decals.
pub mod vfx;
/// 512-ray elevation-filtered 2D line-of-sight occlusion field.
pub mod visibility;

pub use glam;
pub use renderer::{DisplayConfig, RenderResolution, UpscaleFilter, WindowMode};
pub use winit::event::MouseButton;
pub use winit::keyboard::KeyCode;

use input::InputState;
use renderer::{best_exclusive_video_mode, Renderer};
use std::sync::Arc;
use std::time::Instant;
use winit::application::ApplicationHandler;
use winit::dpi::PhysicalSize;
use winit::event::{DeviceEvent, DeviceId, WindowEvent};
use winit::event_loop::{ActiveEventLoop, EventLoop};
use winit::window::{Fullscreen, Window, WindowId};

/// Per-frame mutable engine handles and timing data passed to [`GameApp::update`].
pub struct EngineContext<'a> {
    /// Active multi-pass renderer.
    pub renderer: &'a mut Renderer,
    /// Frame-scoped keyboard, text, mouse, and scroll input state.
    pub input: &'a InputState,
    /// Clamped frame delta time in seconds.
    pub dt: f32,
    /// Total elapsed runtime in seconds since window initialization.
    pub elapsed: f32,
}

impl EngineContext<'_> {
    /// Returns the current swapchain viewport dimensions `(width, height)` in physical pixels.
    pub fn viewport_size(&self) -> (u32, u32) {
        self.renderer.viewport_size()
    }

    /// Returns the effective UI pixels-per-point (`window.scale_factor() * ui_scale`).
    pub fn ui_pixels_per_point(&self) -> f32 {
        self.renderer.ui_pixels_per_point()
    }

    /// Returns the logical UI viewport dimensions `(width, height)` in UI points.
    pub fn ui_viewport_size(&self) -> (f32, f32) {
        self.renderer.ui_viewport_size()
    }

    /// Returns the cursor position converted into logical UI points, or `None` if outside the window.
    pub fn ui_cursor_pos(&self) -> Option<glam::Vec2> {
        self.input.cursor_pos_scaled(self.renderer.ui_pixels_per_point())
    }

    /// Locks and hides the OS cursor (`CursorGrabMode::Locked`, fallback `Confined`),
    /// or releases and shows it when `captured` is `false`.
    pub fn set_cursor_captured(&mut self, captured: bool) -> bool {
        self.renderer.set_cursor_captured(captured)
    }

    /// Returns `true` when the OS cursor is currently captured for mouselook.
    pub fn is_cursor_captured(&self) -> bool {
        self.renderer.is_cursor_captured()
    }

    /// Centers the OS cursor in the window client area (best-effort; ignored if unsupported).
    pub fn center_cursor(&self) {
        self.renderer.center_cursor();
    }
}

/// Application lifecycle trait implemented by games or demos running on Ascilith.
pub trait GameApp: Sized {
    /// Creates application state and uploads initial GPU assets after window/renderer creation.
    fn init(renderer: &mut Renderer) -> Self;
    /// Advances simulation and input logic once per frame.
    fn update(&mut self, ctx: &mut EngineContext<'_>);
    /// Submits 3D scene geometry, previews, and optional post-ASCII UI for rendering.
    fn render(&mut self, renderer: &mut Renderer, elapsed: f32);
}

struct Runner<G: GameApp> {
    title: String,
    initial_display: Option<DisplayConfig>,
    renderer: Option<Renderer>,
    game: Option<G>,
    input: InputState,
    start_time: Instant,
    last_frame: Instant,
}

impl<G: GameApp> ApplicationHandler for Runner<G> {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.renderer.is_none() {
            let mut attrs = Window::default_attributes().with_title(&self.title);
            if let Some(cfg) = self.initial_display {
                match cfg.window_mode {
                    WindowMode::Borderless => {
                        attrs = attrs.with_fullscreen(Some(Fullscreen::Borderless(None)));
                    }
                    WindowMode::Windowed => {
                        attrs = attrs.with_inner_size(PhysicalSize::new(
                            cfg.window_width.clamp(320, 7680),
                            cfg.window_height.clamp(240, 4320),
                        ));
                    }
                    WindowMode::Fullscreen => {
                        let fs = event_loop
                            .primary_monitor()
                            .and_then(|m| best_exclusive_video_mode(&m))
                            .map(Fullscreen::Exclusive)
                            .unwrap_or(Fullscreen::Borderless(None));
                        attrs = attrs.with_fullscreen(Some(fs));
                    }
                }
            }
            let window = Arc::new(event_loop.create_window(attrs).unwrap());
            let mut renderer =
                pollster::block_on(Renderer::new_with_display(window, self.initial_display));
            let game = G::init(&mut renderer);
            renderer.window().request_redraw();
            let now = Instant::now();
            self.start_time = now;
            self.last_frame = now;
            self.renderer = Some(renderer);
            self.game = Some(game);
        }
    }

    fn window_event(&mut self, event_loop: &ActiveEventLoop, _id: WindowId, event: WindowEvent) {
        match event {
            WindowEvent::CloseRequested => event_loop.exit(),
            WindowEvent::Resized(new_size) => {
                if let Some(renderer) = self.renderer.as_mut() {
                    renderer.resize(new_size);
                }
            }
            WindowEvent::ScaleFactorChanged { .. } => {
                if let Some(renderer) = self.renderer.as_mut() {
                    renderer.on_scale_factor_changed();
                }
            }
            WindowEvent::Focused(focused) => {
                if focused {
                    self.input.on_focus_gained();
                } else {
                    if let Some(renderer) = self.renderer.as_mut() {
                        renderer.set_cursor_captured(false);
                    }
                    self.input.on_focus_lost();
                }
            }
            WindowEvent::Ime(winit::event::Ime::Commit(text)) => {
                self.input.on_text_commit(&text);
            }
            WindowEvent::ModifiersChanged(mods) => {
                self.input.on_modifiers_changed(mods.state().alt_key());
            }
            WindowEvent::KeyboardInput { event, .. } => {
                self.input.on_key(
                    event.physical_key,
                    event.state,
                    event.repeat,
                    event.text.as_deref(),
                );
            }
            WindowEvent::MouseInput { state, button, .. } => {
                self.input.on_mouse_button(button, state);
            }
            WindowEvent::CursorMoved { position, .. } => {
                self.input.on_cursor_moved(position.x, position.y);
            }
            WindowEvent::CursorLeft { .. } => {
                self.input.on_cursor_left();
            }
            WindowEvent::MouseWheel { delta, .. } => {
                self.input.on_scroll(delta);
            }
            WindowEvent::RedrawRequested => {
                let dt = self.last_frame.elapsed().as_secs_f32().min(0.05);
                self.last_frame = Instant::now();
                let elapsed = self.start_time.elapsed().as_secs_f32();

                if let (Some(renderer), Some(game)) =
                    (self.renderer.as_mut(), self.game.as_mut())
                {
                    if renderer.is_minimized() {
                        self.input.end_frame();
                        return;
                    }
                    {
                        let mut ctx = EngineContext {
                            renderer,
                            input: &self.input,
                            dt,
                            elapsed,
                        };
                        game.update(&mut ctx);
                    }
                    game.render(renderer, elapsed);
                    self.input.end_frame();
                    renderer.window().request_redraw();
                }
            }
            _ => {}
        }
    }

    fn device_event(
        &mut self,
        _event_loop: &ActiveEventLoop,
        _device_id: DeviceId,
        event: DeviceEvent,
    ) {
        if let DeviceEvent::MouseMotion { delta: (dx, dy) } = event {
            self.input.on_raw_mouse_motion(dx, dy);
        }
    }
}

/// Opens a window with the given title and runs the [`GameApp`] event loop until closed.
pub fn run<G: GameApp>(title: impl Into<String>) {
    let event_loop = EventLoop::new().unwrap();
    let now = Instant::now();
    let mut runner = Runner::<G> {
        title: title.into(),
        initial_display: None,
        renderer: None,
        game: None,
        input: InputState::default(),
        start_time: now,
        last_frame: now,
    };
    event_loop.run_app(&mut runner).unwrap();
}

/// Opens a window configured with [`DisplayConfig`] (e.g., native borderless fullscreen at
/// startup, fixed-height internal 3D resolution, and VSync) and runs the [`GameApp`] event loop.
pub fn run_with_display<G: GameApp>(title: impl Into<String>, display: DisplayConfig) {
    let event_loop = EventLoop::new().unwrap();
    let now = Instant::now();
    let mut runner = Runner::<G> {
        title: title.into(),
        initial_display: Some(display),
        renderer: None,
        game: None,
        input: InputState::default(),
        start_time: now,
        last_frame: now,
    };
    event_loop.run_app(&mut runner).unwrap();
}