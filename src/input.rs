use glam::Vec2;
use std::collections::HashSet;
use winit::event::{ElementState, MouseButton, MouseScrollDelta};
use winit::keyboard::{KeyCode, PhysicalKey};

/// Frame-scoped keyboard, printable text, mouse button, cursor, raw motion, and scroll wheel state.
pub struct InputState {
    keys_held: HashSet<KeyCode>,
    keys_pressed: HashSet<KeyCode>,
    keys_repeated: HashSet<KeyCode>,
    keys_released: HashSet<KeyCode>,
    mouse_held: HashSet<MouseButton>,
    mouse_pressed: HashSet<MouseButton>,
    mouse_released: HashSet<MouseButton>,
    text_buffer: String,
    cursor_pos: Option<Vec2>,
    mouse_delta: Vec2,
    raw_mouse_delta: Vec2,
    has_raw_mouse_motion: bool,
    scroll_delta: f32,
    focused: bool,
}

impl Default for InputState {
    fn default() -> Self {
        Self {
            keys_held: HashSet::new(),
            keys_pressed: HashSet::new(),
            keys_repeated: HashSet::new(),
            keys_released: HashSet::new(),
            mouse_held: HashSet::new(),
            mouse_pressed: HashSet::new(),
            mouse_released: HashSet::new(),
            text_buffer: String::new(),
            cursor_pos: None,
            mouse_delta: Vec2::ZERO,
            raw_mouse_delta: Vec2::ZERO,
            has_raw_mouse_motion: false,
            scroll_delta: 0.0,
            focused: true,
        }
    }
}

impl InputState {
    /// Returns `true` while `key` is held down.
    pub fn key_held(&self, key: KeyCode) -> bool {
        self.keys_held.contains(&key)
    }

    /// Returns `true` on the frame `key` transitioned from up to down (excluding OS repeats).
    pub fn key_pressed(&self, key: KeyCode) -> bool {
        self.keys_pressed.contains(&key)
    }

    /// Returns `true` on initial press or OS key-repeat events (useful for held Backspace).
    pub fn key_pressed_or_repeated(&self, key: KeyCode) -> bool {
        self.keys_pressed.contains(&key) || self.keys_repeated.contains(&key)
    }

    /// Returns `true` on the frame `key` was released.
    pub fn key_released(&self, key: KeyCode) -> bool {
        self.keys_released.contains(&key)
    }

    /// Returns `true` while `button` is held down.
    pub fn mouse_held(&self, button: MouseButton) -> bool {
        self.mouse_held.contains(&button)
    }

    /// Returns `true` on the frame `button` transitioned from up to down.
    pub fn mouse_pressed(&self, button: MouseButton) -> bool {
        self.mouse_pressed.contains(&button)
    }

    /// Returns `true` on the frame `button` was released.
    pub fn mouse_released(&self, button: MouseButton) -> bool {
        self.mouse_released.contains(&button)
    }

    /// Printable text committed during this frame via keyboard or IME events.
    pub fn text_input(&self) -> &str {
        &self.text_buffer
    }

    /// Current cursor position in physical pixels, or `None` if outside the window.
    pub fn cursor_pos(&self) -> Option<Vec2> {
        self.cursor_pos
    }

    /// Current cursor position converted to logical UI points for `pixels_per_point`.
    pub fn cursor_pos_scaled(&self, pixels_per_point: f32) -> Option<Vec2> {
        let ppp = if pixels_per_point.is_finite() {
            pixels_per_point.clamp(0.5, 4.0)
        } else {
            1.0
        };
        self.cursor_pos.map(|p| p / ppp)
    }

    /// Accumulated cursor movement delta in physical pixels for this frame.
    pub fn mouse_delta(&self) -> Vec2 {
        self.mouse_delta
    }

    /// Accumulated raw hardware mouse delta (`DeviceEvent::MouseMotion`) for this frame while focused.
    pub fn raw_mouse_delta(&self) -> Vec2 {
        self.raw_mouse_delta
    }

    /// Returns `true` once raw hardware mouse motion events have been received.
    pub fn has_raw_mouse_motion(&self) -> bool {
        self.has_raw_mouse_motion
    }

    /// Returns `true` while the application window holds OS input focus.
    pub fn is_focused(&self) -> bool {
        self.focused
    }

    /// Accumulated vertical scroll delta (in line units) for this frame.
    pub fn scroll_delta(&self) -> f32 {
        self.scroll_delta
    }

    fn append_printable(&mut self, text: &str) {
        for ch in text.chars() {
            if !ch.is_control() {
                self.text_buffer.push(ch);
            }
        }
    }

    pub(crate) fn on_key(
        &mut self,
        key: PhysicalKey,
        state: ElementState,
        repeat: bool,
        text: Option<&str>,
    ) {
        let PhysicalKey::Code(code) = key else {
            return;
        };
        match state {
            ElementState::Pressed => {
                self.keys_held.insert(code);
                if repeat {
                    self.keys_repeated.insert(code);
                } else {
                    self.keys_pressed.insert(code);
                }
                if let Some(t) = text {
                    self.append_printable(t);
                }
            }
            ElementState::Released => {
                self.keys_held.remove(&code);
                self.keys_released.insert(code);
            }
        }
    }

    pub(crate) fn on_modifiers_changed(&mut self, alt_down: bool) {
        if !alt_down {
            if self.keys_held.remove(&KeyCode::AltLeft) {
                self.keys_released.insert(KeyCode::AltLeft);
            }
            if self.keys_held.remove(&KeyCode::AltRight) {
                self.keys_released.insert(KeyCode::AltRight);
            }
        }
    }

    pub(crate) fn on_text_commit(&mut self, text: &str) {
        self.append_printable(text);
    }

    pub(crate) fn on_mouse_button(&mut self, button: MouseButton, state: ElementState) {
        match state {
            ElementState::Pressed => {
                if self.mouse_held.insert(button) {
                    self.mouse_pressed.insert(button);
                }
            }
            ElementState::Released => {
                self.mouse_held.remove(&button);
                self.mouse_released.insert(button);
            }
        }
    }

    pub(crate) fn on_cursor_moved(&mut self, x: f64, y: f64) {
        let cur = Vec2::new(x as f32, y as f32);
        if let Some(prev) = self.cursor_pos {
            self.mouse_delta += cur - prev;
        }
        self.cursor_pos = Some(cur);
    }

    pub(crate) fn on_cursor_left(&mut self) {
        self.cursor_pos = None;
    }

    pub(crate) fn on_raw_mouse_motion(&mut self, dx: f64, dy: f64) {
        if !self.focused {
            return;
        }
        self.has_raw_mouse_motion = true;
        self.raw_mouse_delta += Vec2::new(dx as f32, dy as f32);
    }

    pub(crate) fn on_scroll(&mut self, delta: MouseScrollDelta) {
        let lines = match delta {
            MouseScrollDelta::LineDelta(_, y) => y,
            MouseScrollDelta::PixelDelta(pos) => pos.y as f32 * 0.02,
        };
        self.scroll_delta += lines;
    }

    pub(crate) fn on_focus_gained(&mut self) {
        self.focused = true;
        self.mouse_delta = Vec2::ZERO;
        self.raw_mouse_delta = Vec2::ZERO;
    }

    pub(crate) fn on_focus_lost(&mut self) {
        self.focused = false;
        self.keys_held.clear();
        self.keys_pressed.clear();
        self.keys_repeated.clear();
        self.keys_released.clear();
        self.mouse_held.clear();
        self.mouse_pressed.clear();
        self.mouse_released.clear();
        self.text_buffer.clear();
        self.cursor_pos = None;
        self.mouse_delta = Vec2::ZERO;
        self.raw_mouse_delta = Vec2::ZERO;
        self.scroll_delta = 0.0;
    }

    pub(crate) fn end_frame(&mut self) {
        self.keys_pressed.clear();
        self.keys_repeated.clear();
        self.keys_released.clear();
        self.mouse_pressed.clear();
        self.mouse_released.clear();
        self.text_buffer.clear();
        self.mouse_delta = Vec2::ZERO;
        self.raw_mouse_delta = Vec2::ZERO;
        self.scroll_delta = 0.0;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mouse_and_key_edge_states_reset_on_end_frame() {
        let mut input = InputState::default();
        input.on_mouse_button(MouseButton::Right, ElementState::Pressed);
        input.on_mouse_button(MouseButton::Right, ElementState::Pressed);
        assert!(input.mouse_pressed(MouseButton::Right));
        assert!(input.mouse_held(MouseButton::Right));
        assert!(!input.mouse_released(MouseButton::Right));

        input.on_key(
            PhysicalKey::Code(KeyCode::KeyA),
            ElementState::Pressed,
            false,
            Some("a"),
        );
        input.on_key(
            PhysicalKey::Code(KeyCode::KeyA),
            ElementState::Pressed,
            true,
            Some("a"),
        );
        input.on_key(
            PhysicalKey::Code(KeyCode::Enter),
            ElementState::Pressed,
            false,
            Some("\r\n\x08"),
        );
        input.on_text_commit("!\x1b");
        assert!(input.key_pressed(KeyCode::KeyA));
        assert_eq!(input.text_input(), "aa!");

        input.end_frame();
        assert!(!input.mouse_pressed(MouseButton::Right));
        assert!(input.mouse_held(MouseButton::Right));
        assert!(!input.key_pressed(KeyCode::KeyA));
        assert!(input.key_held(KeyCode::KeyA));
        assert_eq!(input.text_input(), "");

        input.on_mouse_button(MouseButton::Right, ElementState::Released);
        input.on_key(
            PhysicalKey::Code(KeyCode::KeyA),
            ElementState::Released,
            false,
            None,
        );
        assert!(input.mouse_released(MouseButton::Right));
        assert!(!input.mouse_held(MouseButton::Right));
        assert!(input.key_released(KeyCode::KeyA));
        assert!(!input.key_held(KeyCode::KeyA));

        input.end_frame();
        assert!(!input.mouse_released(MouseButton::Right));
        assert!(!input.key_released(KeyCode::KeyA));
    }

    #[test]
    fn raw_mouse_motion_gates_on_focus_and_clears_each_frame() {
        let mut input = InputState::default();
        assert!(input.is_focused());
        assert!(!input.has_raw_mouse_motion());

        input.on_raw_mouse_motion(12.5, -4.0);
        input.on_raw_mouse_motion(-2.5, 1.5);
        assert!(input.has_raw_mouse_motion());
        assert_eq!(input.raw_mouse_delta(), Vec2::new(10.0, -2.5));

        input.end_frame();
        assert_eq!(input.raw_mouse_delta(), Vec2::ZERO);

        input.on_focus_lost();
        assert!(!input.is_focused());
        input.on_raw_mouse_motion(50.0, 20.0);
        assert_eq!(input.raw_mouse_delta(), Vec2::ZERO);

        input.on_focus_gained();
        assert!(input.is_focused());
        input.on_raw_mouse_motion(3.0, -2.0);
        assert_eq!(input.raw_mouse_delta(), Vec2::new(3.0, -2.0));
    }

    #[test]
    fn modifiers_changed_clears_stale_alt_state() {
        let mut input = InputState::default();
        input.on_key(
            PhysicalKey::Code(KeyCode::AltLeft),
            ElementState::Pressed,
            false,
            None,
        );
        assert!(input.key_held(KeyCode::AltLeft));
        input.end_frame();

        input.on_modifiers_changed(false);
        assert!(!input.key_held(KeyCode::AltLeft));
        assert!(input.key_released(KeyCode::AltLeft));
    }
}
