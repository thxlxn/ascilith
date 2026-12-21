use glam::Vec2;
use std::collections::HashSet;
use winit::event::{ElementState, MouseButton, MouseScrollDelta};
use winit::keyboard::{KeyCode, PhysicalKey};

/// Frame-scoped keyboard, printable text, mouse button, cursor, and scroll wheel state.
#[derive(Default)]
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
    scroll_delta: f32,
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

    /// Accumulated cursor movement delta in physical pixels for this frame.
    pub fn mouse_delta(&self) -> Vec2 {
        self.mouse_delta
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

    pub(crate) fn on_scroll(&mut self, delta: MouseScrollDelta) {
        let lines = match delta {
            MouseScrollDelta::LineDelta(_, y) => y,
            MouseScrollDelta::PixelDelta(pos) => pos.y as f32 * 0.02,
        };
        self.scroll_delta += lines;
    }

    pub(crate) fn on_focus_lost(&mut self) {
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
}
