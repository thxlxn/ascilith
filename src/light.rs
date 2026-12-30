use bytemuck::{Pod, Zeroable};
use glam::Vec3;

/// Maximum number of lights uploaded to the scene storage buffer per frame.
pub const MAX_POINT_LIGHTS: usize = 64;
/// Shadow tag for non-shadow-casting lights.
pub const SHADOW_KIND_NONE: u32 = 0;
/// Shadow tag for omnidirectional point lights using a cubemap array slot.
pub const SHADOW_KIND_POINT: u32 = 1;
/// Shadow tag for spotlights using a 2D perspective shadow array slot.
pub const SHADOW_KIND_SPOT: u32 = 2;

/// GPU-aligned omnidirectional point light or cone spotlight with optional shadows and fog clearing.
#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
pub struct PointLight {
    /// `xyz` = world position, `w` = attenuation radius.
    pub pos_radius: [f32; 4],
    /// `rgb` = linear HDR color, `w` = radial fog clear radius.
    pub color_fog: [f32; 4],
    /// `x` = cast shadows (`0.0`/`1.0`), `y` = fog pocket strength (`0..1`),
    /// `z` = optional spotlight shadow near-plane override (`> 0.0` overrides default `SHADOW_NEAR`),
    /// `w` = reserved.
    pub params: [f32; 4],
    /// Normalized spotlight forward direction (`[0; 3]` for omnidirectional point lights).
    pub direction: [f32; 3],
    /// Spotlight forward fog clear length (`0.0` disables the cone pocket).
    pub fog_cone_length: f32,
    /// Cosine of the spotlight inner cone half-angle.
    pub inner_cos: f32,
    /// Cosine of the spotlight outer cone half-angle.
    pub outer_cos: f32,
    /// Internal shadow-map kind assigned by the renderer.
    pub shadow_kind: u32,
    /// Internal shadow array slot index assigned by the renderer.
    pub shadow_slot: u32,
}

impl PointLight {
    /// Creates an omnidirectional point light at `position` with HDR `color` and `radius`.
    pub fn new(position: Vec3, color: Vec3, radius: f32) -> Self {
        Self {
            pos_radius: [position.x, position.y, position.z, radius],
            color_fog: [color.x, color.y, color.z, 0.0],
            params: [0.0, 0.0, 0.0, 0.0],
            direction: [0.0; 3],
            fog_cone_length: 0.0,
            inner_cos: -1.0,
            outer_cos: -1.0,
            shadow_kind: SHADOW_KIND_NONE,
            shadow_slot: 0,
        }
    }

    /// Enables or disables dynamic shadow casting for this light.
    pub fn with_shadows(mut self, enabled: bool) -> Self {
        self.params[0] = if enabled { 1.0 } else { 0.0 };
        self
    }

    /// Carves a radial fog-free pocket of `clear_radius` around the light position.
    pub fn with_fog_pocket(mut self, clear_radius: f32, strength: f32) -> Self {
        self.color_fog[3] = clear_radius;
        self.params[1] = strength;
        self
    }

    /// Converts this light into a spotlight oriented along `direction`.
    pub fn with_spot(mut self, direction: Vec3, inner_deg: f32, outer_deg: f32) -> Self {
        let dir = direction.try_normalize().unwrap_or(Vec3::NEG_Z);
        let outer = outer_deg.clamp(1.0, 85.0);
        let inner = inner_deg.clamp(0.0, outer - 0.25);
        self.direction = dir.to_array();
        self.inner_cos = inner.to_radians().cos();
        self.outer_cos = outer.to_radians().cos();
        if self.fog_cone_length <= 0.0 {
            self.fog_cone_length = self.pos_radius[3] * 2.2;
        }
        if self.params[1] <= 0.0 {
            self.params[1] = 0.88;
        }
        self
    }

    /// Configures the forward volumetric fog-clearing cone length and strength for a spotlight.
    pub fn with_fog_cone(mut self, cone_length: f32, strength: f32) -> Self {
        self.fog_cone_length = cone_length.max(0.0);
        self.params[1] = strength.clamp(0.0, 1.0);
        self
    }

    /// Overrides the near clipping plane distance used when rendering this spotlight's shadow map.
    ///
    /// Useful for body-mounted flashlights so the wearer's own torso or weapon receiver right in
    /// front of the emitter does not occlude the entire beam while still casting shadows from
    /// world and character geometry further downrange.
    pub fn with_shadow_near(mut self, near: f32) -> Self {
        self.params[2] = near.max(0.0);
        self
    }

    /// Optional spotlight shadow near-plane override (`None` falls back to renderer default).
    pub fn shadow_near_override(&self) -> Option<f32> {
        let v = self.params[2];
        if v.is_finite() && v > 0.005 {
            Some(v)
        } else {
            None
        }
    }

    /// World-space light position.
    pub fn position(&self) -> Vec3 {
        Vec3::new(self.pos_radius[0], self.pos_radius[1], self.pos_radius[2])
    }

    /// Attenuation radius.
    pub fn radius(&self) -> f32 {
        self.pos_radius[3]
    }

    /// Forward spotlight direction (zero vector for point lights).
    pub fn direction_vec(&self) -> Vec3 {
        Vec3::from_array(self.direction)
    }

    /// Returns `true` if this light is configured as a spotlight.
    pub fn is_spot(&self) -> bool {
        Vec3::from_array(self.direction).length_squared() > 0.5
    }

    /// Returns `true` if shadow casting is enabled for this light.
    pub fn casts_shadows(&self) -> bool {
        self.params[0] > 0.5
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::mem::offset_of;

    #[test]
    fn point_light_layout_matches_wgsl() {
        assert_eq!(size_of::<PointLight>(), 80);
        assert_eq!(size_of::<PointLight>() % 16, 0);
        assert_eq!(offset_of!(PointLight, pos_radius), 0);
        assert_eq!(offset_of!(PointLight, color_fog), 16);
        assert_eq!(offset_of!(PointLight, params), 32);
        assert_eq!(offset_of!(PointLight, direction), 48);
        assert_eq!(offset_of!(PointLight, fog_cone_length), 60);
        assert_eq!(offset_of!(PointLight, inner_cos), 64);
        assert_eq!(offset_of!(PointLight, outer_cos), 68);
        assert_eq!(offset_of!(PointLight, shadow_kind), 72);
        assert_eq!(offset_of!(PointLight, shadow_slot), 76);
    }

    #[test]
    fn spot_and_zeroed_invariants() {
        let zero = PointLight::zeroed();
        assert!(!zero.is_spot());
        assert!(!zero.casts_shadows());

        let point = PointLight::new(Vec3::new(1.0, 2.0, 3.0), Vec3::ONE, 6.0).with_shadows(true);
        assert!(!point.is_spot());
        assert!(point.casts_shadows());
        assert_eq!(point.position(), Vec3::new(1.0, 2.0, 3.0));
        assert_eq!(point.radius(), 6.0);

        let spot = PointLight::new(Vec3::ZERO, Vec3::ONE, 8.0)
            .with_spot(Vec3::new(0.0, 0.0, -2.0), 30.0, 25.0);
        assert!(spot.is_spot());
        assert!((spot.direction_vec() - Vec3::NEG_Z).length() < 1e-5);
        assert!(spot.inner_cos > spot.outer_cos);
        assert!(spot.fog_cone_length > 0.0);
        assert!(spot.params[1] > 0.0);
    }
}