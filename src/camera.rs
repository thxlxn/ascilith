use glam::{Mat4, Vec2, Vec3, Vec4};

// Orbit & zoom exponential smoothing (1/s)
const YAW_SMOOTH_SHARPNESS: f32 = 11.5;
const ZOOM_SMOOTH_SHARPNESS: f32 = 9.5;

// Weighted target follow & movement look-ahead
const FOLLOW_XZ_SHARPNESS: f32 = 6.5;
const FOLLOW_Y_SHARPNESS: f32 = 8.0;
const LOOK_AHEAD_TIME: f32 = 0.16;
const LOOK_AHEAD_MAX_DIST: f32 = 0.75;
const LOOK_AHEAD_SHARPNESS: f32 = 3.0;

// Reactive orbit velocity lag impulse (conservative amplitudes for 10x13 ASCII grid)
const ORBIT_VEL_SMOOTH: f32 = 12.0;
const ORBIT_VEL_MAX: f32 = 5.0;
const ORBIT_SWAY_YAW_GAIN: f32 = 0.0045;
const ORBIT_SWAY_YAW_MAX_RAD: f32 = 0.014;
const ORBIT_SWAY_PITCH_GAIN: f32 = 0.0022;
const ORBIT_SWAY_PITCH_MAX_RAD: f32 = 0.008;
const ORBIT_SWAY_SPRING_FREQ: f32 = 8.5;
const ORBIT_SWAY_SPRING_DAMPING: f32 = 0.84;

// Low-frequency stride bob/sway (disabled when idle, tuned to avoid ASCII glyph shimmer)
const STRIDE_IDLE_THRESHOLD: f32 = 0.03;
const STRIDE_BLEND_SHARPNESS: f32 = 6.0;
const STRIDE_FREQ_WALK_HZ: f32 = 1.45;
const STRIDE_FREQ_RUN_HZ: f32 = 2.05;
const STRIDE_BOB_Y_MAX: f32 = 0.038;
const STRIDE_SWAY_X_MAX: f32 = 0.028;
const STRIDE_PITCH_MAX_RAD: f32 = 0.0022;

// Damped recoil / impact shake kick limits & spring tuning
const KICK_MAX_PITCH_RAD: f32 = 0.14;
const KICK_MAX_YAW_RAD: f32 = 0.14;
const KICK_MAX_OFFSET: f32 = 0.90;
const KICK_SPRING_FREQ: f32 = 15.5;
const KICK_SPRING_DAMPING: f32 = 0.80;

/// Damped orbital top-down camera with zoom-linked pitch, look-ahead, and reactive sway.
#[derive(Clone, Debug)]
pub struct OrbitCamera {
    /// Smoothed world-space focus point.
    pub target: Vec3,
    /// Current damped yaw angle in radians.
    pub yaw: f32,
    /// Target yaw angle in radians.
    pub target_yaw: f32,
    /// Current damped zoom multiplier.
    pub zoom: f32,
    /// Target zoom multiplier clamped to `[min_zoom, max_zoom]`.
    pub target_zoom: f32,
    /// Minimum allowed zoom multiplier (closest view).
    pub min_zoom: f32,
    /// Maximum allowed zoom multiplier (widest view).
    pub max_zoom: f32,
    /// Base orbit distance at zoom `1.0`.
    pub base_distance: f32,
    /// Pitch angle in degrees at [`Self::min_zoom`].
    pub pitch_close_deg: f32,
    /// Pitch angle in degrees at [`Self::max_zoom`].
    pub pitch_far_deg: f32,
    /// Vertical field of view in degrees.
    pub fov_deg: f32,
    /// Near clipping plane distance.
    pub near: f32,
    /// Far clipping plane distance.
    pub far: f32,
    look_ahead: Vec3,
    pending_orbit_delta: f32,
    orbit_vel: f32,
    orbit_sway_yaw: f32,
    orbit_sway_yaw_vel: f32,
    orbit_sway_pitch: f32,
    orbit_sway_pitch_vel: f32,
    stride_phase: f32,
    stride_weight: f32,
    stride_offset: Vec3,
    stride_pitch: f32,
    kick_pitch: f32,
    kick_pitch_vel: f32,
    kick_yaw: f32,
    kick_yaw_vel: f32,
    kick_offset: Vec3,
    kick_offset_vel: Vec3,
}

fn step_spring(value: &mut f32, vel: &mut f32, target: f32, omega: f32, zeta: f32, dt: f32) {
    let f = 1.0 + 2.0 * dt * zeta * omega;
    let oo = omega * omega;
    let hoo = dt * oo;
    let hhoo = dt * hoo;
    let det_inv = 1.0 / (f + hhoo);
    let det_x = f * *value + dt * *vel + hhoo * target;
    let det_v = *vel + hoo * (target - *value);
    *value = det_x * det_inv;
    *vel = det_v * det_inv;
}

impl OrbitCamera {
    /// Creates an orbital camera focused on `target` with sensible top-down defaults.
    pub fn new(target: Vec3) -> Self {
        Self {
            target,
            yaw: 0.0,
            target_yaw: 0.0,
            zoom: 1.0,
            target_zoom: 1.0,
            min_zoom: 0.45,
            max_zoom: 2.2,
            base_distance: 12.0,
            pitch_close_deg: 34.0,
            pitch_far_deg: 68.0,
            fov_deg: 42.0,
            near: 0.1,
            far: 140.0,
            look_ahead: Vec3::ZERO,
            pending_orbit_delta: 0.0,
            orbit_vel: 0.0,
            orbit_sway_yaw: 0.0,
            orbit_sway_yaw_vel: 0.0,
            orbit_sway_pitch: 0.0,
            orbit_sway_pitch_vel: 0.0,
            stride_phase: 0.0,
            stride_weight: 0.0,
            stride_offset: Vec3::ZERO,
            stride_pitch: 0.0,
            kick_pitch: 0.0,
            kick_pitch_vel: 0.0,
            kick_yaw: 0.0,
            kick_yaw_vel: 0.0,
            kick_offset: Vec3::ZERO,
            kick_offset_vel: Vec3::ZERO,
        }
    }

    /// Applies a spring-damped recoil or impact kick to pitch, yaw, and world offset.
    pub fn add_kick(&mut self, pitch_rad: f32, yaw_rad: f32, pos_offset: Vec3) {
        self.kick_pitch = (self.kick_pitch + pitch_rad).clamp(-KICK_MAX_PITCH_RAD, KICK_MAX_PITCH_RAD);
        self.kick_yaw = (self.kick_yaw + yaw_rad).clamp(-KICK_MAX_YAW_RAD, KICK_MAX_YAW_RAD);
        self.kick_offset = (self.kick_offset + pos_offset).clamp_length_max(KICK_MAX_OFFSET);
    }

    /// Adds `delta_rad` to the target orbit yaw angle and feeds reactive orbit sway.
    pub fn orbit_yaw(&mut self, delta_rad: f32) {
        self.target_yaw += delta_rad;
        self.pending_orbit_delta += delta_rad;
    }

    /// Adjusts target zoom by `delta`, clamped to `[min_zoom, max_zoom]`.
    pub fn zoom_by(&mut self, delta: f32) {
        self.target_zoom = (self.target_zoom + delta).clamp(self.min_zoom, self.max_zoom);
    }

    /// Exponentially interpolates `target` toward `desired_target`.
    pub fn follow(&mut self, desired_target: Vec3, dt: f32, sharpness: f32) {
        let alpha = 1.0 - (-sharpness * dt).exp();
        self.target = self.target.lerp(desired_target, alpha);
    }

    /// Advances smoothed orbit/zoom targets, weighted follow + look-ahead, and reactive sway.
    pub fn update(
        &mut self,
        desired_target: Vec3,
        target_vel_xz: Vec2,
        speed_norm: f32,
        dt: f32,
    ) {
        if dt <= 0.0 {
            return;
        }

        // Smooth yaw & zoom toward their targets with exponential damping
        self.target_zoom = self.target_zoom.clamp(self.min_zoom, self.max_zoom);
        let yaw_alpha = 1.0 - (-YAW_SMOOTH_SHARPNESS * dt).exp();
        self.yaw += (self.target_yaw - self.yaw) * yaw_alpha;

        let zoom_alpha = 1.0 - (-ZOOM_SMOOTH_SHARPNESS * dt).exp();
        self.zoom = (self.zoom + (self.target_zoom - self.zoom) * zoom_alpha)
            .clamp(self.min_zoom, self.max_zoom);

        // Weighted movement look-ahead + lagged follow on camera.target
        let raw_lead = target_vel_xz * LOOK_AHEAD_TIME;
        let clamped_lead = raw_lead.clamp_length_max(LOOK_AHEAD_MAX_DIST);
        let desired_lead = Vec3::new(clamped_lead.x, 0.0, clamped_lead.y);
        let lead_alpha = 1.0 - (-LOOK_AHEAD_SHARPNESS * dt).exp();
        self.look_ahead = self.look_ahead.lerp(desired_lead, lead_alpha);

        let follow_goal = desired_target + self.look_ahead;
        let xz_alpha = 1.0 - (-FOLLOW_XZ_SHARPNESS * dt).exp();
        let y_alpha = 1.0 - (-FOLLOW_Y_SHARPNESS * dt).exp();
        self.target.x += (follow_goal.x - self.target.x) * xz_alpha;
        self.target.z += (follow_goal.z - self.target.z) * xz_alpha;
        self.target.y += (follow_goal.y - self.target.y) * y_alpha;

        // Micro yaw/pitch lag impulse tied to MMB orbit velocity with gentle settle
        let instant_orbit_vel = if dt > 1e-5 {
            (self.pending_orbit_delta / dt).clamp(-ORBIT_VEL_MAX, ORBIT_VEL_MAX)
        } else {
            0.0
        };
        self.pending_orbit_delta = 0.0;

        let orbit_vel_alpha = 1.0 - (-ORBIT_VEL_SMOOTH * dt).exp();
        self.orbit_vel += (instant_orbit_vel - self.orbit_vel) * orbit_vel_alpha;
        if self.orbit_vel.abs() < 1e-4 && instant_orbit_vel == 0.0 {
            self.orbit_vel = 0.0;
        }

        let desired_sway_yaw = (-self.orbit_vel * ORBIT_SWAY_YAW_GAIN)
            .clamp(-ORBIT_SWAY_YAW_MAX_RAD, ORBIT_SWAY_YAW_MAX_RAD);
        let desired_sway_pitch = (self.orbit_vel.abs() * ORBIT_SWAY_PITCH_GAIN)
            .clamp(0.0, ORBIT_SWAY_PITCH_MAX_RAD);

        step_spring(
            &mut self.orbit_sway_yaw,
            &mut self.orbit_sway_yaw_vel,
            desired_sway_yaw,
            ORBIT_SWAY_SPRING_FREQ,
            ORBIT_SWAY_SPRING_DAMPING,
            dt,
        );
        step_spring(
            &mut self.orbit_sway_pitch,
            &mut self.orbit_sway_pitch_vel,
            desired_sway_pitch,
            ORBIT_SWAY_SPRING_FREQ,
            ORBIT_SWAY_SPRING_DAMPING,
            dt,
        );
        if desired_sway_yaw == 0.0
            && self.orbit_sway_yaw.abs() < 1e-5
            && self.orbit_sway_yaw_vel.abs() < 1e-5
        {
            self.orbit_sway_yaw = 0.0;
            self.orbit_sway_yaw_vel = 0.0;
        }
        if desired_sway_pitch == 0.0
            && self.orbit_sway_pitch.abs() < 1e-5
            && self.orbit_sway_pitch_vel.abs() < 1e-5
        {
            self.orbit_sway_pitch = 0.0;
            self.orbit_sway_pitch_vel = 0.0;
        }

        // Low-frequency stride bob/sway scaled by normalized ground speed (off when idle)
        let speed_clamped = speed_norm.clamp(0.0, 1.0);
        let target_stride_weight = if speed_clamped > STRIDE_IDLE_THRESHOLD {
            ((speed_clamped - STRIDE_IDLE_THRESHOLD) / (1.0 - STRIDE_IDLE_THRESHOLD))
                .clamp(0.0, 1.0)
        } else {
            0.0
        };
        let stride_alpha = 1.0 - (-STRIDE_BLEND_SHARPNESS * dt).exp();
        self.stride_weight += (target_stride_weight - self.stride_weight) * stride_alpha;

        if self.stride_weight < 1e-4 && target_stride_weight == 0.0 {
            self.stride_weight = 0.0;
            self.stride_offset = Vec3::ZERO;
            self.stride_pitch = 0.0;
        } else {
            let step_hz = STRIDE_FREQ_WALK_HZ
                + (STRIDE_FREQ_RUN_HZ - STRIDE_FREQ_WALK_HZ) * self.stride_weight;
            self.stride_phase = (self.stride_phase + dt * step_hz) % 2.0;

            let bob_y = (self.stride_phase * std::f32::consts::TAU).sin()
                * STRIDE_BOB_Y_MAX
                * self.stride_weight;
            let sway_x = (self.stride_phase * std::f32::consts::PI).sin()
                * STRIDE_SWAY_X_MAX
                * self.stride_weight;
            let right = self.right_xz();
            self.stride_offset = right * sway_x + Vec3::Y * bob_y;
            self.stride_pitch = (self.stride_phase * std::f32::consts::TAU).cos()
                * STRIDE_PITCH_MAX_RAD
                * self.stride_weight;
        }

        // Damped spring decay for recoil / impact shake kicks
        step_spring(
            &mut self.kick_pitch,
            &mut self.kick_pitch_vel,
            0.0,
            KICK_SPRING_FREQ,
            KICK_SPRING_DAMPING,
            dt,
        );
        step_spring(
            &mut self.kick_yaw,
            &mut self.kick_yaw_vel,
            0.0,
            KICK_SPRING_FREQ,
            KICK_SPRING_DAMPING,
            dt,
        );
        step_spring(
            &mut self.kick_offset.x,
            &mut self.kick_offset_vel.x,
            0.0,
            KICK_SPRING_FREQ,
            KICK_SPRING_DAMPING,
            dt,
        );
        step_spring(
            &mut self.kick_offset.y,
            &mut self.kick_offset_vel.y,
            0.0,
            KICK_SPRING_FREQ,
            KICK_SPRING_DAMPING,
            dt,
        );
        step_spring(
            &mut self.kick_offset.z,
            &mut self.kick_offset_vel.z,
            0.0,
            KICK_SPRING_FREQ,
            KICK_SPRING_DAMPING,
            dt,
        );
        if self.kick_pitch.abs() < 1e-5 && self.kick_pitch_vel.abs() < 1e-5 {
            self.kick_pitch = 0.0;
            self.kick_pitch_vel = 0.0;
        }
        if self.kick_yaw.abs() < 1e-5 && self.kick_yaw_vel.abs() < 1e-5 {
            self.kick_yaw = 0.0;
            self.kick_yaw_vel = 0.0;
        }
        if self.kick_offset.x.abs() < 1e-5 && self.kick_offset_vel.x.abs() < 1e-5 {
            self.kick_offset.x = 0.0;
            self.kick_offset_vel.x = 0.0;
        }
        if self.kick_offset.y.abs() < 1e-5 && self.kick_offset_vel.y.abs() < 1e-5 {
            self.kick_offset.y = 0.0;
            self.kick_offset_vel.y = 0.0;
        }
        if self.kick_offset.z.abs() < 1e-5 && self.kick_offset_vel.z.abs() < 1e-5 {
            self.kick_offset.z = 0.0;
            self.kick_offset_vel.z = 0.0;
        }
    }

    /// Camera forward direction projected onto the horizontal XZ plane.
    pub fn forward_xz(&self) -> Vec3 {
        Vec3::new(-self.yaw.sin(), 0.0, -self.yaw.cos())
    }

    /// Camera right direction projected onto the horizontal XZ plane.
    pub fn right_xz(&self) -> Vec3 {
        Vec3::new(self.yaw.cos(), 0.0, -self.yaw.sin())
    }

    /// Zoom-linked pitch angle in radians before reactive sway/kicks.
    pub fn pitch_rad(&self) -> f32 {
        let span = (self.max_zoom - self.min_zoom).max(1e-4);
        let t = ((self.zoom - self.min_zoom) / span).clamp(0.0, 1.0);
        let curved = t.powf(0.70);
        let deg = self.pitch_close_deg + (self.pitch_far_deg - self.pitch_close_deg) * curved;
        deg.to_radians()
    }

    fn render_target(&self) -> Vec3 {
        self.target + self.stride_offset + self.kick_offset
    }

    fn render_yaw(&self) -> f32 {
        self.yaw + self.orbit_sway_yaw + self.kick_yaw
    }

    fn render_pitch_rad(&self) -> f32 {
        (self.pitch_rad() + self.orbit_sway_pitch + self.stride_pitch + self.kick_pitch)
            .clamp(10.0_f32.to_radians(), 82.0_f32.to_radians())
    }

    /// Computed world-space camera eye position including sway and kicks.
    pub fn eye_position(&self) -> Vec3 {
        let dist = self.base_distance * self.zoom;
        let pitch = self.render_pitch_rad();
        let yaw = self.render_yaw();
        let horiz = dist * pitch.cos();
        let vert = dist * pitch.sin();
        let offset = Vec3::new(yaw.sin() * horiz, vert, yaw.cos() * horiz);
        self.render_target() + offset
    }

    /// Right-handed view matrix matching [`Self::eye_position`].
    pub fn view_matrix(&self) -> Mat4 {
        let eye = self.eye_position();
        glam::camera::rh::view::look_at_mat4(eye, self.render_target(), Vec3::Y)
    }

    /// Combined DirectX/WebGPU view-projection matrix for the given viewport `aspect`.
    pub fn view_proj(&self, aspect: f32) -> Mat4 {
        let view = self.view_matrix();
        let proj = glam::camera::rh::proj::directx::perspective(
            self.fov_deg.to_radians(),
            aspect,
            self.near,
            self.far,
        );
        proj * view
    }

    /// Extracts the 6 inward-facing, normalized view-frustum planes
    /// (`[left, right, bottom, top, near, far]`) for DirectX/WebGPU clip space (`z in [0, w]`).
    pub fn frustum_planes(&self, aspect: f32) -> [Vec4; 6] {
        extract_frustum_planes(self.view_proj(aspect))
    }

    /// Unprojects a screen pixel coordinate into a world-space `(origin, direction)` ray.
    pub fn screen_to_ray(&self, screen_px: Vec2, viewport: Vec2) -> (Vec3, Vec3) {
        let vw = viewport.x.max(1.0);
        let vh = viewport.y.max(1.0);
        let aspect = vw / vh;
        let ndc_x = (screen_px.x / vw) * 2.0 - 1.0;
        let ndc_y = 1.0 - (screen_px.y / vh) * 2.0;
        let inv_vp = self.view_proj(aspect).inverse();
        let near_pt = inv_vp.project_point3(Vec3::new(ndc_x, ndc_y, 0.0));
        let far_pt = inv_vp.project_point3(Vec3::new(ndc_x, ndc_y, 1.0));
        let eye = self.eye_position();
        let dir = (far_pt - near_pt)
            .try_normalize()
            .unwrap_or_else(|| (self.render_target() - eye).normalize_or_zero());
        (eye, dir)
    }

    /// Intersects the ray through `screen_px` with the horizontal plane `y = plane_y`.
    pub fn screen_to_plane(&self, screen_px: Vec2, viewport: Vec2, plane_y: f32) -> Option<Vec3> {
        let (origin, dir) = self.screen_to_ray(screen_px, viewport);
        if !dir.y.is_finite() || dir.y.abs() < 1e-6 {
            return None;
        }
        let t = (plane_y - origin.y) / dir.y;
        if !t.is_finite() || t < 0.0 {
            return None;
        }
        Some(origin + dir * t)
    }

    /// Projects a world-space point into screen pixel coordinates, returning `None` if behind the camera.
    pub fn world_to_screen(&self, world_pos: Vec3, viewport: Vec2) -> Option<Vec2> {
        if viewport.x <= 0.0 || viewport.y <= 0.0 {
            return None;
        }
        let aspect = viewport.x / viewport.y;
        let clip = self.view_proj(aspect) * world_pos.extend(1.0);
        if !clip.w.is_finite() || clip.w <= 1e-5 || clip.z < 0.0 {
            return None;
        }
        let ndc = clip.truncate() / clip.w;
        Some(Vec2::new(
            (ndc.x * 0.5 + 0.5) * viewport.x,
            (0.5 - ndc.y * 0.5) * viewport.y,
        ))
    }
}

/// Extracts the 6 inward-facing, normalized frustum planes (`[left, right, bottom, top, near, far]`)
/// from a DirectX/WebGPU projection-view matrix (`x, y in [-w, w]`, `z in [0, w]`).
/// Each plane `(nx, ny, nz, d)` satisfies `nx*x + ny*y + nz*z + d >= 0` inside the frustum.
pub fn extract_frustum_planes(view_proj: Mat4) -> [Vec4; 6] {
    let r0 = view_proj.row(0);
    let r1 = view_proj.row(1);
    let r2 = view_proj.row(2);
    let r3 = view_proj.row(3);
    let raw = [
        r3 + r0, // Left   (x >= -w)
        r3 - r0, // Right  (x <=  w)
        r3 + r1, // Bottom (y >= -w)
        r3 - r1, // Top    (y <=  w)
        r2,      // Near   (z >=  0)
        r3 - r2, // Far    (z <=  w)
    ];
    raw.map(|p| {
        let len = p.truncate().length();
        if len > 1e-8 && len.is_finite() {
            p / len
        } else {
            p
        }
    })
}

/// Tests whether an axis-aligned bounding box `[min, max]` intersects (or lies inside)
/// the frustum defined by 6 inward-facing planes from [`extract_frustum_planes`] or
/// [`OrbitCamera::frustum_planes`].
pub fn aabb_intersects_frustum(planes: &[Vec4; 6], min: Vec3, max: Vec3) -> bool {
    for p in planes {
        let px = if p.x >= 0.0 { max.x } else { min.x };
        let py = if p.y >= 0.0 { max.y } else { min.y };
        let pz = if p.z >= 0.0 { max.z } else { min.z };
        if p.x * px + p.y * py + p.z * pz + p.w < 0.0 {
            return false;
        }
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn screen_world_round_trip_and_behind_camera() {
        let cam = OrbitCamera::new(Vec3::new(1.0, 0.5, -2.0));
        let vp = Vec2::new(1280.0, 720.0);
        let world_pt = Vec3::new(3.25, 0.0, -4.5);

        let screen = cam
            .world_to_screen(world_pt, vp)
            .expect("Point in front of camera should project");
        let recovered = cam
            .screen_to_plane(screen, vp, 0.0)
            .expect("Ray should hit y=0 plane");
        assert!(
            (recovered - world_pt).length() < 1e-3,
            "expected {world_pt:?}, got {recovered:?}"
        );

        let eye = cam.eye_position();
        let behind = eye + (eye - cam.render_target()).normalize() * 5.0;
        assert!(cam.world_to_screen(behind, vp).is_none());
    }

    #[test]
    fn recoil_kick_applies_and_decays_to_zero() {
        let mut cam = OrbitCamera::new(Vec3::ZERO);
        let base_eye = cam.eye_position();

        cam.add_kick(0.08, -0.05, Vec3::new(0.2, 0.1, -0.15));
        assert!((cam.eye_position() - base_eye).length() > 0.05);

        for _ in 0..180 {
            cam.update(Vec3::ZERO, Vec2::ZERO, 0.0, 1.0 / 60.0);
        }
        assert!(
            (cam.eye_position() - base_eye).length() < 1e-4,
            "Kick should decay cleanly back to baseline"
        );
    }

    #[test]
    fn frustum_planes_accept_visible_and_reject_outside_aabbs() {
        let cam = OrbitCamera::new(Vec3::ZERO);
        let planes = cam.frustum_planes(16.0 / 9.0);

        for p in &planes {
            let n_len = p.truncate().length();
            assert!((n_len - 1.0).abs() < 1e-4, "plane normal should be unit length: {n_len}");
        }

        // Target center box -> visible
        assert!(aabb_intersects_frustum(
            &planes,
            Vec3::new(-1.0, -1.0, -1.0),
            Vec3::new(1.0, 1.0, 1.0)
        ));
        // Behind camera eye -> culled
        let eye = cam.eye_position();
        let behind = eye + (eye - cam.target).normalize() * 10.0;
        assert!(!aabb_intersects_frustum(
            &planes,
            behind - Vec3::ONE,
            behind + Vec3::ONE
        ));
        // Far to the right -> culled
        assert!(!aabb_intersects_frustum(
            &planes,
            Vec3::new(60.0, -1.0, -1.0),
            Vec3::new(62.0, 1.0, 1.0)
        ));
        // Past far plane -> culled
        let forward = (cam.target - eye).normalize();
        let past_far = eye + forward * (cam.far + 20.0);
        assert!(!aabb_intersects_frustum(
            &planes,
            past_far - Vec3::ONE,
            past_far + Vec3::ONE
        ));
    }
}