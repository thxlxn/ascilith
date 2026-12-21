use glam::{Vec2, Vec3};
use std::f32::consts::{PI, TAU};
use std::sync::OnceLock;

/// Number of polar rays sampled by [`VisibilityField`].
pub const VISIBILITY_RAY_COUNT: usize = 512;
const INV_TAU_BINS: f32 = (VISIBILITY_RAY_COUNT as f32) / TAU;
const DEFAULT_MAX_RANGE: f32 = 1000.0;

/// Elevation-filtered 2D wall segment that blocks line-of-sight rays.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct OccluderSegment {
    /// Start point in world XZ coordinates.
    pub a: Vec2,
    /// End point in world XZ coordinates.
    pub b: Vec2,
    /// Minimum world Y elevation where the occluder is active.
    pub min_y: f32,
    /// Maximum world Y elevation where the occluder is active.
    pub max_y: f32,
}

impl OccluderSegment {
    /// Creates an elevation-filtered occluder segment between XZ points `a` and `b`.
    pub fn new(a: Vec2, b: Vec2, min_y: f32, max_y: f32) -> Self {
        Self {
            a,
            b,
            min_y: min_y.min(max_y),
            max_y: min_y.max(max_y),
        }
    }

    /// Expands a 3D axis-aligned box into its four vertical XZ wall segments.
    pub fn from_aabb_xz(min: Vec3, max: Vec3) -> [Self; 4] {
        let lo = min.min(max);
        let hi = min.max(max);
        let c00 = Vec2::new(lo.x, lo.z);
        let c10 = Vec2::new(hi.x, lo.z);
        let c11 = Vec2::new(hi.x, hi.z);
        let c01 = Vec2::new(lo.x, hi.z);
        [
            Self::new(c00, c10, lo.y, hi.y),
            Self::new(c10, c11, lo.y, hi.y),
            Self::new(c11, c01, lo.y, hi.y),
            Self::new(c01, c00, lo.y, hi.y),
        ]
    }
}

/// Parameters controlling a [`VisibilityField::compute`] sweep.
#[derive(Copy, Clone, Debug)]
pub struct VisibilityParams {
    /// Eye-level world origin of the viewer.
    pub origin: Vec3,
    /// Forward aim direction in world XZ coordinates.
    pub aim_dir: Vec2,
    /// Half-angle of the full visibility cone in degrees.
    pub cone_half_angle_deg: f32,
    /// Omnidirectional close-range awareness radius around `origin`.
    pub peripheral_radius: f32,
    /// Maximum raycast distance in world units.
    pub max_range: f32,
}

fn ray_dirs() -> &'static [Vec2; VISIBILITY_RAY_COUNT] {
    static RAY_DIRS: OnceLock<[Vec2; VISIBILITY_RAY_COUNT]> = OnceLock::new();
    RAY_DIRS.get_or_init(|| {
        std::array::from_fn(|i| {
            let theta = (i as f32) * (TAU / VISIBILITY_RAY_COUNT as f32);
            Vec2::new(theta.cos(), theta.sin())
        })
    })
}

#[inline]
fn cross2(a: Vec2, b: Vec2) -> f32 {
    a.x * b.y - a.y * b.x
}

#[inline]
fn smoothstep(edge0: f32, edge1: f32, x: f32) -> f32 {
    let span = edge1 - edge0;
    if span.abs() < 1e-6 {
        return if x >= edge1 { 1.0 } else { 0.0 };
    }
    let t = ((x - edge0) / span).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

#[inline]
fn wrap_angle_0_tau(angle: f32) -> f32 {
    let a = angle % TAU;
    if a < 0.0 { a + TAU } else { a }
}

/// Polar 2D line-of-sight distance table used for both GPU shroud masking and gameplay queries.
pub struct VisibilityField {
    origin: Vec3,
    aim_dir_xz: Vec2,
    cone_inner_cos: f32,
    cone_outer_cos: f32,
    peripheral_radius: f32,
    max_range: f32,
    distances: [f32; VISIBILITY_RAY_COUNT],
}

impl Default for VisibilityField {
    fn default() -> Self {
        Self::new()
    }
}

impl VisibilityField {
    /// Creates an unoccluded default visibility field.
    pub fn new() -> Self {
        Self {
            origin: Vec3::ZERO,
            aim_dir_xz: Vec2::NEG_Y,
            cone_inner_cos: -1.0,
            cone_outer_cos: -1.0,
            peripheral_radius: 4.0,
            max_range: DEFAULT_MAX_RANGE,
            distances: [DEFAULT_MAX_RANGE; VISIBILITY_RAY_COUNT],
        }
    }

    /// Casts 512 polar rays against elevation-filtered occluder segments with zero heap allocations.
    pub fn compute(&mut self, params: VisibilityParams, segments: &[OccluderSegment]) {
        let origin = params.origin;
        let origin_xz = Vec2::new(origin.x, origin.z);
        let aim_dir_xz = params.aim_dir.try_normalize().unwrap_or(Vec2::NEG_Y);
        let half_rad = params.cone_half_angle_deg.clamp(5.0, 175.0).to_radians();
        let outer_rad = (half_rad + 0.22).min(PI);
        let cone_inner_cos = half_rad.cos();
        let cone_outer_cos = outer_rad.cos().min(cone_inner_cos - 0.002);
        let peripheral_radius = params.peripheral_radius.max(0.0);
        let max_range = params.max_range.max(0.1);

        self.origin = origin;
        self.aim_dir_xz = aim_dir_xz;
        self.cone_inner_cos = cone_inner_cos;
        self.cone_outer_cos = cone_outer_cos;
        self.peripheral_radius = peripheral_radius;
        self.max_range = max_range;
        self.distances.fill(max_range);

        let dirs = ray_dirs();
        let mask = VISIBILITY_RAY_COUNT - 1;

        for seg in segments {
            if origin.y < seg.min_y || origin.y > seg.max_y {
                continue;
            }
            let s = seg.b - seg.a;
            if s.length_squared() < 1e-8 {
                continue;
            }

            let pa = seg.a - origin_xz;
            let pb = seg.b - origin_xz;
            let da_sq = pa.length_squared();
            let db_sq = pb.length_squared();

            let (start_bin, count) = if da_sq < 1e-6 || db_sq < 1e-6 {
                (0usize, VISIBILITY_RAY_COUNT)
            } else {
                let a0 = wrap_angle_0_tau(pa.y.atan2(pa.x));
                let a1 = wrap_angle_0_tau(pb.y.atan2(pb.x));
                let ccw = wrap_angle_0_tau(a1 - a0);
                let (arc_start, arc_span) = if ccw <= PI {
                    (a0, ccw)
                } else {
                    (a1, TAU - ccw)
                };
                if arc_span >= PI - 0.02 {
                    (0usize, VISIBILITY_RAY_COUNT)
                } else {
                    let b_start = (arc_start * INV_TAU_BINS).floor() as isize - 1;
                    let b_end = ((arc_start + arc_span) * INV_TAU_BINS).ceil() as isize + 1;
                    let span = (b_end - b_start + 1).clamp(1, VISIBILITY_RAY_COUNT as isize) as usize;
                    ((b_start.rem_euclid(VISIBILITY_RAY_COUNT as isize)) as usize, span)
                }
            };

            for step in 0..count {
                let bin = (start_bin + step) & mask;
                let d = dirs[bin];
                let denom = cross2(d, s);
                if denom.abs() > 1e-7 {
                    let t = cross2(pa, s) / denom;
                    if t >= 0.0 && t < self.distances[bin] {
                        let u = cross2(pa, d) / denom;
                        if (-1e-5..=1.0 + 1e-5).contains(&u) {
                            self.distances[bin] = t;
                        }
                    }
                }
            }
        }
    }

    /// Interpolates the unoccluded distance along XZ offset `delta_xz`.
    pub fn sample_max_distance(&self, delta_xz: Vec2) -> f32 {
        let angle = wrap_angle_0_tau(delta_xz.y.atan2(delta_xz.x));
        let bin_f = angle * INV_TAU_BINS;
        let mask = VISIBILITY_RAY_COUNT - 1;
        let b0 = (bin_f.floor() as usize) & mask;
        let b1 = (b0 + 1) & mask;
        let frac = bin_f - bin_f.floor();
        self.distances[b0] + (self.distances[b1] - self.distances[b0]) * frac
    }

    /// Returns smooth visibility factor in `[0.0, 1.0]` for gameplay culling/hiding.
    pub fn is_visible(&self, world_pos: Vec3) -> f32 {
        let delta_xz = Vec2::new(world_pos.x - self.origin.x, world_pos.z - self.origin.z);
        let dist = delta_xz.length();
        if dist >= self.max_range {
            return 0.0;
        }
        if dist < 1e-4 {
            return 1.0;
        }
        let occluder_dist = self.sample_max_distance(delta_xz);
        let wall_vis = 1.0 - smoothstep(occluder_dist + 0.12, occluder_dist + 0.65, dist);
        let dir_xz = delta_xz / dist;
        let cos_a = dir_xz.dot(self.aim_dir_xz);
        let cone_vis = smoothstep(self.cone_outer_cos, self.cone_inner_cos, cos_a)
            * (1.0 - smoothstep(self.max_range * 0.85, self.max_range, dist));
        let periph_vis = 1.0 - smoothstep(self.peripheral_radius * 0.62, self.peripheral_radius, dist);
        (wall_vis * cone_vis.max(periph_vis)).clamp(0.0, 1.0)
    }

    /// Raw polar hit distances indexed by angle around `origin`.
    pub fn distances(&self) -> &[f32; VISIBILITY_RAY_COUNT] {
        &self.distances
    }

    /// Viewer origin used in the last [`Self::compute`] call.
    pub fn origin(&self) -> Vec3 {
        self.origin
    }

    /// Normalized aim direction in XZ used in the last [`Self::compute`] call.
    pub fn aim_dir_xz(&self) -> Vec2 {
        self.aim_dir_xz
    }

    /// Inner and outer aim-cone cosine thresholds.
    pub fn cone_cos(&self) -> (f32, f32) {
        (self.cone_inner_cos, self.cone_outer_cos)
    }

    /// Close-range peripheral awareness radius in world units.
    pub fn peripheral_radius(&self) -> f32 {
        self.peripheral_radius
    }

    /// Maximum raycast range in world units.
    pub fn max_range(&self) -> f32 {
        self.max_range
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cone_and_peripheral_awareness() {
        let mut field = VisibilityField::new();
        field.compute(
            VisibilityParams {
                origin: Vec3::new(0.0, 1.5, 0.0),
                aim_dir: Vec2::new(1.0, 0.0),
                cone_half_angle_deg: 45.0,
                peripheral_radius: 3.5,
                max_range: 20.0,
            },
            &[],
        );

        assert!(field.is_visible(Vec3::new(10.0, 1.0, 0.0)) > 0.99);
        assert!(field.is_visible(Vec3::new(-2.0, 1.0, 0.0)) > 0.95);
        assert!(field.is_visible(Vec3::new(-8.0, 1.0, 0.0)) < 0.01);
        assert_eq!(field.is_visible(Vec3::new(25.0, 1.0, 0.0)), 0.0);
    }

    #[test]
    fn wall_blocks_across_seam_and_aabb_corners() {
        let mut field = VisibilityField::new();
        // Wall straddling +X axis (angle 0 / 2*PI wraparound seam)
        let seam_wall = OccluderSegment::new(
            Vec2::new(5.0, -3.0),
            Vec2::new(5.0, 3.0),
            0.0,
            3.0,
        );
        // Box on -X side (angle PI)
        let box_segs = OccluderSegment::from_aabb_xz(
            Vec3::new(-7.0, 0.0, -2.0),
            Vec3::new(-5.0, 3.0, 2.0),
        );
        let mut segs = vec![seam_wall];
        segs.extend_from_slice(&box_segs);

        field.compute(
            VisibilityParams {
                origin: Vec3::new(0.0, 1.4, 0.0),
                aim_dir: Vec2::new(1.0, 0.0),
                cone_half_angle_deg: 175.0,
                peripheral_radius: 20.0,
                max_range: 25.0,
            },
            &segs,
        );

        assert!(field.is_visible(Vec3::new(4.0, 1.0, 0.0)) > 0.95);
        assert!(field.is_visible(Vec3::new(8.0, 1.0, 0.0)) < 0.01);
        assert!(field.is_visible(Vec3::new(-4.0, 1.0, 0.0)) > 0.95);
        assert!(field.is_visible(Vec3::new(-10.0, 1.0, 0.0)) < 0.01);
        assert!(field.is_visible(Vec3::new(10.0, 1.0, 8.0)) > 0.95);
    }

    #[test]
    fn elevation_filters_low_cover_and_overhead_viaducts() {
        let mut field = VisibilityField::new();
        let segs = [
            // Low barrier below eye height
            OccluderSegment::new(Vec2::new(4.0, -3.0), Vec2::new(4.0, 3.0), 0.0, 1.0),
            // Overhead viaduct above eye height
            OccluderSegment::new(Vec2::new(-4.0, -3.0), Vec2::new(-4.0, 3.0), 2.5, 4.0),
            // Full-height wall blocking eye height
            OccluderSegment::new(Vec2::new(0.0, -5.0), Vec2::new(0.0, -3.0), 0.0, 3.0),
        ];

        field.compute(
            VisibilityParams {
                origin: Vec3::new(0.0, 1.5, 0.0),
                aim_dir: Vec2::new(1.0, 0.0),
                cone_half_angle_deg: 175.0,
                peripheral_radius: 20.0,
                max_range: 20.0,
            },
            &segs,
        );

        assert!(field.is_visible(Vec3::new(8.0, 1.0, 0.0)) > 0.95);
        assert!(field.is_visible(Vec3::new(-8.0, 1.0, 0.0)) > 0.95);

        // Now move origin up to eye height on the viaduct
        field.compute(
            VisibilityParams {
                origin: Vec3::new(0.0, 3.2, 0.0),
                aim_dir: Vec2::new(-1.0, 0.0),
                cone_half_angle_deg: 175.0,
                peripheral_radius: 20.0,
                max_range: 20.0,
            },
            &segs,
        );
        assert!(field.is_visible(Vec3::new(-8.0, 3.2, 0.0)) < 0.01);
        assert!(field.is_visible(Vec3::new(8.0, 3.2, 0.0)) > 0.95);
    }
}
