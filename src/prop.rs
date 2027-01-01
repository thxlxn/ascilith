use crate::renderer::pack_cutaway_flags;
use bytemuck::{Pod, Zeroable};
use glam::{Mat3, Mat4, Quat, Vec3};
use std::f32::consts::TAU;
use std::path::Path;
use wgpu::util::DeviceExt;

/// Material parameters for procedural props created with [`crate::renderer::Renderer::upload_prop_mesh`].
#[derive(Copy, Clone, Debug)]
pub struct PropMaterialDesc {
    /// Linear base color RGBA multiplier.
    pub base_color: [f32; 4],
    /// Linear emissive RGB factor.
    pub emissive: [f32; 3],
    /// Surface roughness in `[0.05, 1.0]`.
    pub roughness: f32,
    /// Surface metallic factor in `[0.0, 1.0]`.
    pub metallic: f32,
}

impl Default for PropMaterialDesc {
    fn default() -> Self {
        Self {
            base_color: [0.65, 0.68, 0.72, 1.0],
            emissive: [0.0, 0.0, 0.0],
            roughness: 0.75,
            metallic: 0.15,
        }
    }
}

impl PropMaterialDesc {
    /// Creates a material descriptor with the given base RGBA color.
    pub fn new(base_color: [f32; 4]) -> Self {
        Self {
            base_color,
            ..Self::default()
        }
    }

    /// Sets the linear emissive RGB factor.
    pub fn with_emissive(mut self, emissive: [f32; 3]) -> Self {
        self.emissive = emissive;
        self
    }

    /// Sets clamped roughness and metallic factors.
    pub fn with_surface(mut self, roughness: f32, metallic: f32) -> Self {
        self.roughness = roughness.clamp(0.05, 1.0);
        self.metallic = metallic.clamp(0.0, 1.0);
        self
    }
}

/// CPU-side RGBA8 pixel buffer for procedurally textured [`PropModel`] materials.
#[derive(Clone, Debug)]
pub struct PropTextureData {
    /// Texture width in pixels (`>= 1`).
    pub width: u32,
    /// Texture height in pixels (`>= 1`).
    pub height: u32,
    /// Tightly packed row-major sRGB RGBA8 pixel bytes (`width * height * 4`).
    pub rgba: Vec<u8>,
}

impl PropTextureData {
    /// Validates and constructs an RGBA8 procedural texture buffer.
    pub fn new(width: u32, height: u32, rgba: Vec<u8>) -> Result<Self, String> {
        if width == 0 || height == 0 {
            return Err("Procedural texture dimensions must be >= 1x1".to_string());
        }
        let expected = (width as usize)
            .checked_mul(height as usize)
            .and_then(|px| px.checked_mul(4))
            .ok_or_else(|| "Procedural texture dimensions overflow".to_string())?;
        if rgba.len() != expected {
            return Err(format!(
                "Procedural texture byte length mismatch: expected {expected} ({width}x{height}x4), got {}",
                rgba.len()
            ));
        }
        Ok(Self {
            width,
            height,
            rgba,
        })
    }
}

/// Procedural material combining [`PropMaterialDesc`] surface scalars with optional
/// point-sampled (`FilterMode::Nearest`) RGBA8 albedo and emissive textures.
#[derive(Clone, Debug, Default)]
pub struct PropTexturedMaterial {
    /// Linear base color multiplier, emissive RGB, roughness, and metallic factors.
    pub desc: PropMaterialDesc,
    /// Optional RGBA8 sRGB albedo texture (falls back to opaque white when `None`).
    pub albedo: Option<PropTextureData>,
    /// Optional RGBA8 sRGB emissive texture (multiplied by `desc.emissive` in `prop.wgsl`).
    pub emissive: Option<PropTextureData>,
}

impl PropTexturedMaterial {
    /// Creates an untextured procedural material from scalar factors.
    pub fn from_desc(desc: PropMaterialDesc) -> Self {
        Self {
            desc,
            albedo: None,
            emissive: None,
        }
    }

    /// Attaches a procedural RGBA8 albedo texture.
    pub fn with_albedo(mut self, albedo: PropTextureData) -> Self {
        self.albedo = Some(albedo);
        self
    }

    /// Attaches a procedural RGBA8 emissive texture.
    pub fn with_emissive_texture(mut self, emissive: PropTextureData) -> Self {
        self.emissive = Some(emissive);
        self
    }
}

/// CPU-side builder for procedural GPU-instanced [`PropModel`] geometry.
#[derive(Clone, Debug, Default)]
pub struct PropMeshData {
    /// Accumulated vertex list.
    pub vertices: Vec<PropVertex>,
    /// Accumulated triangle index list.
    pub indices: Vec<u32>,
}

impl PropMeshData {
    /// Creates an empty procedural prop mesh builder.
    pub fn new() -> Self {
        Self::default()
    }

    /// Returns `true` when no geometry has been appended yet.
    pub fn is_empty(&self) -> bool {
        self.vertices.is_empty() || self.indices.is_empty()
    }

    /// Appends a flat-shaded quad oriented toward `outward_hint`.
    #[allow(clippy::too_many_arguments)]
    pub fn push_quad(
        &mut self,
        p0: [f32; 3],
        p1: [f32; 3],
        p2: [f32; 3],
        p3: [f32; 3],
        outward_hint: [f32; 3],
        uv_min: [f32; 2],
        uv_max: [f32; 2],
    ) {
        let v0 = Vec3::from_array(p0);
        let v1 = Vec3::from_array(p1);
        let v2 = Vec3::from_array(p2);
        let v3 = Vec3::from_array(p3);
        let hint = Vec3::from_array(outward_hint);

        let mut n = (v1 - v0).cross(v2 - v0);
        if n.length_squared() < 1e-8 {
            n = (v2 - v0).cross(v3 - v0);
        }
        let flipped = n.dot(hint) < 0.0;
        if flipped {
            n = -n;
        }
        let normal = n.normalize_or_zero().to_array();
        let u0 = uv_min;
        let u1 = [uv_max[0], uv_min[1]];
        let u2 = uv_max;
        let u3 = [uv_min[0], uv_max[1]];
        let corners = if flipped {
            [(p0, u0), (p3, u3), (p2, u2), (p1, u1)]
        } else {
            [(p0, u0), (p1, u1), (p2, u2), (p3, u3)]
        };

        let base = self.vertices.len() as u32;
        for (position, uv) in corners {
            self.vertices.push(PropVertex {
                position,
                normal,
                uv,
            });
        }
        self.indices
            .extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
    }

    /// Appends an axis-aligned box with unit `[0, 1]` face UVs.
    pub fn push_box(&mut self, min: [f32; 3], max: [f32; 3]) {
        let faces: [([[f32; 3]; 4], [f32; 3]); 6] = [
            (
                [
                    [min[0], min[1], max[2]],
                    [max[0], min[1], max[2]],
                    [max[0], max[1], max[2]],
                    [min[0], max[1], max[2]],
                ],
                [0.0, 0.0, 1.0],
            ),
            (
                [
                    [max[0], min[1], min[2]],
                    [min[0], min[1], min[2]],
                    [min[0], max[1], min[2]],
                    [max[0], max[1], min[2]],
                ],
                [0.0, 0.0, -1.0],
            ),
            (
                [
                    [max[0], min[1], max[2]],
                    [max[0], min[1], min[2]],
                    [max[0], max[1], min[2]],
                    [max[0], max[1], max[2]],
                ],
                [1.0, 0.0, 0.0],
            ),
            (
                [
                    [min[0], min[1], min[2]],
                    [min[0], min[1], max[2]],
                    [min[0], max[1], max[2]],
                    [min[0], max[1], min[2]],
                ],
                [-1.0, 0.0, 0.0],
            ),
            (
                [
                    [min[0], max[1], max[2]],
                    [max[0], max[1], max[2]],
                    [max[0], max[1], min[2]],
                    [min[0], max[1], min[2]],
                ],
                [0.0, 1.0, 0.0],
            ),
            (
                [
                    [min[0], min[1], min[2]],
                    [max[0], min[1], min[2]],
                    [max[0], min[1], max[2]],
                    [min[0], min[1], max[2]],
                ],
                [0.0, -1.0, 0.0],
            ),
        ];

        for (corners, hint) in faces {
            self.push_quad(
                corners[0],
                corners[1],
                corners[2],
                corners[3],
                hint,
                [0.0, 0.0],
                [1.0, 1.0],
            );
        }
    }

    /// Appends an axis-aligned box with custom face UV bounds.
    pub fn push_box_uv(
        &mut self,
        min: [f32; 3],
        max: [f32; 3],
        uv_min: [f32; 2],
        uv_max: [f32; 2],
    ) {
        let faces: [([[f32; 3]; 4], [f32; 3]); 6] = [
            (
                [
                    [min[0], min[1], max[2]],
                    [max[0], min[1], max[2]],
                    [max[0], max[1], max[2]],
                    [min[0], max[1], max[2]],
                ],
                [0.0, 0.0, 1.0],
            ),
            (
                [
                    [max[0], min[1], min[2]],
                    [min[0], min[1], min[2]],
                    [min[0], max[1], min[2]],
                    [max[0], max[1], min[2]],
                ],
                [0.0, 0.0, -1.0],
            ),
            (
                [
                    [max[0], min[1], max[2]],
                    [max[0], min[1], min[2]],
                    [max[0], max[1], min[2]],
                    [max[0], max[1], max[2]],
                ],
                [1.0, 0.0, 0.0],
            ),
            (
                [
                    [min[0], min[1], min[2]],
                    [min[0], min[1], max[2]],
                    [min[0], max[1], max[2]],
                    [min[0], max[1], min[2]],
                ],
                [-1.0, 0.0, 0.0],
            ),
            (
                [
                    [min[0], max[1], max[2]],
                    [max[0], max[1], max[2]],
                    [max[0], max[1], min[2]],
                    [min[0], max[1], min[2]],
                ],
                [0.0, 1.0, 0.0],
            ),
            (
                [
                    [min[0], min[1], min[2]],
                    [max[0], min[1], min[2]],
                    [max[0], min[1], max[2]],
                    [min[0], min[1], max[2]],
                ],
                [0.0, -1.0, 0.0],
            ),
        ];

        for (corners, hint) in faces {
            self.push_quad(
                corners[0], corners[1], corners[2], corners[3], hint, uv_min, uv_max,
            );
        }
    }

    /// Appends an arbitrarily oriented box centered at `center` with `half_extents` and
    /// consistent world-density UVs scaled by `uv_scale` (tiles per meter).
    pub fn push_oriented_box(
        &mut self,
        center: Vec3,
        half_extents: Vec3,
        rotation: Quat,
        uv_scale: f32,
    ) {
        self.push_tapered_box(
            center,
            [half_extents.x, half_extents.z],
            [half_extents.x, half_extents.z],
            half_extents.y,
            rotation,
            uv_scale,
        );
    }

    /// Appends a tapered frustum/beveled box with independent top (`+Y`) and bottom (`-Y`)
    /// XZ half-extents, rotated by `rotation` around `center`.
    pub fn push_tapered_box(
        &mut self,
        center: Vec3,
        top_half_xz: [f32; 2],
        bottom_half_xz: [f32; 2],
        half_height: f32,
        rotation: Quat,
        uv_scale: f32,
    ) {
        let q = rotation.normalize();
        let tx = top_half_xz[0].abs().max(1e-4);
        let tz = top_half_xz[1].abs().max(1e-4);
        let bx = bottom_half_xz[0].abs().max(1e-4);
        let bz = bottom_half_xz[1].abs().max(1e-4);
        let hy = half_height.abs().max(1e-4);
        let us = uv_scale.max(0.01);

        let pt = |v: Vec3| (center + q * v).to_array();
        let b00 = pt(Vec3::new(-bx, -hy, -bz));
        let b10 = pt(Vec3::new(bx, -hy, -bz));
        let b11 = pt(Vec3::new(bx, -hy, bz));
        let b01 = pt(Vec3::new(-bx, -hy, bz));
        let t00 = pt(Vec3::new(-tx, hy, -tz));
        let t10 = pt(Vec3::new(tx, hy, -tz));
        let t11 = pt(Vec3::new(tx, hy, tz));
        let t01 = pt(Vec3::new(-tx, hy, tz));

        let wx = (bx + tx) * us;
        let wz = (bz + tz) * us;
        let wy = (2.0 * hy) * us;

        // +Z front, -Z back, +X right, -X left, +Y top, -Y bottom
        let faces: [([[f32; 3]; 4], Vec3, [f32; 2]); 6] = [
            ([b01, b11, t11, t01], Vec3::Z, [wx, wy]),
            ([b10, b00, t00, t10], Vec3::NEG_Z, [wx, wy]),
            ([b11, b10, t10, t11], Vec3::X, [wz, wy]),
            ([b00, b01, t01, t00], Vec3::NEG_X, [wz, wy]),
            ([t01, t11, t10, t00], Vec3::Y, [2.0 * tx * us, 2.0 * tz * us]),
            ([b00, b10, b11, b01], Vec3::NEG_Y, [2.0 * bx * us, 2.0 * bz * us]),
        ];

        for (c, local_n, uv_max) in faces {
            let hint = (q * local_n).to_array();
            self.push_quad(c[0], c[1], c[2], c[3], hint, [0.0, 0.0], uv_max);
        }
    }

    /// Appends a closed faceted cylinder between `p0` and `p1` with `sides` radial segments
    /// (`>= 3`) and world-density UVs scaled by `uv_scale`.
    pub fn push_cylinder(
        &mut self,
        p0: Vec3,
        p1: Vec3,
        radius: f32,
        sides: u32,
        uv_scale: f32,
    ) {
        let axis = p1 - p0;
        let len = axis.length();
        if len < 1e-5 || radius <= 1e-5 {
            return;
        }
        let dir = axis / len;
        let n_sides = sides.max(3) as usize;
        let ref_up = if dir.y.abs() > 0.92 { Vec3::X } else { Vec3::Y };
        let u_ax = dir.cross(ref_up).normalize();
        let v_ax = dir.cross(u_ax).normalize();
        let us = uv_scale.max(0.01);
        let circ = TAU * radius;

        let mut ring0 = Vec::with_capacity(n_sides);
        let mut ring1 = Vec::with_capacity(n_sides);
        let mut radials = Vec::with_capacity(n_sides);
        for i in 0..n_sides {
            let theta = (i as f32 / n_sides as f32) * TAU;
            let rad = u_ax * theta.cos() + v_ax * theta.sin();
            radials.push(rad);
            ring0.push(p0 + rad * radius);
            ring1.push(p1 + rad * radius);
        }

        // Side quads
        for i in 0..n_sides {
            let j = (i + 1) % n_sides;
            let u0 = (i as f32 / n_sides as f32) * circ * us;
            let u1 = ((i + 1) as f32 / n_sides as f32) * circ * us;
            let hint = (radials[i] + radials[j]).normalize_or_zero().to_array();
            self.push_quad(
                ring0[i].to_array(),
                ring0[j].to_array(),
                ring1[j].to_array(),
                ring1[i].to_array(),
                hint,
                [u0, 0.0],
                [u1, len * us],
            );
        }

        // End caps (triangle fans)
        for (center, ring, cap_n, reverse) in [
            (p0, &ring0, -dir, true),
            (p1, &ring1, dir, false),
        ] {
            let base = self.vertices.len() as u32;
            let cn = cap_n.to_array();
            self.vertices.push(PropVertex {
                position: center.to_array(),
                normal: cn,
                uv: [0.5 * radius * us, 0.5 * radius * us],
            });
            for (i, pos) in ring.iter().enumerate() {
                let theta = (i as f32 / n_sides as f32) * TAU;
                self.vertices.push(PropVertex {
                    position: pos.to_array(),
                    normal: cn,
                    uv: [
                        (0.5 + 0.5 * theta.cos()) * radius * us,
                        (0.5 + 0.5 * theta.sin()) * radius * us,
                    ],
                });
            }
            for i in 0..n_sides {
                let j = (i + 1) % n_sides;
                let v1 = base + 1 + i as u32;
                let v2 = base + 1 + j as u32;
                if reverse {
                    self.indices.extend_from_slice(&[base, v2, v1]);
                } else {
                    self.indices.extend_from_slice(&[base, v1, v2]);
                }
            }
        }
    }
}

/// Vertex format for static `.glb` and procedural GPU-instanced props.
#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
pub struct PropVertex {
    /// Local-space vertex position.
    pub position: [f32; 3],
    /// Local-space vertex normal.
    pub normal: [f32; 3],
    /// Primary texture coordinates.
    pub uv: [f32; 2],
}

impl PropVertex {
    /// `wgpu` vertex buffer layout matching `prop.wgsl` locations `0..=2`.
    pub const LAYOUT: wgpu::VertexBufferLayout<'static> = wgpu::VertexBufferLayout {
        array_stride: size_of::<Self>() as wgpu::BufferAddress,
        step_mode: wgpu::VertexStepMode::Vertex,
        attributes: &wgpu::vertex_attr_array![
            0 => Float32x3,
            1 => Float32x3,
            2 => Float32x2,
        ],
    };
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
pub(crate) struct PropInstanceRaw {
    pub model_0: [f32; 4],
    pub model_1: [f32; 4],
    pub model_2: [f32; 4],
    pub model_3: [f32; 4],
    pub normal_0: [f32; 3],
    pub normal_1: [f32; 3],
    pub normal_2: [f32; 3],
    pub cutaway_flags: u32,
}

impl PropInstanceRaw {
    pub const LAYOUT: wgpu::VertexBufferLayout<'static> = wgpu::VertexBufferLayout {
        array_stride: size_of::<Self>() as wgpu::BufferAddress,
        step_mode: wgpu::VertexStepMode::Instance,
        attributes: &wgpu::vertex_attr_array![
            3 => Float32x4,
            4 => Float32x4,
            5 => Float32x4,
            6 => Float32x4,
            7 => Float32x3,
            8 => Float32x3,
            9 => Float32x3,
            10 => Uint32,
        ],
    };

    pub fn from_matrix(model: Mat4, cutaway_group: u16, allow_ray_cutaway: bool) -> Self {
        let cols = model.to_cols_array_2d();
        let m3 = Mat3::from_mat4(model);
        let det = m3.determinant();
        let normal_mat = if det.is_finite() && det.abs() > 1e-8 {
            m3.inverse().transpose()
        } else {
            Mat3::IDENTITY
        };
        let n_cols = normal_mat.to_cols_array_2d();
        Self {
            model_0: cols[0],
            model_1: cols[1],
            model_2: cols[2],
            model_3: cols[3],
            normal_0: n_cols[0],
            normal_1: n_cols[1],
            normal_2: n_cols[2],
            cutaway_flags: pack_cutaway_flags(cutaway_group, allow_ray_cutaway),
        }
    }
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
pub(crate) struct PropMaterialUniforms {
    pub base_color_factor: [f32; 4],
    pub emissive_factor: [f32; 4], // rgb = emissive factor, w = alpha_cutoff if Mask else -1.0
    pub flags: [f32; 4],           // x = has_emissive, y = roughness, z = metallic, w = 0.0
}

/// Local-space axis-aligned bounding box for a prop or skinned asset.
#[derive(Copy, Clone, Debug, Default)]
pub struct PropBounds {
    /// Minimum local-space corner.
    pub min: Vec3,
    /// Maximum local-space corner.
    pub max: Vec3,
}

impl PropBounds {
    /// Extents `(max - min)`.
    pub fn size(&self) -> Vec3 {
        self.max - self.min
    }

    /// Geometric center of the bounding box.
    pub fn center(&self) -> Vec3 {
        (self.min + self.max) * 0.5
    }

    /// Computes a world-space AABB enclosing this box after applying `transform`.
    pub fn transformed_aabb(&self, transform: Mat4) -> (Vec3, Vec3) {
        let corners = [
            Vec3::new(self.min.x, self.min.y, self.min.z),
            Vec3::new(self.max.x, self.min.y, self.min.z),
            Vec3::new(self.min.x, self.max.y, self.min.z),
            Vec3::new(self.max.x, self.max.y, self.min.z),
            Vec3::new(self.min.x, self.min.y, self.max.z),
            Vec3::new(self.max.x, self.min.y, self.max.z),
            Vec3::new(self.min.x, self.max.y, self.max.z),
            Vec3::new(self.max.x, self.max.y, self.max.z),
        ];
        let mut out_min = Vec3::splat(f32::INFINITY);
        let mut out_max = Vec3::splat(f32::NEG_INFINITY);
        for c in corners {
            let w = transform.transform_point3(c);
            out_min = out_min.min(w);
            out_max = out_max.max(w);
        }
        (out_min, out_max)
    }
}

/// Named empty node exported from a `.glb` scene for level markers or sockets.
#[derive(Clone, Debug, PartialEq)]
pub struct SceneMarker {
    /// glTF node name.
    pub name: String,
    /// Accumulated transform relative to the glTF scene root.
    pub transform: Mat4,
}

impl SceneMarker {
    /// Translation component of [`Self::transform`].
    pub fn position(&self) -> Vec3 {
        self.transform.w_axis.truncate()
    }
}

pub(crate) struct PropSubMesh {
    pub index_start: u32,
    pub index_count: u32,
    pub material_index: usize,
}

pub(crate) struct PropMaterial {
    pub bind_group: wgpu::BindGroup,
}

pub(crate) struct PropLodLevel {
    pub vertex_buffer: wgpu::Buffer,
    pub index_buffer: wgpu::Buffer,
    pub total_indices: u32,
    pub submeshes: Vec<PropSubMesh>,
    pub materials: Vec<PropMaterial>,
    pub vertex_count: u32,
    pub max_distance: f32,
}

/// Instanced draw submission for a [`PropModel`].
pub struct PropDraw<'a> {
    /// Model asset to instance.
    pub model: &'a PropModel,
    /// World-space instance transforms.
    pub instances: &'a [Mat4],
    /// Whether instances write into dynamic shadow maps.
    pub cast_shadows: bool,
    /// Whether the camera-to-target cutaway capsule may dither these instances.
    pub allow_ray_cutaway: bool,
    /// Optional cutaway group index (`0` is always opaque).
    pub cutaway_group: u16,
    /// Whether instances keep casting shadows when faded by their cutaway group.
    pub keep_shadow_when_cut: bool,
    /// Maximum distance from the camera before instances are culled.
    pub max_distance: f32,
}

impl<'a> PropDraw<'a> {
    /// Creates a default shadow-casting draw batch for `model` and `instances`.
    pub fn new(model: &'a PropModel, instances: &'a [Mat4]) -> Self {
        Self {
            model,
            instances,
            cast_shadows: true,
            allow_ray_cutaway: true,
            cutaway_group: 0,
            keep_shadow_when_cut: true,
            max_distance: f32::INFINITY,
        }
    }

    /// Sets the maximum camera cull distance for this draw batch.
    pub fn with_max_distance(mut self, max_distance: f32) -> Self {
        self.max_distance = sanitize_max_distance(max_distance);
        self
    }
}

/// Computes an effective LOD selection distance adjusted for camera zoom and vertical FOV.
/// Because Ascilith's zoom-adaptive ASCII grid shrinks glyph cells when zooming out
/// (`zoom > 1.0`), compensating by `zoom^-0.55` keeps zoomed-out silhouettes from popping
/// to coarser LODs prematurely while still stepping down distant props cleanly.
pub fn effective_lod_distance(cam_dist: f32, camera_zoom: f32, fov_deg: f32) -> f32 {
    let ref_half_fov_tan = (42.0_f32.to_radians() * 0.5).tan();
    let cur_half_fov_tan = (fov_deg.clamp(5.0, 150.0).to_radians() * 0.5).tan();
    let fov_scale = cur_half_fov_tan / ref_half_fov_tan;
    let zoom_comp = if camera_zoom.is_finite() {
        camera_zoom.max(1.0).powf(0.55)
    } else {
        1.0
    };
    (cam_dist.max(0.0) * fov_scale) / zoom_comp
}

/// GPU-resident static or procedural prop model with optional LOD levels and scene markers.
pub struct PropModel {
    pub(crate) lods: Vec<PropLodLevel>,
    markers: Vec<SceneMarker>,
    name: String,
    bounds: PropBounds,
    vertex_count: u32,
    material_count: usize,
    albedo_texture_count: usize,
    emissive_texture_count: usize,
}

fn sanitize_max_distance(max_distance: f32) -> f32 {
    if max_distance.is_nan() {
        f32::INFINITY
    } else {
        max_distance.max(0.0)
    }
}

fn is_collision_name(name: Option<&str>) -> bool {
    let Some(name) = name else {
        return false;
    };
    let lower = name.to_ascii_lowercase();
    lower.ends_with("-convcolonly")
        || lower.ends_with("-colonly")
        || lower.ends_with("-col")
        || lower.ends_with("_convcolonly")
        || lower.ends_with("_colonly")
}

pub(crate) fn upload_rgba_texture(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    label: &str,
    width: u32,
    height: u32,
    rgba: &[u8],
) -> wgpu::TextureView {
    let size = wgpu::Extent3d {
        width: width.max(1),
        height: height.max(1),
        depth_or_array_layers: 1,
    };
    let tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        size,
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8UnormSrgb,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
        texture_binding_view_dimension: None,
    });
    queue.write_texture(
        wgpu::TexelCopyTextureInfo {
            texture: &tex,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        rgba,
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(4 * size.width),
            rows_per_image: Some(size.height),
        },
        size,
    );
    tex.create_view(&wgpu::TextureViewDescriptor::default())
}

fn image_to_rgba8(img: &gltf::image::Data) -> Vec<u8> {
    match img.format {
        gltf::image::Format::R8G8B8A8 => img.pixels.clone(),
        gltf::image::Format::R8G8B8 => img
            .pixels
            .as_chunks::<3>()
            .0
            .iter()
            .flat_map(|c| [c[0], c[1], c[2], 255])
            .collect(),
        gltf::image::Format::R8G8 => img
            .pixels
            .as_chunks::<2>()
            .0
            .iter()
            .flat_map(|c| [c[0], c[1], 0, 255])
            .collect(),
        gltf::image::Format::R8 => img.pixels.iter().flat_map(|&v| [v, v, v, 255]).collect(),
        gltf::image::Format::R16G16B16A16 => img
            .pixels
            .as_chunks::<8>()
            .0
            .iter()
            .flat_map(|c| [c[1], c[3], c[5], c[7]])
            .collect(),
        gltf::image::Format::R16G16B16 => img
            .pixels
            .as_chunks::<6>()
            .0
            .iter()
            .flat_map(|c| [c[1], c[3], c[5], 255])
            .collect(),
        gltf::image::Format::R16G16 => img
            .pixels
            .as_chunks::<4>()
            .0
            .iter()
            .flat_map(|c| [c[1], c[3], 0, 255])
            .collect(),
        gltf::image::Format::R16 => img
            .pixels
            .as_chunks::<2>()
            .0
            .iter()
            .flat_map(|c| [c[1], c[1], c[1], 255])
            .collect(),
        _ => vec![255u8; (img.width * img.height * 4) as usize],
    }
}

#[allow(clippy::too_many_arguments)]
fn append_mesh_primitives(
    mesh: &gltf::Mesh<'_>,
    global_mat: Mat4,
    buffers: &[gltf::buffer::Data],
    vertices: &mut Vec<PropVertex>,
    indices: &mut Vec<u32>,
    submeshes: &mut Vec<PropSubMesh>,
    default_mat_idx: usize,
    aabb_min: &mut Vec3,
    aabb_max: &mut Vec3,
) {
    if is_collision_name(mesh.name()) {
        return;
    }

    let m3 = Mat3::from_mat4(global_mat);
    let det = m3.determinant();
    let flip_winding = det.is_finite() && det < 0.0;
    let normal_mat = if det.is_finite() && det.abs() > 1e-8 {
        m3.inverse().transpose()
    } else {
        Mat3::IDENTITY
    };

    for prim in mesh.primitives() {
        if prim.mode() != gltf::mesh::Mode::Triangles {
            continue;
        }
        let reader = prim.reader(|b| Some(buffers[b.index()].0.as_slice()));
        let Some(positions) = reader.read_positions() else {
            continue;
        };
        let pos_vec: Vec<[f32; 3]> = positions.collect();
        if pos_vec.is_empty() {
            continue;
        }
        let count = pos_vec.len();

        let has_normals = reader.read_normals().is_some();
        let norm_vec: Vec<[f32; 3]> = reader
            .read_normals()
            .map(|it| it.collect())
            .unwrap_or_else(|| vec![[0.0, 0.0, 0.0]; count]);

        let uv_vec: Vec<[f32; 2]> = reader
            .read_tex_coords(0)
            .map(|tc| tc.into_f32().collect())
            .unwrap_or_else(|| vec![[0.0, 0.0]; count]);

        let base_vert = vertices.len() as u32;
        let idx_start = indices.len() as u32;

        for i in 0..count {
            let wp = global_mat.transform_point3(Vec3::from_array(pos_vec[i]));
            *aabb_min = aabb_min.min(wp);
            *aabb_max = aabb_max.max(wp);

            let n = if has_normals {
                (normal_mat * Vec3::from_array(norm_vec[i])).normalize_or_zero()
            } else {
                Vec3::ZERO
            };

            vertices.push(PropVertex {
                position: wp.to_array(),
                normal: n.to_array(),
                uv: uv_vec[i],
            });
        }

        if let Some(idx_reader) = reader.read_indices() {
            indices.extend(idx_reader.into_u32().map(|idx| base_vert + idx));
        } else {
            indices.extend(base_vert..base_vert + count as u32);
        }

        let idx_count = indices.len() as u32 - idx_start;
        if idx_count == 0 {
            vertices.truncate(base_vert as usize);
            continue;
        }

        if flip_winding {
            for tri in indices[idx_start as usize..].as_chunks_mut::<3>().0 {
                tri.swap(1, 2);
            }
        }

        if !has_normals {
            let slice = &indices[idx_start as usize..];
            for tri in slice.as_chunks::<3>().0 {
                let i0 = tri[0] as usize;
                let i1 = tri[1] as usize;
                let i2 = tri[2] as usize;
                let p0 = Vec3::from_array(vertices[i0].position);
                let p1 = Vec3::from_array(vertices[i1].position);
                let p2 = Vec3::from_array(vertices[i2].position);
                let fn_ = (p1 - p0).cross(p2 - p0).normalize_or_zero();
                for idx in [i0, i1, i2] {
                    let cur = Vec3::from_array(vertices[idx].normal);
                    vertices[idx].normal = (cur + fn_).to_array();
                }
            }
            for v in &mut vertices[base_vert as usize..] {
                let n = Vec3::from_array(v.normal).normalize_or_zero();
                v.normal = if n.length_squared() > 0.0 {
                    n.to_array()
                } else {
                    [0.0, 1.0, 0.0]
                };
            }
        }

        let material_index = prim.material().index().unwrap_or(default_mat_idx);
        submeshes.push(PropSubMesh {
            index_start: idx_start,
            index_count: idx_count,
            material_index,
        });
    }
}

#[allow(clippy::too_many_arguments)]
fn traverse_node(
    node: gltf::Node<'_>,
    parent_mat: Mat4,
    buffers: &[gltf::buffer::Data],
    vertices: &mut Vec<PropVertex>,
    indices: &mut Vec<u32>,
    submeshes: &mut Vec<PropSubMesh>,
    markers: &mut Vec<SceneMarker>,
    default_mat_idx: usize,
    aabb_min: &mut Vec3,
    aabb_max: &mut Vec3,
) {
    if is_collision_name(node.name()) {
        return;
    }
    let local_mat = Mat4::from_cols_array_2d(&node.transform().matrix());
    let global_mat = parent_mat * local_mat;

    if let Some(mesh) = node.mesh() {
        append_mesh_primitives(
            &mesh,
            global_mat,
            buffers,
            vertices,
            indices,
            submeshes,
            default_mat_idx,
            aabb_min,
            aabb_max,
        );
    } else if let Some(node_name) = node.name()
        && !node_name.is_empty()
    {
        markers.push(SceneMarker {
            name: node_name.to_string(),
            transform: global_mat,
        });
    }

    for child in node.children() {
        traverse_node(
            child,
            global_mat,
            buffers,
            vertices,
            indices,
            submeshes,
            markers,
            default_mat_idx,
            aabb_min,
            aabb_max,
        );
    }
}

struct ExtractedScene {
    vertices: Vec<PropVertex>,
    indices: Vec<u32>,
    submeshes: Vec<PropSubMesh>,
    markers: Vec<SceneMarker>,
    bounds: PropBounds,
}

fn extract_scene_data(doc: &gltf::Document, buffers: &[gltf::buffer::Data]) -> ExtractedScene {
    let mut vertices = Vec::new();
    let mut indices = Vec::new();
    let mut submeshes = Vec::new();
    let mut markers = Vec::new();
    let mut aabb_min = Vec3::splat(f32::INFINITY);
    let mut aabb_max = Vec3::splat(f32::NEG_INFINITY);

    let default_mat_idx = doc.materials().len();

    if let Some(scene) = doc.default_scene().or_else(|| doc.scenes().next()) {
        for node in scene.nodes() {
            traverse_node(
                node,
                Mat4::IDENTITY,
                buffers,
                &mut vertices,
                &mut indices,
                &mut submeshes,
                &mut markers,
                default_mat_idx,
                &mut aabb_min,
                &mut aabb_max,
            );
        }
    }

    if submeshes.is_empty() {
        for mesh in doc.meshes() {
            append_mesh_primitives(
                &mesh,
                Mat4::IDENTITY,
                buffers,
                &mut vertices,
                &mut indices,
                &mut submeshes,
                default_mat_idx,
                &mut aabb_min,
                &mut aabb_max,
            );
        }
    }

    let (indices, submeshes) = merge_submeshes_by_material(indices, submeshes, default_mat_idx + 1);

    let bounds = if aabb_min.is_finite() && aabb_max.is_finite() {
        PropBounds {
            min: aabb_min,
            max: aabb_max,
        }
    } else {
        PropBounds {
            min: Vec3::ZERO,
            max: Vec3::ZERO,
        }
    };

    ExtractedScene {
        vertices,
        indices,
        submeshes,
        markers,
        bounds,
    }
}

/// Coalesces multi-node primitive index ranges by material index so large hierarchical `.glb`
/// scenes issue one draw call per unique material rather than one per node primitive.
fn merge_submeshes_by_material(
    indices: Vec<u32>,
    submeshes: Vec<PropSubMesh>,
    material_slots: usize,
) -> (Vec<u32>, Vec<PropSubMesh>) {
    if submeshes.len() <= 1 {
        return (indices, submeshes);
    }

    let mut counts = vec![0usize; material_slots];
    for sub in &submeshes {
        if let Some(slot) = counts.get_mut(sub.material_index) {
            *slot += sub.index_count as usize;
        }
    }

    let mut buckets: Vec<Vec<u32>> = counts.into_iter().map(Vec::with_capacity).collect();
    for sub in &submeshes {
        let start = sub.index_start as usize;
        let end = start + sub.index_count as usize;
        if let Some(bucket) = buckets.get_mut(sub.material_index) {
            bucket.extend_from_slice(&indices[start..end]);
        }
    }

    let mut packed_indices = Vec::with_capacity(indices.len());
    let mut merged = Vec::new();
    for (material_index, bucket) in buckets.into_iter().enumerate() {
        if bucket.is_empty() {
            continue;
        }
        let index_start = packed_indices.len() as u32;
        let index_count = bucket.len() as u32;
        packed_indices.extend_from_slice(&bucket);
        merged.push(PropSubMesh {
            index_start,
            index_count,
            material_index,
        });
    }

    (packed_indices, merged)
}

fn create_material_bind_group(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    sampler: &wgpu::Sampler,
    label: &str,
    uniforms: &PropMaterialUniforms,
    albedo_view: &wgpu::TextureView,
    emissive_view: &wgpu::TextureView,
) -> PropMaterial {
    let uniform_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some(&format!("{label}_mat_uni")),
        contents: bytemuck::bytes_of(uniforms),
        usage: wgpu::BufferUsages::UNIFORM,
    });
    let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some(&format!("{label}_mat_bg")),
        layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: uniform_buffer.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: wgpu::BindingResource::TextureView(albedo_view),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: wgpu::BindingResource::TextureView(emissive_view),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: wgpu::BindingResource::Sampler(sampler),
            },
        ],
    });
    PropMaterial { bind_group }
}

pub(crate) struct GltfMaterialSet {
    pub materials: Vec<PropMaterial>,
    pub albedo_texture_count: usize,
    pub emissive_texture_count: usize,
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn build_gltf_materials(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    material_layout: &wgpu::BindGroupLayout,
    sampler: &wgpu::Sampler,
    white_view: &wgpu::TextureView,
    black_view: &wgpu::TextureView,
    doc: &gltf::Document,
    images: &[gltf::image::Data],
    name: &str,
    include_default: bool,
) -> GltfMaterialSet {
    // Upload each referenced image once, indexed by glTF image index.
    let mut uploaded_images: Vec<Option<wgpu::TextureView>> =
        (0..images.len()).map(|_| None).collect();
    for mat in doc.materials() {
        for img_idx in [
            mat.pbr_metallic_roughness()
                .base_color_texture()
                .map(|info| info.texture().source().index()),
            mat.emissive_texture()
                .map(|info| info.texture().source().index()),
        ]
        .into_iter()
        .flatten()
        {
            if let Some(img) = images.get(img_idx)
                && uploaded_images[img_idx].is_none()
            {
                let rgba = image_to_rgba8(img);
                let view = upload_rgba_texture(
                    device,
                    queue,
                    &format!("{name}_img_{img_idx}"),
                    img.width,
                    img.height,
                    &rgba,
                );
                uploaded_images[img_idx] = Some(view);
            }
        }
    }

    let extra = usize::from(include_default);
    let mut materials = Vec::with_capacity(doc.materials().len() + extra);
    let mut albedo_texture_count = 0usize;
    let mut emissive_texture_count = 0usize;

    for (mat_idx, mat) in doc.materials().enumerate() {
        let pbr = mat.pbr_metallic_roughness();
        let base_color = pbr.base_color_factor();
        let emissive = mat.emissive_factor();
        let alpha_cutoff = match mat.alpha_mode() {
            gltf::material::AlphaMode::Mask => mat.alpha_cutoff().unwrap_or(0.5),
            _ => -1.0,
        };

        let albedo_img_idx = pbr
            .base_color_texture()
            .map(|info| info.texture().source().index());
        if albedo_img_idx.and_then(|i| images.get(i)).is_some() {
            albedo_texture_count += 1;
        }

        let emissive_img_idx = mat
            .emissive_texture()
            .map(|info| info.texture().source().index());
        let has_emissive_tex = emissive_img_idx.and_then(|i| images.get(i)).is_some();
        let emissive_nonzero =
            emissive[0] > 1e-4 || emissive[1] > 1e-4 || emissive[2] > 1e-4;
        let has_emissive = has_emissive_tex || emissive_nonzero;
        if has_emissive_tex {
            emissive_texture_count += 1;
        }

        let albedo_view = albedo_img_idx
            .and_then(|i| uploaded_images.get(i))
            .and_then(|v| v.as_ref())
            .unwrap_or(white_view);
        let emissive_view = if has_emissive_tex {
            emissive_img_idx
                .and_then(|i| uploaded_images.get(i))
                .and_then(|v| v.as_ref())
                .unwrap_or(white_view)
        } else if emissive_nonzero {
            white_view
        } else {
            black_view
        };

        let uniforms = PropMaterialUniforms {
            base_color_factor: base_color,
            emissive_factor: [emissive[0], emissive[1], emissive[2], alpha_cutoff],
            flags: [
                if has_emissive { 1.0 } else { 0.0 },
                pbr.roughness_factor(),
                pbr.metallic_factor(),
                0.0,
            ],
        };
        materials.push(create_material_bind_group(
            device,
            material_layout,
            sampler,
            &format!("{name}_{mat_idx}"),
            &uniforms,
            albedo_view,
            emissive_view,
        ));
    }

    if include_default {
        let uniforms = PropMaterialUniforms {
            base_color_factor: [1.0, 1.0, 1.0, 1.0],
            emissive_factor: [0.0, 0.0, 0.0, -1.0],
            flags: [0.0, 0.85, 0.0, 0.0],
        };
        materials.push(create_material_bind_group(
            device,
            material_layout,
            sampler,
            &format!("{name}_default"),
            &uniforms,
            white_view,
            black_view,
        ));
    }

    GltfMaterialSet {
        materials,
        albedo_texture_count,
        emissive_texture_count,
    }
}

impl PropModel {
    /// Model name derived from its asset filename or upload label.
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Local-space bounding box of the primary mesh.
    pub fn bounds(&self) -> PropBounds {
        self.bounds
    }

    /// Total vertex count of the primary mesh.
    pub fn vertex_count(&self) -> u32 {
        self.vertex_count
    }

    /// Number of materials used by the primary mesh.
    pub fn material_count(&self) -> usize {
        self.material_count
    }

    /// Number of uploaded albedo textures in the primary mesh.
    pub fn albedo_texture_count(&self) -> usize {
        self.albedo_texture_count
    }

    /// Number of uploaded emissive textures in the primary mesh.
    pub fn emissive_texture_count(&self) -> usize {
        self.emissive_texture_count
    }

    /// Named non-mesh marker nodes extracted from the glTF scene.
    pub fn markers(&self) -> &[SceneMarker] {
        &self.markers
    }

    /// Number of LOD levels attached to this model.
    pub fn lod_count(&self) -> usize {
        self.lods.len()
    }

    /// Vertex count of the specified LOD level.
    pub fn lod_vertex_count(&self, lod_index: usize) -> Option<u32> {
        self.lods.get(lod_index).map(|l| l.vertex_count)
    }

    /// Transition/cull distance of the specified LOD level.
    pub fn lod_max_distance(&self, lod_index: usize) -> Option<f32> {
        self.lods.get(lod_index).map(|l| l.max_distance)
    }

    /// Selects the first LOD level whose `max_distance` is at least `distance`.
    pub fn select_lod(&self, distance: f32) -> Option<usize> {
        self.lods
            .iter()
            .position(|lod| distance <= lod.max_distance)
    }

    /// Selects an LOD level using [`effective_lod_distance`] adjusted for zoom and FOV.
    pub fn select_lod_for_view(
        &self,
        cam_dist: f32,
        camera_zoom: f32,
        fov_deg: f32,
    ) -> Option<usize> {
        let eff = effective_lod_distance(cam_dist, camera_zoom, fov_deg);
        self.select_lod(eff)
    }

    /// Updates the current coarsest LOD's `max_distance` to `transition_distance` and
    /// attaches `lod`'s primary mesh for distances up to `lod_max_distance`.
    pub fn attach_lod(
        &mut self,
        transition_distance: f32,
        mut lod: PropModel,
        lod_max_distance: f32,
    ) {
        if let Some(last) = self.lods.last_mut() {
            last.max_distance = sanitize_max_distance(transition_distance);
        }
        if let Some(mut next_level) = lod.lods.drain(..).next() {
            next_level.max_distance = sanitize_max_distance(lod_max_distance);
            self.lods.push(next_level);
        }
        self.lods
            .sort_by(|a, b| a.max_distance.total_cmp(&b.max_distance));
    }

    /// Human-readable summary of uploaded albedo and emissive textures.
    pub fn texture_status(&self) -> String {
        if self.material_count == 0
            || (self.albedo_texture_count == 0 && self.emissive_texture_count == 0)
        {
            "untextured (material color)".to_string()
        } else if self.emissive_texture_count > 0 {
            format!(
                "{}/{} albedo, {} emissive",
                self.albedo_texture_count, self.material_count, self.emissive_texture_count
            )
        } else {
            format!("{}/{} albedo", self.albedo_texture_count, self.material_count)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn from_mesh_data(
        device: &wgpu::Device,
        material_layout: &wgpu::BindGroupLayout,
        sampler: &wgpu::Sampler,
        white_view: &wgpu::TextureView,
        black_view: &wgpu::TextureView,
        label: &str,
        data: &PropMeshData,
        material: PropMaterialDesc,
    ) -> Result<Self, String> {
        if data.vertices.is_empty() || data.indices.is_empty() {
            return Err(format!(
                "Procedural prop {label} contains no triangle primitives"
            ));
        }

        let mut aabb_min = Vec3::splat(f32::INFINITY);
        let mut aabb_max = Vec3::splat(f32::NEG_INFINITY);
        for v in &data.vertices {
            let p = Vec3::from_array(v.position);
            aabb_min = aabb_min.min(p);
            aabb_max = aabb_max.max(p);
        }
        let bounds = if aabb_min.is_finite() && aabb_max.is_finite() {
            PropBounds {
                min: aabb_min,
                max: aabb_max,
            }
        } else {
            PropBounds::default()
        };

        let has_emissive = material.emissive[0] > 1e-4
            || material.emissive[1] > 1e-4
            || material.emissive[2] > 1e-4;
        let emissive_view = if has_emissive { white_view } else { black_view };
        let uniforms = PropMaterialUniforms {
            base_color_factor: material.base_color,
            emissive_factor: [
                material.emissive[0],
                material.emissive[1],
                material.emissive[2],
                -1.0,
            ],
            flags: [
                if has_emissive { 1.0 } else { 0.0 },
                material.roughness.clamp(0.05, 1.0),
                material.metallic.clamp(0.0, 1.0),
                0.0,
            ],
        };
        let prop_mat = create_material_bind_group(
            device,
            material_layout,
            sampler,
            label,
            &uniforms,
            white_view,
            emissive_view,
        );

        let vertex_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some(&format!("{label}_prop_vertices")),
            contents: bytemuck::cast_slice(&data.vertices),
            usage: wgpu::BufferUsages::VERTEX,
        });
        let index_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some(&format!("{label}_prop_indices")),
            contents: bytemuck::cast_slice(&data.indices),
            usage: wgpu::BufferUsages::INDEX,
        });

        let vertex_count = data.vertices.len() as u32;
        let total_indices = data.indices.len() as u32;
        Ok(Self {
            lods: vec![PropLodLevel {
                vertex_buffer,
                index_buffer,
                total_indices,
                submeshes: vec![PropSubMesh {
                    index_start: 0,
                    index_count: total_indices,
                    material_index: 0,
                }],
                materials: vec![prop_mat],
                vertex_count,
                max_distance: f32::INFINITY,
            }],
            markers: Vec::new(),
            name: label.to_string(),
            bounds,
            vertex_count,
            material_count: 1,
            albedo_texture_count: 0,
            emissive_texture_count: usize::from(has_emissive),
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn from_parts(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        material_layout: &wgpu::BindGroupLayout,
        sampler: &wgpu::Sampler,
        white_view: &wgpu::TextureView,
        black_view: &wgpu::TextureView,
        label: &str,
        parts: &[(&PropMeshData, &PropTexturedMaterial)],
        markers: Vec<SceneMarker>,
    ) -> Result<Self, String> {
        let mut vertices = Vec::new();
        let mut indices = Vec::new();
        let mut submeshes = Vec::new();
        let mut materials = Vec::new();
        let mut aabb_min = Vec3::splat(f32::INFINITY);
        let mut aabb_max = Vec3::splat(f32::NEG_INFINITY);
        let mut albedo_texture_count = 0usize;
        let mut emissive_texture_count = 0usize;

        for (part_idx, (data, mat)) in parts.iter().enumerate() {
            if data.vertices.is_empty() || data.indices.is_empty() {
                continue;
            }
            let base_vert = vertices.len() as u32;
            let idx_start = indices.len() as u32;
            for v in &data.vertices {
                let p = Vec3::from_array(v.position);
                aabb_min = aabb_min.min(p);
                aabb_max = aabb_max.max(p);
                vertices.push(*v);
            }
            indices.extend(data.indices.iter().map(|&idx| base_vert + idx));
            let idx_count = indices.len() as u32 - idx_start;

            let uploaded_albedo = mat.albedo.as_ref().map(|tex| {
                albedo_texture_count += 1;
                upload_rgba_texture(
                    device,
                    queue,
                    &format!("{label}_p{part_idx}_albedo"),
                    tex.width,
                    tex.height,
                    &tex.rgba,
                )
            });
            let uploaded_emissive = mat.emissive.as_ref().map(|tex| {
                emissive_texture_count += 1;
                upload_rgba_texture(
                    device,
                    queue,
                    &format!("{label}_p{part_idx}_emissive"),
                    tex.width,
                    tex.height,
                    &tex.rgba,
                )
            });

            let emissive_nonzero = mat.desc.emissive[0] > 1e-4
                || mat.desc.emissive[1] > 1e-4
                || mat.desc.emissive[2] > 1e-4;
            let has_emissive = uploaded_emissive.is_some() || emissive_nonzero;
            let albedo_view = uploaded_albedo.as_ref().unwrap_or(white_view);
            let emissive_view = if let Some(ref view) = uploaded_emissive {
                view
            } else if emissive_nonzero {
                white_view
            } else {
                black_view
            };

            let uniforms = PropMaterialUniforms {
                base_color_factor: mat.desc.base_color,
                emissive_factor: [
                    mat.desc.emissive[0],
                    mat.desc.emissive[1],
                    mat.desc.emissive[2],
                    -1.0,
                ],
                flags: [
                    if has_emissive { 1.0 } else { 0.0 },
                    mat.desc.roughness.clamp(0.05, 1.0),
                    mat.desc.metallic.clamp(0.0, 1.0),
                    0.0,
                ],
            };
            let mat_index = materials.len();
            materials.push(create_material_bind_group(
                device,
                material_layout,
                sampler,
                &format!("{label}_p{part_idx}"),
                &uniforms,
                albedo_view,
                emissive_view,
            ));
            submeshes.push(PropSubMesh {
                index_start: idx_start,
                index_count: idx_count,
                material_index: mat_index,
            });
        }

        if vertices.is_empty() || submeshes.is_empty() {
            return Err(format!(
                "Procedural prop {label} contains no non-empty triangle parts"
            ));
        }

        let bounds = if aabb_min.is_finite() && aabb_max.is_finite() {
            PropBounds {
                min: aabb_min,
                max: aabb_max,
            }
        } else {
            PropBounds::default()
        };

        let vertex_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some(&format!("{label}_prop_vertices")),
            contents: bytemuck::cast_slice(&vertices),
            usage: wgpu::BufferUsages::VERTEX,
        });
        let index_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some(&format!("{label}_prop_indices")),
            contents: bytemuck::cast_slice(&indices),
            usage: wgpu::BufferUsages::INDEX,
        });

        let material_count = materials.len();
        let vertex_count = vertices.len() as u32;
        let total_indices = indices.len() as u32;

        Ok(Self {
            lods: vec![PropLodLevel {
                vertex_buffer,
                index_buffer,
                total_indices,
                submeshes,
                materials,
                vertex_count,
                max_distance: f32::INFINITY,
            }],
            markers,
            name: label.to_string(),
            bounds,
            vertex_count,
            material_count,
            albedo_texture_count,
            emissive_texture_count,
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn load_glb(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        material_layout: &wgpu::BindGroupLayout,
        sampler: &wgpu::Sampler,
        white_view: &wgpu::TextureView,
        black_view: &wgpu::TextureView,
        path: &Path,
    ) -> Result<Self, String> {
        let (doc, buffers, images) =
            gltf::import(path).map_err(|e| format!("Failed to load {}: {e}", path.display()))?;

        let name = path
            .file_stem()
            .map(|s| s.to_string_lossy().into_owned())
            .unwrap_or_else(|| path.display().to_string());

        let ExtractedScene {
            vertices,
            indices,
            submeshes,
            markers,
            bounds,
        } = extract_scene_data(&doc, &buffers);

        let default_mat_idx = doc.materials().len();

        if vertices.is_empty() || submeshes.is_empty() {
            return Err(format!(
                "Prop {} contains no visual triangle primitives",
                path.display()
            ));
        }

        let needs_default_mat = submeshes
            .iter()
            .any(|s| s.material_index == default_mat_idx);
        let GltfMaterialSet {
            materials,
            albedo_texture_count,
            emissive_texture_count,
        } = build_gltf_materials(
            device,
            queue,
            material_layout,
            sampler,
            white_view,
            black_view,
            &doc,
            &images,
            &name,
            needs_default_mat,
        );

        let vertex_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some(&format!("{name}_prop_vertices")),
            contents: bytemuck::cast_slice(&vertices),
            usage: wgpu::BufferUsages::VERTEX,
        });
        let index_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some(&format!("{name}_prop_indices")),
            contents: bytemuck::cast_slice(&indices),
            usage: wgpu::BufferUsages::INDEX,
        });

        let material_count = materials.len();
        let vertex_count = vertices.len() as u32;
        let total_indices = indices.len() as u32;

        Ok(Self {
            lods: vec![PropLodLevel {
                vertex_buffer,
                index_buffer,
                total_indices,
                submeshes,
                materials,
                vertex_count,
                max_distance: f32::INFINITY,
            }],
            markers,
            name,
            bounds,
            vertex_count,
            material_count,
            albedo_texture_count,
            emissive_texture_count,
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn load_glb_with_lods<P: AsRef<Path>>(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        material_layout: &wgpu::BindGroupLayout,
        sampler: &wgpu::Sampler,
        white_view: &wgpu::TextureView,
        black_view: &wgpu::TextureView,
        lods: &[(P, f32)],
    ) -> Result<Self, String> {
        if lods.is_empty() {
            return Err("load_prop_model_with_lods requires at least one LOD entry".to_string());
        }

        let mut ordered: Vec<(&Path, f32)> = lods
            .iter()
            .map(|(p, max_dist)| (p.as_ref(), sanitize_max_distance(*max_dist)))
            .collect();
        ordered.sort_by(|a, b| a.1.total_cmp(&b.1));

        let mut base = Self::load_glb(
            device,
            queue,
            material_layout,
            sampler,
            white_view,
            black_view,
            ordered[0].0,
        )?;
        base.lods[0].max_distance = ordered[0].1;

        for &(path, max_dist) in &ordered[1..] {
            let mut extra = Self::load_glb(
                device,
                queue,
                material_layout,
                sampler,
                white_view,
                black_view,
                path,
            )?;
            if let Some(mut level) = extra.lods.drain(..).next() {
                level.max_distance = max_dist;
                base.lods.push(level);
            }
        }

        Ok(base)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use glam::Quat;

    fn select_lod_from_thresholds(thresholds: &[f32], distance: f32) -> Option<usize> {
        thresholds.iter().position(|&max_d| distance <= max_d)
    }

    #[test]
    fn lod_selection_respects_thresholds_and_cull_distance() {
        let infinite = [12.0, 35.0, f32::INFINITY];
        assert_eq!(select_lod_from_thresholds(&infinite, 0.0), Some(0));
        assert_eq!(select_lod_from_thresholds(&infinite, 12.0), Some(0));
        assert_eq!(select_lod_from_thresholds(&infinite, 12.1), Some(1));
        assert_eq!(select_lod_from_thresholds(&infinite, 35.0), Some(1));
        assert_eq!(select_lod_from_thresholds(&infinite, 500.0), Some(2));

        let finite = [10.0, 25.0];
        assert_eq!(select_lod_from_thresholds(&finite, 9.5), Some(0));
        assert_eq!(select_lod_from_thresholds(&finite, 20.0), Some(1));
        assert_eq!(select_lod_from_thresholds(&finite, 25.1), None);
    }

    #[test]
    fn zoom_aware_lod_prevents_premature_popping_when_zoomed_out() {
        let thresholds = [20.0, 40.0, f32::INFINITY];
        // At default zoom=1.0, base_distance=12m -> stays LOD0
        let d_z1 = effective_lod_distance(12.0, 1.0, 42.0);
        assert!((d_z1 - 12.0).abs() < 1e-4);
        assert_eq!(select_lod_from_thresholds(&thresholds, d_z1), Some(0));

        // Zoomed out to 2.8x (camera distance 33.6m): raw distance > 20m would pop to LOD1,
        // but zoom-compensated distance accounts for sharper micro-glyphs and stays LOD0.
        let d_z28 = effective_lod_distance(33.6, 2.8, 42.0);
        assert!(d_z28 < 20.0, "expected < 20.0, got {d_z28}");
        assert_eq!(select_lod_from_thresholds(&thresholds, d_z28), Some(0));

        // Far prop at 55m while zoomed out still transitions down to LOD1
        let d_far = effective_lod_distance(55.0, 2.8, 42.0);
        assert_eq!(select_lod_from_thresholds(&thresholds, d_far), Some(1));

        // Narrower telephoto FOV preserves higher detail
        let d_tele = effective_lod_distance(30.0, 1.0, 21.0);
        assert!(d_tele < 16.0);
    }

    #[test]
    fn gltf_extracts_nested_scene_markers_and_ignores_meshes_and_colliders() {
        // Minimal self-contained glTF 2.0 JSON with a triangle mesh, an unnamed parent empty,
        // nested named empties (`spawn_player`, `light_cyan_01`, `interior_bunker`), and a
        // collision-suffixed empty (`wall-colonly`) that must be ignored.
        let positions: [[f32; 3]; 3] = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]];
        let raw_bytes: Vec<u8> = bytemuck::cast_slice(&positions).to_vec();
        let byte_len = raw_bytes.len();
        let json = format!(
            r#"{{
                "asset": {{ "version": "2.0" }},
                "scene": 0,
                "scenes": [{{ "nodes": [0, 1, 4, 5] }}],
                "nodes": [
                    {{ "name": "room_geo", "mesh": 0, "translation": [2.0, 0.0, 0.0], "children": [2] }},
                    {{ "translation": [10.0, 1.0, -4.0], "children": [3] }},
                    {{ "name": "door_north", "translation": [0.0, 0.0, -3.0] }},
                    {{ "name": "spawn_player", "translation": [1.0, 0.5, 2.0], "scale": [1.0, 2.0, 1.0] }},
                    {{ "name": "interior_bunker", "translation": [5.0, 0.0, 5.0], "scale": [6.0, 3.0, 8.0] }},
                    {{ "name": "wall-colonly", "translation": [9.0, 0.0, 9.0] }}
                ],
                "meshes": [{{
                    "name": "room_mesh",
                    "primitives": [{{ "attributes": {{ "POSITION": 0 }} }}]
                }}],
                "buffers": [{{ "byteLength": {byte_len} }}],
                "bufferViews": [{{ "buffer": 0, "byteOffset": 0, "byteLength": {byte_len} }}],
                "accessors": [{{
                    "bufferView": 0,
                    "componentType": 5126,
                    "count": 3,
                    "type": "VEC3",
                    "min": [0.0, 0.0, 0.0],
                    "max": [1.0, 1.0, 0.0]
                }}]
            }}"#
        );

        let doc = gltf::Gltf::from_slice(json.as_bytes())
            .expect("valid gltf json")
            .document;
        let buffers = vec![gltf::buffer::Data(raw_bytes)];
        let extracted = extract_scene_data(&doc, &buffers);

        assert_eq!(extracted.vertices.len(), 3);
        assert_eq!(extracted.markers.len(), 3);

        let door = extracted
            .markers
            .iter()
            .find(|m| m.name == "door_north")
            .expect("door_north marker");
        assert!((door.position() - Vec3::new(2.0, 0.0, -3.0)).length() < 1e-5);

        let spawn = extracted
            .markers
            .iter()
            .find(|m| m.name == "spawn_player")
            .expect("spawn_player marker");
        let expected_spawn = Mat4::from_scale_rotation_translation(
            Vec3::new(1.0, 2.0, 1.0),
            Quat::IDENTITY,
            Vec3::new(11.0, 1.5, -2.0),
        );
        assert!((spawn.position() - Vec3::new(11.0, 1.5, -2.0)).length() < 1e-5);
        assert!(spawn.transform.abs_diff_eq(expected_spawn, 1e-5));

        let interior = extracted
            .markers
            .iter()
            .find(|m| m.name == "interior_bunker")
            .expect("interior_bunker marker");
        assert!((interior.position() - Vec3::new(5.0, 0.0, 5.0)).length() < 1e-5);

        assert!(extracted.markers.iter().all(|m| m.name != "room_geo"));
        assert!(extracted.markers.iter().all(|m| m.name != "wall-colonly"));
    }

    #[test]
    fn gltf_applies_nested_node_transforms_and_batches_materials() {
        let positions: [[f32; 3]; 3] = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]];
        let raw_bytes: Vec<u8> = bytemuck::cast_slice(&positions).to_vec();
        let byte_len = raw_bytes.len();
        // Parent rotates +90 deg around Y (x->-z, z->x) and translates (10, 2, 0).
        // Child A translates (0, 0, 0) with scale 2 and mat 0.
        // Child B translates (3, 0, 0) and mat 1.
        // Root C translates (-5, 0, 4) and mat 0 -> should batch with Child A into one mat 0 submesh.
        let half_sqrt2 = std::f32::consts::FRAC_1_SQRT_2;
        let json = format!(
            r#"{{
                "asset": {{ "version": "2.0" }},
                "scene": 0,
                "scenes": [{{ "nodes": [0, 3] }}],
                "nodes": [
                    {{ "name": "parent", "translation": [10.0, 2.0, 0.0], "rotation": [0.0, {half_sqrt2}, 0.0, {half_sqrt2}], "children": [1, 2] }},
                    {{ "name": "child_a", "mesh": 0, "scale": [2.0, 2.0, 2.0] }},
                    {{ "name": "child_b", "mesh": 1, "translation": [3.0, 0.0, 0.0] }},
                    {{ "name": "root_c", "mesh": 0, "translation": [-5.0, 0.0, 4.0] }}
                ],
                "materials": [
                    {{ "name": "mat_a" }},
                    {{ "name": "mat_b" }}
                ],
                "meshes": [
                    {{ "primitives": [{{ "attributes": {{ "POSITION": 0 }}, "material": 0 }}] }},
                    {{ "primitives": [{{ "attributes": {{ "POSITION": 0 }}, "material": 1 }}] }}
                ],
                "buffers": [{{ "byteLength": {byte_len} }}],
                "bufferViews": [{{ "buffer": 0, "byteOffset": 0, "byteLength": {byte_len} }}],
                "accessors": [{{
                    "bufferView": 0,
                    "componentType": 5126,
                    "count": 3,
                    "type": "VEC3",
                    "min": [0.0, 0.0, 0.0],
                    "max": [1.0, 1.0, 0.0]
                }}]
            }}"#
        );

        let doc = gltf::Gltf::from_slice(json.as_bytes())
            .expect("valid gltf json")
            .document;
        let buffers = vec![gltf::buffer::Data(raw_bytes)];
        let extracted = extract_scene_data(&doc, &buffers);

        assert_eq!(extracted.vertices.len(), 9);
        assert_eq!(extracted.indices.len(), 9);
        // 3 mesh nodes across 2 materials -> merged into 2 submeshes
        assert_eq!(extracted.submeshes.len(), 2);
        assert_eq!(extracted.submeshes[0].material_index, 0);
        assert_eq!(extracted.submeshes[0].index_count, 6);
        assert_eq!(extracted.submeshes[1].material_index, 1);
        assert_eq!(extracted.submeshes[1].index_count, 3);

        // Child A vertex[1] was local (1,0,0) -> scaled (2,0,0) -> rot +90Y (0,0,-2) -> + (10,2,0) = (10, 2, -2)
        let p_a1 = Vec3::from_array(extracted.vertices[1].position);
        assert!((p_a1 - Vec3::new(10.0, 2.0, -2.0)).length() < 1e-4, "got {p_a1}");

        // Child B vertex[0] was local (0,0,0) + child trans (3,0,0) -> rot +90Y (0,0,-3) -> + (10,2,0) = (10, 2, -3)
        let p_b0 = Vec3::from_array(extracted.vertices[3].position);
        assert!((p_b0 - Vec3::new(10.0, 2.0, -3.0)).length() < 1e-4, "got {p_b0}");
    }

    #[test]
    fn gltf_flips_winding_for_negative_scale_nodes() {
        let positions: [[f32; 3]; 3] = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]];
        let raw_bytes: Vec<u8> = bytemuck::cast_slice(&positions).to_vec();
        let byte_len = raw_bytes.len();
        let json = format!(
            r#"{{
                "asset": {{ "version": "2.0" }},
                "scene": 0,
                "scenes": [{{ "nodes": [0] }}],
                "nodes": [
                    {{ "name": "mirrored", "mesh": 0, "scale": [-1.0, 1.0, 1.0] }}
                ],
                "meshes": [
                    {{ "primitives": [{{ "attributes": {{ "POSITION": 0 }} }}] }}
                ],
                "buffers": [{{ "byteLength": {byte_len} }}],
                "bufferViews": [{{ "buffer": 0, "byteOffset": 0, "byteLength": {byte_len} }}],
                "accessors": [{{
                    "bufferView": 0,
                    "componentType": 5126,
                    "count": 3,
                    "type": "VEC3",
                    "min": [0.0, 0.0, 0.0],
                    "max": [1.0, 1.0, 0.0]
                }}]
            }}"#
        );

        let doc = gltf::Gltf::from_slice(json.as_bytes())
            .expect("valid gltf json")
            .document;
        let buffers = vec![gltf::buffer::Data(raw_bytes)];
        let extracted = extract_scene_data(&doc, &buffers);

        // Winding swapped (0, 2, 1) so mirrored triangle stays CCW facing +Z
        assert_eq!(extracted.indices, vec![0, 2, 1]);
        let n = Vec3::from_array(extracted.vertices[0].normal);
        assert!((n - Vec3::Z).length() < 1e-4, "expected +Z normal, got {n}");
    }

    #[test]
    fn procedural_mesh_primitives_and_texture_validation_work() {
        assert!(PropTextureData::new(0, 4, vec![]).is_err());
        assert!(PropTextureData::new(4, 4, vec![0u8; 16]).is_err());
        let tex = PropTextureData::new(4, 4, vec![255u8; 64]).expect("valid 4x4 rgba");
        assert_eq!(tex.width, 4);
        assert_eq!(tex.height, 4);

        let mut mesh = PropMeshData::new();
        assert!(mesh.is_empty());
        mesh.push_oriented_box(
            Vec3::new(0.0, -0.1, 0.05),
            Vec3::new(0.1, 0.15, 0.05),
            Quat::from_rotation_x(0.25),
            4.0,
        );
        mesh.push_tapered_box(
            Vec3::new(0.0, -0.2, 0.08),
            [0.08, 0.03],
            [0.10, 0.05],
            0.06,
            Quat::IDENTITY,
            4.0,
        );
        mesh.push_cylinder(
            Vec3::new(-0.12, -0.35, 0.05),
            Vec3::new(0.12, -0.35, 0.05),
            0.04,
            8,
            4.0,
        );
        assert!(!mesh.is_empty());
        assert_eq!(mesh.indices.len() % 3, 0);
        for &idx in &mesh.indices {
            assert!((idx as usize) < mesh.vertices.len());
        }
        for v in &mesh.vertices {
            let n = Vec3::from_array(v.normal);
            assert!(n.is_finite() && (n.length() - 1.0).abs() < 1e-3);
            assert!(v.position.iter().all(|c| c.is_finite()));
            assert!(v.uv.iter().all(|c| c.is_finite()));
        }
    }
}
