use crate::renderer::pack_cutaway_flags;
use bytemuck::{Pod, Zeroable};
use glam::Vec3;
use wgpu::util::DeviceExt;

/// Vertex format for procedural static world geometry rendered by `scene.wgsl`.
#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
pub struct StaticVertex {
    /// World-space vertex position.
    pub position: [f32; 3],
    /// Unit outward normal vector.
    pub normal: [f32; 3],
    /// Linear base RGB color.
    pub color: [f32; 3],
    /// Procedural material identifier (`0` floor, `1` concrete, `2` steel, `3` emissive).
    pub mat_id: f32,
}

impl StaticVertex {
    /// `wgpu` vertex buffer layout matching `scene.wgsl` locations `0..=3`.
    pub const LAYOUT: wgpu::VertexBufferLayout<'static> = wgpu::VertexBufferLayout {
        array_stride: size_of::<Self>() as wgpu::BufferAddress,
        step_mode: wgpu::VertexStepMode::Vertex,
        attributes: &wgpu::vertex_attr_array![
            0 => Float32x3,
            1 => Float32x3,
            2 => Float32x3,
            3 => Float32,
        ],
    };
}

/// Axis-aligned bounding box used for floor contact ambient occlusion in `scene.wgsl`.
#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
pub struct ShadowBox {
    /// Minimum corner in `xyz` (`w` unused).
    pub bmin: [f32; 4],
    /// Maximum corner in `xyz` (`w` unused).
    pub bmax: [f32; 4],
}

impl ShadowBox {
    /// Constructs a [`ShadowBox`] from 3D AABB `min` and `max` corners.
    pub fn from_aabb(min: [f32; 3], max: [f32; 3]) -> Self {
        Self {
            bmin: [min[0], min[1], min[2], 0.0],
            bmax: [max[0], max[1], max[2], 0.0],
        }
    }
}

/// CPU-side builder for indexed [`StaticMesh`] world geometry.
#[derive(Default)]
pub struct StaticMeshData {
    /// Accumulated vertex list.
    pub vertices: Vec<StaticVertex>,
    /// Accumulated triangle index list.
    pub indices: Vec<u32>,
}

impl StaticMeshData {
    /// Appends a quad oriented toward `outward_hint` with flat shading.
    #[allow(clippy::too_many_arguments)]
    pub fn push_quad(
        &mut self,
        p0: [f32; 3],
        p1: [f32; 3],
        p2: [f32; 3],
        p3: [f32; 3],
        outward_hint: [f32; 3],
        color: [f32; 3],
        mat_id: f32,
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
        let corners = if flipped {
            [p0, p3, p2, p1]
        } else {
            [p0, p1, p2, p3]
        };

        let base = self.vertices.len() as u32;
        for pos in corners {
            self.vertices.push(StaticVertex {
                position: pos,
                normal,
                color,
                mat_id,
            });
        }
        self.indices
            .extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
    }

    /// Appends an axis-aligned solid box with outward normals.
    pub fn push_box(&mut self, min: [f32; 3], max: [f32; 3], color: [f32; 3], mat_id: f32) {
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

        for (corners, normal) in faces {
            let base = self.vertices.len() as u32;
            for pos in corners {
                self.vertices.push(StaticVertex {
                    position: pos,
                    normal,
                    color,
                    mat_id,
                });
            }
            self.indices
                .extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
        }
    }

    /// Solid concrete/steel ramp sloping along Z from `y0` at `z0` to `y1` at `z1`.
    #[allow(clippy::too_many_arguments)]
    pub fn push_ramp_z(
        &mut self,
        x0: f32,
        x1: f32,
        z0: f32,
        z1: f32,
        y0: f32,
        y1: f32,
        y_base: f32,
        color: [f32; 3],
        mat_id: f32,
    ) {
        // Sloped top deck
        self.push_quad(
            [x0, y0, z0],
            [x0, y1, z1],
            [x1, y1, z1],
            [x1, y0, z0],
            [0.0, 1.0, 0.0],
            color,
            mat_id,
        );
        // -X side wall
        self.push_quad(
            [x0, y_base, z0],
            [x0, y_base, z1],
            [x0, y1, z1],
            [x0, y0, z0],
            [-1.0, 0.0, 0.0],
            color,
            1.0,
        );
        // +X side wall
        self.push_quad(
            [x1, y_base, z1],
            [x1, y_base, z0],
            [x1, y0, z0],
            [x1, y1, z1],
            [1.0, 0.0, 0.0],
            color,
            1.0,
        );
        // End caps (only where elevated above y_base)
        if y0 > y_base + 0.01 {
            self.push_quad(
                [x1, y_base, z0],
                [x0, y_base, z0],
                [x0, y0, z0],
                [x1, y0, z0],
                [0.0, 0.0, -1.0],
                color,
                1.0,
            );
        }
        if y1 > y_base + 0.01 {
            self.push_quad(
                [x0, y_base, z1],
                [x1, y_base, z1],
                [x1, y1, z1],
                [x0, y1, z1],
                [0.0, 0.0, 1.0],
                color,
                1.0,
            );
        }
    }

    /// Solid concrete/steel ramp sloping along X from `y0` at `x0` to `y1` at `x1`.
    #[allow(clippy::too_many_arguments)]
    pub fn push_ramp_x(
        &mut self,
        x0: f32,
        x1: f32,
        z0: f32,
        z1: f32,
        y0: f32,
        y1: f32,
        y_base: f32,
        color: [f32; 3],
        mat_id: f32,
    ) {
        // Sloped top deck
        self.push_quad(
            [x0, y0, z0],
            [x0, y0, z1],
            [x1, y1, z1],
            [x1, y1, z0],
            [0.0, 1.0, 0.0],
            color,
            mat_id,
        );
        // -Z side wall
        self.push_quad(
            [x1, y_base, z0],
            [x0, y_base, z0],
            [x0, y0, z0],
            [x1, y1, z0],
            [0.0, 0.0, -1.0],
            color,
            1.0,
        );
        // +Z side wall
        self.push_quad(
            [x0, y_base, z1],
            [x1, y_base, z1],
            [x1, y1, z1],
            [x0, y0, z1],
            [0.0, 0.0, 1.0],
            color,
            1.0,
        );
        if y0 > y_base + 0.01 {
            self.push_quad(
                [x0, y_base, z0],
                [x0, y_base, z1],
                [x0, y0, z1],
                [x0, y0, z0],
                [-1.0, 0.0, 0.0],
                color,
                1.0,
            );
        }
        if y1 > y_base + 0.01 {
            self.push_quad(
                [x1, y_base, z1],
                [x1, y_base, z0],
                [x1, y1, z0],
                [x1, y1, z1],
                [1.0, 0.0, 0.0],
                color,
                1.0,
            );
        }
    }
}

/// GPU-resident static world mesh created via [`crate::renderer::Renderer::upload_static_mesh`].
pub struct StaticMesh {
    pub(crate) vertex_buffer: wgpu::Buffer,
    pub(crate) index_buffer: wgpu::Buffer,
    pub(crate) num_indices: u32,
}

/// Draw submission entry for a [`StaticMesh`] with shadow and cutaway controls.
#[derive(Copy, Clone)]
pub struct StaticMeshDraw<'a> {
    /// GPU mesh handle to draw.
    pub mesh: &'a StaticMesh,
    /// Whether this mesh writes into dynamic shadow maps.
    pub cast_shadows: bool,
    /// Whether the camera-to-target cutaway capsule may dither this mesh.
    pub allow_ray_cutaway: bool,
    /// Optional cutaway group index (`0` is always opaque).
    pub cutaway_group: u16,
    /// Whether this mesh keeps casting shadows while faded out by its cutaway group.
    pub keep_shadow_when_cut: bool,
}

impl<'a> StaticMeshDraw<'a> {
    /// Creates a default shadow-casting draw referencing `mesh`.
    pub fn new(mesh: &'a StaticMesh) -> Self {
        Self {
            mesh,
            cast_shadows: true,
            allow_ray_cutaway: true,
            cutaway_group: 0,
            keep_shadow_when_cut: true,
        }
    }
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
pub(crate) struct StaticDrawInstanceRaw {
    pub cutaway_flags: u32,
}

impl StaticDrawInstanceRaw {
    pub const LAYOUT: wgpu::VertexBufferLayout<'static> = wgpu::VertexBufferLayout {
        array_stride: size_of::<Self>() as wgpu::BufferAddress,
        step_mode: wgpu::VertexStepMode::Instance,
        attributes: &wgpu::vertex_attr_array![
            4 => Uint32,
        ],
    };

    pub fn new(cutaway_group: u16, allow_ray_cutaway: bool) -> Self {
        Self {
            cutaway_flags: pack_cutaway_flags(cutaway_group, allow_ray_cutaway),
        }
    }
}

impl StaticMesh {
    pub(crate) fn upload(device: &wgpu::Device, label: &str, data: &StaticMeshData) -> Self {
        let vertex_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some(&format!("{label}_vertices")),
            contents: bytemuck::cast_slice(&data.vertices),
            usage: wgpu::BufferUsages::VERTEX,
        });
        let index_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some(&format!("{label}_indices")),
            contents: bytemuck::cast_slice(&data.indices),
            usage: wgpu::BufferUsages::INDEX,
        });
        Self {
            vertex_buffer,
            index_buffer,
            num_indices: data.indices.len() as u32,
        }
    }
}