use crate::mesh::ShadowBox;
use glam::Mat4;
use wgpu::util::DeviceExt;

pub(crate) const DEPTH_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Depth32Float;
pub(crate) const HDR_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;
pub(crate) const NORMAL_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8Unorm;

pub(crate) fn is_srgb_format(format: wgpu::TextureFormat) -> bool {
    matches!(
        format,
        wgpu::TextureFormat::Rgba8UnormSrgb | wgpu::TextureFormat::Bgra8UnormSrgb
    )
}

/// Resolution (width and height in texels) of each omnidirectional point-light cubemap face.
pub const POINT_SHADOW_SIZE: u32 = 512;
pub(crate) const MAX_SHADOW_POINT_LIGHTS: usize = 4;
pub(crate) const POINT_SHADOW_FACES: usize = MAX_SHADOW_POINT_LIGHTS * 6;
/// Resolution (width and height in texels) of each dynamic spotlight 2D shadow map.
pub const SPOT_SHADOW_SIZE: u32 = 1024;
pub(crate) const MAX_SHADOW_SPOT_LIGHTS: usize = 2;
/// Resolution (width and height in texels) of the primary directional key-light shadow map.
pub const DIR_SHADOW_SIZE: u32 = 2048;
pub(crate) const SHADOW_NEAR: f32 = 0.12;
pub(crate) const SHADOW_FAR: f32 = 24.0;

pub(crate) struct Layouts {
    pub shadow_bgl: wgpu::BindGroupLayout,
    pub scene_bgl: wgpu::BindGroupLayout,
    pub prop_material_bgl: wgpu::BindGroupLayout,
    pub skinned_instance_bgl: wgpu::BindGroupLayout,
    pub vfx_bgl: wgpu::BindGroupLayout,
    pub ascii_bgl: wgpu::BindGroupLayout,
    pub bloom_single_bgl: wgpu::BindGroupLayout,
    pub composite_bgl: wgpu::BindGroupLayout,
    pub ui_bgl: wgpu::BindGroupLayout,
}

impl Layouts {
    pub fn new(device: &wgpu::Device) -> Self {
        let tex_float = |binding: u32| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Texture {
                multisampled: false,
                view_dimension: wgpu::TextureViewDimension::D2,
                sample_type: wgpu::TextureSampleType::Float { filterable: true },
            },
            count: None,
        };

        let sampler_entry = |binding: u32| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
            count: None,
        };

        let uniform_entry = |binding: u32, visibility: wgpu::ShaderStages| wgpu::BindGroupLayoutEntry {
            binding,
            visibility,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Uniform,
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };

        let shadow_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("shadow_bgl"),
            entries: &[uniform_entry(0, wgpu::ShaderStages::VERTEX)],
        });

        let storage_ro = |binding: u32| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only: true },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };

        let scene_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("scene_bgl"),
            entries: &[
                uniform_entry(0, wgpu::ShaderStages::VERTEX_FRAGMENT),
                storage_ro(1),
                storage_ro(2),
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        multisampled: false,
                        view_dimension: wgpu::TextureViewDimension::CubeArray,
                        sample_type: wgpu::TextureSampleType::Depth,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 4,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Comparison),
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 5,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        multisampled: false,
                        view_dimension: wgpu::TextureViewDimension::D2Array,
                        sample_type: wgpu::TextureSampleType::Depth,
                    },
                    count: None,
                },
                storage_ro(6),
                storage_ro(7),
                wgpu::BindGroupLayoutEntry {
                    binding: 8,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        multisampled: false,
                        view_dimension: wgpu::TextureViewDimension::D2,
                        sample_type: wgpu::TextureSampleType::Depth,
                    },
                    count: None,
                },
            ],
        });

        let prop_material_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("prop_material_bgl"),
            entries: &[
                uniform_entry(0, wgpu::ShaderStages::FRAGMENT),
                tex_float(1),
                tex_float(2),
                sampler_entry(3),
            ],
        });

        let skinned_instance_bgl =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("skinned_instance_bgl"),
                entries: &[
                    wgpu::BindGroupLayoutEntry {
                        binding: 0,
                        visibility: wgpu::ShaderStages::VERTEX,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Storage { read_only: true },
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 1,
                        visibility: wgpu::ShaderStages::VERTEX,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Storage { read_only: true },
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                ],
            });

        let vfx_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("vfx_bgl"),
            entries: &[uniform_entry(0, wgpu::ShaderStages::VERTEX_FRAGMENT)],
        });

        let ascii_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("ascii_bgl"),
            entries: &[
                tex_float(0),
                tex_float(1),
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        multisampled: false,
                        view_dimension: wgpu::TextureViewDimension::D2,
                        sample_type: wgpu::TextureSampleType::Depth,
                    },
                    count: None,
                },
                tex_float(3),
                uniform_entry(4, wgpu::ShaderStages::FRAGMENT),
            ],
        });

        let bloom_single_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("bloom_single_bgl"),
            entries: &[
                tex_float(0),
                sampler_entry(1),
                uniform_entry(2, wgpu::ShaderStages::FRAGMENT),
            ],
        });

        let composite_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("composite_bgl"),
            entries: &[
                tex_float(0),
                sampler_entry(1),
                uniform_entry(2, wgpu::ShaderStages::FRAGMENT),
                tex_float(3),
            ],
        });

        let ui_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("ui_bgl"),
            entries: &[
                uniform_entry(0, wgpu::ShaderStages::VERTEX_FRAGMENT),
                tex_float(1),
                sampler_entry(2),
            ],
        });

        Self {
            shadow_bgl,
            scene_bgl,
            prop_material_bgl,
            skinned_instance_bgl,
            vfx_bgl,
            ascii_bgl,
            bloom_single_bgl,
            composite_bgl,
            ui_bgl,
        }
    }
}

pub(crate) struct ShadowResources {
    pub point_cube_array_view: wgpu::TextureView,
    pub point_face_views: [wgpu::TextureView; POINT_SHADOW_FACES],
    pub point_face_buffers: [wgpu::Buffer; POINT_SHADOW_FACES],
    pub point_face_bgs: [wgpu::BindGroup; POINT_SHADOW_FACES],
    pub spot_array_view: wgpu::TextureView,
    pub spot_layer_views: [wgpu::TextureView; MAX_SHADOW_SPOT_LIGHTS],
    pub spot_buffers: [wgpu::Buffer; MAX_SHADOW_SPOT_LIGHTS],
    pub spot_bgs: [wgpu::BindGroup; MAX_SHADOW_SPOT_LIGHTS],
    pub dir_view: wgpu::TextureView,
    pub dir_buffer: wgpu::Buffer,
    pub dir_bg: wgpu::BindGroup,
    pub sampler: wgpu::Sampler,
}

impl ShadowResources {
    pub fn new(device: &wgpu::Device, shadow_bgl: &wgpu::BindGroupLayout) -> Self {
        let point_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("shadow_point_cube_array"),
            size: wgpu::Extent3d {
                width: POINT_SHADOW_SIZE,
                height: POINT_SHADOW_SIZE,
                depth_or_array_layers: POINT_SHADOW_FACES as u32,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: DEPTH_FORMAT,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
            texture_binding_view_dimension: Some(wgpu::TextureViewDimension::CubeArray),
        });

        let point_cube_array_view = point_tex.create_view(&wgpu::TextureViewDescriptor {
            label: Some("shadow_point_cube_array_view"),
            dimension: Some(wgpu::TextureViewDimension::CubeArray),
            base_array_layer: 0,
            array_layer_count: Some(POINT_SHADOW_FACES as u32),
            ..Default::default()
        });

        let point_face_views = std::array::from_fn(|layer| {
            point_tex.create_view(&wgpu::TextureViewDescriptor {
                label: Some("shadow_point_face_view"),
                dimension: Some(wgpu::TextureViewDimension::D2),
                base_array_layer: layer as u32,
                array_layer_count: Some(1),
                ..Default::default()
            })
        });

        let identity = Mat4::IDENTITY.to_cols_array_2d();
        let point_face_buffers = std::array::from_fn(|_| {
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("shadow_point_face_vp"),
                contents: bytemuck::bytes_of(&identity),
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            })
        });

        let point_face_bgs = std::array::from_fn(|i| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("shadow_point_face_bg"),
                layout: shadow_bgl,
                entries: &[wgpu::BindGroupEntry {
                    binding: 0,
                    resource: point_face_buffers[i].as_entire_binding(),
                }],
            })
        });

        let spot_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("shadow_spot_array"),
            size: wgpu::Extent3d {
                width: SPOT_SHADOW_SIZE,
                height: SPOT_SHADOW_SIZE,
                depth_or_array_layers: MAX_SHADOW_SPOT_LIGHTS as u32,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: DEPTH_FORMAT,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
            texture_binding_view_dimension: Some(wgpu::TextureViewDimension::D2Array),
        });

        let spot_array_view = spot_tex.create_view(&wgpu::TextureViewDescriptor {
            label: Some("shadow_spot_array_view"),
            dimension: Some(wgpu::TextureViewDimension::D2Array),
            base_array_layer: 0,
            array_layer_count: Some(MAX_SHADOW_SPOT_LIGHTS as u32),
            ..Default::default()
        });

        let spot_layer_views = std::array::from_fn(|layer| {
            spot_tex.create_view(&wgpu::TextureViewDescriptor {
                label: Some("shadow_spot_layer_view"),
                dimension: Some(wgpu::TextureViewDimension::D2),
                base_array_layer: layer as u32,
                array_layer_count: Some(1),
                ..Default::default()
            })
        });

        let spot_buffers = std::array::from_fn(|_| {
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("shadow_spot_vp"),
                contents: bytemuck::bytes_of(&identity),
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            })
        });

        let spot_bgs = std::array::from_fn(|i| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("shadow_spot_bg"),
                layout: shadow_bgl,
                entries: &[wgpu::BindGroupEntry {
                    binding: 0,
                    resource: spot_buffers[i].as_entire_binding(),
                }],
            })
        });

        let dir_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("shadow_dir_map"),
            size: wgpu::Extent3d {
                width: DIR_SHADOW_SIZE,
                height: DIR_SHADOW_SIZE,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: DEPTH_FORMAT,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });

        let dir_view = dir_tex.create_view(&wgpu::TextureViewDescriptor {
            label: Some("shadow_dir_view"),
            dimension: Some(wgpu::TextureViewDimension::D2),
            ..Default::default()
        });

        let dir_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("shadow_dir_vp"),
            contents: bytemuck::bytes_of(&identity),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });

        let dir_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("shadow_dir_bg"),
            layout: shadow_bgl,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: dir_buffer.as_entire_binding(),
            }],
        });

        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("shadow_sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            compare: Some(wgpu::CompareFunction::LessEqual),
            ..Default::default()
        });

        Self {
            point_cube_array_view,
            point_face_views,
            point_face_buffers,
            point_face_bgs,
            spot_array_view,
            spot_layer_views,
            spot_buffers,
            spot_bgs,
            dir_view,
            dir_buffer,
            dir_bg,
            sampler,
        }
    }
}

/// Computes clamped internal 3D/post target dimensions `(width, height)` for `render_scale` in `0.5..=1.0`.
pub(crate) fn scaled_target_dims(vp_w: u32, vp_h: u32, render_scale: f32) -> (u32, u32) {
    let scale = if render_scale.is_finite() {
        render_scale.clamp(0.5, 1.0)
    } else {
        1.0
    };
    let w_nat = vp_w.max(1);
    let h_nat = vp_h.max(1);
    let rw = ((w_nat as f32 * scale).round() as u32).clamp(1, w_nat);
    let rh = ((h_nat as f32 * scale).round() as u32).clamp(1, h_nat);
    (rw, rh)
}

pub(crate) struct TargetBuffers<'a> {
    pub atlas_view: &'a wgpu::TextureView,
    pub cell_dims: (u32, u32),
    pub cached_atlas_views: &'a [((u32, u32), wgpu::TextureView)],
    pub ascii_params_buffer: &'a wgpu::Buffer,
    pub post_uniform_buffer: &'a wgpu::Buffer,
    pub linear_sampler: &'a wgpu::Sampler,
    pub nearest_sampler: &'a wgpu::Sampler,
    pub output_format: wgpu::TextureFormat,
}

pub(crate) struct FrameTargets {
    pub width: u32,
    pub height: u32,
    pub depth_view: wgpu::TextureView,
    pub scene_color_view: wgpu::TextureView,
    pub scene_normal_view: wgpu::TextureView,
    pub ascii_view: wgpu::TextureView,
    pub bloom_a_view: wgpu::TextureView,
    pub bloom_b_view: wgpu::TextureView,
    pub post_output_view: wgpu::TextureView,
    ascii_bg_cache: Vec<((u32, u32), wgpu::BindGroup)>,
    active_ascii_bg: usize,
    pub extract_scene_bg: wgpu::BindGroup,
    pub extract_ascii_bg: wgpu::BindGroup,
    pub blur_h_bg: wgpu::BindGroup,
    pub blur_v_bg: wgpu::BindGroup,
    pub composite_scene_bg: wgpu::BindGroup,
    pub composite_ascii_bg: wgpu::BindGroup,
    pub blit_nearest_bg: wgpu::BindGroup,
    pub blit_linear_bg: wgpu::BindGroup,
}

fn create_tex_view(
    device: &wgpu::Device,
    label: &str,
    width: u32,
    height: u32,
    format: wgpu::TextureFormat,
) -> wgpu::TextureView {
    let tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        size: wgpu::Extent3d {
            width: width.max(1),
            height: height.max(1),
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
        view_formats: &[],
        texture_binding_view_dimension: None,
    });
    tex.create_view(&wgpu::TextureViewDescriptor::default())
}

fn make_ascii_bind_group(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    scene_color_view: &wgpu::TextureView,
    scene_normal_view: &wgpu::TextureView,
    depth_view: &wgpu::TextureView,
    atlas_view: &wgpu::TextureView,
    ascii_params_buffer: &wgpu::Buffer,
) -> wgpu::BindGroup {
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("ascii_bg"),
        layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::TextureView(scene_color_view),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: wgpu::BindingResource::TextureView(scene_normal_view),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: wgpu::BindingResource::TextureView(depth_view),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: wgpu::BindingResource::TextureView(atlas_view),
            },
            wgpu::BindGroupEntry {
                binding: 4,
                resource: ascii_params_buffer.as_entire_binding(),
            },
        ],
    })
}

impl FrameTargets {
    pub fn new(
        device: &wgpu::Device,
        layouts: &Layouts,
        width: u32,
        height: u32,
        buffers: &TargetBuffers<'_>,
    ) -> Self {
        let width = width.max(1);
        let height = height.max(1);
        let depth_view = create_tex_view(device, "depth_tex", width, height, DEPTH_FORMAT);
        let scene_color_view = create_tex_view(device, "scene_color", width, height, HDR_FORMAT);
        let scene_normal_view =
            create_tex_view(device, "scene_normal", width, height, NORMAL_FORMAT);
        let ascii_view = create_tex_view(device, "ascii_hdr", width, height, HDR_FORMAT);
        let post_output_view = create_tex_view(
            device,
            "post_output_scaled",
            width,
            height,
            buffers.output_format,
        );

        // Half-resolution HDR bloom targets for crisp anti-firefly downsample + soft wide halos.
        let bw = (width / 2).max(1);
        let bh = (height / 2).max(1);
        let bloom_a_view = create_tex_view(device, "bloom_a", bw, bh, HDR_FORMAT);
        let bloom_b_view = create_tex_view(device, "bloom_b", bw, bh, HDR_FORMAT);

        let mut ascii_bg_cache = Vec::with_capacity(buffers.cached_atlas_views.len().max(1));
        for (dims, view) in buffers.cached_atlas_views {
            let bg = make_ascii_bind_group(
                device,
                &layouts.ascii_bgl,
                &scene_color_view,
                &scene_normal_view,
                &depth_view,
                view,
                buffers.ascii_params_buffer,
            );
            ascii_bg_cache.push((*dims, bg));
        }
        let active_ascii_bg = if let Some(idx) = ascii_bg_cache
            .iter()
            .position(|(dims, _)| *dims == buffers.cell_dims)
        {
            idx
        } else {
            let bg = make_ascii_bind_group(
                device,
                &layouts.ascii_bgl,
                &scene_color_view,
                &scene_normal_view,
                &depth_view,
                buffers.atlas_view,
                buffers.ascii_params_buffer,
            );
            ascii_bg_cache.push((buffers.cell_dims, bg));
            ascii_bg_cache.len() - 1
        };

        let make_single = |label: &str, view: &wgpu::TextureView, sampler: &wgpu::Sampler| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(label),
                layout: &layouts.bloom_single_bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::TextureView(view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::Sampler(sampler),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: buffers.post_uniform_buffer.as_entire_binding(),
                    },
                ],
            })
        };

        let extract_scene_bg =
            make_single("extract_scene_bg", &scene_color_view, buffers.linear_sampler);
        let extract_ascii_bg =
            make_single("extract_ascii_bg", &ascii_view, buffers.linear_sampler);
        let blur_h_bg = make_single("blur_h_bg", &bloom_a_view, buffers.linear_sampler);
        let blur_v_bg = make_single("blur_v_bg", &bloom_b_view, buffers.linear_sampler);
        let blit_nearest_bg =
            make_single("blit_nearest_bg", &post_output_view, buffers.nearest_sampler);
        let blit_linear_bg =
            make_single("blit_linear_bg", &post_output_view, buffers.linear_sampler);

        let make_composite = |label: &str, view: &wgpu::TextureView| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(label),
                layout: &layouts.composite_bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::TextureView(view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::Sampler(buffers.linear_sampler),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: buffers.post_uniform_buffer.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: wgpu::BindingResource::TextureView(&bloom_a_view),
                    },
                ],
            })
        };

        let composite_scene_bg = make_composite("composite_scene_bg", &scene_color_view);
        let composite_ascii_bg = make_composite("composite_ascii_bg", &ascii_view);

        Self {
            width,
            height,
            depth_view,
            scene_color_view,
            scene_normal_view,
            ascii_view,
            bloom_a_view,
            bloom_b_view,
            post_output_view,
            ascii_bg_cache,
            active_ascii_bg,
            extract_scene_bg,
            extract_ascii_bg,
            blur_h_bg,
            blur_v_bg,
            composite_scene_bg,
            composite_ascii_bg,
            blit_nearest_bg,
            blit_linear_bg,
        }
    }

    pub fn ascii_bg(&self) -> &wgpu::BindGroup {
        &self.ascii_bg_cache[self.active_ascii_bg].1
    }

    pub fn select_or_build_ascii_bg(
        &mut self,
        device: &wgpu::Device,
        layouts: &Layouts,
        cell_dims: (u32, u32),
        atlas_view: &wgpu::TextureView,
        ascii_params_buffer: &wgpu::Buffer,
    ) {
        if let Some(idx) = self
            .ascii_bg_cache
            .iter()
            .position(|(dims, _)| *dims == cell_dims)
        {
            self.active_ascii_bg = idx;
            return;
        }
        let bg = make_ascii_bind_group(
            device,
            &layouts.ascii_bgl,
            &self.scene_color_view,
            &self.scene_normal_view,
            &self.depth_view,
            atlas_view,
            ascii_params_buffer,
        );
        self.ascii_bg_cache.push((cell_dims, bg));
        self.active_ascii_bg = self.ascii_bg_cache.len() - 1;
    }

    pub fn rebuild_ascii_bg_cache(
        &mut self,
        device: &wgpu::Device,
        layouts: &Layouts,
        cell_dims: (u32, u32),
        atlas_view: &wgpu::TextureView,
        cached_atlas_views: &[((u32, u32), wgpu::TextureView)],
        ascii_params_buffer: &wgpu::Buffer,
    ) {
        self.ascii_bg_cache.clear();
        for (dims, view) in cached_atlas_views {
            let bg = make_ascii_bind_group(
                device,
                &layouts.ascii_bgl,
                &self.scene_color_view,
                &self.scene_normal_view,
                &self.depth_view,
                view,
                ascii_params_buffer,
            );
            self.ascii_bg_cache.push((*dims, bg));
        }
        self.select_or_build_ascii_bg(device, layouts, cell_dims, atlas_view, ascii_params_buffer);
    }
}

pub(crate) fn create_vfx_bind_group(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    uniform_buffer: &wgpu::Buffer,
) -> wgpu::BindGroup {
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("vfx_bg"),
        layout,
        entries: &[wgpu::BindGroupEntry {
            binding: 0,
            resource: uniform_buffer.as_entire_binding(),
        }],
    })
}

pub(crate) fn create_skinned_instance_bind_group(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    instance_buffer: &wgpu::Buffer,
    palette_buffer: &wgpu::Buffer,
) -> wgpu::BindGroup {
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("skinned_instance_bg"),
        layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: instance_buffer.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: palette_buffer.as_entire_binding(),
            },
        ],
    })
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn create_scene_bind_group(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    uniform_buffer: &wgpu::Buffer,
    shadow_boxes: &[ShadowBox],
    light_buffer: &wgpu::Buffer,
    shadow: &ShadowResources,
    interior_buffer: &wgpu::Buffer,
    los_buffer: &wgpu::Buffer,
) -> wgpu::BindGroup {
    let fallback = [ShadowBox::from_aabb([1e5, 1e5, 1e5], [1e5, 1e5, 1e5])];
    let slice = if shadow_boxes.is_empty() {
        &fallback[..]
    } else {
        shadow_boxes
    };
    let shadow_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("shadow_boxes"),
        contents: bytemuck::cast_slice(slice),
        usage: wgpu::BufferUsages::STORAGE,
    });
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("scene_bg"),
        layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: uniform_buffer.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: shadow_buffer.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: light_buffer.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: wgpu::BindingResource::TextureView(&shadow.point_cube_array_view),
            },
            wgpu::BindGroupEntry {
                binding: 4,
                resource: wgpu::BindingResource::Sampler(&shadow.sampler),
            },
            wgpu::BindGroupEntry {
                binding: 5,
                resource: wgpu::BindingResource::TextureView(&shadow.spot_array_view),
            },
            wgpu::BindGroupEntry {
                binding: 6,
                resource: interior_buffer.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 7,
                resource: los_buffer.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 8,
                resource: wgpu::BindingResource::TextureView(&shadow.dir_view),
            },
        ],
    })
}
