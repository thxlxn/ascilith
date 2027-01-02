use super::targets::{Layouts, DEPTH_FORMAT, HDR_FORMAT, NORMAL_FORMAT};
use crate::mesh::{StaticDrawInstanceRaw, StaticVertex};
use crate::prop::{PropInstanceRaw, PropVertex};
use crate::skinned::SkinnedVertex;
use crate::ui::UiVertex;
use crate::vfx::{VfxBeamGpu, VfxQuadGpu};
use std::borrow::Cow;
use std::fs;
use std::path::Path;

const SHADOW_WGSL: &str = include_str!("../../shaders/shadow.wgsl");
const SCENE_WGSL: &str = include_str!("../../shaders/scene.wgsl");
const SKY_WGSL: &str = include_str!("../../shaders/sky.wgsl");
const PROP_WGSL: &str = include_str!("../../shaders/prop.wgsl");
const CHARACTER_WGSL: &str = include_str!("../../shaders/character.wgsl");
const VFX_WGSL: &str = include_str!("../../shaders/vfx.wgsl");
const ASCII_WGSL: &str = include_str!("../../shaders/ascii.wgsl");
const BLOOM_WGSL: &str = include_str!("../../shaders/bloom.wgsl");
const UI_WGSL: &str = include_str!("../../shaders/ui.wgsl");

fn embedded_shader(file: &str) -> &'static str {
    match file {
        "shadow.wgsl" => SHADOW_WGSL,
        "scene.wgsl" => SCENE_WGSL,
        "sky.wgsl" => SKY_WGSL,
        "prop.wgsl" => PROP_WGSL,
        "character.wgsl" => CHARACTER_WGSL,
        "vfx.wgsl" => VFX_WGSL,
        "ascii.wgsl" => ASCII_WGSL,
        "bloom.wgsl" => BLOOM_WGSL,
        "ui.wgsl" => UI_WGSL,
        _ => panic!("Unknown embedded shader: {file}"),
    }
}

fn load_shader_source(
    file: &str,
    override_dir: Option<&Path>,
) -> Result<(String, Cow<'static, str>), String> {
    if let Some(dir) = override_dir {
        let path = dir.join(file);
        let label = path.to_string_lossy().into_owned();
        let src = fs::read_to_string(&path).map_err(|e| format!("Failed to read {label}: {e}"))?;
        Ok((label, Cow::Owned(src)))
    } else {
        Ok((format!("embedded://{file}"), Cow::Borrowed(embedded_shader(file))))
    }
}

fn create_shader_module(
    device: &wgpu::Device,
    label: &str,
    src: Cow<'static, str>,
) -> wgpu::ShaderModule {
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some(label),
        source: wgpu::ShaderSource::Wgsl(src),
    });
    let info = pollster::block_on(module.get_compilation_info());
    for msg in &info.messages {
        if msg.message_type == wgpu::CompilationMessageType::Error {
            eprintln!("{label}: {}", msg.message);
        }
    }
    module
}

fn make_fullscreen_pipeline(
    device: &wgpu::Device,
    label: &str,
    layout: &wgpu::PipelineLayout,
    shader: &wgpu::ShaderModule,
    fs_entry: &str,
    target_format: wgpu::TextureFormat,
) -> wgpu::RenderPipeline {
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some(label),
        layout: Some(layout),
        vertex: wgpu::VertexState {
            module: shader,
            entry_point: Some("vs_main"),
            buffers: &[],
            compilation_options: wgpu::PipelineCompilationOptions::default(),
        },
        fragment: Some(wgpu::FragmentState {
            module: shader,
            entry_point: Some(fs_entry),
            targets: &[Some(wgpu::ColorTargetState {
                format: target_format,
                blend: Some(wgpu::BlendState::REPLACE),
                write_mask: wgpu::ColorWrites::ALL,
            })],
            compilation_options: wgpu::PipelineCompilationOptions::default(),
        }),
        primitive: wgpu::PrimitiveState::default(),
        depth_stencil: None,
        multisample: wgpu::MultisampleState::default(),
        multiview_mask: None,
        cache: None,
    })
}

fn build_shadow_pipelines(
    device: &wgpu::Device,
    layouts: &Layouts,
    shader_dir: Option<&Path>,
) -> Result<
    (
        wgpu::RenderPipeline,
        wgpu::RenderPipeline,
        wgpu::RenderPipeline,
    ),
    String,
> {
    let (label, src) = load_shader_source("shadow.wgsl", shader_dir)?;
    let guard = device.push_error_scope(wgpu::ErrorFilter::Validation);
    let shader = create_shader_module(device, &label, src);

    let depth_state = Some(wgpu::DepthStencilState {
        format: DEPTH_FORMAT,
        depth_write_enabled: Some(true),
        depth_compare: Some(wgpu::CompareFunction::Less),
        stencil: wgpu::StencilState::default(),
        bias: wgpu::DepthBiasState {
            constant: 2,
            slope_scale: 2.0,
            clamp: 0.0,
        },
    });

    let prim_state = wgpu::PrimitiveState {
        topology: wgpu::PrimitiveTopology::TriangleList,
        front_face: wgpu::FrontFace::Ccw,
        cull_mode: Some(wgpu::Face::Back),
        ..Default::default()
    };

    let prop_prim_state = wgpu::PrimitiveState {
        topology: wgpu::PrimitiveTopology::TriangleList,
        front_face: wgpu::FrontFace::Ccw,
        cull_mode: None,
        ..Default::default()
    };

    let static_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("shadow_static_layout"),
        bind_group_layouts: &[Some(&layouts.shadow_bgl)],
        immediate_size: 0,
    });
    let shadow_static = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("shadow_static_pipeline"),
        layout: Some(&static_layout),
        vertex: wgpu::VertexState {
            module: &shader,
            entry_point: Some("vs_static"),
            buffers: &[Some(StaticVertex::LAYOUT)],
            compilation_options: wgpu::PipelineCompilationOptions::default(),
        },
        fragment: None,
        primitive: prim_state,
        depth_stencil: depth_state.clone(),
        multisample: wgpu::MultisampleState::default(),
        multiview_mask: None,
        cache: None,
    });

    let shadow_prop = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("shadow_prop_pipeline"),
        layout: Some(&static_layout),
        vertex: wgpu::VertexState {
            module: &shader,
            entry_point: Some("vs_prop"),
            buffers: &[Some(PropVertex::LAYOUT), Some(PropInstanceRaw::LAYOUT)],
            compilation_options: wgpu::PipelineCompilationOptions::default(),
        },
        fragment: None,
        primitive: prop_prim_state,
        depth_stencil: depth_state.clone(),
        multisample: wgpu::MultisampleState::default(),
        multiview_mask: None,
        cache: None,
    });

    let skinned_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("shadow_skinned_layout"),
        bind_group_layouts: &[Some(&layouts.shadow_bgl), Some(&layouts.skinned_instance_bgl)],
        immediate_size: 0,
    });
    let shadow_skinned = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("shadow_skinned_pipeline"),
        layout: Some(&skinned_layout),
        vertex: wgpu::VertexState {
            module: &shader,
            entry_point: Some("vs_skinned"),
            buffers: &[Some(SkinnedVertex::LAYOUT)],
            compilation_options: wgpu::PipelineCompilationOptions::default(),
        },
        fragment: None,
        primitive: prim_state,
        depth_stencil: depth_state,
        multisample: wgpu::MultisampleState::default(),
        multiview_mask: None,
        cache: None,
    });

    if let Some(err) = pollster::block_on(guard.pop()) {
        return Err(format!("shadow.wgsl: {err}"));
    }
    Ok((shadow_static, shadow_prop, shadow_skinned))
}

fn gbuffer_targets() -> [Option<wgpu::ColorTargetState>; 2] {
    [
        Some(wgpu::ColorTargetState {
            format: HDR_FORMAT,
            blend: Some(wgpu::BlendState::REPLACE),
            write_mask: wgpu::ColorWrites::ALL,
        }),
        Some(wgpu::ColorTargetState {
            format: NORMAL_FORMAT,
            blend: Some(wgpu::BlendState::REPLACE),
            write_mask: wgpu::ColorWrites::ALL,
        }),
    ]
}

fn gbuffer_depth_state() -> Option<wgpu::DepthStencilState> {
    Some(wgpu::DepthStencilState {
        format: DEPTH_FORMAT,
        depth_write_enabled: Some(true),
        depth_compare: Some(wgpu::CompareFunction::Less),
        stencil: wgpu::StencilState::default(),
        bias: wgpu::DepthBiasState::default(),
    })
}

fn build_scene_pipeline(
    device: &wgpu::Device,
    layouts: &Layouts,
    shader_dir: Option<&Path>,
) -> Result<wgpu::RenderPipeline, String> {
    let (label, src) = load_shader_source("scene.wgsl", shader_dir)?;
    let guard = device.push_error_scope(wgpu::ErrorFilter::Validation);
    let shader = create_shader_module(device, &label, src);
    let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("scene_layout"),
        bind_group_layouts: &[Some(&layouts.scene_bgl)],
        immediate_size: 0,
    });
    let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("scene_pipeline"),
        layout: Some(&layout),
        vertex: wgpu::VertexState {
            module: &shader,
            entry_point: Some("vs_main"),
            buffers: &[Some(StaticVertex::LAYOUT), Some(StaticDrawInstanceRaw::LAYOUT)],
            compilation_options: wgpu::PipelineCompilationOptions::default(),
        },
        fragment: Some(wgpu::FragmentState {
            module: &shader,
            entry_point: Some("fs_main"),
            targets: &gbuffer_targets(),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
        }),
        primitive: wgpu::PrimitiveState {
            topology: wgpu::PrimitiveTopology::TriangleList,
            front_face: wgpu::FrontFace::Ccw,
            cull_mode: Some(wgpu::Face::Back),
            ..Default::default()
        },
        depth_stencil: gbuffer_depth_state(),
        multisample: wgpu::MultisampleState::default(),
        multiview_mask: None,
        cache: None,
    });
    if let Some(err) = pollster::block_on(guard.pop()) {
        return Err(format!("scene.wgsl: {err}"));
    }
    Ok(pipeline)
}

fn build_sky_pipeline(
    device: &wgpu::Device,
    layouts: &Layouts,
    shader_dir: Option<&Path>,
) -> Result<wgpu::RenderPipeline, String> {
    let (label, src) = load_shader_source("sky.wgsl", shader_dir)?;
    let guard = device.push_error_scope(wgpu::ErrorFilter::Validation);
    let shader = create_shader_module(device, &label, src);
    let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("sky_layout"),
        bind_group_layouts: &[Some(&layouts.scene_bgl)],
        immediate_size: 0,
    });
    let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("sky_pipeline"),
        layout: Some(&layout),
        vertex: wgpu::VertexState {
            module: &shader,
            entry_point: Some("vs_main"),
            buffers: &[],
            compilation_options: wgpu::PipelineCompilationOptions::default(),
        },
        fragment: Some(wgpu::FragmentState {
            module: &shader,
            entry_point: Some("fs_main"),
            targets: &gbuffer_targets(),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
        }),
        primitive: wgpu::PrimitiveState::default(),
        depth_stencil: Some(wgpu::DepthStencilState {
            format: DEPTH_FORMAT,
            depth_write_enabled: Some(false),
            depth_compare: Some(wgpu::CompareFunction::LessEqual),
            stencil: wgpu::StencilState::default(),
            bias: wgpu::DepthBiasState::default(),
        }),
        multisample: wgpu::MultisampleState::default(),
        multiview_mask: None,
        cache: None,
    });
    if let Some(err) = pollster::block_on(guard.pop()) {
        return Err(format!("sky.wgsl: {err}"));
    }
    Ok(pipeline)
}

fn build_prop_pipeline(
    device: &wgpu::Device,
    layouts: &Layouts,
    shader_dir: Option<&Path>,
) -> Result<wgpu::RenderPipeline, String> {
    let (label, src) = load_shader_source("prop.wgsl", shader_dir)?;
    let guard = device.push_error_scope(wgpu::ErrorFilter::Validation);
    let shader = create_shader_module(device, &label, src);
    let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("prop_layout"),
        bind_group_layouts: &[Some(&layouts.scene_bgl), Some(&layouts.prop_material_bgl)],
        immediate_size: 0,
    });
    let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("prop_pipeline"),
        layout: Some(&layout),
        vertex: wgpu::VertexState {
            module: &shader,
            entry_point: Some("vs_main"),
            buffers: &[Some(PropVertex::LAYOUT), Some(PropInstanceRaw::LAYOUT)],
            compilation_options: wgpu::PipelineCompilationOptions::default(),
        },
        fragment: Some(wgpu::FragmentState {
            module: &shader,
            entry_point: Some("fs_main"),
            targets: &gbuffer_targets(),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
        }),
        primitive: wgpu::PrimitiveState {
            topology: wgpu::PrimitiveTopology::TriangleList,
            front_face: wgpu::FrontFace::Ccw,
            cull_mode: None,
            ..Default::default()
        },
        depth_stencil: gbuffer_depth_state(),
        multisample: wgpu::MultisampleState::default(),
        multiview_mask: None,
        cache: None,
    });
    if let Some(err) = pollster::block_on(guard.pop()) {
        return Err(format!("prop.wgsl: {err}"));
    }
    Ok(pipeline)
}

fn build_skinned_pipeline(
    device: &wgpu::Device,
    layouts: &Layouts,
    shader_dir: Option<&Path>,
) -> Result<wgpu::RenderPipeline, String> {
    let (label, src) = load_shader_source("character.wgsl", shader_dir)?;
    let guard = device.push_error_scope(wgpu::ErrorFilter::Validation);
    let shader = create_shader_module(device, &label, src);
    let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("skinned_layout"),
        bind_group_layouts: &[
            Some(&layouts.scene_bgl),
            Some(&layouts.skinned_instance_bgl),
            Some(&layouts.prop_material_bgl),
        ],
        immediate_size: 0,
    });
    let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("skinned_pipeline"),
        layout: Some(&layout),
        vertex: wgpu::VertexState {
            module: &shader,
            entry_point: Some("vs_main"),
            buffers: &[Some(SkinnedVertex::LAYOUT)],
            compilation_options: wgpu::PipelineCompilationOptions::default(),
        },
        fragment: Some(wgpu::FragmentState {
            module: &shader,
            entry_point: Some("fs_main"),
            targets: &gbuffer_targets(),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
        }),
        primitive: wgpu::PrimitiveState {
            topology: wgpu::PrimitiveTopology::TriangleList,
            front_face: wgpu::FrontFace::Ccw,
            cull_mode: Some(wgpu::Face::Back),
            ..Default::default()
        },
        depth_stencil: gbuffer_depth_state(),
        multisample: wgpu::MultisampleState::default(),
        multiview_mask: None,
        cache: None,
    });
    if let Some(err) = pollster::block_on(guard.pop()) {
        return Err(format!("character.wgsl: {err}"));
    }
    Ok(pipeline)
}

const VFX_ADDITIVE_BLEND: wgpu::BlendState = wgpu::BlendState {
    color: wgpu::BlendComponent {
        src_factor: wgpu::BlendFactor::SrcAlpha,
        dst_factor: wgpu::BlendFactor::One,
        operation: wgpu::BlendOperation::Add,
    },
    alpha: wgpu::BlendComponent {
        src_factor: wgpu::BlendFactor::Zero,
        dst_factor: wgpu::BlendFactor::One,
        operation: wgpu::BlendOperation::Add,
    },
};

struct VfxPipelines {
    beam: wgpu::RenderPipeline,
    quad_alpha: wgpu::RenderPipeline,
    quad_additive: wgpu::RenderPipeline,
    decal_alpha: wgpu::RenderPipeline,
    decal_additive: wgpu::RenderPipeline,
}

fn build_vfx_pipelines(
    device: &wgpu::Device,
    layouts: &Layouts,
    shader_dir: Option<&Path>,
) -> Result<VfxPipelines, String> {
    let (label, src) = load_shader_source("vfx.wgsl", shader_dir)?;
    let guard = device.push_error_scope(wgpu::ErrorFilter::Validation);
    let shader = create_shader_module(device, &label, src);

    let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("vfx_layout"),
        bind_group_layouts: &[Some(&layouts.vfx_bgl)],
        immediate_size: 0,
    });

    let prim_state = wgpu::PrimitiveState {
        topology: wgpu::PrimitiveTopology::TriangleList,
        front_face: wgpu::FrontFace::Ccw,
        cull_mode: None,
        ..Default::default()
    };

    let make_depth = |bias: wgpu::DepthBiasState| {
        Some(wgpu::DepthStencilState {
            format: DEPTH_FORMAT,
            depth_write_enabled: Some(false),
            depth_compare: Some(wgpu::CompareFunction::LessEqual),
            stencil: wgpu::StencilState::default(),
            bias,
        })
    };

    let decal_bias = wgpu::DepthBiasState {
        constant: -2,
        slope_scale: -1.0,
        clamp: 0.0,
    };

    let make_vfx = |name: &str,
                    vs_entry: &str,
                    fs_entry: &str,
                    vbuf: wgpu::VertexBufferLayout<'static>,
                    blend: wgpu::BlendState,
                    bias: wgpu::DepthBiasState| {
        device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some(name),
            layout: Some(&layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some(vs_entry),
                buffers: &[Some(vbuf)],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some(fs_entry),
                // Dedicated pre-ASCII HDR VFX pass writes only to scene_color (@location(0));
                // G-buffer normal/fog is not bound in this pass so it stays untouched.
                targets: &[Some(wgpu::ColorTargetState {
                    format: HDR_FORMAT,
                    blend: Some(blend),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            }),
            primitive: prim_state,
            depth_stencil: make_depth(bias),
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        })
    };

    let beam = make_vfx(
        "vfx_beam_pipeline",
        "vs_beam",
        "fs_beam",
        VfxBeamGpu::LAYOUT,
        VFX_ADDITIVE_BLEND,
        wgpu::DepthBiasState::default(),
    );
    let quad_alpha = make_vfx(
        "vfx_quad_alpha_pipeline",
        "vs_quad",
        "fs_quad",
        VfxQuadGpu::LAYOUT,
        wgpu::BlendState::ALPHA_BLENDING,
        wgpu::DepthBiasState::default(),
    );
    let quad_additive = make_vfx(
        "vfx_quad_additive_pipeline",
        "vs_quad",
        "fs_quad",
        VfxQuadGpu::LAYOUT,
        VFX_ADDITIVE_BLEND,
        wgpu::DepthBiasState::default(),
    );
    let decal_alpha = make_vfx(
        "vfx_decal_alpha_pipeline",
        "vs_quad",
        "fs_quad",
        VfxQuadGpu::LAYOUT,
        wgpu::BlendState::ALPHA_BLENDING,
        decal_bias,
    );
    let decal_additive = make_vfx(
        "vfx_decal_additive_pipeline",
        "vs_quad",
        "fs_quad",
        VfxQuadGpu::LAYOUT,
        VFX_ADDITIVE_BLEND,
        decal_bias,
    );

    if let Some(err) = pollster::block_on(guard.pop()) {
        return Err(format!("vfx.wgsl: {err}"));
    }
    Ok(VfxPipelines {
        beam,
        quad_alpha,
        quad_additive,
        decal_alpha,
        decal_additive,
    })
}

fn build_ascii_pipeline(
    device: &wgpu::Device,
    layouts: &Layouts,
    shader_dir: Option<&Path>,
) -> Result<wgpu::RenderPipeline, String> {
    let (label, src) = load_shader_source("ascii.wgsl", shader_dir)?;
    let guard = device.push_error_scope(wgpu::ErrorFilter::Validation);
    let shader = create_shader_module(device, &label, src);
    let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("ascii_layout"),
        bind_group_layouts: &[Some(&layouts.ascii_bgl)],
        immediate_size: 0,
    });
    let pipeline = make_fullscreen_pipeline(
        device,
        "ascii_pipeline",
        &layout,
        &shader,
        "fs_main",
        HDR_FORMAT,
    );
    if let Some(err) = pollster::block_on(guard.pop()) {
        return Err(format!("ascii.wgsl: {err}"));
    }
    Ok(pipeline)
}

struct BloomPipelines {
    extract: wgpu::RenderPipeline,
    blur_h: wgpu::RenderPipeline,
    blur_v: wgpu::RenderPipeline,
    composite: wgpu::RenderPipeline,
    blit_nearest: wgpu::RenderPipeline,
    blit_sharp_nearest: wgpu::RenderPipeline,
}

fn build_bloom_pipelines(
    device: &wgpu::Device,
    layouts: &Layouts,
    surface_format: wgpu::TextureFormat,
    shader_dir: Option<&Path>,
) -> Result<BloomPipelines, String> {
    let (label, src) = load_shader_source("bloom.wgsl", shader_dir)?;
    let guard = device.push_error_scope(wgpu::ErrorFilter::Validation);
    let shader = create_shader_module(device, &label, src);

    let single_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("bloom_single_layout"),
        bind_group_layouts: &[Some(&layouts.bloom_single_bgl)],
        immediate_size: 0,
    });
    let composite_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("composite_layout"),
        bind_group_layouts: &[Some(&layouts.composite_bgl)],
        immediate_size: 0,
    });

    let extract = make_fullscreen_pipeline(
        device,
        "bloom_extract",
        &single_layout,
        &shader,
        "fs_extract",
        HDR_FORMAT,
    );
    let blur_h = make_fullscreen_pipeline(
        device,
        "bloom_blur_h",
        &single_layout,
        &shader,
        "fs_blur_h",
        HDR_FORMAT,
    );
    let blur_v = make_fullscreen_pipeline(
        device,
        "bloom_blur_v",
        &single_layout,
        &shader,
        "fs_blur_v",
        HDR_FORMAT,
    );
    let composite = make_fullscreen_pipeline(
        device,
        "bloom_composite",
        &composite_layout,
        &shader,
        "fs_composite",
        surface_format,
    );
    let blit_nearest = make_fullscreen_pipeline(
        device,
        "post_blit_nearest",
        &single_layout,
        &shader,
        "fs_blit",
        surface_format,
    );
    let blit_sharp_nearest = make_fullscreen_pipeline(
        device,
        "post_blit_sharp_nearest",
        &single_layout,
        &shader,
        "fs_blit_sharp_nearest",
        surface_format,
    );

    if let Some(err) = pollster::block_on(guard.pop()) {
        return Err(format!("bloom.wgsl: {err}"));
    }
    Ok(BloomPipelines {
        extract,
        blur_h,
        blur_v,
        composite,
        blit_nearest,
        blit_sharp_nearest,
    })
}

fn build_ui_pipeline(
    device: &wgpu::Device,
    layouts: &Layouts,
    surface_format: wgpu::TextureFormat,
    shader_dir: Option<&Path>,
) -> Result<wgpu::RenderPipeline, String> {
    let (label, src) = load_shader_source("ui.wgsl", shader_dir)?;
    let guard = device.push_error_scope(wgpu::ErrorFilter::Validation);
    let shader = create_shader_module(device, &label, src);

    let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("ui_layout"),
        bind_group_layouts: &[Some(&layouts.ui_bgl)],
        immediate_size: 0,
    });
    let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("ui_pipeline"),
        layout: Some(&layout),
        vertex: wgpu::VertexState {
            module: &shader,
            entry_point: Some("vs_main"),
            buffers: &[Some(UiVertex::LAYOUT)],
            compilation_options: wgpu::PipelineCompilationOptions::default(),
        },
        fragment: Some(wgpu::FragmentState {
            module: &shader,
            entry_point: Some("fs_main"),
            targets: &[Some(wgpu::ColorTargetState {
                format: surface_format,
                blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                write_mask: wgpu::ColorWrites::ALL,
            })],
            compilation_options: wgpu::PipelineCompilationOptions::default(),
        }),
        primitive: wgpu::PrimitiveState {
            topology: wgpu::PrimitiveTopology::TriangleList,
            front_face: wgpu::FrontFace::Ccw,
            cull_mode: None,
            ..Default::default()
        },
        depth_stencil: None,
        multisample: wgpu::MultisampleState::default(),
        multiview_mask: None,
        cache: None,
    });

    if let Some(err) = pollster::block_on(guard.pop()) {
        return Err(format!("ui.wgsl: {err}"));
    }
    Ok(pipeline)
}

pub(crate) struct Pipelines {
    pub shadow_static: wgpu::RenderPipeline,
    pub shadow_prop: wgpu::RenderPipeline,
    pub shadow_skinned: wgpu::RenderPipeline,
    pub scene: wgpu::RenderPipeline,
    pub sky: wgpu::RenderPipeline,
    pub prop: wgpu::RenderPipeline,
    pub skinned: wgpu::RenderPipeline,
    pub vfx_beam: wgpu::RenderPipeline,
    pub vfx_quad_alpha: wgpu::RenderPipeline,
    pub vfx_quad_additive: wgpu::RenderPipeline,
    pub vfx_decal_alpha: wgpu::RenderPipeline,
    pub vfx_decal_additive: wgpu::RenderPipeline,
    pub ascii: wgpu::RenderPipeline,
    pub extract: wgpu::RenderPipeline,
    pub blur_h: wgpu::RenderPipeline,
    pub blur_v: wgpu::RenderPipeline,
    pub composite: wgpu::RenderPipeline,
    pub blit_nearest: wgpu::RenderPipeline,
    pub blit_sharp_nearest: wgpu::RenderPipeline,
    pub ui: wgpu::RenderPipeline,
}

impl Pipelines {
    pub fn build_all(
        device: &wgpu::Device,
        layouts: &Layouts,
        surface_format: wgpu::TextureFormat,
        shader_dir: Option<&Path>,
    ) -> Result<Self, String> {
        let (shadow_static, shadow_prop, shadow_skinned) =
            build_shadow_pipelines(device, layouts, shader_dir)?;
        let scene = build_scene_pipeline(device, layouts, shader_dir)?;
        let sky = build_sky_pipeline(device, layouts, shader_dir)?;
        let prop = build_prop_pipeline(device, layouts, shader_dir)?;
        let skinned = build_skinned_pipeline(device, layouts, shader_dir)?;
        let vfx = build_vfx_pipelines(device, layouts, shader_dir)?;
        let ascii = build_ascii_pipeline(device, layouts, shader_dir)?;
        let bloom = build_bloom_pipelines(device, layouts, surface_format, shader_dir)?;
        let ui = build_ui_pipeline(device, layouts, surface_format, shader_dir)?;

        Ok(Self {
            shadow_static,
            shadow_prop,
            shadow_skinned,
            scene,
            sky,
            prop,
            skinned,
            vfx_beam: vfx.beam,
            vfx_quad_alpha: vfx.quad_alpha,
            vfx_quad_additive: vfx.quad_additive,
            vfx_decal_alpha: vfx.decal_alpha,
            vfx_decal_additive: vfx.decal_additive,
            ascii,
            extract: bloom.extract,
            blur_h: bloom.blur_h,
            blur_v: bloom.blur_v,
            composite: bloom.composite,
            blit_nearest: bloom.blit_nearest,
            blit_sharp_nearest: bloom.blit_sharp_nearest,
            ui,
        })
    }

    pub fn reload(
        &mut self,
        device: &wgpu::Device,
        layouts: &Layouts,
        surface_format: wgpu::TextureFormat,
        shader_dir: Option<&Path>,
    ) -> bool {
        let mut ok = true;
        match build_shadow_pipelines(device, layouts, shader_dir) {
            Ok((st, pr, sk)) => {
                self.shadow_static = st;
                self.shadow_prop = pr;
                self.shadow_skinned = sk;
            }
            Err(e) => {
                eprintln!("{e}");
                ok = false;
            }
        }
        match build_scene_pipeline(device, layouts, shader_dir) {
            Ok(p) => self.scene = p,
            Err(e) => {
                eprintln!("{e}");
                ok = false;
            }
        }
        match build_sky_pipeline(device, layouts, shader_dir) {
            Ok(p) => self.sky = p,
            Err(e) => {
                eprintln!("{e}");
                ok = false;
            }
        }
        match build_prop_pipeline(device, layouts, shader_dir) {
            Ok(p) => self.prop = p,
            Err(e) => {
                eprintln!("{e}");
                ok = false;
            }
        }
        match build_skinned_pipeline(device, layouts, shader_dir) {
            Ok(p) => self.skinned = p,
            Err(e) => {
                eprintln!("{e}");
                ok = false;
            }
        }
        match build_vfx_pipelines(device, layouts, shader_dir) {
            Ok(vfx) => {
                self.vfx_beam = vfx.beam;
                self.vfx_quad_alpha = vfx.quad_alpha;
                self.vfx_quad_additive = vfx.quad_additive;
                self.vfx_decal_alpha = vfx.decal_alpha;
                self.vfx_decal_additive = vfx.decal_additive;
            }
            Err(e) => {
                eprintln!("{e}");
                ok = false;
            }
        }
        match build_ascii_pipeline(device, layouts, shader_dir) {
            Ok(p) => self.ascii = p,
            Err(e) => {
                eprintln!("{e}");
                ok = false;
            }
        }
        match build_bloom_pipelines(device, layouts, surface_format, shader_dir) {
            Ok(bloom) => {
                self.extract = bloom.extract;
                self.blur_h = bloom.blur_h;
                self.blur_v = bloom.blur_v;
                self.composite = bloom.composite;
                self.blit_nearest = bloom.blit_nearest;
                self.blit_sharp_nearest = bloom.blit_sharp_nearest;
            }
            Err(e) => {
                eprintln!("{e}");
                ok = false;
            }
        }
        match build_ui_pipeline(device, layouts, surface_format, shader_dir) {
            Ok(p) => self.ui = p,
            Err(e) => {
                eprintln!("{e}");
                ok = false;
            }
        }
        ok
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn embedded_shaders_and_pipelines_validate() {
        let instance = wgpu::Instance::default();
        let Some(adapter) = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::LowPower,
            compatible_surface: None,
            force_fallback_adapter: false,
            apply_limit_buckets: false,
        }))
        .ok() else {
            eprintln!("Skipping headless shader validation test: no GPU adapter available");
            return;
        };

        let (device, _queue) =
            pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor::default()))
                .expect("Failed to create headless device");
        let layouts = Layouts::new(&device);
        Pipelines::build_all(&device, &layouts, wgpu::TextureFormat::Bgra8UnormSrgb, None)
            .expect("All embedded WGSL shaders and pipelines must validate");
    }
}
