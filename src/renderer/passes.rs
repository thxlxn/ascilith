use super::config::UpscaleFilter;
use super::pipelines::Pipelines;
use super::targets::{FrameTargets, ShadowResources};
use crate::mesh::StaticMeshDraw;
use crate::prop::PropDraw;
use crate::skinned::{SkinnedBatch, SkinnedModel};
use crate::ui::UiRenderer;
use glam::Vec3;

#[derive(Copy, Clone)]
pub(crate) struct PropBatchSlice {
    pub draw_idx: usize,
    pub lod_idx: usize,
    pub inst_start: u32,
    pub inst_end: u32,
}

#[derive(Copy, Clone)]
pub(crate) struct SkinnedGroupSlice {
    pub batch_idx: usize,
    pub mask: u64,
    pub inst_start: u32,
    pub inst_end: u32,
}

pub(crate) struct ShadowPassInputs<'a> {
    pub shadow: &'a ShadowResources,
    pub pipelines: &'a Pipelines,
    pub dir_shadow_active: bool,
    pub active_point_shadows: usize,
    pub active_spot_shadows: usize,
    pub static_draws: &'a [StaticMeshDraw<'a>],
    pub static_shadow_indices: &'a [usize],
    pub prop_draws: &'a [PropDraw<'a>],
    pub prop_instance_buffer: &'a wgpu::Buffer,
    pub prop_shadow_batches: &'a [PropBatchSlice],
    pub skinned_batches: &'a [SkinnedBatch<'a>],
    pub skinned_instance_bg: &'a wgpu::BindGroup,
    pub skinned_shadow_groups: &'a [SkinnedGroupSlice],
}

#[derive(Copy, Clone, Default)]
pub(crate) struct VfxPassRanges {
    pub decal_alpha: (u32, u32),
    pub decal_additive: (u32, u32),
    pub billboard_alpha: (u32, u32),
    pub billboard_additive: (u32, u32),
    pub beam_count: u32,
}

impl VfxPassRanges {
    pub fn has_quads(&self) -> bool {
        self.decal_alpha.0 < self.decal_alpha.1
            || self.decal_additive.0 < self.decal_additive.1
            || self.billboard_alpha.0 < self.billboard_alpha.1
            || self.billboard_additive.0 < self.billboard_additive.1
    }

    pub fn has_any(&self) -> bool {
        self.has_quads() || self.beam_count > 0
    }
}

pub(crate) struct ScenePassInputs<'a> {
    pub targets: &'a FrameTargets,
    pub pipelines: &'a Pipelines,
    pub scene_bind_group: &'a wgpu::BindGroup,
    pub clear_color: Vec3,
    pub draw_sky: bool,
    pub static_draws: &'a [StaticMeshDraw<'a>],
    pub static_draw_buffer: &'a wgpu::Buffer,
    pub static_scene_indices: &'a [(usize, u32)],
    pub prop_draws: &'a [PropDraw<'a>],
    pub prop_instance_buffer: &'a wgpu::Buffer,
    pub prop_scene_batches: &'a [PropBatchSlice],
    pub skinned_batches: &'a [SkinnedBatch<'a>],
    pub skinned_instance_bg: &'a wgpu::BindGroup,
    pub skinned_scene_groups: &'a [SkinnedGroupSlice],
}

pub(crate) struct VfxPassInputs<'a> {
    pub targets: &'a FrameTargets,
    pub pipelines: &'a Pipelines,
    pub vfx_bind_group: &'a wgpu::BindGroup,
    pub vfx_beam_buffer: &'a wgpu::Buffer,
    pub vfx_quad_buffer: &'a wgpu::Buffer,
    pub vfx_ranges: VfxPassRanges,
}

fn draw_skinned_groups<'a>(
    pass: &mut wgpu::RenderPass<'a>,
    batches: &'a [SkinnedBatch<'a>],
    groups: &'a [SkinnedGroupSlice],
    bind_materials: bool,
) -> u32 {
    let mut draws = 0u32;
    for g in groups {
        let model = batches[g.batch_idx].model;
        pass.set_vertex_buffer(0, model.vertex_buffer.slice(..));
        pass.set_index_buffer(model.index_buffer.slice(..), wgpu::IndexFormat::Uint32);
        for (sub_idx, sub) in model.submeshes.iter().enumerate() {
            if (g.mask & SkinnedModel::submesh_bit(sub_idx as u32)) == 0 {
                continue;
            }
            for prim in &model.primitives[sub.primitives.clone()] {
                if bind_materials {
                    pass.set_bind_group(2, &model.materials[prim.material_index].bind_group, &[]);
                }
                pass.draw_indexed(
                    prim.index_start..prim.index_start + prim.index_count,
                    0,
                    g.inst_start..g.inst_end,
                );
                draws += 1;
            }
        }
    }
    draws
}

fn run_fullscreen_pass(
    encoder: &mut wgpu::CommandEncoder,
    label: &str,
    target: &wgpu::TextureView,
    pipeline: &wgpu::RenderPipeline,
    bind_group: &wgpu::BindGroup,
) {
    let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
        label: Some(label),
        color_attachments: &[Some(wgpu::RenderPassColorAttachment {
            view: target,
            depth_slice: None,
            resolve_target: None,
            ops: wgpu::Operations {
                load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                store: wgpu::StoreOp::Store,
            },
        })],
        depth_stencil_attachment: None,
        timestamp_writes: None,
        occlusion_query_set: None,
        multiview_mask: None,
    });
    pass.set_pipeline(pipeline);
    pass.set_bind_group(0, bind_group, &[]);
    pass.draw(0..3, 0..1);
}

fn record_shadow_geometry<'a>(
    pass: &mut wgpu::RenderPass<'a>,
    view_bg: &'a wgpu::BindGroup,
    inputs: &'a ShadowPassInputs<'a>,
) -> u32 {
    let mut draws = 0u32;
    if !inputs.static_shadow_indices.is_empty() {
        pass.set_pipeline(&inputs.pipelines.shadow_static);
        pass.set_bind_group(0, view_bg, &[]);
        for &draw_idx in inputs.static_shadow_indices {
            let mesh = inputs.static_draws[draw_idx].mesh;
            pass.set_vertex_buffer(0, mesh.vertex_buffer.slice(..));
            pass.set_index_buffer(mesh.index_buffer.slice(..), wgpu::IndexFormat::Uint32);
            pass.draw_indexed(0..mesh.num_indices, 0, 0..1);
            draws += 1;
        }
    }

    if !inputs.prop_shadow_batches.is_empty() {
        pass.set_pipeline(&inputs.pipelines.shadow_prop);
        pass.set_bind_group(0, view_bg, &[]);
        pass.set_vertex_buffer(1, inputs.prop_instance_buffer.slice(..));
        for batch in inputs.prop_shadow_batches {
            let lod = &inputs.prop_draws[batch.draw_idx].model.lods[batch.lod_idx];
            pass.set_vertex_buffer(0, lod.vertex_buffer.slice(..));
            pass.set_index_buffer(lod.index_buffer.slice(..), wgpu::IndexFormat::Uint32);
            pass.draw_indexed(0..lod.total_indices, 0, batch.inst_start..batch.inst_end);
            draws += 1;
        }
    }

    if !inputs.skinned_shadow_groups.is_empty() {
        pass.set_pipeline(&inputs.pipelines.shadow_skinned);
        pass.set_bind_group(0, view_bg, &[]);
        pass.set_bind_group(1, inputs.skinned_instance_bg, &[]);
        draws += draw_skinned_groups(pass, inputs.skinned_batches, inputs.skinned_shadow_groups, false);
    }
    draws
}

pub(crate) fn run_shadow_pass(
    encoder: &mut wgpu::CommandEncoder,
    inputs: &ShadowPassInputs<'_>,
) -> u32 {
    let mut draws = 0u32;

    if inputs.dir_shadow_active {
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("shadow_dir_pass"),
            color_attachments: &[],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: &inputs.shadow.dir_view,
                depth_ops: Some(wgpu::Operations {
                    load: wgpu::LoadOp::Clear(1.0),
                    store: wgpu::StoreOp::Store,
                }),
                stencil_ops: None,
            }),
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        draws += record_shadow_geometry(&mut pass, &inputs.shadow.dir_bg, inputs);
    }

    let point_layers = inputs.active_point_shadows * 6;
    for layer in 0..point_layers {
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("shadow_point_pass"),
            color_attachments: &[],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: &inputs.shadow.point_face_views[layer],
                depth_ops: Some(wgpu::Operations {
                    load: wgpu::LoadOp::Clear(1.0),
                    store: wgpu::StoreOp::Store,
                }),
                stencil_ops: None,
            }),
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        draws += record_shadow_geometry(&mut pass, &inputs.shadow.point_face_bgs[layer], inputs);
    }

    for slot in 0..inputs.active_spot_shadows {
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("shadow_spot_pass"),
            color_attachments: &[],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: &inputs.shadow.spot_layer_views[slot],
                depth_ops: Some(wgpu::Operations {
                    load: wgpu::LoadOp::Clear(1.0),
                    store: wgpu::StoreOp::Store,
                }),
                stencil_ops: None,
            }),
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        draws += record_shadow_geometry(&mut pass, &inputs.shadow.spot_bgs[slot], inputs);
    }
    draws
}

pub(crate) fn run_scene_pass(
    encoder: &mut wgpu::CommandEncoder,
    inputs: &ScenePassInputs<'_>,
) -> u32 {
    let mut draws = 0u32;
    let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
        label: Some("scene_pass"),
        color_attachments: &[
            Some(wgpu::RenderPassColorAttachment {
                view: &inputs.targets.scene_color_view,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color {
                        r: inputs.clear_color.x as f64,
                        g: inputs.clear_color.y as f64,
                        b: inputs.clear_color.z as f64,
                        a: 1.0,
                    }),
                    store: wgpu::StoreOp::Store,
                },
            }),
            Some(wgpu::RenderPassColorAttachment {
                view: &inputs.targets.scene_normal_view,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color {
                        r: 0.5,
                        g: 0.5,
                        b: 1.0,
                        a: 0.0,
                    }),
                    store: wgpu::StoreOp::Store,
                },
            }),
        ],
        depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
            view: &inputs.targets.depth_view,
            depth_ops: Some(wgpu::Operations {
                load: wgpu::LoadOp::Clear(1.0),
                store: wgpu::StoreOp::Store,
            }),
            stencil_ops: None,
        }),
        timestamp_writes: None,
        occlusion_query_set: None,
        multiview_mask: None,
    });

    if !inputs.static_scene_indices.is_empty() {
        pass.set_pipeline(&inputs.pipelines.scene);
        pass.set_bind_group(0, inputs.scene_bind_group, &[]);
        pass.set_vertex_buffer(1, inputs.static_draw_buffer.slice(..));
        for &(draw_idx, inst_slot) in inputs.static_scene_indices {
            let mesh = inputs.static_draws[draw_idx].mesh;
            pass.set_vertex_buffer(0, mesh.vertex_buffer.slice(..));
            pass.set_index_buffer(mesh.index_buffer.slice(..), wgpu::IndexFormat::Uint32);
            pass.draw_indexed(0..mesh.num_indices, 0, inst_slot..inst_slot + 1);
            draws += 1;
        }
    }

    if !inputs.prop_scene_batches.is_empty() {
        pass.set_pipeline(&inputs.pipelines.prop);
        pass.set_bind_group(0, inputs.scene_bind_group, &[]);
        pass.set_vertex_buffer(1, inputs.prop_instance_buffer.slice(..));
        for batch in inputs.prop_scene_batches {
            let lod = &inputs.prop_draws[batch.draw_idx].model.lods[batch.lod_idx];
            pass.set_vertex_buffer(0, lod.vertex_buffer.slice(..));
            pass.set_index_buffer(lod.index_buffer.slice(..), wgpu::IndexFormat::Uint32);
            for sub in &lod.submeshes {
                pass.set_bind_group(1, &lod.materials[sub.material_index].bind_group, &[]);
                pass.draw_indexed(
                    sub.index_start..sub.index_start + sub.index_count,
                    0,
                    batch.inst_start..batch.inst_end,
                );
                draws += 1;
            }
        }
    }

    if !inputs.skinned_scene_groups.is_empty() {
        pass.set_pipeline(&inputs.pipelines.skinned);
        pass.set_bind_group(0, inputs.scene_bind_group, &[]);
        pass.set_bind_group(1, inputs.skinned_instance_bg, &[]);
        draws += draw_skinned_groups(
            &mut pass,
            inputs.skinned_batches,
            inputs.skinned_scene_groups,
            true,
        );
    }

    // Zero-overdraw procedural overcast sky/horizon gradient rendered only onto background pixels (depth == 1.0)
    if inputs.draw_sky {
        pass.set_pipeline(&inputs.pipelines.sky);
        pass.set_bind_group(0, inputs.scene_bind_group, &[]);
        pass.draw(0..3, 0..1);
        draws += 1;
    }

    draws
}

pub(crate) fn run_vfx_pass(
    encoder: &mut wgpu::CommandEncoder,
    inputs: &VfxPassInputs<'_>,
) -> u32 {
    let vr = inputs.vfx_ranges;
    if !vr.has_any() {
        return 0;
    }

    let mut draws = 0u32;
    let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
        label: Some("vfx_pass"),
        color_attachments: &[Some(wgpu::RenderPassColorAttachment {
            view: &inputs.targets.scene_color_view,
            depth_slice: None,
            resolve_target: None,
            ops: wgpu::Operations {
                load: wgpu::LoadOp::Load,
                store: wgpu::StoreOp::Store,
            },
        })],
        depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
            view: &inputs.targets.depth_view,
            depth_ops: Some(wgpu::Operations {
                load: wgpu::LoadOp::Load,
                store: wgpu::StoreOp::Store,
            }),
            stencil_ops: None,
        }),
        timestamp_writes: None,
        occlusion_query_set: None,
        multiview_mask: None,
    });

    // Pre-ASCII HDR VFX & decals rendered into scene_color against scene depth
    if vr.has_quads() {
        pass.set_bind_group(0, inputs.vfx_bind_group, &[]);
        pass.set_vertex_buffer(0, inputs.vfx_quad_buffer.slice(..));
        let quad_passes: [(&wgpu::RenderPipeline, (u32, u32)); 4] = [
            (&inputs.pipelines.vfx_decal_alpha, vr.decal_alpha),
            (&inputs.pipelines.vfx_decal_additive, vr.decal_additive),
            (&inputs.pipelines.vfx_quad_alpha, vr.billboard_alpha),
            (&inputs.pipelines.vfx_quad_additive, vr.billboard_additive),
        ];
        for (pipeline, (start, end)) in quad_passes {
            if start < end {
                pass.set_pipeline(pipeline);
                pass.draw(0..6, start..end);
                draws += 1;
            }
        }
    }
    if vr.beam_count > 0 {
        pass.set_pipeline(&inputs.pipelines.vfx_beam);
        pass.set_bind_group(0, inputs.vfx_bind_group, &[]);
        pass.set_vertex_buffer(0, inputs.vfx_beam_buffer.slice(..));
        pass.draw(0..6, 0..vr.beam_count);
        draws += 1;
    }

    draws
}

pub(crate) fn run_post_passes(
    encoder: &mut wgpu::CommandEncoder,
    targets: &FrameTargets,
    pipelines: &Pipelines,
    frame_view: &wgpu::TextureView,
    run_ascii: bool,
    upscale_filter: Option<UpscaleFilter>,
) -> u32 {
    let mut draws = 0u32;

    if run_ascii {
        // Optional visor/camera effect: Geometry-Aware ASCII -> HDR buffer
        run_fullscreen_pass(
            encoder,
            "ascii_pass",
            &targets.ascii_view,
            &pipelines.ascii,
            targets.ascii_bg(),
        );
        draws += 1;
    }

    // HDR Bloom extract (half-res 4-tap downsample) + 3x separable Gaussian blur
    let extract_bg = if run_ascii {
        &targets.extract_ascii_bg
    } else {
        &targets.extract_scene_bg
    };
    run_fullscreen_pass(
        encoder,
        "bloom_extract",
        &targets.bloom_a_view,
        &pipelines.extract,
        extract_bg,
    );
    draws += 1;

    for _ in 0..3 {
        run_fullscreen_pass(
            encoder,
            "bloom_blur_h",
            &targets.bloom_b_view,
            &pipelines.blur_h,
            &targets.blur_h_bg,
        );
        run_fullscreen_pass(
            encoder,
            "bloom_blur_v",
            &targets.bloom_a_view,
            &pipelines.blur_v,
            &targets.blur_v_bg,
        );
        draws += 2;
    }

    // Composite + ACES filmic tonemap + color grading + subtle grit:
    // - At native scale (upscale_filter == None): render straight to swapchain.
    // - At fixed/scaled internal 3D resolution: render at internal size, then upscale cleanly.
    let composite_bg = if run_ascii {
        &targets.composite_ascii_bg
    } else {
        &targets.composite_scene_bg
    };
    if let Some(filter) = upscale_filter {
        run_fullscreen_pass(
            encoder,
            "composite_pass_scaled",
            &targets.post_output_view,
            &pipelines.composite,
            composite_bg,
        );
        draws += 1;
        match filter {
            UpscaleFilter::SharpNearest => {
                run_fullscreen_pass(
                    encoder,
                    "blit_sharp_nearest_pass",
                    frame_view,
                    &pipelines.blit_sharp_nearest,
                    &targets.blit_linear_bg,
                );
            }
            UpscaleFilter::Nearest => {
                run_fullscreen_pass(
                    encoder,
                    "blit_nearest_pass",
                    frame_view,
                    &pipelines.blit_nearest,
                    &targets.blit_nearest_bg,
                );
            }
        }
        draws += 1;
    } else {
        run_fullscreen_pass(
            encoder,
            "composite_pass",
            frame_view,
            &pipelines.composite,
            composite_bg,
        );
        draws += 1;
    }

    draws
}

pub(crate) fn run_ui_pass(
    encoder: &mut wgpu::CommandEncoder,
    frame_view: &wgpu::TextureView,
    surface_size: (u32, u32),
    pipeline: &wgpu::RenderPipeline,
    ui_renderer: &UiRenderer,
) -> u32 {
    let batches = ui_renderer.batches();
    if batches.is_empty() {
        return 0;
    }

    let sw = surface_size.0.max(1);
    let sh = surface_size.1.max(1);
    let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
        label: Some("ui_overlay_pass"),
        color_attachments: &[Some(wgpu::RenderPassColorAttachment {
            view: frame_view,
            depth_slice: None,
            resolve_target: None,
            ops: wgpu::Operations {
                load: wgpu::LoadOp::Load,
                store: wgpu::StoreOp::Store,
            },
        })],
        depth_stencil_attachment: None,
        timestamp_writes: None,
        occlusion_query_set: None,
        multiview_mask: None,
    });
    pass.set_pipeline(pipeline);
    pass.set_vertex_buffer(0, ui_renderer.vertex_buffer().slice(..));
    pass.set_index_buffer(ui_renderer.index_buffer().slice(..), wgpu::IndexFormat::Uint32);

    let mut draws = 0u32;
    for batch in batches {
        let Some(bg) = ui_renderer.bind_group(batch.texture_id) else {
            continue;
        };
        let (sx, sy, sc_w, sc_h) = match batch.clip {
            Some(clip) => {
                let x0 = clip.min.x.floor().clamp(0.0, sw as f32) as u32;
                let y0 = clip.min.y.floor().clamp(0.0, sh as f32) as u32;
                let x1 = clip.max.x.ceil().clamp(0.0, sw as f32) as u32;
                let y1 = clip.max.y.ceil().clamp(0.0, sh as f32) as u32;
                if x1 <= x0 || y1 <= y0 {
                    continue;
                }
                (x0, y0, x1 - x0, y1 - y0)
            }
            None => (0, 0, sw, sh),
        };
        pass.set_scissor_rect(sx, sy, sc_w, sc_h);
        pass.set_bind_group(0, bg, &[]);
        pass.draw_indexed(
            batch.index_start..batch.index_start + batch.index_count,
            0,
            0..1,
        );
        draws += 1;
    }
    draws
}
