//! Draws egui's output with Vulkan.
use crate::vk::*;
use ash::vk;
use std::collections::HashMap;

pub struct Gui { pipe: vk::Pipeline, tex: HashMap<egui::TextureId, (Img, vk::DescriptorSet)>, bufs: [(Buf, Buf); 2] }

impl Gui {
    pub fn new(c: &mut Ctx, format: vk::Format) -> Result<Gui, String> {
        let pipe = c.graphics("ui.vert", "ui.frag", GfxOpts { format, blend: Blend::Over, depth: false, lines: false, spec1: false })?;
        Ok(Gui { pipe, tex: HashMap::new(), bufs: Default::default() })
    }

    /// Uploads new or changed textures (rare: mostly at startup and when new glyphs appear).
    pub fn textures(&mut self, c: &Ctx, pool: vk::CommandPool, d: &egui::TexturesDelta) -> Result<(), String> {
        if d.is_empty() { return Ok(()); }
        unsafe { let _ = c.dev.device_wait_idle(); }
        for (id, deltas) in &d.set { for delta in deltas {
            let egui::ImageData::Color(im) = &delta.image;
            let [w, h] = im.resolution();
            if w == 0 || h == 0 { continue; }
            let fresh = delta.pos.is_none();
            if fresh {
                if let Some((mut i, s)) = self.tex.remove(id) { c.free_image(&mut i); c.free_set(s); }
                let i = c.image(w as u32, h as u32, vk::Format::R8G8B8A8_UNORM, vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_DST, 1)?;
                let s = c.texture_set(i.view)?;
                self.tex.insert(*id, (i, s));
            }
            let Some((img, _)) = self.tex.get(id) else { continue };
            let px: Vec<[u8; 4]> = im.pixels().iter().map(|p| p.to_array()).collect();
            let mut st = c.buffer(px.len() as u64 * 4, Heap::Upload)?;
            st.write(0, &px);
            let [x, y] = delta.pos.unwrap_or([0, 0]);
            use vk::ImageLayout as L;
            c.once(pool, |cb| unsafe {
                c.transition(cb, img.img, if fresh { L::UNDEFINED } else { L::SHADER_READ_ONLY_OPTIMAL }, L::TRANSFER_DST_OPTIMAL, 0, 1, false);
                c.dev.cmd_copy_buffer_to_image(cb, st.buf, img.img, L::TRANSFER_DST_OPTIMAL, &[vk::BufferImageCopy {
                    image_subresource: vk::ImageSubresourceLayers { aspect_mask: vk::ImageAspectFlags::COLOR, mip_level: 0, base_array_layer: 0, layer_count: 1 },
                    image_offset: vk::Offset3D { x: x as i32, y: y as i32, z: 0 }, image_extent: vk::Extent3D { width: w as u32, height: h as u32, depth: 1 }, ..Default::default() }]);
                c.transition(cb, img.img, L::TRANSFER_DST_OPTIMAL, L::SHADER_READ_ONLY_OPTIMAL, 0, 1, false);
            })?;
            c.free(&mut st);
        } }
        for id in &d.free { if let Some((mut i, s)) = self.tex.remove(id) { c.free_image(&mut i); c.free_set(s); } }
        Ok(())
    }

    pub fn draw(&mut self, c: &Ctx, cb: vk::CommandBuffer, fi: usize, view: vk::ImageView, w: u32, h: u32, ppp: f32, prims: &[egui::ClippedPrimitive]) -> Result<(), String> {
        let meshes: Vec<_> = prims.iter().filter_map(|p| match &p.primitive { egui::epaint::Primitive::Mesh(m) => Some((p.clip_rect, m)), _ => None }).collect();
        let (nv, ni): (usize, usize) = meshes.iter().fold((0, 0), |a, m| (a.0 + m.1.vertices.len(), a.1 + m.1.indices.len()));
        let (vb, ib) = &mut self.bufs[fi];
        if (vb.size as usize) < nv * 20 || vb.size == 0 { c.free(vb); *vb = c.buffer((nv * 30).max(1 << 16) as u64, Heap::Upload)?; }
        if (ib.size as usize) < ni * 4 || ib.size == 0 { c.free(ib); *ib = c.buffer((ni * 6).max(1 << 16) as u64, Heap::Upload)?; }
        #[repr(C)]
        #[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
        struct V { p: [f32; 2], uv: [f32; 2], c: [u8; 4] }
        let area = vk::Rect2D { offset: vk::Offset2D::default(), extent: vk::Extent2D { width: w, height: h } };
        unsafe {
            c.barrier(cb);
            let ca = [vk::RenderingAttachmentInfo::default().image_view(view).image_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL).load_op(vk::AttachmentLoadOp::LOAD).store_op(vk::AttachmentStoreOp::STORE)];
            c.dev.cmd_begin_rendering(cb, &vk::RenderingInfo::default().render_area(area).layer_count(1).color_attachments(&ca));
            c.dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::GRAPHICS, self.pipe);
            c.dev.cmd_set_viewport(cb, 0, &[vk::Viewport { x: 0.0, y: 0.0, width: w as f32, height: h as f32, min_depth: 0.0, max_depth: 1.0 }]);
            c.dev.cmd_bind_index_buffer(cb, ib.buf, 0, vk::IndexType::UINT32);
            #[repr(C)]
            #[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
            struct P { vb: u64, size: [f32; 2] }
            c.dev.cmd_push_constants(cb, c.layout, vk::ShaderStageFlags::ALL, 0, bytemuck::bytes_of(&P { vb: vb.addr, size: [w as f32 / ppp, h as f32 / ppp] }));
            let (mut vo, mut io) = (0usize, 0usize);
            for (clip, m) in meshes {
                let vs: Vec<V> = m.vertices.iter().map(|v| V { p: [v.pos.x, v.pos.y], uv: [v.uv.x, v.uv.y], c: v.color.to_array() }).collect();
                vb.write(vo * 20, &vs);
                ib.write(io * 4, &m.indices);
                if let Some((_, set)) = self.tex.get(&m.texture_id) {
                    let s = |v: f32, hi: u32| ((v * ppp).round().max(0.0) as u32).min(hi);
                    let (x0, y0, x1, y1) = (s(clip.min.x, w), s(clip.min.y, h), s(clip.max.x, w), s(clip.max.y, h));
                    if x1 > x0 && y1 > y0 {
                        c.dev.cmd_set_scissor(cb, 0, &[vk::Rect2D { offset: vk::Offset2D { x: x0 as i32, y: y0 as i32 }, extent: vk::Extent2D { width: x1 - x0, height: y1 - y0 } }]);
                        c.dev.cmd_bind_descriptor_sets(cb, vk::PipelineBindPoint::GRAPHICS, c.layout, 0, &[*set], &[]);
                        c.dev.cmd_draw_indexed(cb, m.indices.len() as u32, 1, io as u32, vo as i32, 0);
                    }
                }
                vo += m.vertices.len(); io += m.indices.len();
            }
            c.dev.cmd_end_rendering(cb);
        }
        Ok(())
    }
}
