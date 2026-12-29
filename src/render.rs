//! Draws the current state into any colour target: compute splat + quads -> HDR -> glow + tone map.
use crate::{params::*, sim::*, vk::*};
use ash::vk;

const HDR: vk::Format = vk::Format::R16G16B16A16_SFLOAT;
pub const TARGET: vk::Format = vk::Format::B8G8R8A8_UNORM;
const MIN_PX: f32 = 1.0;        // particles with a smaller radius than this are splatted by compute

/// 2D: centre and height as fractions of the world. 3D: orbit around a target.
#[derive(Clone, Copy)]
pub struct Camera { pub x: f32, pub y: f32, pub height: f32, pub t: [f32; 3], pub dist: f32, pub az: f32, pub el: f32 }
impl Default for Camera { fn default() -> Self { Camera { x: 0.5, y: 0.5, height: 1.06, t: [0.5; 3], dist: 2.2, az: 0.6, el: 0.45 } } }

impl Camera {
    /// Orbit basis: right, up, and back (towards the eye).
    pub fn basis(&self) -> [[f32; 3]; 3] {
        let ((sa, ca), (se, ce)) = (self.az.sin_cos(), self.el.sin_cos());
        [[ca, 0.0, -sa], [-sa * se, ce, -ca * se], [sa * ce, se, ca * ce]]
    }
}

pub struct Renderer { hdr: Img, depth: Img, splat: Buf, set: vk::DescriptorSet, w: u32, h: u32, pipes: std::collections::HashMap<(bool, bool, &'static str), vk::Pipeline> }

impl Renderer {
    pub fn new() -> Self { Renderer { hdr: Img::default(), depth: Img::default(), splat: Buf::default(), set: vk::DescriptorSet::null(), w: 0, h: 0, pipes: Default::default() } }

    fn resize(&mut self, c: &Ctx, w: u32, h: u32) -> Result<(), String> {
        if (w, h) == (self.w, self.h) { return Ok(()); }
        unsafe { let _ = c.dev.device_wait_idle(); }
        if self.w > 0 { c.free_image(&mut self.hdr); c.free_image(&mut self.depth); c.free(&mut self.splat); c.free_set(self.set); }
        use vk::ImageUsageFlags as U;
        let mips = (32 - w.min(h).leading_zeros()).clamp(1, 6);
        self.hdr = c.image(w, h, HDR, U::COLOR_ATTACHMENT | U::SAMPLED | U::TRANSFER_SRC | U::TRANSFER_DST, mips)?;
        self.depth = c.image(w, h, vk::Format::D32_SFLOAT, U::DEPTH_STENCIL_ATTACHMENT, 1)?;
        self.splat = c.buffer(w as u64 * h as u64 * 8, Heap::Device)?;
        self.set = c.texture_set(self.hdr.view)?;
        (self.w, self.h) = (w, h);
        Ok(())
    }

    fn pipe(&mut self, c: &mut Ctx, d3: bool, additive: bool, kind: &'static str) -> vk::Pipeline {
        *self.pipes.entry((d3, additive, kind)).or_insert_with(|| {
            let x = if d3 { "_3" } else { "" };
            let depth = d3 && !additive;
            let part = if additive { Blend::Add } else if d3 { Blend::None } else { Blend::Over };
            let o = |format, blend, depth, lines| GfxOpts { format, blend, depth, lines, spec1: depth };
            match kind {
                "splat" => c.graphics("full.vert", &format!("splat.frag{x}"), o(HDR, part, depth, false)),
                "quad" => c.graphics(&format!("quad.vert{x}"), &format!("quad.frag{x}"), o(HDR, part, depth, false)),
                "final" => c.graphics("full.vert", &format!("final.frag{x}"), o(TARGET, Blend::None, false, false)),
                "wall" => c.graphics(&format!("wall.vert{x}"), "color.frag", o(TARGET, Blend::Over, false, false)),
                _ => c.graphics(&format!("wall.vert{x}"), "color.frag", o(TARGET, Blend::Over, false, true)),
            }.expect("graphics pipeline")
        })
    }

    /// Leaves `target` in COLOR_ATTACHMENT_OPTIMAL.
    pub fn draw(&mut self, e: &mut Engine, cam: &Camera, img: vk::Image, view: vk::ImageView, w: u32, h: u32) -> Result<(), String> {
        self.resize(&e.c, w, h)?;
        e.render_begin();
        let cb = e.frames[e.fi].cb;
        let (d3, additive) = (e.sim.p.d3, e.sim.p.additive);
        let depth = d3 && !additive;
        let mut g = e.sim.globals();
        e.set_wall_info(&mut g);
        let colors: Vec<[f32; 4]> = (0..32).map(|i| { let c = e.sim.p.color(i); [c[0], c[1], c[2], 1.0] }).collect();
        let f = &e.frames[e.fi];
        let col_off = (RENDER_SLOT - 2) * SLOT_SIZE;
        f.globals.write(col_off, &colors);
        let p = &e.sim.p;
        let l = g.l;
        g.colors = f.globals.addr + col_off as u64;
        g.splat = self.splat.addr;
        g.res = [w, h];
        g.psize = p.psize;
        g.soft = p.softness;
        g.opacity = p.opacity;
        g.bloom = p.bloom;
        g.shape = p.shape;
        g.blend = additive as u32;
        let bg = BACKGROUNDS[p.background].1;
        g.bg = [bg[0], bg[1], bg[2], 1.0];
        g.min_px = MIN_PX;
        if d3 {
            let vh = 2.0 * (0.5f32 * 0.9).tan();
            let b = cam.basis();
            let t = [cam.t[0] * l[0], cam.t[1] * l[1], cam.t[2] * l[2]];
            let dist = cam.dist * g.u;
            let eye: Vec<f32> = (0..3).map(|i| t[i] + b[2][i] * dist).collect();
            g.eye = [eye[0], eye[1], eye[2]];
            g.px_per_unit = h as f32 / vh;                    // at distance 1; divide by w
            let (near, far) = (dist.min(g.u) * 0.005, (dist + g.u * 6.0) * 1.5);
            let (sx, sy) = (2.0 / vh * h as f32 / w as f32, -2.0 / vh);
            let dot = |a: [f32; 3]| -(a[0] * eye[0] + a[1] * eye[1] + a[2] * eye[2]);
            let (a, bz) = (far / (near - far), near * far / (near - far));
            for i in 0..3 {
                g.vp[i * 4] = b[0][i] * sx; g.vp[i * 4 + 1] = b[1][i] * sy; g.vp[i * 4 + 2] = b[2][i] * a; g.vp[i * 4 + 3] = -b[2][i];
            }
            g.vp[12] = dot(b[0]) * sx; g.vp[13] = dot(b[1]) * sy; g.vp[14] = dot(b[2]) * a + bz; g.vp[15] = -dot(b[2]);
            g.area_mul = std::f32::consts::PI * MIN_PX * MIN_PX;
            // Solid 3D fades into the background with distance: from the target outwards, over about a world height.
            g.world_px[1] = dist * 0.6;
            if !additive { g.area_mul = 1.4 / (dist * 0.5 + g.u * 0.12); }
        } else {
            let vh = cam.height * g.u;
            g.px_per_unit = h as f32 / vh;
            g.scale = [2.0 / vh * h as f32 / w as f32, -2.0 / vh];
            g.cam = [cam.x * l[0], cam.y * l[1]];
            let r = p.psize * g.px_per_unit;
            g.area_mul = std::f32::consts::PI * r * r;
        }
        // Fixed-point scale of the splat buffer, chosen so that dense clumps can't overflow 21 bits per channel.
        let ppu = if d3 { g.px_per_unit / (cam.dist * g.u) } else { g.px_per_unit };
        let per_px = e.sim.n as f32 / (l[0] * l[1] * ppu * ppu).max(1.0);
        g.q = (2097152.0 / (per_px * 600.0 + 800.0)).clamp(2.0, 1024.0);
        let cover = e.sim.n as f32 * std::f32::consts::PI * p.psize * p.psize / (l[0] * l[1]);
        g.exposure = p.exposure * if p.auto_exposure {
            let f = (p.psize * ppu / 1.5).clamp(0.0, 1.0);
            (0.45 / cover.max(1e-6)).powf(1.0 - f) * 1.6f32.powf(f)
        } else { 1.0 };
        // Zoomed far out, each pixel averages many colours to grey: bring some saturation back.
        g.world_px[0] = 1.0 + 1.6 * (1.0 - (p.psize * ppu / 1.5).clamp(0.0, 1.0));
        if !d3 { g.world_px[1] = 1.0 / p.energy_pace(g.u); }
        let zones = p.energy && p.env != Env::Void && !d3;
        g.flags = p.wrap as u32 | (p.isolation as u32) << 3 | (zones as u32) << 4 | (p.seamless(e.wall_n.0) as u32) << 5;
        let links = p.energy && p.food_types > 0 && p.show_food_links && !d3;
        f.globals.write(RENDER_SLOT * SLOT_SIZE, &[g]);
        let ga = f.globals.addr + (RENDER_SLOT * SLOT_SIZE) as u64;
        let bilinear = e.sim.n < 12_000_000;
        let n = e.sim.n;
        let name = if d3 { "splat.comp_3" } else { "splat.comp" };
        let ps = e.pipe(name, &[bilinear as u32, depth as u32], 0);
        let pt = if links { Some(e.pipe("transfers.comp", &[e.sim.lay.s as u32], 0)) } else { None };
        let (gs, gq, gf, gw, gl) = (self.pipe(&mut e.c, d3, additive, "splat"), self.pipe(&mut e.c, d3, additive, "quad"), self.pipe(&mut e.c, d3, additive, "final"),
            self.pipe(&mut e.c, d3, additive, "wall"), self.pipe(&mut e.c, d3, additive, "line"));
        let c = &e.c;
        let d = &c.dev;
        let args = e.sim.b.draw_args.buf;
        use vk::ImageLayout as L;
        unsafe {
            c.barrier(cb);
            d.cmd_update_buffer(cb, args, 0, bytemuck::cast_slice(&[0u32, 1, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0]));
            d.cmd_fill_buffer(cb, self.splat.buf, 0, vk::WHOLE_SIZE, if depth { u32::MAX } else { 0 });
            c.barrier(cb);
            d.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, ps);
            let mut first = 0u64;
            while first < n {
                let k = (n - first).div_ceil(64).min(65535);
                c.push(cb, &Pc { g: ga, a: first as u32, b: n as u32, ..Default::default() });
                d.cmd_dispatch(cb, k as u32, 1, 1);
                first += k * 64;
            }
            c.barrier(cb);
            if let Some(pt) = pt {
                d.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, pt);
                c.push(cb, &Pc { g: ga, a: 200_000, ..Default::default() });
                d.cmd_dispatch(cb, 200_000 / 64, 1, 1);
                c.barrier(cb);
            }
            c.transition(cb, self.hdr.img, L::UNDEFINED, L::COLOR_ATTACHMENT_OPTIMAL, 0, 1, false);
            if self.hdr.mips > 1 { c.transition(cb, self.hdr.img, L::UNDEFINED, L::TRANSFER_DST_OPTIMAL, 1, self.hdr.mips - 1, false); }
            c.transition(cb, self.depth.img, L::UNDEFINED, L::DEPTH_ATTACHMENT_OPTIMAL, 0, 1, true);

            let area = vk::Rect2D { offset: vk::Offset2D::default(), extent: vk::Extent2D { width: w, height: h } };
            let clear = vk::ClearValue::default();
            let ca = [vk::RenderingAttachmentInfo::default().image_view(self.hdr.mip0).image_layout(L::COLOR_ATTACHMENT_OPTIMAL)
                .load_op(vk::AttachmentLoadOp::CLEAR).store_op(vk::AttachmentStoreOp::STORE).clear_value(clear)];
            let da = vk::RenderingAttachmentInfo::default().image_view(self.depth.view).image_layout(L::DEPTH_ATTACHMENT_OPTIMAL).load_op(vk::AttachmentLoadOp::CLEAR)
                .clear_value(vk::ClearValue { depth_stencil: vk::ClearDepthStencilValue { depth: 1.0, stencil: 0 } });
            let mut ri = vk::RenderingInfo::default().render_area(area).layer_count(1).color_attachments(&ca);
            if depth { ri = ri.depth_attachment(&da); }
            d.cmd_begin_rendering(cb, &ri);
            d.cmd_set_viewport(cb, 0, &[vk::Viewport { x: 0.0, y: 0.0, width: w as f32, height: h as f32, min_depth: 0.0, max_depth: 1.0 }]);
            d.cmd_set_scissor(cb, 0, &[area]);
            c.push(cb, &Pc { g: ga, ..Default::default() });
            d.cmd_bind_pipeline(cb, vk::PipelineBindPoint::GRAPHICS, gs);
            d.cmd_draw(cb, 3, 1, 0, 0);
            d.cmd_bind_pipeline(cb, vk::PipelineBindPoint::GRAPHICS, gq);
            d.cmd_draw_indirect(cb, args, 0, 1, 16);
            d.cmd_end_rendering(cb);

            c.transition(cb, self.hdr.img, L::COLOR_ATTACHMENT_OPTIMAL, L::TRANSFER_SRC_OPTIMAL, 0, 1, false);
            for m in 1..self.hdr.mips {
                let sub = |m| vk::ImageSubresourceLayers { aspect_mask: vk::ImageAspectFlags::COLOR, mip_level: m, base_array_layer: 0, layer_count: 1 };
                let ext = |m: u32| [vk::Offset3D::default(), vk::Offset3D { x: (w >> m).max(1) as i32, y: (h >> m).max(1) as i32, z: 1 }];
                if e.sim.p.bloom > 0.0 {
                    d.cmd_blit_image(cb, self.hdr.img, L::TRANSFER_SRC_OPTIMAL, self.hdr.img, L::TRANSFER_DST_OPTIMAL,
                        &[vk::ImageBlit { src_subresource: sub(m - 1), src_offsets: ext(m - 1), dst_subresource: sub(m), dst_offsets: ext(m) }], vk::Filter::LINEAR);
                }
                c.transition(cb, self.hdr.img, L::TRANSFER_DST_OPTIMAL, L::TRANSFER_SRC_OPTIMAL, m, 1, false);
            }
            c.transition(cb, self.hdr.img, L::TRANSFER_SRC_OPTIMAL, L::SHADER_READ_ONLY_OPTIMAL, 0, self.hdr.mips, false);
            c.transition(cb, img, L::UNDEFINED, L::COLOR_ATTACHMENT_OPTIMAL, 0, 1, false);

            let ca = [vk::RenderingAttachmentInfo::default().image_view(view).image_layout(L::COLOR_ATTACHMENT_OPTIMAL)
                .load_op(vk::AttachmentLoadOp::DONT_CARE).store_op(vk::AttachmentStoreOp::STORE)];
            d.cmd_begin_rendering(cb, &vk::RenderingInfo::default().render_area(area).layer_count(1).color_attachments(&ca));
            d.cmd_bind_descriptor_sets(cb, vk::PipelineBindPoint::GRAPHICS, c.layout, 0, &[self.set], &[]);
            d.cmd_bind_pipeline(cb, vk::PipelineBindPoint::GRAPHICS, gf);
            d.cmd_draw(cb, 3, 1, 0, 0);
            if g.wall_count > 0 && !d3 {
                d.cmd_bind_pipeline(cb, vk::PipelineBindPoint::GRAPHICS, gw);
                d.cmd_draw(cb, 96, g.wall_count, 0, 0);
            }
            d.cmd_bind_pipeline(cb, vk::PipelineBindPoint::GRAPHICS, gl);
            c.push(cb, &Pc { g: ga, c: 1, ..Default::default() });
            d.cmd_draw(cb, if d3 { 24 } else { 16 }, 1, 0, 0);
            if links {
                c.push(cb, &Pc { g: ga, c: 2, ..Default::default() });
                d.cmd_draw_indirect(cb, args, 32, 1, 16);
            }
            d.cmd_end_rendering(cb);
        }
        Ok(())
    }
}

/// Renders one still image to a PNG at any size.
pub fn screenshot(e: &mut Engine, r: &mut Renderer, cam: &Camera, w: u32, h: u32, path: &std::path::Path) -> Result<(), String> {
    use vk::ImageUsageFlags as U;
    let mut img = e.c.image(w, h, TARGET, U::COLOR_ATTACHMENT | U::TRANSFER_SRC, 1)?;
    let mut rb = e.c.buffer(w as u64 * h as u64 * 4, Heap::Readback)?;
    let cb = e.begin_frame()?;
    r.draw(e, cam, img.img, img.view, w, h)?;
    e.c.transition(cb, img.img, vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL, vk::ImageLayout::TRANSFER_SRC_OPTIMAL, 0, 1, false);
    unsafe {
        e.c.dev.cmd_copy_image_to_buffer(cb, img.img, vk::ImageLayout::TRANSFER_SRC_OPTIMAL, rb.buf, &[vk::BufferImageCopy {
            image_subresource: vk::ImageSubresourceLayers { aspect_mask: vk::ImageAspectFlags::COLOR, mip_level: 0, base_array_layer: 0, layer_count: 1 },
            image_extent: vk::Extent3D { width: w, height: h, depth: 1 }, ..Default::default() }]);
    }
    e.end_frame(None, None)?;
    e.wait_idle();
    let mut px: Vec<u8> = rb.read(0, (w * h * 4) as usize);
    for p in px.chunks_exact_mut(4) { p.swap(0, 2); p[3] = 255; }
    e.c.free(&mut rb);
    e.c.free_image(&mut img);
    image::RgbaImage::from_raw(w, h, px).unwrap().save(path).map_err(|x| x.to_string())
}
