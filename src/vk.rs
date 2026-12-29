//! Thin Vulkan 1.3 layer: device, buffers addressed by pointer, pipelines, barriers.
use ash::{khr, vk};
use std::{collections::HashMap, ffi::CStr};

include!(concat!(env!("OUT_DIR"), "/spirv.rs"));

pub const PC_SIZE: u32 = 48;

pub struct Ctx {
    pub entry: ash::Entry,
    pub inst: ash::Instance,
    pub phys: vk::PhysicalDevice,
    pub dev: ash::Device,
    pub queue: vk::Queue,
    pub qf: u32,
    pub mem: vk::PhysicalDeviceMemoryProperties,
    pub name: String,
    pub ts_period: f64,
    pub max_buffer: u64,
    pub latest_ready: bool,
    pub layout: vk::PipelineLayout,
    pub set_layout: vk::DescriptorSetLayout,
    pub sampler: vk::Sampler,
    pub desc_pool: vk::DescriptorPool,
    modules: HashMap<String, vk::ShaderModule>,
}

pub struct Buf {
    pub buf: vk::Buffer,
    pub mem: vk::DeviceMemory,
    pub addr: u64,
    pub size: u64,
    pub ptr: *mut u8,
}
impl Default for Buf {
    fn default() -> Self {
        Buf { buf: vk::Buffer::null(), mem: vk::DeviceMemory::null(), addr: 0, size: 0, ptr: std::ptr::null_mut() }
    }
}
impl Buf {
    pub fn write<T: bytemuck::Pod>(&self, byte_off: usize, d: &[T]) {
        let b: &[u8] = bytemuck::cast_slice(d);
        assert!(!self.ptr.is_null() && byte_off + b.len() <= self.size as usize);
        unsafe { std::ptr::copy_nonoverlapping(b.as_ptr(), self.ptr.add(byte_off), b.len()) }
    }
    pub fn read<T: bytemuck::Pod>(&self, byte_off: usize, n: usize) -> Vec<T> {
        assert!(!self.ptr.is_null() && byte_off + n * std::mem::size_of::<T>() <= self.size as usize);
        let mut v = vec![T::zeroed(); n];
        unsafe { std::ptr::copy_nonoverlapping(self.ptr.add(byte_off), v.as_mut_ptr() as *mut u8, n * std::mem::size_of::<T>()) };
        v
    }
}

#[derive(Default)]
pub struct Img {
    pub img: vk::Image,
    pub mem: vk::DeviceMemory,
    pub view: vk::ImageView,
    pub mip0: vk::ImageView,
    pub mips: u32,
    pub w: u32,
    pub h: u32,
}

#[derive(Clone, Copy, PartialEq)]
pub enum Heap { Device, Upload, Readback }

type R<T> = Result<T, String>;
fn e<T: std::fmt::Debug>(what: &'static str) -> impl Fn(T) -> String { move |x| format!("{what}: {x:?}") }

// Not in ash 0.38: vblank-synced present that always shows the newest finished frame.
pub const LATEST_READY: vk::PresentModeKHR = vk::PresentModeKHR::from_raw(1000361000);
#[repr(C)]
struct LatestReadyFeat { s_type: vk::StructureType, p_next: *mut std::ffi::c_void, on: vk::Bool32 }

impl Ctx {
    pub fn new(display: Option<raw_window_handle::RawDisplayHandle>) -> R<Ctx> {
        unsafe {
            let entry = ash::Entry::load().map_err(e("Vulkan loader"))?;
            let app = vk::ApplicationInfo::default().api_version(vk::API_VERSION_1_3).application_name(c"Particle Life");
            let mut exts = vec![];
            if let Some(_) = display { exts.push(khr::surface::NAME.as_ptr()); exts.push(khr::win32_surface::NAME.as_ptr()); }
            let mut layers = vec![];
            if std::env::var("PL_VALIDATE").is_ok() { layers.push(c"VK_LAYER_KHRONOS_validation".as_ptr()); }
            let inst = entry.create_instance(&vk::InstanceCreateInfo::default().application_info(&app)
                .enabled_extension_names(&exts).enabled_layer_names(&layers), None).map_err(e("instance"))?;
            // Prefer the discrete GPU with the most memory.
            let phys = inst.enumerate_physical_devices().map_err(e("devices"))?.into_iter().max_by_key(|&p| {
                let pr = inst.get_physical_device_properties(p);
                let m = inst.get_physical_device_memory_properties(p);
                let vram: u64 = m.memory_heaps_as_slice().iter().filter(|h| h.flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL)).map(|h| h.size).sum();
                (pr.device_type == vk::PhysicalDeviceType::DISCRETE_GPU, vram)
            }).ok_or("no Vulkan GPU")?;
            let props = inst.get_physical_device_properties(phys);
            let mem = inst.get_physical_device_memory_properties(phys);
            let mut m4 = vk::PhysicalDeviceMaintenance4Properties::default();
            let mut p2 = vk::PhysicalDeviceProperties2::default().push_next(&mut m4);
            inst.get_physical_device_properties2(phys, &mut p2);
            let qf = inst.get_physical_device_queue_family_properties(phys).iter()
                .position(|q| q.queue_flags.contains(vk::QueueFlags::GRAPHICS | vk::QueueFlags::COMPUTE)).ok_or("no queue")? as u32;
            let have: Vec<String> = inst.enumerate_device_extension_properties(phys).unwrap_or_default().iter()
                .map(|x| CStr::from_ptr(x.extension_name.as_ptr()).to_string_lossy().into_owned()).collect();
            let latest_name = c"VK_EXT_present_mode_fifo_latest_ready";
            let latest_ready = display.is_some() && have.iter().any(|x| x == latest_name.to_str().unwrap());
            let mut dexts = vec![ash::ext::memory_budget::NAME.as_ptr()];
            if display.is_some() { dexts.push(khr::swapchain::NAME.as_ptr()); }
            if latest_ready { dexts.push(latest_name.as_ptr()); }

            let f10 = vk::PhysicalDeviceFeatures::default().shader_int64(true);
            let mut f12 = vk::PhysicalDeviceVulkan12Features::default().buffer_device_address(true).scalar_block_layout(true)
                .shader_buffer_int64_atomics(true).host_query_reset(true);
            let mut f13 = vk::PhysicalDeviceVulkan13Features::default().synchronization2(true).dynamic_rendering(true)
                .maintenance4(true).subgroup_size_control(true).compute_full_subgroups(true).shader_demote_to_helper_invocation(true);
            let mut lr = LatestReadyFeat { s_type: vk::StructureType::from_raw(1000361000), p_next: std::ptr::null_mut(), on: 1 };
            let pr = [1.0f32];
            let qi = [vk::DeviceQueueCreateInfo::default().queue_family_index(qf).queue_priorities(&pr)];
            let mut di = vk::DeviceCreateInfo::default().queue_create_infos(&qi).enabled_extension_names(&dexts)
                .enabled_features(&f10).push_next(&mut f12).push_next(&mut f13);
            if latest_ready { lr.p_next = di.p_next as *mut _; di.p_next = &lr as *const _ as *const _; }
            let dev = inst.create_device(phys, &di, None).map_err(e("device"))?;
            let queue = dev.get_device_queue(qf, 0);

            let sampler = dev.create_sampler(&vk::SamplerCreateInfo::default().mag_filter(vk::Filter::LINEAR).min_filter(vk::Filter::LINEAR)
                .mipmap_mode(vk::SamplerMipmapMode::NEAREST).max_lod(16.0)
                .address_mode_u(vk::SamplerAddressMode::CLAMP_TO_EDGE).address_mode_v(vk::SamplerAddressMode::CLAMP_TO_EDGE), None).map_err(e("sampler"))?;
            let b = [vk::DescriptorSetLayoutBinding::default().binding(0).descriptor_count(1)
                .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER).stage_flags(vk::ShaderStageFlags::FRAGMENT)];
            let set_layout = dev.create_descriptor_set_layout(&vk::DescriptorSetLayoutCreateInfo::default().bindings(&b), None).map_err(e("set layout"))?;
            let sl = [set_layout];
            let pcr = [vk::PushConstantRange { stage_flags: vk::ShaderStageFlags::ALL, offset: 0, size: PC_SIZE }];
            let layout = dev.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().set_layouts(&sl).push_constant_ranges(&pcr), None).map_err(e("layout"))?;
            let ps = [vk::DescriptorPoolSize { ty: vk::DescriptorType::COMBINED_IMAGE_SAMPLER, descriptor_count: 64 }];
            let desc_pool = dev.create_descriptor_pool(&vk::DescriptorPoolCreateInfo::default().max_sets(64).pool_sizes(&ps)
                .flags(vk::DescriptorPoolCreateFlags::FREE_DESCRIPTOR_SET), None).map_err(e("pool"))?;
            Ok(Ctx {
                name: CStr::from_ptr(props.device_name.as_ptr()).to_string_lossy().into_owned(),
                ts_period: props.limits.timestamp_period as f64, max_buffer: m4.max_buffer_size,
                entry, inst, phys, dev, queue, qf, mem, latest_ready, layout, set_layout, sampler, desc_pool, modules: HashMap::new(),
            })
        }
    }

    /// Bytes of VRAM this process may still allocate without evicting other programs.
    pub fn free_vram(&self) -> u64 {
        if let Some(v) = std::env::var("PL_FREE_VRAM").ok().and_then(|v| v.parse().ok()) { return v; }      // for testing
        let mut b = vk::PhysicalDeviceMemoryBudgetPropertiesEXT::default();
        let mut p = vk::PhysicalDeviceMemoryProperties2::default().push_next(&mut b);
        unsafe { self.inst.get_physical_device_memory_properties2(self.phys, &mut p) };
        let n = p.memory_properties.memory_heap_count as usize;
        let heaps = p.memory_properties.memory_heaps;
        (0..n).filter(|&i| heaps[i].flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL))
            .map(|i| b.heap_budget[i].saturating_sub(b.heap_usage[i])).max().unwrap_or(0)
    }

    fn mem_type(&self, bits: u32, heap: Heap) -> R<u32> {
        use vk::MemoryPropertyFlags as F;
        let hv = F::HOST_VISIBLE | F::HOST_COHERENT;
        let prefs: &[F] = match heap {
            Heap::Device => &[F::DEVICE_LOCAL],
            Heap::Upload => &[F::from_raw(hv.as_raw() | F::DEVICE_LOCAL.as_raw()), hv],
            Heap::Readback => &[F::from_raw(hv.as_raw() | F::HOST_CACHED.as_raw()), hv],
        };
        for &want in prefs {
            for i in 0..self.mem.memory_type_count {
                if bits >> i & 1 == 1 && self.mem.memory_types[i as usize].property_flags.contains(want) { return Ok(i); }
            }
        }
        Err("no suitable memory type".into())
    }

    pub fn buffer(&self, size: u64, heap: Heap) -> R<Buf> {
        use vk::BufferUsageFlags as U;
        let size = (size.max(256) + 255) & !255;
        if size > self.max_buffer { return Err(format!("buffer of {} MB is over the driver limit", size >> 20)); }
        unsafe {
            let buf = self.dev.create_buffer(&vk::BufferCreateInfo::default().size(size)
                .usage(U::STORAGE_BUFFER | U::SHADER_DEVICE_ADDRESS | U::TRANSFER_SRC | U::TRANSFER_DST | U::INDIRECT_BUFFER | U::INDEX_BUFFER), None).map_err(e("buffer"))?;
            let rq = self.dev.get_buffer_memory_requirements(buf);
            let mut fl = vk::MemoryAllocateFlagsInfo::default().flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
            let ai = vk::MemoryAllocateInfo::default().allocation_size(rq.size).memory_type_index(self.mem_type(rq.memory_type_bits, heap)?).push_next(&mut fl);
            let mem = match self.dev.allocate_memory(&ai, None) {
                Ok(m) => m,
                Err(x) => { self.dev.destroy_buffer(buf, None); return Err(format!("allocating {} MB: {x:?}", size >> 20)); }
            };
            self.dev.bind_buffer_memory(buf, mem, 0).map_err(e("bind"))?;
            let ptr = if heap == Heap::Device { std::ptr::null_mut() } else {
                self.dev.map_memory(mem, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty()).map_err(e("map"))? as *mut u8
            };
            let addr = self.dev.get_buffer_device_address(&vk::BufferDeviceAddressInfo::default().buffer(buf));
            Ok(Buf { buf, mem, addr, size, ptr })
        }
    }
    pub fn free(&self, b: &mut Buf) {
        unsafe { self.dev.destroy_buffer(b.buf, None); self.dev.free_memory(b.mem, None); }
        *b = Buf::default();
    }

    pub fn image(&self, w: u32, h: u32, fmt: vk::Format, usage: vk::ImageUsageFlags, mips: u32) -> R<Img> {
        unsafe {
            let img = self.dev.create_image(&vk::ImageCreateInfo::default().image_type(vk::ImageType::TYPE_2D).format(fmt)
                .extent(vk::Extent3D { width: w, height: h, depth: 1 }).mip_levels(mips).array_layers(1)
                .samples(vk::SampleCountFlags::TYPE_1).usage(usage), None).map_err(e("image"))?;
            let rq = self.dev.get_image_memory_requirements(img);
            let mem = self.dev.allocate_memory(&vk::MemoryAllocateInfo::default().allocation_size(rq.size)
                .memory_type_index(self.mem_type(rq.memory_type_bits, Heap::Device)?), None).map_err(e("image memory"))?;
            self.dev.bind_image_memory(img, mem, 0).map_err(e("bind image"))?;
            let aspect = if fmt == vk::Format::D32_SFLOAT { vk::ImageAspectFlags::DEPTH } else { vk::ImageAspectFlags::COLOR };
            let mk = |n| self.dev.create_image_view(&vk::ImageViewCreateInfo::default().image(img).view_type(vk::ImageViewType::TYPE_2D).format(fmt)
                .subresource_range(vk::ImageSubresourceRange { aspect_mask: aspect, base_mip_level: 0, level_count: n, base_array_layer: 0, layer_count: 1 }), None);
            Ok(Img { img, mem, view: mk(mips).map_err(e("view"))?, mip0: mk(1).map_err(e("view"))?, mips, w, h })
        }
    }
    pub fn free_image(&self, i: &mut Img) {
        unsafe {
            self.dev.destroy_image_view(i.view, None); self.dev.destroy_image_view(i.mip0, None);
            self.dev.destroy_image(i.img, None); self.dev.free_memory(i.mem, None);
        }
        *i = Img::default();
    }
    pub fn texture_set(&self, view: vk::ImageView) -> R<vk::DescriptorSet> {
        unsafe {
            let l = [self.set_layout];
            let s = self.dev.allocate_descriptor_sets(&vk::DescriptorSetAllocateInfo::default().descriptor_pool(self.desc_pool).set_layouts(&l)).map_err(e("set"))?[0];
            let ii = [vk::DescriptorImageInfo { sampler: self.sampler, image_view: view, image_layout: vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL }];
            self.dev.update_descriptor_sets(&[vk::WriteDescriptorSet::default().dst_set(s).dst_binding(0)
                .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER).image_info(&ii)], &[]);
            Ok(s)
        }
    }
    pub fn free_set(&self, s: vk::DescriptorSet) { unsafe { let _ = self.dev.free_descriptor_sets(self.desc_pool, &[s]); } }

    fn module(&mut self, name: &str) -> R<vk::ShaderModule> {
        if let Some(m) = self.modules.get(name) { return Ok(*m); }
        let code = SPIRV.iter().find(|x| x.0 == name).ok_or(format!("no shader {name}"))?.1;
        let words: Vec<u32> = code.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
        let m = unsafe { self.dev.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&words), None) }.map_err(e("module"))?;
        self.modules.insert(name.into(), m);
        Ok(m)
    }

    /// `spec` values become specialization constants 0..n. `sg` forces a subgroup size (0 = driver's choice).
    pub fn compute(&mut self, name: &str, spec: &[u32], sg: u32) -> R<vk::Pipeline> {
        let module = self.module(name)?;
        let ents: Vec<_> = (0..spec.len() as u32).map(|i| vk::SpecializationMapEntry { constant_id: i, offset: i * 4, size: 4 }).collect();
        let si = vk::SpecializationInfo::default().map_entries(&ents).data(bytemuck::cast_slice(spec));
        let mut req = vk::PipelineShaderStageRequiredSubgroupSizeCreateInfo::default().required_subgroup_size(sg);
        let mut st = vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::COMPUTE).module(module).name(c"main").specialization_info(&si);
        if sg > 0 { st = st.push_next(&mut req).flags(vk::PipelineShaderStageCreateFlags::REQUIRE_FULL_SUBGROUPS); }
        let ci = [vk::ComputePipelineCreateInfo::default().stage(st).layout(self.layout)];
        unsafe { self.dev.create_compute_pipelines(vk::PipelineCache::null(), &ci, None) }.map(|v| v[0]).map_err(|x| format!("pipeline {name}: {:?}", x.1))
    }

    pub fn graphics(&mut self, vs: &str, fs: &str, o: GfxOpts) -> R<vk::Pipeline> {
        let (vm, fm) = (self.module(vs)?, self.module(fs)?);
        let ents = [vk::SpecializationMapEntry { constant_id: 1, offset: 0, size: 4 }];
        let data = [o.spec1 as u32];
        let si = vk::SpecializationInfo::default().map_entries(&ents).data(bytemuck::cast_slice(&data));
        let st = [
            vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::VERTEX).module(vm).name(c"main"),
            vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::FRAGMENT).module(fm).name(c"main").specialization_info(&si)];
        let vi = vk::PipelineVertexInputStateCreateInfo::default();
        let ia = vk::PipelineInputAssemblyStateCreateInfo::default().topology(if o.lines { vk::PrimitiveTopology::LINE_LIST } else { vk::PrimitiveTopology::TRIANGLE_LIST });
        let vp = vk::PipelineViewportStateCreateInfo::default().viewport_count(1).scissor_count(1);
        let rs = vk::PipelineRasterizationStateCreateInfo::default().line_width(1.0).cull_mode(vk::CullModeFlags::NONE);
        let ms = vk::PipelineMultisampleStateCreateInfo::default().rasterization_samples(vk::SampleCountFlags::TYPE_1);
        let ds = vk::PipelineDepthStencilStateCreateInfo::default().depth_test_enable(o.depth).depth_write_enable(o.depth).depth_compare_op(vk::CompareOp::LESS_OR_EQUAL);
        use vk::BlendFactor as B;
        let (on, s, d) = match o.blend { Blend::None => (false, B::ONE, B::ZERO), Blend::Over => (true, B::ONE, B::ONE_MINUS_SRC_ALPHA), Blend::Add => (true, B::ONE, B::ONE) };
        let ba = [vk::PipelineColorBlendAttachmentState { blend_enable: on as u32, src_color_blend_factor: s, dst_color_blend_factor: d, color_blend_op: vk::BlendOp::ADD,
            src_alpha_blend_factor: s, dst_alpha_blend_factor: d, alpha_blend_op: vk::BlendOp::ADD, color_write_mask: vk::ColorComponentFlags::RGBA }];
        let cb = vk::PipelineColorBlendStateCreateInfo::default().attachments(&ba);
        let dy = vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&[vk::DynamicState::VIEWPORT, vk::DynamicState::SCISSOR]);
        let fmts = [o.format];
        let mut ri = vk::PipelineRenderingCreateInfo::default().color_attachment_formats(&fmts);
        if o.depth { ri = ri.depth_attachment_format(vk::Format::D32_SFLOAT); }
        let ci = [vk::GraphicsPipelineCreateInfo::default().stages(&st).vertex_input_state(&vi).input_assembly_state(&ia).viewport_state(&vp)
            .rasterization_state(&rs).multisample_state(&ms).depth_stencil_state(&ds).color_blend_state(&cb).dynamic_state(&dy).layout(self.layout).push_next(&mut ri)];
        unsafe { self.dev.create_graphics_pipelines(vk::PipelineCache::null(), &ci, None) }.map(|v| v[0]).map_err(|x| format!("pipeline {vs}/{fs}: {:?}", x.1))
    }

    /// Record, submit and wait. For setup work only.
    pub fn once(&self, pool: vk::CommandPool, f: impl FnOnce(vk::CommandBuffer)) -> R<()> {
        unsafe {
            let cb = self.dev.allocate_command_buffers(&vk::CommandBufferAllocateInfo::default().command_pool(pool).command_buffer_count(1)).map_err(e("cmd"))?[0];
            self.dev.begin_command_buffer(cb, &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT)).map_err(e("begin"))?;
            f(cb);
            self.dev.end_command_buffer(cb).map_err(e("end"))?;
            let fence = self.dev.create_fence(&vk::FenceCreateInfo::default(), None).map_err(e("fence"))?;
            let cbs = [cb];
            self.dev.queue_submit(self.queue, &[vk::SubmitInfo::default().command_buffers(&cbs)], fence).map_err(e("submit"))?;
            let r = self.dev.wait_for_fences(&[fence], true, u64::MAX).map_err(e("wait"));
            self.dev.destroy_fence(fence, None);
            self.dev.free_command_buffers(pool, &cbs);
            r
        }
    }

    pub fn push(&self, cb: vk::CommandBuffer, pc: &Pc) {
        unsafe { self.dev.cmd_push_constants(cb, self.layout, vk::ShaderStageFlags::ALL, 0, bytemuck::bytes_of(pc)) }
    }
    /// Full memory barrier: everything written before is visible to everything after.
    pub fn barrier(&self, cb: vk::CommandBuffer) {
        use vk::{AccessFlags2 as A, PipelineStageFlags2 as S};
        let b = [vk::MemoryBarrier2::default().src_stage_mask(S::ALL_COMMANDS).src_access_mask(A::MEMORY_WRITE)
            .dst_stage_mask(S::ALL_COMMANDS).dst_access_mask(A::MEMORY_READ | A::MEMORY_WRITE)];
        unsafe { self.dev.cmd_pipeline_barrier2(cb, &vk::DependencyInfo::default().memory_barriers(&b)) }
    }
    pub fn transition(&self, cb: vk::CommandBuffer, img: vk::Image, from: vk::ImageLayout, to: vk::ImageLayout, mip: u32, mips: u32, depth: bool) {
        use vk::{AccessFlags2 as A, PipelineStageFlags2 as S};
        let b = [vk::ImageMemoryBarrier2::default().src_stage_mask(S::ALL_COMMANDS).src_access_mask(A::MEMORY_WRITE)
            .dst_stage_mask(S::ALL_COMMANDS).dst_access_mask(A::MEMORY_READ | A::MEMORY_WRITE).old_layout(from).new_layout(to).image(img)
            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED).dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .subresource_range(vk::ImageSubresourceRange { aspect_mask: if depth { vk::ImageAspectFlags::DEPTH } else { vk::ImageAspectFlags::COLOR },
                base_mip_level: mip, level_count: mips, base_array_layer: 0, layer_count: 1 })];
        unsafe { self.dev.cmd_pipeline_barrier2(cb, &vk::DependencyInfo::default().image_memory_barriers(&b)) }
    }
}

#[derive(Clone, Copy, PartialEq)]
pub enum Blend { None, Over, Add }
pub struct GfxOpts { pub format: vk::Format, pub blend: Blend, pub depth: bool, pub lines: bool, pub spec1: bool }

#[repr(C)]
#[derive(Clone, Copy, Default, bytemuck::Pod, bytemuck::Zeroable)]
pub struct Pc { pub g: u64, pub p: [u64; 3], pub a: u32, pub b: u32, pub c: u32, pub d: u32 }
