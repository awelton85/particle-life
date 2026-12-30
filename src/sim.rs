//! The simulation: buffers, step recording, cost-based scheduling and automatic sizing.
use crate::{params::*, vk::*};
use ash::vk;
use std::collections::HashMap;

pub const BUCKETS: usize = 1024;
const MAX_CELLS: u64 = 64 << 20;
const WG_LIMIT: u64 = 65535;
const SLOTS: usize = 35;                     // Globals blocks per frame: 32 steps, colours, tracking, rendering
pub const RENDER_SLOT: usize = SLOTS - 1;
pub const SLOT_SIZE: usize = 1024;

#[repr(C)]
#[derive(Clone, Copy, Default, bytemuck::Pod, bytemuck::Zeroable, PartialEq, Debug)]
pub struct Grid { pub w: u32, pub h: u32, pub d: u32, pub m: u32 }

/// Mirrors `Globals` in common.glsl.
#[repr(C)]
#[derive(Clone, Copy, Default, bytemuck::Pod, bytemuck::Zeroable)]
pub struct Globals {
    pub pos_a: u64, pub pos_b: u64, pub vel_a: u64, pub vel_b: u64, pub en_a: u64, pub en_b: u64,
    pub counts: u64, pub offsets: u64, pub scan: u64, pub matrix: u64, pub colors: u64, pub state: u64,
    pub work: u64, pub visible: u64, pub walls: u64, pub wall_off: u64, pub wall_idx: u64, pub splat: u64,
    pub init_data: u64, pub draw_args: u64, pub transfers: u64, pub _p0: u64,
    pub cur: Grid, pub nxt: Grid,
    pub l: [f32; 3], pub u: f32,
    pub rmax: f32, pub beta: f32, pub dt: f32, pub fscale: f32,
    pub grav: [f32; 3], pub fric: f32,
    pub mouse: [f32; 2], pub mouse_v: [f32; 2],
    pub mouse_f: f32, pub mouse_r: f32, pub noise: f32, pub iso_inv: f32,
    pub n: u32, pub seed: u32, pub ntypes: u32, pub first_e: u32,
    pub kill_mod: u32, pub kill_phase: u32, pub kill_count: u32, pub bucket: u32,
    pub e_rate: f32, pub e_thr: f32, pub e_init: f32, pub e_tr: f32,
    pub e_tr2: f32, pub wall_tol: f32, pub e_frac: f32, pub wall_reach: f32,
    pub wall_g: u32, pub wall_count: u32, pub init_mode: u32, pub init_k: u32,
    pub env0: [f32; 4], pub env1: [f32; 4], pub init0: [f32; 4],
    pub vp: [f32; 16],
    pub cam: [f32; 2], pub scale: [f32; 2],
    pub eye: [f32; 3], pub psize: f32,
    pub res: [u32; 2], pub px_per_unit: f32, pub soft: f32,
    pub opacity: f32, pub exposure: f32, pub q: f32, pub bloom: f32,
    pub shape: u32, pub blend: u32, pub background: u32, pub flags: u32,
    pub bg: [f32; 4],
    pub world_px: [f32; 2], pub area_mul: f32, pub min_px: f32,
}

/// How the sorted state is laid out in space. Changes take effect one step later, when the grid is rebuilt.
#[derive(Clone, Copy, Default, Debug)]
pub struct Layout { pub grid: Grid, pub u: f32, pub r: f32, pub s: i32 }

struct Step { g: Globals, spec: [u32; 6], next: Layout, n: u64, spawn: u64, kill: u64, cursor: u64 }

/// Work in flight on one frame, to interpret its timestamps and readbacks.
#[derive(Default)]
struct Meta { segs: Vec<(u32, u32, f64)>, finishes: Vec<(u32, u32)>, render: Option<(u32, u32)>, whole: Option<(u32, u32)>, step_done: bool, spawned: u64, epoch: u64, n: u64, steps: u32 }

pub struct Frame {
    pub cb: vk::CommandBuffer,
    pub pool: vk::CommandPool,
    pub fence: vk::Fence,
    pub acquire: vk::Semaphore,
    pub globals: Buf,
    readback: Buf,
    queries: vk::QueryPool,
    qn: u32,
    meta: Meta,
}

#[derive(Default, Clone)]
pub struct Mouse { pub pos: [f32; 2], pub vel: [f32; 2], pub radius: f32, pub on: bool }

#[derive(Default, Clone, Copy)]
pub struct Stats { pub force_ms: f64, pub finish_ms: f64, pub render_ms: f64, pub gpu_ms: f64, pub gpairs: f64, pub pairs: f64, pub alive: u64, pub steps: u64, pub visible: u64 }

#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Auto { Off, Seek(u32), Live }

pub struct Sim {
    pub p: Params,
    pub cap: u64,
    cell_cap: u64,
    pub n: u64,                 // upper bound on particles in state A (exact unless some died)
    nominal: f64,               // the count the world is sized for
    pub lay: Layout,
    step: Option<Step>,
    pub b: Bufs,
    pub cost: Vec<f64>,         // cumulative candidate pairs over BUCKETS equal slices of the particle array
    rate: f64,                  // candidate pairs per millisecond
    measured: bool,
    pub st: Stats,
    pub auto: Auto,
    settle: u32,
    load: f64,
    spawned: u64,
    epoch: u64,
    seed: u32,
    pub picture: Option<Picture>,
    pub steps_total: u64,
    s_override: i32,
    pub sg: u32,
    pub want: u64,
    vram_goal: Option<u64>,     // set while other programs need the video memory back
    squeeze: u32,
    pub track: [f32; 4],        // world position and particle count around the tracked point, from the GPU
}
#[derive(Default)]
pub struct Bufs {
    pub pos_a: Buf, pub pos_b: Buf, pub vel_a: Buf, pub vel_b: Buf, pub en_a: Buf, pub en_b: Buf, pub counts: Buf, pub offsets: Buf, pub scan: Buf,
    pub matrix: [Buf; 2], pub state: Buf, pub work: Buf, pub visible: Buf, pub walls: Buf, pub wall_off: Buf, pub wall_idx: Buf, pub init_data: Buf,
    pub draw_args: Buf, pub transfers: Buf,
}
impl Bufs {
    fn all(&mut self) -> Vec<&mut Buf> {
        let [m0, m1] = &mut self.matrix;
        vec![&mut self.pos_a, &mut self.pos_b, &mut self.vel_a, &mut self.vel_b, &mut self.en_a, &mut self.en_b, &mut self.counts, &mut self.offsets, &mut self.scan,
            m0, m1, &mut self.state, &mut self.work, &mut self.visible, &mut self.walls, &mut self.wall_off, &mut self.wall_idx, &mut self.init_data, &mut self.draw_args, &mut self.transfers]
    }
}
/// Foreground pixels of an image or rendered text, packed x:13 y:13 type:6.
#[derive(Clone)]
pub struct Picture { pub w: u32, pub h: u32, pub px: Vec<u32>, pub colors: Option<Vec<[f32; 3]>> }

pub struct Engine {
    pub c: Ctx,
    pub frames: Vec<Frame>,
    pub fi: usize,
    pipes: HashMap<(String, Vec<u32>, u32), vk::Pipeline>,
    pub sim: Sim,
    pub wall_n: (u32, u32, f32),      // wall count, wall grid size, world height it was built for
}

fn cum(v: impl Iterator<Item = f64>) -> Vec<f64> { let mut t = 0.0; let mut o = vec![0.0]; for x in v { t += x; o.push(t); } o }

impl Sim {
    pub fn bytes_per_particle(d3: bool, energy: bool) -> u64 { (if d3 { 48 } else { 32 }) + 4 + 8 + if energy { 8 } else { 0 } }
    fn sub(&self, p: &Params) -> i32 {
        if self.s_override > 0 { return self.s_override; }
        let m = p.mean_neighbours();
        if p.d3 { if m > 35.0 { 2 } else { 1 } } else if m > 180.0 { 4 } else if m > 90.0 { 3 } else if m > 30.0 { 2 } else { 1 }
    }
    /// Grid for a world of height u: cells at least r/S wide, never more cells than allocated.
    fn layout(&self, u: f32) -> Layout {
        let p = &self.p;
        let s = self.sub(p);
        let l = self.world(u);
        let dims = if p.d3 { 3 } else { 2 };
        let min_l = l[..dims].iter().cloned().fold(f32::MAX, f32::min);
        let r = p.rmax.min(min_l * s as f32 / (2 * s + 2) as f32 * 0.999);
        let mut k = s as f64 / r as f64;
        let ideal: f64 = l[..dims].iter().map(|&x| x as f64 * k).product();
        let lim = (self.cell_cap as f64).min((self.nominal.max(4096.0)) * 0.75);
        if ideal > lim { k *= (lim / ideal).powf(1.0 / dims as f64); }
        let g = |x: f32| ((x as f64 * k) as u32).clamp(2 * s as u32 + 2, 60000);
        let (w, h, d) = (g(l[0]), g(l[1]), if p.d3 { g(l[2]) } else { 1 });
        // The minimum of 2S+2 cells may have forced cells smaller than r/S: shrink the radius rather than miss neighbours.
        let r = r.min((0..dims).map(|i| l[i] / [w, h, d][i] as f32 * s as f32).fold(f32::MAX, f32::min));
        Layout { grid: Grid { w, h, d, m: w * h * d }, u, r, s }
    }
    pub fn world(&self, u: f32) -> [f32; 3] { [u * self.p.aspect, u, if self.p.d3 { u * self.p.aspect_z } else { 1.0 }] }
    /// Predicted candidate pairs among the first `i` of `n` particles.
    fn pairs_to(&self, i: u64, n: u64) -> f64 {
        let x = (i as f64 / n.max(1) as f64).min(1.0) * BUCKETS as f64;
        let k = (x as usize).min(BUCKETS - 1);
        self.cost[k] + (self.cost[k + 1] - self.cost[k]) * (x - k as f64)
    }
    /// Largest index reachable from `i` within `budget` pairs.
    fn advance(&self, i: u64, n: u64, budget: f64) -> u64 {
        let goal = self.pairs_to(i, n) + budget;
        if goal >= self.cost[BUCKETS] { return n; }
        let k = self.cost.partition_point(|&c| c <= goal).clamp(1, BUCKETS) - 1;
        let f = (goal - self.cost[k]) / (self.cost[k + 1] - self.cost[k]).max(1e-9);
        let j = ((k as f64 + f) / BUCKETS as f64 * n as f64) as u64;
        (j / 64 * 64).max(i + 64).min(n)
    }
    pub fn globals(&self) -> Globals {
        let (p, b) = (&self.p, &self.b);
        let reg = p.regular_types() as u32;
        let e1w = Env::ALL.iter().position(|e| e.0 == p.env).unwrap() as f32;
        let k = p.energy_pace(self.lay.u);
        let env0 = match p.env {
            Env::Void => [0.0; 4],
            Env::Gradient => [p.grad_min * k, p.grad_max * k, 0.0, 0.0],
            Env::Bridge => [p.boost * k, p.boost_width, 0.0, 0.0],
            Env::Rings => [p.boost * k, p.poison * k, p.center_radius, p.ring_width.max(0.001)],
            Env::Maze => [p.boost * k, p.boost_start, 0.0, 0.0],
            Env::CircularMaze => [p.boost * k, 0.4, 0.1, 0.0],
            Env::MaxwellDaemon | Env::Funnel => [p.boost * k, p.poison * k, 0.0, 0.0],
        };
        let (init_k, init0) = match p.init {
            Init::Center => (0, [p.spread, 0.0, 0.0, 0.0]),
            Init::Ring => (0, [p.ring_r, p.ring_thick, 0.0, 0.0]),
            Init::Clusters => (p.clusters, [0.0; 4]),
            Init::Cppn => (p.cppn_hidden, [0.0; 4]),
            Init::Siren => (p.siren_hidden, [p.siren_omega, p.siren_layers as f32, 0.0, 0.0]),
            Init::Picture => self.picture.as_ref().map(|q| (q.px.len() as u32, { let a = q.w as f32 / q.h as f32 / p.aspect; [1.0 / q.w as f32, 1.0 / q.h as f32, a.min(1.0), (1.0 / a).min(1.0)] })).unwrap_or((0, [0.0; 4])),
            _ => (0, [0.0; 4]),
        };
        let mode = Init::ALL.iter().position(|e| e.0 == p.init).unwrap() as u32;
        Globals {
            pos_a: b.pos_a.addr, pos_b: b.pos_b.addr, vel_a: b.vel_a.addr, vel_b: b.vel_b.addr, en_a: b.en_a.addr, en_b: b.en_b.addr,
            counts: b.counts.addr, offsets: b.offsets.addr, scan: b.scan.addr, matrix: b.matrix[0].addr, state: b.state.addr, work: b.work.addr,
            visible: b.visible.addr, walls: b.walls.addr, wall_off: b.wall_off.addr, wall_idx: b.wall_idx.addr, init_data: b.init_data.addr,
            draw_args: b.draw_args.addr, transfers: b.transfers.addr,
            cur: self.lay.grid, nxt: self.lay.grid, l: self.world(self.lay.u), u: self.lay.u,
            rmax: self.lay.r, beta: p.beta.min(self.lay.r * 0.95), dt: p.dt, fscale: p.force, grav: p.gravity,
            fric: (-p.friction * p.dt).exp(), noise: (p.temperature * p.dt).sqrt(), iso_inv: 1.0 / (0.39 * p.mean_neighbours()).max(1.0),
            n: self.n as u32, ntypes: p.types as u32, first_e: reg, kill_mod: 1, seed: self.seed,
            bucket: ((self.n + BUCKETS as u64 - 1) / BUCKETS as u64).max(1) as u32,
            e_rate: p.e_rate * k, e_thr: p.e_threshold, e_init: p.e_init, e_tr: p.e_transfer, e_tr2: p.e_radius.min(self.lay.r).powi(2),
            wall_tol: p.wall_tol, e_frac: p.food_fraction, wall_reach: wall_reach(p.wall_tol), wall_g: 0, wall_count: 0,
            init_mode: if p.init == Init::Picture && init_k == 0 { 0 } else { mode }, init_k, init0, env0, env1: [p.rings as f32, 0.0, 0.0, e1w],
            flags: p.wrap as u32,
            ..Default::default()
        }
    }
    pub fn nominal(&self) -> u64 { self.nominal.max(1000.0) as u64 }
    pub fn step_ms(&self) -> f64 { self.cost[BUCKETS] / self.rate + self.st.finish_ms }
    pub fn progress(&self) -> Option<f32> { self.step.as_ref().map(|s| s.cursor as f32 / s.n.max(1) as f32) }
}

/// Longest path checked against walls in one go; the wall grid lists everything this close to a cell.
fn wall_reach(tol: f32) -> f32 { tol.max(0.05) }

impl Engine {
    pub fn new(c: Ctx, p: Params) -> Result<Engine, String> {
        let mut frames = vec![];
        for _ in 0..2 {
            unsafe {
                let d = &c.dev;
                let er = |x: vk::Result| format!("{x:?}");
                let pool = d.create_command_pool(&vk::CommandPoolCreateInfo::default().queue_family_index(c.qf).flags(vk::CommandPoolCreateFlags::TRANSIENT), None).map_err(er)?;
                let cb = d.allocate_command_buffers(&vk::CommandBufferAllocateInfo::default().command_pool(pool).command_buffer_count(1)).map_err(er)?[0];
                frames.push(Frame {
                    pool, cb, fence: d.create_fence(&vk::FenceCreateInfo::default().flags(vk::FenceCreateFlags::SIGNALED), None).map_err(er)?,
                    acquire: d.create_semaphore(&vk::SemaphoreCreateInfo::default(), None).map_err(er)?,
                    globals: c.buffer((SLOTS * SLOT_SIZE) as u64, Heap::Upload)?, readback: c.buffer(8192, Heap::Readback)?,
                    queries: d.create_query_pool(&vk::QueryPoolCreateInfo::default().query_type(vk::QueryType::TIMESTAMP).query_count(256), None).map_err(er)?,
                    qn: 0, meta: Meta::default(),
                });
            }
        }
        let sim = Sim {
            p, cap: 0, cell_cap: 0, n: 0, nominal: 0.0, lay: Layout::default(), step: None, b: Bufs::default(), cost: vec![0.0; BUCKETS + 1], rate: 4e7, measured: false,
            st: Stats::default(), auto: Auto::Off, settle: 0, load: 0.0, spawned: 0, epoch: 0, seed: 1, picture: None, steps_total: 0,
            s_override: std::env::var("PL_S").ok().and_then(|s| s.parse().ok()).unwrap_or(0), sg: std::env::var("PL_SG").ok().and_then(|s| s.parse().ok()).unwrap_or(64), want: 0, vram_goal: None, squeeze: 0, track: [0.0; 4],
        };
        Ok(Engine { c, frames, fi: 0, pipes: HashMap::new(), sim, wall_n: (0, 1, 1.0) })
    }

    pub fn pipe(&mut self, name: &str, spec: &[u32], sg: u32) -> vk::Pipeline {
        let k = (name.to_string(), spec.to_vec(), sg);
        if let Some(p) = self.pipes.get(&k) { return *p; }
        let p = self.c.compute(name, spec, sg).expect("compute pipeline");
        self.pipes.insert(k, p);
        p
    }
    /// Name of the shader variant for the current mode: 3D and energy code is compiled out when unused.
    pub fn variant(&self, f: &str) -> String {
        format!("{f}{}", match (self.sim.p.d3, self.sim.p.energy) { (false, false) => "", (true, false) => "_3", (false, true) => "_e", (true, true) => "_3e" })
    }
    pub fn wait_idle(&self) { unsafe { let _ = self.c.dev.device_wait_idle(); } }

    /// Most particles that fit in VRAM that is free right now, leaving some for everything else.
    pub fn vram_limit(&self) -> u64 {
        self.vram_limit_for(self.sim.p.d3, self.sim.p.energy)
    }
    pub fn vram_limit_for(&self, d3: bool, energy: bool) -> u64 {
        let s = &self.sim;
        let own = s.cap * Sim::bytes_per_particle(s.p.d3, s.p.energy);
        let free = (self.c.free_vram() + own).saturating_sub(1200 << 20);
        (free / Sim::bytes_per_particle(d3, energy)).min(self.c.max_buffer / if d3 { 12 } else { 8 } - 65536).max(100_000)
    }

    fn alloc(&mut self, cap: u64) -> Result<(), String> {
        let s = &mut self.sim;
        if cap <= s.cap && s.cap <= cap * 3 && s.b.pos_a.size > 0 { return Ok(()); }
        let was_d3 = s.p.d3;
        let en = s.p.energy;
        for b in s.b.all() { self.c.free(b); }
        s.cap = 0;
        let cap = (cap + 65535) & !65535;
        let cells = (cap * 3 / 4).clamp(1 << 16, MAX_CELLS);
        let v = if was_d3 { 12 } else { 8 };
        let c = &self.c;
        let mk = || -> Result<Bufs, String> {
            // On failure, whatever was created so far is released by the caller retrying smaller.
            let mut b = Bufs::default();
            let r = (|| -> Result<(), String> {
                b.pos_a = c.buffer(cap * v, Heap::Device)?; b.pos_b = c.buffer(cap * v, Heap::Device)?;
                b.vel_a = c.buffer(cap * v, Heap::Device)?; b.vel_b = c.buffer(cap * v, Heap::Device)?;
                if en { b.en_a = c.buffer(cap * 4, Heap::Device)?; b.en_b = c.buffer(cap * 4, Heap::Device)?; }
                b.counts = c.buffer((cells + 4) * 4, Heap::Device)?; b.offsets = c.buffer((cells + 4) * 4, Heap::Device)?;
                b.scan = c.buffer((cells / 1024 + 4096) * 4 * 2, Heap::Device)?;
                b.visible = c.buffer(cap * 4, Heap::Device)?;
                b.matrix = [c.buffer(32 * 32 * 4, Heap::Upload)?, c.buffer(32 * 32 * 4, Heap::Upload)?];
                b.state = c.buffer(256, Heap::Device)?; b.work = c.buffer(BUCKETS as u64 * 4, Heap::Device)?;
                b.draw_args = c.buffer(256, Heap::Device)?;
                b.transfers = c.buffer(if en { 262144 * 16 } else { 256 }, Heap::Device)?;
                Ok(())
            })();
            match r { Ok(()) => Ok(b), Err(x) => { for q in b.all() { c.free(q); } Err(x) } }
        };
        s.b = mk()?;
        s.cap = cap;
        s.cell_cap = cells;
        Ok(())
    }

    /// (Re)starts the simulation with n particles. Falls back to fewer if VRAM runs out.
    pub fn reset(&mut self, n: u64) -> Result<(), String> { self.start(n, None) }

    fn start(&mut self, n: u64, snap: Option<&Snapshot>) -> Result<(), String> {
        self.wait_idle();
        let mut n = n.max(1000).min(self.vram_limit());
        // Room to grow while Auto is running.
        let mut slack = if matches!(self.sim.auto, Auto::Off) || snap.is_some() { 1.0 } else { 1.4 };
        loop {
            let cap = ((n as f64 * slack) as u64).min(self.vram_limit().max(n));
            match self.alloc(cap) {
                Ok(()) => break,
                Err(x) if snap.is_some() || n < 50_000 => return Err(x),
                Err(_) => if slack > 1.0 { slack = 1.0 } else { n = n * 3 / 4 },
            }
        }
        let s = &mut self.sim;
        s.step = None;
        s.n = n;
        s.nominal = snap.map(|x| x.nominal).unwrap_or(n as f64);
        s.epoch += 1;
        s.spawned = 0;
        s.steps_total = 0;
        s.seed = s.p.seed;
        s.load = 0.0;
        s.vram_goal = None;
        let u = s.p.unit(s.nominal as u64);
        s.lay = s.layout(u);
        self.upload_walls()?;
        self.upload_init_data()?;
        let staged = match snap { Some(x) => Some(self.stage(x)?), None => None };
        let mut g = self.sim.globals();
        self.set_wall_info(&mut g);
        self.frames[0].globals.write(0, &[g]);
        let ga = self.frames[0].globals.addr;
        let pool = self.frames[0].pool;
        let (counts, state) = (self.sim.b.counts.buf, self.sim.b.state.buf);
        self.c.once(pool, |cb| unsafe {
            self.c.dev.cmd_fill_buffer(cb, counts, 0, vk::WHOLE_SIZE, 0);
            self.c.dev.cmd_fill_buffer(cb, state, 0, vk::WHOLE_SIZE, 0);
        })?;
        // Separate submissions, so even the heaviest start layouts stay far from the driver's watchdog.
        let name = self.variant(if snap.is_some() { "count.comp" } else { "init.comp" });
        let pipe = self.pipe(&name, &[], 0);
        let mut first = 0;
        while first < n {
            let last = (first + (2 << 20)).min(n);
            self.c.once(pool, |cb| {
                if let (0, Some((buf, sizes))) = (first, &staged) {
                    let mut off = 0;
                    for (dst, size) in [&self.sim.b.pos_b, &self.sim.b.vel_b, &self.sim.b.en_b].into_iter().zip(sizes) {
                        if *size > 0 { unsafe { self.c.dev.cmd_copy_buffer(cb, buf.buf, dst.buf, &[vk::BufferCopy { src_offset: off, dst_offset: 0, size: *size }]) }; off += size; }
                    }
                    self.c.barrier(cb);
                }
                self.run(cb, pipe, Pc { g: ga, a: first as u32, b: last as u32, ..Default::default() }, last - first, 64);
            })?;
            first = last;
        }
        if let Some((mut b, _)) = staged { self.c.free(&mut b); }
        let lay = self.sim.lay;
        let pipes = self.finish_pipes(lay.s);
        self.c.once(pool, |cb| self.record_finish(cb, ga, &lay, &pipes, 0, n))?;
        self.refresh_cost()?;
        Ok(())
    }

    /// Reads the cost table synchronously.
    fn refresh_cost(&mut self) -> Result<(), String> {
        let (pool, work, state) = (self.frames[0].pool, self.sim.b.work.buf, self.sim.b.state.buf);
        let rb = self.c.buffer(8192, Heap::Readback)?;
        self.c.once(pool, |cb| unsafe {
            self.c.dev.cmd_copy_buffer(cb, work, rb.buf, &[vk::BufferCopy { src_offset: 0, dst_offset: 64, size: BUCKETS as u64 * 4 }]);
            self.c.dev.cmd_copy_buffer(cb, state, rb.buf, &[vk::BufferCopy { src_offset: 0, dst_offset: 0, size: 16 }]);
        })?;
        let w: Vec<u32> = rb.read(64, BUCKETS);
        self.sim.st.alive = rb.read::<u32>(0, 1)[0] as u64;
        self.sim.cost = cum(w.iter().map(|&x| x as f64 * 64.0));
        self.sim.st.pairs = self.sim.cost[BUCKETS];
        let mut rb = rb;
        self.c.free(&mut rb);
        Ok(())
    }

    fn run(&self, cb: vk::CommandBuffer, pipe: vk::Pipeline, pc: Pc, items: u64, wg: u64) {
        unsafe {
            self.c.dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, pipe);
            let mut pc = pc;
            let mut left = items.div_ceil(wg);
            while left > 0 {
                let k = left.min(WG_LIMIT);
                self.c.push(cb, &pc);
                self.c.dev.cmd_dispatch(cb, k as u32, 1, 1);
                pc.a += (k * wg) as u32;
                left -= k;
            }
        }
    }

    fn finish_pipes(&mut self, s: i32) -> [vk::Pipeline; 4] {
        let names = [self.variant("scatter.comp"), self.variant("work.comp"), self.variant("init.comp")];
        [self.pipe("scan.comp", &[], 32), self.pipe(&names[0], &[], 0), self.pipe(&names[1], &[s as u32], 0), self.pipe(&names[2], &[], 0)]
    }

    /// B -> A: optional new particles, prefix sum, scatter, cost prediction. [0,n) is existing state, [n,n+spawn) is new.
    fn record_finish(&self, cb: vk::CommandBuffer, ga: u64, lay: &Layout, p: &[vk::Pipeline; 4], n: u64, spawn: u64) {
        let (c, b) = (&self.c, &self.sim.b);
        c.barrier(cb);
        if spawn > 0 && n > 0 {
            self.run(cb, p[3], Pc { g: ga, a: n as u32, b: (n + spawn) as u32, c: 1, ..Default::default() }, spawn, 64);
            c.barrier(cb);
        }
        let m = lay.grid.m as u64 + 1;
        let (n1, l1) = (m.div_ceil(1024), b.scan.addr);
        let n2 = n1.div_ceil(1024);
        let l2 = l1 + (n1 * 4 + 255) / 256 * 256;
        let scan = |a: u64, p0, p1, p2, d, groups: u64| unsafe {
            c.dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, p[0]);
            c.push(cb, &Pc { g: ga, p: [p0, p1, p2], a: a as u32, d, ..Default::default() });
            c.dev.cmd_dispatch(cb, groups as u32, 1, 1);
            c.barrier(cb);
        };
        scan(m, b.counts.addr, l1, 0, 0, n1);
        scan(n1, l1, l2, 0, 0, n2);
        scan(n2, l2, l2, 0, 2, 1);
        scan(n1, l1, l1, l2, 1, n2);
        scan(m, b.counts.addr, b.offsets.addr, l1, 1, n1);
        if n > 0 { self.run(cb, p[1], Pc { g: ga, a: 0, b: n as u32, c: 1, ..Default::default() }, n, 64); }
        if spawn > 0 { self.run(cb, p[1], Pc { g: ga, a: n as u32, b: (n + spawn) as u32, ..Default::default() }, spawn, 64); }
        unsafe { c.dev.cmd_fill_buffer(cb, b.work.buf, 0, vk::WHOLE_SIZE, 0) };
        c.barrier(cb);
        self.run(cb, p[2], Pc { g: ga, ..Default::default() }, lay.grid.m as u64, 256);
        c.barrier(cb);
    }

    fn begin_step(&mut self, mouse: &Mouse) {
        let s = &mut self.sim;
        let n = s.n;
        let (mut kill, mut spawn) = (0u64, 0u64);
        if s.auto == Auto::Live && s.measured && s.load > 0.0 {
            let target = 1000.0 / s.p.target_fps as f64 * 0.93;
            let limit = s.vram_goal.unwrap_or(s.cap).min(s.cap);
            let want = (n as f64 * target / s.load) as u64;
            s.want = want.min(limit);
            let f = want as f64 / n as f64;
            if n > limit { kill = n / 25; }
            else if f < 0.985 { kill = (n as f64 * if f < 0.75 { (1.0 - f) * 0.2 } else { ((1.0 - f) * 0.12).min(0.01) }) as u64; }
            // Dead particles free up time in energy mode; refilling it would undo the deaths, so only trim there.
            else if f > 1.02 && n < limit && !s.p.energy { spawn = (((f - 1.0) * 0.03).min(if f > 1.5 { 0.012 } else { 0.003 }) * n as f64) as u64; spawn = spawn.min(limit - n); }
            if n - kill < 10_000 { kill = 0; }
        }
        if s.p.energy { s.nominal *= 1.0 - kill as f64 / n.max(1) as f64; } else { s.nominal = (n + spawn - kill) as f64; }
        s.seed = s.seed.wrapping_mul(1664525).wrapping_add(1013904223);
        // Ease the world to its new size when the count or density changes.
        let goal = s.p.unit(s.nominal as u64);
        let u = s.lay.u * (goal / s.lay.u).clamp(0.985, 1.015);
        let next = s.layout(u);
        let mut g = s.globals();
        g.nxt = next.grid;
        g.bucket = (((n + spawn - kill) + BUCKETS as u64 - 1) / BUCKETS as u64).max(1) as u32;
        if kill > 0 { g.kill_count = kill as u32; g.kill_mod = (n / kill) as u32; g.kill_phase = s.seed % g.kill_mod; }
        if mouse.on { g.mouse = mouse.pos; g.mouse_v = mouse.vel; g.mouse_f = 20.0; g.mouse_r = mouse.radius; }
        let env = if s.p.energy { g.env1[3] as u32 } else { 0 };
        let spec = [s.lay.s as u32, env, s.p.wrap as u32, 0, (g.noise > 0.0) as u32, mouse.on as u32];
        s.step = Some(Step { g, spec, next, n, spawn, kill, cursor: 0 });
        let mut g = g;
        self.set_wall_info(&mut g);
        let st = self.sim.step.as_mut().unwrap();
        st.g = g;
        st.spec[3] = (g.wall_count > 0) as u32;
    }

    fn stamp(&mut self) -> u32 {
        let f = &mut self.frames[self.fi];
        unsafe { self.c.dev.cmd_write_timestamp2(f.cb, vk::PipelineStageFlags2::ALL_COMMANDS, f.queries, f.qn) };
        f.qn += 1;
        f.qn - 1
    }

    /// Waits for the oldest frame, digests its results, and starts recording the next one.
    pub fn begin_frame(&mut self) -> Result<vk::CommandBuffer, String> {
        self.fi = (self.fi + 1) % self.frames.len();
        let f = &self.frames[self.fi];
        unsafe {
            self.c.dev.wait_for_fences(&[f.fence], true, u64::MAX).map_err(|x| format!("The GPU stopped responding ({x:?})"))?;
        }
        self.digest();
        let f = &mut self.frames[self.fi];
        unsafe {
            let d = &self.c.dev;
            d.reset_command_pool(f.pool, vk::CommandPoolResetFlags::empty()).map_err(|x| format!("{x:?}"))?;
            d.begin_command_buffer(f.cb, &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT)).map_err(|x| format!("{x:?}"))?;
            d.reset_query_pool(f.queries, 0, 256);
        }
        f.qn = 0;
        f.meta = Meta { epoch: self.sim.epoch, ..Default::default() };
        let cb = f.cb;
        let t = self.stamp();
        self.frames[self.fi].meta.whole = Some((t, t));
        Ok(cb)
    }

    fn digest(&mut self) {
        let f = &mut self.frames[self.fi];
        let m = std::mem::take(&mut f.meta);
        if f.qn == 0 { return; }
        let mut ts = vec![0u64; f.qn as usize];
        if unsafe { self.c.dev.get_query_pool_results(f.queries, 0, &mut ts, vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT) }.is_err() { return; }
        let per = self.c.ts_period / 1e6;
        let ms = |(a, b): (u32, u32)| ts[b as usize].saturating_sub(ts[a as usize]) as f64 * per;
        let s = &mut self.sim;
        let ema = |old: &mut f64, new: f64, k: f64| *old = if *old == 0.0 { new } else { *old + (new - *old) * k };
        if let Some(r) = m.render { ema(&mut s.st.render_ms, ms(r), 0.15); }
        if let Some(w) = m.whole { ema(&mut s.st.gpu_ms, ms(w), 0.15); }
        if m.epoch != s.epoch { return; }
        let (mut t, mut pr) = (0.0, 0.0);
        for &(a, b, p) in &m.segs { t += ms((a, b)); pr += p; }
        if t > 0.02 && pr > 0.0 {
            let r = pr / t;
            s.rate = if s.measured { s.rate + (r - s.rate) * 0.2 } else { r };
            s.measured = true;
            s.st.gpairs = s.rate / 1e6;
        }
        for &x in &m.finishes { ema(&mut s.st.finish_ms, ms(x), 0.15); }
        if m.step_done {
            let w: Vec<u32> = f.readback.read(64, BUCKETS);
            s.cost = cum(w.iter().map(|&x| x as f64 * 64.0));
            s.st.pairs = s.cost[BUCKETS];
            s.st.force_ms = s.st.pairs / s.rate;
            s.st.alive = f.readback.read::<u32>(0, 1)[0] as u64;
            if s.p.energy { s.n = (s.st.alive + (s.spawned - m.spawned)).min(s.n); }
            // Load per frame if this many particles did a full set of steps.
            let k = s.p.steps_per_frame as f64;
            let l = (k * (s.st.force_ms + s.st.finish_ms) + s.st.render_ms) * s.n as f64 / m.n.max(1) as f64;
            ema(&mut s.load, l, 0.1);
            s.settle += 1;
        }
        s.track = f.readback.read::<f32>(5000, 4).try_into().unwrap();
        s.st.visible = f.readback.read::<u32>(32, 1)[0] as u64 / 6;
    }

    /// While searching for the maximum: jump straight to the size the measurements suggest.
    pub fn auto_seek(&mut self) -> Result<(), String> {
        let Auto::Seek(k) = self.sim.auto else { return Ok(()) };
        if self.sim.settle < 6 || !self.sim.measured { return Ok(()); }
        let s = &self.sim;
        let target = 1000.0 / s.p.target_fps as f64 * 0.90;
        let ratio = target / (s.p.steps_per_frame as f64 * s.step_ms() + s.st.render_ms);
        let want = ((s.n as f64 * ratio.clamp(0.02, 12.0)) as u64).min(self.vram_limit()).max(20_000);
        let r = want as f64 / s.n as f64;
        if k >= 7 || (0.93..1.08).contains(&r) { self.sim.auto = Auto::Live; self.sim.load = 0.0; self.sim.settle = 0; return Ok(()); }
        self.sim.auto = Auto::Seek(k + 1);
        self.sim.settle = 0;
        self.reset(want)
    }
    /// Switches between a fixed count and automatic sizing without restarting.
    pub fn set_auto(&mut self, on: bool) {
        self.sim.auto = if on { Auto::Live } else { Auto::Off };
        self.sim.load = 0.0;
        self.sim.settle = 0;
        self.sim.vram_goal = None;
    }

    /// Call a few times per second: grows or shrinks the buffers as video memory allows. While Auto runs only.
    pub fn balance_memory(&mut self) -> Result<(), String> {
        if self.sim.auto != Auto::Live { return Ok(()); }
        // Windows shrinks this process's budget when other programs need video memory.
        self.sim.squeeze = if self.c.free_vram() == 0 { self.sim.squeeze + 1 } else { 0 };
        let s = &mut self.sim;
        if s.squeeze >= 4 && s.vram_goal.is_none() { s.vram_goal = Some((s.cap * 3 / 4).max(20_000)); }
        if let Some(goal) = s.vram_goal {
            if s.n > goal { return Ok(()); }
            s.vram_goal = None;
            s.squeeze = 0;
            return self.resize(goal + goal / 50);
        }
        if s.n as f64 > s.cap as f64 * 0.96 && s.want >= s.cap && !s.p.energy {
            let (cap, n) = (s.cap, s.n);
            let to = (n * 3 / 2).min(self.vram_limit() / 20 * 19);
            if to > cap + cap / 10 { return self.resize(to); }
        }
        Ok(())
    }

    /// Moves the running simulation into buffers for `cap` particles.
    fn resize(&mut self, cap: u64) -> Result<(), String> {
        self.wait_idle();
        self.sim.step = None;                          // an unfinished step only wrote buffers that are rebuilt here
        self.sim.epoch += 1;
        self.sim.spawned = 0;
        let (d3, en) = (self.sim.p.d3, self.sim.p.energy);
        let v = if d3 { 12 } else { 8 };
        let m = self.sim.lay.grid.m as u64;
        let mut cap = (cap.max(self.sim.n) + 65535) & !65535;
        let old = self.sim.cap;
        { let b = &mut self.sim.b; for x in [&mut b.pos_b, &mut b.vel_b, &mut b.en_b, &mut b.counts, &mut b.visible, &mut b.scan] { self.c.free(x); } }
        // Copy the live state one buffer at a time, so the peak stays low.
        let pool = self.frames[0].pool;
        for k in 0..4 {
            let cells = (cap * 3 / 4).clamp(1 << 16, MAX_CELLS).max(m);
            let (len, size) = match k { 0 | 1 => (self.sim.n * v, cap * v), 2 => (self.sim.n * 4, cap * 4), _ => ((m + 4) * 4, (cells + 4) * 4) };
            if k == 2 && !en { continue; }
            let new = match self.c.buffer(size, Heap::Device) {
                Ok(b) => b,
                Err(e) => { if k == 0 { cap = old; break; } return Err(e); }
            };
            let src = { let b = &self.sim.b; [&b.pos_a, &b.vel_a, &b.en_a, &b.offsets][k].buf };
            self.c.once(pool, |cb| unsafe { self.c.dev.cmd_copy_buffer(cb, src, new.buf, &[vk::BufferCopy { src_offset: 0, dst_offset: 0, size: len }]) })?;
            let b = &mut self.sim.b;
            let dst = match k { 0 => &mut b.pos_a, 1 => &mut b.vel_a, 2 => &mut b.en_a, _ => &mut b.offsets };
            self.c.free(dst);
            *dst = new;
        }
        let cells = (cap * 3 / 4).clamp(1 << 16, MAX_CELLS).max(m);
        let (c, b) = (&self.c, &mut self.sim.b);
        b.pos_b = c.buffer(cap * v, Heap::Device)?;
        b.vel_b = c.buffer(cap * v, Heap::Device)?;
        if en { b.en_b = c.buffer(cap * 4, Heap::Device)?; }
        b.counts = c.buffer((cells + 4) * 4, Heap::Device)?;
        b.visible = c.buffer(cap * 4, Heap::Device)?;
        b.scan = c.buffer((cells / 1024 + 4096) * 4 * 2, Heap::Device)?;
        let counts = b.counts.buf;
        self.c.once(pool, |cb| unsafe { self.c.dev.cmd_fill_buffer(cb, counts, 0, vk::WHOLE_SIZE, 0) })?;
        self.sim.cap = cap;
        self.sim.cell_cap = cells;
        Ok(())
    }

    pub fn start_auto(&mut self) -> Result<(), String> {
        self.sim.auto = Auto::Seek(0);
        self.sim.settle = 0;
        self.sim.measured = false;
        self.sim.rate = 4e7;
        self.sim.st = Stats::default();
        let first = if self.sim.p.d3 { 1_000_000 } else { 2_000_000 };
        self.reset(first)
    }

    /// Records as much simulation as fits the frame's time budget. A long step carries over to later frames,
    /// so the window stays responsive at any particle count.
    pub fn record_sim(&mut self, mouse: &Mouse) {
        let cb = self.frames[self.fi].cb;
        self.write_matrix();
        let s = &self.sim;
        let target = 1000.0 / s.p.target_fps as f64;
        let mut ms = (target * 0.97 - s.st.render_ms).max(target * 0.3);
        let rate = if s.measured { s.rate } else { s.rate * 0.5 };
        for slot in 0..self.sim.p.steps_per_frame as usize {
            if self.sim.step.is_none() {
                if slot > 0 && ms < self.sim.step_ms() * 0.5 { break; }
                if self.sim.n == 0 { break; }
                self.begin_step(mouse);
            }
            let st = self.sim.step.as_ref().unwrap();
            let (g, spec, next, n, spawn, kill, cur) = (st.g, st.spec, st.next, st.n, st.spawn, st.kill, st.cursor);
            let f = &self.frames[self.fi];
            f.globals.write(slot * SLOT_SIZE, &[g]);
            let ga = f.globals.addr + (slot * SLOT_SIZE) as u64;
            let left = self.sim.pairs_to(n, n) - self.sim.pairs_to(cur, n);
            let avail = ((ms - self.sim.st.finish_ms).max(1.0)) * rate;
            // Finish the step if it nearly fits; otherwise do what the budget allows.
            let end = if left <= avail * 1.15 { n } else { self.sim.advance(cur, n, avail) };
            let pairs = self.sim.pairs_to(end, n) - self.sim.pairs_to(cur, n);
            let name = self.variant("force.comp");
            let pipe = self.pipe(&name, &spec, self.sim.sg);
            let t0 = self.stamp();
            self.run(cb, pipe, Pc { g: ga, a: cur as u32, b: end as u32, ..Default::default() }, end - cur, 64);
            self.c.barrier(cb);
            let t1 = self.stamp();
            self.frames[self.fi].meta.segs.push((t0, t1, pairs));
            ms -= pairs / rate;
            if end < n { self.sim.step.as_mut().unwrap().cursor = end; break; }
            let pipes = self.finish_pipes(next.s);
            self.record_finish(cb, ga, &next, &pipes, n, spawn);
            let t2 = self.stamp();
            ms -= self.sim.st.finish_ms;
            let s = &mut self.sim;
            s.step = None;
            s.lay = next;
            s.n = if s.p.energy { n + spawn } else { n + spawn - kill };
            s.spawned += spawn;
            s.steps_total += 1;
            let m = &mut self.frames[self.fi].meta;
            m.finishes.push((t1, t2));
            m.step_done = true;
            m.spawned = self.sim.spawned;
            m.n = self.sim.n;
            m.steps += 1;
        }
    }

    /// Finds the centre of the clump near `at` (world units), or along the view ray when `ray` is given.
    pub fn record_track(&mut self, at: [f32; 3], ray: Option<[f32; 3]>) {
        if self.sim.n == 0 { return; }
        let name = if self.sim.p.d3 { "track.comp_3" } else { "track.comp" };
        let (p0, p1) = (self.pipe(name, &[0], 0), self.pipe(name, &[1], 0));
        let mut g = self.sim.globals();
        g.eye = at;
        g.grav = ray.unwrap_or([0.0; 3]);
        let f = &self.frames[self.fi];
        let off = (RENDER_SLOT - 1) * SLOT_SIZE;         // a slot no step uses
        f.globals.write(off, &[g]);
        let ga = f.globals.addr + off as u64;
        let cb = f.cb;
        self.c.barrier(cb);
        unsafe { self.c.dev.cmd_fill_buffer(cb, self.sim.b.state.buf, 64, 64, u32::MAX as u32) };
        self.c.barrier(cb);
        if ray.is_some() {
            self.run(cb, p0, Pc { g: ga, b: self.sim.n as u32, ..Default::default() }, self.sim.n, 64);
            self.c.barrier(cb);
        }
        self.run(cb, p1, Pc { g: ga, c: ray.is_some() as u32, ..Default::default() }, 1, 1);
        self.c.barrier(cb);
    }

    fn write_matrix(&mut self) {
        // The GPU may still be reading the other copy.
        self.sim.b.matrix.swap(0, 1);
        let p = &self.sim.p;
        let mut m = [0f32; 32 * 32];
        for i in 0..p.types { for j in 0..p.types { m[i * 32 + j] = p.matrix[i * p.types + j]; } }
        self.sim.b.matrix[0].write(0, &m);
        let a = self.sim.b.matrix[0].addr;
        if let Some(s) = &mut self.sim.step { s.g.matrix = a; }
    }

    pub fn render_begin(&mut self) { let t = self.stamp(); self.frames[self.fi].meta.render = Some((t, t)); }

    /// Copies results out and submits.
    pub fn end_frame(&mut self, wait: Option<vk::Semaphore>, signal: Option<vk::Semaphore>) -> Result<(), String> {
        let t = self.stamp();
        let f = &mut self.frames[self.fi];
        if let Some(r) = &mut f.meta.render { r.1 = t; }
        if let Some(r) = &mut f.meta.whole { r.1 = t; }
        let b = &self.sim.b;
        self.c.barrier(f.cb);
        unsafe {
            let d = &self.c.dev;
            if b.state.size > 0 {
                d.cmd_copy_buffer(f.cb, b.state.buf, f.readback.buf, &[vk::BufferCopy { src_offset: 0, dst_offset: 0, size: 16 }]);
                d.cmd_copy_buffer(f.cb, b.state.buf, f.readback.buf, &[vk::BufferCopy { src_offset: 64, dst_offset: 5000, size: 32 }]);
                d.cmd_copy_buffer(f.cb, b.draw_args.buf, f.readback.buf, &[vk::BufferCopy { src_offset: 0, dst_offset: 32, size: 16 }]);
                d.cmd_copy_buffer(f.cb, b.work.buf, f.readback.buf, &[vk::BufferCopy { src_offset: 0, dst_offset: 64, size: BUCKETS as u64 * 4 }]);
            }
            self.c.barrier(f.cb);
            d.end_command_buffer(f.cb).map_err(|x| format!("{x:?}"))?;
            d.reset_fences(&[f.fence]).map_err(|x| format!("{x:?}"))?;
            let cbs = [vk::CommandBufferSubmitInfo::default().command_buffer(f.cb)];
            let w: Vec<_> = wait.into_iter().map(|s| vk::SemaphoreSubmitInfo::default().semaphore(s).stage_mask(vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT)).collect();
            let s: Vec<_> = signal.into_iter().map(|s| vk::SemaphoreSubmitInfo::default().semaphore(s).stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)).collect();
            d.queue_submit2(self.c.queue, &[vk::SubmitInfo2::default().command_buffer_infos(&cbs).wait_semaphore_infos(&w).signal_semaphore_infos(&s)], f.fence)
                .map_err(|x| format!("The GPU stopped responding ({x:?})"))
        }
    }

    // ---- walls: a coarse grid lists the walls near each cell, so cost doesn't grow with maze size ----
    pub fn upload_walls(&mut self) -> Result<(), String> {
        let s = &self.sim;
        let w = s.p.walls();
        let g = 256usize;
        let ax = s.p.aspect;
        let (cw, ch) = (ax / g as f32, 1.0 / g as f32);
        let margin = (s.p.wall_tol + wall_reach(s.p.wall_tol)) / s.lay.u * 1.5 + 1e-4;      // slack: the world may shrink before the next rebuild
        let mut cells: Vec<Vec<u32>> = vec![vec![]; g * g];
        let mut mark = |x0: f32, y0: f32, x1: f32, y1: f32, i: u32| {
            let c = |v: f32, k: f32| ((v / k) as i32).clamp(0, g as i32 - 1) as usize;
            for y in c(y0.min(y1) - margin, ch)..=c(y0.max(y1) + margin, ch) { for x in c(x0.min(x1) - margin, cw)..=c(x0.max(x1) + margin, cw) {
                let v = &mut cells[y * g + x];
                if v.last() != Some(&i) { v.push(i); }
            } }
        };
        for (i, q) in w.iter().enumerate() {
            let k = 64;
            let at = |t: f32| if q[7] < 0.5 { (q[0] + (q[2] - q[0]) * t, q[1] + (q[3] - q[1]) * t) } else {
                let a = q[4] + (q[5] - q[4]) * t; (q[0] + q[2] * a.cos(), q[1] + q[2] * a.sin()) };
            for j in 0..k { let (a, b) = (at(j as f32 / k as f32), at((j + 1) as f32 / k as f32)); mark(a.0, a.1, b.0, b.1, i as u32); }
        }
        let mut off = vec![0u32];
        let mut idx: Vec<u32> = vec![];
        for c in &cells { idx.extend(c); off.push(idx.len() as u32); }
        self.wait_idle();
        let b = &mut self.sim.b;
        for x in [&mut b.walls, &mut b.wall_off, &mut b.wall_idx] { self.c.free(x); }
        b.walls = self.c.buffer((w.len() * 32) as u64, Heap::Upload)?;
        b.wall_off = self.c.buffer((off.len() * 4) as u64, Heap::Upload)?;
        b.wall_idx = self.c.buffer((idx.len() * 4) as u64, Heap::Upload)?;
        b.walls.write(0, &w); b.wall_off.write(0, &off); b.wall_idx.write(0, &idx);
        self.wall_n = (w.len() as u32, g as u32, self.sim.lay.u);
        let tol = self.sim.p.wall_tol;
        // A step in progress keeps pointers to the old buffers.
        let (n, g) = (self.wall_n.0, self.wall_n.1);
        let (a0, a1, a2) = (self.sim.b.walls.addr, self.sim.b.wall_off.addr, self.sim.b.wall_idx.addr);
        if let Some(st) = &mut self.sim.step { st.g.walls = a0; st.g.wall_off = a1; st.g.wall_idx = a2; st.g.wall_count = n; st.g.wall_g = g; st.g.wall_tol = tol; st.g.wall_reach = wall_reach(tol); st.spec[3] = (n > 0) as u32; }
        Ok(())
    }
    pub fn set_wall_info(&self, g: &mut Globals) { g.wall_count = self.wall_n.0; g.wall_g = self.wall_n.1; }
    /// Rebuild the wall grid if the world has shrunk enough to use up its margin.
    pub fn refresh_walls(&mut self) -> Result<(), String> {
        if self.wall_n.0 > 0 && self.sim.lay.u < self.wall_n.2 * 0.75 { self.upload_walls()?; }
        Ok(())
    }

    fn upload_init_data(&mut self) -> Result<(), String> {
        let s = &self.sim;
        let p = &s.p;
        let mut r = Rng::new(p.seed);
        let nt = p.regular_types();
        let data: Vec<u32> = match p.init {
            Init::Clusters => (0..p.clusters).flat_map(|_| {
                let (cx, cy) = (r.f(), r.f());
                let mut sd = || (r.range(-0.3, 0.3) + 1.0) * 0.5 * 0.29 + 0.01;
                [cx, cy, sd(), sd()]
            }).map(f32::to_bits).collect(),
            Init::Cppn => { let h = p.cppn_hidden as usize; (0..3 * h + h * nt + nt).map(|_| r.range(-2.0, 2.0).to_bits()).collect() }
            Init::Siren => {
                let (h, l) = (p.siren_hidden as usize, p.siren_layers as usize);
                let k = (6.0 / h as f32).sqrt() / p.siren_omega.max(0.1);
                let mut v: Vec<f32> = (0..3 * h).map(|_| r.range(-0.5, 0.5)).collect();
                v.extend((0..(l - 1) * (h * h + h) + h * nt + nt).map(|_| r.range(-k, k)));
                v.into_iter().map(f32::to_bits).collect()
            }
            Init::Picture => s.picture.as_ref().map(|q| q.px.clone()).unwrap_or_default(),
            _ => vec![],
        };
        self.c.free(&mut self.sim.b.init_data);
        self.sim.b.init_data = self.c.buffer(data.len() as u64 * 4, Heap::Upload)?;
        self.sim.b.init_data.write(0, &data);
        Ok(())
    }

    // ---- snapshots ----
    fn stage(&self, s: &Snapshot) -> Result<(Buf, [u64; 3]), String> {
        let b = self.c.buffer((s.pos.len() + s.vel.len() + s.en.len()) as u64 * 4, Heap::Upload)?;
        b.write(0, &s.pos); b.write(s.pos.len() * 4, &s.vel); b.write((s.pos.len() + s.vel.len()) * 4, &s.en);
        Ok((b, [s.pos.len() as u64 * 4, s.vel.len() as u64 * 4, s.en.len() as u64 * 4]))
    }
    pub fn read_buf(&self, src: vk::Buffer, words: usize) -> Result<Vec<u32>, String> {
        let mut rb = self.c.buffer(words as u64 * 4, Heap::Readback)?;
        self.c.once(self.frames[0].pool, |cb| unsafe {
            self.c.barrier(cb);
            self.c.dev.cmd_copy_buffer(cb, src, rb.buf, &[vk::BufferCopy { src_offset: 0, dst_offset: 0, size: words as u64 * 4 }]) })?;
        let v = rb.read(0, words);
        self.c.free(&mut rb);
        Ok(v)
    }
    pub fn snapshot(&mut self) -> Result<Snapshot, String> {
        self.wait_idle();
        self.refresh_cost()?;
        let s = &self.sim;
        let (n, d) = (s.st.alive as usize, if s.p.d3 { 3 } else { 2 });
        Ok(Snapshot { nominal: s.nominal, pos: self.read_buf(s.b.pos_a.buf, n * d)?, vel: self.read_buf(s.b.vel_a.buf, n * d)?,
            en: if s.p.energy { self.read_buf(s.b.en_a.buf, n)? } else { vec![] } })
    }
    pub fn load_snapshot(&mut self, p: Params, s: &Snapshot) -> Result<(), String> {
        self.set_mode(p);
        self.sim.auto = Auto::Off;
        let n = (s.pos.len() / if self.sim.p.d3 { 3 } else { 2 }) as u64;
        if n > self.vram_limit() { return Err(format!("this snapshot has {n} particles, more than free VRAM allows")); }
        self.start(n, Some(s))
    }
    /// Installs new settings. Buffers depend on the mode, so they are dropped when it changes.
    pub fn set_mode(&mut self, p: Params) {
        self.wait_idle();
        let s = &mut self.sim;
        if s.p.d3 != p.d3 || s.p.energy != p.energy { for b in s.b.all() { self.c.free(b); } s.cap = 0; }
        s.p = p;
        s.p.sanitize();
        s.step = None;
        s.n = 0;
        s.epoch += 1;
        s.measured = false;
    }
}

pub struct Snapshot { pub nominal: f64, pub pos: Vec<u32>, pub vel: Vec<u32>, pub en: Vec<u32> }
