//! Command-line testing without a window: benchmarks, physics self-test, still images.
use crate::{params::*, render::*, sim::*, vk::Ctx};

pub struct Args(pub Vec<String>);
impl Args {
    pub fn has(&self, k: &str) -> bool { self.0.iter().any(|a| a == k) }
    pub fn get(&self, k: &str) -> Option<&str> { self.0.iter().position(|a| a == k).and_then(|i| self.0.get(i + 1)).map(|s| s.as_str()) }
    pub fn num<T: std::str::FromStr>(&self, k: &str, d: T) -> T { self.get(k).and_then(|s| s.replace('_', "").parse().ok()).unwrap_or(d) }
}

pub fn params(a: &Args) -> Result<Params, String> {
    let mut p = match a.get("--config") { Some(f) => load(std::path::Path::new(f))?, None => Params::default() };
    if a.has("--3d") { p.d3 = true; }
    if a.has("--energy") { p.energy = true; }
    if let Some(e) = a.get("--env") { p.apply_env(Env::ALL.iter().find(|x| x.1 == e).ok_or("unknown env")?.0); }
    if let Some(e) = a.get("--init") { p.init = Init::ALL.iter().find(|x| x.1 == e).ok_or("unknown init")?.0; }
    if a.has("--food") { p.food_types = 1; }
    if a.has("--opaque") { p.additive = false; }
    p.particles = a.num("--n", p.particles); p.density = a.num("--density", p.density); p.density3 = a.num("--density3", p.density3);
    p.rmax = a.num("--rmax", p.rmax); p.seed = a.num("--seed", p.seed); p.psize = a.num("--psize", p.psize); p.temperature = a.num("--temp", p.temperature);
    p.steps_per_frame = a.num("--spf", p.steps_per_frame); p.target_fps = a.num("--fps", p.target_fps); p.maze_cells = a.num("--maze", p.maze_cells);
    p.e_rate = a.num("--erate", p.e_rate); p.exposure = a.num("--exposure", p.exposure); p.bloom = a.num("--bloom", p.bloom);
    if a.has("--no-wrap") { p.wrap = false; }
    let t = a.num("--types", p.types);
    if t != p.types { p.set_types(t); }
    if a.has("--seed") { p.new_matrix(); }
    p.sanitize();
    Ok(p)
}

pub fn run(a: &Args) -> Result<(), String> {
    let p = params(a)?;
    let mut e = Engine::new(Ctx::new(None)?, p.clone())?;
    if a.has("--selftest") { return selftest(&mut e); }
    println!("{} | free VRAM {:.1} GB | limit {:.0}M particles", e.c.name, e.c.free_vram() as f64 / 1e9, e.vram_limit() as f64 / 1e6);
    let auto = a.has("--auto");
    if auto { e.start_auto()?; } else { e.reset(p.particles)?; }
    let mut r = Renderer::new();
    let mut cam = Camera::default();
    cam.height = a.num("--zoom", cam.height); cam.dist = a.num("--dist", cam.dist);
    cam.x = a.num("--cx", cam.x); cam.y = a.num("--cy", cam.y);
    let frames: u32 = a.num("--frames", 200);
    let (w, h) = (a.num("--w", 1920u32), a.num("--h", 1080u32));
    let off = e.c.image(w, h, TARGET, ash::vk::ImageUsageFlags::COLOR_ATTACHMENT, 1)?;
    let t0 = std::time::Instant::now();
    let secs: f64 = a.num("--secs", 50.0);
    let mut last = t0;
    let (mut worst, mut times) = (0f64, vec![]);
    for i in 0..frames {
        if t0.elapsed().as_secs_f64() > secs { break; }
        e.auto_seek()?;
        e.refresh_walls()?;
        e.begin_frame()?;
        e.record_sim(&Mouse::default());
        r.draw(&mut e, &cam, off.img, off.view, w, h)?;
        e.end_frame(None, None)?;
        let dt = last.elapsed().as_secs_f64() * 1e3;
        last = std::time::Instant::now();
        if i > 10 { times.push(dt); worst = worst.max(dt); }
        if (i + 1) % (frames / 10).max(1) == 0 {
            let s = &e.sim;
            println!("f{:<5} n={:<11} alive={:<11} {:?} steps={} force={:.2}ms sort={:.2}ms draw={:.2}ms gpu={:.2}ms frame={:.2}ms | {:.0} pairs/particle, {:.0} Gpairs/s | grid {}x{}x{} s={}",
                i + 1, s.n, s.st.alive, s.auto, s.steps_total, s.st.force_ms, s.st.finish_ms, s.st.render_ms, s.st.gpu_ms, dt, s.st.pairs / s.n.max(1) as f64, s.st.gpairs, s.lay.grid.w, s.lay.grid.h, s.lay.grid.d, s.lay.s);
        }
    }
    times.sort_by(f64::total_cmp);
    if !times.is_empty() { println!("frame median {:.2}ms, 95% {:.2}ms, worst {:.2}ms, wall {:.1}s", times[times.len() / 2], times[times.len() * 95 / 100], worst, t0.elapsed().as_secs_f64()); }
    if let Some(f) = a.get("--shot") { screenshot(&mut e, &mut r, &cam, w, h, std::path::Path::new(f))?; println!("saved {f}"); }
    Ok(())
}

/// One GPU step against a brute-force f64 evaluation of the original site's formula, over every pair.
fn selftest(e: &mut Engine) -> Result<(), String> {
    let mut fail = false;
    for (d3, wrap, energy, dens, rmax) in [(false, true, false, 10240.0, 0.1), (false, false, false, 10240.0, 0.1), (false, true, true, 2000.0, 0.1), (false, true, false, 40000.0, 0.06),
        (true, true, false, 16384.0, 0.1), (true, false, false, 40000.0, 0.1), (true, true, true, 3000.0, 0.12)] {
        let mut p = Params { d3, wrap, energy, density: dens, density3: dens, rmax, seed: 7, ..Default::default() };
        if energy { p.food_types = 1; p.food_fraction = 0.1; p.e_rate = -0.1; }
        p.gravity = [0.1, -0.2, 0.05];
        p.new_matrix();
        e.set_mode(p.clone());
        e.sim.auto = Auto::Off;
        let n = 12000u64;
        e.reset(n)?;
        let step = |e: &mut Engine| -> Result<(), String> { e.begin_frame()?; e.record_sim(&Mouse::default()); e.end_frame(None, None)?; e.wait_idle(); Ok(()) };
        for _ in 0..40 { step(e)?; }                   // let clumps form first
        while e.sim.progress().is_some() { step(e)?; }
        let d = if d3 { 3 } else { 2 };
        let n = e.snapshot()?.pos.len() / d;
        let read = |e: &Engine, b: &crate::vk::Buf, k: usize| e.read_buf(b.buf, k);
        let (p0, v0) = (read(e, &e.sim.b.pos_a, n * d)?, read(e, &e.sim.b.vel_a, n * d)?);
        let e0 = if energy { read(e, &e.sim.b.en_a, n)? } else { vec![] };
        let (l, r) = (e.sim.world(e.sim.lay.u), e.sim.lay.r as f64);
        step(e)?;
        let (p1, v1) = (read(e, &e.sim.b.pos_b, n * d)?, read(e, &e.sim.b.vel_b, n * d)?);
        let e1 = if energy { read(e, &e.sim.b.en_b, n)? } else { vec![] };
        let bn = p.beta as f64 / r;
        let (mut ev, mut ep, mut ee, mut vmax, mut nb) = (0f64, 0f64, 0f64, 0f64, 0u64);
        let first_e = p.regular_types();
        for i in 0..n {
            let ti = (p0[i * d] & 31) as usize;
            let (mut f, mut gain) = ([0f64; 3], 0.0);
            for j in 0..n {
                if i == j { continue; }
                let mut v = [0f64; 3];
                for k in 0..d {
                    v[k] = (p0[j * d + k] as f64 - p0[i * d + k] as f64) / 4294967296.0;
                    if wrap { v[k] -= v[k].round(); }
                    v[k] *= l[k] as f64;
                }
                let d2 = v[0] * v[0] + v[1] * v[1] + v[2] * v[2];
                if d2 > r * r || d2 < 1e-20 { continue; }
                nb += 1;
                let dist = d2.sqrt();
                let x = dist / r;
                let tj = (p0[j * d] & 31) as usize;
                let a = p.matrix[ti * p.types + tj] as f64;
                let m = if x < bn { x / bn - 1.0 } else { a * (1.0 - (1.0 + bn - 2.0 * x).abs() / (1.0 - bn)) };
                for k in 0..3 { f[k] += v[k] * m / dist; }
                if tj >= first_e && dist <= p.e_radius as f64 { gain += p.e_transfer as f64; }
            }
            if energy && ti < first_e {
                let want = f32::from_bits(e0[i]) as f64 + (gain + p.e_rate as f64) * p.dt as f64;
                if p1[i * d] & 31 == 31 { continue; }
                ee = ee.max((want - f32::from_bits(e1[i]) as f64).abs());
            }
            for k in 0..d {
                let v = (f32::from_bits(v0[i * d + k]) as f64 + (f[k] * p.force as f64 + p.gravity[k] as f64) * p.dt as f64) * (-(p.friction * p.dt) as f64).exp();
                let mut q = p0[i * d + k] as f64 / 4294967296.0 + v * p.dt as f64 / l[k] as f64;
                let mut v = v;
                if wrap { q -= q.floor(); } else if q < 0.0 { q = -q; v = -v; } else if q >= 1.0 { q = 2.0 - q; v = -v; }
                let mut dq = (p1[i * d + k] as f64 / 4294967296.0 - q).abs();
                if wrap { dq = dq.min(1.0 - dq); }
                ep = ep.max(dq * l[k] as f64);
                ev = ev.max((v - f32::from_bits(v1[i * d + k]) as f64).abs());
                vmax = vmax.max(v.abs());
            }
        }
        let ok = ev < vmax * 1e-3 && ep < rmax as f64 * 1e-4 && ee < 1e-4;
        fail |= !ok;
        println!("{} {}D wrap={wrap} energy={energy} density={dens}: {n} particles, {:.0} neighbours each | max error: velocity {ev:.2e} (of {vmax:.2e}), position {ep:.2e}, energy {ee:.2e}",
            if ok { "PASS" } else { "FAIL" }, d, nb as f64 / n as f64);
    }
    if fail { Err("self-test failed".into()) } else { println!("all passed"); Ok(()) }
}
