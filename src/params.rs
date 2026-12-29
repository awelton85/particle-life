//! User-facing settings, presets, random matrices and config files.
use serde::{Deserialize, Serialize};

pub const MAX_TYPES: usize = 20;

#[derive(Clone, Copy, PartialEq, Serialize, Deserialize, Debug)]
pub enum Env { Void, Gradient, Bridge, Rings, Maze, CircularMaze, MaxwellDaemon, Funnel }
impl Env {
    pub const ALL: [(Env, &'static str); 8] = [(Env::Void, "the void"), (Env::Gradient, "gradient"), (Env::Bridge, "bridge"), (Env::Rings, "rings"),
        (Env::Maze, "maze"), (Env::CircularMaze, "circular maze"), (Env::MaxwellDaemon, "maxwell daemon"), (Env::Funnel, "funnel")];
}
#[derive(Clone, Copy, PartialEq, Serialize, Deserialize, Debug)]
pub enum Init { Uniform, Center, Ring, Bands, Clusters, Cppn, Siren, Picture }
impl Init {
    pub const ALL: [(Init, &'static str); 8] = [(Init::Uniform, "uniform"), (Init::Center, "center"), (Init::Ring, "ring"), (Init::Bands, "bands"),
        (Init::Clusters, "clusters"), (Init::Cppn, "cppn"), (Init::Siren, "siren"), (Init::Picture, "image / text")];
}
#[derive(Clone, Copy, PartialEq, Serialize, Deserialize, Debug)]
pub enum Dist { Uniform, Sparse, Binary, Positive, Negative }
impl Dist {
    pub const ALL: [(Dist, &'static str); 5] = [(Dist::Uniform, "Uniform [-1, 1]"), (Dist::Sparse, "Sparse (-1, 0, 1)"), (Dist::Binary, "Binary (-1 or 1)"),
        (Dist::Positive, "Positive [0, 1]"), (Dist::Negative, "Negative [-1, 0]")];
}

#[derive(Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct Params {
    // Fixed when a simulation starts
    pub d3: bool,
    pub energy: bool,
    // Size
    pub particles: u64,
    pub auto: bool,
    pub target_fps: f32,
    pub density: f32,       // particles per unit area (2D); the site's default is 10240
    pub density3: f32,      // particles per unit volume (3D)
    pub aspect: f32,
    pub aspect_z: f32,
    // Physics
    pub types: usize,
    pub rmax: f32,
    pub beta: f32,
    pub friction: f32,
    pub force: f32,
    pub dt: f32,
    pub temperature: f32,
    pub gravity: [f32; 3],
    pub wrap: bool,
    pub steps_per_frame: u32,
    pub matrix: Vec<f32>,   // types x types, row = particle being pushed
    pub dist: Dist,
    pub seed: u32,
    // Energy
    pub e_rate: f32,
    pub e_threshold: f32,
    pub e_init: f32,
    pub food_types: usize,
    pub food_fraction: f32,
    pub e_transfer: f32,
    pub e_radius: f32,
    pub e_scale: bool,      // slow environment energy in larger worlds, where every journey is longer
    // Environment
    pub env: Env,
    pub env_seed: u32,
    pub boost: f32,
    pub poison: f32,
    pub grad_min: f32,
    pub grad_max: f32,
    pub opening: f32,
    pub gaps: u32,
    pub boost_width: f32,
    pub center_radius: f32,
    pub ring_width: f32,
    pub rings: u32,
    pub sectors: u32,
    pub maze_cells: u32,
    pub boost_start: f32,
    pub wall_tol: f32,
    pub user_walls: Vec<[f32; 4]>,
    // Start layout
    pub init: Init,
    pub spread: f32,
    pub ring_r: f32,
    pub ring_thick: f32,
    pub clusters: u32,
    pub cppn_hidden: u32,
    pub siren_hidden: u32,
    pub siren_layers: u32,
    pub siren_omega: f32,
    // Look
    pub psize: f32,
    pub softness: f32,
    pub opacity: f32,
    pub exposure: f32,
    pub auto_exposure: bool,
    pub bloom: f32,
    pub shape: u32,
    pub additive: bool,
    pub isolation: bool,
    pub background: usize,
    pub palette: usize,
    pub custom_colors: Option<Vec<[f32; 3]>>,
    pub show_food_links: bool,
}
impl Default for Params {
    fn default() -> Self {
        let mut p = Params {
            d3: false, energy: false, particles: 1_000_000, auto: true, target_fps: 30.0, density: 10240.0, density3: 16384.0, aspect: 1.78, aspect_z: 1.0,
            types: 6, rmax: 0.1, beta: 0.03, friction: 15.0, force: 0.05, dt: 0.02, temperature: 0.0, gravity: [0.0; 3], wrap: true, steps_per_frame: 1,
            matrix: vec![], dist: Dist::Uniform, seed: 1,
            e_rate: 0.0, e_threshold: 0.01, e_init: 1.0, food_types: 0, food_fraction: 0.05, e_transfer: 0.5, e_radius: 0.05, e_scale: true,
            env: Env::Void, env_seed: 1, boost: 0.0, poison: 0.0, grad_min: -0.5, grad_max: 1.0, opening: 0.15, gaps: 5, boost_width: 1.0,
            center_radius: 0.15, ring_width: 0.1, rings: 1, sectors: 12, maze_cells: 4, boost_start: 1.5, wall_tol: 0.02, user_walls: vec![],
            init: Init::Uniform, spread: 0.15, ring_r: 0.25, ring_thick: 0.04, clusters: 6, cppn_hidden: 8, siren_hidden: 16, siren_layers: 3, siren_omega: 30.0,
            psize: 0.004, softness: 0.5, opacity: 1.0, exposure: 1.0, auto_exposure: true, bloom: 0.3, shape: 0, additive: true, isolation: true,
            background: 0, palette: 0, custom_colors: None, show_food_links: true,
        };
        p.new_matrix();
        p
    }
}

pub struct Rng(pub u32);
impl Rng {
    pub fn new(seed: u32) -> Self { Rng(seed) }
    pub fn f(&mut self) -> f32 {                 // mulberry32, as on the site
        self.0 = self.0.wrapping_add(0x6D2B79F5);
        let s = self.0;
        let mut t = (s ^ (s >> 15)).wrapping_mul(1 | s);
        t = t.wrapping_add((t ^ (t >> 7)).wrapping_mul(61 | t)) ^ t;
        (((t ^ (t >> 14)) >> 8) as f32) / 16777216.0
    }
    pub fn range(&mut self, a: f32, b: f32) -> f32 { a + (b - a) * self.f() }
}
pub fn time_seed() -> u32 {
    let n = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos();
    (n ^ (n >> 32)) as u32
}

impl Params {
    pub fn new_matrix(&mut self) {
        let mut r = Rng::new(self.seed ^ 0x9E37);
        self.matrix = (0..self.types * self.types).map(|_| {
            let v = r.f();
            match self.dist {
                Dist::Uniform => v * 2.0 - 1.0,
                Dist::Binary => if v < 0.5 { -1.0 } else { 1.0 },
                Dist::Positive => v,
                Dist::Negative => -v,
                Dist::Sparse => {
                    let (m, n) = (r.f(), (r.f() - 0.5) * 0.2);
                    if m < 0.33 { -1.0 + n.abs() } else if m < 0.66 { n } else { 1.0 - n.abs() }
                }
            }
        }).collect();
    }
    /// Changes the number of types, keeping the existing part of the matrix.
    pub fn set_types(&mut self, n: usize) {
        let old = std::mem::take(&mut self.matrix);
        let o = self.types;
        self.types = n.clamp(1, MAX_TYPES);
        self.new_matrix();
        for i in 0..self.types.min(o) { for j in 0..self.types.min(o) { self.matrix[i * self.types + j] = old[i * o + j]; } }
        self.food_types = self.food_types.min(self.types - 1);
    }
    /// Repairs anything out of range, e.g. from a hand-edited file.
    pub fn sanitize(&mut self) {
        self.types = self.types.clamp(1, MAX_TYPES);
        if self.matrix.len() != self.types * self.types { self.new_matrix(); }
        for v in &mut self.matrix { if !v.is_finite() { *v = 0.0; } }
        self.food_types = if self.energy { self.food_types.min(self.types - 1) } else { 0 };
        self.particles = self.particles.max(1000);
        let c = |v: &mut f32, a: f32, b: f32| *v = if v.is_finite() { v.clamp(a, b) } else { a };
        c(&mut self.density, 10.0, 1e6); c(&mut self.density3, 10.0, 1e7); c(&mut self.rmax, 0.005, 0.5);
        self.beta = self.beta.clamp(0.0005, self.rmax * 0.95);
        c(&mut self.dt, 0.0005, 0.1); c(&mut self.aspect, 0.25, 8.0); c(&mut self.aspect_z, 0.05, 4.0); c(&mut self.target_fps, 10.0, 240.0);
        c(&mut self.psize, 0.0001, 0.05); c(&mut self.wall_tol, 0.001, 0.2);
        self.steps_per_frame = self.steps_per_frame.clamp(1, 32);
        self.maze_cells = self.maze_cells.clamp(2, 64); self.rings = self.rings.clamp(1, 32); self.sectors = self.sectors.clamp(3, 96); self.gaps = self.gaps.min(64);
        self.clusters = self.clusters.clamp(1, 1024); self.cppn_hidden = self.cppn_hidden.clamp(2, 64); self.siren_hidden = self.siren_hidden.clamp(2, 64); self.siren_layers = self.siren_layers.clamp(1, 8);
        self.palette = self.palette.min(PALETTES.len() - 1); self.background = self.background.min(BACKGROUNDS.len() - 1);
        if self.d3 { self.env = Env::Void; self.user_walls.clear(); }
    }
    pub fn regular_types(&self) -> usize { self.types - if self.energy { self.food_types } else { 0 } }
    /// World height for n particles at the chosen density.
    pub fn unit(&self, n: u64) -> f32 {
        if self.d3 { (n as f64 / (self.density3 as f64 * self.aspect as f64 * self.aspect_z as f64)).cbrt() as f32 }
        else { (n as f64 / (self.density as f64 * self.aspect as f64)).sqrt() as f32 }
    }
    /// An open wrapping world is drawn centred on the camera, so it has no visible edge.
    pub fn seamless(&self, walls: u32) -> bool { self.wrap && !self.d3 && self.env == Env::Void && walls == 0 }
    /// Multiplier on energy rates in an environment, for a world of height u. The site's worlds hold about 16384 particles.
    pub fn energy_pace(&self, u: f32) -> f32 {
        if self.env == Env::Void || !self.e_scale { 1.0 } else { ((16384.0 / (10240.0 * self.aspect)).sqrt() / u.max(1e-3)).min(1.0) }
    }
    pub fn mean_neighbours(&self) -> f32 {
        let r = self.rmax;
        if self.d3 { self.density3 * 4.18879 * r * r * r } else { self.density * std::f32::consts::PI * r * r }
    }
    pub fn color(&self, i: usize) -> [f32; 3] {
        if let Some(c) = &self.custom_colors { if !c.is_empty() { return c[i % c.len()]; } }
        PALETTES[self.palette].1[i % 20]
    }

    /// The site's settings for each environment.
    pub fn apply_env(&mut self, env: Env) {
        let d = Params::default();
        self.env = env;
        self.gravity = [0.0; 3];
        self.wrap = matches!(env, Env::Void | Env::Rings | Env::CircularMaze);
        self.aspect = match env { Env::Void => d.aspect, Env::Maze => 2.0, _ => 1.0 };
        self.boost = 0.0; self.poison = 0.0; self.wall_tol = 0.02; self.e_rate = -0.1;
        match env {
            Env::Void => self.e_rate = 0.0,
            Env::Gradient => { self.grad_min = -0.5; self.grad_max = 1.0; }
            Env::Bridge => { self.gravity[1] = -1.0; self.e_rate = -0.2; self.opening = 0.1; self.gaps = 5; self.boost_width = 1.0; self.boost = 0.15; }
            Env::Rings => { self.center_radius = 0.15; self.ring_width = 0.1; self.rings = 1; self.boost = 0.05; self.poison = -0.2; }
            Env::Maze => { self.e_rate = -0.2; self.maze_cells = 4; self.boost = 0.1; self.boost_start = 1.5; }
            Env::CircularMaze => { self.e_rate = -0.2; self.rings = 8; self.sectors = 12; self.boost = 0.2; self.wall_tol = 0.01; }
            Env::MaxwellDaemon => { self.opening = 0.15; self.boost = 0.3; self.poison = 0.4; self.wall_tol = 0.01; }
            Env::Funnel => { self.gravity[1] = -2.0; self.poison = 0.2; self.wall_tol = 0.03; }
        }
    }

    /// Walls in unit-world coordinates (height 1). [x0 y0 x1 y1 | 0 0 _ 0] or [cx cy r _ | a0 a1 _ 1].
    pub fn walls(&self) -> Vec<[f32; 8]> {
        let line = |a: f32, b: f32, c: f32, d: f32| [a, b, c, d, 0.0, 0.0, 0.0, 0.0];
        let ax = self.aspect;
        let mut w: Vec<[f32; 8]> = vec![];
        match self.env {
            Env::Void | Env::Gradient | Env::Rings => {}
            Env::Bridge => {
                let half = ax * self.opening * 0.5;
                let mut x = 0.0;
                for g in 0..self.gaps { let c = ax * (g + 1) as f32 / (self.gaps + 1) as f32; w.push(line(x, 0.5, c - half, 0.5)); x = c + half; }
                w.push(line(x, 0.5, ax, 0.5));
            }
            Env::MaxwellDaemon => {
                let h = self.opening * 0.5;
                w.push(line(ax * 0.5, 0.0, ax * 0.5, 0.5 - h)); w.push(line(ax * 0.5, 0.5 + h, ax * 0.5, 1.0));
            }
            Env::Funnel => {
                let crit = 0.02 + 0.48 * 0.2f32.powf(2.5);
                let y = |n: f32| (2.0 / 3.0) * ((n - 0.02) / 0.48).max(0.0).powf(0.25);
                for s in [-1.0f32, 1.0] { for i in 0..100 {
                    let n = |k: i32| 0.5 + (crit - 0.5) * k as f32 / 100.0;
                    let (a, b) = (n(i), n(i + 1));
                    w.push(line(ax * (0.5 + s * a), y(a), ax * (0.5 + s * b), y(b)));
                } }
            }
            Env::Maze => {
                let n = self.maze_cells as usize;
                let c = 1.0 / n as f32;
                let mut all = vec![];
                for y in 0..n { for x in 0..n {
                    let i = y * n + x;
                    let (xf, yf) = (x as f32, y as f32);
                    if x + 1 < n { all.push((i, i + 1, line(0.5 + (xf + 1.0) * c, yf * c, 0.5 + (xf + 1.0) * c, (yf + 1.0) * c))); }
                    if y + 1 < n { all.push((i, i + n, line(0.5 + xf * c, (yf + 1.0) * c, 0.5 + (xf + 1.0) * c, (yf + 1.0) * c))); }
                } }
                w.extend(kruskal(all, n * n, self.env_seed));
            }
            Env::CircularMaze => {
                let (nr, ns) = (self.rings as usize, self.sectors as usize);
                let (r0, r1) = (0.1f32, 0.45f32);
                let (dr, da) = ((r1 - r0) / nr as f32, std::f32::consts::TAU / ns as f32);
                let (cx, cy) = (ax * 0.5, 0.5);
                let mut all = vec![];
                for r in 0..nr { for s in 0..ns {
                    let i = r * ns + s;
                    if r + 1 < nr { all.push((i, i + ns, [cx, cy, r0 + (r + 1) as f32 * dr, 0.0, s as f32 * da, (s + 1) as f32 * da, 0.0, 1.0])); }
                    let (sn, cs) = ((s + 1) as f32 * da).sin_cos();
                    let (a, b) = (r0 + r as f32 * dr, r0 + (r + 1) as f32 * dr);
                    all.push((i, r * ns + (s + 1) % ns, line(cx + a * cs, cy + a * sn, cx + b * cs, cy + b * sn)));
                } }
                w.extend(kruskal(all, nr * ns, self.env_seed));
            }
        }
        w.extend(self.user_walls.iter().map(|u| line(u[0], u[1], u[2], u[3])));
        w
    }
}

/// Knocks down random walls until every cell is reachable; returns the walls left standing.
fn kruskal(mut all: Vec<(usize, usize, [f32; 8])>, cells: usize, seed: u32) -> Vec<[f32; 8]> {
    let mut r = Rng::new(seed);
    for i in (1..all.len()).rev() { let j = (r.f() * (i + 1) as f32) as usize; all.swap(i, j.min(i)); }
    let mut parent: Vec<usize> = (0..cells).collect();
    fn find(p: &mut [usize], mut x: usize) -> usize { while p[x] != x { p[x] = p[p[x]]; x = p[x]; } x }
    all.into_iter().filter_map(|(a, b, w)| {
        let (a, b) = (find(&mut parent, a), find(&mut parent, b));
        if a != b { parent[b] = a; None } else { Some(w) }
    }).collect()
}

pub fn save(p: &Params, path: &std::path::Path) -> Result<(), String> {
    std::fs::write(path, serde_json::to_string_pretty(p).map_err(|e| e.to_string())?).map_err(|e| e.to_string())
}
/// Loads this program's .json, or a .yaml exported from najarro.science/pl.
pub fn load(path: &std::path::Path) -> Result<Params, String> {
    let s = std::fs::read_to_string(path).map_err(|e| e.to_string())?;
    let mut p = if s.trim_start().starts_with('{') { serde_json::from_str(&s).map_err(|e| e.to_string())? } else { from_yaml(&s)? };
    p.sanitize();
    Ok(p)
}
fn from_yaml(s: &str) -> Result<Params, String> {
    let mut kv = std::collections::HashMap::new();
    let mut lists: std::collections::HashMap<String, Vec<Vec<f32>>> = Default::default();
    let mut key = String::new();
    for l in s.lines() {
        let l = l.split('#').next().unwrap().trim_end();
        let t = l.trim();
        if t.is_empty() { continue; }
        if let Some(row) = t.strip_prefix("- [") {
            let v: Result<Vec<f32>, _> = row.trim_end_matches(']').split(',').map(|x| x.trim().parse::<f32>()).collect();
            lists.entry(key.clone()).or_default().push(v.map_err(|_| format!("bad number in {key}"))?);
        } else if let Some((k, v)) = t.split_once(':') { key = k.trim().into(); kv.insert(key.clone(), v.trim().to_string()); }
    }
    if !kv.contains_key("rmax") && !kv.contains_key("n_types") { return Err("not a particle life config".into()); }
    let mut p = Params::default();
    let env = match kv.get("env").map(|s| s.as_str()).unwrap_or("none") {
        "gradient" => Env::Gradient, "bridge" => Env::Bridge, "rings" => Env::Rings, "maze" => Env::Maze,
        "circular_maze" => Env::CircularMaze, "maxwell_daemon" => Env::MaxwellDaemon, "funnel" => Env::Funnel, _ => Env::Void };
    p.apply_env(env);
    let f = |k: &str, d: f32| kv.get(k).and_then(|v| v.parse::<f32>().ok()).unwrap_or(d);
    p.d3 = f("size_z", 0.0) > 0.0;
    p.particles = f("n_particles", 16384.0) as u64;
    p.auto = false;
    p.types = (f("n_types", 6.0) as usize).clamp(1, MAX_TYPES);
    let (sx, sy, sz) = (f("size_x", 1.0).max(0.01), f("size_y", 1.0).max(0.01), f("size_z", 0.0));
    p.aspect = sx / sy;
    if p.d3 { p.aspect_z = sz / sy; p.density3 = p.particles as f32 / (sx * sy * sz); } else { p.density = p.particles as f32 / (sx * sy); }
    p.rmax = f("rmax", p.rmax); p.beta = f("beta", p.beta); p.friction = f("friction", p.friction); p.force = f("force", p.force); p.dt = f("dt", p.dt);
    p.temperature = f("temperature", 0.0);
    p.gravity = [f("gravity_x", 0.0), f("gravity_y", 0.0), f("gravity_z", 0.0)];
    if let Some(w) = kv.get("wrap") { p.wrap = w == "true"; }
    p.e_rate = f("life_energy_rate", 0.0); p.e_threshold = f("life_energy_threshold", 0.01); p.e_init = f("life_energy_init", 1.0);
    p.e_transfer = f("energy_transfer_rate", 0.5); p.e_radius = f("energy_transfer_radius", 0.05);
    let food = f("n_energy_particles", 0.0);
    if food > 0.0 { p.food_types = f("n_energy_types", 1.0) as usize; p.food_fraction = food / p.particles as f32; }
    p.energy = p.e_rate != 0.0 || food > 0.0 || env != Env::Void;
    let es = f("env_seed", -1.0);
    p.env_seed = if es >= 0.0 { es as u32 } else { time_seed() };
    if let Some(m) = lists.get("attraction_matrix") {
        if m.len() != p.types || m.iter().any(|r| r.len() != p.types) { return Err("attraction matrix does not match n_types".into()); }
        p.matrix = m.concat();
    } else { p.new_matrix(); }
    if let Some(c) = lists.get("type_colors") { p.custom_colors = Some(c.iter().filter(|c| c.len() >= 3).map(|c| [c[0], c[1], c[2]]).collect()); }
    Ok(p)
}

pub const BACKGROUNDS: [(&str, [f32; 3]); 3] = [("dark", [0.008, 0.008, 0.016]), ("white", [1.0, 1.0, 1.0]), ("midnight", [0.03, 0.04, 0.12])];

macro_rules! ramp { ($($c:expr),*) => { [$($c),*] } }
type Pal = [[f32; 3]; 20];
const fn cycle<const N: usize>(b: [[f32; 3]; N]) -> Pal {
    // Repeats a short palette, slightly darker each time round.
    let mut o = [[0.0; 3]; 20];
    let mut i = 0;
    while i < 20 { let k = 1.0 - 0.18 * (i / N) as f32; let c = b[i % N]; o[i] = [c[0] * k, c[1] * k, c[2] * k]; i += 1; }
    o
}
pub static PALETTES: [(&str, Pal); 9] = [
    ("Default", [[1.0, 0.39, 0.39], [0.39, 1.0, 0.39], [0.39, 0.39, 1.0], [1.0, 1.0, 0.39], [1.0, 0.39, 1.0], [0.39, 1.0, 1.0], [1.0, 0.6, 0.2], [0.6, 0.2, 1.0],
        [0.2, 0.8, 0.6], [0.9, 0.5, 0.7], [0.7, 0.9, 0.3], [0.5, 0.5, 0.9], [0.9, 0.7, 0.5], [0.4, 0.7, 0.4], [0.8, 0.4, 0.4], [0.6, 0.8, 0.9], [0.9, 0.9, 0.6], [0.7, 0.5, 0.3], [0.5, 0.9, 0.9], [0.9, 0.4, 0.6]]),
    ("Neon", cycle(ramp![[1.0, 0.0, 0.4], [0.0, 1.0, 0.25], [0.0, 0.4, 1.0], [1.0, 0.95, 0.0], [1.0, 0.0, 1.0], [0.0, 1.0, 1.0], [1.0, 0.5, 0.0], [0.5, 0.0, 1.0]])),
    ("Pastel", cycle(ramp![[0.95, 0.6, 0.6], [0.6, 0.95, 0.6], [0.6, 0.6, 0.95], [0.95, 0.95, 0.6], [0.95, 0.6, 0.95], [0.6, 0.95, 0.95], [0.95, 0.8, 0.6], [0.8, 0.6, 0.95]])),
    ("Ocean", cycle(ramp![[0.06, 0.3, 0.75], [0.1, 0.6, 0.85], [0.3, 0.9, 0.85], [0.75, 0.97, 0.9], [0.2, 0.35, 0.95], [0.0, 0.75, 0.6]])),
    ("Sunset", cycle(ramp![[0.95, 0.25, 0.15], [1.0, 0.6, 0.12], [1.0, 0.85, 0.3], [0.75, 0.12, 0.4], [0.45, 0.12, 0.6], [1.0, 0.42, 0.45]])),
    ("Forest", cycle(ramp![[0.15, 0.5, 0.15], [0.5, 0.8, 0.3], [0.85, 0.9, 0.45], [0.1, 0.45, 0.4], [0.6, 0.45, 0.2], [0.35, 0.65, 0.5]])),
    ("Fire", cycle(ramp![[1.0, 0.9, 0.3], [1.0, 0.6, 0.08], [0.95, 0.3, 0.02], [0.65, 0.08, 0.04], [1.0, 0.75, 0.5], [0.85, 0.15, 0.2]])),
    ("Ice", cycle(ramp![[0.9, 0.96, 1.0], [0.55, 0.78, 0.98], [0.25, 0.5, 0.9], [0.65, 0.65, 1.0], [0.4, 0.9, 1.0], [0.18, 0.35, 0.7]])),
    ("Mono", cycle(ramp![[0.95, 0.95, 0.95], [0.5, 0.5, 0.5], [0.75, 0.75, 0.75], [0.3, 0.3, 0.3], [0.62, 0.62, 0.62], [0.4, 0.4, 0.4]])),
];
