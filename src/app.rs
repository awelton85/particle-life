//! The window: input, camera, presenting, files.
use crate::{gui::Gui, headless::{self, Args}, params::*, picture, render::*, sim::*, ui::*, vk::*};
use ash::{khr, vk};
use raw_window_handle::{HasDisplayHandle, HasWindowHandle, RawWindowHandle};
use std::{path::{Path, PathBuf}, sync::Arc, time::{Duration, Instant}};
use winit::{application::ApplicationHandler, event::*, event_loop::*, keyboard::{KeyCode, PhysicalKey}, window::*};

pub fn run(a: Args) -> Result<(), String> {
    let el = EventLoop::new().map_err(|e| e.to_string())?;
    el.set_control_flow(ControlFlow::Wait);
    let mut app = App { args: a, win: None, err: None };
    el.run_app(&mut app).map_err(|e| e.to_string())?;
    match app.err { Some(e) => Err(e), None => Ok(()) }
}

struct App { args: Args, win: Option<Win>, err: Option<String> }

struct Swap {
    surf_i: khr::surface::Instance, dev_i: khr::swapchain::Device, surface: vk::SurfaceKHR,
    chain: vk::SwapchainKHR, images: Vec<vk::Image>, views: Vec<vk::ImageView>, done: Vec<vk::Semaphore>, w: u32, h: u32, uncapped: bool, stale: bool,
}

impl Swap {
    fn new(c: &Ctx, w: &Window) -> Result<Swap, String> {
        let RawWindowHandle::Win32(h) = w.window_handle().map_err(|e| e.to_string())?.as_raw() else { return Err("not a Win32 window".into()) };
        let surf_i = khr::surface::Instance::new(&c.entry, &c.inst);
        let win_i = khr::win32_surface::Instance::new(&c.entry, &c.inst);
        let ci = vk::Win32SurfaceCreateInfoKHR::default().hwnd(h.hwnd.get()).hinstance(h.hinstance.map(|x| x.get()).unwrap_or(0));
        let surface = unsafe { win_i.create_win32_surface(&ci, None) }.map_err(|e| format!("window surface: {e:?}"))?;
        if !unsafe { surf_i.get_physical_device_surface_support(c.phys, c.qf, surface) }.unwrap_or(false) { return Err("this GPU can't draw to the window".into()); }
        Ok(Swap { surf_i, dev_i: khr::swapchain::Device::new(&c.inst, &c.dev), surface, chain: vk::SwapchainKHR::null(), images: vec![], views: vec![], done: vec![], w: 0, h: 0, uncapped: false, stale: true })
    }
    fn drop_views(&mut self, c: &Ctx) {
        for v in self.views.drain(..) { unsafe { c.dev.destroy_image_view(v, None) }; }
        for s in self.done.drain(..) { unsafe { c.dev.destroy_semaphore(s, None) }; }
    }
    fn rebuild(&mut self, c: &Ctx, size: (u32, u32)) -> Result<(), String> {
        let er = |e: vk::Result| format!("swapchain: {e:?}");
        unsafe {
            let _ = c.dev.device_wait_idle();
            let caps = self.surf_i.get_physical_device_surface_capabilities(c.phys, self.surface).map_err(er)?;
            let modes = self.surf_i.get_physical_device_surface_present_modes(c.phys, self.surface).map_err(er)?;
            let e = if caps.current_extent.width != u32::MAX { caps.current_extent } else { vk::Extent2D { width: size.0, height: size.1 } };
            (self.w, self.h) = (e.width, e.height);
            if e.width == 0 || e.height == 0 { return Ok(()); }
            // Normally locked to the screen's refresh; "faster than the screen" presents immediately.
            let mode = if self.uncapped && modes.contains(&vk::PresentModeKHR::IMMEDIATE) { vk::PresentModeKHR::IMMEDIATE } else { vk::PresentModeKHR::FIFO };
            let max = if caps.max_image_count == 0 { 8 } else { caps.max_image_count };
            let old = self.chain;
            let ci = vk::SwapchainCreateInfoKHR::default().surface(self.surface).min_image_count((caps.min_image_count + 1).max(3).min(max)).image_format(TARGET)
                .image_color_space(vk::ColorSpaceKHR::SRGB_NONLINEAR).image_extent(e).image_array_layers(1).image_usage(vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::TRANSFER_SRC)
                .pre_transform(caps.current_transform).composite_alpha(vk::CompositeAlphaFlagsKHR::OPAQUE).present_mode(mode).clipped(true).old_swapchain(old);
            self.chain = self.dev_i.create_swapchain(&ci, None).map_err(er)?;
            self.drop_views(c);
            if old != vk::SwapchainKHR::null() { self.dev_i.destroy_swapchain(old, None); }
            self.images = self.dev_i.get_swapchain_images(self.chain).map_err(er)?;
            for &i in &self.images {
                self.views.push(c.dev.create_image_view(&vk::ImageViewCreateInfo::default().image(i).view_type(vk::ImageViewType::TYPE_2D).format(TARGET)
                    .subresource_range(vk::ImageSubresourceRange { aspect_mask: vk::ImageAspectFlags::COLOR, base_mip_level: 0, level_count: 1, base_array_layer: 0, layer_count: 1 }), None).map_err(er)?);
                self.done.push(c.dev.create_semaphore(&vk::SemaphoreCreateInfo::default(), None).map_err(er)?);
            }
        }
        self.stale = false;
        Ok(())
    }
}

#[derive(Default)]
struct Input { pos: [f32; 2], last: [f32; 2], left: bool, pan: bool, orbit: bool, alt: bool, keys: std::collections::HashSet<KeyCode>, click: Option<Instant>, wall: Option<[f32; 4]>, push: [f32; 2] }

/// What the running simulation was last started or built with; differences decide what has to be redone.
#[derive(PartialEq, Clone)]
struct Built { start: Vec<u32>, walls: Vec<u32> }
fn built(p: &Params) -> Built {
    let env = Env::ALL.iter().position(|e| e.0 == p.env).unwrap() as u32;
    let init = Init::ALL.iter().position(|e| e.0 == p.init).unwrap() as u32;
    let mut start = vec![p.types as u32, env, p.food_types as u32, p.food_fraction.to_bits(), p.aspect.to_bits(), p.aspect_z.to_bits(), init];
    start.extend(match p.init {
        Init::Center => vec![p.spread.to_bits()], Init::Ring => vec![p.ring_r.to_bits(), p.ring_thick.to_bits()], Init::Clusters => vec![p.clusters],
        Init::Cppn => vec![p.cppn_hidden], Init::Siren => vec![p.siren_hidden, p.siren_layers, p.siren_omega.to_bits()], _ => vec![] });
    let mut walls = vec![env, p.wall_tol.to_bits(), p.env_seed, p.gaps, p.opening.to_bits(), p.maze_cells, p.sectors, if p.env == Env::CircularMaze { p.rings } else { 0 }];
    walls.extend(p.user_walls.iter().flatten().map(|v| v.to_bits()));
    Built { start, walls }
}

struct Win {
    window: Arc<Window>,
    swap: Swap,
    e: Engine,
    r: Renderer,
    gui: Gui,
    egui: egui_winit::State,
    ui: UiState,
    cam: Camera,
    inp: Input,
    built: Built,
    track_wait: u32,
    last: Instant,
    fps: f32,
    sps: (f32, u64, Instant),
    slow: Instant,
    vram: (f64, f64),
    limits: (u64, u64),
    hidden: bool,
    script: Option<Script>,
}

/// `--script FILE`: plays input through the real event code and saves what the window shows. For testing.
struct Script { lines: std::vec::IntoIter<String>, until: Instant, shot: Option<String>, todo: Vec<(u8, [f32; 2])> }

fn home() -> PathBuf { std::env::current_exe().ok().and_then(|p| p.parent().map(Path::to_path_buf)).unwrap_or_default() }

impl Win {
    fn new(el: &ActiveEventLoop, a: &Args) -> Result<Win, String> {
        let attr = Window::default_attributes().with_title("Particle Life").with_inner_size(winit::dpi::LogicalSize::new(1600.0, 900.0)).with_maximized(!a.has("--window"));
        let window = Arc::new(el.create_window(attr).map_err(|e| e.to_string())?);
        let mut c = Ctx::new(Some(el.display_handle().map_err(|e| e.to_string())?.as_raw()))?;
        let swap = Swap::new(&c, &window)?;
        let gui = Gui::new(&mut c, TARGET)?;
        let mut setup = if a.has("--start") || a.get("--config").is_some() { headless::params(a)? } else { load(&home().join("last_settings.json")).unwrap_or_default() };
        if a.has("--start") { setup.auto = a.has("--auto"); }
        if setup.init == Init::Picture { setup.init = Init::Uniform; }
        let e = Engine::new(c, setup.clone())?;
        let ctx = egui::Context::default();
        ctx.set_theme(egui::Theme::Dark);
        let mut fonts = egui::FontDefinitions::default();
        for f in ["segoeui.ttf", "seguisym.ttf", "arial.ttf"] {
            let Ok(b) = std::fs::read(format!("C:/Windows/Fonts/{f}")) else { continue };
            fonts.font_data.insert(f.into(), Arc::new(egui::FontData::from_owned(b)));
            for fam in [egui::FontFamily::Proportional, egui::FontFamily::Monospace] { fonts.families.entry(fam).or_default().push(f.into()); }
        }
        ctx.set_fonts(fonts);
        ctx.global_style_mut(|s| { s.text_styles.insert(egui::TextStyle::Small, egui::FontId::proportional(11.5)); s.visuals.override_text_color = None; s.spacing.item_spacing.y = 5.0; s.visuals.window_fill = egui::Color32::from_rgb(20, 20, 27); s.visuals.panel_fill = s.visuals.window_fill; });
        let egui = egui_winit::State::new(ctx, egui::ViewportId::ROOT, &window, Some(window.scale_factor() as f32), None, Some(8192));
        let now = Instant::now();
        let mut w = Win { window, swap, e, r: Renderer::new(), gui, egui, built: built(&setup), ui: UiState::new(setup.clone()), cam: Camera::default(), inp: Input::default(),
            track_wait: 0, last: now, fps: 0.0, sps: (0.0, 0, now), slow: now, vram: (0.0, 0.0), limits: (0, 0), hidden: false, script: None };
        if let Some(f) = a.get("--script") {
            let t = std::fs::read_to_string(f).map_err(|e| e.to_string())?;
            w.script = Some(Script { lines: t.lines().map(str::to_string).collect::<Vec<_>>().into_iter(), until: now, shot: None, todo: vec![] });
        }
        w.limits = (w.e.vram_limit(), w.e.vram_limit());
        if a.has("--start") { w.start(setup); }
        w.window.request_redraw();
        Ok(w)
    }

    // ---- starting and files ----
    fn start(&mut self, p: Params) {
        let _ = save(&p, &home().join("last_settings.json"));
        self.ui.setup = p.clone();
        let (auto, n) = (p.auto, p.particles);
        self.e.set_mode(p);
        self.e.sim.auto = Auto::Off;
        let r = if auto { self.e.start_auto() } else { self.e.reset(n) };
        self.started(r);
        if !auto && self.e.sim.n < n { self.ui.say(format!("Only {} particles fit in the free video memory", group(self.e.sim.n))); }
    }
    fn started(&mut self, r: Result<(), String>) {
        self.built = built(&self.e.sim.p);
        self.sps = (0.0, 0, Instant::now());
        self.ui.tracking = false;
        match r {
            Ok(()) => { self.ui.menu = false; self.ui.running = true; self.ui.paused = false; self.home_view(); }
            Err(x) => { self.ui.fail(format!("Couldn't start: {x}")); self.ui.menu = true; self.ui.running = false; self.e.sim.n = 0; }
        }
    }
    /// Same settings and particle count, fresh start layout. Keeps the view.
    fn restart(&mut self) {
        let (cam, n) = (self.cam, self.nominal());
        let paused = self.ui.paused;
        if matches!(self.e.sim.auto, Auto::Seek(_)) { let r = self.e.start_auto(); self.started(r); } else { let r = self.e.reset(n); self.started(r); }
        self.ui.paused = paused;
        self.cam = cam;
    }
    fn nominal(&self) -> u64 { if self.e.sim.p.energy { self.e.sim.nominal() } else { self.e.sim.n } }
    fn home_view(&mut self) {
        self.cam = Camera::default();
        let s = self.window.inner_size();
        let (vw, ax) = (s.width as f32 / s.height.max(1) as f32, self.e.sim.p.aspect);
        self.cam.height = (ax / vw).max(1.0) * 1.03;
        self.cam.dist = 2.1 * (ax * 0.7).max(1.0);
        self.ui.tracking = false;
    }

    fn act(&mut self, a: Act) {
        let dlg = || rfd::FileDialog::new().set_parent(&self.window);
        match a {
            Act::Start => { let p = self.ui.setup.clone(); self.start(p); }
            Act::Menu => { let mut s = self.e.sim.p.clone(); if s.init == Init::Picture { s.init = Init::Uniform; } s.auto = self.ui.setup.auto; s.particles = self.nominal(); self.ui.setup = s; self.ui.menu = true; }
            Act::Resume => self.ui.menu = false,
            Act::Restart => self.restart(),
            Act::FindMax => { let r = self.e.start_auto(); self.started(r); }
            Act::SetAuto(on) => self.e.set_auto(on),
            Act::SetCount(n) => { self.e.sim.auto = Auto::Off; let r = self.e.reset(n); self.started(r); }
            Act::Fullscreen => { let f = self.window.fullscreen().is_none(); self.window.set_fullscreen(f.then_some(Fullscreen::Borderless(None))); }
            Act::Home => self.home_view(),
            Act::LoadConfig => if let Some(f) = dlg().add_filter("Settings", &["json", "yaml", "yml"]).pick_file() { self.open(&f); },
            Act::LoadState => if let Some(f) = dlg().add_filter("Saved world", &["plife"]).pick_file() { self.open(&f); },
            Act::SaveConfig => if let Some(f) = dlg().add_filter("Settings", &["json"]).set_file_name("particle life.json").save_file() {
                let mut p = self.e.sim.p.clone();
                p.particles = self.nominal();
                p.auto = self.e.sim.auto != Auto::Off;
                let r = save(&p, &f); self.report(r, "Settings saved");
            },
            Act::SaveState => if let Some(f) = dlg().add_filter("Saved world", &["plife"]).set_file_name("world.plife").save_file() { let r = self.save_state(&f); self.report(r, "World saved"); },
            Act::Shot => {
                let dir = std::env::var("USERPROFILE").map(PathBuf::from).unwrap_or_default().join("Pictures").join("Particle Life");
                let t = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_millis();
                let f = dir.join(format!("particle life {t}.png"));
                let (w, h) = (self.swap.w * 2, self.swap.h * 2);
                let r = std::fs::create_dir_all(&dir).map_err(|e| e.to_string()).and_then(|_| screenshot(&mut self.e, &mut self.r, &self.cam, w, h, &f));
                self.report(r, &format!("Picture saved to {}", f.display()));
            }
            Act::PickImage => if let Some(f) = dlg().add_filter("Image", &["png", "jpg", "jpeg", "bmp", "webp", "gif"]).pick_file() { self.open(&f); },
            Act::Image => if let Some(f) = self.ui.image.clone() { let r = picture::from_image(&f, self.e.sim.p.regular_types(), self.ui.cut, self.ui.sens); self.use_picture(r); },
            Act::Text => { let r = picture::from_text(self.ui.text.trim()); self.use_picture(r); }
        }
    }
    fn report(&mut self, r: Result<(), String>, ok: &str) { match r { Ok(()) => self.ui.say(ok), Err(e) => self.ui.fail(e) } }
    fn use_picture(&mut self, r: Result<Picture, String>) {
        match r {
            Ok(q) => { if q.colors.is_some() { self.e.sim.p.custom_colors = q.colors.clone(); } self.e.sim.picture = Some(q); self.e.sim.p.init = Init::Picture; self.restart(); }
            Err(e) => self.ui.fail(e),
        }
    }
    /// Opens any supported file, from a dialog or dropped on the window.
    fn open(&mut self, f: &Path) {
        let ext = f.extension().map(|e| e.to_string_lossy().to_lowercase()).unwrap_or_default();
        match ext.as_str() {
            "json" | "yaml" | "yml" => match load(f) { Ok(p) => self.start(p), Err(e) => self.ui.fail(format!("Couldn't load that file: {e}")) },
            "plife" => { let r = self.load_state(f); match r { Ok(()) => self.started(Ok(())), Err(e) => { if self.e.sim.n == 0 { self.ui.menu = true; self.ui.running = false; } self.ui.fail(e) } } }
            "png" | "jpg" | "jpeg" | "bmp" | "webp" | "gif" => {
                if self.ui.menu || self.e.sim.p.d3 { self.ui.fail("Start a 2D simulation first, then add the image"); return; }
                self.ui.image = Some(f.to_path_buf());
                self.act(Act::Image);
            }
            _ => self.ui.fail("That kind of file isn't supported"),
        }
    }
    fn save_state(&mut self, f: &Path) -> Result<(), String> {
        use std::io::Write;
        let s = self.e.snapshot()?;
        let js = serde_json::to_vec(&self.e.sim.p).map_err(|e| e.to_string())?;
        let er = |e: std::io::Error| e.to_string();
        let mut o = std::io::BufWriter::new(std::fs::File::create(f).map_err(er)?);
        o.write_all(b"PLIFE1\0\0").map_err(er)?;
        for v in [js.len() as u64, s.nominal.to_bits(), s.pos.len() as u64, s.vel.len() as u64, s.en.len() as u64] { o.write_all(&v.to_le_bytes()).map_err(er)?; }
        o.write_all(&js).map_err(er)?;
        for v in [&s.pos, &s.vel, &s.en] { o.write_all(bytemuck::cast_slice(v)).map_err(er)?; }
        o.flush().map_err(er)
    }
    fn load_state(&mut self, f: &Path) -> Result<(), String> {
        let (p, s) = read_state(f)?;
        self.e.load_snapshot(p, &s)
    }

    // ---- camera ----
    fn size(&self) -> [f32; 2] { [self.swap.w.max(1) as f32, self.swap.h.max(1) as f32] }
    /// Pixel to world units (2D).
    fn world_at(&self, p: [f32; 2]) -> [f32; 2] {
        let ([w, h], l, u) = (self.size(), self.e.sim.world(self.e.sim.lay.u), self.e.sim.lay.u);
        let k = self.cam.height * u / h;
        [self.cam.x * l[0] + (p[0] - w * 0.5) * k, self.cam.y * l[1] - (p[1] - h * 0.5) * k]
    }
    fn pan(&mut self, d: [f32; 2]) {
        let (h, u, l) = (self.size()[1], self.e.sim.lay.u, self.e.sim.world(self.e.sim.lay.u));
        if self.e.sim.p.d3 {
            let k = self.cam.dist * u * 2.0 * 0.45f32.tan() / h;
            let b = self.cam.basis();
            for i in 0..3 { self.cam.t[i] = (self.cam.t[i] + (-b[0][i] * d[0] + b[1][i] * d[1]) * k / l[i]).clamp(-0.5, 1.5); }
        } else {
            let k = self.cam.height * u / h;
            self.cam.x -= d[0] * k / l[0];
            self.cam.y += d[1] * k / l[1];
            if self.e.sim.p.seamless(self.e.wall_n.0) { self.cam.x -= self.cam.x.floor(); self.cam.y -= self.cam.y.floor(); }
            else { self.cam.x = self.cam.x.clamp(0.0, 1.0); self.cam.y = self.cam.y.clamp(0.0, 1.0); }
        }
        self.ui.tracking = false;
    }
    fn zoom(&mut self, k: f32, at: [f32; 2]) {
        if self.e.sim.p.d3 { self.cam.dist = (self.cam.dist * k).clamp(0.002, 12.0); return; }
        let max = (self.e.sim.p.aspect * self.size()[1] / self.size()[0]).max(1.0) * 1.5;
        let old = self.cam.height;
        self.cam.height = (old * k).clamp((0.05 / self.e.sim.lay.u.max(0.01)).min(0.5), max);
        if !self.ui.tracking {
            let ([w, h], tracking) = (self.size(), self.ui.tracking);
            let s = 1.0 - self.cam.height / old;          // keep the point under the cursor in place
            let f = old / self.cam.height;
            self.pan([-(at[0] - w * 0.5) * s * f, -(at[1] - h * 0.5) * s * f]);
            self.ui.tracking = tracking;
        }
    }
    fn follow(&mut self) {
        if self.track_wait > 0 { self.track_wait -= 1; return; }
        let (t, l) = (self.e.sim.track, self.e.sim.world(self.e.sim.lay.u));
        if t[3] <= 0.0 || !t.iter().all(|v| v.is_finite()) { self.ui.tracking = false; return; }
        let near = |old: f32, new: f32| { let d = new - old; old + (d - d.round()) * 0.25 };
        if self.e.sim.p.d3 { for i in 0..3 { self.cam.t[i] = near(self.cam.t[i], t[i] / l[i]).rem_euclid(1.0); } }
        else { self.cam.x = near(self.cam.x, t[0] / l[0]).rem_euclid(1.0); self.cam.y = near(self.cam.y, t[1] / l[1]).rem_euclid(1.0); }
    }

    // ---- input ----
    fn key(&mut self, k: KeyCode) {
        use KeyCode as K;
        if self.ui.menu { match k { K::Enter => self.act(Act::Start), K::KeyF | K::F11 => self.act(Act::Fullscreen), K::Escape if self.ui.running => self.ui.menu = false, _ => {} } return; }
        let toggle = |u: &mut UiState, s: usize| { u.panel = true; u.open[s] = !u.open[s]; };
        match k {
            K::Space => self.ui.paused = !self.ui.paused,
            K::Period => { self.ui.paused = true; self.ui.step_once = true; }
            K::KeyR => self.restart(),
            K::KeyM => { let p = &mut self.e.sim.p; p.seed = time_seed(); p.new_matrix(); }
            K::KeyF | K::F11 => self.act(Act::Fullscreen),
            K::KeyH => self.ui.panel = !self.ui.panel,
            K::Tab => { let p = &mut self.e.sim.p; p.custom_colors = None; p.palette = (p.palette + 1) % PALETTES.len(); let n = PALETTES[p.palette].0; self.ui.say(n); }
            K::ArrowUp | K::ArrowDown => { let p = &mut self.e.sim.p; p.dt = (p.dt * if k == K::ArrowUp { 1.15 } else { 1.0 / 1.15 }).clamp(0.001, 0.1); let t = format!("Time step {:.4}", p.dt); self.ui.say(t); }
            K::Escape => if self.window.fullscreen().is_some() { self.window.set_fullscreen(None) } else { self.home_view() },
            K::F12 => self.act(Act::Shot),
            K::KeyP => toggle(&mut self.ui, 1), K::KeyE => toggle(&mut self.ui, 2), K::KeyV => toggle(&mut self.ui, 5), K::KeyI => toggle(&mut self.ui, 4), K::KeyO => toggle(&mut self.ui, 3),
            _ => {}
        }
    }

    fn event(&mut self, ev: &WindowEvent) {
        let typing = self.egui.egui_ctx().egui_wants_keyboard_input();
        // Keys go to the interface only while it has a text field focused, so Tab and arrows stay shortcuts.
        let to_ui = !matches!(ev, WindowEvent::KeyboardInput { .. }) || typing || self.inp.alt;
        let took = to_ui && self.egui.on_window_event(&self.window, ev).consumed;
        let over = self.egui.egui_ctx().is_pointer_over_egui() || self.egui.egui_ctx().egui_is_using_pointer();
        match ev {
            WindowEvent::Resized(_) => { self.swap.stale = true; let s = self.window.inner_size(); self.hidden = s.width == 0 || s.height == 0; if !self.hidden { self.window.request_redraw(); } }
            WindowEvent::DroppedFile(f) => self.open(f),
            WindowEvent::Focused(false) => { let p = self.inp.pos; self.inp = Input { pos: p, last: p, ..Default::default() }; }
            WindowEvent::ModifiersChanged(m) => self.inp.alt = m.state().alt_key(),
            WindowEvent::KeyboardInput { event, .. } if !typing => if let PhysicalKey::Code(k) = event.physical_key {
                if event.state == ElementState::Pressed {
                    self.inp.keys.insert(k);
                    let again = matches!(k, KeyCode::ArrowUp | KeyCode::ArrowDown | KeyCode::Period);
                    if (!event.repeat || again) && !self.inp.alt { self.key(k); }
                } else { self.inp.keys.remove(&k); }
            },
            WindowEvent::CursorMoved { position, .. } => self.inp.pos = [position.x as f32, position.y as f32],
            WindowEvent::MouseWheel { delta, .. } if !over && !self.ui.menu => {
                let d = match delta { MouseScrollDelta::LineDelta(_, y) => *y, MouseScrollDelta::PixelDelta(p) => p.y as f32 / 60.0 };
                self.zoom(0.85f32.powf(d), self.inp.pos);
            }
            WindowEvent::MouseInput { state, button, .. } => {
                let down = *state == ElementState::Pressed;
                if down && (over || took || self.ui.menu) { return; }
                let d3 = self.e.sim.p.d3;
                match button {
                    MouseButton::Left if down => {
                        self.inp.last = self.inp.pos;
                        if d3 && self.inp.alt { self.inp.pan = true; }
                        else if d3 { self.inp.orbit = true; }
                        else if self.ui.draw_walls { let q = self.world_at(self.inp.pos); self.inp.wall = Some([q[0], q[1], q[0], q[1]]); }
                        else { self.inp.left = true; }
                        if self.inp.click.is_some_and(|t| t.elapsed() < Duration::from_millis(350)) && !self.ui.draw_walls { self.ui.tracking = true; self.track_wait = 4; self.inp.click = None; }
                        else { self.inp.click = Some(Instant::now()); }
                    }
                    MouseButton::Left => {
                        self.inp.left = false; self.inp.orbit = false; self.inp.pan = false;
                        if let Some(w) = self.inp.wall.take() {
                            let u = self.e.sim.lay.u;
                            if (w[2] - w[0]).hypot(w[3] - w[1]) > u * 0.002 { self.e.sim.p.user_walls.push(w.map(|v| v / u)); }
                        }
                    }
                    MouseButton::Right | MouseButton::Middle => { self.inp.pan = down; self.inp.last = self.inp.pos; }
                    _ => {}
                }
            }
            _ => {}
        }
    }

    /// Applies held buttons and keys; returns the force the mouse puts on particles.
    fn drive(&mut self, dt: f32) -> Mouse {
        let d = [self.inp.pos[0] - self.inp.last[0], self.inp.pos[1] - self.inp.last[1]];
        self.inp.last = self.inp.pos;
        if self.inp.pan && d != [0.0; 2] { self.pan(d); }
        if self.inp.orbit { self.cam.az -= d[0] * 0.006; self.cam.el = (self.cam.el + d[1] * 0.006).clamp(-1.55, 1.55); }
        let held = |k| self.inp.keys.contains(&k) as i32 as f32;
        use KeyCode as K;
        let (x, y) = (held(K::KeyA) - held(K::KeyD), held(K::KeyW) - held(K::KeyS));
        let z = held(K::NumpadSubtract) + held(K::Minus) - held(K::NumpadAdd) - held(K::Equal);
        if (x != 0.0 || y != 0.0) && !self.ui.menu { let k = self.size()[1] * 0.8 * dt; self.pan([x * k, y * k]); }
        if z != 0.0 && !self.ui.menu { let [w, h] = self.size(); self.zoom((z * 1.2 * dt).exp(), [w * 0.5, h * 0.5]); }
        let q = self.world_at(self.inp.pos);
        if let Some(w) = &mut self.inp.wall { w[2] = q[0]; w[3] = q[1]; }
        if !self.inp.left || self.e.sim.p.d3 { self.inp.push = [0.0; 2]; return Mouse::default(); }
        let k = self.cam.height * self.e.sim.lay.u / self.size()[1];
        // Smoothed, so the push doesn't depend on how mouse events line up with frames.
        for (i, v) in [d[0] * k, -d[1] * k].into_iter().enumerate() { self.inp.push[i] += (v - self.inp.push[i]) * 0.5; }
        let view_w = self.cam.height * self.e.sim.lay.u * self.size()[0] / self.size()[1];
        let l = self.e.sim.world(self.e.sim.lay.u);
        let p = if self.e.sim.p.wrap { [q[0].rem_euclid(l[0]), q[1].rem_euclid(l[1])] } else { q };
        Mouse { pos: p, vel: self.inp.push, radius: view_w / 16.0, on: self.inp.push != [0.0; 2] }
    }

    /// Runs script lines until one needs time to pass. Returns false at the end.
    fn play(&mut self) -> bool {
        let Some(mut s) = self.script.take() else { return true };
        let id = DeviceId::dummy();
        let mv = |w: &mut Win, p: [f32; 2]| w.event(&WindowEvent::CursorMoved { device_id: id, position: winit::dpi::PhysicalPosition::new(p[0] as f64, p[1] as f64) });
        let press = |w: &mut Win, down: bool, b: MouseButton| w.event(&WindowEvent::MouseInput { device_id: id, state: if down { ElementState::Pressed } else { ElementState::Released }, button: b });
        let mut more = true;
        if !s.todo.is_empty() {
            let (k, p) = s.todo.remove(0);
            match k { 0 => mv(self, p), 1 => press(self, true, MouseButton::Left), 2 => press(self, false, MouseButton::Left), 3 => press(self, true, MouseButton::Right), _ => press(self, false, MouseButton::Right) }
        } else if Instant::now() >= s.until && s.shot.is_none() {
            match s.lines.next() {
                None => more = false,
                Some(l) => {
                    let w: Vec<&str> = l.split_whitespace().collect();
                    let n = |i: usize| w.get(i).and_then(|x| x.parse::<f32>().ok()).unwrap_or(0.0);
                    match w.first().copied().unwrap_or("") {
                        "wait" => s.until = Instant::now() + Duration::from_secs_f32(n(1)),
                        "shot" => s.shot = Some(l[5..].to_string()),
                        "click" => s.todo = vec![(0, [n(1), n(2)]), (0, [n(1), n(2)]), (1, [0.0; 2]), (2, [0.0; 2])],
                        "dbl" => s.todo = vec![(0, [n(1), n(2)]), (1, [0.0; 2]), (2, [0.0; 2]), (1, [0.0; 2]), (2, [0.0; 2])],
                        c @ ("drag" | "rdrag") => {
                            let k = if c == "drag" { 1 } else { 3 };
                            s.todo = vec![(0, [n(1), n(2)]), (0, [n(1), n(2)]), (k, [0.0; 2])];
                            for i in 1..=20 { let t = i as f32 / 20.0; s.todo.push((0, [n(1) + (n(3) - n(1)) * t, n(2) + (n(4) - n(2)) * t])); }
                            s.todo.push((k + 1, [0.0; 2]));
                        }
                        "wheel" => self.event(&WindowEvent::MouseWheel { device_id: id, delta: MouseScrollDelta::LineDelta(0.0, n(1)), phase: TouchPhase::Moved }),
                        "key" => { use KeyCode as K; self.key(match w[1] { "tab" => K::Tab, "space" => K::Space, "r" => K::KeyR, "m" => K::KeyM, "h" => K::KeyH, "f" => K::KeyF, "esc" => K::Escape, "up" => K::ArrowUp, "e" => K::KeyE,
                            "o" => K::KeyO, "i" => K::KeyI, "v" => K::KeyV, "p" => K::KeyP, "dot" => K::Period, _ => K::Enter }) }
                        "open" => self.open(Path::new(&l[5..])),
                        "save" => { let r = self.save_state(Path::new(&l[5..])); self.report(r, "saved"); }
                        "text" => { self.ui.text = l[5..].to_string(); self.act(Act::Text); }
                        "size" => { let _ = self.window.request_inner_size(winit::dpi::PhysicalSize::new(n(1) as u32, n(2) as u32)); }
                        "min" => { self.window.set_minimized(true); let w = self.window.clone(); std::thread::spawn(move || { std::thread::sleep(Duration::from_secs(1)); w.set_minimized(false); }); }
                        "auto" => self.act(Act::SetAuto(n(1) > 0.0)),
                        "budget" => if w.len() > 1 { std::env::set_var("PL_FREE_VRAM", w[1]) } else { std::env::remove_var("PL_FREE_VRAM") },
                        "uncap" => self.ui.uncapped = n(1) > 0.0,
                        "max" => self.act(Act::FindMax),
                        "set" => { let mut v = serde_json::to_value(&self.e.sim.p).unwrap(); v[w[1]] = serde_json::from_str(w[2]).unwrap(); self.e.sim.p = serde_json::from_value(v).unwrap(); self.e.sim.p.sanitize(); }
                        "stat" => { let s = &self.e.sim; println!("n={} alive={} cap={} {:?} fps={:.1} steps/s={:.1} force={:.2} sort={:.2} draw={:.2} gpu={:.2} vram_free={:.2} cam={:.3},{:.3} h={:.3} track={} toast={:?}", s.n, s.st.alive, s.cap, s.auto, self.fps, self.sps.0,
                            s.st.force_ms, s.st.finish_ms, s.st.render_ms, s.st.gpu_ms, self.e.c.free_vram() as f64 / 1e9, self.cam.x, self.cam.y, self.cam.height, self.ui.tracking, self.ui.toast.as_ref().map(|t| &t.0)); }
                        _ => {}
                    }
                }
            }
        }
        self.script = Some(s);
        more
    }

    // ---- one frame ----
    fn frame(&mut self) -> Result<(), String> {
        if self.hidden { return Ok(()); }
        let now = Instant::now();
        let dt = (now - self.last).as_secs_f32();
        self.last = now;
        if dt > 0.0 { let f = 1.0 / dt; self.fps = if self.fps == 0.0 { f } else { 1.0 / (1.0 / self.fps + (dt - 1.0 / self.fps) * 0.08) }; }
        let mouse = self.drive(dt.min(0.1));

        if self.slow.elapsed().as_secs_f32() > 0.5 {
            self.slow = now;
            if let Err(x) = self.e.balance_memory() { self.ui.fail(x); self.ui.menu = true; self.ui.running = false; self.e.sim.n = 0; }
            let s = &self.e.sim;
            self.vram = ((s.cap * Sim::bytes_per_particle(s.p.d3, s.p.energy)) as f64 / 1e9, self.e.c.free_vram() as f64 / 1e9);
            let steps = s.steps_total;
            let t = self.sps.2.elapsed().as_secs_f32();
            if t > 0.3 { self.sps = (steps.saturating_sub(self.sps.1) as f32 / t, steps, now); }
            self.limits = (self.e.vram_limit_for(self.ui.setup.d3, self.ui.setup.energy), self.e.vram_limit());
        }

        // Interface
        let raw = self.egui.take_egui_input(&self.window);
        let ctx = self.egui.egui_ctx().clone();
        let mut p = self.e.sim.p.clone();
        let s = &self.e.sim;
        let info = Info { st: s.st, n: s.n, cap: s.cap, fps: self.fps, sps: self.sps.0, auto: s.auto, neighbours: p.mean_neighbours() as f64, vram_used: self.vram.0, vram_free: self.vram.1,
            gpu: &self.e.c.name, limit: if self.ui.menu { self.limits.0 } else { self.limits.1 }, world: s.world(s.lay.u), partial: s.progress().is_some() };
        let mut acts = vec![];
        let wall = self.inp.wall.map(|w| {
            let ppp = self.window.scale_factor() as f32;
            let (l, u, [sw, sh]) = (s.world(s.lay.u), s.lay.u, [self.swap.w as f32, self.swap.h as f32]);
            let k = sh / (self.cam.height * u);
            let f = |x: f32, y: f32| egui::pos2(((x - self.cam.x * l[0]) * k + sw * 0.5) / ppp, (sh * 0.5 - (y - self.cam.y * l[1]) * k) / ppp);
            [f(w[0], w[1]), f(w[2], w[3])]
        });
        let ui_state = &mut self.ui;
        let out = ctx.run_ui(raw, |ui| {
            if let Some(w) = wall { ui.painter().line_segment(w, egui::Stroke::new(3.0, egui::Color32::from_gray(210))); }
            acts.extend(ui_state.show(ui, &mut p, &info));
        });
        self.egui.handle_platform_output(&self.window, out.platform_output);
        let prims = ctx.tessellate(out.shapes, out.pixels_per_point);
        self.gui.textures(&self.e.c, self.e.frames[0].pool, &out.textures_delta)?;
        if self.ui.running && !self.ui.menu { p.sanitize(); self.e.sim.p = p; }
        for a in acts { self.act(a); }

        // Settings that need more than a new constant
        if self.ui.running && !self.ui.menu {
            let b = built(&self.e.sim.p);
            if b.start != self.built.start { if !ctx.input(|i| i.pointer.any_down()) { self.built = b; self.restart(); } }
            else if b.walls != self.built.walls { self.built = b; self.e.upload_walls()?; }
            let seeking = matches!(self.e.sim.auto, Auto::Seek(_));
            if !self.ui.paused { if let Err(x) = self.e.auto_seek() { self.started(Err(x)); } }
            if seeking && self.e.sim.auto == Auto::Live { let n = group(self.e.sim.n); self.ui.say(format!("Found the maximum: about {n} particles. Scroll to zoom in.")); }
            self.e.refresh_walls()?;
        }

        let size = self.window.inner_size();
        if self.ui.uncapped != self.swap.uncapped { self.swap.uncapped = self.ui.uncapped; self.swap.stale = true; }
        if self.swap.stale || (size.width, size.height) != (self.swap.w, self.swap.h) { self.swap.rebuild(&self.e.c, (size.width, size.height))?; }
        if self.swap.w == 0 || self.swap.h == 0 { self.hidden = true; return Ok(()); }

        let cb = self.e.begin_frame()?;
        let fi = self.e.fi;
        let sem = self.e.frames[fi].acquire;
        let mut got = None;
        for _ in 0..3 {
            match unsafe { self.swap.dev_i.acquire_next_image(self.swap.chain, u64::MAX, sem, vk::Fence::null()) } {
                Ok((i, sub)) => { self.swap.stale |= sub; got = Some(i as usize); break; }
                Err(vk::Result::ERROR_OUT_OF_DATE_KHR) => { let s = self.window.inner_size(); self.swap.rebuild(&self.e.c, (s.width, s.height))?; if self.swap.w == 0 { break; } }
                Err(x) => return Err(format!("The window's picture was lost ({x:?})")),
            }
        }
        let live = self.ui.running && !self.ui.menu && (!self.ui.paused || self.ui.step_once);
        if live {
            self.e.record_sim(&mouse);
            if self.e.sim.progress().is_none() { self.ui.step_once = false; }
        }
        if self.ui.tracking && self.ui.running {
            if self.track_wait == 4 {
                let q = self.world_at(self.inp.pos);
                if self.e.sim.p.d3 { let (eye, dir) = self.ray(self.inp.pos); self.e.record_track(eye, Some(dir)); } else { self.e.record_track([q[0], q[1], 0.0], None); }
            }
            self.follow();
            if self.track_wait == 0 && self.ui.tracking { let t = self.e.sim.track; self.e.record_track([t[0], t[1], t[2]], None); }
        }
        let Some(i) = got else { return self.e.end_frame(None, None) };
        let (img, view, w, h) = (self.swap.images[i], self.swap.views[i], self.swap.w, self.swap.h);
        use vk::ImageLayout as L;
        if self.ui.running && self.e.sim.n > 0 { self.r.draw(&mut self.e, &self.cam, img, view, w, h)?; }
        else {
            let c = &self.e.c;
            c.transition(cb, img, L::UNDEFINED, L::COLOR_ATTACHMENT_OPTIMAL, 0, 1, false);
            let bg = vk::ClearValue { color: vk::ClearColorValue { float32: [0.03, 0.03, 0.045, 1.0] } };
            let ca = [vk::RenderingAttachmentInfo::default().image_view(view).image_layout(L::COLOR_ATTACHMENT_OPTIMAL).load_op(vk::AttachmentLoadOp::CLEAR).store_op(vk::AttachmentStoreOp::STORE).clear_value(bg)];
            let area = vk::Rect2D { offset: vk::Offset2D::default(), extent: vk::Extent2D { width: w, height: h } };
            unsafe { c.dev.cmd_begin_rendering(cb, &vk::RenderingInfo::default().render_area(area).layer_count(1).color_attachments(&ca)); c.dev.cmd_end_rendering(cb); }
        }
        self.gui.draw(&self.e.c, cb, fi, view, w, h, out.pixels_per_point, &prims)?;
        let mut grab = None;
        if let Some(f) = self.script.as_mut().and_then(|s| s.shot.take()) {
            let rb = self.e.c.buffer(w as u64 * h as u64 * 4, Heap::Readback)?;
            self.e.c.transition(cb, img, L::COLOR_ATTACHMENT_OPTIMAL, L::TRANSFER_SRC_OPTIMAL, 0, 1, false);
            unsafe { self.e.c.dev.cmd_copy_image_to_buffer(cb, img, L::TRANSFER_SRC_OPTIMAL, rb.buf, &[vk::BufferImageCopy {
                image_subresource: vk::ImageSubresourceLayers { aspect_mask: vk::ImageAspectFlags::COLOR, mip_level: 0, base_array_layer: 0, layer_count: 1 },
                image_extent: vk::Extent3D { width: w, height: h, depth: 1 }, ..Default::default() }]) };
            self.e.c.transition(cb, img, L::TRANSFER_SRC_OPTIMAL, L::PRESENT_SRC_KHR, 0, 1, false);
            grab = Some((f, rb));
        } else { self.e.c.transition(cb, img, L::COLOR_ATTACHMENT_OPTIMAL, L::PRESENT_SRC_KHR, 0, 1, false); }
        self.e.end_frame(Some(sem), Some(self.swap.done[i]))?;
        if let Some((f, mut rb)) = grab {
            self.e.wait_idle();
            let mut px: Vec<u8> = rb.read(0, (w * h * 4) as usize);
            for p in px.chunks_exact_mut(4) { p.swap(0, 2); p[3] = 255; }
            self.e.c.free(&mut rb);
            let _ = image::RgbaImage::from_raw(w, h, px).unwrap().save(f);
        }
        let (ws, ch, ix) = ([self.swap.done[i]], [self.swap.chain], [i as u32]);
        match unsafe { self.swap.dev_i.queue_present(self.e.c.queue, &vk::PresentInfoKHR::default().wait_semaphores(&ws).swapchains(&ch).image_indices(&ix)) } {
            Ok(sub) => self.swap.stale |= sub,
            Err(vk::Result::ERROR_OUT_OF_DATE_KHR) => self.swap.stale = true,
            Err(x) => return Err(format!("The GPU stopped responding ({x:?})")),
        }
        Ok(())
    }
    fn ray(&self, p: [f32; 2]) -> ([f32; 3], [f32; 3]) {
        let ([w, h], b, l) = (self.size(), self.cam.basis(), self.e.sim.world(self.e.sim.lay.u));
        let k = 2.0 * 0.45f32.tan() / h;
        let (x, y, d) = ((p[0] - w * 0.5) * k, -(p[1] - h * 0.5) * k, self.cam.dist * self.e.sim.lay.u);
        let v: [f32; 3] = std::array::from_fn(|i| b[0][i] * x + b[1][i] * y - b[2][i]);
        let n = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
        (std::array::from_fn(|i| self.cam.t[i] * l[i] + b[2][i] * d), v.map(|c| c / n))
    }
}

pub fn read_state(f: &Path) -> Result<(Params, Snapshot), String> {
    use std::io::Read;
    let bad = || "That file isn't a saved world, or it is damaged".to_string();
    let len = std::fs::metadata(f).map_err(|e| e.to_string())?.len();
    let mut i = std::io::BufReader::new(std::fs::File::open(f).map_err(|e| e.to_string())?);
    let mut head = [0u8; 48];
    i.read_exact(&mut head).map_err(|_| bad())?;
    if &head[..8] != b"PLIFE1\0\0" { return Err(bad()); }
    let v: Vec<u64> = head[8..].chunks_exact(8).map(|c| u64::from_le_bytes(c.try_into().unwrap())).collect();
    let words = v[2].checked_add(v[3]).and_then(|x| x.checked_add(v[4])).and_then(|x| x.checked_mul(4)).and_then(|x| x.checked_add(v[0])).and_then(|x| x.checked_add(48));
    if words != Some(len) { return Err(bad()); }
    let mut js = vec![0u8; v[0] as usize];
    i.read_exact(&mut js).map_err(|_| bad())?;
    let mut p: Params = serde_json::from_slice(&js).map_err(|_| bad())?;
    p.sanitize();
    let d = if p.d3 { 3 } else { 2 };
    let nominal = f64::from_bits(v[1]);
    if v[2] != v[3] || v[2] % d != 0 || v[4] != if p.energy { v[2] / d } else { 0 } || !(nominal >= 1.0 && nominal < 1e10) { return Err(bad()); }
    let mut rd = |n: u64| -> Result<Vec<u32>, String> { let mut b = vec![0u32; n as usize]; i.read_exact(bytemuck::cast_slice_mut(&mut b)).map_err(|_| bad())?; Ok(b) };
    Ok((p, Snapshot { nominal, pos: rd(v[2])?, vel: rd(v[3])?, en: rd(v[4])? }))
}

impl ApplicationHandler for App {
    fn resumed(&mut self, el: &ActiveEventLoop) {
        if self.win.is_none() { match Win::new(el, &self.args) { Ok(w) => self.win = Some(w), Err(e) => { self.err = Some(e); el.exit(); } } }
    }
    fn window_event(&mut self, el: &ActiveEventLoop, _: WindowId, ev: WindowEvent) {
        let Some(w) = &mut self.win else { return };
        match ev {
            WindowEvent::CloseRequested => el.exit(),
            WindowEvent::RedrawRequested => {
                if !w.play() { el.exit(); return; }
                if let Err(e) = w.frame() { self.err = Some(e); el.exit(); return; }
                if !w.hidden { w.window.request_redraw(); }
            }
            ev if w.script.is_none() || matches!(ev, WindowEvent::Resized(_)) => w.event(&ev),
            _ => {}
        }
    }
    fn exiting(&mut self, _: &ActiveEventLoop) { if let Some(w) = &self.win { w.e.wait_idle(); } }
}
