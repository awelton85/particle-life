//! Start screen and control panel. Edits a copy of the settings and returns the actions to carry out.
use crate::{params::*, picture::Cut, sim::{Auto, Stats}};
use egui::{Color32, RichText, Ui};
use std::{path::PathBuf, time::Instant};

pub enum Act {
    Start, Menu, Resume, Restart, FindMax, SetAuto(bool), SetCount(u64), Fullscreen, Home,
    LoadConfig, SaveConfig, LoadState, SaveState, Shot, PickImage, Image, Text,
}

/// Numbers shown in the panel, gathered by the app each frame.
pub struct Info<'a> {
    pub st: Stats, pub n: u64, pub cap: u64, pub fps: f32, pub sps: f32, pub auto: Auto, pub neighbours: f64, pub vram_used: f64, pub vram_free: f64,
    pub gpu: &'a str, pub limit: u64, pub world: [f32; 3], pub partial: bool,
}

#[derive(Clone, Copy, PartialEq)]
pub enum Section { Matrix, Physics, Energy, Environment, Layout, Look }

pub struct UiState {
    pub menu: bool,             // the start screen is showing
    pub setup: Params,          // what the start screen edits
    pub running: bool,
    pub panel: bool,
    pub paused: bool,
    pub step_once: bool,
    pub uncapped: bool,
    pub tracking: bool,
    slow_share: f32,        // recent share of frames that ended in the middle of a step
    slow: bool,
    pub draw_walls: bool,
    pub open: [bool; 6],
    pub toast: Option<(String, Instant, bool)>,
    pub text: String,
    pub image: Option<PathBuf>,
    pub cut: Cut,
    pub sens: f32,
    count: u64,
    count_edit: bool,
}

pub fn group(n: u64) -> String {
    let s = n.to_string();
    let mut o = String::new();
    for (i, c) in s.chars().enumerate() { if i > 0 && (s.len() - i) % 3 == 0 { o.push(','); } o.push(c); }
    o
}
fn c32(c: [f32; 3]) -> Color32 { let f = |v: f32| (v.clamp(0.0, 1.0) * 255.0) as u8; Color32::from_rgb(f(c[0]), f(c[1]), f(c[2])) }

fn combo<T: Copy + PartialEq>(ui: &mut Ui, label: &str, v: &mut T, all: &[(T, &str)]) -> bool {
    let old = *v;
    let name = all.iter().find(|x| x.0 == *v).map(|x| x.1).unwrap_or("");
    egui::ComboBox::from_label(label).selected_text(name).show_ui(ui, |ui| for (k, n) in all { ui.selectable_value(v, *k, *n); });
    *v != old
}
fn sl<N: egui::emath::Numeric>(ui: &mut Ui, v: &mut N, r: std::ops::RangeInclusive<N>, label: &str, tip: &str) {
    let x = ui.add(egui::Slider::new(v, r).text(label));
    if !tip.is_empty() { x.on_hover_text(tip); }
}
fn log(ui: &mut Ui, v: &mut f32, r: std::ops::RangeInclusive<f32>, label: &str, tip: &str) {
    let x = ui.add(egui::Slider::new(v, r).logarithmic(true).text(label));
    if !tip.is_empty() { x.on_hover_text(tip); }
}

impl UiState {
    pub fn new(setup: Params) -> Self {
        UiState { menu: true, count: setup.particles, setup, running: false, panel: true, paused: false, step_once: false, uncapped: false, tracking: false, slow_share: 0.0, slow: false, draw_walls: false,
            open: [true, true, true, false, false, false], toast: None, text: String::new(), image: None, cut: Cut::Flood, sens: 0.4, count_edit: false }
    }
    pub fn say(&mut self, s: impl Into<String>) { self.toast = Some((s.into(), Instant::now(), false)); }
    pub fn fail(&mut self, s: impl Into<String>) { self.toast = Some((s.into(), Instant::now(), true)); }

    pub fn show(&mut self, ui: &mut Ui, p: &mut Params, i: &Info) -> Vec<Act> {
        let mut acts = vec![];
        if self.menu { self.start_screen(ui, i, &mut acts); }
        else if self.panel { self.side_panel(ui, p, i, &mut acts); }
        else {
            egui::Area::new(egui::Id::unique("mini")).fixed_pos([10.0, 8.0]).interactable(false).show(ui.ctx(), |ui| {
                ui.label(RichText::new(format!("{} particles   {:.0} fps", group(i.st.alive), i.fps)).color(Color32::from_white_alpha(150)));
            });
        }
        if !self.menu { self.notices(ui, p, i); }
        if let Some((s, t, bad)) = &self.toast {
            if t.elapsed().as_secs_f32() < if *bad { 9.0 } else { 4.0 } {
                egui::Area::new(egui::Id::unique("toast")).anchor(egui::Align2::CENTER_BOTTOM, [0.0, -28.0]).interactable(false).show(ui.ctx(), |ui| {
                    ui.set_max_width((ui.ctx().content_rect().width() - 80.0).min(900.0));   // otherwise it stays as narrow as the last message
                    egui::Frame::popup(ui.style()).show(ui, |ui| ui.label(RichText::new(s).size(15.0).color(if *bad { Color32::from_rgb(255, 150, 130) } else { Color32::WHITE })));
                });
            } else { self.toast = None; }
        }
        acts
    }

    /// Messages that come and go, drawn over the world so that they never move the controls.
    fn notices(&mut self, ui: &mut Ui, p: &Params, i: &Info) {
        // In slow motion every step still ends on some frame, so a single frame says little: look at the last second or so.
        if !self.paused {
            let dt = ui.input(|x| x.unstable_dt).min(0.1);
            self.slow_share += (i.partial as u8 as f32 - self.slow_share) * (1.0 - (-dt).exp());
            self.slow = self.slow_share > if self.slow { 0.03 } else { 0.25 };
        }
        let (amber, red) = (Color32::from_rgb(255, 210, 120), Color32::from_rgb(255, 150, 130));
        let mut list = vec![];
        if let Auto::Seek(k) = i.auto { list.push((amber, format!("Finding the maximum (try {})...", k + 1))); }
        else {
            if self.slow && !self.paused { list.push((amber, "Slow motion: too heavy for one step per frame".into())); }
            if p.energy && i.st.alive == 0 { list.push((red, "Everything has died. Restart, or try gentler energy settings.".into())); }
        }
        if list.is_empty() { return; }
        let at = if self.panel { [352.0, 10.0] } else { [10.0, 48.0] };
        egui::Area::new(egui::Id::unique("notices")).fixed_pos(at).interactable(false).show(ui.ctx(), |ui| {
            for (c, t) in list { egui::Frame::popup(ui.style()).show(ui, |ui| ui.add(egui::Label::new(RichText::new(t).color(c)).extend())); }
        });
    }

    fn start_screen(&mut self, ui: &mut Ui, i: &Info, acts: &mut Vec<Act>) {
        let p = &mut self.setup;
        egui::Window::new("setup").title_bar(false).resizable(false).collapsible(false).anchor(egui::Align2::CENTER_CENTER, [0.0, 0.0]).show(ui.ctx(), |ui| {
            ui.set_width(470.0);
            ui.spacing_mut().slider_width = 230.0;
            ui.add_space(6.0);
            ui.heading(RichText::new("Particle Life").size(28.0).color(Color32::WHITE));
            ui.label(RichText::new(format!("{}   {:.1} GB of video memory free", i.gpu, i.vram_free)).weak());
            ui.add_space(10.0);

            ui.strong("Mode");
            ui.horizontal(|ui| {
                let old = p.d3;
                ui.selectable_value(&mut p.d3, false, RichText::new("  2D  ").size(17.0));
                ui.selectable_value(&mut p.d3, true, RichText::new("  3D  ").size(17.0));
                if p.d3 != old { let (e, d) = (p.energy, p.d3); if d { p.apply_env(Env::Void); p.aspect = 1.0; p.additive = false; if e { p.e_rate = -0.1; } } else { p.aspect = 1.78; p.additive = true; } }
                ui.add_space(14.0);
                if ui.checkbox(&mut p.energy, RichText::new("Life energy").size(17.0)).on_hover_text("Particles use up energy and die without food. Costs some speed.").changed() {
                    p.food_types = p.energy as usize;
                    if p.energy && p.env == Env::Void { p.e_rate = -0.1; }
                }
            });
            ui.label(RichText::new("Both are fixed once the simulation starts, and cost nothing when off.").weak().small());
            ui.add_space(10.0);

            ui.strong("Particles");
            ui.radio_value(&mut p.auto, true, "Auto: as many as this computer can run right now").on_hover_text("Finds the most particles that keep the frame rate you choose, then keeps adjusting as conditions change.");
            ui.radio_value(&mut p.auto, false, "Choose a number");
            if p.auto {
                sl(ui, &mut p.target_fps, 20.0..=120.0, "frames per second to hold", "");
            } else {
                let max = i.limit.max(2000);
                p.particles = p.particles.clamp(1000, max);
                ui.add(egui::Slider::new(&mut p.particles, 1000..=max).logarithmic(true).custom_formatter(|v, _| group(v as u64))
                    .custom_parser(|s| s.replace([',', ' ', '_'], "").parse().ok()).text("particles"));
                if p.particles >= max { p.auto = true; }      // the far end means "maximum"
                ui.label(RichText::new("The far right end switches to Auto. Very high counts keep the window smooth but run in slow motion.").weak().small());
            }
            ui.add_space(10.0);

            ui.strong("World");
            if p.d3 { log(ui, &mut p.density3, 500.0..=200000.0, "density", "Particles per unit of volume. The world grows with the particle count."); }
            else {
                log(ui, &mut p.density, 300.0..=60000.0, "density", "Particles per unit of area. The world grows with the particle count. Lower density allows more particles.");
                let mut e = p.env;
                if combo(ui, "environment", &mut e, &Env::ALL) { p.apply_env(e); if p.energy { p.food_types = (e == Env::Void) as usize; if e == Env::Void { p.e_rate = -0.1; } } }
            }
            ui.label(RichText::new(format!("Each particle feels about {:.0} neighbours. Fewer neighbours means more particles.", p.mean_neighbours())).weak().small());
            log(ui, &mut p.rmax, 0.02..=0.3, "interaction radius", "");
            let mut t = p.types;
            sl(ui, &mut t, 1..=MAX_TYPES, "types", "");
            if t != p.types { p.set_types(t); }
            if combo(ui, "forces", &mut p.dist, &Dist::ALL) { p.new_matrix(); }
            combo(ui, "start layout", &mut p.init, &Init::ALL[..7]);
            ui.add_space(14.0);
            ui.horizontal(|ui| {
                if ui.add(egui::Button::new(RichText::new("   Start   ").size(20.0).strong()).fill(Color32::from_rgb(40, 100, 190))).clicked() { acts.push(Act::Start); }
                if ui.button("Load settings...").on_hover_text("This program's .json, or a .yaml exported from the website").clicked() { acts.push(Act::LoadConfig); }
                if ui.button("Load saved world...").clicked() { acts.push(Act::LoadState); }
                if self.running && ui.button("Back").clicked() { acts.push(Act::Resume); }
            });
            ui.add_space(6.0);
        });
    }

    fn side_panel(&mut self, ui: &mut Ui, p: &mut Params, i: &Info, acts: &mut Vec<Act>) {
        let fill = Color32::from_rgba_unmultiplied(18, 18, 24, 232);
        egui::Panel::left("panel").exact_size(340.0).frame(egui::Frame::new().fill(fill).inner_margin(10)).show(ui, |ui| {
            ui.spacing_mut().slider_width = 125.0;
            egui::ScrollArea::vertical().auto_shrink([false, false]).show(ui, |ui| {
                self.top(ui, p, i, acts);
                let names = ["Forces", "Physics", "Energy", "Environment and walls", "Start layout", "Look"];
                for (k, name) in names.iter().enumerate() {
                    if k == 2 && !p.energy || k == 3 && p.d3 { continue; }
                    ui.separator();
                    let r = egui::CollapsingHeader::new(RichText::new(*name).strong()).id_salt(k).open(Some(self.open[k])).show(ui, |ui| match k {
                        0 => self.matrix(ui, p), 1 => physics(ui, p), 2 => energy(ui, p), 3 => self.environment(ui, p), 4 => self.layout(ui, p, acts), _ => look(ui, p),
                    });
                    if r.header_response.clicked() { self.open[k] = !self.open[k]; }
                }
                ui.separator();
                egui::CollapsingHeader::new(RichText::new("Keys and mouse").strong()).show(ui, |ui| {
                    egui::Grid::new("keys").num_columns(2).show(ui, |ui| {
                        let two = [("Left drag", "push particles"), ("Right drag, WASD", "move the view")];
                        let three = [("Left drag", "turn the view"), ("Right or Alt drag, WASD", "move the view")];
                        for (a, b) in if p.d3 { three } else { two }.into_iter().chain([("Wheel", "zoom"), ("Double-click", "follow a cluster"), ("Esc", "reset the view"), ("Space", "pause"),
                            (".", "single step"), ("R", "restart"), ("M", "new random forces"), ("Up, Down", "time step"), ("Tab", "next palette"), ("F", "full screen"), ("H", "hide this panel"), ("F12", "save a picture"),
                            ("P, E, V, I, O", "open or close sections")]) {
                            ui.label(RichText::new(a).strong()); ui.label(b); ui.end_row();
                        }
                    });
                });
            });
        });
    }

    fn top(&mut self, ui: &mut Ui, p: &mut Params, i: &Info, acts: &mut Vec<Act>) {
        ui.horizontal(|ui| {
            ui.label(RichText::new(group(i.st.alive)).size(24.0).strong());
            ui.label("particles");
        });
        ui.label(format!("{:.0} fps   {:.0} steps/s   {:.0} neighbours each", i.fps, i.sps, i.neighbours));
        ui.horizontal(|ui| {
            if ui.button(if self.paused { "Resume" } else { "Pause" }).clicked() { self.paused = !self.paused; }
            if ui.add_enabled(self.paused, egui::Button::new("Step")).clicked() { self.step_once = true; }
            if ui.button("Restart").clicked() { acts.push(Act::Restart); }
            if ui.button("New simulation").clicked() { acts.push(Act::Menu); }
        });
        ui.add_space(4.0);
        ui.horizontal(|ui| {
            let mut on = i.auto != Auto::Off;
            if ui.checkbox(&mut on, "Auto count").on_hover_text("Keep adding or removing a few particles to hold the frame rate").changed() { acts.push(Act::SetAuto(on)); }
            if ui.button("Find max now").on_hover_text("Restarts at the largest count this computer can run right now").clicked() { acts.push(Act::FindMax); }
        });
        if i.auto != Auto::Off { sl(ui, &mut p.target_fps, 20.0..=120.0, "fps to hold", ""); }
        else {
            ui.horizontal(|ui| {
                if !self.count_edit { self.count = i.n; }
                let speed = self.count as f64 * 0.01;
                let r = ui.add(egui::DragValue::new(&mut self.count).range(1000..=i.limit).speed(speed).custom_formatter(|v, _| group(v as u64))
                    .custom_parser(|s| s.replace([',', ' ', '_'], "").parse().ok()));
                if r.changed() { self.count_edit = true; }
                if ui.add_enabled(self.count_edit, egui::Button::new("Restart with this many")).clicked() { self.count_edit = false; acts.push(if self.count >= i.limit { Act::FindMax } else { Act::SetCount(self.count) }); }
            });
        }
        if p.d3 { log(ui, &mut p.density3, 500.0..=200000.0, "density", "The world resizes to match"); } else { log(ui, &mut p.density, 300.0..=60000.0, "density", "The world resizes to match"); }
        ui.checkbox(&mut self.uncapped, "Run faster than the screen").on_hover_text("Small simulations then run as many steps per second as the GPU can do");
        ui.horizontal_wrapped(|ui| {
            if ui.button("Save settings").clicked() { acts.push(Act::SaveConfig); }
            if ui.button("Load").clicked() { acts.push(Act::LoadConfig); }
            if ui.button("Save world").on_hover_text("Every particle, to continue later").clicked() { acts.push(Act::SaveState); }
            if ui.button("Load world").clicked() { acts.push(Act::LoadState); }
            if ui.button("Picture").clicked() { acts.push(Act::Shot); }
            if ui.button("Full screen").clicked() { acts.push(Act::Fullscreen); }
            if ui.button("Reset view").clicked() { acts.push(Act::Home); }
            if ui.add_enabled(self.tracking, egui::Button::new("Stop following")).clicked() { self.tracking = false; }
        });
        egui::CollapsingHeader::new("Performance").show(ui, |ui| {
            egui::Grid::new("perf").num_columns(2).show(ui, |ui| {
                let mut row = |a: &str, b: String| { ui.label(a); ui.label(b); ui.end_row(); };
                row("Forces", format!("{:.2} ms per step", i.st.force_ms));
                row("Sorting", format!("{:.2} ms per step", i.st.finish_ms));
                row("Drawing", format!("{:.2} ms", i.st.render_ms));
                row("GPU per frame", format!("{:.2} ms", i.st.gpu_ms));
                row("Pairs checked", format!("{:.0} billion/s", i.st.gpairs));
                row("Room for", format!("{} particles", group(i.cap)));
                row("Video memory", format!("{:.1} GB used, {:.1} GB free", i.vram_used, i.vram_free));
                row("World size", if p.d3 { format!("{:.1} x {:.1} x {:.1}", i.world[0], i.world[1], i.world[2]) } else { format!("{:.1} x {:.1}", i.world[0], i.world[1]) });
            });
        });
    }

    fn matrix(&mut self, ui: &mut Ui, p: &mut Params) {
        ui.horizontal(|ui| {
            if ui.button("New random forces").clicked() { p.seed = time_seed(); p.new_matrix(); }
            if ui.button("Zero").clicked() { p.matrix.iter_mut().for_each(|v| *v = 0.0); }
            if ui.button("Mirror").on_hover_text("Make every pair of types treat each other the same way").clicked() {
                for a in 0..p.types { for b in 0..a { p.matrix[a * p.types + b] = p.matrix[b * p.types + a]; } }
            }
        });
        if combo(ui, "random kind", &mut p.dist, &Dist::ALL) { p.new_matrix(); }
        let mut t = p.types;
        sl(ui, &mut t, 1..=MAX_TYPES, "types", "Changing this restarts the simulation");
        if t != p.types { p.set_types(t); }
        ui.label(RichText::new("Row reacts to column. Green attracts, red repels. Drag a square to change it, double-click for zero, click a colour to edit it.").weak().small());
        let n = p.types;
        let cs = ((ui.available_width() - 6.0) / (n + 1) as f32).min(34.0);
        let (area, _) = ui.allocate_exact_size(egui::vec2(cs * (n + 1) as f32, cs * (n + 1) as f32), egui::Sense::hover());
        let cell = |x: usize, y: usize| egui::Rect::from_min_size(area.min + egui::vec2(x as f32 * cs, y as f32 * cs), egui::vec2(cs, cs)).shrink(1.0);
        for k in 0..n {
            let c = c32(p.color(k));
            for (id, r) in [cell(k + 1, 0), cell(0, k + 1)].into_iter().enumerate() {
                ui.painter().circle_filled(r.center(), cs * 0.32, c);
                let resp = ui.interact(r, ui.scope_id().with(("col", k, id)), egui::Sense::click());
                egui::Popup::menu(&resp).close_behavior(egui::PopupCloseBehavior::CloseOnClickOutside).show(|ui| {
                    let mut v = p.color(k);
                    ui.label(format!("Colour of type {}", k + 1));
                    let mut c = c32(v);
                    if egui::color_picker::color_picker_color32(ui, &mut c, egui::color_picker::Alpha::Opaque) {
                        v = [c.r() as f32 / 255.0, c.g() as f32 / 255.0, c.b() as f32 / 255.0];
                        let mut all: Vec<_> = (0..MAX_TYPES).map(|i| p.color(i)).collect();
                        all[k] = v;
                        p.custom_colors = Some(all);
                    }
                });
            }
        }
        for a in 0..n { for b in 0..n {
            let r = cell(b + 1, a + 1);
            let resp = ui.interact(r, ui.scope_id().with(("m", a, b)), egui::Sense::click_and_drag());
            let v = &mut p.matrix[a * n + b];
            if resp.dragged() { let d = resp.drag_delta(); *v = (*v + (d.x - d.y) * 0.01).clamp(-1.0, 1.0); }
            if resp.double_clicked() { *v = 0.0; }
            let k = v.abs().powf(0.7);
            let c = if *v > 0.0 { [0.08, 0.12 + 0.62 * k, 0.14] } else { [0.12 + 0.72 * k, 0.1, 0.12] };
            ui.painter().rect_filled(r, 3.0, c32(c));
            if cs > 25.0 { ui.painter().text(r.center(), egui::Align2::CENTER_CENTER, format!("{:.1}", *v), egui::FontId::proportional(10.5), Color32::from_white_alpha(190)); }
            if resp.hovered() || resp.dragged() { ui.painter().rect_stroke(r, 3.0, egui::Stroke::new(1.5, Color32::WHITE), egui::StrokeKind::Inside); }
            resp.on_hover_text(format!("Type {} reacts to type {}: {:.2}", a + 1, b + 1, *v));
        } }
    }

    fn environment(&mut self, ui: &mut Ui, p: &mut Params) {
        let mut e = p.env;
        if combo(ui, "environment", &mut e, &Env::ALL) { p.apply_env(e); }
        if p.env != Env::Void && p.env != Env::Funnel && !p.energy { ui.label(RichText::new("Its energy zones need Life energy, chosen on the start screen.").weak().small()); }
        let en = p.energy;
        match p.env {
            Env::Void => {}
            Env::Gradient => if en { sl(ui, &mut p.grad_min, -2.0..=2.0, "left side", "Energy per second"); sl(ui, &mut p.grad_max, -2.0..=2.0, "right side", "Energy per second"); }
            Env::Bridge => { sl(ui, &mut p.gaps, 0..=40, "gaps", ""); sl(ui, &mut p.opening, 0.005..=0.3, "gap width", ""); if en { sl(ui, &mut p.boost, 0.0..=2.0, "boost", ""); sl(ui, &mut p.boost_width, 0.0..=1.0, "boost width", ""); } }
            Env::Rings => if en { sl(ui, &mut p.center_radius, 0.02..=0.45, "centre radius", ""); sl(ui, &mut p.ring_width, 0.01..=0.3, "ring width", ""); sl(ui, &mut p.rings, 1..=16, "rings", ""); sl(ui, &mut p.boost, 0.0..=2.0, "boost", ""); sl(ui, &mut p.poison, -2.0..=0.0, "poison", ""); }
            Env::Maze => { sl(ui, &mut p.maze_cells, 2..=64, "cells", ""); if en { sl(ui, &mut p.boost, 0.0..=2.0, "boost", ""); sl(ui, &mut p.boost_start, 0.0..=2.0, "boost from", ""); } }
            Env::CircularMaze => { sl(ui, &mut p.rings, 1..=32, "rings", ""); sl(ui, &mut p.sectors, 3..=96, "sectors", ""); if en { sl(ui, &mut p.boost, 0.0..=2.0, "boost", ""); } }
            Env::MaxwellDaemon => { sl(ui, &mut p.opening, 0.0..=1.0, "opening", ""); if en { sl(ui, &mut p.boost, 0.0..=2.0, "boost", ""); sl(ui, &mut p.poison, 0.0..=2.0, "poison", ""); } }
            Env::Funnel => if en { sl(ui, &mut p.poison, 0.0..=2.0, "poison", ""); }
        }
        if matches!(p.env, Env::Maze | Env::CircularMaze) && ui.button("New maze").clicked() { p.env_seed = time_seed(); }
        sl(ui, &mut p.aspect, 0.25..=4.0, "world width / height", "Changing this restarts the simulation");
        ui.add_space(4.0);
        ui.checkbox(&mut self.draw_walls, "Draw walls with the mouse");
        ui.horizontal(|ui| {
            if ui.add_enabled(!p.user_walls.is_empty(), egui::Button::new("Undo wall")).clicked() { p.user_walls.pop(); }
            if ui.add_enabled(!p.user_walls.is_empty(), egui::Button::new("Clear walls")).clicked() { p.user_walls.clear(); }
        });
        sl(ui, &mut p.wall_tol, 0.002..=0.1, "wall thickness", "Particles are stopped within this distance");
    }

    fn layout(&mut self, ui: &mut Ui, p: &mut Params, acts: &mut Vec<Act>) {
        combo(ui, "layout", &mut p.init, &Init::ALL);
        match p.init {
            Init::Center => sl(ui, &mut p.spread, 0.01..=0.5, "spread", ""),
            Init::Ring => { sl(ui, &mut p.ring_r, 0.02..=0.5, "radius", ""); sl(ui, &mut p.ring_thick, 0.002..=0.2, "thickness", ""); }
            Init::Clusters => sl(ui, &mut p.clusters, 1..=1024, "clusters", ""),
            Init::Cppn => sl(ui, &mut p.cppn_hidden, 2..=64, "hidden units", "A small random neural network paints the pattern"),
            Init::Siren => { sl(ui, &mut p.siren_hidden, 2..=64, "hidden units", ""); sl(ui, &mut p.siren_layers, 1..=8, "layers", ""); sl(ui, &mut p.siren_omega, 1.0..=100.0, "frequency", ""); }
            _ => {}
        }
        if !p.d3 {
            ui.horizontal(|ui| {
                let r = ui.add(egui::TextEdit::singleline(&mut self.text).hint_text("Text to start from").desired_width(150.0));
                let enter = r.lost_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter));
                if ui.button("Use text").clicked() || enter { acts.push(Act::Text); }
            });
            if ui.button("Use an image...").on_hover_text("Each main colour becomes a type").clicked() { acts.push(Act::PickImage); }
            if self.image.is_some() {
                let (c, s) = (self.cut, self.sens);
                combo(ui, "remove background", &mut self.cut, &Cut::ALL);
                ui.add_enabled(self.cut != Cut::Everything, egui::Slider::new(&mut self.sens, 0.02..=1.0).text("sensitivity"));
                if c != self.cut || (s != self.sens && !ui.input(|i| i.pointer.any_down())) || ui.button("Apply").clicked() { acts.push(Act::Image); }
            }
        }
        if ui.button("Restart with a new seed").clicked() { p.seed = time_seed(); acts.push(Act::Restart); }
    }
}

fn physics(ui: &mut Ui, p: &mut Params) {
    log(ui, &mut p.rmax, 0.01..=0.4, "interaction radius", "How far a particle can feel. Doubling it means four times the work in 2D, eight in 3D.");
    let r = p.rmax;
    p.beta = p.beta.min(r * 0.95);
    sl(ui, &mut p.beta, 0.001..=r * 0.95, "personal space", "Particles closer than this always repel");
    log(ui, &mut p.force, 0.001..=2.0, "force", "");
    sl(ui, &mut p.friction, 0.0..=100.0, "friction", "");
    log(ui, &mut p.dt, 0.001..=0.1, "time step", "Up and Down keys");
    sl(ui, &mut p.steps_per_frame, 1..=32, "steps per frame", "Speeds up small simulations; Auto then finds a smaller maximum");
    sl(ui, &mut p.temperature, 0.0..=1.0, "temperature", "Random jitter");
    sl(ui, &mut p.gravity[0], -5.0..=5.0, "gravity x", "");
    sl(ui, &mut p.gravity[1], -5.0..=5.0, "gravity y", "");
    if p.d3 { sl(ui, &mut p.gravity[2], -5.0..=5.0, "gravity z", ""); }
    ui.checkbox(&mut p.wrap, "Edges wrap around");
    if ui.button("Default physics").clicked() {
        let d = Params::default();
        (p.rmax, p.beta, p.force, p.friction, p.dt, p.temperature, p.gravity, p.steps_per_frame) = (d.rmax, d.beta, d.force, d.friction, d.dt, d.temperature, d.gravity, d.steps_per_frame);
    }
}
fn energy(ui: &mut Ui, p: &mut Params) {
    sl(ui, &mut p.e_rate, -2.0..=1.0, "energy per second", "Negative drains every particle");
    if p.env != Env::Void { ui.checkbox(&mut p.e_scale, "Slow energy in larger worlds").on_hover_text("Distances grow with the particle count. This keeps an environment about as hard to cross as in a small world."); }
    sl(ui, &mut p.e_threshold, 0.0..=1.0, "dies below", "");
    sl(ui, &mut p.e_init, 0.01..=5.0, "starting energy", "");
    if p.types > 1 { sl(ui, &mut p.food_types, 0..=p.types - 1, "food types", "The last types become food. Changing this restarts the simulation"); }
    if p.food_types > 0 {
        sl(ui, &mut p.food_fraction, 0.001..=0.5, "share of food", "Changing this restarts the simulation");
        sl(ui, &mut p.e_transfer, 0.0..=5.0, "food strength", "Energy per second from each food particle in reach");
        sl(ui, &mut p.e_radius, 0.005..=p.rmax, "food reach", "");
        if !p.d3 { ui.checkbox(&mut p.show_food_links, "Show feeding lines"); }
    }
}
fn look(ui: &mut Ui, p: &mut Params) {
    let names: Vec<(usize, &str)> = PALETTES.iter().enumerate().map(|(i, x)| (i, x.0)).collect();
    if combo(ui, "palette", &mut p.palette, &names) { p.custom_colors = None; }
    if p.custom_colors.is_some() && ui.button("Back to palette colours").clicked() { p.custom_colors = None; }
    combo(ui, "shape", &mut p.shape, &[(0, "circle"), (1, "square"), (2, "diamond"), (3, "pixel")]);
    log(ui, &mut p.psize, 0.0005..=0.03, "size", "");
    sl(ui, &mut p.softness, 0.0..=1.0, "softness", "");
    sl(ui, &mut p.opacity, 0.02..=1.0, "opacity", "");
    combo(ui, "blending", &mut p.additive, &[(true, "glowing"), (false, "solid")]);
    log(ui, &mut p.exposure, 0.05..=20.0, "brightness", "");
    ui.checkbox(&mut p.auto_exposure, "Match brightness to the zoom");
    sl(ui, &mut p.bloom, 0.0..=2.0, "glow", "");
    ui.checkbox(&mut p.isolation, "Dim lonely particles").on_hover_text("Brings out the structures");
    let bg: Vec<(usize, &str)> = BACKGROUNDS.iter().enumerate().map(|(i, x)| (i, x.0)).collect();
    combo(ui, "background", &mut p.background, &bg);
}
