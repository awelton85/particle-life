//! Turns an image file or a line of text into a starting layout.
use crate::{params::Rng, sim::Picture};
use std::path::Path;

#[derive(Clone, Copy, PartialEq)]
pub enum Cut { Everything, Flood, Saturation, Threshold }
impl Cut { pub const ALL: [(Cut, &'static str); 4] = [(Cut::Flood, "flood fill from edges"), (Cut::Saturation, "saturation"), (Cut::Threshold, "brightness"), (Cut::Everything, "keep everything")]; }

fn lab(c: [f32; 3]) -> [f32; 3] {
    let l = c.map(|v| if v <= 0.04045 { v / 12.92 } else { ((v + 0.055) / 1.055).powf(2.4) });
    let f = |t: f32| if t > 0.008856 { t.cbrt() } else { 7.787 * t + 16.0 / 116.0 };
    let x = f((0.4124 * l[0] + 0.3576 * l[1] + 0.1805 * l[2]) / 0.95047);
    let y = f(0.2126 * l[0] + 0.7152 * l[1] + 0.0722 * l[2]);
    let z = f((0.0193 * l[0] + 0.1192 * l[1] + 0.9505 * l[2]) / 1.08883);
    [116.0 * y - 16.0, 500.0 * (x - y), 200.0 * (y - z)]
}
fn d2(a: [f32; 3], b: [f32; 3]) -> f32 { (0..3).map(|i| (a[i] - b[i]).powi(2)).sum() }

/// Colours are clustered into `types` groups (k-means in Lab), one particle type each.
pub fn from_image(path: &Path, types: usize, cut: Cut, sens: f32) -> Result<Picture, String> {
    let im = image::open(path).map_err(|e| e.to_string())?;
    let im = if im.width().max(im.height()) > 1024 { im.resize(1024, 1024, image::imageops::FilterType::Triangle) } else { im }.to_rgba8();
    let (w, h) = im.dimensions();
    let rgb: Vec<[f32; 3]> = im.pixels().map(|p| [p[0] as f32 / 255.0, p[1] as f32 / 255.0, p[2] as f32 / 255.0]).collect();
    let mut fg: Vec<bool> = im.pixels().map(|p| p[3] > 128).collect();
    if fg.iter().all(|&x| x) {
        match cut {
            Cut::Everything => {}
            Cut::Saturation => for (f, c) in fg.iter_mut().zip(&rgb) {
                let (mx, mn) = (c.iter().cloned().fold(0.0, f32::max), c.iter().cloned().fold(1.0, f32::min));
                *f = mx - mn > sens * 0.4;
            },
            Cut::Threshold => {
                let lum = |c: &[f32; 3]| 0.299 * c[0] + 0.587 * c[1] + 0.114 * c[2];
                let edge = lum(&rgb[0]);
                for (f, c) in fg.iter_mut().zip(&rgb) { *f = if edge > 0.5 { lum(c) < 1.0 - sens * 0.5 } else { lum(c) > sens * 0.5 }; }
            }
            Cut::Flood => {
                let (wi, hi) = (w as usize, h as usize);
                let mut todo: Vec<usize> = (0..wi).flat_map(|x| [x, (hi - 1) * wi + x]).chain((0..hi).flat_map(|y| [y * wi, y * wi + wi - 1])).collect();
                let tol = (sens * 0.35).powi(2);
                for &i in &todo { fg[i] = false; }
                while let Some(i) = todo.pop() {
                    let (x, y) = (i % wi, i / wi);
                    let mut go = |j: usize| if fg[j] && d2(rgb[i], rgb[j]) < tol { fg[j] = false; todo.push(j); };
                    if x > 0 { go(i - 1) } if x + 1 < wi { go(i + 1) } if y > 0 { go(i - wi) } if y + 1 < hi { go(i + wi) }
                }
            }
        }
    }
    let idx: Vec<usize> = (0..fg.len()).filter(|&i| fg[i]).collect();
    if idx.is_empty() { return Err("nothing left after removing the background; try another method or a lower sensitivity".into()); }
    let labs: Vec<[f32; 3]> = rgb.iter().map(|&c| lab(c)).collect();
    let step = (idx.len() / 20000).max(1);
    let samp: Vec<usize> = idx.iter().step_by(step).cloned().collect();
    // Farthest-point seeding, then Lloyd iterations.
    let mut r = Rng::new(3);
    let mut cen = vec![labs[samp[(r.f() * samp.len() as f32) as usize % samp.len()]]];
    while cen.len() < types {
        let far = *samp.iter().max_by(|&&a, &&b| { let m = |i: usize| cen.iter().map(|&c| d2(c, labs[i])).fold(f32::MAX, f32::min); m(a).total_cmp(&m(b)) }).unwrap();
        cen.push(labs[far]);
    }
    let near = |cen: &[[f32; 3]], v| (0..cen.len()).min_by(|&a, &b| d2(cen[a], v).total_cmp(&d2(cen[b], v))).unwrap();
    for _ in 0..20 {
        let mut s = vec![[0f32; 4]; types];
        for &i in &samp { let k = near(&cen, labs[i]); for c in 0..3 { s[k][c] += labs[i][c]; } s[k][3] += 1.0; }
        for k in 0..types { if s[k][3] > 0.0 { cen[k] = [s[k][0] / s[k][3], s[k][1] / s[k][3], s[k][2] / s[k][3]]; } }
    }
    let mut col = vec![[0f32; 4]; types];
    let px = idx.iter().map(|&i| {
        let k = near(&cen, labs[i]);
        for c in 0..3 { col[k][c] += rgb[i][c]; } col[k][3] += 1.0;
        (i as u32 % w) | (h - 1 - i as u32 / w) << 13 | (k as u32) << 26
    }).collect();
    let colors = col.iter().enumerate().map(|(k, c)| if c[3] > 0.0 { [c[0] / c[3], c[1] / c[3], c[2] / c[3]] } else { crate::params::PALETTES[0].1[k % 20] }).collect();
    Ok(Picture { w, h, px, colors: Some(colors) })
}

pub fn from_text(text: &str) -> Result<Picture, String> {
    use ab_glyph::{Font, FontRef, ScaleFont};
    let bytes = ["arialbd.ttf", "segoeuib.ttf", "arial.ttf"].iter().find_map(|f| std::fs::read(format!("C:/Windows/Fonts/{f}")).ok()).ok_or("no font found")?;
    let font = FontRef::try_from_slice(&bytes).map_err(|e| e.to_string())?;
    let mut size = 300.0;
    let width = |s: f32| { let f = font.as_scaled(s); text.chars().map(|c| f.h_advance(f.glyph_id(c))).sum::<f32>() };
    if width(size) > 7800.0 { size *= 7800.0 / width(size); }
    let f = font.as_scaled(size);
    let pad = size * 0.25;
    let (w, h) = ((width(size) + 2.0 * pad) as u32, (f.height() + 2.0 * pad * 0.5) as u32);
    let (mut x, base, mut px) = (pad, pad * 0.5 + f.ascent(), vec![]);
    for c in text.chars() {
        let g = f.glyph_id(c);
        if let Some(o) = font.outline_glyph(g.with_scale_and_position(size, ab_glyph::point(x, base))) {
            let b = o.px_bounds();
            o.draw(|gx, gy, v| { let (q, y) = (b.min.x as i32 + gx as i32, b.min.y as i32 + gy as i32);
                if v > 0.5 && q >= 0 && y >= 0 && (q as u32) < w && (y as u32) < h { px.push(q as u32 | (h - 1 - y as u32) << 13 | 63 << 26); } });
        }
        x += f.h_advance(g);
    }
    if px.is_empty() { return Err("type some text first".into()); }
    Ok(Picture { w, h, px, colors: None })
}
