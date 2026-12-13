//! The MLXL3 aurora, CPU side: the light, the four curtains, the glyph atlas and the playback
//! rate. Port of `StudioAurora.swift` (Desktop v2.0.6) and `aurora.js`, same formulas and
//! constants. The GPU half (the shader that prints the light in 5×8 cells) is in `aurora_gpu.rs`.

pub const CELL_W: f32 = 5.0;
pub const CELL_H: f32 = 8.0;
/// Light to dense; the shader blends neighbouring glyphs.
pub const ALPHABET: [char; 7] = ['.', ':', '-', '=', '+', 'x', 'X'];
/// Texels per point in the atlas: a 5×8 pt cell is 20×32 texels.
pub const ATLAS_SCALE: usize = 4;
pub const ATLAS_W: usize = 5 * ATLAS_SCALE * ALPHABET.len();
pub const ATLAS_H: usize = 8 * ATLAS_SCALE;

fn clamp01(v: f32) -> f32 {
    v.clamp(0.0, 1.0)
}

/// The light. `x` in [-1, 1] (left to right), `y` in [0, 1] (top to bottom). Straight colour and
/// alpha: a violet column fanning out above a curved white-hot foot.
pub fn light(x: f32, y: f32) -> ([f32; 3], f32) {
    let foot = 0.70 + 0.20 * x * x + 0.027 * (4.5 * x).sin();
    let d = foot - y;
    let span = 0.25 + 0.16 * d.max(0.0);
    let sq = |v: f32| v * v;
    let column = (-sq(x / span) - sq((d - 0.22) / 0.43)).exp();
    let rim = (-sq(x / 0.64) - sq(d / 0.064)).exp();
    let haze = (-sq(x / 0.66) - sq((d - 0.17) / 0.46)).exp();
    let hot = (-sq(x / 0.32) - sq((d - 0.055) / 0.10)).exp();
    let pink = (-sq((d - 0.14) / 0.19)).exp();
    let rgb = [
        clamp01(0.20 + 0.78 * pink + 0.64 * rim + 0.30 * hot),
        clamp01(0.022 + 0.10 * d.max(0.0) + 0.61 * hot),
        clamp01(0.98 - 0.55 * rim - 0.61 * hot),
    ];
    let fade = clamp01(y * 8.0) * clamp01((1.0 - x.abs()) * 8.0) * clamp01((1.0 - y) * 9.0);
    let alpha = (0.91 * column + 0.94 * rim + 0.24 * haze).min(1.0)
        * fade
        * (-sq((-d).max(0.0) / 0.09)).exp();
    (rgb, alpha)
}

struct Curtain {
    x: f32,
    scale: f32,
    hue: f32,
    strength: f32,
    y: f32,
}

const CURTAINS: [Curtain; 4] = [
    Curtain {
        x: 0.045,
        scale: 0.91,
        hue: -38.0,
        strength: 0.61,
        y: 0.64,
    },
    Curtain {
        x: 0.77,
        scale: 1.08,
        hue: 0.0,
        strength: 1.0,
        y: 0.64,
    },
    Curtain {
        x: 1.05,
        scale: 0.93,
        hue: 9.0,
        strength: 0.61,
        y: 0.64,
    },
    Curtain {
        x: 0.34,
        scale: 0.67,
        hue: -26.0,
        strength: 0.52,
        y: -0.03,
    },
];

/// Where one curtain lands, in points: centre, size, hue rotation and strength.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Frame {
    pub cx: f32,
    pub cy: f32,
    pub width: f32,
    pub height: f32,
    pub hue: f32,
    pub strength: f32,
}

pub fn curtain_frames(width: f32, height: f32, full_height: bool) -> [Frame; 4] {
    let plate = if full_height {
        height * 0.79
    } else {
        (height * 0.48).min(width * 0.42)
    };
    std::array::from_fn(|i| {
        let c = &CURTAINS[i];
        let w = (width * if full_height { 0.66 } else { 0.68 }).min(plate * 2.1) * c.scale;
        let h = plate * c.scale;
        let wobble = (i as f32).sin();
        Frame {
            cx: width * (c.x + 0.026 * wobble),
            cy: h * (if full_height { c.y } else { 0.31 } + 0.035 * wobble),
            width: w,
            height: h,
            hue: c.hue,
            strength: c.strength,
        }
    })
}

/// CSS `hue-rotate(deg)` on a straight colour, clamped like a canvas.
pub fn rotate_hue(rgb: [f32; 3], degrees: f32) -> [f32; 3] {
    if degrees == 0.0 {
        return rgb;
    }
    let (s, c) = degrees.to_radians().sin_cos();
    let m = [
        0.213 + 0.787 * c - 0.213 * s,
        0.715 - 0.715 * c - 0.715 * s,
        0.072 - 0.072 * c + 0.928 * s,
        0.213 - 0.213 * c + 0.143 * s,
        0.715 + 0.285 * c + 0.140 * s,
        0.072 - 0.072 * c - 0.283 * s,
        0.213 - 0.213 * c - 0.787 * s,
        0.715 - 0.715 * c + 0.715 * s,
        0.072 + 0.928 * c + 0.072 * s,
    ];
    let [r, g, b] = rgb;
    [
        clamp01(m[0] * r + m[1] * g + m[2] * b),
        clamp01(m[3] * r + m[4] * g + m[5] * b),
        clamp01(m[6] * r + m[7] * g + m[8] * b),
    ]
}

/// Which light a view prints.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Look {
    /// A landscape sampled on the glyph grid, without a halo.
    Estampe,
    /// Graphite (default since 2.1): one plate, monochrome type in the ink colour, on the home
    /// screen only, rising from the bottom (`StudioAurora.homePrint`, placement `.home`).
    GraphiteHome,
    /// Aurora ASCII (Desktop 2.0): four hue-shifted curtains of coloured light behind every view.
    AuroraAscii,
}

/// Graphite's single plate: 1.35× the view's width, its top 74 % showing above the bottom edge.
pub fn home_frame(width: f32, height: f32) -> Frame {
    let w = width * 1.35;
    let depth = w * 620.0 / 740.0;
    Frame {
        cx: width * 0.5,
        cy: height + depth * (0.5 - 0.74),
        width: w,
        height: depth,
        hue: 0.0,
        strength: 1.0,
    }
}

/// The plates a look prints over a view of `width`×`height` points.
pub fn frames(look: Look, width: f32, height: f32) -> Vec<Frame> {
    match look {
        Look::GraphiteHome => vec![home_frame(width, height)],
        Look::Estampe => vec![],
        Look::AuroraAscii => curtain_frames(width, height, true).to_vec(),
    }
}

/// The halo the shader reads: `frames` over a view of `width`×`height` points, at `texels`
/// resolution, premultiplied RGBA8. Each plate is the light evaluated analytically (the Mac and
/// web sample a 740×620 / 370×310 bitmap instead) and composited source-over.
pub fn halo(width: f32, height: f32, texels: (usize, usize), frames: &[Frame]) -> Vec<u8> {
    let (tw, th) = texels;
    let mut acc = vec![[0.0f32; 4]; tw * th];
    let (sx, sy) = (width / tw as f32, height / th as f32);
    for &f in frames {
        let (left, top) = (f.cx - f.width / 2.0, f.cy - f.height / 2.0);
        // Only the texels the curtain covers.
        let c0 = ((left / sx).floor().max(0.0)) as usize;
        let c1 = (((left + f.width) / sx).ceil().max(0.0) as usize).min(tw);
        let r0 = ((top / sy).floor().max(0.0)) as usize;
        let r1 = (((top + f.height) / sy).ceil().max(0.0) as usize).min(th);
        for row in r0..r1 {
            let y = ((row as f32 + 0.5) * sy - top) / f.height;
            if !(0.0..=1.0).contains(&y) {
                continue;
            }
            for col in c0..c1 {
                let x = 2.0 * ((col as f32 + 0.5) * sx - left) / f.width - 1.0;
                if !(-1.0..=1.0).contains(&x) {
                    continue;
                }
                let (rgb, alpha) = light(x, y);
                if alpha <= 0.0 {
                    continue;
                }
                let rgb = rotate_hue(rgb, f.hue);
                let a = alpha * f.strength;
                let dst = &mut acc[row * tw + col];
                let keep = 1.0 - a;
                *dst = [
                    rgb[0] * a + dst[0] * keep,
                    rgb[1] * a + dst[1] * keep,
                    rgb[2] * a + dst[2] * keep,
                    a + dst[3] * keep,
                ];
            }
        }
    }
    let to8 = |v: f32| (clamp01(v) * 255.0).round() as u8;
    let mut out = Vec::with_capacity(tw * th * 4);
    for [r, g, b, a] in acc {
        // Premultiplied: a channel never exceeds alpha after rounding.
        let a8 = to8(a);
        out.extend([to8(r).min(a8), to8(g).min(a8), to8(b).min(a8), a8]);
    }
    out
}

fn segment(p: [f32; 2], a: [f32; 2], b: [f32; 2]) -> f32 {
    let (ab, ap) = ([b[0] - a[0], b[1] - a[1]], [p[0] - a[0], p[1] - a[1]]);
    let t = ((ap[0] * ab[0] + ap[1] * ab[1]) / (ab[0] * ab[0] + ab[1] * ab[1]).max(1e-6))
        .clamp(0.0, 1.0);
    let (dx, dy) = (ap[0] - t * ab[0], ap[1] - t * ab[1]);
    (dx * dx + dy * dy).sqrt()
}

/// One glyph's strokes in cell points (5×8, baseline at 6.4 like Menlo 7 pt drawn at x = 0.4):
/// segments, and dots as zero-length segments.
fn strokes(glyph: char) -> &'static [([f32; 2], [f32; 2])] {
    match glyph {
        '.' => &[([2.5, 6.0], [2.5, 6.0])],
        ':' => &[([2.5, 6.0], [2.5, 6.0]), ([2.5, 3.2], [2.5, 3.2])],
        '-' => &[([1.3, 4.5], [3.7, 4.5])],
        '=' => &[([1.4, 3.8], [3.6, 3.8]), ([1.4, 5.2], [3.6, 5.2])],
        '+' => &[([0.9, 4.5], [4.1, 4.5]), ([2.5, 2.9], [2.5, 6.1])],
        'x' => &[([1.1, 2.7], [3.9, 6.3]), ([3.9, 2.7], [1.1, 6.3])],
        'X' => &[([0.9, 1.4], [4.1, 6.3]), ([4.1, 1.4], [0.9, 6.3])],
        _ => &[],
    }
}

/// The 7 glyphs side by side, `ATLAS_W`×`ATLAS_H` coverage bytes (R8). Drawn from strokes with
/// antialiased distance fields: a stand-in for the Menlo 7 pt atlas the Mac and web draw.
pub fn alphabet_atlas() -> Vec<u8> {
    let mut out = vec![0u8; ATLAS_W * ATLAS_H];
    let s = ATLAS_SCALE as f32;
    for (i, &glyph) in ALPHABET.iter().enumerate() {
        let (half_stroke, dot) = (0.36 * s, 0.5 * s);
        for ty in 0..ATLAS_H {
            for tx in 0..5 * ATLAS_SCALE {
                let p = [(tx as f32 + 0.5) / s, (ty as f32 + 0.5) / s];
                let mut cover = 0.0f32;
                for &(a, b) in strokes(glyph) {
                    let d = segment(p, a, b) * s;
                    let radius = if a == b { dot } else { half_stroke };
                    cover = cover.max(clamp01(radius - d + 0.5));
                }
                out[ty * ATLAS_W + i * 5 * ATLAS_SCALE + tx] = (cover * 255.0).round() as u8;
            }
        }
    }
    out
}

/// Integrates the playback rate so a speed change never makes the field jump: 1 unit/s idle,
/// 2 while generating; back-in/out over 2 s up, quartic ease-out over 2.6 s down.
/// Port of `AuroraPlayback` (StudioAurora.swift), same constants.
#[derive(Clone, Copy, Debug)]
pub struct Playback {
    start: f64,
    origin: f64,
    from: f64,
    target: f64,
    duration: f64,
}

impl Default for Playback {
    fn default() -> Self {
        Playback {
            start: 0.0,
            origin: 0.0,
            from: 1.0,
            target: 1.0,
            duration: 2.0,
        }
    }
}

impl Playback {
    pub fn set_generating(&mut self, busy: bool, time: f64) {
        let next = if busy { 2.0 } else { 1.0 };
        if next == self.target {
            return;
        }
        let progress = ((time - self.start) / self.duration).clamp(0.0, 1.0);
        self.origin = self.phase(time);
        self.from += (self.target - self.from) * self.curve(progress);
        self.start = time;
        self.target = next;
        self.duration = if busy { 2.0 } else { 2.6 };
    }

    pub fn phase(&self, time: f64) -> f64 {
        let elapsed = (time - self.start).max(0.0);
        let p = (elapsed / self.duration).min(1.0);
        self.origin
            + self.duration * (self.from * p + (self.target - self.from) * self.integral(p))
            + (elapsed - self.duration).max(0.0) * self.target
    }

    fn back(&self) -> f64 {
        if self.from < self.target && self.from - 0.11 * (self.target - self.from) >= 0.12 {
            1.70158 * 1.525
        } else {
            0.0
        }
    }

    fn curve(&self, p: f64) -> f64 {
        if self.target == 1.0 {
            return 1.0 - (1.0 - p).powi(4);
        }
        let c = self.back();
        let u = if p < 0.5 { 2.0 * p } else { 2.0 * (1.0 - p) };
        let value = u * u * ((c + 1.0) * u - c) / 2.0;
        if p < 0.5 { value } else { 1.0 - value }
    }

    fn integral(&self, p: f64) -> f64 {
        if self.target == 1.0 {
            return p + ((1.0 - p).powi(5) - 1.0) / 5.0;
        }
        let c = self.back();
        let u = p.min(1.0 - p);
        let leading = (c + 1.0) * u.powi(4) - (2.0 * c / 3.0) * u.powi(3);
        if p <= 0.5 { leading } else { p - 0.5 + leading }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_light_is_hot_at_the_foot_and_dark_off_the_plate() {
        let (rgb, a) = light(0.0, 0.70 - 0.055);
        assert!(
            a > 0.9 && rgb[0] > 0.9 && rgb[1] > 0.5,
            "white-hot foot: {rgb:?} {a}"
        );
        assert_eq!(light(0.0, 1.0).1, 0.0, "nothing on the bottom edge");
        assert_eq!(light(1.0, 0.4).1, 0.0, "nothing on the side edge");
        assert!(
            light(0.0, 0.95).1 < 1e-3 && light(0.0, 0.95).1 < light(0.0, 0.70).1 / 100.0,
            "the bottom edge under the foot is sharp"
        );
        let (violet, _) = light(0.0, 0.25);
        assert!(
            violet[2] > violet[0] && violet[2] > violet[1],
            "violet column above: {violet:?}"
        );
    }

    #[test]
    fn the_halo_is_premultiplied_and_empty_where_no_curtain_falls() {
        let (w, h) = (300usize, 200usize);
        let px = halo(
            1200.0,
            800.0,
            (w, h),
            &frames(Look::AuroraAscii, 1200.0, 800.0),
        );
        assert_eq!(px.len(), w * h * 4);
        assert!(
            px.chunks(4)
                .all(|p| p[0] <= p[3] && p[1] <= p[3] && p[2] <= p[3])
        );
        let lit = px.chunks(4).filter(|p| p[3] > 0).count();
        assert!(
            lit > w * h / 10 && lit < w * h,
            "the curtains cover part of the view: {lit}"
        );
        // The bottom-left corner sits under no curtain's plate.
        let corner = &px[((h - 1) * w) * 4..((h - 1) * w) * 4 + 4];
        assert_eq!(corner, [0, 0, 0, 0]);
    }

    #[test]
    fn the_graphite_plate_rises_from_the_bottom_only() {
        let (w, h) = (200usize, 150usize);
        let px = halo(
            1000.0,
            750.0,
            (w, h),
            &frames(Look::GraphiteHome, 1000.0, 750.0),
        );
        let row_alpha = |r: usize| {
            (0..w)
                .map(|c| px[(r * w + c) * 4 + 3] as u32)
                .max()
                .unwrap()
        };
        // The plate covers the whole view; the shader's `homeMask` clears the top half.
        let brightest = (0..h).max_by_key(|&r| row_alpha(r)).unwrap();
        assert!(
            brightest > h * 3 / 4,
            "the foot of the light sits near the bottom: row {brightest} of {h}"
        );
        assert!(
            row_alpha(h - 1) > 128,
            "and the light reaches the bottom edge"
        );
        let f = home_frame(1000.0, 750.0);
        assert!(
            (f.cy + f.height / 2.0 - (750.0 + 0.26 * f.height)).abs() < 1e-3,
            "26 % of the plate is below the edge"
        );
    }

    #[test]
    fn glyph_density_rises_along_the_alphabet() {
        let atlas = alphabet_atlas();
        let ink: Vec<u32> = (0..ALPHABET.len())
            .map(|i| {
                (0..ATLAS_H)
                    .flat_map(|y| (0..5 * ATLAS_SCALE).map(move |x| (y, x)))
                    .map(|(y, x)| atlas[y * ATLAS_W + i * 5 * ATLAS_SCALE + x] as u32)
                    .sum()
            })
            .collect();
        assert!(
            ink.windows(2).all(|w| w[0] < w[1]),
            "monotone density ramp: {ink:?}"
        );
        // A margin round every cell keeps neighbours from bleeding into each other.
        for i in 0..ALPHABET.len() {
            for y in 0..ATLAS_H {
                assert_eq!(
                    atlas[y * ATLAS_W + i * 5 * ATLAS_SCALE],
                    0,
                    "glyph {i} left edge"
                )
            }
        }
    }

    #[test]
    fn playback_never_jumps_and_runs_at_its_rate() {
        let mut p = Playback::default();
        let mut last = p.phase(0.0);
        let mut t = 0.0;
        let toggles = [(1.0, true), (1.7, false), (2.2, true), (6.0, false)];
        let mut next = 0;
        while t < 12.0 {
            if next < toggles.len() && t >= toggles[next].0 {
                let before = p.phase(t);
                let rate_before = (p.phase(t) - p.phase(t - 1e-4)) / 1e-4;
                p.set_generating(toggles[next].1, t);
                assert!((p.phase(t) - before).abs() < 1e-9, "continuous at {t}");
                // The speed changes smoothly too: no jump in rate when retargeting mid-ramp.
                let rate_after = (p.phase(t + 1e-4) - p.phase(t)) / 1e-4;
                assert!(
                    (rate_after - rate_before).abs() < 0.01,
                    "rate jumps at {t}: {rate_before} → {rate_after}"
                );
                next += 1;
            }
            t += 0.01;
            let now = p.phase(t);
            assert!(now >= last - 1e-9, "never runs backwards at {t}");
            last = now;
        }
        // Settled rates, by finite differences (an oracle independent of `curve`).
        let rate = |p: &Playback, t: f64| (p.phase(t + 1e-4) - p.phase(t - 1e-4)) / 2e-4;
        assert!((rate(&p, 11.0) - 1.0).abs() < 1e-6, "idle: 1 unit/s");
        let mut busy = Playback::default();
        busy.set_generating(true, 0.0);
        assert!(
            (rate(&busy, 3.0) - 2.0).abs() < 1e-6,
            "generating: 2 units/s"
        );
    }
}
