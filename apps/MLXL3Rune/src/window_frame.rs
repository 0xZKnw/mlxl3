//! Keep the last usable main window across launches. Rune handles display changes
//! and converts physical coordinates to desktop points using the saved scale.
#[cfg(not(kani))]
use crate::defaults::Defaults;
#[cfg(not(kani))]
use rune::WindowPlacement;

pub const MIN_SIZE: (f32, f32) = (820., 600.);
#[cfg(not(kani))]
const KEY: &str = "trellisMainWindowFrameV1";

#[cfg_attr(not(kani), derive(serde::Serialize, serde::Deserialize))]
struct Frame {
    position: (i32, i32),
    size: (u32, u32),
    scale: f64,
    maximized: bool,
}

impl Frame {
    fn valid(&self) -> bool {
        let (w, h) = self.size;
        // Bound native surface allocations even if the defaults file was damaged.
        (1.0..=4.0).contains(&self.scale)
            && w <= 16384
            && h <= 16384
            && f64::from(w) >= f64::from(MIN_SIZE.0) * self.scale
            && f64::from(h) >= f64::from(MIN_SIZE.1) * self.scale
    }
}

#[cfg(not(kani))]
pub fn save(d: &Defaults, p: WindowPlacement) {
    // Zoom and Fill are windowed. A separate full-screen Space and a minimized
    // window must never replace the last usable frame.
    if p.full_screen || p.minimized {
        return;
    }
    let frame = Frame {
        position: p.position,
        size: p.content_size,
        scale: p.scale,
        maximized: p.maximized,
    };
    if !frame.valid() {
        return;
    }
    if let Ok(data) = serde_json::to_vec(&frame) {
        d.set_data(KEY, &data);
    }
}

#[cfg(not(kani))]
pub fn restore(d: &Defaults) -> Option<WindowPlacement> {
    let frame: Frame = serde_json::from_slice(&d.data(KEY)?).ok()?;
    frame.valid().then_some(WindowPlacement {
        position: frame.position,
        content_size: frame.size,
        scale: frame.scale,
        maximized: frame.maximized,
        ..Default::default()
    })
}

// Work in desktop points. Keep a window where the user left it if it fits.
// When even the minimum is larger than the work area, keep the top left accessible.
fn fit_axis(start: i32, length: u32, origin: i32, available: u32, minimum: u32) -> (i32, u32) {
    let length = length.min(available).max(minimum);
    let last = origin.saturating_add_unsigned(available.saturating_sub(length));
    (start.clamp(origin, last), length)
}

#[cfg(not(kani))]
pub fn fit(window: Option<&rune::WindowHandle>) {
    let Some(window) = window else { return };
    let Some(frame) = window.placement() else {
        return;
    };
    if frame.minimized || frame.full_screen || frame.maximized {
        // AppKit manages a native zoom or Space itself.
        return;
    }
    let Some(screen) = window
        .display()
        .or_else(|| rune::displays().into_iter().find(|d| d.primary))
    else {
        return;
    };
    let ((x, y), (w, h)) = screen.work_area();
    if w == 0 || h == 0 || !screen.scale.is_finite() || screen.scale <= 0. {
        return;
    }
    let (left, top) = frame.logical_position();
    let (width, height) = frame.logical_content_size();
    let axis = |position: f64, size: f32, origin: i32, available: u32, min: f32| {
        fit_axis(
            position.round() as i32,
            size.round() as u32,
            (f64::from(origin) / screen.scale).round() as i32,
            (f64::from(available) / screen.scale).floor() as u32,
            min as u32,
        )
    };
    let (new_x, new_width) = axis(left, width, x, w, MIN_SIZE.0);
    let (new_y, new_height) = axis(top, height, y, h, MIN_SIZE.1);
    let size = (new_width as f32, new_height as f32);
    if size != (width.round(), height.round()) {
        window.resize_instant(size);
    }
    let position = (f64::from(new_x), f64::from(new_y));
    if position != (left.round(), top.round()) {
        window.set_logical_position(position);
    }
}

#[cfg(kani)]
#[kani::proof]
fn window_frame_bounds() {
    let (w, h, scale): (u32, u32, f64) = (kani::any(), kani::any(), kani::any());
    let f = Frame {
        position: (kani::any(), kani::any()),
        size: (w, h),
        scale,
        maximized: kani::any(),
    };
    if f.valid() {
        assert!(scale.is_finite() && scale >= 1. && scale <= 4.);
        assert!((820..=16384).contains(&w) && (600..=16384).contains(&h));
        if scale == 2. {
            assert!(w >= 1640 && h >= 1200);
        }
    }
    kani::cover!(f.valid() && f.maximized && f.position.0 < 0 && scale == 2.);
    kani::cover!(f.valid() && !f.maximized && w == 820 && h == 600);
    kani::cover!(!f.valid() && scale.is_nan());

    let (x, width, origin, available, min): (i32, u32, i32, u32, u32) = (
        kani::any(),
        kani::any(),
        kani::any(),
        kani::any(),
        kani::any(),
    );
    let (left, size) = fit_axis(x, width, origin, available, min);
    assert!(left >= origin && size >= min);
    if available >= min {
        assert!(i64::from(left) + i64::from(size) <= i64::from(origin) + i64::from(available));
    } else {
        assert!(left == origin && size == min);
    }
    assert_eq!(fit_axis(left, size, origin, available, min), (left, size));
    kani::cover!(origin < 0 && left < 0 && width > available && size == available && min == 820);
    kani::cover!(available < min && origin > 0 && left == origin);
}

#[cfg(not(kani))]
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn screen_changes_preserve_visible_frames_and_keep_the_dock_clear() {
        assert_eq!(fit_axis(-1350, 980, -1440, 1440, 820), (-1350, 980));
        assert_eq!(fit_axis(-1350, 980, 0, 1512, 820), (0, 980));
        assert_eq!(fit_axis(0, 1512, 64, 1448, 820), (64, 1448));
        assert_eq!(fit_axis(40, 1000, 32, 896, 600), (32, 896));
        assert_eq!(fit_axis(70, 900, 24, 560, 600), (24, 600));
    }

    #[test]
    fn relaunch_keeps_zoom_and_fill_but_never_restores_a_hidden_window() {
        let domain = format!("io.mlxl3.rune.window.{}", crate::store::uuid());
        let d = Defaults::open(&domain).unwrap();
        assert!(restore(&d).is_none());
        for maximized in [true, false] {
            let frame = WindowPlacement {
                position: (-3024, 64),
                content_size: (3024, 1792),
                scale: 2.,
                maximized,
                ..Default::default()
            };
            save(&d, frame);
            save(
                &d,
                WindowPlacement {
                    minimized: true,
                    position: (0, 0),
                    ..frame
                },
            );
            save(
                &d,
                WindowPlacement {
                    full_screen: true,
                    content_size: (3024, 1964),
                    ..frame
                },
            );
            save(
                &d,
                WindowPlacement {
                    content_size: (1, 1),
                    ..frame
                },
            );
            let reopened = restore(&Defaults::open(&domain).unwrap()).unwrap();
            assert_eq!(reopened, frame);
            assert_eq!(reopened.logical_position(), (-1512., 32.));
            assert_eq!(reopened.logical_content_size(), (1512., 896.));
        }
        let smaller = WindowPlacement {
            position: (140, 60),
            content_size: (920, 680),
            scale: 1.,
            ..Default::default()
        };
        save(&d, smaller);
        assert_eq!(restore(&d), Some(smaller));
        for bad in [
            b"broken".as_slice(),
            br#"{"position":[0,0],"size":[20000,1000],"scale":1,"maximized":true}"#,
            br#"{"position":[0,0],"size":[1900,1350],"scale":0,"maximized":false}"#,
        ] {
            d.set_data(KEY, bad);
            assert!(restore(&d).is_none());
        }
        d.remove_domain();
    }
}
