//! The Graphite home texture in its own Core Animation layer, as the SwiftUI app does with its
//! `SKView` (UI-RUNE-FIX F5).
//!
//! A `CAMetalLayer` of ours sits under Rune's Metal layer in the window's content view. It paints
//! the canvas and the moving texture at 30 fps from its own thread and device; on the home screen
//! the app's root has no fill, so Rune clears to transparent and only composes the title, the
//! composer and the sidebar over it, redrawing nothing while the texture moves. Core Animation
//! composites the two layers, as it composites the SwiftUI app's layers.
//!
//! Layers take no clicks, so winit's view keeps every event. Everything AppKit and Core
//! Animation is touched on the main thread (`show`, `hide`, the occlusion check); the thread
//! only renders into the layer's drawables. If the layer cannot be made (no window: headless
//! snapshots), `available()` turns false and the compositor draws the texture itself again.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

use objc2::encode::{Encode, Encoding, RefEncode};
use objc2::rc::Retained;
use objc2::runtime::AnyObject;
use objc2::{class, msg_send};
use rune::wgpu;

use crate::aurora::{self, Look, Playback};
use crate::aurora_gpu::{Engine, step};

/// Off with `MLXL3_RUNE_NATIVE_HOME=0` (A/B runs), and after a failure to make the layer.
static AVAILABLE: AtomicBool = AtomicBool::new(true);

pub fn available() -> bool {
    static ENV: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENV.get_or_init(|| std::env::var_os("MLXL3_RUNE_NATIVE_HOME").is_none_or(|v| v != "0"))
        && AVAILABLE.load(Ordering::Relaxed)
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct CGPoint {
    x: f64,
    y: f64,
}
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct CGSize {
    width: f64,
    height: f64,
}
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct CGRect {
    origin: CGPoint,
    size: CGSize,
}
// SAFETY: the layouts above are CoreGraphics' (two f64 each, nested), with their type encodings.
unsafe impl Encode for CGPoint {
    const ENCODING: Encoding = Encoding::Struct("CGPoint", &[f64::ENCODING, f64::ENCODING]);
}
unsafe impl Encode for CGSize {
    const ENCODING: Encoding = Encoding::Struct("CGSize", &[f64::ENCODING, f64::ENCODING]);
}
unsafe impl Encode for CGRect {
    const ENCODING: Encoding = Encoding::Struct("CGRect", &[CGPoint::ENCODING, CGSize::ENCODING]);
}

#[repr(C)]
struct CGColor {
    _p: [u8; 0],
}
#[repr(C)]
struct CGColorSpace {
    _p: [u8; 0],
}
// SAFETY: opaque CoreGraphics types, passed only by pointer.
unsafe impl RefEncode for CGColor {
    const ENCODING_REF: Encoding = Encoding::Pointer(&Encoding::Struct("CGColor", &[]));
}
unsafe impl RefEncode for CGColorSpace {
    const ENCODING_REF: Encoding = Encoding::Pointer(&Encoding::Struct("CGColorSpace", &[]));
}

#[link(name = "CoreGraphics", kind = "framework")]
unsafe extern "C" {
    fn CGColorCreateSRGB(r: f64, g: f64, b: f64, a: f64) -> *mut std::ffi::c_void;
    fn CGColorRelease(c: *mut CGColor);
    fn CGColorSpaceCreateWithName(name: *const AnyObject) -> *mut std::ffi::c_void;
    fn CGColorSpaceRelease(s: *mut CGColorSpace);
    static kCGColorSpaceSRGB: *const AnyObject;
}

/// What the layer draws, from the app's last Rune frame.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HomeLook {
    /// The texture's place in the window, in pixels (Rune's effect slot), and pixels per point.
    pub rect: [f32; 4],
    pub scale: f32,
    /// Rune blends sRGB-encoded values (`Frame::srgb_blend`): the layer does the same.
    pub srgb_blend: bool,
    pub tint: [f32; 3],
    pub opacity: f32,
    /// The canvas, sRGB-encoded.
    pub canvas: [f32; 3],
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct Params {
    look: HomeLook,
    drawable: [u32; 2],
    active: bool,
    quit: bool,
}

struct Shared {
    params: Mutex<Params>,
    wake: Condvar,
    /// The window is on screen (`NSWindowOcclusionStateVisible`) and the app active, read on the main thread.
    visible: AtomicBool,
}

/// Main-thread handle: the layer, the window it lives in, and the render thread.
#[derive(Default)]
pub struct HomeLayer {
    made: Option<Made>,
}

struct Made {
    layer: Retained<AnyObject>,
    window: Retained<AnyObject>,
    shared: Arc<Shared>,
    shown: bool,
}

/// `[CATransaction begin]; setDisableActions:YES; … commit`: no implicit animation of the frame.
fn quietly(f: impl FnOnce()) {
    // SAFETY: CATransaction class methods on the main thread, balanced.
    unsafe {
        let _: () = msg_send![class!(CATransaction), begin];
        let _: () = msg_send![class!(CATransaction), setDisableActions: true];
    }
    f();
    unsafe {
        let _: () = msg_send![class!(CATransaction), commit];
    }
}

impl HomeLayer {
    /// Shows the texture at `look`'s place; makes the layer on first use. False if it cannot be
    /// made (then `available()` is false from now on).
    pub fn show(&mut self, look: HomeLook) -> bool {
        if self.made.is_none() {
            match make() {
                Some(m) => self.made = Some(m),
                None => {
                    AVAILABLE.store(false, Ordering::Relaxed);
                    return false;
                }
            }
        }
        let m = self.made.as_mut().unwrap();
        // SAFETY: AppKit/CA reads and writes on the main thread, on objects `m` retains.
        let drawable = unsafe {
            let view: *mut AnyObject = msg_send![&*m.window, contentView];
            let root: *mut AnyObject = msg_send![view, layer];
            let bounds: CGRect = msg_send![root, bounds];
            let scale: f64 = msg_send![&*m.window, backingScaleFactor];
            quietly(|| {
                let _: () = msg_send![&*m.layer, setFrame: bounds];
                let _: () = msg_send![&*m.layer, setContentsScale: scale];
                let c: *mut CGColor = CGColorCreateSRGB(
                    look.canvas[0] as f64,
                    look.canvas[1] as f64,
                    look.canvas[2] as f64,
                    1.0,
                )
                .cast();
                let _: () = msg_send![&*m.layer, setBackgroundColor: c];
                CGColorRelease(c);
                if !m.shown {
                    let _: () = msg_send![&*m.layer, setHidden: false];
                }
            });
            [
                (bounds.size.width * scale).round().max(1.0) as u32,
                (bounds.size.height * scale).round().max(1.0) as u32,
            ]
        };
        m.shown = true;
        m.shared
            .visible
            .store(occluded_visible(&m.window), Ordering::Relaxed);
        let mut p = m.shared.params.lock().unwrap();
        let next = Params {
            look,
            drawable,
            active: true,
            quit: false,
        };
        if *p != next {
            *p = next;
            m.shared.wake.notify_all()
        }
        true
    }

    /// Hides the layer and parks the thread (a conversation, Settings, another style).
    pub fn hide(&mut self) {
        let Some(m) = self.made.as_mut() else { return };
        if !m.shown {
            return;
        }
        // SAFETY: main thread, retained layer.
        quietly(|| unsafe {
            let _: () = msg_send![&*m.layer, setHidden: true];
        });
        m.shown = false;
        m.shared.params.lock().unwrap().active = false;
    }
}

impl Drop for HomeLayer {
    fn drop(&mut self) {
        if let Some(m) = &self.made {
            m.shared.params.lock().unwrap().quit = true;
            m.shared.wake.notify_all();
        }
    }
}

fn occluded_visible(window: &AnyObject) -> bool {
    // Diagnostic only (UI-RUNE-FIX F6): render even when hidden, to time the layer's own cost.
    static IGNORE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if *IGNORE.get_or_init(|| std::env::var_os("MLXL3_RUNE_HOME_IGNORE_OCCLUSION").is_some()) {
        return true;
    }
    // SAFETY: main thread. NSWindowOcclusionStateVisible = 1 << 1.
    let state: usize = unsafe { msg_send![window, occlusionState] };
    // Like the SwiftUI app (`scenePhase == .active`), the texture holds still while the app is
    // not the active one; `MLXL3_BENCH_ANIMATE_INACTIVE` keeps it moving for background benches.
    static BENCH: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let active = *BENCH.get_or_init(|| std::env::var_os("MLXL3_BENCH_ANIMATE_INACTIVE").is_some())
        || unsafe {
            let app: *mut AnyObject = msg_send![class!(NSApplication), sharedApplication];
            let active: bool = msg_send![app, isActive];
            active
        };
    state & 2 != 0 && active
}

/// Finds the app's window (the one whose content layer holds Rune's `CAMetalLayer`), puts a
/// layer of ours under Rune's, and starts the render thread.
fn make() -> Option<Made> {
    // SAFETY: main thread (the compositor renders there); every object is checked for nil and
    // retained before use.
    unsafe {
        let app: *mut AnyObject = msg_send![class!(NSApplication), sharedApplication];
        let windows: *mut AnyObject = msg_send![app.as_ref()?, windows];
        let count: usize = msg_send![windows.as_ref()?, count];
        let metal_class = class!(CAMetalLayer);
        for i in 0..count {
            let window: *mut AnyObject = msg_send![windows, objectAtIndex: i];
            let view: *mut AnyObject = msg_send![window, contentView];
            let Some(view) = view.as_ref() else { continue };
            let root: *mut AnyObject = msg_send![view, layer];
            let Some(root) = root.as_ref() else { continue };
            let sublayers: *mut AnyObject = msg_send![root, sublayers];
            let Some(sublayers) = sublayers.as_ref() else {
                continue;
            };
            let n: usize = msg_send![sublayers, count];
            let rune = (0..n)
                .map(|k| -> *mut AnyObject { msg_send![sublayers, objectAtIndex: k] })
                .find(|&l| {
                    let is: bool = msg_send![l, isKindOfClass: metal_class];
                    is
                })?;
            let layer: Retained<AnyObject> = msg_send![metal_class, new];
            let space: *mut CGColorSpace = CGColorSpaceCreateWithName(kCGColorSpaceSRGB).cast();
            quietly(|| {
                let _: () = msg_send![&*layer, setOpaque: true];
                let _: () = msg_send![&*layer, setColorspace: space];
                let _: () = msg_send![&*layer, setHidden: true];
                // Width and height sizable; under Rune's layer, which composites first by zPosition.
                let _: () = msg_send![&*layer, setAutoresizingMask: 18u32];
                let _: () = msg_send![root, insertSublayer: &*layer, below: rune];
                let _: () = msg_send![rune, setZPosition: 1.0f64];
            });
            CGColorSpaceRelease(space);
            let window = Retained::retain(window)?;
            let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
                backends: wgpu::Backends::METAL,
                ..wgpu::InstanceDescriptor::new_without_display_handle()
            });
            let surface = instance
                .create_surface_unsafe(wgpu::SurfaceTargetUnsafe::CoreAnimationLayer(
                    Retained::as_ptr(&layer) as *mut _,
                ))
                .ok()?;
            let shared = Arc::new(Shared {
                params: Mutex::new(Params {
                    look: HomeLook {
                        rect: [0.0; 4],
                        scale: 1.0,
                        srgb_blend: true,
                        tint: [1.0; 3],
                        opacity: 0.0,
                        canvas: [0.0; 3],
                    },
                    drawable: [1, 1],
                    active: false,
                    quit: false,
                }),
                wake: Condvar::new(),
                visible: AtomicBool::new(true),
            });
            let s = shared.clone();
            let window_ptr = Retained::as_ptr(&window) as usize;
            std::thread::Builder::new()
                .name("mlxl3-home-layer".into())
                .spawn(move || render_thread(instance, surface, s, window_ptr))
                .ok()?;
            return Some(Made {
                layer,
                window,
                shared,
                shown: false,
            });
        }
        None
    }
}

fn block_on<F: std::future::Future>(f: F) -> F::Output {
    let mut f = std::pin::pin!(f);
    let mut cx = std::task::Context::from_waker(std::task::Waker::noop());
    loop {
        if let std::task::Poll::Ready(v) = f.as_mut().poll(&mut cx) {
            return v;
        }
        std::thread::yield_now();
    }
}

fn bytes(values: [f32; 8]) -> [u8; 32] {
    let mut b = [0u8; 32];
    for (i, v) in values.into_iter().enumerate() {
        b[i * 4..i * 4 + 4].copy_from_slice(&v.to_le_bytes())
    }
    b
}

fn linear(c: f32) -> f64 {
    if c <= 0.04045 {
        c as f64 / 12.92
    } else {
        ((c as f64 + 0.055) / 1.055).powf(2.4)
    }
}

/// 30 fps while the home screen is up and the window is on screen; parked otherwise.
fn render_thread(
    instance: wgpu::Instance,
    surface: wgpu::Surface<'static>,
    shared: Arc<Shared>,
    window: usize,
) {
    let Some(adapter) = block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::LowPower,
        compatible_surface: Some(&surface),
        force_fallback_adapter: false,
        apply_limit_buckets: false,
    }))
    .ok() else {
        return;
    };
    let limits = wgpu::Limits {
        max_immediate_size: 32,
        ..wgpu::Limits::downlevel_defaults().using_resolution(adapter.limits())
    };
    let Ok((device, queue)) = block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        label: Some("home layer"),
        required_features: wgpu::Features::IMMEDIATES,
        required_limits: limits,
        ..Default::default()
    })) else {
        return;
    };
    let mut engine = Engine::new(&device, &queue, None);
    let mut configured: Option<([u32; 2], wgpu::TextureFormat)> = None;
    let (playback, mut elapsed, mut last) = (Playback::default(), 0.0f64, Instant::now());
    let mut checked = Instant::now() - Duration::from_secs(1);
    // The uniform changes with the size, tint or opacity only (the time rides in the immediates).
    let mut written: Option<[u8; 32]> = None;
    const PERIOD: Duration = Duration::from_nanos(33_333_333);
    loop {
        // The occlusion state is AppKit's: read it on the main thread, a few times a second.
        if checked.elapsed() >= Duration::from_millis(250) {
            checked = Instant::now();
            let s = shared.clone();
            dispatch2::DispatchQueue::main().exec_async(move || {
                // SAFETY: the window is retained by `Made` for the app's life; main thread.
                let w = unsafe { &*(window as *const AnyObject) };
                s.visible.store(occluded_visible(w), Ordering::Relaxed);
            });
        }
        let p = {
            let mut p = shared.params.lock().unwrap();
            while !p.quit && !(p.active && shared.visible.load(Ordering::Relaxed)) {
                p = shared
                    .wake
                    .wait_timeout(p, Duration::from_millis(250))
                    .unwrap()
                    .0;
                if checked.elapsed() >= Duration::from_millis(250) {
                    break;
                }
            }
            *p
        };
        if p.quit {
            return;
        }
        if !(p.active && shared.visible.load(Ordering::Relaxed)) {
            last = Instant::now();
            continue;
        }
        let started = Instant::now();
        let format = if p.look.srgb_blend {
            wgpu::TextureFormat::Bgra8Unorm
        } else {
            wgpu::TextureFormat::Bgra8UnormSrgb
        };
        if configured != Some((p.drawable, format)) {
            surface.configure(
                &device,
                &wgpu::SurfaceConfiguration {
                    usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
                    format,
                    width: p.drawable[0],
                    height: p.drawable[1],
                    present_mode: wgpu::PresentMode::Fifo,
                    desired_maximum_frame_latency: 2,
                    alpha_mode: wgpu::CompositeAlphaMode::Opaque,
                    view_formats: vec![],
                    // sRGB, as Rune's layer (`kCGColorSpaceSRGB`): the two layers' canvases match.
                    color_space: wgpu::SurfaceColorSpace::Srgb,
                },
            );
            configured = Some((p.drawable, format));
        }
        let (rect, scale) = (p.look.rect, p.look.scale.max(0.1));
        let points = [
            (rect[2] / scale).round().max(1.0) as u32,
            (rect[3] / scale).round().max(1.0) as u32,
        ];
        engine.halo_for(&device, &queue, Look::GraphiteHome, points);
        let now = Instant::now();
        elapsed = step(elapsed, true, (now - last).as_secs_f64());
        last = now;
        let cells = [
            points[0] as f32 / aurora::CELL_W,
            points[1] as f32 / aurora::CELL_H,
        ];
        let t = p.look.tint;
        let uniform = bytes([
            cells[0],
            cells[1],
            0.0,
            p.look.opacity,
            t[0],
            t[1],
            t[2],
            0.0,
        ]);
        if written != Some(uniform) {
            queue.write_buffer(&engine.params, 0, &uniform);
            written = Some(uniform)
        }
        let frame = match surface.get_current_texture() {
            wgpu::CurrentSurfaceTexture::Success(f)
            | wgpu::CurrentSurfaceTexture::Suboptimal(f) => f,
            _ => {
                configured = None;
                std::thread::sleep(PERIOD);
                continue;
            }
        };
        let view = frame.texture.create_view(&Default::default());
        let c = p.look.canvas;
        let clear = if p.look.srgb_blend {
            [c[0] as f64, c[1] as f64, c[2] as f64]
        } else {
            [linear(c[0]), linear(c[1]), linear(c[2])]
        };
        let mut encoder = device.create_command_encoder(&Default::default());
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("home layer"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &view,
                    resolve_target: None,
                    depth_slice: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color {
                            r: clear[0],
                            g: clear[1],
                            b: clear[2],
                            a: 1.0,
                        }),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                ..Default::default()
            });
            if let Some((group, _, _)) = engine.halo.as_ref() {
                let group = group.clone();
                pass.set_pipeline(engine.pipeline(&device, format));
                pass.set_bind_group(0, &group, &[]);
                pass.set_immediates(
                    0,
                    &bytes([
                        rect[0],
                        rect[1],
                        rect[2],
                        rect[3],
                        p.drawable[0] as f32,
                        p.drawable[1] as f32,
                        if p.look.srgb_blend { 1.0 } else { 0.0 },
                        playback.phase(elapsed) as f32,
                    ]),
                );
                pass.draw(0..4, 0..1);
            }
        }
        queue.submit([encoder.finish()]);
        queue.present(frame);
        if let Some(rest) = PERIOD.checked_sub(started.elapsed()) {
            std::thread::sleep(rest)
        }
    }
}
