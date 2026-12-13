//! The aurora shader at an `El::effect` slot: the light printed in fixed 5×8 pt cells, one of
//! seven glyphs per cell chosen by the light's intensity. WGSL port of the Mac app's two
//! SpriteKit shaders (`StudioAurora.swift`, main at 62754f63a): `monochromeShaderSource`, the
//! Graphite home texture (default style since 2.1), and `shaderSource`, the Aurora ASCII style.

use rune::compose::{Compositor, DeviceKey, Frame};
use rune::wgpu;
use std::collections::HashMap;

use crate::aurora::{self, ATLAS_H, ATLAS_W, Look, Playback};

pub const SLOT: u32 = 7;

const SHADER: &str = r#"
// mode 0: Graphite monochrome type in `tint`, masked to the lower half; 1: monochrome Aurora ASCII, 2: smooth Aurora.
struct Params { cells: vec2<f32>, time: f32, opacity: f32, tint: vec3<f32>, mode: f32 }
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var halo: texture_2d<f32>;
@group(0) @binding(2) var alphabet: texture_2d<f32>;
@group(0) @binding(3) var smooth_: sampler;

// Where the slot is in the pass's target, in pixels, and whether the target takes sRGB-encoded colours.
// `time` rides here, not in `params`: the native home layer then writes no buffer per frame.
struct Place { rect: vec4<f32>, viewport: vec2<f32>, encoded: f32, time: f32 }
var<immediate> place: Place;

struct Out { @builtin(position) position: vec4<f32>, @location(0) uv: vec2<f32> }

@vertex
fn vs(@builtin(vertex_index) i: u32) -> Out {
    var corner = vec2<f32>(f32(i & 1u), f32(i >> 1u));
    // Graphite's `homeMask` is zero above the middle: draw only the lower half (same uv there).
    if (params.mode < 0.5) { corner.y = 0.5 + 0.5 * corner.y; }
    let at = (place.rect.xy + corner * place.rect.zw) / place.viewport * 2.0 - 1.0;
    return Out(vec4<f32>(at.x, -at.y, 0.0, 1.0), corner);   // uv: y grows downward
}

fn light_uv(p: vec2<f32>, t: f32) -> vec2<f32> {
    let drift = vec2<f32>(0.014 * (sin(4.0 * p.y + 0.44 * t) - sin(4.0 * p.y)),
                          0.028 * (sin(5.0 * p.x - 0.49 * t) - sin(5.0 * p.x)));
    return clamp(p + drift * smoothstep(vec2<f32>(0.0), vec2<f32>(0.12), min(p, 1.0 - p)), vec2<f32>(0.0), vec2<f32>(1.0));
}

fn glyph(index: f32, local: vec2<f32>) -> f32 {
    return textureSampleLevel(alphabet, smooth_, vec2<f32>((index + local.x) / 7.0, local.y), 0.0).r;
}

fn encode(rgb: vec3<f32>, alpha: f32) -> vec3<f32> {
    // Premultiplied and sRGB-encoded; a linear target decodes.
    if (place.encoded > 0.5) { return rgb; }
    return pow(rgb / max(alpha, 1e-5), vec3<f32>(2.2)) * alpha;
}

// Same cells, glyph choice and drift as the coloured light; it keeps the marks and drops the
// glow, so the field reads as printed type.
fn graphite(p: vec2<f32>, t: f32) -> vec4<f32> {
    let cells = params.cells;
    let center = (floor(p * cells) + 0.5) / cells;
    let local = fract(p * cells);
    let intensity = textureSampleLevel(halo, smooth_, light_uv(center, t), 0.0).a;
    if (intensity <= 0.13) { return vec4<f32>(0.0); }
    let wave = 0.5 + 0.5 * cos(10.5 * (center.y + 0.065 * sin(5.0 * center.x + 0.24 * t)) - 0.82 * t + 1.3 * center.x);
    let level = 6.0 * clamp(intensity * (0.65 + 0.60 * wave), 0.0, 1.0);
    let index = floor(level);
    let mark = mix(glyph(index, local), glyph(min(6.0, index + 1.0), local), smoothstep(0.32, 0.68, fract(level)));
    // `homeMask`: clear down to the middle, full at the bottom.
    let alpha = mark * smoothstep(0.13, 0.75, intensity) * clamp((p.y - 0.5) / 0.5, 0.0, 1.0);
    return vec4<f32>(encode(params.tint * alpha, alpha), alpha) * params.opacity;
}

@fragment
fn fs(in: Out) -> @location(0) vec4<f32> {
    let p = in.uv;
    let t = place.time;
    if (params.mode < 0.5) { return graphite(p, t); }
    let lamp = textureSampleLevel(halo, smooth_, light_uv(p, t), 0.0);
    if (lamp.a <= 0.0) { return vec4<f32>(0.0); }   // exact: the output would be (0,0,0,0)
    let cells = params.cells;
    let cell = floor(p * cells);
    let center = (cell + 0.5) / cells;
    let local = fract(p * cells);
    let arc = p.y + 0.065 * sin(5.0 * p.x + 0.24 * t) + 0.035 * sin(10.0 * p.x - 0.31 * t);
    let ribbon = 0.5 + 0.5 * cos(10.5 * arc - 0.82 * t + 1.3 * p.x);
    let glint = 0.5 + 0.5 * sin(18.0 * arc + 3.3 * p.x - 0.58 * t);
    let veil = 0.5 + 0.5 * cos(4.7 * p.x - 2.6 * p.y + 0.37 * t);
    let lum = 0.77 + 0.26 * ribbon + 0.12 * glint * glint + 0.05 * veil;
    let grey = min(dot(lamp.rgb, vec3<f32>(0.2126, 0.7152, 0.0722)) * lum, lamp.a);
    if (params.mode > 1.5) {
        return vec4<f32>(encode(vec3<f32>(grey), lamp.a), lamp.a) * params.opacity;
    }
    let intensity = textureSampleLevel(halo, smooth_, light_uv(center, t), 0.0).a;
    let wave = 0.5 + 0.5 * cos(10.5 * (center.y + 0.065 * sin(5.0 * center.x + 0.24 * t)) - 0.82 * t + 1.3 * center.x);
    let level = 6.0 * clamp(intensity * (0.65 + 0.60 * wave), 0.0, 1.0);
    let index = floor(level);
    let mark = mix(glyph(index, local), glyph(min(6.0, index + 1.0), local), smoothstep(0.32, 0.68, fract(level)));
    let alpha = lamp.a;
    let color = vec3<f32>(grey);
    let printed = mix(color, vec3<f32>(alpha), 0.45 * mark * smoothstep(0.25, 1.65, level));
    return vec4<f32>(encode(printed, alpha), alpha) * params.opacity;
}
"#;

pub(crate) struct Engine {
    key: Option<DeviceKey>,
    module: wgpu::ShaderModule,
    layout: wgpu::BindGroupLayout,
    pipelines: HashMap<wgpu::TextureFormat, wgpu::RenderPipeline>,
    pub(crate) params: wgpu::Buffer,
    alphabet: wgpu::TextureView,
    sampler: wgpu::Sampler,
    /// The halo texture's bind group, and the look and view size (points) it was made for.
    pub(crate) halo: Option<(wgpu::BindGroup, Look, [u32; 2])>,
}

fn texture(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    size: (usize, usize),
    format: wgpu::TextureFormat,
    bytes: &[u8],
) -> wgpu::TextureView {
    let extent = wgpu::Extent3d {
        width: size.0 as u32,
        height: size.1 as u32,
        depth_or_array_layers: 1,
    };
    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("aurora"),
        size: extent,
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    let texel = bytes.len() / (size.0 * size.1);
    queue.write_texture(
        wgpu::TexelCopyTextureInfo {
            texture: &texture,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        bytes,
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some((size.0 * texel) as u32),
            rows_per_image: Some(size.1 as u32),
        },
        extent,
    );
    texture.create_view(&Default::default())
}

impl Engine {
    pub(crate) fn new(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        key: Option<DeviceKey>,
    ) -> Engine {
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("aurora"),
            source: wgpu::ShaderSource::Wgsl(SHADER.into()),
        });
        let entry = |binding, ty| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty,
            count: None,
        };
        let tex = wgpu::BindingType::Texture {
            sample_type: wgpu::TextureSampleType::Float { filterable: true },
            view_dimension: wgpu::TextureViewDimension::D2,
            multisampled: false,
        };
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("aurora"),
            entries: &[
                // The vertex stage reads `mode` too (Graphite draws the lower half only).
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                entry(1, tex),
                entry(2, tex),
                entry(
                    3,
                    wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                ),
            ],
        });
        let params = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("aurora"),
            size: 32,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let alphabet = texture(
            device,
            queue,
            (ATLAS_W, ATLAS_H),
            wgpu::TextureFormat::R8Unorm,
            &aurora::alphabet_atlas(),
        );
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        Engine {
            key,
            module,
            layout,
            pipelines: HashMap::new(),
            params,
            alphabet,
            sampler,
            halo: None,
        }
    }

    pub(crate) fn pipeline(
        &mut self,
        device: &wgpu::Device,
        format: wgpu::TextureFormat,
    ) -> &wgpu::RenderPipeline {
        let (module, layout) = (&self.module, &self.layout);
        self.pipelines.entry(format).or_insert_with(|| {
            let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("aurora"),
                bind_group_layouts: &[Some(layout)],
                immediate_size: 32,
            });
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("aurora"),
                layout: Some(&layout),
                vertex: wgpu::VertexState {
                    module,
                    entry_point: Some("vs"),
                    compilation_options: Default::default(),
                    buffers: &[],
                },
                fragment: Some(wgpu::FragmentState {
                    module,
                    entry_point: Some("fs"),
                    compilation_options: Default::default(),
                    targets: &[Some(wgpu::ColorTargetState {
                        format,
                        blend: Some(wgpu::BlendState::PREMULTIPLIED_ALPHA_BLENDING),
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                }),
                primitive: wgpu::PrimitiveState {
                    topology: wgpu::PrimitiveTopology::TriangleStrip,
                    ..Default::default()
                },
                depth_stencil: None,
                multisample: Default::default(),
                multiview_mask: None,
                cache: None,
            })
        })
    }

    /// Recomputes the halo when the view's size in points changes.
    pub(crate) fn halo_for(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        look: Look,
        points: [u32; 2],
    ) {
        if self
            .halo
            .as_ref()
            .is_some_and(|(_, l, at)| *l == look && *at == points)
        {
            return;
        }
        // Half a texel per point, like the web port at 1×; the light is smooth and sampled linearly.
        let longest = points[0].max(points[1]).max(1) as f32;
        let scale = (1536.0 / longest).min(0.5);
        let texels = (
            ((points[0] as f32 * scale).round() as usize).max(1),
            ((points[1] as f32 * scale).round() as usize).max(1),
        );
        let started = std::time::Instant::now();
        let (w, h) = (points[0] as f32, points[1] as f32);
        let bytes = aurora::halo(w, h, texels, &aurora::frames(look, w, h));
        if std::env::var_os("MLXL3_RUNE_STATS").is_some() {
            eprintln!(
                "aurora: halo {}x{} texels for {}x{} pt in {:.1} ms",
                texels.0,
                texels.1,
                points[0],
                points[1],
                started.elapsed().as_secs_f64() * 1e3
            );
        }
        let view = texture(
            device,
            queue,
            texels,
            wgpu::TextureFormat::Rgba8Unorm,
            &bytes,
        );
        let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("aurora"),
            layout: &self.layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: self.params.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(&self.alphabet),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::Sampler(&self.sampler),
                },
            ],
        });
        self.halo = Some((group, look, points));
    }
}

/// What the aurora needs to know about the app's state.
pub trait AuroraState {
    fn generating(&self) -> bool;
    fn look(&self) -> Look;
    fn soft_light(&self) -> bool;
    fn aurora_opacity(&self) -> f32;
    /// Graphite's ink, sRGB-encoded.
    fn tint(&self) -> [f32; 3];
    fn animated(&self) -> bool;
    /// The canvas behind the texture, sRGB-encoded (the native home layer paints it).
    fn canvas(&self) -> [f32; 3];
}

/// The light's clock after one frame: it follows the display link's `dt` while animated, each
/// step at most 50 ms (a window shown again resumes where it stopped), never backwards.
pub fn step(elapsed: f64, animated: bool, dt: f64) -> f64 {
    if animated {
        elapsed + dt.clamp(0.0, 0.05)
    } else {
        elapsed
    }
}

pub struct Aurora {
    animate: bool,
    engine: Option<Engine>,
    playback: Playback,
    elapsed: f64,
    busy: bool,
    /// Graphite's home texture in its own Core Animation layer (UI-RUNE-FIX F5).
    home: crate::home_layer::HomeLayer,
}

impl Default for Aurora {
    fn default() -> Self {
        Aurora {
            animate: true,
            engine: None,
            playback: Playback::default(),
            elapsed: 0.0,
            busy: false,
            home: Default::default(),
        }
    }
}

impl<S: AuroraState + 'static> Compositor<S> for Aurora {
    fn features(&self) -> wgpu::Features {
        wgpu::Features::IMMEDIATES
    }

    fn render(&mut self, f: &mut Frame<'_, S>) {
        if self.engine.as_ref().and_then(|e| e.key) != Some(f.device_key()) {
            self.engine = Some(Engine::new(f.device, f.queue, Some(f.device_key())));
        }
        let state = &f.rt.state;
        let (busy, opacity, animated) =
            (state.generating(), state.aurora_opacity(), state.animated());
        let (look, tint) = (state.look(), state.tint());
        // Both looks follow the display link, paced by `App::ambient_fps`: a moving texture
        // redraws the frame without rebuilding the app's view.
        self.elapsed = step(self.elapsed, animated, f.dt);
        if busy != self.busy {
            self.busy = busy;
            self.playback.set_generating(busy, self.elapsed)
        }
        // Graphite: the native layer under Rune's draws the texture; Rune only places it, and
        // draws no frame while it moves. The slot paints nothing here, every frame alike.
        if look == Look::GraphiteHome && crate::home_layer::available() {
            self.animate = false;
            match f.effect_slot(SLOT) {
                Some(slot) => {
                    let shown = self.home.show(crate::home_layer::HomeLook {
                        rect: slot.rect,
                        scale: slot.scale,
                        srgb_blend: f.srgb_blend(),
                        tint,
                        opacity,
                        canvas: state.canvas(),
                    });
                    // No window (headless): the root just went transparent; build the view again
                    // (now with its fill, as `available()` is false) and draw it.
                    if !shown {
                        f.rt.invalidate();
                        f.request_redraw()
                    }
                }
                None => self.home.hide(),
            }
            f.effects_unchanged();
            return f.draw_ui();
        }
        self.home.hide();
        // No slot on screen (Graphite draws nothing behind a conversation): no frames for it.
        let Some(slot) = f.effect_slot(SLOT) else {
            self.animate = false;
            return f.draw_ui();
        };
        self.animate = animated;
        let points = [
            (slot.rect[2] / slot.scale).round() as u32,
            (slot.rect[3] / slot.scale).round() as u32,
        ];
        let cells = [
            points[0] as f32 / aurora::CELL_W,
            points[1] as f32 / aurora::CELL_H,
        ];
        let time = self.playback.phase(self.elapsed) as f32;
        let (device, queue) = (f.device, f.queue);
        let engine = self.engine.as_mut().unwrap();
        engine.halo_for(device, queue, look, points);
        let mode = match look {
            Look::GraphiteHome => 0.0,
            Look::AuroraAscii if state.soft_light() => 2.0,
            Look::AuroraAscii => 1.0,
        };
        let mut params = [0u8; 32];
        for (i, v) in [
            cells[0], cells[1], 0.0, opacity, tint[0], tint[1], tint[2], mode,
        ]
        .into_iter()
        .enumerate()
        {
            params[i * 4..i * 4 + 4].copy_from_slice(&v.to_le_bytes())
        }
        f.write_buffer(&engine.params, 0, &params);
        let clear = f.rt.clear_color();
        f.ui.set_fade_stops(f.rt.fade_stops());
        f.ui.prepare(device, queue, &mut f.rt.text.atlas, &f.rt.instances, f.size);
        f.ui.draw_with(f.encoder, f.target, clear, &mut |pass, site| {
            if site.mark != SLOT {
                return;
            }
            let [x, y, w, h] = site.instance.rect;
            let place = [
                x - site.origin[0],
                y - site.origin[1],
                w,
                h,
                site.size[0] as f32,
                site.size[1] as f32,
                if site.srgb_blend { 1.0 } else { 0.0 },
                time,
            ];
            let mut bytes = [0u8; 32];
            for (i, v) in place.into_iter().enumerate() {
                bytes[i * 4..i * 4 + 4].copy_from_slice(&v.to_le_bytes())
            }
            let Some((group, _, _)) = engine.halo.as_ref() else {
                return;
            };
            let group = group.clone();
            pass.set_pipeline(engine.pipeline(device, site.format));
            pass.set_bind_group(0, &group, &[]);
            pass.set_immediates(0, &bytes);
            pass.draw(0..4, 0..1);
        });
    }

    fn release_gpu(&mut self) {
        self.engine = None
    }

    /// Frames keep coming while the light moves; a still aurora (reduced motion) costs none.
    fn animating(&self) -> bool {
        self.animate
    }

    /// Everything goes through `draw_ui` / `draw_with`, and the hook keeps to the scissor Rune
    /// sets for the slot. A frame with the texture on screen never calls `effects_unchanged`,
    /// so it draws whole; a conversation (no slot in Graphite) redraws only what changed, such
    /// as the composer's blinking caret (UI-RUNE-FIX F2).
    fn partial_frames(&self) -> bool {
        true
    }
}

#[cfg(test)]
mod tests {
    use super::step;

    #[test]
    fn the_light_follows_the_display_link_in_bounded_steps() {
        let mut t = 0.0;
        for _ in 0..60 {
            t = step(t, true, 1.0 / 60.0)
        }
        assert!((t - 1.0).abs() < 1e-9, "{t}");
        assert_eq!(step(1.0, true, 0.5), 1.05); // window hidden, then shown
        assert_eq!(step(1.0, true, -0.1), 1.0); // never backwards
        assert_eq!(step(1.0, false, 0.5), 1.0); // still texture
    }
}
