//! The app's code editor (`StudioCodeEditor`) and HTML preview (`InlineHTMLPreview`) hosted in
//! Rune native views. Both are the app's own AppKit code (`swift/Editor.swift`, built by
//! build.rs from `apps/MLXL3Studio`); this side keeps the slots, hands them what SwiftUI's
//! `updateNSView` would, and turns their callbacks into inbox events.

use std::ffi::{CStr, CString, c_char, c_void};

use rune::NativeView;
use rune::raw_window_handle::{HasWindowHandle, RawWindowHandle};

use crate::agent_studio::Message;
use crate::engine::{Event, Inbox};

unsafe extern "C" {
    fn mlxl3_editor_new(
        parent: *mut c_void,
        event: extern "C" fn(*mut c_void, i32, *const c_char),
        context: *mut c_void,
    ) -> *mut c_void;
    fn mlxl3_editor_update(
        handle: *mut c_void,
        text: *const c_char,
        language: *const c_char,
        editable: bool,
        document: *const c_char,
        diff: bool,
        font: f64,
    );
    fn mlxl3_editor_theme(handle: *mut c_void, colors: *const f64, dark: bool);
    fn mlxl3_editor_free(handle: *mut c_void);
    fn mlxl3_editor_register_mono(bytes: *const u8, length: usize);
    fn mlxl3_preview_new(
        parent: *mut c_void,
        source: *const c_char,
        workspace: *const c_char,
        file: *const c_char,
        done: extern "C" fn(*mut c_void, i32, isize, *const c_char),
        context: *mut c_void,
    ) -> *mut c_void;
    fn mlxl3_preview_free(handle: *mut c_void);
    fn mlxl3_preview_zoom(handle: *mut c_void, zoom: f64);
    fn mlxl3_dock_icon();
    fn mlxl3_quick_look(path: *const c_char);
    fn mlxl3_agent_screenshot(count: i32, values: *const *const c_char) -> !;
}

/// `MLXL3StudioApp`'s `--agent-screenshot` helper mode (pi's `screenshot` tool): seven
/// arguments, one JSON line on standard output, then the process exits.
pub fn agent_screenshot_mode(arguments: &[String]) {
    if arguments.len() != 7 || arguments[1] != "--agent-screenshot" {
        return;
    }
    let owned: Vec<std::ffi::CString> = arguments.iter().map(|a| cstring(a)).collect();
    let pointers: Vec<*const c_char> = owned.iter().map(|c| c.as_ptr()).collect();
    // SAFETY: seven NUL-terminated strings that live until the helper exits.
    unsafe { mlxl3_agent_screenshot(pointers.len() as i32, pointers.as_ptr()) }
}

/// The bundle's Dock icon (`MLXL3DockV2.icns`), once, on the main thread; nothing outside a bundle.
pub fn dock_icon() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    // SAFETY: AppKit on the main thread, after the event loop started.
    ONCE.call_once(|| unsafe { mlxl3_dock_icon() });
}

/// Shows `path` in the Quick Look panel.
pub fn quick_look(path: &std::path::Path) {
    let Ok(c) = std::ffi::CString::new(path.to_string_lossy().as_bytes()) else {
        return;
    };
    // SAFETY: a C string for the call's duration; AppKit on the main thread.
    unsafe { mlxl3_quick_look(c.as_ptr()) }
}

/// What `StudioCodeEditor` is given.
#[derive(Clone, Debug, PartialEq)]
pub struct EditorSpec {
    pub text: String,
    pub language: String,
    pub editable: bool,
    pub document: String,
    pub diff: bool,
}

/// What `InlineHTMLPreview` is given; the page is rebuilt when any of it changes (`.task(id:)`).
#[derive(Clone, Debug, PartialEq)]
pub struct PreviewSpec {
    pub source: String,
    pub workspace: String,
    pub file: String,
}

/// `page`: a page outside the studio, which reports `Event::PageShown`.
struct Context {
    inbox: Option<Inbox>,
    doc: u64,
    key: String,
    page: bool,
}

fn cstring(s: &str) -> CString {
    CString::new(s.replace('\0', "")).unwrap()
}

/// The empty `NSView` Rune hosts for a slot, on the main thread only.
fn container(slot: &NativeView) -> Option<*mut c_void> {
    if !slot.is_backed() {
        return None;
    }
    match slot.window_handle().ok()?.as_raw() {
        RawWindowHandle::AppKit(h) => Some(h.ns_view.as_ptr()),
        _ => None,
    }
}

extern "C" fn editor_event(context: *mut c_void, kind: i32, text: *const c_char) {
    // SAFETY: the context outlives the editor (freed after `mlxl3_editor_free`); the text is a C string.
    let c = unsafe { &*(context as *const Context) };
    let Some(inbox) = &c.inbox else { return };
    let message = if kind == 1 {
        Message::SaveKey { doc: c.doc }
    } else {
        Message::Edited {
            doc: c.doc,
            text: unsafe { CStr::from_ptr(text) }
                .to_string_lossy()
                .into_owned(),
        }
    };
    inbox.push(Event::Studio(message));
}

extern "C" fn preview_done(context: *mut c_void, domain: i32, code: isize, text: *const c_char) {
    // SAFETY: as above.
    let c = unsafe { &*(context as *const Context) };
    let Some(inbox) = &c.inbox else { return };
    let description = unsafe { CStr::from_ptr(text) }
        .to_string_lossy()
        .into_owned();
    let error = match domain {
        0 => None,
        // `localizedDescription` in the app's language: the command-line host has English only.
        1 => Some(cocoa_error(code).unwrap_or(description)),
        _ => Some(description),
    };
    if c.page {
        inbox.push(Event::PageShown {
            key: c.key.clone(),
            error,
        });
    } else {
        inbox.push(Event::Studio(Message::PreviewShown {
            doc: c.doc,
            key: c.key.clone(),
            error,
        }));
    }
}

/// The Cocoa errors `HTMLPreview.makeWebView` throws, as Foundation words them.
pub fn cocoa_error(code: isize) -> Option<String> {
    use crate::agent_store as s;
    Some(match code {
        256 => s::unreadable(),
        257 => s::read_denied(),
        259 => s::corrupt(),
        263 => s::too_large(),
        _ => return None,
    })
}

struct Editor {
    handle: *mut c_void,
    context: *mut Context,
    last: Option<EditorSpec>,
    theme: Option<[f64; 16]>,
}
struct Preview {
    handle: *mut c_void,
    context: *mut Context,
    spec: PreviewSpec,
}

/// The studio's two native slots and what they show.
pub struct Native {
    pub editor_slot: NativeView,
    pub preview_slot: NativeView,
    editor: Option<Editor>,
    preview: Option<Preview>,
}

impl Default for Native {
    fn default() -> Self {
        Native {
            editor_slot: NativeView::new(),
            preview_slot: NativeView::new(),
            editor: None,
            preview: None,
        }
    }
}

impl Drop for Native {
    fn drop(&mut self) {
        self.close()
    }
}

impl Native {
    pub fn close(&mut self) {
        self.editor(None, None, 0, &[0.0; 16], false);
        self.preview(None, None, 0);
    }

    /// `StudioCodeEditor` shown with `spec`, or gone (SwiftUI drops the view with its branch).
    pub fn editor(
        &mut self,
        spec: Option<&EditorSpec>,
        inbox: Option<&Inbox>,
        doc: u64,
        colors: &[f64; 16],
        dark: bool,
    ) {
        let Some(spec) = spec else {
            if let Some(e) = self.editor.take() {
                // SAFETY: a live handle from `mlxl3_editor_new`, then its context.
                unsafe {
                    mlxl3_editor_free(e.handle);
                    drop(Box::from_raw(e.context))
                }
            }
            return;
        };
        if self.editor.is_none() {
            let Some(parent) = container(&self.editor_slot) else {
                return;
            };
            let context = Box::into_raw(Box::new(Context {
                inbox: inbox.cloned(),
                doc,
                key: String::new(),
                page: false,
            }));
            // SAFETY: main thread, the slot's live container view.
            let handle = unsafe { mlxl3_editor_new(parent, editor_event, context.cast()) };
            self.editor = Some(Editor {
                handle,
                context,
                last: None,
                theme: None,
            });
        }
        let e = self.editor.as_mut().unwrap();
        if e.theme.as_ref() != Some(colors) {
            // SAFETY: a live handle; 16 components.
            unsafe { mlxl3_editor_theme(e.handle, colors.as_ptr(), dark) }
            e.theme = Some(*colors);
        }
        if e.last.as_ref() != Some(spec) {
            let (t, l, d) = (
                cstring(&spec.text),
                cstring(&spec.language),
                cstring(&spec.document),
            );
            // SAFETY: a live handle; C strings that outlive the call.
            unsafe {
                mlxl3_editor_update(
                    e.handle,
                    t.as_ptr(),
                    l.as_ptr(),
                    spec.editable,
                    d.as_ptr(),
                    spec.diff,
                    12.5,
                )
            }
            e.last = Some(spec.clone());
        }
    }

    /// The page for `spec`, rebuilt when it changes; gone with `None` (`onDisappear`).
    pub fn preview(&mut self, spec: Option<&PreviewSpec>, inbox: Option<&Inbox>, doc: u64) {
        if self.preview.as_ref().is_some_and(|p| Some(&p.spec) != spec)
            && let Some(p) = self.preview.take()
        {
            // SAFETY: a live handle, then its context.
            unsafe {
                mlxl3_preview_free(p.handle);
                drop(Box::from_raw(p.context))
            }
        }
        let Some(spec) = spec else { return };
        if self.preview.is_some() {
            return;
        }
        let Some(parent) = container(&self.preview_slot) else {
            return;
        };
        let context = Box::into_raw(Box::new(Context {
            inbox: inbox.cloned(),
            doc,
            key: preview_key(spec),
            page: false,
        }));
        let (s, w, f) = (
            cstring(&spec.source),
            cstring(&spec.workspace),
            cstring(&spec.file),
        );
        // SAFETY: main thread, the slot's container; C strings copied by the callee.
        let handle = unsafe {
            mlxl3_preview_new(
                parent,
                s.as_ptr(),
                w.as_ptr(),
                f.as_ptr(),
                preview_done,
                context.cast(),
            )
        };
        self.preview = Some(Preview {
            handle,
            context,
            spec: spec.clone(),
        });
    }
}

/// What a page outside the studio is given: `InlineHTMLPreview(source:workspace:)`, no file.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct PageSpec {
    pub source: String,
    pub workspace: Option<String>,
}

struct Live {
    handle: *mut c_void,
    context: *mut Context,
    spec: PageSpec,
    zoom: f64,
}

/// One `InlineHTMLPreview` in its own slot: rebuilt when its spec changes (`.task(id:)`),
/// zoomed in place (`HTMLWebView.pageZoom`), gone with `None` (`onDisappear`).
#[derive(Default)]
pub struct Page {
    pub slot: NativeView,
    live: Option<Live>,
}

impl Drop for Page {
    fn drop(&mut self) {
        self.show(None, 1.0, None, "")
    }
}

impl Page {
    pub fn show(&mut self, spec: Option<&PageSpec>, zoom: f64, inbox: Option<&Inbox>, key: &str) {
        if self.live.as_ref().is_some_and(|l| Some(&l.spec) != spec)
            && let Some(l) = self.live.take()
        {
            // SAFETY: a live handle from `mlxl3_preview_new`, then its context.
            unsafe {
                mlxl3_preview_free(l.handle);
                drop(Box::from_raw(l.context))
            }
        }
        let Some(spec) = spec else { return };
        if self.live.is_none() {
            let Some(parent) = container(&self.slot) else {
                return;
            };
            let context = Box::into_raw(Box::new(Context {
                inbox: inbox.cloned(),
                doc: 0,
                key: key.to_string(),
                page: true,
            }));
            let source = cstring(&spec.source);
            let workspace = spec.workspace.as_deref().map(cstring);
            // SAFETY: main thread, the slot's container; C strings copied by the callee, null for none.
            let handle = unsafe {
                mlxl3_preview_new(
                    parent,
                    source.as_ptr(),
                    workspace.as_ref().map_or(std::ptr::null(), |w| w.as_ptr()),
                    std::ptr::null(),
                    preview_done,
                    context.cast(),
                )
            };
            self.live = Some(Live {
                handle,
                context,
                spec: spec.clone(),
                zoom: 1.0,
            });
        }
        let l = self.live.as_mut().unwrap();
        if l.zoom != zoom {
            // SAFETY: a live handle.
            unsafe { mlxl3_preview_zoom(l.handle, zoom) }
            l.zoom = zoom;
        }
    }

    /// A page is running in this slot.
    pub fn is_live(&self) -> bool {
        self.live.is_some()
    }
}

/// The key a shown page reports under.
pub fn preview_key(spec: &PreviewSpec) -> String {
    format!(
        "{}\u{0}{}\u{0}{}",
        spec.file,
        spec.workspace,
        spec.source.len()
    )
}

/// The bundled OpenMono for the editor, once.
pub fn register_mono() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        let bytes: &'static [u8] =
            include_bytes!("../../../apps/MLXL3Studio/Resources/Fonts/OpenMono-Regular.ttf");
        // SAFETY: static bytes; CoreText copies what it registers.
        unsafe { mlxl3_editor_register_mono(bytes.as_ptr(), bytes.len()) }
    });
}
