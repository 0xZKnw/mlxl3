//! The few AppKit calls the window needs that Rune does not offer: choosing a folder
//! (`NSOpenPanel`) and showing one in the Finder (`NSWorkspace`). Main thread only.

use objc2::rc::Retained;
use objc2::runtime::AnyObject;
use objc2::{class, msg_send};

pub(crate) fn ns_string(s: &str) -> Retained<AnyObject> {
    let bytes = std::ffi::CString::new(s).unwrap_or_default();
    // SAFETY: a NUL-terminated UTF-8 string; `stringWithUTF8String:` copies it.
    unsafe { msg_send![class!(NSString), stringWithUTF8String: bytes.as_ptr()] }
}

/// An NSString with every character of `s`, a leading BOM and NULs included (Swift's bridging).
pub(crate) fn ns_string_exact(s: &str) -> Retained<AnyObject> {
    let units: Vec<u16> = s.encode_utf16().collect();
    // SAFETY: `stringWithCharacters:length:` copies the UTF-16 units.
    unsafe {
        msg_send![class!(NSString), stringWithCharacters: units.as_ptr(), length: units.len()]
    }
}

/// An NSString's every character (`UTF8String` stops at a NUL).
pub(crate) fn rust_string_exact(ns: *mut AnyObject) -> Option<String> {
    if ns.is_null() {
        return None;
    }
    // SAFETY: an NSString; NSUTF8StringEncoding = 4 writes no BOM.
    let data: *mut AnyObject = unsafe { msg_send![ns, dataUsingEncoding: 4usize] };
    data_bytes(data).map(|b| String::from_utf8_lossy(&b).into_owned())
}

pub(crate) fn rust_string(ns: *mut AnyObject) -> Option<String> {
    if ns.is_null() {
        return None;
    }
    // SAFETY: `ns` is an NSString; UTF8String lives as long as it.
    let p: *const std::ffi::c_char = unsafe { msg_send![ns, UTF8String] };
    (!p.is_null()).then(|| {
        unsafe { std::ffi::CStr::from_ptr(p) }
            .to_string_lossy()
            .into_owned()
    })
}

/// `chooseAgentFolder`: a folder picker; the chosen folder's canonical path.
pub fn choose_folder(prompt: &str) -> Option<String> {
    let path = pick_folder(prompt, true)?;
    Some(
        std::fs::canonicalize(&path)
            .map(|p| p.display().to_string())
            .unwrap_or(path),
    )
}

/// `NSOpenPanel` for one folder; its path as the panel gives it (`picker.url?.path`).
pub fn pick_folder(prompt: &str, create: bool) -> Option<String> {
    // SAFETY: AppKit on the main thread (Rune runs handlers there); the panel is retained.
    unsafe {
        let panel: Retained<AnyObject> = msg_send![class!(NSOpenPanel), openPanel];
        let _: () = msg_send![&*panel, setCanChooseFiles: false];
        let _: () = msg_send![&*panel, setCanChooseDirectories: true];
        let _: () = msg_send![&*panel, setCanCreateDirectories: create];
        let _: () = msg_send![&*panel, setAllowsMultipleSelection: false];
        let _: () = msg_send![&*panel, setPrompt: &*ns_string(prompt)];
        let answer: isize = msg_send![&*panel, runModal];
        if answer != 1 {
            return None;
        } // NSModalResponseOK
        let url: *mut AnyObject = msg_send![&*panel, URL];
        if url.is_null() {
            return None;
        }
        let path: *mut AnyObject = msg_send![url, path];
        rust_string(path)
    }
}

/// `NSSavePanel` with a suggested name; the chosen path.
pub fn save_file(name: &str) -> Option<String> {
    // SAFETY: AppKit on the main thread (Rune runs handlers there); the panel is retained.
    unsafe {
        let panel: Retained<AnyObject> = msg_send![class!(NSSavePanel), savePanel];
        let _: () = msg_send![&*panel, setNameFieldStringValue: &*ns_string(name)];
        let answer: isize = msg_send![&*panel, runModal];
        if answer != 1 {
            return None;
        } // NSModalResponseOK
        let url: *mut AnyObject = msg_send![&*panel, URL];
        if url.is_null() {
            return None;
        }
        rust_string(msg_send![url, path])
    }
}

/// "Afficher dans le Finder".
pub fn reveal(path: &str) {
    // SAFETY: main thread; a file URL built from a path.
    unsafe {
        let url: *mut AnyObject = msg_send![class!(NSURL), fileURLWithPath: &*ns_string(path)];
        let workspace: *mut AnyObject = msg_send![class!(NSWorkspace), sharedWorkspace];
        let _: bool = msg_send![workspace, openURL: url];
    }
}

/// Opens a web page in the default browser (`NSWorkspace.open`).
pub fn open_url(url: &str) {
    // SAFETY: main thread; an NSURL from a string, nil when malformed.
    unsafe {
        let url: *mut AnyObject = msg_send![class!(NSURL), URLWithString: &*ns_string(url)];
        if url.is_null() {
            return;
        }
        let workspace: *mut AnyObject = msg_send![class!(NSWorkspace), sharedWorkspace];
        let _: bool = msg_send![workspace, openURL: url];
    }
}

thread_local! {
    /// One synthesizer, kept so `stop_speaking` can interrupt it (`VoiceController`).
    static SYNTH: std::cell::RefCell<Option<Retained<AnyObject>>> = const { std::cell::RefCell::new(None) };
}

#[link(name = "AVFoundation", kind = "framework")]
unsafe extern "C" {}

/// `VoiceController.speak`: reads `text` aloud in `locale` ("fr-FR", "en-US"), stopping any
/// earlier reading first.
pub fn speak(text: &str, locale: &str) {
    stop_speaking();
    // SAFETY: AVFoundation on the main thread; the utterance and voice are autoreleased
    // objects the synthesizer retains while it speaks.
    unsafe {
        let synth = SYNTH.with(|cell| {
            cell.borrow_mut()
                .get_or_insert_with(|| msg_send![class!(AVSpeechSynthesizer), new])
                .clone()
        });
        let utterance: *mut AnyObject =
            msg_send![class!(AVSpeechUtterance), speechUtteranceWithString: &*ns_string(text)];
        let voice: *mut AnyObject =
            msg_send![class!(AVSpeechSynthesisVoice), voiceWithLanguage: &*ns_string(locale)];
        if !voice.is_null() {
            let _: () = msg_send![utterance, setVoice: voice];
        }
        let _: () = msg_send![&*synth, speakUtterance: utterance];
    }
}

/// `VoiceController.stopSpeaking`.
pub fn stop_speaking() {
    SYNTH.with(|cell| {
        if let Some(synth) = &*cell.borrow() {
            // SAFETY: main thread; AVSpeechBoundaryImmediate = 0.
            let _: bool = unsafe { msg_send![&**synth, stopSpeakingAtBoundary: 0isize] };
        }
    });
}

/// `ByteCountFormatter.string(fromByteCount:countStyle: .file)`, the system's own wording.
pub fn format_byte_count(bytes: i64) -> String {
    // SAFETY: a class method returning an autoreleased NSString; NSByteCountFormatterCountStyleFile = 0.
    unsafe {
        let s: *mut AnyObject =
            msg_send![class!(NSByteCountFormatter), stringFromByteCount: bytes, countStyle: 0isize];
        rust_string(s).unwrap_or_default()
    }
}

fn formatted(value: f64, style: usize, digits: usize) -> String {
    // SAFETY: a new NSNumberFormatter in the current locale; NSNumber from a double.
    unsafe {
        let f: Retained<AnyObject> = msg_send![class!(NSNumberFormatter), new];
        let _: () = msg_send![&*f, setNumberStyle: style];
        let _: () = msg_send![&*f, setMinimumFractionDigits: digits];
        let _: () = msg_send![&*f, setMaximumFractionDigits: digits];
        let n: *mut AnyObject = msg_send![class!(NSNumber), numberWithDouble: value];
        let s: *mut AnyObject = msg_send![&*f, stringFromNumber: n];
        rust_string(s).unwrap_or_default()
    }
}

/// `.number.precision(.fractionLength(digits))` in the current locale.
pub fn format_number(value: f64, digits: usize) -> String {
    formatted(value, 1, digits)
}

/// `.percent.precision(.fractionLength(0))` in the current locale.
pub fn format_percent(fraction: f64) -> String {
    formatted(fraction, 3, 0)
}

/// `FileManager.trashItem(at:resultingItemURL:)`: where the folder now is in the Trash.
pub fn trash(path: &str) -> Result<String, String> {
    // SAFETY: main thread; the out-parameters are written by Foundation and read once.
    unsafe {
        let url: *mut AnyObject = msg_send![class!(NSURL), fileURLWithPath: &*ns_string(path)];
        let manager: *mut AnyObject = msg_send![class!(NSFileManager), defaultManager];
        let mut moved: *mut AnyObject = std::ptr::null_mut();
        let mut error: *mut AnyObject = std::ptr::null_mut();
        let ok: bool = msg_send![manager, trashItemAtURL: url, resultingItemURL: &mut moved, error: &mut error];
        if !ok {
            let message = if error.is_null() {
                None
            } else {
                let d: *mut AnyObject = msg_send![error, localizedDescription];
                rust_string(d)
            };
            return Err(message.unwrap_or_else(|| "Trash failed".into()));
        }
        let p: *mut AnyObject = if moved.is_null() {
            std::ptr::null_mut()
        } else {
            msg_send![moved, path]
        };
        Ok(rust_string(p).unwrap_or_default())
    }
}

// MARK: Decision media (`DecisionMediaImport`, `toggleRecording`)

#[link(name = "UniformTypeIdentifiers", kind = "framework")]
unsafe extern "C" {}

#[link(name = "CoreGraphics", kind = "framework")]
unsafe extern "C" {
    fn CGImageGetWidth(image: *mut std::ffi::c_void) -> usize;
    fn CGImageGetHeight(image: *mut std::ffi::c_void) -> usize;
    #[link_name = "CGColorSpaceCreateDeviceRGB"]
    fn device_rgb() -> *mut std::ffi::c_void;
    #[link_name = "CFRelease"]
    fn cf_release(object: *mut std::ffi::c_void);
    fn CGBitmapContextCreate(
        data: *mut std::ffi::c_void,
        width: usize,
        height: usize,
        bits: usize,
        row: usize,
        space: *mut std::ffi::c_void,
        info: u32,
    ) -> *mut std::ffi::c_void;
    fn CGContextDrawImage(
        context: *mut std::ffi::c_void,
        rect: CGRect,
        image: *mut std::ffi::c_void,
    );
    fn CGContextRelease(context: *mut std::ffi::c_void);
}

#[allow(non_upper_case_globals)]
unsafe extern "C" {
    static AVFormatIDKey: &'static AnyObject;
    static AVSampleRateKey: &'static AnyObject;
    static AVNumberOfChannelsKey: &'static AnyObject;
    static AVLinearPCMBitDepthKey: &'static AnyObject;
    static AVLinearPCMIsFloatKey: &'static AnyObject;
    static AVLinearPCMIsBigEndianKey: &'static AnyObject;
    static AVLinearPCMIsNonInterleaved: &'static AnyObject;
    static AVMediaTypeAudio: &'static AnyObject;
}

#[repr(C)]
#[derive(Clone, Copy)]
struct CGRect {
    x: f64,
    y: f64,
    w: f64,
    h: f64,
}

/// `kAudioFormatLinearPCM` ('lpcm').
const LINEAR_PCM: u32 = 0x6C70_636D;

fn file_url(path: &str) -> *mut AnyObject {
    // SAFETY: an autoreleased NSURL from a path.
    unsafe { msg_send![class!(NSURL), fileURLWithPath: &*ns_string(path)] }
}

fn ut_type(ext: &str) -> *mut AnyObject {
    // SAFETY: nil when the system knows no type for it.
    unsafe { msg_send![class!(UTType), typeWithFilenameExtension: &*ns_string(ext)] }
}

/// `UTType(filenameExtension:)?.identifier`.
pub fn type_identifier(ext: &str) -> Option<String> {
    let t = ut_type(ext);
    if t.is_null() {
        return None;
    }
    // SAFETY: a UTType's identifier.
    rust_string(unsafe { msg_send![t, identifier] })
}

/// `UTType(filenameExtension:)?.conforms(to:)`.
pub fn conforms(ext: &str, identifier: &str) -> bool {
    let t = ut_type(ext);
    if t.is_null() {
        return false;
    }
    // SAFETY: UTType objects; nil-checked.
    unsafe {
        let target: *mut AnyObject =
            msg_send![class!(UTType), typeWithIdentifier: &*ns_string(identifier)];
        !target.is_null() && msg_send![t, conformsToType: target]
    }
}

/// `UTType(filenameExtension:)?.preferredMIMEType`.
pub fn mime_type(ext: &str) -> Option<String> {
    let t = ut_type(ext);
    if t.is_null() {
        return None;
    }
    // SAFETY: a UTType; the MIME type may be nil.
    rust_string(unsafe { msg_send![t, preferredMIMEType] })
}

fn error_text(error: *mut AnyObject) -> Option<String> {
    if error.is_null() {
        return None;
    }
    // SAFETY: an NSError written by Foundation.
    rust_string(unsafe { msg_send![error, localizedDescription] })
}

fn data_bytes(data: *mut AnyObject) -> Option<Vec<u8>> {
    if data.is_null() {
        return None;
    }
    // SAFETY: an NSData; `bytes` holds `length` bytes while it lives.
    unsafe {
        let len: usize = msg_send![data, length];
        let ptr: *const std::ffi::c_void = msg_send![data, bytes];
        Some(if len == 0 || ptr.is_null() {
            Vec::new()
        } else {
            std::slice::from_raw_parts(ptr.cast::<u8>(), len).to_vec()
        })
    }
}

/// A picture as PNG through `NSImage` (`tiffRepresentation` → `NSBitmapImageRep`).
pub fn png_data(path: &str) -> Option<Vec<u8>> {
    // SAFETY: AppKit image objects, each nil-checked; NSBitmapImageFileTypePNG = 4.
    unsafe {
        let alloc: objc2::rc::Allocated<AnyObject> = msg_send![class!(NSImage), alloc];
        let image: Option<Retained<AnyObject>> =
            msg_send![alloc, initWithContentsOfURL: file_url(path)];
        let image = image?;
        let tiff: *mut AnyObject = msg_send![&*image, TIFFRepresentation];
        if tiff.is_null() {
            return None;
        }
        let rep: *mut AnyObject = msg_send![class!(NSBitmapImageRep), imageRepWithData: tiff];
        if rep.is_null() {
            return None;
        }
        let props: *mut AnyObject = msg_send![class!(NSDictionary), dictionary];
        data_bytes(msg_send![rep, representationUsingType: 4usize, properties: props])
    }
}

/// A picture's pixels, at most `max_px` on its longer side (thumbnails and boxes).
pub fn image_rgba(path: &str, max_px: u32) -> Option<(u32, u32, Vec<u8>)> {
    // SAFETY: an NSImage's CGImage drawn into a bitmap context this function owns.
    unsafe {
        let alloc: objc2::rc::Allocated<AnyObject> = msg_send![class!(NSImage), alloc];
        let image: Option<Retained<AnyObject>> =
            msg_send![alloc, initWithContentsOfFile: &*ns_string(path)];
        let image = image?;
        let null = std::ptr::null_mut::<std::ffi::c_void>();
        let cg: *mut std::ffi::c_void = msg_send![&*image, CGImageForProposedRect: null, context: null as *mut AnyObject, hints: null as *mut AnyObject];
        if cg.is_null() {
            return None;
        }
        let (w, h) = (CGImageGetWidth(cg), CGImageGetHeight(cg));
        if w == 0 || h == 0 {
            return None;
        }
        let scale = (max_px as f64 / w.max(h) as f64).min(1.0);
        let (tw, th) = (
            ((w as f64 * scale).round() as usize).max(1),
            ((h as f64 * scale).round() as usize).max(1),
        );
        let mut pixels = vec![0u8; tw * th * 4];
        let space = device_rgb();
        // kCGImageAlphaPremultipliedLast = 1.
        let context =
            CGBitmapContextCreate(pixels.as_mut_ptr().cast(), tw, th, 8, tw * 4, space, 1);
        cf_release(space);
        if context.is_null() {
            return None;
        }
        CGContextDrawImage(
            context,
            CGRect {
                x: 0.0,
                y: 0.0,
                w: tw as f64,
                h: th as f64,
            },
            cg,
        );
        CGContextRelease(context);
        Some((tw as u32, th as u32, pixels))
    }
}

fn number_u32(v: u32) -> *mut AnyObject {
    unsafe { msg_send![class!(NSNumber), numberWithUnsignedInt: v] }
}
fn number_f64(v: f64) -> *mut AnyObject {
    unsafe { msg_send![class!(NSNumber), numberWithDouble: v] }
}
pub(crate) fn number_bool(v: bool) -> *mut AnyObject {
    unsafe { msg_send![class!(NSNumber), numberWithBool: v] }
}

fn dictionary(pairs: &[(&AnyObject, *mut AnyObject)]) -> Retained<AnyObject> {
    // SAFETY: a new mutable dictionary; keys are NSString constants, values NSNumbers.
    unsafe {
        let d: Retained<AnyObject> = msg_send![class!(NSMutableDictionary), new];
        for (k, v) in pairs {
            let _: () = msg_send![&*d, setObject: *v, forKey: *k];
        }
        d
    }
}

/// `DecisionMediaImport.normalizedAudio`: a 16-bit PCM WAV passes through; any other sound
/// Core Audio reads is rewritten as one, at its own rate and channels.
pub fn normalized_audio(
    path: &str,
    ext: &str,
    dest: impl FnOnce() -> Result<std::path::PathBuf, String>,
) -> Result<String, String> {
    use crate::i18n::l;
    // SAFETY: AVFoundation audio files and buffers, each nil-checked; out-errors read once.
    unsafe {
        let mut error: *mut AnyObject = std::ptr::null_mut();
        let alloc: objc2::rc::Allocated<AnyObject> = msg_send![class!(AVAudioFile), alloc];
        let input: Option<Retained<AnyObject>> =
            msg_send![alloc, initForReading: file_url(path), error: &mut error];
        let Some(input) = input else {
            return Err(l("Fichier audio illisible.", "Unreadable audio file.").into());
        };
        let format: *mut AnyObject = msg_send![&*input, processingFormat];
        let channels: u32 = msg_send![format, channelCount];
        if !(1..=8).contains(&channels) {
            return Err(l("Audio : 1 à 8 canaux.", "Audio: 1 to 8 channels.").into());
        }
        let rate: f64 = msg_send![format, sampleRate];
        let length: i64 = msg_send![&*input, length];
        if !matches!(
            (length as f64 / rate).partial_cmp(&300.0),
            Some(std::cmp::Ordering::Less | std::cmp::Ordering::Equal)
        ) {
            return Err(l(
                "Un clip audio dure au plus 5 minutes.",
                "An audio clip is at most five minutes long.",
            )
            .into());
        }
        let file_format: *mut AnyObject = msg_send![&*input, fileFormat];
        let settings: *mut AnyObject = msg_send![file_format, settings];
        let value = |key: &AnyObject| -> *mut AnyObject { msg_send![settings, objectForKey: key] };
        let int = |key: &AnyObject| {
            let v = value(key);
            if v.is_null() {
                None
            } else {
                let n: i64 = msg_send![v, longLongValue];
                Some(n)
            }
        };
        let is_float = {
            let v = value(AVLinearPCMIsFloatKey);
            !v.is_null() && {
                let b: bool = msg_send![v, boolValue];
                b
            }
        };
        if ext == "wav"
            && int(AVLinearPCMBitDepthKey) == Some(16)
            && !is_float
            && int(AVFormatIDKey) == Some(LINEAR_PCM as i64)
        {
            return Ok(path.to_string());
        }
        let out = dest()?;
        let out_path = out.display().to_string();
        let wanted = dictionary(&[
            (AVFormatIDKey, number_u32(LINEAR_PCM)),
            (AVSampleRateKey, number_f64(rate)),
            (AVNumberOfChannelsKey, number_u32(channels)),
            (AVLinearPCMBitDepthKey, number_u32(16)),
            (AVLinearPCMIsFloatKey, number_bool(false)),
            (AVLinearPCMIsBigEndianKey, number_bool(false)),
            (AVLinearPCMIsNonInterleaved, number_bool(false)),
        ]);
        let common: usize = msg_send![format, commonFormat];
        let interleaved: bool = msg_send![format, isInterleaved];
        let alloc: objc2::rc::Allocated<AnyObject> = msg_send![class!(AVAudioFile), alloc];
        let output: Option<Retained<AnyObject>> = msg_send![alloc, initForWriting: file_url(&out_path), settings: &*wanted,
            commonFormat: common, interleaved: interleaved, error: &mut error];
        let Some(output) = output else {
            return Err(error_text(error).unwrap_or_else(|| {
                l("Conversion audio impossible.", "Audio conversion failed.").into()
            }));
        };
        let alloc: objc2::rc::Allocated<AnyObject> = msg_send![class!(AVAudioPCMBuffer), alloc];
        let buffer: Option<Retained<AnyObject>> =
            msg_send![alloc, initWithPCMFormat: format, frameCapacity: 32_768u32];
        let Some(buffer) = buffer else {
            return Err(l("Conversion audio impossible.", "Audio conversion failed.").into());
        };
        loop {
            let position: i64 = msg_send![&*input, framePosition];
            if position >= length {
                break;
            }
            let ok: bool = msg_send![&*input, readIntoBuffer: &*buffer, error: &mut error];
            if !ok {
                return Err(error_text(error).unwrap_or_default());
            }
            let frames: u32 = msg_send![&*buffer, frameLength];
            if frames == 0 {
                break;
            }
            let ok: bool = msg_send![&*output, writeFromBuffer: &*buffer, error: &mut error];
            if !ok {
                return Err(error_text(error).unwrap_or_default());
            }
        }
        Ok(out_path)
    }
}

/// An `AVAudioRecorder` writing a 16 kHz mono 16-bit WAV, for at most 5 minutes.
pub struct Recorder(Retained<AnyObject>);

impl Recorder {
    pub fn start(path: &str) -> Result<Recorder, String> {
        // SAFETY: a recorder on the main thread; nil-checked, its error read once.
        unsafe {
            let settings = dictionary(&[
                (AVFormatIDKey, number_u32(LINEAR_PCM)),
                (AVSampleRateKey, number_f64(16_000.0)),
                (AVNumberOfChannelsKey, number_u32(1)),
                (AVLinearPCMBitDepthKey, number_u32(16)),
                (AVLinearPCMIsFloatKey, number_bool(false)),
                (AVLinearPCMIsBigEndianKey, number_bool(false)),
            ]);
            let mut error: *mut AnyObject = std::ptr::null_mut();
            let alloc: objc2::rc::Allocated<AnyObject> = msg_send![class!(AVAudioRecorder), alloc];
            let recorder: Option<Retained<AnyObject>> = msg_send![alloc, initWithURL: file_url(path), settings: &*settings, error: &mut error];
            let Some(recorder) = recorder else {
                return Err(error_text(error).unwrap_or_default());
            };
            let ok: bool = msg_send![&*recorder, recordForDuration: 300.0f64];
            if !ok {
                return Err(
                    crate::i18n::l("Enregistrement impossible.", "Recording failed.").into(),
                );
            }
            Ok(Recorder(recorder))
        }
    }

    pub fn stop(&self) {
        // SAFETY: the recorder this value owns.
        let _: () = unsafe { msg_send![&*self.0, stop] };
    }
}

/// `AVCaptureDevice.requestAccess(for: .audio)`; `answer` runs on any thread.
pub fn request_microphone(answer: Box<dyn FnOnce(bool) + Send>) {
    let once = std::sync::Mutex::new(Some(answer));
    let block = block2::RcBlock::new(move |granted: objc2::runtime::Bool| {
        if let Some(f) = once.lock().unwrap().take() {
            f(granted.as_bool())
        }
    });
    // SAFETY: the block is copied by AVFoundation and called once.
    unsafe {
        let _: () = msg_send![class!(AVCaptureDevice), requestAccessForMediaType: AVMediaTypeAudio, completionHandler: &*block];
    }
}

/// `Date().formatted(date: .omitted, time: .shortened)`.
pub fn short_time() -> String {
    // SAFETY: a formatter in the current locale; NSDateFormatterShortStyle = 1, NoStyle = 0.
    unsafe {
        let f: Retained<AnyObject> = msg_send![class!(NSDateFormatter), new];
        let _: () = msg_send![&*f, setDateStyle: 0usize];
        let _: () = msg_send![&*f, setTimeStyle: 1usize];
        let now: *mut AnyObject = msg_send![class!(NSDate), date];
        rust_string(msg_send![&*f, stringFromDate: now]).unwrap_or_default()
    }
}

/// `NSOpenPanel` for files of the given types (`UTType` identifiers); their paths.
pub fn pick_files(types: &[&str], multiple: bool) -> Vec<String> {
    // SAFETY: AppKit on the main thread; the panel and its type list are retained.
    unsafe {
        let panel: Retained<AnyObject> = msg_send![class!(NSOpenPanel), openPanel];
        let _: () = msg_send![&*panel, setCanChooseFiles: true];
        let _: () = msg_send![&*panel, setCanChooseDirectories: false];
        let _: () = msg_send![&*panel, setAllowsMultipleSelection: multiple];
        let list: Retained<AnyObject> = msg_send![class!(NSMutableArray), new];
        for t in types {
            let ty: *mut AnyObject = msg_send![class!(UTType), typeWithIdentifier: &*ns_string(t)];
            if !ty.is_null() {
                let _: () = msg_send![&*list, addObject: ty];
            }
        }
        let _: () = msg_send![&*panel, setAllowedContentTypes: &*list];
        let answer: isize = msg_send![&*panel, runModal];
        if answer != 1 {
            return Vec::new();
        }
        let urls: *mut AnyObject = msg_send![&*panel, URLs];
        let count: usize = msg_send![urls, count];
        (0..count)
            .filter_map(|i| {
                let u: *mut AnyObject = msg_send![urls, objectAtIndex: i];
                rust_string(msg_send![u, path])
            })
            .collect()
    }
}

/// `chooseChatFiles`' panel: a title and a message, several files, the given types offered
/// first while other files stay choosable (`allowsOtherFileTypes`).
pub fn pick_attachment_files(title: &str, message: &str, types: &[String]) -> Vec<String> {
    // SAFETY: AppKit on the main thread; the panel and its type list are retained.
    unsafe {
        let panel: Retained<AnyObject> = msg_send![class!(NSOpenPanel), openPanel];
        let _: () = msg_send![&*panel, setTitle: &*ns_string(title)];
        let _: () = msg_send![&*panel, setMessage: &*ns_string(message)];
        let _: () = msg_send![&*panel, setCanChooseFiles: true];
        let _: () = msg_send![&*panel, setCanChooseDirectories: false];
        let _: () = msg_send![&*panel, setAllowsMultipleSelection: true];
        let list: Retained<AnyObject> = msg_send![class!(NSMutableArray), new];
        for t in types {
            let ty: *mut AnyObject = msg_send![class!(UTType), typeWithIdentifier: &*ns_string(t)];
            if !ty.is_null() {
                let _: () = msg_send![&*list, addObject: ty];
            }
        }
        let _: () = msg_send![&*panel, setAllowedContentTypes: &*list];
        let _: () = msg_send![&*panel, setAllowsOtherFileTypes: true];
        let answer: isize = msg_send![&*panel, runModal];
        if answer != 1 {
            return Vec::new();
        }
        let urls: *mut AnyObject = msg_send![&*panel, URLs];
        let count: usize = msg_send![urls, count];
        (0..count)
            .filter_map(|i| {
                let u: *mut AnyObject = msg_send![urls, objectAtIndex: i];
                rust_string(msg_send![u, path])
            })
            .collect()
    }
}

/// `ComposerPasteboard.image(from: .general)`: image files on the pasteboard, else the first
/// of PNG, JPEG, WebP and TIFF data, as the pasteboard holds it.
pub fn pasteboard_image() -> Option<crate::attach_state::Pasted> {
    // SAFETY: the general pasteboard read on the main thread.
    unsafe {
        let board: *mut AnyObject = msg_send![class!(NSPasteboard), generalPasteboard];
        if board.is_null() {
            return None;
        }
        let classes: Retained<AnyObject> =
            msg_send![class!(NSArray), arrayWithObject: class!(NSURL)];
        let key = ns_string("NSPasteboardURLReadingFileURLsOnlyKey");
        let yes: *mut AnyObject = number_bool(true);
        let options: Retained<AnyObject> =
            msg_send![class!(NSDictionary), dictionaryWithObject: yes, forKey: &*key];
        let urls: *mut AnyObject =
            msg_send![board, readObjectsForClasses: &*classes, options: &*options];
        let mut files = Vec::new();
        if !urls.is_null() {
            let count: usize = msg_send![urls, count];
            for i in 0..count {
                let u: *mut AnyObject = msg_send![urls, objectAtIndex: i];
                let Some(path) = rust_string(msg_send![u, path]) else {
                    continue;
                };
                let ext = crate::svg::path_extension(&crate::svg::last_path_component(&path));
                if !ext.is_empty() && conforms(&ext, "public.image") {
                    files.push(std::path::PathBuf::from(path))
                }
            }
        }
        if !files.is_empty() {
            return Some(crate::attach_state::Pasted::Files(files));
        }
        for t in [
            "public.png",
            "public.jpeg",
            "org.webmproject.webp",
            "public.tiff",
        ] {
            let data: *mut AnyObject = msg_send![board, dataForType: &*ns_string(t)];
            if data.is_null() {
                continue;
            }
            let len: usize = msg_send![data, length];
            let ptr: *const u8 = msg_send![data, bytes];
            let bytes = if len == 0 || ptr.is_null() {
                Vec::new()
            } else {
                std::slice::from_raw_parts(ptr, len).to_vec()
            };
            return Some(crate::attach_state::Pasted::Data(bytes));
        }
        None
    }
}

/// The canonical composition (NFC): two Swift strings are equal when these are.
pub fn canonical(s: &str) -> String {
    if s.is_ascii() {
        return s.to_string();
    }
    // SAFETY: an autoreleased NSString from a Rust string.
    rust_string_exact(unsafe {
        msg_send![&*ns_string_exact(s), precomposedStringWithCanonicalMapping]
    })
    .unwrap_or_else(|| s.to_string())
}

/// `JSONSerialization`, as the Swift app reads and writes JSON: its grammar (trailing commas
/// pass), its error messages, its number and key formats.
pub mod json {
    use super::{
        AnyObject, Retained, class, msg_send, ns_string_exact as ns_string,
        rust_string_exact as rust_string,
    };
    use serde_json::{Map, Value};

    #[link(name = "CoreFoundation", kind = "framework")]
    unsafe extern "C" {
        fn CFGetTypeID(object: *const std::ffi::c_void) -> usize;
        fn CFBooleanGetTypeID() -> usize;
    }

    /// `NSJSONReadingFragmentsAllowed`.
    const FRAGMENTS: usize = 4;
    const PRETTY: usize = 1;
    const SORTED: usize = 2;
    const WRITE_FRAGMENTS: usize = 4;
    const NO_SLASH_ESCAPE: usize = 8;

    /// A value `JSONSerialization` read.
    pub struct Obj(Retained<AnyObject>);

    fn data(bytes: &[u8]) -> Retained<AnyObject> {
        // SAFETY: NSData copies the bytes.
        unsafe {
            msg_send![class!(NSData), dataWithBytes: bytes.as_ptr().cast::<std::ffi::c_void>(), length: bytes.len()]
        }
    }

    fn is(o: &AnyObject, class: &objc2::runtime::AnyClass) -> bool {
        // SAFETY: any object answers isKindOfClass:.
        unsafe { msg_send![o, isKindOfClass: class] }
    }

    /// `JSONSerialization.jsonObject(with:options:)`; the error is Foundation's own message.
    pub fn parse(bytes: &[u8], fragments: bool) -> Result<Obj, String> {
        let mut error: *mut AnyObject = std::ptr::null_mut();
        // SAFETY: the data lives for the call; the result is retained before the pool drains.
        let object: Option<Retained<AnyObject>> = unsafe {
            msg_send![class!(NSJSONSerialization), JSONObjectWithData: &*data(bytes), options: if fragments { FRAGMENTS } else { 0 }, error: &mut error]
        };
        object
            .map(Obj)
            .ok_or_else(|| super::error_text(error).unwrap_or_default())
    }

    /// `JSONSerialization.data(withJSONObject:options:)` as text.
    fn write(o: &AnyObject, options: usize) -> Option<String> {
        let mut error: *mut AnyObject = std::ptr::null_mut();
        // SAFETY: a property-list tree JSONSerialization made, or a scalar with fragments allowed.
        let d: *mut AnyObject = unsafe {
            msg_send![class!(NSJSONSerialization), dataWithJSONObject: o, options: options, error: &mut error]
        };
        super::data_bytes(d).map(|b| String::from_utf8_lossy(&b).into_owned())
    }

    fn keys(o: &AnyObject) -> Vec<(String, Retained<AnyObject>)> {
        // SAFETY: an NSDictionary with string keys (JSON objects).
        unsafe {
            let all: Retained<AnyObject> = msg_send![o, allKeys];
            let n: usize = msg_send![&*all, count];
            (0..n)
                .filter_map(|i| {
                    let k: *mut AnyObject = msg_send![&*all, objectAtIndex: i];
                    let v: Option<Retained<AnyObject>> = msg_send![o, objectForKey: k];
                    Some((rust_string(k)?, v?))
                })
                .collect()
        }
    }

    /// Swift's `String <`: Unicode scalars of the canonical composition.
    pub fn swift_order(a: &str, b: &str) -> std::cmp::Ordering {
        super::canonical(a).chars().cmp(super::canonical(b).chars())
    }

    impl Obj {
        /// The value as `serde_json`: booleans stay booleans, integers integers, the rest doubles.
        pub fn value(&self) -> Value {
            convert(&self.0)
        }

        /// `.prettyPrinted, .sortedKeys` (the raw answer shown under « JSON brut »).
        pub fn pretty_sorted(&self) -> Option<String> {
            write(&self.0, PRETTY | SORTED)
        }

        /// `DecisionJSON.encode`: objects with keys in Swift order, arrays in order, scalars as
        /// JSONSerialization writes them (fragments, slashes unescaped).
        pub fn swift_encoded(&self) -> String {
            encode(&self.0)
        }

        /// The member `key` of an object.
        pub fn get(&self, key: &str) -> Option<Obj> {
            if !is(&self.0, class!(NSDictionary)) {
                return None;
            }
            // SAFETY: an NSDictionary; nil when the key is absent.
            let v: Option<Retained<AnyObject>> =
                unsafe { msg_send![&*self.0, objectForKey: &*ns_string(key)] };
            v.map(Obj)
        }
    }

    fn encode(o: &AnyObject) -> String {
        if is(o, class!(NSDictionary)) {
            let mut members = keys(o);
            members.sort_by(|a, b| swift_order(&a.0, &b.0));
            let items: Vec<String> = members
                .iter()
                .map(|(k, v)| format!("{}:{}", scalar_string(k), encode(v)))
                .collect();
            return format!("{{{}}}", items.join(","));
        }
        if is(o, class!(NSArray)) {
            // SAFETY: an NSArray.
            let n: usize = unsafe { msg_send![o, count] };
            let items: Vec<String> = (0..n)
                .map(|i| {
                    let x: Retained<AnyObject> = unsafe { msg_send![o, objectAtIndex: i] };
                    encode(&x)
                })
                .collect();
            return format!("[{}]", items.join(","));
        }
        write(o, WRITE_FRAGMENTS | NO_SLASH_ESCAPE).unwrap_or_default()
    }

    /// A string as `DecisionJSON.encode` writes it.
    pub fn scalar_string(s: &str) -> String {
        write(&ns_string(s), WRITE_FRAGMENTS | NO_SLASH_ESCAPE).unwrap_or_default()
    }

    /// A scalar as `DecisionJSON.encode` writes it: `NSNumber` for numbers and booleans.
    pub fn scalar(v: &Value) -> String {
        // SAFETY: NSNumber and NSNull factories.
        let o: Retained<AnyObject> = unsafe {
            match v {
                Value::Null => msg_send![class!(NSNull), null],
                Value::Bool(b) => msg_send![class!(NSNumber), numberWithBool: *b],
                Value::Number(n) => match (n.as_i64(), n.as_u64(), n.as_f64()) {
                    (Some(i), _, _) => msg_send![class!(NSNumber), numberWithLongLong: i],
                    (None, Some(u), _) => {
                        msg_send![class!(NSNumber), numberWithUnsignedLongLong: u]
                    }
                    (_, _, f) => msg_send![class!(NSNumber), numberWithDouble: f.unwrap_or(0.0)],
                },
                Value::String(s) => return scalar_string(s),
                Value::Array(_) | Value::Object(_) => return String::new(),
            }
        };
        write(&o, WRITE_FRAGMENTS | NO_SLASH_ESCAPE).unwrap_or_default()
    }

    fn convert(o: &AnyObject) -> Value {
        if is(o, class!(NSDictionary)) {
            let mut members = keys(o);
            members.sort_by(|a, b| swift_order(&a.0, &b.0));
            return Value::Object(
                members
                    .into_iter()
                    .map(|(k, v)| (k, convert(&v)))
                    .collect::<Map<_, _>>(),
            );
        }
        if is(o, class!(NSArray)) {
            // SAFETY: an NSArray.
            let n: usize = unsafe { msg_send![o, count] };
            return Value::Array(
                (0..n)
                    .map(|i| {
                        let x: Retained<AnyObject> = unsafe { msg_send![o, objectAtIndex: i] };
                        convert(&x)
                    })
                    .collect(),
            );
        }
        if is(o, class!(NSString)) {
            return Value::String(
                rust_string(o as *const AnyObject as *mut AnyObject).unwrap_or_default(),
            );
        }
        if is(o, class!(NSNumber)) {
            // SAFETY: an NSNumber; CFBoolean is the type of JSON true and false.
            unsafe {
                if CFGetTypeID((o as *const AnyObject).cast()) == CFBooleanGetTypeID() {
                    let b: bool = msg_send![o, boolValue];
                    return Value::Bool(b);
                }
                let kind: *const std::ffi::c_char = msg_send![o, objCType];
                let c = if kind.is_null() { b'd' } else { *kind as u8 };
                if matches!(c, b'd' | b'f') || is(o, class!(NSDecimalNumber)) {
                    let f: f64 = msg_send![o, doubleValue];
                    return serde_json::Number::from_f64(f).map_or(Value::Null, Value::Number);
                }
                if c == b'Q' {
                    let u: u64 = msg_send![o, unsignedLongLongValue];
                    return Value::from(u);
                }
                let i: i64 = msg_send![o, longLongValue];
                return Value::from(i);
            }
        }
        Value::Null
    }
}

// MARK: Image generation (`ImageGeneration.swift`, `GeneratedImageHistory.swift`)

/// `NSUUID().uuidString`: upper-case.
pub fn uuid() -> String {
    // SAFETY: a new NSUUID and its string.
    unsafe {
        let u: Retained<AnyObject> = msg_send![class!(NSUUID), new];
        rust_string(msg_send![&*u, UUIDString]).unwrap_or_default()
    }
}

/// `UUID(uuidString:)`: its canonical upper-case form, or None.
pub fn parse_uuid(text: &str) -> Option<String> {
    // SAFETY: nil for text that is not a UUID.
    unsafe {
        let alloc: objc2::rc::Allocated<AnyObject> = msg_send![class!(NSUUID), alloc];
        let u: Option<Retained<AnyObject>> =
            msg_send![alloc, initWithUUIDString: &*ns_string_exact(text)];
        u.and_then(|u| rust_string(msg_send![&*u, UUIDString]))
    }
}

#[link(name = "Metal", kind = "framework")]
unsafe extern "C" {
    fn MTLCreateSystemDefaultDevice() -> *mut AnyObject;
}

/// `MTLCreateSystemDefaultDevice()?.name`.
pub fn gpu_name() -> Option<String> {
    // SAFETY: a retained device (or nil) and its name.
    unsafe {
        let device = MTLCreateSystemDefaultDevice();
        if device.is_null() {
            return None;
        }
        let name = rust_string(msg_send![device, name]);
        let _: () = msg_send![device, release];
        name
    }
}

fn sysctl_string(name: &str) -> Option<String> {
    let c = std::ffi::CString::new(name).ok()?;
    let mut len = 0usize;
    // SAFETY: sysctlbyname with a size query, then a buffer of that size.
    unsafe {
        if libc::sysctlbyname(
            c.as_ptr(),
            std::ptr::null_mut(),
            &mut len,
            std::ptr::null_mut(),
            0,
        ) != 0
        {
            return None;
        }
        let mut buf = vec![0u8; len];
        if libc::sysctlbyname(
            c.as_ptr(),
            buf.as_mut_ptr().cast(),
            &mut len,
            std::ptr::null_mut(),
            0,
        ) != 0
        {
            return None;
        }
        buf.truncate(len);
        while buf.last() == Some(&0) {
            buf.pop();
        }
        String::from_utf8(buf).ok()
    }
}

/// `ProcessInfo.operatingSystemVersion` (major, minor).
pub fn os_version() -> (i64, i64) {
    let v = sysctl_string("kern.osproductversion").unwrap_or_default();
    let mut parts = v.split('.').map(|p| p.parse::<i64>().unwrap_or(0));
    (parts.next().unwrap_or(0), parts.next().unwrap_or(0))
}

/// `ProcessInfo.physicalMemory`.
pub fn physical_memory() -> u64 {
    let mut value = 0u64;
    let mut len = std::mem::size_of::<u64>();
    // SAFETY: hw.memsize is a 64-bit integer.
    unsafe {
        libc::sysctlbyname(
            c"hw.memsize".as_ptr(),
            (&mut value as *mut u64).cast(),
            &mut len,
            std::ptr::null_mut(),
            0,
        )
    };
    value
}

#[link(name = "System")]
unsafe extern "C" {
    fn CC_SHA256(data: *const std::ffi::c_void, len: u32, md: *mut u8) -> *mut u8;
    fn CC_SHA256_Init(ctx: *mut Sha256Ctx) -> i32;
    fn CC_SHA256_Update(ctx: *mut Sha256Ctx, data: *const std::ffi::c_void, len: u32) -> i32;
    fn CC_SHA256_Final(md: *mut u8, ctx: *mut Sha256Ctx) -> i32;
}

/// `CC_SHA256_CTX`.
#[repr(C)]
pub struct Sha256Ctx {
    count: [u32; 2],
    hash: [u32; 8],
    wbuf: [u32; 16],
}

fn hex_digest(md: &[u8; 32]) -> String {
    md.iter().map(|b| format!("{b:02x}")).collect()
}

/// SHA-256 as lower-case hex (`SHA256.hash(data:)`).
pub fn sha256_hex(bytes: &[u8]) -> String {
    let mut md = [0u8; 32];
    let mut ctx = Sha256Ctx {
        count: [0; 2],
        hash: [0; 8],
        wbuf: [0; 16],
    };
    // SAFETY: CommonCrypto over a slice, in chunks a u32 length can hold.
    unsafe {
        if bytes.len() <= u32::MAX as usize {
            CC_SHA256(bytes.as_ptr().cast(), bytes.len() as u32, md.as_mut_ptr());
            return hex_digest(&md);
        }
        CC_SHA256_Init(&mut ctx);
        for c in bytes.chunks(1 << 30) {
            CC_SHA256_Update(&mut ctx, c.as_ptr().cast(), c.len() as u32);
        }
        CC_SHA256_Final(md.as_mut_ptr(), &mut ctx);
    }
    hex_digest(&md)
}

/// A running SHA-256.
pub struct Sha256(Sha256Ctx);
impl Default for Sha256 {
    fn default() -> Self {
        Self::new()
    }
}
impl Sha256 {
    pub fn new() -> Self {
        let mut ctx = Sha256Ctx {
            count: [0; 2],
            hash: [0; 8],
            wbuf: [0; 16],
        };
        // SAFETY: a context this value owns.
        unsafe { CC_SHA256_Init(&mut ctx) };
        Sha256(ctx)
    }
    pub fn update(&mut self, bytes: &[u8]) {
        for c in bytes.chunks(1 << 30) {
            // SAFETY: the chunk is shorter than u32::MAX.
            unsafe { CC_SHA256_Update(&mut self.0, c.as_ptr().cast(), c.len() as u32) };
        }
    }
    pub fn hex(mut self) -> String {
        let mut md = [0u8; 32];
        // SAFETY: the context and a 32-byte digest.
        unsafe { CC_SHA256_Final(md.as_mut_ptr(), &mut self.0) };
        hex_digest(&md)
    }
}

/// `NSSavePanel` for a PNG: the chosen path (`selectImageSaveDestination`).
pub fn save_png_panel(filename: &str, directory: Option<&str>) -> Option<String> {
    // SAFETY: AppKit on the main thread; the panel is retained.
    unsafe {
        let panel: Retained<AnyObject> = msg_send![class!(NSSavePanel), savePanel];
        let list: Retained<AnyObject> = msg_send![class!(NSMutableArray), new];
        let png: *mut AnyObject =
            msg_send![class!(UTType), typeWithIdentifier: &*ns_string("public.png")];
        if !png.is_null() {
            let _: () = msg_send![&*list, addObject: png];
        }
        let _: () = msg_send![&*panel, setAllowedContentTypes: &*list];
        let _: () = msg_send![&*panel, setCanCreateDirectories: true];
        let _: () = msg_send![&*panel, setNameFieldStringValue: &*ns_string(filename)];
        if let Some(d) = directory {
            let _: () = msg_send![&*panel, setDirectoryURL: file_url(d)];
        }
        let answer: isize = msg_send![&*panel, runModal];
        if answer != 1 {
            return None;
        }
        let url: *mut AnyObject = msg_send![&*panel, URL];
        if url.is_null() {
            return None;
        }
        rust_string(msg_send![url, path])
    }
}

/// A path as `URL(fileURLWithPath:)` keeps it: its file system representation (decomposed
/// as HFS+ does), read back as text.
pub fn file_system_path(path: &str) -> String {
    // SAFETY: Foundation returns a C string owned by the autorelease pool, copied at once.
    unsafe {
        let manager: *mut AnyObject = msg_send![class!(NSFileManager), defaultManager];
        let c: *const std::ffi::c_char =
            msg_send![manager, fileSystemRepresentationWithPath: &*ns_string(path)];
        if c.is_null() {
            return path.to_string();
        }
        std::ffi::CStr::from_ptr(c).to_string_lossy().into_owned()
    }
}

/// `NSSavePanel` for one content type (a `UTType` identifier): the chosen path.
pub fn save_panel(filename: &str, directory: Option<&str>, kind: &str) -> Option<String> {
    // SAFETY: AppKit on the main thread; the panel is retained.
    unsafe {
        let panel: Retained<AnyObject> = msg_send![class!(NSSavePanel), savePanel];
        let list: Retained<AnyObject> = msg_send![class!(NSMutableArray), new];
        let t: *mut AnyObject = msg_send![class!(UTType), typeWithIdentifier: &*ns_string(kind)];
        if !t.is_null() {
            let _: () = msg_send![&*list, addObject: t];
        }
        let _: () = msg_send![&*panel, setAllowedContentTypes: &*list];
        let _: () = msg_send![&*panel, setCanCreateDirectories: true];
        let _: () = msg_send![&*panel, setNameFieldStringValue: &*ns_string(filename)];
        if let Some(d) = directory {
            let _: () = msg_send![&*panel, setDirectoryURL: file_url(d)];
        }
        let answer: isize = msg_send![&*panel, runModal];
        if answer != 1 {
            return None;
        }
        let url: *mut AnyObject = msg_send![&*panel, URL];
        if url.is_null() {
            return None;
        }
        rust_string(msg_send![url, path])
    }
}

/// An SVG document drawn by `NSImage(data:)` at most `max` px on its longer side (the
/// document's own size scaled up or down), as premultiplied RGBA.
pub fn svg_rgba(bytes: &[u8], max: u32) -> Option<(u32, u32, Vec<u8>)> {
    use objc2::encode::{Encode, Encoding};
    #[repr(C)]
    #[derive(Clone, Copy)]
    struct Size {
        w: f64,
        h: f64,
    }
    unsafe impl Encode for Size {
        const ENCODING: Encoding = Encoding::Struct("CGSize", &[f64::ENCODING, f64::ENCODING]);
    }
    #[repr(C)]
    #[derive(Clone, Copy)]
    struct Point {
        x: f64,
        y: f64,
    }
    unsafe impl Encode for Point {
        const ENCODING: Encoding = Encoding::Struct("CGPoint", &[f64::ENCODING, f64::ENCODING]);
    }
    #[repr(C)]
    #[derive(Clone, Copy)]
    struct Rect {
        origin: Point,
        size: Size,
    }
    unsafe impl Encode for Rect {
        const ENCODING: Encoding = Encoding::Struct("CGRect", &[Point::ENCODING, Size::ENCODING]);
    }
    #[repr(C)]
    struct Context([u8; 0]);
    unsafe impl objc2::encode::RefEncode for Context {
        const ENCODING_REF: Encoding = Encoding::Pointer(&Encoding::Struct("CGContext", &[]));
    }
    // SAFETY: an NSImage from bytes, drawn into a bitmap context this function owns; the
    // graphics context is current on this thread only while it draws.
    unsafe {
        let data: *mut AnyObject = msg_send![class!(NSData), dataWithBytes: bytes.as_ptr().cast::<std::ffi::c_void>(), length: bytes.len()];
        let alloc: objc2::rc::Allocated<AnyObject> = msg_send![class!(NSImage), alloc];
        let image: Option<Retained<AnyObject>> = msg_send![alloc, initWithData: data];
        let image = image?;
        let size: Size = msg_send![&*image, size];
        if !(size.w.is_finite() && size.h.is_finite()) || size.w <= 0.0 || size.h <= 0.0 {
            return None;
        }
        let scale = max as f64 / size.w.max(size.h);
        let (tw, th) = (
            ((size.w * scale).round() as usize).max(1),
            ((size.h * scale).round() as usize).max(1),
        );
        let mut pixels = vec![0u8; tw * th * 4];
        let space = device_rgb();
        let context =
            CGBitmapContextCreate(pixels.as_mut_ptr().cast(), tw, th, 8, tw * 4, space, 1);
        cf_release(space);
        if context.is_null() {
            return None;
        }
        let ns: *mut AnyObject = msg_send![class!(NSGraphicsContext), graphicsContextWithCGContext: context.cast::<Context>(), flipped: false];
        let _: () = msg_send![class!(NSGraphicsContext), saveGraphicsState];
        let _: () = msg_send![class!(NSGraphicsContext), setCurrentContext: ns];
        let rect = Rect {
            origin: Point { x: 0.0, y: 0.0 },
            size: Size {
                w: tw as f64,
                h: th as f64,
            },
        };
        let _: () = msg_send![&*image, drawInRect: rect];
        let _: () = msg_send![class!(NSGraphicsContext), restoreGraphicsState];
        CGContextRelease(context);
        Some((tw as u32, th as u32, pixels))
    }
}

/// `NSAlert(error:).runModal()` for a message.
pub fn alert(message: &str) {
    // SAFETY: AppKit on the main thread.
    unsafe {
        let a: Retained<AnyObject> = msg_send![class!(NSAlert), new];
        let _: () = msg_send![&*a, setMessageText: &*ns_string(message)];
        let _: isize = msg_send![&*a, runModal];
    }
}

/// `NSWorkspace.activateFileViewerSelecting([url])`.
pub fn reveal_selecting(path: &str) {
    // SAFETY: main thread; an array of one file URL.
    unsafe {
        let urls: *mut AnyObject = msg_send![class!(NSArray), arrayWithObject: file_url(path)];
        let workspace: *mut AnyObject = msg_send![class!(NSWorkspace), sharedWorkspace];
        let _: () = msg_send![workspace, activateFileViewerSelectingURLs: urls];
    }
}

/// `URL.downloadsDirectory`.
pub fn downloads_directory() -> Option<String> {
    std::env::var_os("HOME").map(|h| {
        std::path::Path::new(&h)
            .join("Downloads")
            .display()
            .to_string()
    })
}

/// `Date.formatted(date: .abbreviated, time: .shortened)` in the app's language, for a
/// time in seconds since 2001 (`Date.timeIntervalSinceReferenceDate`).
pub fn abbreviated_date(since_2001: f64, language: &str) -> String {
    // SAFETY: a formatter with a fixed locale; NSDateFormatterMediumStyle = 2, ShortStyle = 1.
    unsafe {
        let f: Retained<AnyObject> = msg_send![class!(NSDateFormatter), new];
        let locale: *mut AnyObject =
            msg_send![class!(NSLocale), localeWithLocaleIdentifier: &*ns_string(language)];
        let _: () = msg_send![&*f, setLocale: locale];
        let _: () = msg_send![&*f, setDateStyle: 2usize];
        let _: () = msg_send![&*f, setTimeStyle: 1usize];
        let date: *mut AnyObject =
            msg_send![class!(NSDate), dateWithTimeIntervalSinceReferenceDate: since_2001];
        rust_string(msg_send![&*f, stringFromDate: date]).unwrap_or_default()
    }
}

/// `Text(date, style: .date)` and `Text(date, style: .time)`: the long date and the short time
/// in the app's language, for a time in seconds since 2001.
pub fn date_and_time(since_2001: f64, language: &str) -> (String, String) {
    let format = |date: usize, time: usize| {
        // SAFETY: a formatter with a fixed locale; NSDateFormatterLongStyle = 3, ShortStyle = 1.
        unsafe {
            let f: Retained<AnyObject> = msg_send![class!(NSDateFormatter), new];
            let locale: *mut AnyObject =
                msg_send![class!(NSLocale), localeWithLocaleIdentifier: &*ns_string(language)];
            let _: () = msg_send![&*f, setLocale: locale];
            let _: () = msg_send![&*f, setDateStyle: date];
            let _: () = msg_send![&*f, setTimeStyle: time];
            let d: *mut AnyObject =
                msg_send![class!(NSDate), dateWithTimeIntervalSinceReferenceDate: since_2001];
            rust_string(msg_send![&*f, stringFromDate: d]).unwrap_or_default()
        }
    };
    (format(3, 0), format(0, 1))
}

/// The local time zone's offset from GMT at a time (`TimeZone.secondsFromGMT(for:)`).
pub fn seconds_from_gmt(since_1970: f64) -> i64 {
    // SAFETY: the current time zone and a date.
    unsafe {
        let zone: *mut AnyObject = msg_send![class!(NSTimeZone), localTimeZone];
        let date: *mut AnyObject =
            msg_send![class!(NSDate), dateWithTimeIntervalSince1970: since_1970];
        let s: isize = msg_send![zone, secondsFromGMTForDate: date];
        s as i64
    }
}

/// ImageIO, as the image generation reads, checks and resizes pictures.
pub mod imageio {
    use super::{AnyObject, Retained, class, msg_send, ns_string};
    use std::ffi::c_void;

    #[link(name = "ImageIO", kind = "framework")]
    unsafe extern "C" {
        fn CGImageSourceCreateWithData(data: *const c_void, options: *const c_void) -> *mut c_void;
        fn CGImageSourceCreateWithURL(url: *const c_void, options: *const c_void) -> *mut c_void;
        fn CGImageSourceGetType(source: *mut c_void) -> *const AnyObject;
        fn CGImageSourceCopyPropertiesAtIndex(
            source: *mut c_void,
            index: usize,
            options: *const c_void,
        ) -> *mut AnyObject;
        fn CGImageSourceCreateImageAtIndex(
            source: *mut c_void,
            index: usize,
            options: *const c_void,
        ) -> *mut c_void;
        fn CGImageSourceCreateThumbnailAtIndex(
            source: *mut c_void,
            index: usize,
            options: *const c_void,
        ) -> *mut c_void;
        fn CGImageSourceGetStatusAtIndex(source: *mut c_void, index: usize) -> i32;
        fn CGImageDestinationCreateWithData(
            data: *mut c_void,
            kind: *const AnyObject,
            count: usize,
            options: *const c_void,
        ) -> *mut c_void;
        fn CGImageDestinationAddImage(
            dest: *mut c_void,
            image: *mut c_void,
            properties: *const c_void,
        );
        fn CGImageDestinationFinalize(dest: *mut c_void) -> bool;
        static kCGImageSourceShouldCache: *const AnyObject;
        static kCGImageSourceShouldCacheImmediately: *const AnyObject;
        static kCGImageSourceCreateThumbnailFromImageAlways: *const AnyObject;
        static kCGImageSourceCreateThumbnailWithTransform: *const AnyObject;
        static kCGImageSourceThumbnailMaxPixelSize: *const AnyObject;
        static kCGImagePropertyPixelWidth: *const AnyObject;
        static kCGImagePropertyPixelHeight: *const AnyObject;
    }
    #[allow(non_snake_case)]
    unsafe fn CFRelease(object: *const c_void) {
        unsafe { super::cf_release(object.cast_mut()) }
    }

    /// An owned Core Foundation object.
    struct Cf(*mut c_void);
    impl Drop for Cf {
        fn drop(&mut self) {
            if !self.0.is_null() {
                unsafe { CFRelease(self.0) }
            }
        }
    }

    fn dict(pairs: &[(*const AnyObject, *mut AnyObject)]) -> Retained<AnyObject> {
        // SAFETY: a new mutable dictionary of CFString keys and NSNumber values.
        unsafe {
            let d: Retained<AnyObject> = msg_send![class!(NSMutableDictionary), new];
            for (k, v) in pairs {
                let _: () = msg_send![&*d, setObject: *v, forKey: *k];
            }
            d
        }
    }
    fn yes() -> *mut AnyObject {
        super::number_bool(true)
    }
    fn no() -> *mut AnyObject {
        super::number_bool(false)
    }
    fn int(v: i64) -> *mut AnyObject {
        unsafe { msg_send![class!(NSNumber), numberWithLongLong: v] }
    }
    fn nsdata(bytes: &[u8]) -> Retained<AnyObject> {
        // SAFETY: NSData copies the bytes.
        unsafe {
            msg_send![class!(NSData), dataWithBytes: bytes.as_ptr().cast::<c_void>(), length: bytes.len()]
        }
    }
    fn ptr(o: &AnyObject) -> *const c_void {
        (o as *const AnyObject).cast()
    }

    fn source_from_bytes(bytes: &[u8], options: Option<&AnyObject>) -> Cf {
        let data = nsdata(bytes);
        // SAFETY: NSData is CFData; the source retains it.
        Cf(unsafe {
            CGImageSourceCreateWithData(ptr(&data), options.map_or(std::ptr::null(), ptr))
        })
    }

    fn type_is(source: &Cf, identifier: &str) -> bool {
        // SAFETY: the type is a CFString the source owns, or NULL.
        unsafe {
            let t = CGImageSourceGetType(source.0);
            !t.is_null() && msg_send![t, isEqualToString: &*ns_string(identifier)]
        }
    }

    /// `as? Int` on an NSNumber: an integral value.
    fn integer(n: *mut AnyObject) -> Option<i64> {
        if n.is_null() {
            return None;
        }
        // SAFETY: a property value; only NSNumbers are read.
        unsafe {
            let is_number: bool = msg_send![n, isKindOfClass: class!(NSNumber)];
            if !is_number {
                return None;
            }
            let d: f64 = msg_send![n, doubleValue];
            let i: i64 = msg_send![n, longLongValue];
            (i as f64 == d).then_some(i)
        }
    }

    /// `dimensions(of:verifyingSize:)`: a PNG's size; with `size`, also that it is that size
    /// and decodes completely.
    fn dimensions(source: &Cf, size: Option<(i64, i64)>) -> Option<(i64, i64)> {
        if source.0.is_null() || !type_is(source, "public.png") {
            return None;
        }
        let options = dict(&[(unsafe { kCGImageSourceShouldCache }, no())]);
        // SAFETY: a copied dictionary released here; its values read while it lives.
        let (w, h) = unsafe {
            let props = CGImageSourceCopyPropertiesAtIndex(source.0, 0, ptr(&options));
            if props.is_null() {
                return None;
            }
            let w = integer(msg_send![props, objectForKey: kCGImagePropertyPixelWidth]);
            let h = integer(msg_send![props, objectForKey: kCGImagePropertyPixelHeight]);
            CFRelease(props.cast());
            (w?, h?)
        };
        if w <= 0 || h <= 0 {
            return None;
        }
        if let Some((sw, sh)) = size {
            let decode = dict(&[(unsafe { kCGImageSourceShouldCacheImmediately }, yes())]);
            if w != sw || h != sh {
                return None;
            }
            // SAFETY: a decoded image released at once.
            let image = Cf(unsafe { CGImageSourceCreateImageAtIndex(source.0, 0, ptr(&decode)) });
            if image.0.is_null() || unsafe { CGImageSourceGetStatusAtIndex(source.0, 0) } != 0 {
                return None;
            }
        }
        Some((w, h))
    }

    /// `validatedPNG`'s check on the bytes the engine wrote.
    pub fn verified_png(bytes: &[u8], size: (i64, i64)) -> bool {
        dimensions(&source_from_bytes(bytes, None), Some(size)).is_some()
    }

    /// A file's PNG size (the history's listing).
    pub fn png_file_dimensions(path: &str) -> Option<(i64, i64)> {
        let options = dict(&[(unsafe { kCGImageSourceShouldCache }, no())]);
        // SAFETY: a file URL; the source is released by `Cf`.
        let source = Cf(unsafe {
            CGImageSourceCreateWithURL(super::file_url(path).cast_const().cast(), ptr(&options))
        });
        dimensions(&source, None)
    }

    /// `ImageEditReference.load` after its file checks: a complete picture of an image type,
    /// scaled to fit `max` pixels with its orientation applied, as PNG.
    pub fn reference_png(bytes: &[u8], max: i64) -> Option<Vec<u8>> {
        let options = dict(&[(unsafe { kCGImageSourceShouldCache }, no())]);
        let source = source_from_bytes(bytes, Some(&options));
        if source.0.is_null() {
            return None;
        }
        // SAFETY: the source's type and status; a thumbnail and a PNG destination released here.
        unsafe {
            let t = CGImageSourceGetType(source.0);
            if t.is_null() {
                return None;
            }
            let ty: *mut AnyObject = msg_send![class!(UTType), typeWithIdentifier: t];
            let image_type: *mut AnyObject =
                msg_send![class!(UTType), typeWithIdentifier: &*ns_string("public.image")];
            if ty.is_null() || image_type.is_null() || !msg_send![ty, conformsToType: image_type] {
                return None;
            }
            if CGImageSourceGetStatusAtIndex(source.0, 0) != 0 {
                return None;
            }
            let thumb = dict(&[
                (kCGImageSourceCreateThumbnailFromImageAlways, yes()),
                (kCGImageSourceCreateThumbnailWithTransform, yes()),
                (kCGImageSourceThumbnailMaxPixelSize, int(max)),
            ]);
            let image = Cf(CGImageSourceCreateThumbnailAtIndex(
                source.0,
                0,
                ptr(&thumb),
            ));
            if image.0.is_null() {
                return None;
            }
            encode_png(image.0)
        }
    }

    unsafe fn encode_png(image: *mut c_void) -> Option<Vec<u8>> {
        // SAFETY (caller): a CGImage.
        unsafe {
            let out: Retained<AnyObject> = msg_send![class!(NSMutableData), new];
            let dest = Cf(CGImageDestinationCreateWithData(
                ptr(&out).cast_mut(),
                &*ns_string("public.png"),
                1,
                std::ptr::null(),
            ));
            if dest.0.is_null() {
                return None;
            }
            CGImageDestinationAddImage(dest.0, image, std::ptr::null());
            if !CGImageDestinationFinalize(dest.0) {
                return None;
            }
            super::data_bytes(Retained::as_ptr(&out).cast_mut())
        }
    }

    /// A picture scaled to fit `max` pixels with its orientation applied, as RGBA (the
    /// history's `SavedImagePreview` and the page's previews).
    pub fn thumbnail_rgba(
        path: Option<&str>,
        bytes: Option<&[u8]>,
        max: i64,
    ) -> Option<(u32, u32, Vec<u8>)> {
        let options = dict(&[(unsafe { kCGImageSourceShouldCache }, no())]);
        let source = match (path, bytes) {
            // SAFETY: a file URL; the source is released by `Cf`.
            (Some(p), _) => Cf(unsafe {
                CGImageSourceCreateWithURL(super::file_url(p).cast_const().cast(), ptr(&options))
            }),
            (_, Some(b)) => source_from_bytes(b, Some(&options)),
            _ => return None,
        };
        if source.0.is_null() {
            return None;
        }
        let thumb = dict(&[
            (
                unsafe { kCGImageSourceCreateThumbnailFromImageAlways },
                yes(),
            ),
            (unsafe { kCGImageSourceCreateThumbnailWithTransform }, yes()),
            (unsafe { kCGImageSourceThumbnailMaxPixelSize }, int(max)),
            (unsafe { kCGImageSourceShouldCacheImmediately }, yes()),
        ]);
        // SAFETY: a thumbnail released by `Cf`, drawn into a bitmap this function owns.
        let image = Cf(unsafe { CGImageSourceCreateThumbnailAtIndex(source.0, 0, ptr(&thumb)) });
        if image.0.is_null() {
            return None;
        }
        super::cg_rgba(image.0)
    }
}

/// A CGImage's pixels as premultiplied RGBA.
fn cg_rgba(cg: *mut std::ffi::c_void) -> Option<(u32, u32, Vec<u8>)> {
    // SAFETY: a CGImage drawn into a bitmap context this function owns.
    unsafe {
        let (w, h) = (CGImageGetWidth(cg), CGImageGetHeight(cg));
        if w == 0 || h == 0 {
            return None;
        }
        let mut pixels = vec![0u8; w * h * 4];
        let space = device_rgb();
        let context = CGBitmapContextCreate(pixels.as_mut_ptr().cast(), w, h, 8, w * 4, space, 1);
        cf_release(space);
        if context.is_null() {
            return None;
        }
        CGContextDrawImage(
            context,
            CGRect {
                x: 0.0,
                y: 0.0,
                w: w as f64,
                h: h as f64,
            },
            cg,
        );
        CGContextRelease(context);
        Some((w as u32, h as u32, pixels))
    }
}

/// `.byteCount(style: .memory)`.
pub fn format_memory(bytes: i64) -> String {
    // SAFETY: NSByteCountFormatterCountStyleMemory = 2.
    unsafe {
        rust_string(
            msg_send![class!(NSByteCountFormatter), stringFromByteCount: bytes, countStyle: 2isize],
        )
        .unwrap_or_default()
    }
}

fn date_formatter(language: &str, template: Option<&str>, gmt: bool) -> Retained<AnyObject> {
    // SAFETY: a formatter with a fixed locale and, when asked, the GMT zone.
    unsafe {
        let f: Retained<AnyObject> = msg_send![class!(NSDateFormatter), new];
        let locale: *mut AnyObject =
            msg_send![class!(NSLocale), localeWithLocaleIdentifier: &*ns_string(language)];
        let _: () = msg_send![&*f, setLocale: locale];
        match template {
            Some(t) => {
                let format: *mut AnyObject = msg_send![class!(NSDateFormatter), dateFormatFromTemplate: &*ns_string(t), options: 0usize, locale: locale];
                let _: () = msg_send![&*f, setDateFormat: format];
            }
            None => {
                let _: () = msg_send![&*f, setDateStyle: 2usize];
            }
        }
        if gmt {
            let zone: *mut AnyObject =
                msg_send![class!(NSTimeZone), timeZoneForSecondsFromGMT: 0isize];
            let _: () = msg_send![&*f, setTimeZone: zone];
        }
        f
    }
}

/// `LabUsageDay.formatted(locale:)`: a civil day, abbreviated, read in GMT.
pub fn civil_day_label(day: i64, language: &str) -> String {
    let f = date_formatter(language, None, true);
    // SAFETY: a date at midnight GMT of that day.
    unsafe {
        let d: *mut AnyObject =
            msg_send![class!(NSDate), dateWithTimeIntervalSince1970: day as f64 * 86_400.0];
        rust_string(msg_send![&*f, stringFromDate: d]).unwrap_or_default()
    }
}

/// `.dateTime.year().month(.abbreviated).day().hour().minute()`.
pub fn day_and_time(since_1970: f64, language: &str) -> String {
    let f = date_formatter(language, Some("yMMMdjmm"), false);
    // SAFETY: as above.
    unsafe {
        let d: *mut AnyObject =
            msg_send![class!(NSDate), dateWithTimeIntervalSince1970: since_1970];
        rust_string(msg_send![&*f, stringFromDate: d]).unwrap_or_default()
    }
}

/// What `LabHardwareView` and `LabHardware` read.
pub struct Hardware {
    pub chip: String,
    pub machine: String,
    pub cores: i64,
    pub memory: u64,
    pub gpu: Option<(String, u64)>,
    pub system: String,
}

pub fn hardware() -> Hardware {
    let gpu = unsafe {
        // SAFETY: a retained device (or nil), its name and recommended working set.
        let device = MTLCreateSystemDefaultDevice();
        if device.is_null() {
            None
        } else {
            let name = rust_string(msg_send![device, name]).unwrap_or_default();
            let bytes: u64 = msg_send![device, recommendedMaxWorkingSetSize];
            let _: () = msg_send![device, release];
            Some((name, bytes))
        }
    };
    // SAFETY: NSProcessInfo's own values.
    let (cores, system) = unsafe {
        let info: *mut AnyObject = msg_send![class!(NSProcessInfo), processInfo];
        let n: usize = msg_send![info, processorCount];
        (
            n as i64,
            rust_string(msg_send![info, operatingSystemVersionString]).unwrap_or_default(),
        )
    };
    Hardware {
        chip: sysctl_string("machdep.cpu.brand_string").unwrap_or_else(|| "—".into()),
        machine: sysctl_string("hw.model").unwrap_or_else(|| "—".into()),
        cores,
        memory: physical_memory(),
        gpu,
        system,
    }
}

/// `ProcessInfo.thermalState` (0 nominal … 3 critical) and `isLowPowerModeEnabled`.
pub fn power_state() -> (i64, bool) {
    // SAFETY: NSProcessInfo's own values.
    unsafe {
        let info: *mut AnyObject = msg_send![class!(NSProcessInfo), processInfo];
        let t: isize = msg_send![info, thermalState];
        let low: bool = msg_send![info, isLowPowerModeEnabled];
        (t as i64, low)
    }
}

/// The PNG on the general pasteboard (`public.png`).
pub fn copy_png(png: &[u8]) -> bool {
    // SAFETY: the general pasteboard and an NSData copy of the bytes.
    unsafe {
        let board: *mut AnyObject = msg_send![class!(NSPasteboard), generalPasteboard];
        let _: isize = msg_send![board, clearContents];
        let data: *mut AnyObject = msg_send![class!(NSData), dataWithBytes: png.as_ptr().cast::<std::ffi::c_void>(), length: png.len()];
        msg_send![board, setData: data, forType: &*ns_string("public.png")]
    }
}

// MARK: Updates (`UpdateManager.swift`, `EngineRuntimeStore.swift`)

/// `String.localizedStandardCompare`.
pub fn localized_standard_compare(a: &str, b: &str) -> std::cmp::Ordering {
    // SAFETY: two NSStrings; NSComparisonResult is -1, 0 or 1.
    let r: isize =
        unsafe { msg_send![&*ns_string_exact(a), localizedStandardCompare: &*ns_string_exact(b)] };
    r.cmp(&0)
}

/// `Bundle.main.bundleURL` when this process runs from an `.app`; None for a bare binary.
pub fn bundle_path() -> Option<std::path::PathBuf> {
    let exe = std::env::current_exe().ok()?;
    let contents = exe.parent()?.parent()?;
    let app = contents.parent()?;
    (exe.parent()?.file_name()? == "MacOS"
        && contents.file_name()? == "Contents"
        && app.extension()? == "app"
        && contents.join("Info.plist").is_file())
    .then(|| app.to_path_buf())
}

/// `Bundle.main.object(forInfoDictionaryKey:)` as a string.
pub fn bundle_info(key: &str) -> Option<String> {
    bundle_path()?;
    // SAFETY: the main bundle's Info.plist value, an NSString or nil.
    unsafe {
        let bundle: *mut AnyObject = msg_send![class!(NSBundle), mainBundle];
        if bundle.is_null() {
            return None;
        }
        let value: *mut AnyObject = msg_send![bundle, objectForInfoDictionaryKey: &*ns_string(key)];
        if value.is_null() {
            return None;
        }
        let is_string: bool = msg_send![value, isKindOfClass: class!(NSString)];
        if is_string { rust_string(value) } else { None }
    }
}

/// `ProcessInfo.operatingSystemVersion` as `major.minor.patch`.
pub fn os_version_string() -> String {
    let v = sysctl_string("kern.osproductversion").unwrap_or_default();
    let mut parts: Vec<i64> = v
        .split('.')
        .map(|p| p.parse::<i64>().unwrap_or(0))
        .collect();
    parts.resize(3, 0);
    format!("{}.{}.{}", parts[0], parts[1], parts[2])
}

/// Brings the app and its window forward (`makeKeyAndOrderFront` + `NSApp.activate()`).
pub fn activate_app() {
    // SAFETY: AppKit on the main thread.
    unsafe {
        let app: *mut AnyObject = msg_send![class!(NSApplication), sharedApplication];
        if app.is_null() {
            return;
        }
        let _: () = msg_send![app, unhide: std::ptr::null::<AnyObject>()];
        let windows: *mut AnyObject = msg_send![app, windows];
        let count: usize = if windows.is_null() {
            0
        } else {
            msg_send![windows, count]
        };
        for i in 0..count {
            let w: *mut AnyObject = msg_send![windows, objectAtIndex: i];
            let main: bool = msg_send![w, canBecomeMain];
            if main {
                let _: () = msg_send![w, makeKeyAndOrderFront: std::ptr::null::<AnyObject>()];
                break;
            }
        }
        let _: () = msg_send![app, activateIgnoringOtherApps: true];
    }
}
