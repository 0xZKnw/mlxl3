//! The image generation's files, after `GeneratedImageHistory.swift` (sizes, variants, the
//! saved pictures and their settings), `ImageGenerationUsage.swift` (the SQLite count),
//! `ImageModelCatalog.swift` (the model packages and where they are installed) and
//! `ImageModelDownload.swift` (the verified, resumable download).

use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};

use serde_json::json;

use crate::i18n::{l, ls};

// MARK: sizes and variants

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Size {
    pub width: i64,
    pub height: i64,
}

impl Size {
    pub const fn square(side: i64) -> Self {
        Size {
            width: side,
            height: side,
        }
    }
    pub const PRESETS: [Size; 4] = [
        Size::square(512),
        Size::square(768),
        Size::square(1024),
        Size::square(2048),
    ];
    pub fn label(&self) -> String {
        format!("{} × {}", self.width, self.height)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Variant {
    Base,
    Turbo,
}

impl Variant {
    pub fn raw(self) -> &'static str {
        match self {
            Variant::Base => "base",
            Variant::Turbo => "turbo",
        }
    }
    pub fn from_raw(s: &str) -> Option<Self> {
        match s {
            "base" => Some(Variant::Base),
            "turbo" => Some(Variant::Turbo),
            _ => None,
        }
    }
    pub fn title(self) -> &'static str {
        match self {
            Variant::Turbo => "Turbo",
            Variant::Base => "Base",
        }
    }
    pub fn step_range(self) -> std::ops::RangeInclusive<i64> {
        match self {
            Variant::Turbo => 8..=8,
            Variant::Base => 2..=50,
        }
    }
}

// MARK: JSON as `JSONDecoder` reads it

/// A JSON value as `JSONDecoder`'s scanner keeps it: numbers as their text, object members
/// in order (the first of duplicate keys is the one read).
#[derive(Clone, Debug, PartialEq)]
pub enum J {
    Null,
    Bool(bool),
    Num(String),
    Str(String),
    Arr(Vec<J>),
    Obj(Vec<(String, J)>),
}

/// `JSONDecoder`'s grammar: a UTF-8 BOM and trailing commas pass; leading zeros, comments
/// and trailing text do not.
pub fn parse_json(bytes: &[u8]) -> Option<J> {
    let bytes = bytes.strip_prefix(b"\xEF\xBB\xBF").unwrap_or(bytes);
    let text = std::str::from_utf8(bytes).ok()?;
    let mut p = Parser {
        s: text.as_bytes(),
        i: 0,
        text,
    };
    let v = p.value(0)?;
    p.ws();
    (p.i == p.s.len()).then_some(v)
}

struct Parser<'a> {
    s: &'a [u8],
    i: usize,
    text: &'a str,
}

impl Parser<'_> {
    fn ws(&mut self) {
        while self.i < self.s.len() && matches!(self.s[self.i], b' ' | b'\t' | b'\n' | b'\r') {
            self.i += 1
        }
    }
    fn peek(&self) -> Option<u8> {
        self.s.get(self.i).copied()
    }
    fn lit(&mut self, word: &str, v: J) -> Option<J> {
        if self.s[self.i..].starts_with(word.as_bytes()) {
            self.i += word.len();
            Some(v)
        } else {
            None
        }
    }
    fn value(&mut self, depth: usize) -> Option<J> {
        if depth > 512 {
            return None;
        }
        self.ws();
        match self.peek()? {
            b'{' => {
                self.i += 1;
                let mut members: Vec<(String, J)> = Vec::new();
                loop {
                    self.ws();
                    match self.peek()? {
                        b'}' => {
                            self.i += 1;
                            return Some(J::Obj(members));
                        }
                        b'"' => {
                            let k = self.string()?;
                            self.ws();
                            if self.peek()? != b':' {
                                return None;
                            }
                            self.i += 1;
                            let v = self.value(depth + 1)?;
                            members.push((k, v));
                            self.ws();
                            match self.peek()? {
                                b',' => self.i += 1,
                                b'}' => {
                                    self.i += 1;
                                    return Some(J::Obj(members));
                                }
                                _ => return None,
                            }
                        }
                        _ => return None,
                    }
                }
            }
            b'[' => {
                self.i += 1;
                let mut items = Vec::new();
                loop {
                    self.ws();
                    if self.peek()? == b']' {
                        self.i += 1;
                        return Some(J::Arr(items));
                    }
                    items.push(self.value(depth + 1)?);
                    self.ws();
                    match self.peek()? {
                        b',' => self.i += 1,
                        b']' => {
                            self.i += 1;
                            return Some(J::Arr(items));
                        }
                        _ => return None,
                    }
                }
            }
            b'"' => self.string().map(J::Str),
            b't' => self.lit("true", J::Bool(true)),
            b'f' => self.lit("false", J::Bool(false)),
            b'n' => self.lit("null", J::Null),
            b'-' | b'0'..=b'9' => self.number(),
            _ => None,
        }
    }
    fn number(&mut self) -> Option<J> {
        let start = self.i;
        if self.peek() == Some(b'-') {
            self.i += 1
        }
        let digits = |p: &mut Self| {
            let s = p.i;
            while p.peek().is_some_and(|c| c.is_ascii_digit()) {
                p.i += 1
            }
            p.i - s
        };
        match self.peek()? {
            b'0' => {
                self.i += 1;
                if self.peek().is_some_and(|c| c.is_ascii_digit()) {
                    return None;
                }
            }
            b'1'..=b'9' => {
                digits(self);
            }
            _ => return None,
        }
        if self.peek() == Some(b'.') {
            self.i += 1;
            if digits(self) == 0 {
                return None;
            }
        }
        if matches!(self.peek(), Some(b'e' | b'E')) {
            self.i += 1;
            if matches!(self.peek(), Some(b'+' | b'-')) {
                self.i += 1
            }
            if digits(self) == 0 {
                return None;
            }
        }
        Some(J::Num(self.text[start..self.i].to_string()))
    }
    fn hex4(&mut self) -> Option<u32> {
        let h = self.text.get(self.i..self.i + 4)?;
        if !h.bytes().all(|c| c.is_ascii_hexdigit()) {
            return None;
        }
        self.i += 4;
        u32::from_str_radix(h, 16).ok()
    }
    fn string(&mut self) -> Option<String> {
        self.i += 1;
        let mut out = String::new();
        loop {
            let c = self.peek()?;
            match c {
                b'"' => {
                    self.i += 1;
                    return Some(out);
                }
                b'\\' => {
                    self.i += 1;
                    let e = self.peek()?;
                    self.i += 1;
                    match e {
                        b'"' => out.push('"'),
                        b'\\' => out.push('\\'),
                        b'/' => out.push('/'),
                        b'b' => out.push('\u{8}'),
                        b'f' => out.push('\u{c}'),
                        b'n' => out.push('\n'),
                        b'r' => out.push('\r'),
                        b't' => out.push('\t'),
                        b'u' => {
                            let hi = self.hex4()?;
                            let scalar = if (0xD800..0xDC00).contains(&hi) {
                                if !self.s[self.i..].starts_with(b"\\u") {
                                    return None;
                                }
                                self.i += 2;
                                let lo = self.hex4()?;
                                if !(0xDC00..0xE000).contains(&lo) {
                                    return None;
                                }
                                0x10000 + ((hi - 0xD800) << 10) + (lo - 0xDC00)
                            } else if (0xDC00..0xE000).contains(&hi) {
                                return None;
                            } else {
                                hi
                            };
                            out.push(char::from_u32(scalar)?);
                        }
                        _ => return None,
                    }
                }
                0..=0x1F => return None,
                _ => {
                    let ch = self.text[self.i..].chars().next()?;
                    out.push(ch);
                    self.i += ch.len_utf8();
                }
            }
        }
    }
}

impl J {
    /// A member as `KeyedDecodingContainer` finds it: the first with that name.
    pub fn get(&self, key: &str) -> Option<&J> {
        match self {
            J::Obj(m) => m.iter().find(|(k, _)| k == key).map(|(_, v)| v),
            _ => None,
        }
    }
}

/// `decode(Int.self)`: an integer, or a number with no fraction that `Int(exactly:)` takes.
pub fn j_int(v: &J) -> Result<i64, ()> {
    let J::Num(t) = v else { return Err(()) };
    if let Ok(i) = t.parse::<i64>() {
        return Ok(i);
    }
    if !t.contains(['.', 'e', 'E']) {
        return Err(());
    }
    let d: f64 = t.parse().map_err(|_| ())?;
    (d.is_finite()
        && d.fract() == 0.0
        && (-9.223_372_036_854_776e18..9.223_372_036_854_776e18).contains(&d))
    .then_some(d as i64)
    .ok_or(())
}
fn j_f64(v: &J) -> Result<f64, ()> {
    let J::Num(t) = v else { return Err(()) };
    t.parse::<f64>().ok().filter(|d| d.is_finite()).ok_or(())
}
fn j_str(v: &J) -> Result<String, ()> {
    if let J::Str(s) = v {
        Ok(s.clone())
    } else {
        Err(())
    }
}
fn j_bool(v: &J) -> Result<bool, ()> {
    if let J::Bool(b) = v { Ok(*b) } else { Err(()) }
}
/// `decode(_:forKey:)`.
fn req<T>(o: &J, key: &str, f: fn(&J) -> Result<T, ()>) -> Result<T, ()> {
    o.get(key).ok_or(()).and_then(f)
}
/// `decodeIfPresent(_:forKey:)`: missing and null are nil, any other mismatch fails.
fn opt<T>(o: &J, key: &str, f: fn(&J) -> Result<T, ()>) -> Result<Option<T>, ()> {
    match o.get(key) {
        None | Some(J::Null) => Ok(None),
        Some(v) => f(v).map(Some),
    }
}

// MARK: history (`GeneratedImageHistory`)

/// `GeneratedImageRecord`. `created_at` is in seconds since 2001 (`Date`).
#[derive(Clone, Debug, PartialEq)]
pub struct Record {
    pub file: PathBuf,
    pub created_at: f64,
    pub prompt: Option<String>,
    pub model_name: Option<String>,
    pub variant: Option<Variant>,
    pub width: i64,
    pub height: i64,
    pub steps: Option<i64>,
    pub seed: Option<u32>,
    pub is_edit: bool,
}

impl Record {
    pub fn name(&self) -> String {
        self.file
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_default()
    }

    /// `newestFirst`.
    pub fn newest_first(a: &Record, b: &Record) -> std::cmp::Ordering {
        if a.created_at != b.created_at {
            return b
                .created_at
                .partial_cmp(&a.created_at)
                .unwrap_or(std::cmp::Ordering::Equal);
        }
        crate::macos::json::swift_order(&a.name(), &b.name())
    }

    /// `export(to:)`: a copy of the saved PNG, unless it is the same file.
    pub fn export(&self, destination: &Path) -> Result<(), String> {
        let meta = std::fs::symlink_metadata(&self.file).map_err(|e| e.to_string())?;
        if !meta.is_file() {
            return Err(l(
                "Le fichier n’a pas pu être lu.",
                "The file couldn’t be read.",
            )
            .into());
        }
        let target = resolve(destination);
        if target == resolve(&self.file) {
            return Ok(());
        }
        if let Ok(t) = std::fs::metadata(&target) {
            use std::os::unix::fs::MetadataExt;
            if t.dev() == meta.dev() && t.ino() == meta.ino() {
                return Ok(());
            }
        }
        let png = std::fs::read(&self.file).map_err(|e| e.to_string())?;
        write_atomic(destination, &png)
    }
}

/// `resolvingSymlinksInPath()`: the path with its links followed when it exists.
pub fn resolve(p: &Path) -> PathBuf {
    std::fs::canonicalize(p).unwrap_or_else(|_| p.to_path_buf())
}

/// `Data.write(to:options: .atomic)`.
pub fn write_atomic(path: &Path, bytes: &[u8]) -> Result<(), String> {
    let dir = path.parent().ok_or("invalid path")?;
    let tmp = dir.join(format!(
        ".{}.{}.tmp",
        path.file_name()
            .map(|n| n.to_string_lossy())
            .unwrap_or_default(),
        crate::macos::uuid()
    ));
    std::fs::write(&tmp, bytes)
        .and_then(|_| std::fs::rename(&tmp, path))
        .map_err(|e| {
            let _ = std::fs::remove_file(&tmp);
            e.to_string()
        })
}

/// `FileManager.moveItem`: fails when the target exists; copies across volumes.
pub fn move_item(from: &Path, to: &Path) -> Result<(), String> {
    if std::fs::symlink_metadata(to).is_ok() {
        return Err(ls(
            format!("« {} » existe déjà.", to.display()),
            format!("“{}” already exists.", to.display()),
        ));
    }
    match std::fs::rename(from, to) {
        Ok(()) => Ok(()),
        Err(e) if e.raw_os_error() == Some(libc::EXDEV) => {
            std::fs::copy(from, to).map_err(|e| e.to_string())?;
            std::fs::remove_file(from).map_err(|e| e.to_string())
        }
        Err(e) => Err(e.to_string()),
    }
}

/// The sidecar's settings (`Metadata`).
#[derive(Clone, Debug, PartialEq)]
pub struct Metadata {
    pub version: i64,
    pub filename: String,
    pub created_at: f64,
    pub prompt: String,
    pub model_name: String,
    pub variant: Option<Variant>,
    pub size: Option<i64>,
    pub width: Option<i64>,
    pub height: Option<i64>,
    pub steps: i64,
    pub seed: u32,
    pub is_edit: Option<bool>,
}

impl Metadata {
    pub fn decode(bytes: &[u8]) -> Option<Metadata> {
        let o = parse_json(bytes)?;
        if !matches!(o, J::Obj(_)) {
            return None;
        }
        let variant = |v: &J| j_str(v).and_then(|s| Variant::from_raw(&s).ok_or(()));
        let seed = |v: &J| j_int(v).and_then(|i| u32::try_from(i).map_err(|_| ()));
        (|| {
            Ok::<_, ()>(Metadata {
                version: req(&o, "version", j_int)?,
                filename: req(&o, "filename", j_str)?,
                created_at: req(&o, "createdAt", j_f64)?,
                prompt: req(&o, "prompt", j_str)?,
                model_name: req(&o, "modelName", j_str)?,
                variant: opt(&o, "variant", variant)?,
                size: opt(&o, "size", j_int)?,
                width: opt(&o, "width", j_int)?,
                height: opt(&o, "height", j_int)?,
                steps: req(&o, "steps", j_int)?,
                seed: req(&o, "seed", seed)?,
                is_edit: opt(&o, "isEdit", j_bool)?,
            })
        })()
        .ok()
    }

    /// `JSONEncoder().encode(metadata)`: nil members are left out.
    pub fn encode(&self) -> Vec<u8> {
        let mut m = serde_json::Map::new();
        m.insert("version".into(), json!(self.version));
        m.insert("filename".into(), json!(self.filename));
        m.insert("createdAt".into(), json!(self.created_at));
        m.insert("prompt".into(), json!(self.prompt));
        m.insert("modelName".into(), json!(self.model_name));
        if let Some(v) = self.variant {
            m.insert("variant".into(), json!(v.raw()));
        }
        if let Some(v) = self.size {
            m.insert("size".into(), json!(v));
        }
        if let Some(v) = self.width {
            m.insert("width".into(), json!(v));
        }
        if let Some(v) = self.height {
            m.insert("height".into(), json!(v));
        }
        m.insert("steps".into(), json!(self.steps));
        m.insert("seed".into(), json!(self.seed));
        if let Some(v) = self.is_edit {
            m.insert("isEdit".into(), json!(v));
        }
        serde_json::to_vec(&serde_json::Value::Object(m)).unwrap_or_default()
    }

    fn matches(&self, pixels: Size) -> bool {
        match self.version {
            1 | 2 => {
                self.width.is_none()
                    && self.height.is_none()
                    && self.size == Some(pixels.width)
                    && self.size == Some(pixels.height)
            }
            3 => {
                self.size.is_none()
                    && self.width == Some(pixels.width)
                    && self.height == Some(pixels.height)
            }
            _ => false,
        }
    }

    fn record(&self, file: PathBuf, pixels: Size) -> Record {
        Record {
            file,
            created_at: self.created_at,
            prompt: Some(self.prompt.clone()),
            model_name: Some(self.model_name.clone()),
            variant: Some(self.variant.unwrap_or(Variant::Base)),
            width: pixels.width,
            height: pixels.height,
            steps: Some(self.steps),
            seed: Some(self.seed),
            is_edit: self.is_edit.unwrap_or(false),
        }
    }
}

/// A PNG the engine wrote, checked at its size (`VerifiedPNG`).
pub struct VerifiedPng {
    pub data: Vec<u8>,
    file: PathBuf,
    size: Size,
}

/// `GeneratedImageHistory`.
#[derive(Clone, Debug)]
pub struct History {
    pub directory: PathBuf,
}

/// `URL.applicationSupportDirectory/io.mlxl3.desktop/<name>`.
pub fn app_support(name: &str) -> PathBuf {
    let home = std::env::var_os("HOME")
        .map(PathBuf::from)
        .unwrap_or_default();
    home.join("Library/Application Support/io.mlxl3.desktop")
        .join(name)
}

/// `GeneratedImageHistory.filenameIdentity`: Studio's names, `Image-<UInt32>-<UUID>.png`.
pub fn filename_identity(name: &str) -> Option<(u32, String)> {
    let stem = match name.rfind('.') {
        Some(i) if i > 0 => &name[..i],
        _ => name,
    };
    let parts: Vec<&str> = stem.splitn(3, '-').collect();
    if parts.len() != 3 || parts[0] != "Image" {
        return None;
    }
    let seed: u32 = parts[1].parse().ok()?;
    if seed.to_string() != parts[1] {
        return None;
    }
    Some((seed, crate::macos::parse_uuid(parts[2])?))
}

impl History {
    pub fn new(directory: PathBuf) -> Self {
        History { directory }
    }
    pub fn default_directory() -> PathBuf {
        app_support("Generated Images")
    }

    fn sidecar(&self, name: &str) -> PathBuf {
        self.directory.join(format!(".{name}.json"))
    }

    /// `validatedPNG(at:size:)`.
    pub fn validated_png(&self, path: &Path, size: Size) -> Result<VerifiedPng, String> {
        let bad = || {
            l(
                "Le moteur a produit une image illisible.",
                "The engine returned an unreadable image.",
            )
            .to_string()
        };
        let data = std::fs::read(path).map_err(|_| bad())?;
        if !crate::macos::imageio::verified_png(&data, (size.width, size.height)) {
            return Err(bad());
        }
        Ok(VerifiedPng {
            data,
            file: path.to_path_buf(),
            size,
        })
    }

    /// `save(verifiedPNG:…)`: the PNG under its final name only once its settings are written.
    #[allow(clippy::too_many_arguments)]
    pub fn save(
        &self,
        png: &VerifiedPng,
        prompt: &str,
        model_name: &str,
        variant: Variant,
        steps: i64,
        seed: u32,
        id: &str,
        created_at: f64,
        is_edit: bool,
    ) -> Result<Record, String> {
        if !variant.step_range().contains(&steps) {
            return Err(l(
                "Nombre d’étapes incompatible avec le modèle.",
                "Step count is incompatible with the model.",
            )
            .into());
        }
        std::fs::create_dir_all(&self.directory).map_err(|e| e.to_string())?;
        let filename = format!("Image-{seed}-{id}.png");
        let image = self.directory.join(&filename);
        let pixels = png.size;
        let square = pixels.width == pixels.height;
        let metadata = Metadata {
            version: if square { 2 } else { 3 },
            filename: filename.clone(),
            created_at,
            prompt: prompt.into(),
            model_name: model_name.into(),
            variant: Some(variant),
            size: square.then_some(pixels.width),
            width: (!square).then_some(pixels.width),
            height: (!square).then_some(pixels.height),
            steps,
            seed,
            is_edit: is_edit.then_some(true),
        };
        let settings = self.sidecar(&filename);
        let staged = self.directory.join(format!(".{filename}.partial"));
        move_item(&png.file, &staged)?;
        if std::fs::metadata(&image).is_ok() || std::fs::metadata(&settings).is_ok() {
            let _ = std::fs::remove_file(&staged);
            return Err(ls(
                format!("« {filename} » existe déjà."),
                format!("“{filename}” already exists."),
            ));
        }
        let commit =
            write_atomic(&settings, &metadata.encode()).and_then(|_| move_item(&staged, &image));
        if let Err(e) = commit {
            let _ = std::fs::remove_file(&staged);
            let _ = std::fs::remove_file(&settings);
            return Err(e);
        }
        Ok(metadata.record(image, pixels))
    }

    /// `metadata(for:)`.
    fn metadata(&self, name: &str) -> Option<Metadata> {
        let file = self.sidecar(name);
        let info = std::fs::symlink_metadata(&file).ok()?;
        if !info.is_file() || info.len() > 2 * 1024 * 1024 {
            return None;
        }
        let m = Metadata::decode(&std::fs::read(&file).ok()?)?;
        if m.filename != name {
            return None;
        }
        let ok = (m.version == 1 && m.variant.is_none())
            || ([2, 3].contains(&m.version) && m.variant.is_some());
        (ok && m
            .variant
            .unwrap_or(Variant::Base)
            .step_range()
            .contains(&m.steps))
        .then_some(m)
    }

    /// `records(excluding:)`, newest first.
    pub fn records(
        &self,
        excluding: &HashSet<String>,
        cancel: Option<&AtomicBool>,
    ) -> Result<Vec<Record>, String> {
        let entries = match std::fs::read_dir(&self.directory) {
            Ok(e) => e,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(Vec::new()),
            Err(e) => return Err(e.to_string()),
        };
        let mut records = Vec::new();
        for entry in entries {
            if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
                return Err("cancelled".into());
            }
            let Ok(entry) = entry else { continue };
            let name = entry.file_name().to_string_lossy().into_owned();
            if name.starts_with('.') {
                continue;
            }
            let identity = filename_identity(&name);
            if identity
                .as_ref()
                .is_some_and(|(_, id)| excluding.contains(id))
            {
                continue;
            }
            let path = self.directory.join(&name);
            let is_png = Path::new(&name)
                .extension()
                .is_some_and(|e| e.to_string_lossy().to_lowercase() == "png");
            let Ok(info) = std::fs::symlink_metadata(&path) else {
                continue;
            };
            // `.skipsHiddenFiles` also skips the Finder's hidden flag.
            if std::os::darwin::fs::MetadataExt::st_flags(&info) & libc::UF_HIDDEN != 0 {
                continue;
            }
            if !is_png || !info.is_file() {
                continue;
            }
            let Some((w, h)) =
                crate::macos::imageio::png_file_dimensions(&path.display().to_string())
            else {
                continue;
            };
            let pixels = Size {
                width: w,
                height: h,
            };
            let seed = identity.map(|(s, _)| s);
            match self.metadata(&name) {
                Some(saved) if saved.matches(pixels) && Some(saved.seed) == seed => {
                    records.push(saved.record(path, pixels))
                }
                _ => {
                    let Some(date) = info.created().or_else(|_| info.modified()).ok() else {
                        continue;
                    };
                    records.push(Record {
                        file: path,
                        created_at: since_2001(date),
                        prompt: None,
                        model_name: None,
                        variant: None,
                        width: w,
                        height: h,
                        steps: None,
                        seed,
                        is_edit: false,
                    });
                }
            }
        }
        records.sort_by(Record::newest_first);
        Ok(records)
    }
}

/// Seconds since 2001 (`Date`'s reference).
pub fn since_2001(t: std::time::SystemTime) -> f64 {
    let s = match t.duration_since(std::time::UNIX_EPOCH) {
        Ok(d) => d.as_secs_f64(),
        Err(e) => -e.duration().as_secs_f64(),
    };
    s - 978_307_200.0
}

// MARK: usage (`ImageGenerationUsage`)

#[allow(non_camel_case_types)]
type sqlite3 = std::ffi::c_void;
#[allow(non_camel_case_types)]
type stmt = std::ffi::c_void;

#[link(name = "sqlite3")]
unsafe extern "C" {
    fn sqlite3_open_v2(
        path: *const std::ffi::c_char,
        db: *mut *mut sqlite3,
        flags: i32,
        vfs: *const std::ffi::c_char,
    ) -> i32;
    fn sqlite3_close(db: *mut sqlite3) -> i32;
    fn sqlite3_busy_timeout(db: *mut sqlite3, ms: i32) -> i32;
    fn sqlite3_exec(
        db: *mut sqlite3,
        sql: *const std::ffi::c_char,
        cb: *const std::ffi::c_void,
        arg: *mut std::ffi::c_void,
        err: *mut *mut std::ffi::c_char,
    ) -> i32;
    fn sqlite3_prepare_v2(
        db: *mut sqlite3,
        sql: *const std::ffi::c_char,
        n: i32,
        stmt: *mut *mut stmt,
        tail: *mut *const std::ffi::c_char,
    ) -> i32;
    fn sqlite3_bind_text(
        s: *mut stmt,
        i: i32,
        text: *const std::ffi::c_char,
        n: i32,
        destructor: isize,
    ) -> i32;
    fn sqlite3_bind_int64(s: *mut stmt, i: i32, v: i64) -> i32;
    fn sqlite3_step(s: *mut stmt) -> i32;
    fn sqlite3_reset(s: *mut stmt) -> i32;
    fn sqlite3_finalize(s: *mut stmt) -> i32;
    fn sqlite3_column_text(s: *mut stmt, i: i32) -> *const u8;
    fn sqlite3_column_int64(s: *mut stmt, i: i32) -> i64;
    fn sqlite3_errmsg(db: *mut sqlite3) -> *const std::ffi::c_char;
    fn sqlite3_errstr(code: i32) -> *const std::ffi::c_char;
}

const SQLITE_OK: i32 = 0;
const SQLITE_ROW: i32 = 100;
const SQLITE_DONE: i32 = 101;

/// `ImageUsageSummary`: (last 30 days, all time) per variant.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct UsageSummary {
    pub base: (i64, i64),
    pub turbo: (i64, i64),
    pub unclassified: i64,
    pub history_unavailable: bool,
}

/// The ledger beside the gallery: removing PNGs never removes their counts.
pub struct Usage {
    pub history_directory: PathBuf,
}

struct Db(*mut sqlite3);
impl Drop for Db {
    fn drop(&mut self) {
        unsafe { sqlite3_close(self.0) };
    }
}

fn cstr(p: *const std::ffi::c_char) -> String {
    if p.is_null() {
        return String::new();
    }
    // SAFETY: SQLite's NUL-terminated message.
    unsafe { std::ffi::CStr::from_ptr(p) }
        .to_string_lossy()
        .into_owned()
}

impl Db {
    fn open(url: &Path) -> Result<Db, String> {
        let parent = url.parent().ok_or("invalid path")?;
        std::fs::create_dir_all(parent).map_err(|e| e.to_string())?;
        let resolved = std::fs::canonicalize(parent).map_err(|e| e.to_string())?;
        let path = format!(
            "{}/{}",
            resolved.display(),
            url.file_name()
                .map(|n| n.to_string_lossy())
                .unwrap_or_default()
        );
        let c = std::ffi::CString::new(path).map_err(|e| e.to_string())?;
        let mut db = std::ptr::null_mut();
        // READWRITE | CREATE | NOFOLLOW.
        let opened = unsafe {
            sqlite3_open_v2(
                c.as_ptr(),
                &mut db,
                0x2 | 0x4 | 0x0100_0000,
                std::ptr::null(),
            )
        };
        if opened != SQLITE_OK || db.is_null() {
            let message = if db.is_null() {
                cstr(unsafe { sqlite3_errstr(opened) })
            } else {
                cstr(unsafe { sqlite3_errmsg(db) })
            };
            if !db.is_null() {
                unsafe { sqlite3_close(db) };
            }
            return Err(message);
        }
        let db = Db(db);
        db.check(unsafe { sqlite3_busy_timeout(db.0, 5_000) })?;
        db.execute("CREATE TABLE IF NOT EXISTS generations (\n    id TEXT PRIMARY KEY,\n    variant TEXT NOT NULL CHECK (variant IN ('base','turbo')),\n    day INTEGER NOT NULL\n) WITHOUT ROWID")?;
        Ok(db)
    }
    fn check(&self, code: i32) -> Result<(), String> {
        if code == SQLITE_OK {
            Ok(())
        } else {
            Err(cstr(unsafe { sqlite3_errmsg(self.0) }))
        }
    }
    fn execute(&self, sql: &str) -> Result<(), String> {
        let c = std::ffi::CString::new(sql).map_err(|e| e.to_string())?;
        self.check(unsafe {
            sqlite3_exec(
                self.0,
                c.as_ptr(),
                std::ptr::null(),
                std::ptr::null_mut(),
                std::ptr::null_mut(),
            )
        })
    }
    fn statement<T>(
        &self,
        sql: &str,
        body: impl FnOnce(*mut stmt) -> Result<T, String>,
    ) -> Result<T, String> {
        let c = std::ffi::CString::new(sql).map_err(|e| e.to_string())?;
        let mut s = std::ptr::null_mut();
        self.check(unsafe {
            sqlite3_prepare_v2(self.0, c.as_ptr(), -1, &mut s, std::ptr::null_mut())
        })?;
        let r = body(s);
        unsafe { sqlite3_finalize(s) };
        r
    }
    fn insert(&self, rows: &[(String, Variant, i64)]) -> Result<(), String> {
        self.statement(
            "INSERT INTO generations(id,variant,day) VALUES (?,?,?) ON CONFLICT(id) DO NOTHING",
            |s| {
                for (id, variant, day) in rows {
                    let (id, v) = (
                        std::ffi::CString::new(id.as_str()).map_err(|e| e.to_string())?,
                        std::ffi::CString::new(variant.raw()).unwrap(),
                    );
                    // SQLITE_TRANSIENT (-1): SQLite copies the text.
                    self.check(unsafe { sqlite3_bind_text(s, 1, id.as_ptr(), -1, -1) })?;
                    self.check(unsafe { sqlite3_bind_text(s, 2, v.as_ptr(), -1, -1) })?;
                    self.check(unsafe { sqlite3_bind_int64(s, 3, *day) })?;
                    let r = unsafe { sqlite3_step(s) };
                    if r != SQLITE_DONE {
                        self.check(r)?
                    }
                    self.check(unsafe { sqlite3_reset(s) })?;
                }
                Ok(())
            },
        )
    }
    fn rows(&self, sql: &str) -> Result<Vec<(String, i64, i64)>, String> {
        self.statement(sql, |s| {
            let mut out = Vec::new();
            loop {
                let r = unsafe { sqlite3_step(s) };
                if r == SQLITE_ROW {
                    let t = unsafe { sqlite3_column_text(s, 0) };
                    let text = if t.is_null() {
                        String::new()
                    } else {
                        unsafe { std::ffi::CStr::from_ptr(t.cast()) }
                            .to_string_lossy()
                            .into_owned()
                    };
                    out.push((text, unsafe { sqlite3_column_int64(s, 1) }, unsafe {
                        sqlite3_column_int64(s, 2)
                    }));
                } else if r == SQLITE_DONE {
                    return Ok(out);
                } else {
                    self.check(r)?;
                    return Ok(out);
                }
            }
        })
    }
}

/// `LabUsagePeriod.day`: the local civil day.
pub fn civil_day(since_2001: f64) -> Option<i64> {
    let t1970 = since_2001 + 978_307_200.0;
    if !t1970.is_finite() {
        return None;
    }
    let local = t1970 + crate::macos::seconds_from_gmt(t1970) as f64;
    let d = (local / 86_400.0).floor();
    (-9.223_372_036_854_776e18..9.223_372_036_854_776e18)
        .contains(&d)
        .then_some(d as i64)
}

impl Usage {
    pub fn new(history_directory: PathBuf) -> Self {
        Usage { history_directory }
    }

    fn database(&self) -> PathBuf {
        let name = self
            .history_directory
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_default();
        self.history_directory
            .parent()
            .unwrap_or(Path::new("/"))
            .join(format!("{name}.usage.sqlite3"))
    }

    /// `record(id:variant:at:)`.
    pub fn record(&self, id: &str, variant: Variant, at: f64) -> Result<(), String> {
        let day = civil_day(at).ok_or("invalid date")?;
        Db::open(&self.database())?.insert(&[(id.to_string(), variant, day)])
    }

    /// `summary(now:calendar:)`: counts per variant for the 30 days ending on `today` and in
    /// all, after counting the gallery's pictures the ledger has not seen yet.
    pub fn summary(&self, today: i64, cancel: Option<&AtomicBool>) -> Result<UsageSummary, String> {
        let first = today.checked_sub(29).ok_or("invalid date")?;
        let db = Db::open(&self.database())?;
        let mut known = HashSet::new();
        for (id, _, _) in db.rows("SELECT id, 0, 0 FROM generations")? {
            known.insert(crate::macos::parse_uuid(&id).ok_or("corrupt usage ledger")?);
        }
        let counts = |db: &Db| -> Result<UsageSummary, String> {
            let mut out = UsageSummary::default();
            for (variant, recent, all) in db.rows(&format!("SELECT variant, SUM(day BETWEEN {first} AND {today}), COUNT(*) FROM generations GROUP BY variant"))? {
                match Variant::from_raw(&variant).ok_or("corrupt usage ledger")? { Variant::Base => out.base = (recent, all), Variant::Turbo => out.turbo = (recent, all) }
            }
            Ok(out)
        };
        let records = match History::new(self.history_directory.clone()).records(&known, cancel) {
            Ok(r) => r,
            Err(e) if e == "cancelled" => return Err(e),
            Err(_) => {
                return Ok(UsageSummary {
                    history_unavailable: true,
                    ..counts(&db)?
                });
            }
        };
        let rows: Vec<(String, Variant, i64)> = records
            .iter()
            .filter_map(|r| {
                let (_, id) = filename_identity(&r.name())?;
                Some((id, r.variant?, civil_day(r.created_at)?))
            })
            .collect();
        if !rows.is_empty() {
            db.execute("BEGIN IMMEDIATE")?;
            if let Err(e) = db.insert(&rows) {
                let _ = db.execute("ROLLBACK");
                return Err(e);
            }
            db.execute("COMMIT")?;
        }
        let mut out = counts(&db)?;
        // Pictures without a sidecar may get one later: never a guess in the ledger.
        out.unclassified = records
            .iter()
            .filter(|r| r.variant.is_none() && filename_identity(&r.name()).is_some())
            .count() as i64;
        Ok(out)
    }

    /// Every counted generation: id, variant, day.
    #[cfg(test)]
    pub fn rows(&self) -> Result<Vec<(String, String, i64)>, String> {
        let db = Db::open(&self.database())?;
        let ids = db.rows("SELECT id, 0, day FROM generations ORDER BY id")?;
        let variants = db.rows("SELECT variant, 0, 0 FROM generations ORDER BY id")?;
        Ok(ids
            .into_iter()
            .zip(variants)
            .map(|((id, _, day), (v, _, _))| (id, v, day))
            .collect())
    }
}

// MARK: catalog (`ImageModelCatalog`)

/// `ImageModelDownloadFile`.
#[derive(Clone, Debug, PartialEq)]
pub struct File {
    pub name: String,
    pub url: String,
    pub size: i64,
    pub sha256: String,
}

/// `ImageModelPackage`.
#[derive(Clone, Debug)]
pub struct Package {
    pub variant: Variant,
    pub repository: String,
    pub revision: String,
    pub files: Vec<File>,
}

fn is_lower_hex(s: &str, count: usize) -> bool {
    s.len() == count
        && s.bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
}

/// The size of a regular file, its links followed.
fn regular_size(p: &Path) -> Option<i64> {
    std::fs::metadata(p)
        .ok()
        .filter(|m| m.is_file())
        .map(|m| m.len() as i64)
}

impl Package {
    pub fn total_bytes(&self) -> i64 {
        self.files
            .iter()
            .map(|f| f.size)
            .fold(0i64, i64::wrapping_add)
    }

    /// Hugging Face snapshots can be chosen at their root or at Turbo's `4bit` folder.
    pub fn installed_folder(&self, directory: &Path) -> Option<PathBuf> {
        if self.is_installed(directory) {
            return Some(directory.to_path_buf());
        }
        if self.variant != Variant::Turbo {
            return None;
        }
        let child = directory.join("4bit");
        self.is_installed(&child).then_some(child)
    }

    /// Reads the small manifest and checks the shards' sizes; the worker verifies their SHA-256.
    pub fn is_installed(&self, directory: &Path) -> bool {
        let manifest_name = if self.variant == Variant::Base {
            "manifest.json"
        } else {
            "quantization.json"
        };
        let Some(manifest) = self.files.iter().find(|f| f.name == manifest_name) else {
            return false;
        };
        let manifest_url = resolve(&directory.join(manifest_name));
        let Some(size) = regular_size(&manifest_url).filter(|s| (1..=2_000_000).contains(s)) else {
            return false;
        };
        let Ok(data) = std::fs::read(&manifest_url) else {
            return false;
        };
        if data.len() as i64 != size {
            return false;
        }
        let published = size == manifest.size && crate::macos::sha256_hex(&data) == manifest.sha256;
        let shards: Vec<&File> = self
            .files
            .iter()
            .filter(|f| f.name.ends_with(".safetensors"))
            .collect();
        if shards.is_empty() {
            return false;
        }
        let mut total: i64 = 0;
        for file in &shards {
            let Some(length) = regular_size(&resolve(&directory.join(&file.name))) else {
                return false;
            };
            if length <= 0 || (published && length != file.size) {
                return false;
            }
            let Some(sum) = total.checked_add(length) else {
                return false;
            };
            total = sum;
        }
        if published {
            return true;
        }
        self.variant == Variant::Base && legacy_covers(&data, &shards, total)
    }
}

/// `BaseManifest.covers`: a pre-publication Base conversion.
fn legacy_covers(data: &[u8], files: &[&File], total: i64) -> bool {
    let Some(o) = parse_json(data) else {
        return false;
    };
    let manifest = (|| {
        let source = req(&o, "source", j_str)?;
        let revision = req(&o, "source_revision", j_str)?;
        let bytes = req(&o, "bytes", j_int)?;
        let parts = match o.get("parts").ok_or(())? {
            J::Arr(items) => items
                .iter()
                .map(|p| {
                    if !matches!(p, J::Obj(_)) {
                        return Err(());
                    }
                    Ok((req(p, "file", j_str)?, req(p, "sha256", j_str)?))
                })
                .collect::<Result<Vec<_>, ()>>()?,
            _ => return Err(()),
        };
        let recipe = match o.get("recipe").ok_or(())? {
            J::Obj(m) => {
                let mut seen: HashMap<String, i64> = HashMap::new();
                for (k, v) in m {
                    if !matches!(v, J::Obj(_)) {
                        return Err(());
                    }
                    let bits = req(v, "bits", j_int)?;
                    seen.entry(k.clone()).or_insert(bits);
                }
                seen
            }
            _ => return Err(()),
        };
        Ok::<_, ()>((source, revision, bytes, parts, recipe))
    })();
    let Ok((source, revision, bytes, parts, recipe)) = manifest else {
        return false;
    };
    const PROJECTIONS: [&str; 7] = [
        "attn.to_q",
        "attn.to_k",
        "attn.to_v",
        "attn.to_out.0",
        "img_mlp.proj",
        "img_mlp.gate_layer",
        "img_mlp.out",
    ];
    let names: HashSet<String> = (0..32)
        .flat_map(|b| {
            PROJECTIONS
                .iter()
                .map(move |p| format!("transformer_blocks.{b}.{p}"))
        })
        .collect();
    source == "Qwen/Qwen-Image-2.1"
        && revision == "d26bb61231c349cf6b7896fa83353113880e1ba3"
        && bytes == total
        && parts.len() == files.len()
        && parts.iter().map(|p| p.0.clone()).collect::<HashSet<_>>()
            == files.iter().map(|f| f.name.clone()).collect::<HashSet<_>>()
        && parts.iter().all(|p| is_lower_hex(&p.1, 64))
        && recipe.keys().cloned().collect::<HashSet<_>>() == names
        && recipe.values().all(|b| (3..=5).contains(b))
}

/// `ImageModelCatalog`.
#[derive(Clone, Debug)]
pub struct Catalog {
    pub models_root: PathBuf,
    pub hub_cache: Option<PathBuf>,
    pub packages: HashMap<Variant, Package>,
}

/// `ImageModelCatalog.defaultHubCache`.
pub fn default_hub_cache() -> Option<PathBuf> {
    let location = |key: &str| {
        std::env::var(key)
            .ok()
            .filter(|v| !v.is_empty())
            .map(|v| PathBuf::from(expand_tilde(&v)))
    };
    if let Some(p) = location("HF_HUB_CACHE").or_else(|| location("HUGGINGFACE_HUB_CACHE")) {
        return Some(p);
    }
    if let Some(home) = location("HF_HOME") {
        return Some(home.join("hub"));
    }
    let cache = location("XDG_CACHE_HOME")
        .unwrap_or_else(|| PathBuf::from(std::env::var("HOME").unwrap_or_default()).join(".cache"));
    Some(cache.join("huggingface/hub"))
}

fn expand_tilde(p: &str) -> String {
    match p.strip_prefix('~') {
        Some(rest) if rest.is_empty() || rest.starts_with('/') => {
            format!("{}{rest}", std::env::var("HOME").unwrap_or_default())
        }
        _ => p.to_string(),
    }
}

/// The bundled `image-models.json`.
pub const PACKAGES: &str = include_str!("../../MLXL3Studio/Resources/Image21/image-models.json");

impl Catalog {
    pub fn default_models_root() -> PathBuf {
        app_support("ImageModels")
    }

    pub fn bundled() -> Catalog {
        Catalog {
            models_root: Self::default_models_root(),
            hub_cache: default_hub_cache(),
            packages: read_packages(PACKAGES.as_bytes()).unwrap_or_default(),
        }
    }

    pub fn package(&self, variant: Variant) -> Result<&Package, String> {
        self.packages.get(&variant).ok_or_else(|| {
            l(
                "Le catalogue des modèles Image est indisponible.",
                "The image model catalog is unavailable.",
            )
            .into()
        })
    }

    pub fn destination(&self, variant: Variant) -> PathBuf {
        self.models_root.join(if variant == Variant::Turbo {
            "Qwen-Image-2.1-Turbo-EXL3-4bit"
        } else {
            "Qwen-Image-2.1-EXL3-4bpw"
        })
    }

    /// A verified file left in the private staging folder by an interrupted download.
    pub fn has_partial_download(&self, variant: Variant, cancel: &AtomicBool) -> bool {
        let stage = staging_directory(&self.destination(variant));
        let Some(package) = self.packages.get(&variant) else {
            return false;
        };
        if !std::fs::symlink_metadata(&stage).is_ok_and(|m| m.is_dir()) {
            return false;
        }
        let Ok(entries) = std::fs::read_dir(&stage) else {
            return false;
        };
        let names: HashSet<String> = entries
            .filter_map(|e| e.ok())
            .map(|e| e.file_name().to_string_lossy().into_owned())
            .collect();
        let mut candidates: Vec<&File> = package
            .files
            .iter()
            .filter(|f| names.contains(&f.name))
            .collect();
        candidates.sort_by_key(|f| f.size);
        for file in candidates {
            if cancel.load(Ordering::Relaxed) {
                return false;
            }
            let url = stage.join(&file.name);
            if !std::fs::symlink_metadata(&url).is_ok_and(|m| m.is_file()) {
                continue;
            }
            if matches(&url, file, cancel) == Ok(true) {
                return true;
            }
        }
        false
    }

    /// `installedDirectory(for:preferred:)`: a chosen folder, the managed copy, then the Hub cache.
    pub fn installed_directory(
        &self,
        variant: Variant,
        preferred: Option<&Path>,
    ) -> Option<PathBuf> {
        let package = self.packages.get(&variant)?;
        if let Some(p) = preferred
            && let Some(local) = package.installed_folder(p)
        {
            return Some(local);
        }
        let managed = self.destination(variant);
        if package.is_installed(&managed) {
            return Some(managed);
        }
        let hub = self.hub_cache.as_ref()?;
        let snapshots = hub
            .join(format!("models--{}", package.repository.replace('/', "--")))
            .join("snapshots");
        let at = |revision: &str| {
            let s = snapshots.join(revision);
            if variant == Variant::Turbo {
                s.join("4bit")
            } else {
                s
            }
        };
        let pinned = at(&package.revision);
        if package.is_installed(&pinned) {
            return Some(pinned);
        }
        let mut revisions: Vec<String> = std::fs::read_dir(&snapshots)
            .ok()?
            .filter_map(|e| e.ok())
            .map(|e| e.file_name().to_string_lossy().into_owned())
            .collect();
        revisions.sort_by(|a, b| crate::macos::json::swift_order(a, b));
        revisions
            .into_iter()
            .filter(|r| *r != package.revision && is_lower_hex(r, 40))
            .map(|r| at(&r))
            .find(|c| package.is_installed(c))
    }
}

/// `readPackages(at:)`.
pub fn read_packages(bytes: &[u8]) -> Result<HashMap<Variant, Package>, String> {
    let invalid = || {
        l(
            "Le catalogue des modèles Image est indisponible.",
            "The image model catalog is unavailable.",
        )
        .to_string()
    };
    let o = parse_json(bytes).ok_or_else(invalid)?;
    let J::Obj(_) = o else { return Err(invalid()) };
    let mut result = HashMap::new();
    for variant in [Variant::Base, Variant::Turbo] {
        let repository = if variant == Variant::Turbo {
            "jyohukuchan/Qwen-Image-2.1-Turbo-EXL3"
        } else {
            "Henk0o/mlxl3-image21-exl3-4bpw"
        };
        let entry = o.get(variant.raw()).ok_or_else(invalid)?;
        let repo = req(entry, "repository", j_str).map_err(|_| invalid())?;
        let revision = req(entry, "revision", j_str).map_err(|_| invalid())?;
        let J::Arr(items) = entry.get("files").ok_or_else(invalid)? else {
            return Err(invalid());
        };
        let mut files = Vec::new();
        for item in items {
            let name = req(item, "name", j_str).map_err(|_| invalid())?;
            let size = req(item, "size", j_int).map_err(|_| invalid())?;
            let sha = req(item, "sha256", j_str).map_err(|_| invalid())?;
            files.push((name, size, sha));
        }
        if repo != repository
            || !is_lower_hex(&revision, 40)
            || files.is_empty()
            || files
                .iter()
                .map(|f| f.0.clone())
                .collect::<HashSet<_>>()
                .len()
                != files.len()
        {
            return Err(invalid());
        }
        let remote = format!(
            "https://huggingface.co/{repository}/resolve/{revision}{}",
            if variant == Variant::Turbo {
                "/4bit"
            } else {
                ""
            }
        );
        let mut total: i64 = 0;
        let mut out = Vec::new();
        for (name, size, sha) in files {
            let sum = total.checked_add(size);
            let name_ok = !name.is_empty()
                && !name.starts_with('.')
                && name
                    .bytes()
                    .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'.' | b'_'));
            if !name_ok || size <= 0 || sum.is_none() || !is_lower_hex(&sha, 64) {
                return Err(invalid());
            }
            total = sum.unwrap();
            out.push(File {
                url: format!("{remote}/{name}"),
                name,
                size,
                sha256: sha,
            });
        }
        result.insert(
            variant,
            Package {
                variant,
                repository: repository.into(),
                revision,
                files: out,
            },
        );
    }
    Ok(result)
}

// MARK: download (`ImageModelDownload`)

/// Why an install stopped.
#[derive(Clone, Debug, PartialEq)]
pub enum Stop {
    Cancelled,
    Failed(String),
}

impl From<String> for Stop {
    fn from(s: String) -> Self {
        Stop::Failed(s)
    }
}

pub fn staging_directory(destination: &Path) -> PathBuf {
    let name = destination
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_default();
    destination
        .parent()
        .unwrap_or(Path::new("/"))
        .join(format!(".{name}.partial"))
}

/// `ImageModelDownload.matches`: the file (links followed) has the catalogue's size and SHA-256.
pub fn matches(url: &Path, file: &File, cancel: &AtomicBool) -> Result<bool, Stop> {
    use std::io::Read;
    let resolved = resolve(url);
    let Ok(info) = std::fs::metadata(&resolved) else {
        return Ok(false);
    };
    if !info.is_file() || info.len() as i64 != file.size {
        return Ok(false);
    }
    let mut handle = std::fs::File::open(&resolved).map_err(|e| Stop::Failed(e.to_string()))?;
    let mut hash = crate::macos::Sha256::new();
    let mut block = vec![0u8; 1024 * 1024];
    loop {
        let n = handle
            .read(&mut block)
            .map_err(|e| Stop::Failed(e.to_string()))?;
        if n == 0 {
            break;
        }
        if cancel.load(Ordering::Relaxed) {
            return Err(Stop::Cancelled);
        }
        hash.update(&block[..n]);
    }
    Ok(hash.hex() == file.sha256)
}

/// `totalSize(of:)`: the catalogue's checks before anything is written.
fn total_size(files: &[File]) -> Result<i64, Stop> {
    let invalid = || {
        Stop::Failed(
            l(
                "Catalogue de téléchargement invalide.",
                "Invalid download catalog.",
            )
            .into(),
        )
    };
    let mut names = HashSet::new();
    let mut total: i64 = 0;
    for f in files {
        let https = f
            .url
            .strip_prefix("https://")
            .is_some_and(|rest| !rest.is_empty() && !rest.starts_with('/'));
        let sum = total.checked_add(f.size);
        if f.name.is_empty()
            || f.name.starts_with('.')
            || f.name.contains('/')
            || f.name.contains('\\')
            || f.name.contains('\0')
            || !names.insert(f.name.to_lowercase())
            || !https
            || f.size <= 0
            || sum.is_none()
            || !is_lower_hex(&f.sha256, 64)
        {
            return Err(invalid());
        }
        total = sum.unwrap();
    }
    if total <= 0 {
        return Err(Stop::Failed(
            l("Catalogue vide.", "Empty download catalog.").into(),
        ));
    }
    Ok(total)
}

/// Downloads one file to `target`, reporting the bytes received.
pub type Fetch<'a> = dyn Fn(&File, &Path, &dyn Fn(i64)) -> Result<(), Stop> + 'a;

/// `install(files:to:progress:)`: verified files survive an interruption in a private staging
/// folder beside the destination, which they join once all are there.
pub fn install(
    files: &[File],
    destination: &Path,
    progress: &dyn Fn(i64, i64),
    cancel: &AtomicBool,
    fetch: &Fetch,
) -> Result<(), Stop> {
    let total = total_size(files)?;
    let parent = destination.parent().unwrap_or(Path::new("/"));
    let stage = staging_directory(destination);
    if cancel.load(Ordering::Relaxed) {
        return Err(Stop::Cancelled);
    }
    std::fs::create_dir_all(parent).map_err(|e| Stop::Failed(e.to_string()))?;
    let c = std::ffi::CString::new(parent.as_os_str().as_encoded_bytes())
        .map_err(|e| Stop::Failed(e.to_string()))?;
    // The managed root is shared by windows and processes: lock the directory itself.
    let lock = unsafe {
        libc::open(
            c.as_ptr(),
            libc::O_RDONLY | libc::O_DIRECTORY | libc::O_CLOEXEC,
        )
    };
    if lock < 0 {
        return Err(Stop::Failed(std::io::Error::last_os_error().to_string()));
    }
    struct Fd(i32);
    impl Drop for Fd {
        fn drop(&mut self) {
            unsafe { libc::close(self.0) };
        }
    }
    let _lock = Fd(lock);
    if unsafe { libc::flock(lock, libc::LOCK_EX | libc::LOCK_NB) } != 0 {
        return Err(Stop::Failed(
            l(
                "Un autre téléchargement de modèle image est en cours.",
                "Another image model download is already running.",
            )
            .into(),
        ));
    }
    for url in [&stage, &destination.to_path_buf()] {
        if let Ok(m) = std::fs::symlink_metadata(url)
            && !m.is_dir()
        {
            return Err(Stop::Failed(
                l("Dossier de modèle invalide.", "Invalid model directory.").into(),
            ));
        }
    }
    let incoming = stage.join(".incoming");
    if let Err(e) = std::fs::remove_file(&incoming)
        && e.kind() != std::io::ErrorKind::NotFound
    {
        return Err(Stop::Failed(e.to_string()));
    }
    let mut completed: i64 = 0;
    let mut pending: Vec<&File> = Vec::new();
    progress(0, total);
    struct Rmdir(PathBuf);
    impl Drop for Rmdir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir(&self.0);
        }
    }
    let _cleanup = Rmdir(stage.clone());
    for file in files {
        if cancel.load(Ordering::Relaxed) {
            return Err(Stop::Cancelled);
        }
        let installed = destination.join(&file.name);
        let cached = stage.join(&file.name);
        let kind = std::fs::symlink_metadata(&cached)
            .ok()
            .map(|m| m.file_type());
        let (regular, link) = (
            kind.is_some_and(|k| k.is_file()),
            kind.is_some_and(|k| k.is_symlink()),
        );
        if matches(&installed, file, cancel)? {
            // An external installation may have completed while this download was paused.
            if (regular || link) && resolve(&installed) != resolve(&cached) {
                std::fs::remove_file(&cached).map_err(|e| Stop::Failed(e.to_string()))?
            }
        } else {
            std::fs::create_dir_all(&stage).map_err(|e| Stop::Failed(e.to_string()))?;
            if kind.is_some() && !regular && !link {
                return Err(Stop::Failed(
                    l("Fichier de reprise invalide.", "Invalid staged file.").into(),
                ));
            }
            if !regular || !matches(&cached, file, cancel)? {
                if regular || link {
                    std::fs::remove_file(&cached).map_err(|e| Stop::Failed(e.to_string()))?
                }
                let offset = completed;
                fetch_one(
                    file,
                    &cached,
                    &|n| progress(offset + n, total),
                    cancel,
                    fetch,
                )?;
            }
            pending.push(file);
        }
        completed += file.size;
        progress(completed, total);
    }
    if cancel.load(Ordering::Relaxed) {
        return Err(Stop::Cancelled);
    }
    if pending.is_empty() {
        return Ok(());
    }
    if std::fs::metadata(destination).is_err() {
        let staged: HashSet<String> = std::fs::read_dir(&stage)
            .map_err(|e| Stop::Failed(e.to_string()))?
            .filter_map(|e| e.ok())
            .map(|e| e.file_name().to_string_lossy().into_owned())
            .collect();
        if staged != files.iter().map(|f| f.name.clone()).collect() {
            return Err(Stop::Failed(
                l(
                    "Le dossier de reprise contient des fichiers inattendus.",
                    "The staged download contains unexpected files.",
                )
                .into(),
            ));
        }
        std::fs::rename(&stage, destination).map_err(|e| Stop::Failed(e.to_string()))?;
    } else {
        // Repair in place; the manifests come last so a completed model is found only then.
        let manifests = ["quantization.json", "manifest.json"];
        let ordered = pending
            .iter()
            .filter(|f| !manifests.contains(&f.name.as_str()))
            .chain(
                pending
                    .iter()
                    .filter(|f| manifests.contains(&f.name.as_str())),
            );
        for file in ordered {
            std::fs::rename(stage.join(&file.name), destination.join(&file.name))
                .map_err(|e| Stop::Failed(e.to_string()))?;
        }
    }
    Ok(())
}

/// `fetch(_:into:report:)`: the response lands in the staging folder's `.incoming`, is
/// verified, then takes its name.
fn fetch_one(
    file: &File,
    stage: &Path,
    report: &dyn Fn(i64),
    cancel: &AtomicBool,
    fetch: &Fetch,
) -> Result<(), Stop> {
    let temporary = stage.parent().unwrap_or(Path::new("/")).join(".incoming");
    struct Unlink(PathBuf);
    impl Drop for Unlink {
        fn drop(&mut self) {
            let _ = std::fs::remove_file(&self.0);
        }
    }
    let _unlink = Unlink(temporary.clone());
    let result = fetch(file, &temporary, report);
    if cancel.load(Ordering::Relaxed) {
        return Err(Stop::Cancelled);
    }
    result?;
    if !matches(&temporary, file, cancel)? {
        return Err(Stop::Failed(ls(
            format!("Le fichier {} est incomplet ou endommagé.", file.name),
            format!("The file {} is incomplete or damaged.", file.name),
        )));
    }
    move_item(&temporary, stage).map_err(Stop::Failed)
}

/// HTTPS downloads through `curl`, as `URLSession` makes them for the app: HTTPS only (redirects
/// too), no cookies or compression, 60 s without data or to connect, 24 h at most, status 200.
pub struct Curl {
    pub cancel: std::sync::Arc<AtomicBool>,
    pub ca: Option<PathBuf>,
}

impl Curl {
    pub fn fetch(&self, file: &File, target: &Path, report: &dyn Fn(i64)) -> Result<(), Stop> {
        use std::process::{Command, Stdio};
        let mut cmd = Command::new("/usr/bin/curl");
        cmd.args([
            "-q",
            "--silent",
            "--show-error",
            "--location",
            "--proto",
            "=https",
            "--proto-redir",
            "=https",
            "--connect-timeout",
            "60",
            "--speed-limit",
            "1",
            "--speed-time",
            "60",
            "--max-time",
            "86400",
            "-H",
            "Accept-Encoding: identity",
            "--max-filesize",
            &file.size.to_string(),
            "--write-out",
            "%{http_code}",
            "--output",
        ])
        .arg(target)
        .arg(&file.url)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
        if let Some(ca) = &self.ca {
            cmd.arg("--cacert").arg(ca);
        }
        let mut child = cmd.spawn().map_err(|e| Stop::Failed(e.to_string()))?;
        let mut last = -1;
        let status = loop {
            if let Some(status) = child.try_wait().map_err(|e| Stop::Failed(e.to_string()))? {
                break status;
            }
            let size = std::fs::metadata(target)
                .map(|m| m.len() as i64)
                .unwrap_or(0);
            if self.cancel.load(Ordering::Relaxed) || size > file.size {
                let _ = child.kill();
                let _ = child.wait();
                if self.cancel.load(Ordering::Relaxed) {
                    return Err(Stop::Cancelled);
                }
                return Err(Stop::Failed(
                    l(
                        "Le téléchargement a été annulé.",
                        "The download was cancelled.",
                    )
                    .into(),
                ));
            }
            if size != last {
                report(size);
                last = size
            }
            std::thread::sleep(std::time::Duration::from_millis(100));
        };
        let out = child
            .wait_with_output()
            .map_err(|e| Stop::Failed(e.to_string()))?;
        let size = std::fs::metadata(target)
            .map(|m| m.len() as i64)
            .unwrap_or(0);
        if size != last && size <= file.size {
            report(size)
        }
        // A body past the expected size is cancelled, as the app's delegate does.
        if status.code() == Some(63) {
            return Err(Stop::Failed(
                l(
                    "Le téléchargement a été annulé.",
                    "The download was cancelled.",
                )
                .into(),
            ));
        }
        if !status.success() {
            let message = String::from_utf8_lossy(&out.stderr).trim().to_string();
            return Err(Stop::Failed(if message.is_empty() {
                format!("curl ({status})")
            } else {
                message
            }));
        }
        if String::from_utf8_lossy(&out.stdout).trim() != "200" {
            return Err(Stop::Failed(
                l("Réponse du serveur invalide.", "Bad server response.").into(),
            ));
        }
        Ok(())
    }
}
