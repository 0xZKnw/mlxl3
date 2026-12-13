//! Chat attachments, after `ChatAttachment.swift`: what a message carries (documents as text,
//! pictures for vision models), how a file becomes one (text in UTF-8 or UTF-16 with a BOM, a
//! PDF's text or, for a scanned PDF, text recognized on this Mac and its first pages as
//! pictures, PNG/JPEG/WebP pictures), the limits, and the prompt text documents add.

use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};

use serde_json::{Map, Value};
use unicode_normalization::UnicodeNormalization;
use unicode_segmentation::UnicodeSegmentation;

use crate::i18n::l;
use crate::svg::{last_path_component, path_extension};

pub const MAX_FILES: usize = 8;
pub const MAX_FILE_BYTES: usize = 20 * 1024 * 1024;
pub const MAX_TEXT_BYTES: usize = 256 * 1024;
pub const MAX_TOTAL_TEXT_BYTES: usize = 512 * 1024;
pub const MAX_TOTAL_IMAGE_BYTES: usize = 8 * 1024 * 1024;
/// Pages of a scanned PDF read by text recognition, and the longest side of their rendering
/// (also the picture sent to a vision model).
pub const MAX_SCANNED_PAGES: usize = 40;
pub const SCANNED_PAGE_LONG_SIDE: f64 = 2000.0;
const MAX_PASTED_BYTES: usize = 256 * 1024 * 1024;
const MAX_PIXELS: i64 = 64_000_000;

/// Plain-text formats some SDKs register no type for.
const TEXT_EXTENSIONS: [&str; 39] = [
    "txt", "md", "markdown", "csv", "tsv", "json", "jsonl", "xml", "yaml", "yml", "toml", "log",
    "ini", "cfg", "conf", "rs", "py", "swift", "js", "ts", "tsx", "jsx", "c", "h", "cpp", "hpp",
    "css", "html", "sh", "zsh", "sql", "go", "java", "kt", "rb", "tex", "ipynb", "bend", "vue",
];

/// The open panel's types (`contentTypes`, then the audio and, for a vision model, image ones).
pub fn content_types(images: bool) -> Vec<String> {
    let mut types: Vec<String> = [
        "com.adobe.pdf",
        "public.plain-text",
        "public.text",
        "public.source-code",
        "public.json",
        "public.xml",
        "public.comma-separated-values-text",
    ]
    .iter()
    .map(|s| s.to_string())
    .collect();
    let mut sorted = TEXT_EXTENSIONS.to_vec();
    sorted.sort_unstable();
    types.extend(
        sorted
            .iter()
            .filter_map(|e| crate::macos::type_identifier(e)),
    );
    types.extend(
        audio::EXTENSIONS
            .iter()
            .filter_map(|e| crate::macos::type_identifier(e)),
    );
    if images {
        types.extend(
            ["public.png", "public.jpeg", "org.webmproject.webp"]
                .iter()
                .map(|s| s.to_string()),
        )
    }
    types
}

// MARK: the attachment (`ChatImage`, `ChatAttachment`)

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ChatImage {
    pub mime_type: String,
    pub data: Vec<u8>,
}

impl ChatImage {
    pub fn data_url(&self) -> String {
        format!(
            "data:{};base64,{}",
            self.mime_type,
            crate::decision::base64(&self.data)
        )
    }
    pub fn within_limits(&self) -> bool {
        ["image/png", "image/jpeg", "image/webp"].contains(&self.mime_type.as_str())
            && !self.data.is_empty()
            && self.data.len() <= MAX_TOTAL_IMAGE_BYTES
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct ChatAttachment {
    pub id: String,
    pub file_name: String,
    pub text: String,
    pub file_bytes: i64,
    pub image: Option<ChatImage>,
}

/// Swift's `String ==`: canonical equivalence.
fn same(a: &str, b: &str) -> bool {
    a == b || a.nfc().eq(b.nfc())
}

impl ChatAttachment {
    pub fn new(
        file_name: impl Into<String>,
        text: impl Into<String>,
        file_bytes: i64,
        image: Option<ChatImage>,
    ) -> Self {
        ChatAttachment {
            id: crate::macos::uuid(),
            file_name: file_name.into(),
            text: text.into(),
            file_bytes,
            image,
        }
    }

    pub fn is_audio_transcript(&self) -> bool {
        self.image.is_none() && audio::supports(&self.file_name)
    }

    /// The message with its documents after it (pictures go to the model separately).
    pub fn prompt_content(message: &str, attachments: &[ChatAttachment]) -> String {
        let documents: Vec<&ChatAttachment> =
            attachments.iter().filter(|a| a.image.is_none()).collect();
        if documents.is_empty() {
            return message.to_string();
        }
        let content = documents
            .iter()
            .map(|a| {
                let label = if a.is_audio_transcript() {
                    "Audio transcript"
                } else {
                    "File"
                };
                format!(
                    "--- {label}: {} ---\n{}\n--- End of file ---",
                    reflecting(&a.file_name),
                    a.text
                )
            })
            .collect::<Vec<_>>()
            .join("\n\n");
        format!("{message}\n\nAttached documents (reference material):\n\n{content}")
    }

    /// `Codable`: `id`, `fileName`, `text`, `fileBytes`, then `image` when there is one, its
    /// data in base64 (as `JSONEncoder` writes `Data`).
    pub fn to_json(&self) -> Value {
        let mut o = Map::new();
        o.insert("id".into(), self.id.clone().into());
        o.insert("fileName".into(), self.file_name.clone().into());
        o.insert("text".into(), self.text.clone().into());
        o.insert("fileBytes".into(), self.file_bytes.into());
        if let Some(i) = &self.image {
            let mut image = Map::new();
            image.insert("mimeType".into(), i.mime_type.clone().into());
            image.insert("data".into(), crate::decision::base64(&i.data).into());
            o.insert("image".into(), Value::Object(image));
        }
        Value::Object(o)
    }

    pub fn from_json(v: &Value) -> Option<Self> {
        let id = crate::macos::parse_uuid(v.get("id")?.as_str()?)?;
        let file_bytes = v.get("fileBytes")?;
        let file_bytes = file_bytes.as_i64().or_else(|| {
            file_bytes
                .as_f64()
                .filter(|f| f.fract() == 0.0 && f.abs() < 9.2e18)
                .map(|f| f as i64)
        })?;
        let image = match v.get("image") {
            None | Some(Value::Null) => None,
            Some(i) => Some(ChatImage {
                mime_type: i.get("mimeType")?.as_str()?.to_string(),
                data: base64_decode(i.get("data")?.as_str()?)?,
            }),
        };
        Some(ChatAttachment {
            id,
            file_name: v.get("fileName")?.as_str()?.to_string(),
            text: v.get("text")?.as_str()?.to_string(),
            file_bytes,
            image,
        })
    }

    pub fn list_from_json(v: Option<&Value>) -> Vec<ChatAttachment> {
        v.and_then(Value::as_array)
            .map(|a| a.iter().filter_map(Self::from_json).collect())
            .unwrap_or_default()
    }
}

/// `Data(base64Encoded:)`: standard alphabet, padding required, no whitespace.
pub fn base64_decode(text: &str) -> Option<Vec<u8>> {
    let b = text.as_bytes();
    if !b.len().is_multiple_of(4) {
        return None;
    }
    let value = |c: u8| -> Option<u32> {
        Some(match c {
            b'A'..=b'Z' => c - b'A',
            b'a'..=b'z' => c - b'a' + 26,
            b'0'..=b'9' => c - b'0' + 52,
            b'+' => 62,
            b'/' => 63,
            _ => return None,
        } as u32)
    };
    let mut out = Vec::with_capacity(b.len() / 4 * 3);
    for (n, chunk) in b.chunks(4).enumerate() {
        let last = n + 1 == b.len() / 4;
        let pad = chunk.iter().rev().take_while(|c| **c == b'=').count();
        if pad > 2 || (pad > 0 && !last) {
            return None;
        }
        let mut v = 0u32;
        for (i, c) in chunk.iter().enumerate() {
            v <<= 6;
            if i >= 4 - pad {
                continue;
            }
            v |= value(*c)?;
        }
        let bytes = [(v >> 16) as u8, (v >> 8) as u8, v as u8];
        out.extend_from_slice(&bytes[..3 - pad]);
    }
    Some(out)
}

/// `String(reflecting:)`: quoted, with `\\ \' \" \0 \n \r \t` and other ASCII controls escaped,
/// and a scalar that would join the quote or an escape written as `\u{…}`.
pub fn reflecting(s: &str) -> String {
    fn joins(left: char, right: char) -> bool {
        format!("{left}{right}").graphemes(true).count() == 1
    }
    fn escaped(c: char, ascii: bool) -> Option<String> {
        Some(match c {
            '\\' => "\\\\".into(),
            '\'' => "\\'".into(),
            '"' => "\\\"".into(),
            ' '..='~' => return None,
            '\0' => "\\0".into(),
            '\n' => "\\n".into(),
            '\r' => "\\r".into(),
            '\t' => "\\t".into(),
            c if (c as u32) < 128 => format!("\\u{{{:02X}}}", c as u32),
            _ if !ascii => return None,
            c if (c as u32) <= 0xFFFF => format!("\\u{{{:04X}}}", c as u32),
            c => format!("\\u{{{:08X}}}", c as u32),
        })
    }
    // Each piece: the text written and, for a scalar written as itself, that scalar.
    let mut pieces: Vec<(String, Option<char>)> = vec![("\"".into(), None)];
    let mut want_break = true;
    for c in s.chars() {
        let last = pieces
            .last()
            .and_then(|p| p.0.chars().last())
            .unwrap_or('"');
        if let Some(e) = escaped(c, false) {
            pieces.push((e, None));
            want_break = true;
        } else if want_break && joins(last, c) {
            pieces.push((escaped(c, true).unwrap_or_else(|| c.to_string()), None));
            want_break = true;
        } else {
            pieces.push((c.to_string(), Some(c)));
            want_break = false;
        }
    }
    // The last scalars must not join the closing quote either.
    let mut suffix = String::from("\"");
    while let Some((_, Some(c))) = pieces.last() {
        let c = *c;
        if !joins(c, suffix.chars().next().unwrap()) {
            break;
        }
        pieces.pop();
        suffix = escaped(c, true).unwrap_or_else(|| c.to_string()) + &suffix;
    }
    pieces.into_iter().map(|p| p.0).collect::<String>() + &suffix
}

// MARK: errors (`AttachmentImportError`)

#[derive(Clone, Debug, PartialEq)]
pub enum ImportError {
    Unsupported,
    NotAFile,
    FileTooLarge,
    TextTooLarge,
    Empty,
    InvalidText,
    InvalidPdf,
    LockedPdf,
    TooManyFiles,
    TotalTooLarge,
    InvalidImage,
    UnsupportedImage,
    ImagesTooLarge,
    ImageResolution,
    InvalidAudio,
    AudioTooLarge,
    AudioTooLong,
    NoSpeech,
    SpeechLanguageUnavailable,
    SpeechAssetsUnavailable,
    /// A Foundation error, in its own words.
    Other(String),
    Cancelled,
}

impl ImportError {
    pub fn message(&self) -> String {
        use ImportError::*;
        match self {
            Unsupported => l("Format non pris en charge. Choisissez un PDF ou un fichier texte (TXT, Markdown, CSV, JSON, code…).",
                "Unsupported format. Choose a PDF or a text file (TXT, Markdown, CSV, JSON, source code…)."),
            NotAFile => l("Choisissez un fichier local, pas un dossier.", "Choose a local file, not a folder."),
            FileTooLarge => l("Le fichier dépasse 20 Mio.", "The file exceeds 20 MiB."),
            TextTooLarge => l("Le texte extrait dépasse 256 Kio. Divisez le document.", "Extracted text exceeds 256 KiB. Split the document."),
            Empty => l("Ce fichier ne contient pas de texte lisible, même après reconnaissance de texte.", "This file has no readable text, even after text recognition."),
            InvalidText => l("Encodage non pris en charge ou contenu binaire. Utilisez UTF-8 ou UTF-16 avec BOM.",
                "Unsupported encoding or binary content. Use UTF-8 or UTF-16 with a BOM."),
            InvalidPdf => l("Le PDF est illisible ou endommagé.", "The PDF is unreadable or damaged."),
            LockedPdf => l("Le PDF est protégé par un mot de passe. Déverrouillez-le avant de l’importer.", "The PDF is password protected. Unlock it before importing."),
            TooManyFiles => l("Vous pouvez joindre jusqu’à 8 fichiers par message.", "You can attach up to 8 files per message."),
            TotalTooLarge => l("Le texte des pièces jointes dépasse 512 Kio au total. Retirez un fichier ou divisez les documents.",
                "Attachment text exceeds 512 KiB in total. Remove a file or split the documents."),
            InvalidAudio => l("Fichier audio illisible. Choisissez un fichier M4A, WAV ou MP3.", "Unreadable audio file. Choose an M4A, WAV or MP3 file."),
            AudioTooLarge => l("Le fichier audio dépasse 64 Mio.", "The audio file exceeds 64 MiB."),
            AudioTooLong => l("Le fichier audio dépasse 5 minutes.", "The audio file is longer than 5 minutes."),
            NoSpeech => l("Aucune parole détectée dans ce fichier.", "No speech was detected in this file."),
            SpeechLanguageUnavailable => l("La transcription locale n’est pas disponible pour cette langue.", "On-device transcription is unavailable for this language."),
            SpeechAssetsUnavailable => l("Impossible de préparer la langue de transcription. Vérifiez la connexion et réessayez.",
                "Could not prepare the transcription language. Check your connection and try again."),
            InvalidImage => l("L’image est illisible ou endommagée.", "The image is unreadable or damaged."),
            UnsupportedImage => l("Choisissez une image PNG, JPEG ou WebP.", "Choose a PNG, JPEG or WebP image."),
            ImagesTooLarge => l("Les images jointes dépassent 8 Mio au total.", "Attached images exceed 8 MiB in total."),
            ImageResolution => l("L’image dépasse 64 millions de pixels.", "The image exceeds 64 million pixels."),
            Other(m) => return m.clone(),
            Cancelled => l("Opération annulée.", "Operation cancelled."),
        }.to_string()
    }
}

// MARK: the importer (`ChatAttachmentImporter`)

/// What a batch of files gave: the attachments so far and one line per file that failed.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Batch {
    pub attachments: Vec<ChatAttachment>,
    pub errors: Vec<String>,
}

/// The name `URL.lastPathComponent` gives for a path (decomposed as the file system keeps it).
pub fn file_name(path: &Path) -> String {
    last_path_component(&crate::macos::file_system_path(&path.to_string_lossy()))
}

/// `adding(_:to:)`: the same file twice is kept once; limits on count, text and pictures.
pub fn adding(
    attachment: ChatAttachment,
    existing: &[ChatAttachment],
) -> Result<Vec<ChatAttachment>, ImportError> {
    if existing.iter().any(|e| {
        same(&e.file_name, &attachment.file_name)
            && same(&e.text, &attachment.text)
            && e.image == attachment.image
    }) {
        return Ok(existing.to_vec());
    }
    if existing.len() >= MAX_FILES {
        return Err(ImportError::TooManyFiles);
    }
    let bytes = attachment.text.len();
    if bytes > MAX_TEXT_BYTES {
        return Err(ImportError::TextTooLarge);
    }
    let used: usize = existing.iter().map(|e| e.text.len()).sum();
    if bytes as i64 > MAX_TOTAL_TEXT_BYTES as i64 - used as i64 {
        return Err(ImportError::TotalTooLarge);
    }
    if let Some(image) = &attachment.image {
        let image_bytes: usize = existing
            .iter()
            .map(|e| e.image.as_ref().map_or(0, |i| i.data.len()))
            .sum();
        if image.data.len() as i64 > MAX_TOTAL_IMAGE_BYTES as i64 - image_bytes as i64 {
            return Err(ImportError::ImagesTooLarge);
        }
        if !image.within_limits() {
            return Err(ImportError::InvalidImage);
        }
    }
    let mut out = existing.to_vec();
    out.push(attachment);
    Ok(out)
}

/// `load(_:existing:allowImages:)` (the project library's import, lot 17): text files, PDFs and (for a vision model) pictures; audio
/// goes through `load_chat_files`.
#[allow(dead_code)]
pub fn load(
    paths: &[std::path::PathBuf],
    existing: &[ChatAttachment],
    allow_images: bool,
    cancel: &AtomicBool,
) -> Batch {
    let mut attachments = existing.to_vec();
    let mut errors = Vec::new();
    for path in paths {
        if cancel.load(Ordering::Relaxed) {
            break;
        }
        match read_file(path, allow_images, 0, cancel)
            .and_then(|parts| adding(parts.into_iter().next().unwrap(), &attachments))
        {
            Ok(a) => attachments = a,
            Err(ImportError::Cancelled) => break,
            Err(e) => errors.push(format!("{}: {}", file_name(path), e.message())),
        }
    }
    Batch {
        attachments,
        errors,
    }
}

/// `loadChatFiles`: audio is transcribed on this Mac (`transcribe`), a scanned PDF also brings
/// its first pages as pictures in the slots left after its text.
pub fn load_chat_files(
    paths: &[std::path::PathBuf],
    existing: &[ChatAttachment],
    allow_images: bool,
    cancel: &AtomicBool,
    transcribe: &dyn Fn(&Path) -> Result<ChatAttachment, ImportError>,
) -> Batch {
    let mut attachments = existing.to_vec();
    let mut errors = Vec::new();
    for path in paths {
        if cancel.load(Ordering::Relaxed) {
            break;
        }
        let result = if audio::supports(&path.to_string_lossy()) {
            if attachments.len() >= MAX_FILES {
                Err(ImportError::TooManyFiles)
            } else {
                transcribe(path).and_then(|a| adding(a, &attachments))
            }
        } else {
            let slots = if allow_images {
                MAX_FILES.saturating_sub(attachments.len() + 1)
            } else {
                0
            };
            read_file(path, allow_images, slots, cancel).and_then(|parts| {
                let mut parts = parts.into_iter();
                let mut a = adding(parts.next().unwrap(), &attachments)?;
                for page in parts {
                    match adding(page.clone(), &a) {
                        Ok(next) => a = next,
                        Err(e) => {
                            errors.push(format!("{}: {}", page.file_name, e.message()));
                            break;
                        }
                    }
                }
                Ok(a)
            })
        };
        match result {
            Ok(a) => attachments = a,
            Err(ImportError::Cancelled) => break,
            Err(e) => errors.push(format!("{}: {}", file_name(path), e.message())),
        }
    }
    Batch {
        attachments,
        errors,
    }
}

fn check(cancel: &AtomicBool) -> Result<(), ImportError> {
    if cancel.load(Ordering::Relaxed) {
        Err(ImportError::Cancelled)
    } else {
        Ok(())
    }
}

/// `readFile(_:allowImages:pageImages:)`: the file's attachment first, then up to
/// `page_images` page pictures of a scanned PDF.
pub fn read_file(
    path: &Path,
    allow_images: bool,
    page_images: usize,
    cancel: &AtomicBool,
) -> Result<Vec<ChatAttachment>, ImportError> {
    let (regular, size) = mac::resource_values(path).map_err(ImportError::Other)?;
    if !regular {
        return Err(ImportError::NotAFile);
    }
    if size.unwrap_or(0) > MAX_FILE_BYTES as i64 {
        return Err(ImportError::FileTooLarge);
    }
    let name = file_name(path);
    let ext = path_extension(&name).to_lowercase();
    let conforms = |id: &str| !ext.is_empty() && crate::macos::conforms(&ext, id);
    let is_image = conforms("public.image");
    let supported = ext == "pdf"
        || ext.is_empty()
        || TEXT_EXTENSIONS.contains(&ext.as_str())
        || conforms("public.text")
        || conforms("public.source-code")
        || (allow_images && is_image);
    if !supported {
        return Err(ImportError::Unsupported);
    }

    // Bound the read as well as the size checked above: a file can grow while importing.
    let data = mac::read_bounded(path, MAX_FILE_BYTES, cancel)?;
    if is_image {
        return Ok(vec![read_image(&data, &name)?]);
    }

    let mut pictures = Vec::new();
    let text = if ext == "pdf" {
        let pdf = mac::Pdf::open(&data).ok_or(ImportError::InvalidPdf)?;
        if pdf.is_locked() {
            return Err(ImportError::LockedPdf);
        }
        let mut pages: Vec<String> = Vec::new();
        let mut bytes = 0usize;
        for index in 0..pdf.page_count() {
            check(cancel)?;
            let Some(page) = pdf.page_text(index) else {
                continue;
            };
            if page.trim_matches(char::is_whitespace).is_empty() {
                continue;
            }
            let section = format!("[Page {}]\n{page}", index + 1);
            bytes += section.len() + if pages.is_empty() { 0 } else { 2 };
            if bytes > MAX_TEXT_BYTES {
                return Err(ImportError::TextTooLarge);
            }
            pages.push(section);
        }
        if pages.is_empty() {
            let (text, found) = read_scanned_pdf(&pdf, &name, page_images, cancel)?;
            pictures = found;
            text
        } else {
            pages.join("\n\n")
        }
    } else {
        decode_text(&data)?
    };
    if text.trim_matches(char::is_whitespace).is_empty() {
        return Err(ImportError::Empty);
    }
    if text.len() > MAX_TEXT_BYTES {
        return Err(ImportError::TextTooLarge);
    }
    let mut out = vec![ChatAttachment::new(name, text, data.len() as i64, None)];
    out.extend(pictures);
    Ok(out)
}

/// `readScannedPDF`: the text of a PDF without embedded text, recognized page by page, and the
/// first `page_images` pages as JPEG pictures; empty when nothing is found.
fn read_scanned_pdf(
    pdf: &mac::Pdf,
    file_name: &str,
    page_images: usize,
    cancel: &AtomicBool,
) -> Result<(String, Vec<ChatAttachment>), ImportError> {
    let mut sections = Vec::new();
    let mut pictures = Vec::new();
    let mut bytes = 0usize;
    let pages = pdf.page_count();
    let count = pages.min(MAX_SCANNED_PAGES);
    for index in 0..count {
        check(cancel)?;
        let Some(image) = pdf.render_page(index, SCANNED_PAGE_LONG_SIDE) else {
            continue;
        };
        let recognized = mac::recognize_text(&image).map_err(ImportError::Other)?;
        let recognized = recognized.trim_matches(char::is_whitespace);
        if !recognized.is_empty() {
            let section = format!("[Page {}]\n{recognized}", index + 1);
            bytes += section.len() + 2;
            if bytes > MAX_TEXT_BYTES {
                return Err(ImportError::TextTooLarge);
            }
            sections.push(section);
        }
        if pictures.len() < page_images
            && let Some(jpeg) = mac::jpeg_data(&image)
        {
            pictures.push(read_image(
                &jpeg,
                &format!(
                    "{} · page {}.jpg",
                    ns_deleting_path_extension(file_name),
                    index + 1
                ),
            )?);
        }
    }
    if sections.is_empty() && pictures.is_empty() {
        return Ok((String::new(), Vec::new()));
    }
    let mut notes =
        vec!["[Scanned PDF: text recognized on this Mac, it may contain errors.]".to_string()];
    if !pictures.is_empty() {
        notes.push(format!(
            "[Pages 1–{} are also attached as pictures.]",
            pictures.len()
        ))
    }
    if pages > count {
        notes.push(format!(
            "[Pages {}–{pages} were not read: limit of {MAX_SCANNED_PAGES} pages.]",
            count + 1
        ))
    }
    if sections.is_empty() {
        notes.push("[No text was recognized.]".into())
    }
    notes.extend(sections);
    Ok((notes.join("\n\n"), pictures))
}

/// `NSString.deletingPathExtension` for a file name: the text before its last dot, unless the
/// dot starts the name or the name ends with it.
fn ns_deleting_path_extension(name: &str) -> String {
    let trimmed = name.trim_end_matches('/');
    match trimmed.rfind('.') {
        Some(i)
            if i > 0
                && i + 1 < trimmed.len()
                && !trimmed[i + 1..].contains('/')
                && !trimmed[..i].ends_with('/') =>
        {
            trimmed[..i].to_string()
        }
        _ => trimmed.to_string(),
    }
}

/// `decodeText`: UTF-16 with its BOM, otherwise UTF-8 (a BOM dropped); lossy decodes and
/// control characters other than tab, line feed and carriage return are refused.
pub fn decode_text(data: &[u8]) -> Result<String, ImportError> {
    let text = if let Some(payload) = data.strip_prefix(&[0xFF, 0xFE]) {
        utf16(payload, u16::from_le_bytes)
    } else if let Some(payload) = data.strip_prefix(&[0xFE, 0xFF]) {
        utf16(payload, u16::from_be_bytes)
    } else {
        let payload = data.strip_prefix(&[0xEF, 0xBB, 0xBF]).unwrap_or(data);
        // `String(data:encoding: .utf8)` drops one more leading BOM, so the text no longer
        // encodes back to the same bytes.
        std::str::from_utf8(payload)
            .ok()
            .filter(|t| !t.starts_with('\u{FEFF}'))
            .map(str::to_string)
    };
    let text = text.ok_or(ImportError::InvalidText)?;
    if text
        .chars()
        .any(|c| ((c as u32) < 32 && !matches!(c, '\t' | '\n' | '\r')) || c as u32 == 127)
    {
        return Err(ImportError::InvalidText);
    }
    Ok(text)
}

fn utf16(payload: &[u8], unit: fn([u8; 2]) -> u16) -> Option<String> {
    if !payload.len().is_multiple_of(2) {
        return None;
    }
    let units: Vec<u16> = payload.chunks(2).map(|c| unit([c[0], c[1]])).collect();
    String::from_utf16(&units).ok()
}

/// `readImage`: a complete PNG, JPEG or WebP picture of at most 64 million pixels.
pub fn read_image(data: &[u8], file_name: &str) -> Result<ChatAttachment, ImportError> {
    if data.len() > MAX_TOTAL_IMAGE_BYTES {
        return Err(ImportError::ImagesTooLarge);
    }
    let info = mac::image_info(data).ok_or(ImportError::InvalidImage)?;
    if !info.complete {
        return Err(ImportError::InvalidImage);
    }
    let mime = match info.kind.as_str() {
        "public.png" => "image/png",
        "public.jpeg" => "image/jpeg",
        "org.webmproject.webp" => "image/webp",
        _ => return Err(ImportError::UnsupportedImage),
    };
    let (w, h) = info.size;
    if w <= 0 || h <= 0 {
        return Err(ImportError::InvalidImage);
    }
    if w.checked_mul(h).is_none_or(|p| p > MAX_PIXELS) {
        return Err(ImportError::ImageResolution);
    }
    if !info.decodes {
        return Err(ImportError::InvalidImage);
    }
    Ok(ChatAttachment::new(
        file_name,
        "",
        data.len() as i64,
        Some(ChatImage {
            mime_type: mime.into(),
            data: data.to_vec(),
        }),
    ))
}

/// `readPastedImage`: a TIFF from the pasteboard becomes a PNG; other pictures are read as is.
pub fn read_pasted_image(data: &[u8]) -> Result<ChatAttachment, ImportError> {
    if data.len() > MAX_PASTED_BYTES {
        return Err(ImportError::ImagesTooLarge);
    }
    let info = mac::image_info(data).ok_or(ImportError::InvalidImage)?;
    if info.kind != "public.tiff" {
        return read_image(data, "Image");
    }
    let (w, h) = info.size;
    if w <= 0 || h <= 0 || w.checked_mul(h).is_none_or(|p| p > MAX_PIXELS) {
        return Err(ImportError::ImageResolution);
    }
    if !info.complete {
        return Err(ImportError::InvalidImage);
    }
    let png = mac::png_from(data).ok_or(ImportError::InvalidImage)?;
    read_image(&png, "Image.png")
}

// MARK: audio files (`AudioFileTranscription`, the parts that do not listen)

pub mod audio {
    use super::{ChatAttachment, ImportError, MAX_TEXT_BYTES};
    use std::path::Path;

    pub const MAX_FILE_BYTES: i64 = 64 * 1024 * 1024;
    pub const MAX_DURATION: f64 = 300.0;
    pub const EXTENSIONS: [&str; 3] = ["m4a", "wav", "mp3"];

    /// `URL(fileURLWithPath:).pathExtension` in `m4a`, `wav`, `mp3`, case aside (a stored
    /// name may hold NULs: `URL` drops them when they all end the name, else escapes them all).
    pub fn supports(path: &str) -> bool {
        let trimmed = path.trim_end_matches('\0');
        let path = if trimmed.contains('\0') {
            path.replace('\0', "%00")
        } else {
            trimmed.to_string()
        };
        let name = super::last_path_component(&path);
        EXTENSIONS.contains(&super::path_extension(&name).to_lowercase().as_str())
    }

    /// `read(_:locale:recognize:)`: a regular audio file of at most 64 MiB and 5 minutes, then
    /// its transcript (`recognize`), which must say something and fit 256 KiB.
    pub fn read(
        path: &Path,
        recognize: &dyn Fn(&Path) -> Result<String, ImportError>,
    ) -> Result<ChatAttachment, ImportError> {
        if !supports(&path.to_string_lossy()) {
            return Err(ImportError::Unsupported);
        }
        let (regular, size) = super::mac::resource_values(path).map_err(ImportError::Other)?;
        let (true, Some(size)) = (regular, size) else {
            return Err(ImportError::NotAFile);
        };
        if size > MAX_FILE_BYTES {
            return Err(ImportError::AudioTooLarge);
        }
        let (frames, rate, channels) =
            super::mac::audio_file(path).ok_or(ImportError::InvalidAudio)?;
        if frames <= 0 || !rate.is_finite() || rate <= 0.0 || !(1..=8).contains(&channels) {
            return Err(ImportError::InvalidAudio);
        }
        if frames as f64 / rate > MAX_DURATION {
            return Err(ImportError::AudioTooLong);
        }
        let text = recognize(path)?;
        let text = text.trim_matches(char::is_whitespace);
        if text.is_empty() {
            return Err(ImportError::NoSpeech);
        }
        if text.len() > MAX_TEXT_BYTES {
            return Err(ImportError::TextTooLarge);
        }
        Ok(ChatAttachment::new(
            super::file_name(path),
            text,
            size,
            None,
        ))
    }

    /// `transcript(from:)`: each final result on its own line, `[mm:ss] ` before it when its
    /// start is within the file, at most 256 KiB in all.
    pub fn transcript(results: &[(f64, String)]) -> Result<String, ImportError> {
        let mut lines: Vec<String> = Vec::new();
        let mut bytes = 0usize;
        for (seconds, text) in results {
            let text = text.trim_matches(char::is_whitespace);
            if text.is_empty() {
                continue;
            }
            let line = if seconds.is_finite() && (0.0..=MAX_DURATION).contains(seconds) {
                let elapsed = *seconds as i64;
                format!("[{:02}:{:02}] {text}", elapsed / 60, elapsed % 60)
            } else {
                text.to_string()
            };
            bytes += line.len() + if lines.is_empty() { 0 } else { 1 };
            if bytes > MAX_TEXT_BYTES {
                return Err(ImportError::TextTooLarge);
            }
            lines.push(line);
        }
        Ok(lines.join("\n"))
    }
}

// MARK: the system frameworks (PDFKit, Vision, ImageIO, AVFoundation)

mod mac {
    use std::ffi::c_void;
    use std::path::Path;
    use std::sync::atomic::AtomicBool;

    use objc2::rc::Retained;
    use objc2::runtime::AnyObject;
    use objc2::{class, msg_send};

    use super::ImportError;
    use crate::macos::{ns_string, rust_string, rust_string_exact};

    #[link(name = "PDFKit", kind = "framework")]
    unsafe extern "C" {}
    #[link(name = "Vision", kind = "framework")]
    unsafe extern "C" {}
    // The same functions are declared elsewhere with other pointer types: one ABI.
    #[allow(clashing_extern_declarations)]
    #[link(name = "ImageIO", kind = "framework")]
    unsafe extern "C" {
        fn CGImageSourceCreateWithData(data: *const c_void, options: *const c_void) -> *mut c_void;
        fn CGImageSourceGetType(source: *mut c_void) -> *mut AnyObject;
        fn CGImageSourceGetCount(source: *mut c_void) -> usize;
        fn CGImageSourceGetStatus(source: *mut c_void) -> i32;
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
        static kCGImagePropertyPixelWidth: *const AnyObject;
        static kCGImagePropertyPixelHeight: *const AnyObject;
        static kCGImageDestinationLossyCompressionQuality: *const AnyObject;
    }
    #[allow(clashing_extern_declarations)]
    #[link(name = "CoreGraphics", kind = "framework")]
    unsafe extern "C" {
        fn CFRelease(object: *const c_void);
        fn CGColorSpaceCreateWithName(name: *const AnyObject) -> *mut c_void;
        fn CGBitmapContextCreate(
            data: *mut c_void,
            width: usize,
            height: usize,
            bits: usize,
            row: usize,
            space: *mut c_void,
            info: u32,
        ) -> *mut c_void;
        fn CGBitmapContextCreateImage(context: *mut c_void) -> *mut c_void;
        fn CGColorCreateSRGB(r: f64, g: f64, b: f64, a: f64) -> *mut c_void;
        fn CGContextSetFillColorWithColor(context: *mut c_void, color: *mut c_void);
        fn CGContextFillRect(context: *mut c_void, rect: Rect);
        fn CGContextScaleCTM(context: *mut c_void, sx: f64, sy: f64);
        static kCGColorSpaceSRGB: *const AnyObject;
    }

    #[repr(C)]
    #[derive(Clone, Copy, Debug, Default)]
    pub struct Rect {
        x: f64,
        y: f64,
        w: f64,
        h: f64,
    }
    unsafe impl objc2::encode::Encode for Rect {
        const ENCODING: objc2::encode::Encoding = objc2::encode::Encoding::Struct(
            "CGRect",
            &[
                objc2::encode::Encoding::Struct("CGPoint", &[f64::ENCODING, f64::ENCODING]),
                objc2::encode::Encoding::Struct("CGSize", &[f64::ENCODING, f64::ENCODING]),
            ],
        );
    }

    #[repr(C)]
    struct Context([u8; 0]);
    unsafe impl objc2::encode::RefEncode for Context {
        const ENCODING_REF: objc2::encode::Encoding =
            objc2::encode::Encoding::Pointer(&objc2::encode::Encoding::Struct("CGContext", &[]));
    }
    #[repr(C)]
    struct Image([u8; 0]);
    unsafe impl objc2::encode::RefEncode for Image {
        const ENCODING_REF: objc2::encode::Encoding =
            objc2::encode::Encoding::Pointer(&objc2::encode::Encoding::Struct("CGImage", &[]));
    }

    /// An owned Core Foundation object.
    pub struct Cf(*mut c_void);
    impl Drop for Cf {
        fn drop(&mut self) {
            if !self.0.is_null() {
                unsafe { CFRelease(self.0) }
            }
        }
    }

    fn nsdata(bytes: &[u8]) -> Retained<AnyObject> {
        // SAFETY: NSData copies the bytes.
        unsafe {
            msg_send![class!(NSData), dataWithBytes: bytes.as_ptr().cast::<c_void>(), length: bytes.len()]
        }
    }
    fn data_bytes(data: *mut AnyObject) -> Option<Vec<u8>> {
        if data.is_null() {
            return None;
        }
        // SAFETY: an NSData; `bytes` holds `length` bytes while it lives.
        unsafe {
            let len: usize = msg_send![data, length];
            let ptr: *const c_void = msg_send![data, bytes];
            Some(if len == 0 || ptr.is_null() {
                Vec::new()
            } else {
                std::slice::from_raw_parts(ptr.cast::<u8>(), len).to_vec()
            })
        }
    }
    fn file_url(path: &Path) -> Retained<AnyObject> {
        // SAFETY: an NSURL from a path.
        unsafe { msg_send![class!(NSURL), fileURLWithPath: &*ns_string(&path.to_string_lossy())] }
    }
    fn error_text(error: *mut AnyObject) -> String {
        if error.is_null() {
            return String::new();
        }
        // SAFETY: an NSError.
        rust_string(unsafe { msg_send![error, localizedDescription] }).unwrap_or_default()
    }
    fn dict(pairs: &[(*const AnyObject, *mut AnyObject)]) -> Retained<AnyObject> {
        // SAFETY: a new mutable dictionary.
        unsafe {
            let d: Retained<AnyObject> = msg_send![class!(NSMutableDictionary), new];
            for (k, v) in pairs {
                let _: () = msg_send![&*d, setObject: *v, forKey: *k];
            }
            d
        }
    }
    fn ptr(o: &AnyObject) -> *const c_void {
        (o as *const AnyObject).cast()
    }

    /// `resourceValues(forKeys: [.isRegularFileKey, .fileSizeKey])`.
    pub fn resource_values(path: &Path) -> Result<(bool, Option<i64>), String> {
        let url = file_url(path);
        // SAFETY: the keys are Foundation's constants; the dictionary is autoreleased.
        unsafe {
            let regular_key = ns_string("NSURLIsRegularFileKey");
            let size_key = ns_string("NSURLFileSizeKey");
            let keys: Retained<AnyObject> = msg_send![class!(NSArray), arrayWithObjects: [&*regular_key as *const AnyObject, &*size_key].as_ptr(), count: 2usize];
            let mut error: *mut AnyObject = std::ptr::null_mut();
            let values: *mut AnyObject =
                msg_send![&*url, resourceValuesForKeys: &*keys, error: &mut error];
            if values.is_null() {
                return Err(error_text(error));
            }
            let regular: *mut AnyObject = msg_send![values, objectForKey: &*regular_key];
            let size: *mut AnyObject = msg_send![values, objectForKey: &*size_key];
            let regular = !regular.is_null() && {
                let b: bool = msg_send![regular, boolValue];
                b
            };
            let size = (!size.is_null()).then(|| {
                let n: i64 = msg_send![size, longLongValue];
                n
            });
            Ok((regular, size))
        }
    }

    /// `FileHandle(forReadingFrom:)` read in 64 KiB chunks, refused past `max` bytes.
    pub fn read_bounded(
        path: &Path,
        max: usize,
        cancel: &AtomicBool,
    ) -> Result<Vec<u8>, ImportError> {
        use std::io::Read;
        let mut file =
            std::fs::File::open(path).map_err(|_| ImportError::Other(open_error(path)))?;
        let mut data = Vec::new();
        let mut chunk = vec![0u8; 64 * 1024];
        loop {
            let want = (64 * 1024).min(max + 1 - data.len());
            let n = file
                .read(&mut chunk[..want])
                .map_err(|e| ImportError::Other(e.to_string()))?;
            if n == 0 {
                break;
            }
            super::check(cancel)?;
            data.extend_from_slice(&chunk[..n]);
            if data.len() > max {
                return Err(ImportError::FileTooLarge);
            }
        }
        Ok(data)
    }

    /// Foundation's words for a file it cannot open.
    fn open_error(path: &Path) -> String {
        // SAFETY: an NSFileHandle attempt; only its error is read.
        unsafe {
            let mut error: *mut AnyObject = std::ptr::null_mut();
            let handle: *mut AnyObject = msg_send![class!(NSFileHandle), fileHandleForReadingFromURL: &*file_url(path), error: &mut error];
            if !handle.is_null() {
                let _: () = msg_send![handle, closeFile];
            }
            error_text(error)
        }
    }

    /// A `PDFDocument`.
    pub struct Pdf(Retained<AnyObject>);

    impl Pdf {
        pub fn open(data: &[u8]) -> Option<Pdf> {
            // SAFETY: PDFKit copies what it needs from the data.
            let doc: Option<Retained<AnyObject>> = unsafe {
                msg_send![msg_send![class!(PDFDocument), alloc], initWithData: &*nsdata(data)]
            };
            doc.map(Pdf)
        }
        pub fn is_locked(&self) -> bool {
            unsafe { msg_send![&*self.0, isLocked] }
        }
        pub fn page_count(&self) -> usize {
            unsafe { msg_send![&*self.0, pageCount] }
        }
        fn page(&self, index: usize) -> *mut AnyObject {
            unsafe { msg_send![&*self.0, pageAtIndex: index] }
        }
        /// `page(at:)?.string`.
        pub fn page_text(&self, index: usize) -> Option<String> {
            let page = self.page(index);
            if page.is_null() {
                return None;
            }
            rust_string_exact(unsafe { msg_send![page, string] })
        }
        /// `renderPage(_:longSide:)`: the page on white, its longest side `long_side` pixels.
        pub fn render_page(&self, index: usize, long_side: f64) -> Option<Cf> {
            let page = self.page(index);
            if page.is_null() {
                return None;
            }
            // SAFETY: Core Graphics objects created and released here; PDFKit draws into the context.
            unsafe {
                let bounds: Rect = msg_send![page, boundsForBox: 0isize];
                let rotation: isize = msg_send![page, rotation];
                let (w, h) = if rotation % 180 == 0 {
                    (bounds.w, bounds.h)
                } else {
                    (bounds.h, bounds.w)
                };
                if !(w > 0.0 && h > 0.0) {
                    return None;
                }
                let space = Cf(CGColorSpaceCreateWithName(kCGColorSpaceSRGB));
                if space.0.is_null() {
                    return None;
                }
                let scale = long_side / w.max(h);
                let width = ((w * scale).round() as i64).max(1) as usize;
                let height = ((h * scale).round() as i64).max(1) as usize;
                // kCGImageAlphaNoneSkipLast
                let context = Cf(CGBitmapContextCreate(
                    std::ptr::null_mut(),
                    width,
                    height,
                    8,
                    0,
                    space.0,
                    5,
                ));
                if context.0.is_null() {
                    return None;
                }
                let white = Cf(CGColorCreateSRGB(1.0, 1.0, 1.0, 1.0));
                CGContextSetFillColorWithColor(context.0, white.0);
                CGContextFillRect(
                    context.0,
                    Rect {
                        x: 0.0,
                        y: 0.0,
                        w: width as f64,
                        h: height as f64,
                    },
                );
                CGContextScaleCTM(context.0, scale, scale);
                let _: () =
                    msg_send![page, drawWithBox: 0isize, toContext: context.0.cast::<Context>()];
                let image = Cf(CGBitmapContextCreateImage(context.0));
                (!image.0.is_null()).then_some(image)
            }
        }
    }

    /// `recognizeText`: Vision's accurate recognition with language correction and detection,
    /// one line per observation.
    pub fn recognize_text(image: &Cf) -> Result<String, String> {
        // SAFETY: a Vision request and handler on a CGImage; results read while they live.
        unsafe {
            let request: Retained<AnyObject> =
                msg_send![msg_send![class!(VNRecognizeTextRequest), alloc], init];
            let _: () = msg_send![&*request, setRecognitionLevel: 0isize];
            let _: () = msg_send![&*request, setUsesLanguageCorrection: true];
            let _: () = msg_send![&*request, setAutomaticallyDetectsLanguage: true];
            let options: Retained<AnyObject> = msg_send![class!(NSDictionary), dictionary];
            let handler: Retained<AnyObject> = msg_send![msg_send![class!(VNImageRequestHandler), alloc], initWithCGImage: image.0.cast::<Image>(), options: &*options];
            let requests: Retained<AnyObject> =
                msg_send![class!(NSArray), arrayWithObject: &*request];
            let mut error: *mut AnyObject = std::ptr::null_mut();
            let ok: bool = msg_send![&*handler, performRequests: &*requests, error: &mut error];
            if !ok {
                return Err(error_text(error));
            }
            let results: *mut AnyObject = msg_send![&*request, results];
            if results.is_null() {
                return Ok(String::new());
            }
            let count: usize = msg_send![results, count];
            let mut lines = Vec::new();
            for i in 0..count {
                let observation: *mut AnyObject = msg_send![results, objectAtIndex: i];
                let candidates: *mut AnyObject = msg_send![observation, topCandidates: 1usize];
                if candidates.is_null() {
                    continue;
                }
                let first: *mut AnyObject = msg_send![candidates, firstObject];
                if first.is_null() {
                    continue;
                }
                if let Some(s) = rust_string_exact(msg_send![first, string]) {
                    lines.push(s)
                }
            }
            Ok(lines.join("\n"))
        }
    }

    /// `jpegData`: quality 0.8.
    pub fn jpeg_data(image: &Cf) -> Option<Vec<u8>> {
        // SAFETY: a destination released here, writing into an NSMutableData.
        unsafe {
            let out: Retained<AnyObject> = msg_send![class!(NSMutableData), new];
            let dest = Cf(CGImageDestinationCreateWithData(
                ptr(&out).cast_mut(),
                &*ns_string("public.jpeg"),
                1,
                std::ptr::null(),
            ));
            if dest.0.is_null() {
                return None;
            }
            let quality: *mut AnyObject = msg_send![class!(NSNumber), numberWithDouble: 0.8f64];
            let props = dict(&[(kCGImageDestinationLossyCompressionQuality, quality)]);
            CGImageDestinationAddImage(dest.0, image.0, ptr(&props));
            if !CGImageDestinationFinalize(dest.0) {
                return None;
            }
            data_bytes(Retained::as_ptr(&out).cast_mut())
        }
    }

    /// What `readImage` checks: the type, a complete source with a picture, its size, and
    /// whether the picture decodes.
    pub struct Info {
        pub kind: String,
        pub complete: bool,
        pub size: (i64, i64),
        pub decodes: bool,
    }

    pub fn image_info(data: &[u8]) -> Option<Info> {
        // SAFETY: an image source over a copy of the data, released here.
        unsafe {
            let options = dict(&[(kCGImageSourceShouldCache, crate::macos::number_bool(false))]);
            let source = Cf(CGImageSourceCreateWithData(
                ptr(&nsdata(data)),
                ptr(&options),
            ));
            if source.0.is_null() {
                return None;
            }
            let kind = rust_string(CGImageSourceGetType(source.0))?;
            let complete =
                CGImageSourceGetCount(source.0) > 0 && CGImageSourceGetStatus(source.0) == 0;
            let props = CGImageSourceCopyPropertiesAtIndex(source.0, 0, ptr(&options));
            let number = |key: *const AnyObject| -> i64 {
                if props.is_null() {
                    return 0;
                }
                let n: *mut AnyObject = msg_send![props, objectForKey: key];
                if n.is_null() {
                    return 0;
                }
                let is_number: bool = msg_send![n, isKindOfClass: class!(NSNumber)];
                if !is_number {
                    return 0;
                }
                let v: isize = msg_send![n, integerValue];
                v as i64
            };
            let size = (
                number(kCGImagePropertyPixelWidth),
                number(kCGImagePropertyPixelHeight),
            );
            if !props.is_null() {
                CFRelease(props.cast())
            }
            let decodes = complete
                && size.0 > 0
                && size.1 > 0
                && size
                    .0
                    .checked_mul(size.1)
                    .is_some_and(|p| p <= super::MAX_PIXELS)
                && {
                    let image = Cf(CGImageSourceCreateImageAtIndex(source.0, 0, ptr(&options)));
                    !image.0.is_null()
                };
            Some(Info {
                kind,
                complete,
                size,
                decodes,
            })
        }
    }

    /// A pasted TIFF as PNG.
    pub fn png_from(data: &[u8]) -> Option<Vec<u8>> {
        // SAFETY: a source and destination released here.
        unsafe {
            let options = dict(&[(kCGImageSourceShouldCache, crate::macos::number_bool(false))]);
            let source = Cf(CGImageSourceCreateWithData(
                ptr(&nsdata(data)),
                ptr(&options),
            ));
            if source.0.is_null() {
                return None;
            }
            let image = Cf(CGImageSourceCreateImageAtIndex(source.0, 0, ptr(&options)));
            if image.0.is_null() {
                return None;
            }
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
            CGImageDestinationAddImage(dest.0, image.0, std::ptr::null());
            if !CGImageDestinationFinalize(dest.0) {
                return None;
            }
            data_bytes(Retained::as_ptr(&out).cast_mut())
        }
    }

    /// `AVAudioFile(forReading:)`: its length in frames, sample rate and channel count.
    pub fn audio_file(path: &Path) -> Option<(i64, f64, u32)> {
        // SAFETY: an AVAudioFile opened for reading and its processing format.
        unsafe {
            let mut error: *mut AnyObject = std::ptr::null_mut();
            let file: Option<Retained<AnyObject>> = msg_send![msg_send![class!(AVAudioFile), alloc], initForReading: &*file_url(path), error: &mut error];
            let file = file?;
            let length: i64 = msg_send![&*file, length];
            let format: *mut AnyObject = msg_send![&*file, processingFormat];
            if format.is_null() {
                return None;
            }
            let rate: f64 = msg_send![format, sampleRate];
            let channels: u32 = msg_send![format, channelCount];
            Some((length, rate, channels))
        }
    }
}

#[cfg(test)]
#[path = "attachment_tests.rs"]
pub(crate) mod tests;
