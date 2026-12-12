//! The importer against the app's own (`MLXL3_ATTACH_ORACLE`), and its rules on their own.

use std::path::{Path, PathBuf};
use std::sync::atomic::AtomicBool;

use super::*;

fn att(o: &serde_json::Value) -> ChatAttachment {
    let text = |k: &str| {
        String::from_utf8_lossy(&base64_decode(o[k].as_str().unwrap()).unwrap()).into_owned()
    };
    let image = o.get("image").map(|i| ChatImage {
        mime_type: i["mime"].as_str().unwrap().into(),
        data: vec![
            i.get("fill").and_then(|f| f.as_u64()).unwrap_or(1) as u8;
            i["bytes"].as_u64().unwrap() as usize
        ],
    });
    ChatAttachment::new(
        text("fileName"),
        text("text"),
        o["fileBytes"].as_i64().unwrap_or(0),
        image,
    )
}

fn json(a: &ChatAttachment) -> serde_json::Value {
    let mut o =
        serde_json::json!({"fileName": a.file_name, "text": a.text, "fileBytes": a.file_bytes});
    if let Some(i) = &a.image {
        o["image"] = serde_json::json!({"mime": i.mime_type, "sha256": crate::macos::sha256_hex(&i.data), "bytes": i.data.len()});
    }
    o
}

fn lines(path: PathBuf) -> Vec<serde_json::Value> {
    std::fs::read_to_string(&path)
        .unwrap_or_else(|e| panic!("{}: {e}", path.display()))
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect()
}

/// The app's importer compiled from its sources: `MLXL3_ATTACH_ORACLE=<folder>` holding the
/// fixture folders `files` and `edge`, and `data/` with the cases and Swift's answers.
#[test]
#[ignore]
fn swift_oracle() {
    let Some(root) = std::env::var_os("MLXL3_ATTACH_ORACLE").map(PathBuf::from) else {
        return;
    };
    let data = root.join("data");
    let mut differences = Vec::new();
    let mut counted = 0;
    let never = AtomicBool::new(false);
    for lang in ["fr", "en"] {
        crate::i18n::set_french(lang == "fr");
        for folder in ["files", "edge"] {
            for (allow, pages) in [(false, 0), (true, 0), (true, 3)] {
                let suffix = if lang == "en" { ".en" } else { "" };
                let swift = data.join(format!(
                    "swift-read-{folder}-{}-{pages}{suffix}.jsonl",
                    allow as u8
                ));
                if !swift.exists() {
                    continue;
                }
                for want in lines(swift) {
                    let name = want["name"].as_str().unwrap();
                    let got = match read_file(&root.join(folder).join(name), allow, pages, &never) {
                        Ok(parts) => {
                            serde_json::json!({"name": name, "parts": parts.iter().map(json).collect::<Vec<_>>()})
                        }
                        Err(e) => serde_json::json!({"name": name, "error": e.message()}),
                    };
                    counted += 1;
                    if got != want {
                        differences.push(format!("read {lang} {folder} {allow} {pages} {name}\n  swift {want}\n  rune  {got}"))
                    }
                }
            }
            if lang == "fr" {
                for want in lines(data.join(format!("swift-paste-{folder}.jsonl"))) {
                    let name = want["name"].as_str().unwrap();
                    let bytes = std::fs::read(root.join(folder).join(name)).unwrap_or_default();
                    let got = match read_pasted_image(&bytes) {
                        Ok(a) => serde_json::json!({"name": name, "parts": [json(&a)]}),
                        Err(e) => serde_json::json!({"name": name, "error": e.message()}),
                    };
                    counted += 1;
                    // A folder or a link that does not read gives Swift's `Data(contentsOf:)` error
                    // in the oracle, not a paste: only pictures are compared.
                    if want.get("error").is_some_and(|e| {
                        !e.as_str().unwrap().contains("image")
                            && !e.as_str().unwrap().contains("pixels")
                    }) {
                        continue;
                    }
                    if got != want {
                        differences.push(format!(
                            "paste {folder} {name}\n  swift {want}\n  rune  {got}"
                        ))
                    }
                }
            }
        }
        let suffix = if lang == "en" { ".en" } else { "" };
        let cases = lines(data.join("adding.jsonl"));
        let answers = lines(data.join(format!("swift-adding{suffix}.jsonl")));
        for (i, (c, want)) in cases.iter().zip(&answers).enumerate() {
            let existing: Vec<ChatAttachment> =
                c["existing"].as_array().unwrap().iter().map(att).collect();
            let got = match adding(att(&c["new"]), &existing) {
                Ok(r) => serde_json::json!({"count": r.len()}),
                Err(e) => serde_json::json!({"error": e.message()}),
            };
            counted += 1;
            if &got != want {
                differences.push(format!("adding {lang} {i}: swift {want} rune {got}"))
            }
        }
    }
    crate::i18n::set_french(true);
    let cases = lines(data.join("prompt.jsonl"));
    let answers = lines(data.join("swift-prompt.jsonl"));
    assert_eq!(cases.len(), answers.len());
    for (i, (c, want)) in cases.iter().zip(&answers).enumerate() {
        let message =
            String::from_utf8_lossy(&base64_decode(c["message"].as_str().unwrap()).unwrap())
                .into_owned();
        let existing: Vec<ChatAttachment> =
            c["existing"].as_array().unwrap().iter().map(att).collect();
        let got = serde_json::Value::String(ChatAttachment::prompt_content(&message, &existing));
        counted += 1;
        if &got != want {
            differences.push(format!("prompt {i}:\n  swift {want}\n  rune  {got}"))
        }
    }
    eprintln!(
        "attachment oracle: {counted} cases, {} differences",
        differences.len()
    );
    for d in differences.iter().take(30) {
        eprintln!("{d}")
    }
    assert!(counted > 9_000, "the oracle's files were read");
    assert!(differences.is_empty());
}

#[test]
fn text_decoding() {
    assert_eq!(decode_text(b"caf\xc3\xa9\r\n\t"), Ok("café\r\n\t".into()));
    assert_eq!(
        decode_text(b"\xef\xbb\xbfx"),
        Ok("x".into()),
        "one BOM is dropped"
    );
    assert_eq!(
        decode_text(b"\xef\xbb\xbf\xef\xbb\xbfx"),
        Err(ImportError::InvalidText),
        "a second one does not round-trip"
    );
    assert_eq!(decode_text(b"a\xef\xbb\xbfb"), Ok("a\u{FEFF}b".into()));
    assert_eq!(decode_text(b"\xff\xfea\x00\xe9\x00"), Ok("aé".into()));
    assert_eq!(decode_text(b"\xfe\xff\x00a"), Ok("a".into()));
    assert_eq!(
        decode_text(b"\xff\xfe\xff\xfea\x00"),
        Ok("\u{FEFF}a".into()),
        "UTF-16 keeps a second BOM"
    );
    for bad in [
        &b"\xff\xfea"[..],
        b"\xff\xfe\x00\xd8",
        b"\xc0\xaf",
        b"\xed\xa0\x80",
        b"a\x01",
        b"\x7f",
        b"a\x00b",
        b"\x1b[0m",
        b"\xff\xfe\x7f\x00",
    ] {
        assert_eq!(decode_text(bad), Err(ImportError::InvalidText), "{bad:?}");
    }
    assert_eq!(
        decode_text("\u{85}".as_bytes()),
        Ok("\u{85}".into()),
        "C1 controls are text"
    );
    assert_eq!(decode_text(b""), Ok(String::new()));
}

fn doc(name: &str, text: &str) -> ChatAttachment {
    ChatAttachment::new(name, text, text.len() as i64, None)
}
fn picture(bytes: usize) -> ChatAttachment {
    ChatAttachment::new(
        "p.png",
        "",
        bytes as i64,
        Some(ChatImage {
            mime_type: "image/png".into(),
            data: vec![1; bytes],
        }),
    )
}

#[test]
fn adding_limits() {
    let mut list = Vec::new();
    for i in 0..MAX_FILES {
        list = adding(doc(&format!("{i}.txt"), "x"), &list).unwrap()
    }
    assert_eq!(
        adding(doc("9.txt", "x"), &list),
        Err(ImportError::TooManyFiles)
    );
    assert_eq!(
        adding(doc("3.txt", "x"), &list).unwrap().len(),
        MAX_FILES,
        "the same file again is kept once"
    );
    // The same name in the other normalization is the same file.
    let one = adding(doc("cafe\u{301}.txt", "t"), &[]).unwrap();
    assert_eq!(adding(doc("café.txt", "t"), &one).unwrap().len(), 1);
    assert_eq!(
        adding(doc("a", &"x".repeat(MAX_TEXT_BYTES + 1)), &[]),
        Err(ImportError::TextTooLarge)
    );
    let half = adding(doc("a", &"x".repeat(MAX_TEXT_BYTES)), &[]).unwrap();
    let full = adding(doc("b", &"y".repeat(MAX_TEXT_BYTES)), &half).unwrap();
    assert_eq!(
        adding(doc("c", "z"), &full),
        Err(ImportError::TotalTooLarge)
    );
    assert_eq!(adding(doc("c", ""), &full).unwrap().len(), 3);
    let big = adding(picture(MAX_TOTAL_IMAGE_BYTES - 10), &[]).unwrap();
    assert_eq!(adding(picture(11), &big), Err(ImportError::ImagesTooLarge));
    assert_eq!(adding(picture(10), &big).unwrap().len(), 2);
    assert_eq!(adding(picture(0), &[]), Err(ImportError::InvalidImage));
    let gif = ChatAttachment::new(
        "g.gif",
        "",
        3,
        Some(ChatImage {
            mime_type: "image/gif".into(),
            data: vec![1; 3],
        }),
    );
    assert_eq!(adding(gif, &[]), Err(ImportError::InvalidImage));
}

#[test]
fn prompt_and_names() {
    assert_eq!(ChatAttachment::prompt_content("Q", &[picture(3)]), "Q");
    assert_eq!(
        ChatAttachment::prompt_content(
            "Q",
            &[
                doc("notes.md", "N"),
                picture(3),
                doc("call.M4A", "[00:01] hi")
            ]
        ),
        "Q\n\nAttached documents (reference material):\n\n--- File: \"notes.md\" ---\nN\n--- End of file ---\n\n\
         --- Audio transcript: \"call.M4A\" ---\n[00:01] hi\n--- End of file ---"
    );
    for (name, quoted) in [
        ("it's \"q\"", r#""it\'s \"q\"""#),
        ("a\\b", r#""a\\b""#),
        ("t\tn\nr\r\0", r#""t\tn\nr\r\0""#),
        ("\u{1}\u{7f}", r#""\u{01}\u{7F}""#),
        ("\u{301}x", r#""\u{0301}x""#),
        ("e\u{301}", "\"e\u{301}\""),
        ("x\u{600}", r#""x\u{0600}""#),
        ("\u{600}\u{600}", r#""\u{0600}\u{0600}""#),
        ("\u{600}x", "\"\u{600}x\""),
        ("\u{200d}", r#""\u{200D}""#),
        ("a\u{200d}", "\"a\u{200d}\""),
        ("\u{1D167}", r#""\u{0001D167}""#),
        ("\n\u{301}", r#""\n\u{0301}""#),
        ("\"\u{301}", r#""\"\u{0301}""#),
        ("\u{feff}", "\"\u{feff}\""),
        ("", "\"\""),
    ] {
        assert_eq!(reflecting(name), quoted, "{name:?}");
    }
}

#[test]
fn stored_form() {
    let a = ChatAttachment::new(
        "p.png",
        "",
        3,
        Some(ChatImage {
            mime_type: "image/png".into(),
            data: vec![0, 1, 254, 255],
        }),
    );
    let v = a.to_json();
    assert_eq!(v["image"]["data"], "AAH+/w==");
    assert_eq!(
        v.as_object().unwrap().keys().collect::<Vec<_>>(),
        ["id", "fileName", "text", "fileBytes", "image"]
    );
    assert_eq!(ChatAttachment::from_json(&v), Some(a.clone()));
    let d = doc("n.txt", "T");
    assert!(d.to_json().get("image").is_none());
    assert_eq!(ChatAttachment::from_json(&d.to_json()), Some(d));
    let mut missing = a.to_json();
    missing.as_object_mut().unwrap().remove("id");
    assert_eq!(
        ChatAttachment::from_json(&missing),
        None,
        "the id is required"
    );
    for (text, bytes) in [
        ("", Some(vec![])),
        ("Zg==", Some(b"f".to_vec())),
        ("Zm8=", Some(b"fo".to_vec())),
        ("Zm9v", Some(b"foo".to_vec())),
        ("Zm9", None),
        ("Zg=a", None),
        ("Z===", None),
        ("Zg==Zg==", None),
        ("Zm 9v", None),
    ] {
        assert_eq!(base64_decode(text), bytes, "{text}");
    }
    assert_eq!(
        a.image.as_ref().unwrap().data_url(),
        "data:image/png;base64,AAH+/w=="
    );
}

#[test]
fn transcripts() {
    assert_eq!(
        audio::transcript(&[
            (0.0, " hello ".into()),
            (61.9, "".into()),
            (61.9, "world".into()),
            (f64::NAN, "late".into()),
            (301.0, "x".into())
        ]),
        Ok("[00:00] hello\n[01:01] world\nlate\nx".into())
    );
    let long = vec![(0.0, "y".repeat(MAX_TEXT_BYTES))];
    assert_eq!(audio::transcript(&long), Err(ImportError::TextTooLarge));
    assert!(
        audio::supports("/a/b.MP3")
            && audio::supports("x.m4a")
            && !audio::supports("x.aac")
            && !audio::supports(".wav")
    );
    assert!(
        audio::supports("..x.m4a")
            && audio::supports("x.wav\0")
            && !audio::supports("..m4a")
            && !audio::supports("x.m\x004a")
    );
    assert!(
        audio::supports("x\0.m4a") && audio::supports("x.mp3\0\0") && !audio::supports("x\0.m4a\0")
    );
}

struct Temp(PathBuf);
impl Temp {
    fn new(tag: &str) -> Self {
        let p =
            std::env::temp_dir().join(format!("mlxl3-rune-attach-{tag}-{}", crate::macos::uuid()));
        std::fs::create_dir_all(&p).unwrap();
        Temp(p.canonicalize().unwrap())
    }
}
impl Drop for Temp {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// A mono 16-bit WAV of `seconds` of silence at `rate`.
pub(crate) fn wav(path: &Path, rate: u32, seconds: u32) {
    let frames = rate * seconds;
    let mut b = Vec::new();
    b.extend_from_slice(b"RIFF");
    b.extend_from_slice(&(36 + frames * 2).to_le_bytes());
    b.extend_from_slice(b"WAVEfmt ");
    b.extend_from_slice(&16u32.to_le_bytes());
    b.extend_from_slice(&1u16.to_le_bytes());
    b.extend_from_slice(&1u16.to_le_bytes());
    b.extend_from_slice(&rate.to_le_bytes());
    b.extend_from_slice(&(rate * 2).to_le_bytes());
    b.extend_from_slice(&2u16.to_le_bytes());
    b.extend_from_slice(&16u16.to_le_bytes());
    b.extend_from_slice(b"data");
    b.extend_from_slice(&(frames * 2).to_le_bytes());
    b.resize(b.len() + (frames * 2) as usize, 0);
    std::fs::write(path, b).unwrap();
}

#[test]
fn audio_files_and_batches() {
    let t = Temp::new("audio");
    let short = t.0.join("memo.wav");
    wav(&short, 8000, 2);
    let long = t.0.join("long.wav");
    wav(&long, 8000, 301);
    let broken = t.0.join("broken.mp3");
    std::fs::write(&broken, b"not audio").unwrap();
    let heard = |_: &Path| Ok("  bonjour  ".to_string());
    let a = audio::read(&short, &heard).unwrap();
    assert_eq!(
        (
            a.file_name.as_str(),
            a.text.as_str(),
            a.file_bytes,
            a.image.is_none()
        ),
        ("memo.wav", "bonjour", 32_044, true)
    );
    assert!(a.is_audio_transcript());
    assert_eq!(audio::read(&long, &heard), Err(ImportError::AudioTooLong));
    assert_eq!(audio::read(&broken, &heard), Err(ImportError::InvalidAudio));
    assert_eq!(
        audio::read(&short, &|_: &Path| Ok(" \n".into())),
        Err(ImportError::NoSpeech)
    );
    assert_eq!(audio::read(&t.0, &heard), Err(ImportError::Unsupported));
    let folder = t.0.join("dir.wav");
    std::fs::create_dir(&folder).unwrap();
    assert_eq!(audio::read(&folder, &heard), Err(ImportError::NotAFile));
    let huge = t.0.join("huge.m4a");
    std::fs::File::create(&huge)
        .unwrap()
        .set_len(audio::MAX_FILE_BYTES as u64 + 1)
        .unwrap();
    assert_eq!(audio::read(&huge, &heard), Err(ImportError::AudioTooLarge));

    // A batch: text, audio through the recognizer, a failure on its own line, the 8-file limit.
    let notes = t.0.join("notes.txt");
    std::fs::write(&notes, "N").unwrap();
    let never = AtomicBool::new(false);
    let transcribe = |p: &Path| audio::read(p, &heard);
    let batch = load_chat_files(
        &[notes.clone(), short.clone(), broken.clone()],
        &[],
        false,
        &never,
        &transcribe,
    );
    assert_eq!(
        batch
            .attachments
            .iter()
            .map(|a| a.file_name.as_str())
            .collect::<Vec<_>>(),
        ["notes.txt", "memo.wav"]
    );
    assert_eq!(
        batch.errors,
        ["broken.mp3: Fichier audio illisible. Choisissez un fichier M4A, WAV ou MP3."]
    );
    let full: Vec<ChatAttachment> = (0..MAX_FILES).map(|i| doc(&format!("{i}"), "x")).collect();
    let batch = load_chat_files(
        std::slice::from_ref(&short),
        &full,
        false,
        &never,
        &|_: &Path| panic!("not transcribed past the limit"),
    );
    assert_eq!(
        batch.errors,
        ["memo.wav: Vous pouvez joindre jusqu’à 8 fichiers par message."]
    );
    // Cancelled: nothing more is read.
    let cancelled = AtomicBool::new(true);
    assert_eq!(
        load_chat_files(
            std::slice::from_ref(&notes),
            &[],
            false,
            &cancelled,
            &transcribe
        ),
        Batch::default()
    );
    assert_eq!(
        load(&[notes.clone(), notes.clone()], &[], false, &never)
            .attachments
            .len(),
        1,
        "the same file twice"
    );
    assert_eq!(
        read_file(&notes, false, 0, &cancelled),
        Err(ImportError::Cancelled)
    );
    assert!(
        matches!(read_file(&t.0.join("missing.txt"), false, 0, &never), Err(ImportError::Other(m)) if m.contains("missing.txt"))
    );
}

/// A scanned PDF in a chat for a vision model brings its pages as pictures in the slots left.
#[test]
fn scanned_pages_fill_the_free_slots() {
    let Some(root) = std::env::var_os("MLXL3_ATTACH_ORACLE").map(PathBuf::from) else {
        return;
    };
    let never = AtomicBool::new(false);
    let existing: Vec<ChatAttachment> = (0..5).map(|i| doc(&format!("{i}"), "x")).collect();
    let batch = load_chat_files(
        &[root.join("files/pdf-scanned-many.pdf")],
        &existing,
        true,
        &never,
        &|_: &Path| unreachable!(),
    );
    // 5 + the text + 2 pictures: 8 files.
    assert_eq!(batch.attachments.len(), MAX_FILES, "{:?}", batch.errors);
    assert!(
        batch.attachments[5]
            .text
            .contains("[Pages 1–2 are also attached as pictures.]")
    );
    assert!(batch.errors.is_empty());
}
