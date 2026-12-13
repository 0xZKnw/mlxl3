//! Compiles `swift/Speech.swift` (SpeechAnalyzer has no Objective-C interface) and the code
//! editor and HTML preview (`swift/Editor.swift` with the app's own `StudioCodeEditor`,
//! `SyntaxHighlighter` and `HTMLPreview`, extracted from `apps/MLXL3Studio` at build time) into
//! static libraries linked into the app, with the Swift runtime the system provides.

use std::path::PathBuf;
use std::process::Command;

fn main() {
    println!("cargo:rerun-if-changed=swift/Speech.swift");
    println!("cargo:rerun-if-changed=swift/Editor.swift");
    for f in APP_FILES {
        println!("cargo:rerun-if-changed={APP}/{f}")
    }
    println!("cargo:rerun-if-changed={APP}/AgentJavaScript.swift");
    println!("cargo:rerun-if-env-changed=DEVELOPER_DIR");
    if std::env::var("CARGO_CFG_TARGET_OS").as_deref() != Ok("macos") {
        return;
    }
    let out = PathBuf::from(std::env::var("OUT_DIR").unwrap());
    let developer = std::env::var("DEVELOPER_DIR")
        .unwrap_or_else(|_| "/Applications/Xcode.app/Contents/Developer".into());
    let run = |args: &[&str]| {
        let o = Command::new("xcrun")
            .args(args)
            .env("DEVELOPER_DIR", &developer)
            .output()
            .expect("xcrun");
        assert!(
            o.status.success(),
            "xcrun {args:?}: {}",
            String::from_utf8_lossy(&o.stderr)
        );
        String::from_utf8(o.stdout).unwrap().trim().to_string()
    };
    let sdk = run(&["--sdk", "macosx", "--show-sdk-path"]);
    let library = out.join("libmlxl3speech.a");
    run(&[
        "swiftc",
        "-O",
        "-swift-version",
        "6",
        "-parse-as-library",
        "-static",
        "-emit-library",
        "-module-name",
        "MLXL3Speech",
        "-target",
        "arm64-apple-macosx26.0",
        "-sdk",
        &sdk,
        "swift/Speech.swift",
        "-o",
        library.to_str().unwrap(),
    ]);
    let generated = out.join("editor-app.swift");
    std::fs::write(&generated, editor_sources()).unwrap();
    let editor = out.join("libmlxl3editor.a");
    run(&[
        "swiftc",
        "-O",
        "-swift-version",
        "6",
        "-parse-as-library",
        "-static",
        "-emit-library",
        "-module-name",
        "MLXL3Editor",
        "-target",
        "arm64-apple-macosx26.0",
        "-sdk",
        &sdk,
        "swift/Editor.swift",
        generated.to_str().unwrap(),
        "-o",
        editor.to_str().unwrap(),
    ]);
    let swiftc = PathBuf::from(run(&["--find", "swiftc"]));
    let toolchain_lib = swiftc
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .join("lib/swift/macosx");
    println!("cargo:rustc-link-search=native={}", out.display());
    println!("cargo:rustc-link-lib=static=mlxl3speech");
    println!("cargo:rustc-link-lib=static=mlxl3editor");
    println!("cargo:rustc-link-search=native={sdk}/usr/lib/swift");
    println!("cargo:rustc-link-search=native={}", toolchain_lib.display());
    println!("cargo:rustc-link-arg=-Wl,-rpath,/usr/lib/swift");
    for f in [
        "Speech",
        "AVFoundation",
        "AVFAudio",
        "CoreMedia",
        "Foundation",
        "AppKit",
        "WebKit",
        "CoreText",
        "Quartz",
    ] {
        println!("cargo:rustc-link-lib=framework={f}")
    }
}

const APP: &str = "../MLXL3Studio/Sources/MLXL3Studio";
const APP_FILES: [&str; 7] = [
    "MarkdownResponseView.swift",
    "StudioCodeEditor.swift",
    "HTMLPreview.swift",
    "AgentSandbox.swift",
    "AgentPreview.swift",
    "AgentPreviewSteps.swift",
    "AgentImage.swift",
];

fn app(name: &str) -> String {
    std::fs::read_to_string(format!("{APP}/{name}")).unwrap_or_else(|e| panic!("{name}: {e}"))
}

/// The top-level declaration starting at `start`, through its closing `}` at column 0.
fn block<'a>(src: &'a str, start: &str) -> &'a str {
    let at = src
        .find(start)
        .unwrap_or_else(|| panic!("app source changed: {start:?} not found"));
    let end = src[at..]
        .find("\n}\n")
        .unwrap_or_else(|| panic!("app source changed: {start:?} has no end"))
        + at
        + 3;
    &src[at..end]
}

/// A member at two spaces of indentation, through its closing `  }`.
fn member<'a>(src: &'a str, start: &str) -> &'a str {
    let at = src
        .find(start)
        .unwrap_or_else(|| panic!("app source changed: {start:?} not found"));
    let at = src[..at].rfind('\n').map_or(0, |i| i + 1);
    let end = src[at..]
        .find("\n  }\n")
        .unwrap_or_else(|| panic!("app source changed: {start:?} has no end"))
        + at
        + 5;
    &src[at..end]
}

fn swap(src: String, from: &str, to: &str) -> String {
    assert!(src.contains(from), "app source changed: {from:?} not found");
    src.replace(from, to)
}

/// The app's code editor, highlighter and HTML preview, as the app compiles them, with the
/// SwiftUI parts left out: `NSViewRepresentable` becomes a plain struct the host drives,
/// `NSColor(StudioTheme.x)` the host's dynamic colours.
fn editor_sources() -> String {
    let markdown = app("MarkdownResponseView.swift");
    let mut out = String::from(
        "// Generated by build.rs from apps/MLXL3Studio: do not edit.\nimport AppKit\nimport CoreGraphics\nimport Darwin\nimport ImageIO\nimport WebKit\n\n",
    );
    for start in [
        "@MainActor\nenum SyntaxHighlighter {",
        "private struct SyntaxDefinition",
        "extension SyntaxHighlighter {",
    ] {
        out += block(&markdown, start);
        out += "\n";
    }
    let mut editor = app("StudioCodeEditor.swift");
    editor = swap(editor, "import AppKit\nimport SwiftUI\n", "");
    editor = swap(
        editor,
        "struct StudioCodeEditor: NSViewRepresentable {\n  @Binding var text: String\n",
        "@MainActor struct StudioCodeEditor {\n  var text: String\n  var onChange: @MainActor (String) -> Void = { _ in }\n  struct Context { let coordinator: Coordinator }\n",
    );
    editor = swap(
        editor,
        "      parent.text = editor.string\n",
        "      parent.text = editor.string\n      parent.onChange(editor.string)\n",
    );
    out += &editor;
    let mut preview = app("HTMLPreview.swift");
    preview = swap(
        preview,
        "import Darwin\nimport SwiftUI\nimport WebKit\n",
        "",
    );
    for start in [
        "struct StudioDocument:",
        "/// Lives only while its inline Preview tab is visible.\nstruct InlineHTMLPreview:",
        "struct HTMLWebView:",
    ] {
        let cut = block(&preview, start).to_string();
        preview = preview.replace(&cut, "");
    }
    out += &preview;
    let sandbox = app("AgentSandbox.swift");
    out += "\nenum AgentSandbox {\n";
    out += member(&sandbox, "static func canonicalRoot(");
    out += "}\n";
    // pi's `screenshot` tool runs the app's `--agent-screenshot` helper: the app's own preview
    // window, steps and pictures (`AgentPreview`, `AgentPreviewSteps`, `AgentImage`).
    out += "\nenum AgentJavaScript { static let longestWall = 33.0 }\n";
    let wall = app("AgentJavaScript.swift");
    assert!(
        wall.contains("  static let longestWall = 33.0\n"),
        "app source changed: AgentJavaScript.longestWall"
    );
    for (name, imports) in [
        ("AgentPreview.swift", "import AppKit\nimport WebKit\n"),
        ("AgentPreviewSteps.swift", "import Foundation\n"),
        (
            "AgentImage.swift",
            "import CoreGraphics\nimport Foundation\nimport ImageIO\n",
        ),
    ] {
        out += "\n";
        out += &swap(app(name), imports, "");
    }
    for name in ["ink", "canvas", "sidebar", "quiet"] {
        out = out.replace(
            &format!("NSColor(StudioTheme.{name})"),
            &format!("StudioTheme.{name}"),
        );
    }
    assert!(
        !out.contains("NSColor(StudioTheme.") && !out.contains("SwiftUI"),
        "app source changed: an unported theme colour or SwiftUI use"
    );
    out
}
