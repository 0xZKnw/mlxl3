// Hosts two of the app's AppKit views inside Rune native views (`El::native_view`): the code
// editor (`StudioCodeEditor`, with `SyntaxHighlighter`) and the HTML preview
// (`HTMLPreview.makeWebView`, its scheme handler and rules). build.rs extracts those from the
// app's own sources into `editor-app.swift`, compiled with this file; only the theme, the font
// and the C entry points the Rust side calls on the main thread are written here.
import AppKit
import CoreText
import WebKit

/// The theme the editor reads. Rune hands over its palette; the colours stay dynamic so the
/// highlighter's `static let`s (resolved once) follow a later change of theme.
enum StudioTheme {
  struct Palette { var ink: NSColor; var canvas: NSColor; var sidebar: NSColor; var quiet: NSColor }
  nonisolated(unsafe) static var palette = Palette(
    ink: NSColor(white: 0.91, alpha: 1), canvas: NSColor(white: 0.071, alpha: 1),
    sidebar: NSColor(white: 0.047, alpha: 1), quiet: NSColor(white: 0.91, alpha: 0.58))

  static func adaptiveColor(light: NSColor, dark: NSColor) -> NSColor {
    NSColor(name: nil) { appearance in
      appearance.bestMatch(from: [.aqua, .darkAqua]) == .darkAqua ? dark : light
    }
  }
  static let ink = NSColor(name: nil) { _ in palette.ink }
  static let canvas = NSColor(name: nil) { _ in palette.canvas }
  static let sidebar = NSColor(name: nil) { _ in palette.sidebar }
  static let quiet = NSColor(name: nil) { _ in palette.quiet }
}

/// `StudioFonts.nsMono`: the app's OpenMono once the Rust side registered it, else SF Mono.
enum StudioFonts {
  nonisolated(unsafe) static var mono: String?
  static func nsMono(_ size: CGFloat) -> NSFont {
    mono.flatMap { NSFont(name: $0, size: size) } ?? .monospacedSystemFont(ofSize: size, weight: .regular)
  }
}

/// `(context, kind, text)`: kind 0 is an edit (the whole text), 1 is ⌘S in the editor.
public typealias EditorEvent = @convention(c) (UnsafeMutableRawPointer?, Int32, UnsafePointer<CChar>) -> Void

@MainActor final class EditorHost {
  var editor: StudioCodeEditor
  let coordinator: StudioCodeEditor.Coordinator
  let scroll: NSScrollView
  private var monitor: Any?

  init(parent: NSView, event: EditorEvent, context: UnsafeMutableRawPointer?) {
    let context = UInt(bitPattern: context)
    editor = StudioCodeEditor(text: "", onChange: { text in
      text.withCString { event(UnsafeMutableRawPointer(bitPattern: context), 0, $0) }
    }, language: "", editable: false, documentID: "")
    coordinator = editor.makeCoordinator()
    scroll = editor.makeNSView(context: .init(coordinator: coordinator))
    scroll.frame = parent.bounds
    scroll.autoresizingMask = [.width, .height]
    parent.addSubview(scroll)
    // The Save button's ⌘S: the text view holds the keyboard, so the key never reaches Rune.
    let scroll = scroll
    monitor = NSEvent.addLocalMonitorForEvents(matching: .keyDown) { key in
      guard key.modifierFlags.intersection(.deviceIndependentFlagsMask) == .command,
            key.charactersIgnoringModifiers == "s", let text = scroll.documentView,
            key.window === scroll.window, scroll.window?.firstResponder === text else { return key }
      "".withCString { event(UnsafeMutableRawPointer(bitPattern: context), 1, $0) }
      return nil
    }
  }

  func close() {
    if let monitor { NSEvent.removeMonitor(monitor) }
    monitor = nil
    scroll.removeFromSuperview()
  }

  func update(text: String, language: String, editable: Bool, documentID: String, diff: Bool, fontSize: CGFloat) {
    var next = editor
    next.text = text
    next.language = language
    next.editable = editable
    next.documentID = documentID
    next.diff = diff
    next.fontSize = fontSize
    editor = next
    next.updateNSView(scroll, context: .init(coordinator: coordinator))
  }
}

private func string(_ p: UnsafePointer<CChar>?) -> String { p.map { String(cString: $0) } ?? "" }
private func host<T: AnyObject>(_ handle: UnsafeMutableRawPointer) -> T {
  Unmanaged<AnyObject>.fromOpaque(handle).takeUnretainedValue() as! T
}

/// A new editor filling `parent` (an `NSView *`); the returned handle is retained.
@_cdecl("mlxl3_editor_new")
public func mlxl3_editor_new(_ parent: UnsafeMutableRawPointer, _ event: EditorEvent, _ context: UnsafeMutableRawPointer?) -> UnsafeMutableRawPointer {
  let view = Unmanaged<NSView>.fromOpaque(parent).takeUnretainedValue()
  // C callers are on the main thread (Rune's event loop).
  nonisolated(unsafe) let (event, context) = (event, context)
  let made = MainActor.assumeIsolated { EditorHost(parent: view, event: event, context: context) }
  return Unmanaged.passRetained(made as AnyObject).toOpaque()
}

/// `StudioCodeEditor.updateNSView`: the text is replaced only when it differs or the
/// document changed, as in the app.
@_cdecl("mlxl3_editor_update")
public func mlxl3_editor_update(_ handle: UnsafeMutableRawPointer, _ text: UnsafePointer<CChar>?, _ language: UnsafePointer<CChar>?,
                                _ editable: Bool, _ document: UnsafePointer<CChar>?, _ diff: Bool, _ fontSize: Double) {
  let editor: EditorHost = host(handle)
  let (t, l, d) = (string(text), string(language), string(document))
  MainActor.assumeIsolated { editor.update(text: t, language: l, editable: editable, documentID: d, diff: diff, fontSize: fontSize) }
}

/// The palette as sRGB components (ink, canvas, sidebar, quiet: four each) and the appearance
/// the syntax colours follow.
@_cdecl("mlxl3_editor_theme")
public func mlxl3_editor_theme(_ handle: UnsafeMutableRawPointer, _ colors: UnsafePointer<Double>, _ dark: Bool) {
  let editor: EditorHost = host(handle)
  func c(_ i: Int) -> NSColor { NSColor(srgbRed: colors[i * 4], green: colors[i * 4 + 1], blue: colors[i * 4 + 2], alpha: colors[i * 4 + 3]) }
  let palette = StudioTheme.Palette(ink: c(0), canvas: c(1), sidebar: c(2), quiet: c(3))
  MainActor.assumeIsolated {
    StudioTheme.palette = palette
    editor.scroll.appearance = NSAppearance(named: dark ? .darkAqua : .aqua)
    editor.scroll.backgroundColor = palette.canvas
    if let text = editor.scroll.documentView as? NSTextView {
      text.backgroundColor = palette.canvas
      text.insertionPointColor = palette.ink
      editor.coordinator.style(text)
      text.needsDisplay = true
    }
    editor.scroll.verticalRulerView?.needsDisplay = true
  }
}

@_cdecl("mlxl3_editor_free")
public func mlxl3_editor_free(_ handle: UnsafeMutableRawPointer) {
  let editor = Unmanaged<AnyObject>.fromOpaque(handle).takeRetainedValue() as! EditorHost
  MainActor.assumeIsolated { editor.close() }
}

/// Registers the app's bundled OpenMono for the editor (the bytes stay the caller's).
@_cdecl("mlxl3_editor_register_mono")
public func mlxl3_editor_register_mono(_ bytes: UnsafePointer<UInt8>, _ length: Int) {
  let data = Data(bytes: bytes, count: length) as CFData
  guard let found = CTFontManagerCreateFontDescriptorsFromData(data) as? [CTFontDescriptor], let first = found.first else { return }
  CTFontManagerRegisterFontDescriptors(found as CFArray, .process, true, nil)
  StudioFonts.mono = CTFontDescriptorCopyAttribute(first, kCTFontNameAttribute) as? String
}

/// `(context, domain, code, description)` once the page is shown (domain 0) or failed:
/// 1 Cocoa, 2 POSIX, 3 other, with `localizedDescription` for the last.
public typealias PreviewDone = @convention(c) (UnsafeMutableRawPointer?, Int32, Int, UnsafePointer<CChar>) -> Void

/// `InlineHTMLPreview`: the web view `HTMLPreview.makeWebView` builds, shown while the
/// handle lives; `HTMLWebView.dismantleNSView` when it goes.
@MainActor final class PreviewHost {
  var task: Task<Void, Never>?
  var view: WKWebView?
  var zoom: CGFloat = 1

  func close() {
    task?.cancel()
    task = nil
    guard let view else { return }
    view.stopLoading()
    view.navigationDelegate = nil
    view.uiDelegate = nil
    view.loadHTMLString("", baseURL: nil)
    view.removeFromSuperview()
    self.view = nil
  }
}

@_cdecl("mlxl3_preview_new")
public func mlxl3_preview_new(_ parent: UnsafeMutableRawPointer, _ source: UnsafePointer<CChar>?, _ workspace: UnsafePointer<CChar>?,
                              _ file: UnsafePointer<CChar>?, _ done: PreviewDone, _ context: UnsafeMutableRawPointer?) -> UnsafeMutableRawPointer {
  let container = Unmanaged<NSView>.fromOpaque(parent).takeUnretainedValue()
  let source = string(source)
  let workspace = workspace.map { URL(fileURLWithPath: String(cString: $0), isDirectory: true) }
  let file = file.map { URL(fileURLWithPath: String(cString: $0)) }
  let context = UInt(bitPattern: context)
  nonisolated(unsafe) let done = done
  let preview = MainActor.assumeIsolated { () -> PreviewHost in
    let preview = PreviewHost()
    preview.task = Task { @MainActor [weak preview] in
      func report(_ domain: Int32, _ code: Int, _ text: String) {
        text.withCString { done(UnsafeMutableRawPointer(bitPattern: context), domain, code, $0) }
      }
      do {
        let loaded = try await HTMLPreview.makeWebView(source: source, workspace: workspace, file: file)
        guard !Task.isCancelled, let preview else {
          loaded.stopLoading()
          return
        }
        loaded.frame = container.bounds
        loaded.autoresizingMask = [.width, .height]
        loaded.pageZoom = preview.zoom
        container.addSubview(loaded)
        preview.view = loaded
        report(0, 0, "")
      } catch is CancellationError {
      } catch let error as CocoaError {
        report(1, error.code.rawValue, error.localizedDescription)
      } catch let error as POSIXError {
        report(2, Int(error.code.rawValue), error.localizedDescription)
      } catch {
        report(3, 0, error.localizedDescription)
      }
    }
    return preview
  }
  return Unmanaged.passRetained(preview as AnyObject).toOpaque()
}

/// `AppDelegate.applicationDidFinishLaunching`: the bundle's Dock icon, when there is one.
@_cdecl("mlxl3_dock_icon")
public func mlxl3_dock_icon() {
  guard Thread.isMainThread else { return }
  MainActor.assumeIsolated {
    guard let url = Bundle.main.url(forResource: "MLXL3DockV2", withExtension: "icns"),
          let image = NSImage(contentsOf: url) else { return }
    NSApplication.shared.applicationIconImage = image
  }
}

/// `HTMLWebView.pageZoom`, now or once the page is in.
@_cdecl("mlxl3_preview_zoom")
public func mlxl3_preview_zoom(_ handle: UnsafeMutableRawPointer, _ zoom: Double) {
  let preview = Unmanaged<AnyObject>.fromOpaque(handle).takeUnretainedValue() as! PreviewHost
  MainActor.assumeIsolated {
    preview.zoom = zoom
    if let view = preview.view, view.pageZoom != zoom { view.pageZoom = zoom }
  }
}

@_cdecl("mlxl3_preview_free")
public func mlxl3_preview_free(_ handle: UnsafeMutableRawPointer) {
  let preview = Unmanaged<AnyObject>.fromOpaque(handle).takeRetainedValue() as! PreviewHost
  MainActor.assumeIsolated { preview.close() }
}

// MARK: - Quick Look (`AgentDeliverablePreviewSheet`)

import QuickLookUI

@MainActor final class QuickLookSource: NSObject, QLPreviewPanelDataSource {
    static let shared = QuickLookSource()
    nonisolated(unsafe) var url: URL?
    nonisolated func numberOfPreviewItems(in panel: QLPreviewPanel!) -> Int { 1 }
    nonisolated func previewPanel(_ panel: QLPreviewPanel!, previewItemAt index: Int) -> (any QLPreviewItem)! {
        url.map { $0 as NSURL }
    }
}

@_cdecl("mlxl3_quick_look")
public func mlxl3_quick_look(_ path: UnsafePointer<CChar>) {
    let url = URL(fileURLWithPath: String(cString: path))
    MainActor.assumeIsolated {
        QuickLookSource.shared.url = url
        guard let panel = QLPreviewPanel.shared() else { return }
        panel.dataSource = QuickLookSource.shared
        panel.reloadData()
        panel.makeKeyAndOrderFront(nil)
    }
}

/// `--agent-screenshot <root> <file> <steps JSON or ""> <wait or ""> <picture folder>`: pi's
/// `screenshot` tool (`AgentPreview.screenshotMode`). Prints one JSON line and exits.
@_cdecl("mlxl3_agent_screenshot")
public func mlxl3_agent_screenshot(_ count: Int32, _ values: UnsafePointer<UnsafePointer<CChar>>) -> Never {
    let arguments = (0..<Int(count)).map { String(cString: values[$0]) }
    AgentPreview.screenshotMode(arguments: arguments)
}
