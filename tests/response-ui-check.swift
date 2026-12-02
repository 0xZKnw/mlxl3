// Compiled in the same file as MarkdownResponseView.swift to exercise its
// production parser/worker without exporting implementation details.
import AppKit
import CoreML
import SwiftUI
import Vision
import WebKit

// Bitmap capture exercises a fixed native viewport even when a hosted VM's
// screen is smaller. Physical onscreen checks retain AppKit's normal limits.
@MainActor private final class LongVisibilityWindow: NSWindow {
  var preservesBitmapViewport = false

  override func constrainFrameRect(_ frameRect: NSRect, to screen: NSScreen?) -> NSRect {
    preservesBitmapViewport ? frameRect : super.constrainFrameRect(frameRect, to: screen)
  }
}

private struct ReferenceFadeRenderer: TextRenderer {
  let tails: [(Int, Double)]

  func draw(layout: Text.Layout, in context: inout GraphicsContext) {
    let runs = layout.flatMap { $0 }
    var remaining = runs.reduce(0) { $0 + $1.count }
    for run in runs {
      if remaining - run.count >= tails.reduce(0, { $0 + $1.0 }) || tails.allSatisfy({ $0.1 == 1 })
      {
        context.draw(run)
        remaining -= run.count
        continue
      }
      for glyph in run {
        var opacity = 1.0
        var boundary = 0
        for (count, value) in tails.reversed() {
          boundary += count
          if remaining <= boundary {
            opacity = value
            break
          }
        }
        var copy = context
        copy.opacity *= opacity
        copy.draw(glyph)
        remaining -= 1
      }
    }
  }
}

extension MarkdownResponseView {
  @MainActor static func verifyHTMLPreviewLifetime() {
    let prefix =
      "```html\n<button>Example</button>\n```\n\n" + String(repeating: "x\n\n", count: 6000)
    precondition(!MarkdownResponseView(prefix, streaming: true).htmlPreviewEnabled)
    precondition(!MarkdownResponseView(prefix, htmlPreviewEnabled: false).htmlPreviewEnabled)
    precondition(MarkdownResponseView(prefix).htmlPreviewEnabled)
  }
}

extension CodeBlockView {
  @MainActor fileprivate static func previewForLifetimeCheck(_ source: String) -> Self {
    var view = Self(language: "html", source: source, streaming: false, htmlPreviewEnabled: true)
    view._showingPreview = State(initialValue: true)
    return view
  }

  /// The inline block while its preview is shown full screen.
  @MainActor fileprivate static func fullscreenForCheck(_ source: String) -> Self {
    var view = previewForLifetimeCheck(source)
    view._fullscreen = State(initialValue: true)
    return view
  }
}

@main struct ResponseUICheck {
  @MainActor private static func checkInlinePreviewLifetime() async throws {
    func report(_ message: String) {
      FileHandle.standardError.write(Data(("Inline lifetime: " + message + "\n").utf8))
    }
    func require(_ condition: Bool, _ message: String) {
      report((condition ? "PASS " : "FAIL ") + message)
      precondition(condition, message)
    }
    let root = FileManager.default.temporaryDirectory.appendingPathComponent(
      "mlxl3-inline-lifetime-\(UUID())")
    let suite = "mlxl3.inline-lifetime.\(UUID())"
    let prefs = UserDefaults(suiteName: suite)!
    try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
    defer {
      prefs.removePersistentDomain(forName: suite)
      try? FileManager.default.removeItem(at: root)
    }
    let studio = StudioModel(
      conversationFileURL: root.appendingPathComponent("history.json"), isPreview: true,
      preferences: prefs)
    let source = """
      <!doctype html><html><body><p>Disposable lifetime check</p>
      <script>window.mlxl3Ticks = 0; setInterval(() => { window.mlxl3Ticks += 1; }, 25);</script>
      </body></html>
      """
    let host = NSHostingView(
      rootView: CodeBlockView.previewForLifetimeCheck(source).environmentObject(studio)
        .padding(24).background(StudioTheme.canvas).preferredColorScheme(.dark))
    let window = NSWindow(
      contentRect: NSRect(x: 40, y: 40, width: 800, height: 560), styleMask: [.titled],
      backing: .buffered, defer: false)
    window.contentView = host
    window.orderFront(nil)
    defer {
      window.contentView = nil
      window.orderOut(nil)
      studio.studioDocument = nil
    }
    func webViews(_ view: NSView) -> [WKWebView] {
      (view as? WKWebView).map { [$0] } ?? view.subviews.flatMap(webViews)
    }
    var loaded: WKWebView?
    var loadedTicks = 0
    var lastJavaScriptError: String?
    for _ in 0..<80 {
      host.layoutSubtreeIfNeeded()
      if let candidate = webViews(host).first, !candidate.isLoading {
        do {
          if let ticks = try await candidate.evaluateJavaScript("window.mlxl3Ticks") as? NSNumber,
            ticks.intValue > 0
          {
            loaded = candidate
            loadedTicks = ticks.intValue
            break
          }
        } catch { lastJavaScriptError = error.localizedDescription }
      }
      try await Task.sleep(for: .milliseconds(100))
    }
    if loaded == nil {
      let actual = webViews(host)
      report(
        "load timeout: count=\(actual.count), views=\(actual.map { "url=\($0.url?.absoluteString ?? "nil") loading=\($0.isLoading)" }), lastJavaScriptError=\(lastJavaScriptError ?? "none")"
      )
    } else {
      report(
        "actual timer loaded: ticks=\(loadedTicks), url=\(loaded!.url?.absoluteString ?? "nil")")
    }
    require(loaded != nil, "The real inline preview did not run the disposable CPU timer")
    let oldView = loaded!
    studio.studioDocument = StudioDocument(workspace: root)
    for _ in 0..<40 {
      host.layoutSubtreeIfNeeded()
      if webViews(host).isEmpty { break }
      try await Task.sleep(for: .milliseconds(100))
    }
    report(
      "after Agent Studio: native WebKit count=\(webViews(host).count), oldURL=\(oldView.url?.absoluteString ?? "nil")"
    )
    require(webViews(host).isEmpty, "Inline preview kept running behind Agent Studio")
    var cleared = false
    for _ in 0..<40 {
      if let kind = (try? await oldView.evaluateJavaScript("typeof window.mlxl3Ticks")) as? String,
        kind == "undefined"
      {
        cleared = true
        break
      }
      try await Task.sleep(for: .milliseconds(100))
    }
    report(
      "after dismantle: oldURL=\(oldView.url?.absoluteString ?? "nil"), loading=\(oldView.isLoading)"
    )
    require(cleared, "Removed inline preview retained its executable page")
    try await Task.sleep(for: .milliseconds(150))
    let kind = try await oldView.evaluateJavaScript("typeof window.mlxl3Ticks") as? String
    report("final timer type=\(kind ?? "nil")")
    require(kind == "undefined", "Removed preview timer restarted")
    print(
      "Inline preview lifetime passed: actual CPU timer starts, Agent Studio removes WebKit and clears its executable page"
    )
  }
  @MainActor private static func checkHTMLControls() async throws {
    MarkdownResponseView.verifyHTMLPreviewLifetime()
    func require(_ condition: Bool, _ message: String) {
      if !condition {
        FileHandle.standardError.write(Data((message + "\n").utf8))
        preconditionFailure(message)
      }
    }
    func changedHeaderPixels(_ a: NSBitmapImageRep, _ b: NSBitmapImageRep) -> Int {
      require(
        a.pixelsWide == b.pixelsWide && a.pixelsHigh == b.pixelsHigh,
        "HTML header comparison changed scale")
      var changed = 0
      // Only the mode-switch area; exclude Writing/Copy and the native code body.
      // OpenMono's "Écriture…" starts at x = 660, so the area stops at 650.
      for y in (75 * a.pixelsHigh / 600)..<(108 * a.pixelsHigh / 600) {
        for x in (535 * a.pixelsWide / 800)..<(650 * a.pixelsWide / 800) {
          guard let first = a.colorAt(x: x, y: y)?.usingColorSpace(.sRGB),
            let second = b.colorAt(x: x, y: y)?.usingColorSpace(.sRGB)
          else { preconditionFailure("Missing header pixels") }
          if abs(first.redComponent - second.redComponent)
            + abs(first.greenComponent - second.greenComponent)
            + abs(first.blueComponent - second.blueComponent) > 0.08
          {
            changed += 1
          }
        }
      }
      return changed
    }
    func nativeViews(_ view: NSView) -> [NSView] {
      [view] + view.subviews.flatMap(nativeViews)
    }
    let root = FileManager.default.temporaryDirectory.appendingPathComponent(
      "mlxl3-html-ui-\(UUID())")
    let suite = "mlxl3.html-ui.\(UUID())"
    let prefs = UserDefaults(suiteName: suite)!
    // The header pixel regions below are measured on the Aurora layout (48 pt code header
    // under the MLXL3 reply header); the switch logic itself does not depend on the style.
    prefs.set(AppStyle.auroraASCII.rawValue, forKey: AppStyle.preferenceKey)
    defer {
      prefs.removePersistentDomain(forName: suite)
      try? FileManager.default.removeItem(at: root)
    }
    let studio = StudioModel(
      conversationFileURL: root.appendingPathComponent("history.json"), isPreview: true,
      preferences: prefs)
    for mode in [StudioMode.chat, .agent] {
      studio.selectMode(mode)
      let message = ChatMessage(role: .assistant, content: "", isStreaming: true)
      message.append(
        "```html\n<button>Example</button>\n```\n\n"
          + String(repeating: "Later content.\n\n", count: 2), phase: "answer")
      let host = NSHostingView(
        rootView: MessagesView(messages: [message]).environmentObject(studio).background(
          StudioTheme.canvas
        ).preferredColorScheme(.dark))
      let window = NSWindow(
        contentRect: NSRect(x: 0, y: 0, width: 800, height: 600), styleMask: [.titled],
        backing: .buffered, defer: false)
      window.contentView = host
      window.orderFront(nil)
      defer {
        window.contentView = nil
        window.orderOut(nil)
      }
      func scrollView(_ view: NSView) -> NSScrollView? {
        if let scroll = view as? NSScrollView { return scroll }
        return view.subviews.lazy.compactMap { scrollView($0) }.first
      }
      func snapshot(_ phase: String) async throws -> NSBitmapImageRep {
        for _ in 0..<3 {
          if let scroll = scrollView(host), let document = scroll.documentView {
            scroll.contentView.scroll(
              to: NSPoint(
                x: 0,
                y: document.isFlipped
                  ? 0 : max(0, document.bounds.height - scroll.contentView.bounds.height)))
            scroll.reflectScrolledClipView(scroll.contentView)
          }
          host.layoutSubtreeIfNeeded()
          try await Task.sleep(for: .milliseconds(50))
        }
        guard let bitmap = host.bitmapImageRepForCachingDisplay(in: host.bounds) else {
          preconditionFailure("HTML transcript did not render")
        }
        host.cacheDisplay(in: host.bounds, to: bitmap)
        require(
          !nativeViews(host).contains { $0 is WKWebView },
          "HTML preview ran without user action in \(mode)/\(phase)")
        if let path = ProcessInfo.processInfo.environment["MLXL3_HTML_UI_SNAPSHOTS"] {
          let folder = URL(fileURLWithPath: path)
          try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
          try bitmap.representation(using: .png, properties: [:])!.write(
            to: folder.appendingPathComponent("html-\(mode.rawValue)-\(phase).png"))
        }
        return bitmap
      }
      try await Task.sleep(for: .milliseconds(400))
      let streaming = try await snapshot("streaming")
      message.processing("Reading MCP results")
      let processing = try await snapshot("tool")
      require(
        changedHeaderPixels(streaming, processing) < 15,
        "HTML Preview control appeared during a subsequent tool round in \(mode)")
      message.finish(stats: nil, fallbackAnswer: nil, cacheContext: nil)
      let complete = try await snapshot("complete")
      require(
        changedHeaderPixels(processing, complete) > 30,
        "Completed HTML has no visible Code/Preview switch in \(mode)")
      message.fail("Interrupted")
      let failed = try await snapshot("interrupted")
      require(
        changedHeaderPixels(streaming, failed) < 15,
        "Interrupted HTML kept an executable Preview control in \(mode)")
    }
    let source = "const café = 'é 👩‍💻 e\u{301}';\n// 日本語 <tag> & literal\nconsole.log(café);\n"
    let codeHost = NSHostingView(
      rootView: CodeBlockView(language: "javascript", source: source, streaming: false)
        .environmentObject(studio).padding(24).background(StudioTheme.canvas).preferredColorScheme(
          .dark))
    let codeWindow = NSWindow(
      contentRect: NSRect(x: 40, y: 40, width: 800, height: 360), styleMask: [.titled],
      backing: .buffered, defer: false)
    codeWindow.contentView = codeHost
    codeWindow.orderFront(nil)
    defer {
      codeWindow.contentView = nil
      codeWindow.orderOut(nil)
    }
    var editor: NSTextView?
    for _ in 0..<40 {
      codeHost.layoutSubtreeIfNeeded()
      editor = nativeViews(codeHost).compactMap { $0 as? NSTextView }.first {
        $0.accessibilityIdentifier() == "studio.code-editor"
      }
      if editor != nil { break }
      try await Task.sleep(for: .milliseconds(50))
    }
    require(editor != nil, "Completed code has no native source viewer")
    require(
      editor!.string.utf8.elementsEqual(source.utf8), "Code viewer changed Unicode or line breaks")
    require(
      !editor!.isEditable && editor!.isSelectable, "Generated code is not read-only/selectable")
    let scroll = editor!.enclosingScrollView!
    require(
      scroll.rulersVisible && scroll.hasVerticalRuler && scroll.verticalRulerView != nil,
      "Completed code has no line numbers")
    require(
      scroll.clipsToBounds && scroll.layer?.masksToBounds == true,
      "Code gutter can bleed into the header")
    require(!nativeViews(codeHost).contains { $0 is WKWebView }, "Code-only block created WebKit")
    if let path = ProcessInfo.processInfo.environment["MLXL3_HTML_UI_SNAPSHOTS"] {
      let folder = URL(fileURLWithPath: path)
      try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
      let bitmap = codeHost.bitmapImageRepForCachingDisplay(in: codeHost.bounds)!
      codeHost.cacheDisplay(in: codeHost.bounds, to: bitmap)
      try bitmap.representation(using: .png, properties: [:])!.write(
        to: folder.appendingPathComponent("code-inline.png"))
    }
    print(
      "HTML/code controls passed: Chat/Agent header pixels and source-level lifecycle gates; exact Unicode read-only native source, clipped line numbers and no automatic WebKit"
    )
  }
  @MainActor private static func checkScroll() async throws {
    func require(_ condition: Bool, _ message: String) {
      if !condition {
        FileHandle.standardError.write(Data((message + "\n").utf8))
        preconditionFailure(message)
      }
    }
    let message = ChatMessage(
      role: .assistant,
      content: String(
        repeating: "A paragraph with enough words to wrap onto another line.\n\n", count: 40),
      isStreaming: true)
    let root = FileManager.default.temporaryDirectory.appendingPathComponent(
      "mlxl3-scroll-" + UUID().uuidString)
    let suite = "io.mlxl3.scroll-check." + UUID().uuidString
    let prefs = UserDefaults(suiteName: suite)!
    defer {
      prefs.removePersistentDomain(forName: suite)
      try? FileManager.default.removeItem(at: root)
    }
    let studio = StudioModel(
      conversationFileURL: root.appendingPathComponent("history.json"), isPreview: true,
      preferences: prefs)
    let host = NSHostingView(
      rootView: MessagesView(messages: [message]).environmentObject(studio).background(
        StudioTheme.canvas
      ).preferredColorScheme(.dark))
    let window = NSWindow(
      contentRect: NSRect(x: 80, y: 80, width: 700, height: 400),
      styleMask: [.titled], backing: .buffered, defer: false)
    window.contentView = host
    window.makeKeyAndOrderFront(nil)
    defer { window.orderOut(nil) }
    func scrollView(_ view: NSView) -> NSScrollView? {
      if let scroll = view as? NSScrollView { return scroll }
      return view.subviews.lazy.compactMap { scrollView($0) }.first
    }
    try await Task.sleep(for: .milliseconds(500))
    guard let scroll = scrollView(host), let document = scroll.documentView else {
      FileHandle.standardError.write(Data("Transcript did not create a native scroll view\n".utf8))
      preconditionFailure("Transcript did not create a native scroll view")
    }
    func offset() -> CGFloat { scroll.contentView.bounds.minY }
    func distance() -> CGFloat {
      document.isFlipped
        ? document.bounds.maxY - scroll.contentView.bounds.maxY : scroll.contentView.bounds.minY
    }
    for _ in 0..<200 {
      host.layoutSubtreeIfNeeded()
      if document.bounds.height > scroll.contentView.bounds.height + 100 && abs(distance()) < 30 {
        break
      }
      try await Task.sleep(for: .milliseconds(10))
    }
    // The bottom marker carries the transcript's bottom margin.
    require(abs(distance()) < 30, "Initial transcript is not at the bottom: \(distance())")
    func top() -> CGFloat {
      document.isFlipped
        ? scroll.contentView.bounds.minY : document.bounds.height - scroll.contentView.bounds.maxY
    }
    let before = top()
    message.append("\n\nA new paragraph.\n\nAnother new paragraph.\n\n", phase: "answer")
    var positions: [CGFloat] = []
    for _ in 0..<35 {
      try await Task.sleep(for: .milliseconds(10))
      host.layoutSubtreeIfNeeded()
      positions.append(top())
    }
    // Growth is pinned natively: the view follows without ever stepping back up (the old
    // animated scrollTo showed the target for a frame, then slid from the previous offset).
    require(top() - before > 10, "Scroll did not follow appended text: delta=\(top() - before)")
    require(
      zip([before] + positions, positions).allSatisfy { $1 >= $0 - 1 },
      "Scroll moved back up while following: positions=\(positions)")
    require(abs(distance()) < 30, "Scroll missed the final prepared height: \(distance())")

    var visibleFrames = 0
    func requireVisible(_ label: String) throws {
      host.layoutSubtreeIfNeeded()
      guard let bitmap = host.bitmapImageRepForCachingDisplay(in: host.bounds) else {
        preconditionFailure("No streaming viewport bitmap")
      }
      host.cacheDisplay(in: host.bounds, to: bitmap)
      var foreground = 0
      for y in stride(from: bitmap.pixelsHigh / 5, to: bitmap.pixelsHigh * 3 / 4, by: 3) {
        for x in stride(from: bitmap.pixelsWide / 8, to: bitmap.pixelsWide * 7 / 8, by: 3) {
          if let color = bitmap.colorAt(x: x, y: y)?.usingColorSpace(.deviceRGB),
            color.redComponent + color.greenComponent + color.blueComponent > 1.8
          {
            foreground += 1
          }
        }
      }
      if let folder = ProcessInfo.processInfo.environment["MLXL3_STREAM_UI_SNAPSHOTS"],
        foreground < 40 || label == "complete"
      {
        let directory = URL(fileURLWithPath: folder)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        try bitmap.representation(using: .png, properties: [:])!.write(
          to: directory.appendingPathComponent("stream-\(label).png"))
      }
      require(
        foreground >= 40,
        "Streamed text disappeared at \(label): pixels=\(foreground), bottom=\(distance()), height=\(document.bounds.height)"
      )
      visibleFrames += 1
    }
    for index in 0..<40 {
      let text =
        "Paragraph \(index): words remain visible while the response grows. **Bold** and `inline code` must stay painted.\n\n"
      message.append(String(repeating: text, count: 3), phase: "answer")
      try await Task.sleep(for: .milliseconds(150))
      try requireVisible("prose-\(index)")
    }
    message.append("\n```javascript\n", phase: "answer")
    for index in 0..<40 {
      message.append(
        String(repeating: "const visible\(index) = 'paint this growing source';\n", count: 8),
        phase: "answer")
      try await Task.sleep(for: .milliseconds(150))
      try requireVisible("code-\(index)")
    }
    message.append("```\n\nThe answer is complete and remains visible.\n\n", phase: "answer")
    message.finish(stats: nil, fallbackAnswer: nil, cacheContext: nil)
    try await Task.sleep(for: .milliseconds(500))
    try requireVisible("complete")
    print(
      "Streaming visibility passed: \(visibleFrames) native viewport frames across long prose, growing code and completion"
    )

    var follow = StreamingScrollState()
    require(follow.shouldFollow, "Initial follow state")
    follow.proximityChanged(false)
    require(follow.shouldFollow, "Automatic content growth must not suspend following")
    follow.phaseChanged(.animating)
    follow.proximityChanged(false)
    require(follow.shouldFollow, "Programmatic scrolling must keep following new content")
    follow.phaseChanged(.tracking)
    require(!follow.shouldFollow, "Tracking must suspend follow before a drag")
    follow.phaseChanged(.interacting)
    follow.proximityChanged(false)
    follow.phaseChanged(.decelerating)
    require(!follow.shouldFollow, "Deceleration must suspend follow")
    follow.phaseChanged(.idle)
    follow.proximityChanged(false)
    require(!follow.shouldFollow, "Reading older messages must persist after the gesture")
    follow.proximityChanged(true)
    follow.phaseChanged(.animating)
    require(follow.shouldFollow, "Returning to bottom must resume follow")
    print(
      "Scroll checks passed: native initial/final anchor and monotonic pinned follow; production state transitions for tracking/drag/deceleration/reading/resume"
    )
  }

  fileprivate static func recognizedCPU(_ image: CGImage) throws -> String {
    let request = VNRecognizeTextRequest()
    request.recognitionLevel = .accurate
    request.recognitionLanguages = ["en-US"]
    request.usesLanguageCorrection = false
    let stages = try request.supportedComputeStageDevices
    guard !stages.isEmpty else {
      throw NSError(
        domain: "MLXL3LongVisibility", code: 2,
        userInfo: [
          NSLocalizedDescriptionKey:
            "Vision supplied no compute stages; CPU-only OCR not established"
        ])
    }
    for (stage, devices) in stages {
      guard
        let cpu = devices.first(where: {
          if case .cpu = $0 { return true }
          return false
        })
      else {
        throw NSError(
          domain: "MLXL3LongVisibility", code: 2,
          userInfo: [NSLocalizedDescriptionKey: "OCR stage has no CPU device: \(stage)"])
      }
      request.setComputeDevice(cpu, for: stage)
    }
    try VNImageRequestHandler(cgImage: image, options: [:]).perform([request])
    return (request.results ?? []).compactMap { $0.topCandidates(1).first?.string }.joined(
      separator: " ")
  }

  /// The whole capture, then its lower half again: on a page of dense monospace
  /// text Vision can drop a line, often the last. The tail sits at the bottom of
  /// the pinned view, so the marker still has to be painted inside this capture.
  fileprivate static func recognizedTailCPU(_ image: CGImage) throws -> String {
    let half = image.height / 2
    guard let lower = image.cropping(to: CGRect(x: 0, y: half, width: image.width, height: image.height - half))
    else { return try recognizedCPU(image) }
    return try recognizedCPU(image) + " " + recognizedCPU(lower)
  }

  @MainActor private static func checkLongVisibility() async throws {
    func report(_ text: String) {
      FileHandle.standardError.write(Data(("Long visibility: " + text + "\n").utf8))
    }
    func require(_ condition: Bool, _ message: String) throws {
      guard condition else {
        report("FAIL " + message)
        throw NSError(
          domain: "MLXL3LongVisibility", code: 1, userInfo: [NSLocalizedDescriptionKey: message])
      }
    }
    let requireOnscreen = CommandLine.arguments.contains("--require-onscreen")
    report(
      requireOnscreen
        ? "DOMAIN physical onscreen capture required"
        : "DOMAIN native bitmap/OCR only; physical display is not validated")
    let root = FileManager.default.temporaryDirectory.appendingPathComponent(
      "mlxl3-long-visibility-\(UUID())")
    let suite = "io.mlxl3.long-visibility.\(UUID())"
    let prefs = UserDefaults(suiteName: suite)!
    defer {
      prefs.removePersistentDomain(forName: suite)
      try? FileManager.default.removeItem(at: root)
    }
    let studio = StudioModel(
      conversationFileURL: root.appendingPathComponent("history.json"),
      isPreview: true, preferences: prefs)
    let previous = ChatMessage(role: .assistant, content: "Previous answer remains in history.")
    let message = ChatMessage(role: .assistant, content: "", isStreaming: true)
    let host = NSHostingView(
      rootView: MessagesView(messages: [previous, message])
        .environmentObject(studio).background(StudioTheme.canvas).preferredColorScheme(.dark))
    host.sizingOptions = []
    host.frame = NSRect(x: 0, y: 0, width: 900, height: 700)
    host.autoresizingMask = [.width, .height]
    let window = LongVisibilityWindow(
      contentRect: NSRect(x: 50, y: 50, width: 900, height: 700),
      styleMask: [.titled, .resizable], backing: .buffered, defer: false)
    window.preservesBitmapViewport = !requireOnscreen
    window.level = requireOnscreen ? .statusBar : .normal
    window.ignoresMouseEvents = !requireOnscreen
    window.collectionBehavior = [.canJoinAllSpaces, .fullScreenAuxiliary]
    window.hidesOnDeactivate = false
    window.title = "MLXL3 Long Visibility Check"
    window.contentView = host
    window.setContentSize(NSSize(width: 900, height: 700))
    if requireOnscreen {
      NSApp.activate()
      window.makeKeyAndOrderFront(nil)
    } else {
      // A bitmap capture needs a logically visible window, not keyboard focus.
      // Keep user gestures and window management out of this fixed-size fixture.
      window.orderBack(nil)
    }
    defer {
      window.contentView = nil
      window.orderOut(nil)
    }
    func nativeScroll(_ view: NSView) -> NSScrollView? {
      if let scroll = view as? NSScrollView { return scroll }
      return view.subviews.lazy.compactMap { nativeScroll($0) }.first
    }
    func normalized(_ text: String) -> String { String(text.lowercased().filter(\.isLetter)) }
    func presentationDetails(_ label: String) {
      report(
        "PRESENTATION \(label): windowFrame=\(window.frame), hostBounds=\(host.bounds), screen=\(String(describing: window.screen?.frame)), appActive=\(NSApp.isActive), visible=\(window.isVisible), occlusion=\(window.occlusionState.rawValue)"
      )
    }
    presentationDetails("setup")
    func unavailableOnscreen(_ label: String) throws {
      presentationDetails("unavailable-\(label)")
      let reason =
        "UNAVAILABLE physical onscreen verification at \(label); compositor presentation was not established"
      report(reason)
      throw NSError(
        domain: "MLXL3LongVisibility", code: 4,
        userInfo: [NSLocalizedDescriptionKey: reason])
    }
    func ensurePresented(_ label: String) async throws {
      guard requireOnscreen else {
        try require(window.isVisible, "Native bitmap window is logically hidden at \(label)")
        return
      }
      guard !window.isVisible || !window.occlusionState.contains(.visible) else { return }
      presentationDetails("recovery-\(label)")
      NSApp.activate()
      window.makeKeyAndOrderFront(nil)
      window.orderFrontRegardless()
      for _ in 0..<25 {
        if window.isVisible && window.occlusionState.contains(.visible) {
          report("PRESENTATION READY \(label)")
          return
        }
        try await Task.sleep(for: .milliseconds(100))
      }
      try unavailableOnscreen("bounded-presentation-\(label)")
    }
    try await ensurePresented("setup")
    var frames = 0
    var firstMisses = 0
    var bitmapCaptures = 0
    var physicalCaptures = 0
    var expectedViewport = NSSize(width: 900, height: 700)
    @MainActor func checkFrame(_ label: String, marker: String, save: Bool = false) async throws {
      @MainActor func capture() throws -> (
        bitmap: NSBitmapImageRep, image: CGImage, ink: Int, height: CGFloat, offset: CGFloat,
        onscreen: Bool
      ) {
        host.layoutSubtreeIfNeeded()
        let physicalBefore = window.isVisible && window.occlusionState.contains(.visible)
        if requireOnscreen && !physicalBefore { try unavailableOnscreen("before-capture-\(label)") }
        try require(
          window.isVisible && host.bounds.size == expectedViewport,
          "Native bitmap window is hidden or has invalid viewport at \(label): \(host.bounds)")
        guard let bitmap = host.bitmapImageRepForCachingDisplay(in: host.bounds) else {
          throw NSError(
            domain: "MLXL3LongVisibility", code: 3,
            userInfo: [NSLocalizedDescriptionKey: "No viewport bitmap at \(label)"])
        }
        host.cacheDisplay(in: host.bounds, to: bitmap)
        let physicalAfter = window.isVisible && window.occlusionState.contains(.visible)
        if requireOnscreen && !physicalAfter { try unavailableOnscreen("after-capture-\(label)") }
        try require(
          window.isVisible && host.bounds.size == expectedViewport,
          "Native bitmap viewport changed during capture at \(label): \(host.bounds)")
        let onscreen = physicalBefore && physicalAfter
        bitmapCaptures += 1
        if onscreen { physicalCaptures += 1 }
        let outer = nativeScroll(host)
        let height = outer?.documentView?.bounds.height ?? 0
        let offset = outer?.contentView.bounds.minY ?? 0
        var ink = 0
        for y in stride(from: bitmap.pixelsHigh / 5, to: bitmap.pixelsHigh * 9 / 10, by: 3) {
          for x in stride(from: bitmap.pixelsWide / 12, to: bitmap.pixelsWide * 11 / 12, by: 3) {
            if let color = bitmap.colorAt(x: x, y: y)?.usingColorSpace(.sRGB),
              color.redComponent + color.greenComponent + color.blueComponent > 1.15
            {
              ink += 1
            }
          }
        }
        return (bitmap, bitmap.cgImage!, ink, height, offset, onscreen)
      }
      @MainActor func saveBitmap(_ bitmap: NSBitmapImageRep, suffix: String) throws {
        guard let folder = ProcessInfo.processInfo.environment["MLXL3_STREAM_UI_SNAPSHOTS"] else {
          return
        }
        let directory = URL(fileURLWithPath: folder)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        try bitmap.representation(using: .png, properties: [:])!.write(
          to: directory.appendingPathComponent("long-\(label)-\(suffix).png"))
      }
      try await ensurePresented(label)
      try await Task.sleep(for: .milliseconds(350))
      // AppKit captures stay immutable on MainActor. Only scalar Sendable
      // values enter the short-circuit autoclosures; they must not capture a
      // mutable tuple that also owns an NSBitmapImageRep.
      let firstSnapshot = try capture()
      let firstInk = firstSnapshot.ink
      let firstImage = firstSnapshot.image
      let firstText = try await Task.detached(priority: .utility) {
        try Self.recognizedTailCPU(firstImage)
      }.value
      let firstFound = normalized(firstText).contains(normalized(marker))
      report(
        "\(label) first thinking=\(message.thinking.utf8.count)B answer=\(message.content.utf8.count)B ink=\(firstInk) marker=\(firstFound) onscreen=\(firstSnapshot.onscreen) documentHeight=\(firstSnapshot.height) offset=\(firstSnapshot.offset)"
      )
      if !firstFound || firstInk < 40 {
        firstMisses += 1
        report("FIRST MISS \(label): expected=\(marker); OCR=\(firstText)")
        try saveBitmap(firstSnapshot.bitmap, suffix: "first-miss")
        // Let native layout and scroll animations run without the OCR observer blocking the main actor.
        try await Task.sleep(for: .seconds(2))
        let settledSnapshot = try capture()
        let settledInk = settledSnapshot.ink
        let settledImage = settledSnapshot.image
        let settledText = try await Task.detached(priority: .utility) {
          try Self.recognizedTailCPU(settledImage)
        }.value
        let settledFound = normalized(settledText).contains(normalized(marker))
        let recovered = settledFound && settledInk >= 40
        report(
          "\(label) settled ink=\(settledInk) marker=\(settledFound) onscreen=\(settledSnapshot.onscreen) documentHeight=\(settledSnapshot.height) offset=\(settledSnapshot.offset)"
        )
        try saveBitmap(
          settledSnapshot.bitmap, suffix: recovered ? "settled-recovery" : "settled-failure")
        try require(
          recovered,
          "Visible tail persistently missing at \(label): expected=\(marker); OCR=\(settledText); ink=\(settledInk), height=\(settledSnapshot.height), offset=\(settledSnapshot.offset)"
        )
      } else {
        if save { try saveBitmap(firstSnapshot.bitmap, suffix: "first") }
        try require(
          firstInk >= 40 && firstFound,
          "Visible tail persistently missing at \(label): expected=\(marker); OCR=\(firstText); ink=\(firstInk), height=\(firstSnapshot.height), offset=\(firstSnapshot.offset)"
        )
      }
      frames += 1
    }
    let checkpoints = ["ALPHA", "BRAVO", "CHARLIE", "DELTA", "ECHO", "FOXTROT", "GOLF", "HOTEL"]
    func repeated(_ line: String) -> String {
      String(repeating: line, count: max(1, 16_384 / line.utf8.count))
    }
    // Flat paragraphs deliberately cross the previous 16 KiB line/chunk boundary.
    for checkpoint in checkpoints {
      let marker = "VISIBLE THINKING \(checkpoint)"
      message.append(
        repeated("Reasoning through a long project, preserving every visible word. ") + marker
          + " ", phase: "thinking")
      try await checkFrame(
        "thinking-\(checkpoint.lowercased())", marker: marker, save: checkpoint == "HOTEL")
    }
    try require(
      message.thinking.utf8.count >= 120_000, "Thinking stress never reached the declared size")
    message.append("Beginning the answer. ", phase: "answer")
    for checkpoint in checkpoints {
      let marker = "VISIBLE ANSWER \(checkpoint)"
      message.append(
        repeated(
          "The normal answer keeps its complete explanation readable as the document becomes very long. "
        ) + marker + " ", phase: "answer")
      try await checkFrame(
        "answer-\(checkpoint.lowercased())", marker: marker, save: checkpoint == "HOTEL")
    }
    message.append("\n\n```javascript\n// ", phase: "answer")
    for checkpoint in checkpoints {
      // A checkpoint must stay on one visual line. Vision can interleave unrelated
      // columns between words of a wrapped marker on the hosted Mac.
      let marker = "CODE\(checkpoint)"
      try require(!message.content.contains(marker), "Reused code checkpoint \(marker)")
      message.append(
        repeated("Long generated source remains painted with exact content and stable scrolling. ")
          + marker + " ", phase: "answer")
      try await checkFrame(
        "code-\(checkpoint.lowercased())", marker: marker, save: checkpoint == "HOTEL")
    }
    message.append("\n```\n\nVISIBLE BEFORE TOOL CHECKPOINT\n\n", phase: "answer")
    try await checkFrame("before-tool", marker: "VISIBLE BEFORE TOOL CHECKPOINT")
    message.startTool(
      id: "visibility-tool", serverName: "Disposable fixture", toolName: "VISIBLE TOOL CHECKPOINT")
    try await checkFrame("tool-running", marker: "VISIBLE TOOL CHECKPOINT")
    message.finishTool(id: "visibility-tool", result: "Fixture action complete", isError: false)
    message.processing("VISIBLE PROCESSING CHECKPOINT")
    try await checkFrame("processing", marker: "VISIBLE PROCESSING CHECKPOINT")
    message.append("VISIBLE FINAL CHECKPOINT\n\n", phase: "answer")
    message.finish(stats: nil, fallbackAnswer: nil, cacheContext: nil)
    try await checkFrame("complete", marker: "VISIBLE FINAL CHECKPOINT", save: true)
    try require(
      message.content.utf8.count >= 250_000 && message.toolActivities.first?.state == .complete,
      "Long answer/tool fixture did not reach the declared boundary")
    expectedViewport = NSSize(width: 640, height: 520)
    window.setContentSize(expectedViewport)
    try await checkFrame("narrow", marker: "VISIBLE FINAL CHECKPOINT")
    expectedViewport = NSSize(width: 900, height: 700)
    window.setContentSize(expectedViewport)
    try await checkFrame("wide", marker: "VISIBLE FINAL CHECKPOINT")
    report(
      "PASS domain=\(requireOnscreen ? "physical-onscreen" : "native-bitmap-only") checks=\(frames), bitmapCaptures=\(bitmapCaptures), physicalCaptures=\(physicalCaptures), initial misses=\(firstMisses) preserved, >120KiB thinking + >250KiB answer, tool/completion/resize, detached OCR CPU only"
    )
  }

  @MainActor private static func checkFade() {
    var state = TokenFadeState()
    state.update("abc", at: 0, animated: true)
    state.update("abcdef", at: 0.05, animated: true)
    precondition(state.batches.map(\.count) == [3, 3])
    precondition(
      state.batches.map(\.started) == [0, 0.05], "New fragment restarted the previous fade")
    precondition(abs(state.batches[0].opacity(at: 0.09) - 0.7875) < 1e-12)
    precondition(state.batches[0].opacity(at: 0.12) == 1)
    precondition(state.batches[1].opacity(at: 0.12) < 1)
    precondition(state.batches[1].opacity(at: 0.18) == 1)
    let late = TokenFadeState.Batch(count: 1, started: 12_345_678)
    precondition(
      late.opacity(at: late.started + TokenFadeState.duration) == 1,
      "Clock rounding left the finished renderer on its slow path")
    state.update("abcdef!", at: 0.2, animated: true)
    precondition(state.batches.map(\.count) == [1], "Expired fragments were kept")
    state.update("replacement", at: 0.21, animated: true)
    precondition(state.batches.isEmpty, "Replacement animated unrelated old text")
    state.update("", at: 0.22, animated: true)
    precondition(state.batches.isEmpty)
    state.update("no motion", at: 0.23, animated: false)
    precondition(state.batches.isEmpty)
    state.update("no motion!", at: 0.24, animated: true)
    precondition(state.batches.map(\.count) == [1])

    var cases = 0
    for first in [0, 1, 63, 64, 65, 128] {
      for second in 0...130 {
        var bounded = TokenFadeState()
        bounded.update(String(repeating: "a", count: first), at: 0, animated: true)
        bounded.update(String(repeating: "a", count: first + second), at: 0.01, animated: true)
        precondition(bounded.batches.reduce(0) { $0 + $1.count } == min(64, first + second))
        precondition(bounded.batches.allSatisfy { $0.count > 0 })
        for batch in bounded.batches {
          let samples = (-1...20).map { batch.opacity(at: Double($0) / 100) }
          precondition(samples.allSatisfy { $0 >= 0.15 && $0 <= 1 && $0.isFinite })
          precondition(zip(samples, samples.dropFirst()).allSatisfy { $0 <= $1 })
        }
        cases += 1
      }
    }
    var unicode = TokenFadeState()
    var source = ""
    for (index, fragment) in ["e", "\u{301}", "👩", "‍", "💻", "🇫", "🇷", "\r", "\n"].enumerated() {
      source += fragment
      unicode.update(source, at: Double(index) / 1_000, animated: true)
      precondition(unicode.batches.reduce(0) { $0 + $1.count } <= 64)
    }

    func pixels<V: View>(_ view: V) -> (Int, Int, [UInt8]) {
      let renderer = ImageRenderer(
        content: view.font(.system(size: 18)).foregroundStyle(.white)
          .frame(width: 320, alignment: .leading).frame(minHeight: 1)
          .fixedSize(horizontal: false, vertical: true)
          .background(.black))
      renderer.scale = 1
      guard let image = renderer.cgImage else {
        FileHandle.standardError.write(Data("ImageRenderer returned no image\n".utf8))
        preconditionFailure("Missing native drawing")
      }
      var bytes = [UInt8](repeating: 0, count: image.width * image.height * 4)
      let context = CGContext(
        data: &bytes, width: image.width, height: image.height,
        bitsPerComponent: 8, bytesPerRow: image.width * 4, space: CGColorSpaceCreateDeviceRGB(),
        bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue)!
      context.draw(image, in: CGRect(x: 0, y: 0, width: image.width, height: image.height))
      return (image.width, image.height, bytes)
    }
    let texts: [Text] = [
      Text(
        "A long paragraph with words and a newly arriving suffix. "
          + String(repeating: "abc fi 👩‍💻 e\u{301} ", count: 12)),
      Text("Italic ffi AV e\u{301} 👩‍💻 العربية עברית 中文").italic(),
      Text(
        "\(Text("let value = ").foregroundColor(.orange))\(Text("\"hello 👋\"\n// suffix").foregroundColor(.green))"
      ),
      Text(
        try! AttributedString(
          markdown: "**Bold** and *italic* and `code` with [link](https://example.com).")),
      Text(""), Text("x"), Text("👩‍💻"),
    ]
    var images = 0
    func compare(_ actual: (Int, Int, [UInt8]), _ expected: (Int, Int, [UInt8]), label: String) {
      precondition(actual.0 == expected.0 && actual.1 == expected.1)
      let differences = zip(actual.2, expected.2).map { abs(Int($0) - Int($1)) }
      let changed = differences.filter { $0 > 2 }.count
      if (differences.max() ?? 0) > 32 || Double(changed) > Double(differences.count) * 0.005 {
        FileHandle.standardError.write(
          Data(
            "Drawing mismatch \(label) max=\(differences.max() ?? 0) changed=\(changed)/\(differences.count)\n"
              .utf8))
        preconditionFailure("Grouped drawing changed opacity or glyph placement")
      }
    }
    for text in texts {
      for opacity in [0.15, 0.5, 1.0] {
        let time = (opacity - 0.15) / 0.85 * TokenFadeState.duration
        let actual = pixels(
          text.textRenderer(
            TokenFadeRenderer(
              batches: [.init(count: 10_000, started: 0)], time: time)))
        compare(actual, pixels(text.opacity(opacity)), label: "native opacity=\(opacity)")
        images += 1
      }
    }
    for text in [
      Text(String(repeating: "ABCDE 12345\n", count: 12)).monospaced(), Text(""), Text("x"),
    ] {
      for count in [1, 3, 63, 64] {
        for opacity in [0.15, 0.5, 1.0] {
          let batch = TokenFadeState.Batch(count: count, started: 0)
          let time = (opacity - 0.15) / 0.85 * TokenFadeState.duration
          let actual = pixels(text.textRenderer(TokenFadeRenderer(batches: [batch], time: time)))
          let expected = pixels(text.textRenderer(ReferenceFadeRenderer(tails: [(count, opacity)])))
          compare(actual, expected, label: "suffix count=\(count) opacity=\(opacity)")
          images += 1
        }
      }
    }
    for length in [0, 1, 2, 5, 8, 80] {
      let text = Text(String(repeating: "X", count: length)).monospaced()
      let actual = pixels(
        text.textRenderer(
          TokenFadeRenderer(
            batches: [.init(count: 3, started: 0), .init(count: 2, started: 0.08)], time: 0.09)))
      let expected = pixels(
        text.textRenderer(
          ReferenceFadeRenderer(
            tails: [(3, 0.7875), (2, 0.22083333333333333)])))
      compare(actual, expected, label: "overlapping fragment ages length=\(length)")
      images += 1
    }
    print(
      "Token fade checks passed: continuous ages, replacement/motion, \(cases) bounded append cases, Unicode and \(images) native drawing comparisons"
    )
  }

  private static func description(_ blocks: [MarkdownBlock]) -> [String] {
    blocks.map { block in
      let value: String
      switch block.kind {
      case .paragraph(let text): value = "paragraph:\(text)"
      case .heading(let level, let text): value = "heading:\(level):\(text)"
      case .unordered(let indent, let text): value = "unordered:\(indent):\(text)"
      case .ordered(let indent, let number, let text): value = "ordered:\(indent):\(number):\(text)"
      case .quote(let text): value = "quote:\(text)"
      case .code(let language, let text): value = "code:\(language ?? ""):\(text)"
      case .math(let text): value = "math:\(text)"
      case .table(let header, let alignments, let rows):
        value = "table:\(header):\(alignments):\(rows)"
      case .rule: value = "rule"
      }
      return "\(block.id):\(value)"
    }
  }

  @MainActor static func main() {
    _ = NSApplication.shared
    NSApp.setActivationPolicy(.regular)
    if !CommandLine.arguments.contains("--check-long-visibility") || CommandLine.arguments.contains("--require-onscreen") {
      NSApp.activate()
    }
    Task { @MainActor in
      do {
        try await runChecks()
        NSApp.terminate(nil)
      } catch {
        FileHandle.standardError.write(Data((String(describing: error) + "\n").utf8))
        exit(1)
      }
    }
    NSApp.run()
  }

  /// A long reply streamed below earlier long replies must keep the viewport at the bottom:
  /// no upward jump while the transcript grows, and no gap larger than one batch of text.
  @MainActor private static func checkScrollFollowStability(exchanges: Int) async throws {
    func require(_ condition: Bool, _ message: String) {
      if !condition {
        FileHandle.standardError.write(Data((message + "\n").utf8))
        preconditionFailure(message)
      }
    }
    func reply(_ index: Int) -> String {
      var text = "## Earlier answer \(index)\n\n"
      for paragraph in 0..<14 {
        text += "Paragraph \(paragraph) of answer \(index) explains a detail in enough words to wrap onto several lines of the transcript. "
        text += String(repeating: "More context follows here. ", count: paragraph % 4 + 2) + "\n\n"
        if paragraph % 5 == 2 {
          text += "```swift\n" + (0..<(8 + paragraph)).map { "let value\($0) = compute(\($0)) // line" }.joined(separator: "\n") + "\n```\n\n"
        }
        if paragraph % 5 == 4 { text += "- first point\n- second point with **bold** text\n- third point\n\n" }
      }
      return text
    }
    var transcript: [ChatMessage] = []
    for index in 0..<exchanges {
      transcript.append(ChatMessage(role: .user, content: "Question \(index): explain it in detail."))
      transcript.append(ChatMessage(role: .assistant, content: reply(index)))
    }
    transcript.append(ChatMessage(role: .user, content: "Write a long answer with code."))
    let live = ChatMessage(role: .assistant, content: "", isStreaming: true)
    transcript.append(live)
    let root = FileManager.default.temporaryDirectory.appendingPathComponent(
      "mlxl3-scroll-follow-" + UUID().uuidString)
    let suite = "io.mlxl3.scroll-follow-check." + UUID().uuidString
    let prefs = UserDefaults(suiteName: suite)!
    defer {
      prefs.removePersistentDomain(forName: suite)
      try? FileManager.default.removeItem(at: root)
    }
    let studio = StudioModel(
      conversationFileURL: root.appendingPathComponent("history.json"), isPreview: true,
      preferences: prefs)
    let host = NSHostingView(
      rootView: MessagesView(messages: transcript).environmentObject(studio).background(
        StudioTheme.canvas
      ).preferredColorScheme(.dark))
    let window = NSWindow(
      contentRect: NSRect(x: 80, y: 80, width: 760, height: 560),
      styleMask: [.titled], backing: .buffered, defer: false)
    window.contentView = host
    window.makeKeyAndOrderFront(nil)
    NSApp.activate()
    defer { window.orderOut(nil) }
    func scrollView(_ view: NSView) -> NSScrollView? {
      if let scroll = view as? NSScrollView { return scroll }
      return view.subviews.lazy.compactMap { scrollView($0) }.first
    }
    try await Task.sleep(for: .milliseconds(600))
    guard let scroll = scrollView(host), let document = scroll.documentView else {
      preconditionFailure("Transcript did not create a native scroll view")
    }
    struct Sample { let time: Double; let top: CGFloat; let gap: CGFloat; let height: CGFloat; let phase: String }
    var samples: [Sample] = []
    var phase = "idle"
    let clock = ContinuousClock.now
    func record() {
      let clip = scroll.contentView.bounds
      let height = document.bounds.height
      let top = document.isFlipped ? clip.minY : height - clip.maxY
      let gap = document.isFlipped ? document.bounds.maxY - clip.maxY : clip.minY
      let elapsed = ContinuousClock.now - clock
      samples.append(Sample(
        time: Double(elapsed.components.seconds) + Double(elapsed.components.attoseconds) / 1e18,
        top: top, gap: gap, height: height, phase: phase))
    }
    let sampler = Task { @MainActor in
      while !Task.isCancelled {
        record()
        try? await Task.sleep(for: .milliseconds(4))
      }
    }
    // Batches every 50 ms, as the bridge coalesces deltas.
    func stream(_ text: String, phase name: String, chunk: Int) async throws {
      phase = name
      var rest = Substring(text)
      while !rest.isEmpty {
        let piece = rest.prefix(chunk)
        rest = rest.dropFirst(piece.count)
        live.append(String(piece), phase: name == "thinking" ? "thinking" : "answer")
        try await Task.sleep(for: .milliseconds(50))
      }
    }
    try await stream(
      (0..<30).map { "Thinking step \($0): weigh the options and check the constraints carefully. " }
        .joined(), phase: "thinking", chunk: 70)
    var prose = ""
    for index in 0..<26 {
      prose += "Paragraph \(index) of the live answer keeps growing with **bold** words, `inline code` and enough text to wrap. "
      prose += String(repeating: "The model keeps writing more detail. ", count: index % 3 + 1) + "\n\n"
      if index % 6 == 3 { prose += "1. A numbered step\n2. Another step\n3. A final step\n\n" }
    }
    try await stream(prose, phase: "prose", chunk: 110)
    let code = "```python\n" + (0..<90).map { "result_\($0) = transform(data, factor=\($0)) # streamed line" }.joined(separator: "\n") + "\n```\n\nDone: the code above is complete.\n\n"
    try await stream(code, phase: "code", chunk: 120)
    try await stream(prose, phase: "tail", chunk: 110)
    phase = "finish"
    live.finish(stats: nil, fallbackAnswer: nil, cacheContext: nil)
    try await Task.sleep(for: .milliseconds(700))
    sampler.cancel()
    record()

    // Upward jumps: the offset falls although the document did not shrink by as much.
    var jumps: [String] = []
    var reversals = 0
    var previousDirection = 0
    for (before, after) in zip(samples, samples.dropFirst()) where before.phase != "idle" {
      let moved = after.top - before.top
      let shrank = min(0, after.height - before.height)
      if moved < -24 && moved < shrank - 24 {
        jumps.append(
          "\(after.phase)@\(String(format: "%.3f", after.time)) top \(Int(before.top))→\(Int(after.top)) height \(Int(before.height))→\(Int(after.height))")
      }
      let direction = moved > 2 ? 1 : moved < -2 ? -1 : 0
      if direction != 0 {
        if previousDirection != 0 && direction != previousDirection { reversals += 1 }
        previousDirection = direction
      }
    }
    let streaming = samples.filter { $0.phase != "idle" && $0.phase != "finish" }
    let worstGap = streaming.map(\.gap).max() ?? 0
    let final = samples.last!
    let summary =
      "samples=\(samples.count) jumps=\(jumps.count) reversals=\(reversals) worstGap=\(Int(worstGap)) finalGap=\(Int(final.gap)) height=\(Int(final.height))"
    print("Scroll follow (\(transcript.count) messages): " + summary)
    if let path = ProcessInfo.processInfo.environment["MLXL3_SCROLL_FOLLOW_TRACE"].map({ "\($0)-\(exchanges).tsv" }) {
      let lines = samples.map {
        "\(String(format: "%.4f", $0.time))\t\($0.phase)\t\(Int($0.top))\t\(Int($0.gap))\t\(Int($0.height))"
      }
      try ("time\tphase\ttop\tgap\theight\n" + lines.joined(separator: "\n") + "\n")
        .write(toFile: path, atomically: true, encoding: .utf8)
    }
    require(jumps.isEmpty, "Streaming scroll jumped up \(jumps.count) times: \(jumps.prefix(12))")
    require(worstGap < 400, "Streaming scroll fell behind the bottom: \(summary)")
    require(abs(final.gap) < 30, "Completed reply is not at the bottom: \(summary)")
  }

  /// Full-screen code and preview: the production presenter shows the right content, one
  /// window at a time, and closing it removes the page and runs `onClose` exactly once.
  @MainActor private static func checkCodeFullscreen() async throws {
    func require(_ condition: Bool, _ message: String) {
      if !condition {
        FileHandle.standardError.write(Data(("Code fullscreen: " + message + "\n").utf8))
        preconditionFailure(message)
      }
    }
    func nativeViews(_ view: NSView) -> [NSView] { [view] + view.subviews.flatMap(nativeViews) }
    func snapshot(_ view: NSView, _ name: String) throws {
      guard let path = ProcessInfo.processInfo.environment["MLXL3_HTML_UI_SNAPSHOTS"] else { return }
      let folder = URL(fileURLWithPath: path)
      try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
      view.layoutSubtreeIfNeeded()
      guard let bitmap = view.bitmapImageRepForCachingDisplay(in: view.bounds) else { return }
      view.cacheDisplay(in: view.bounds, to: bitmap)
      try bitmap.representation(using: .png, properties: [:])!.write(
        to: folder.appendingPathComponent("fullscreen-\(name).png"))
    }
    func waitFor(_ condition: () -> Bool) async throws -> Bool {
      for _ in 0..<100 {
        if condition() { return true }
        try await Task.sleep(for: .milliseconds(50))
      }
      return condition()
    }
    let root = FileManager.default.temporaryDirectory.appendingPathComponent(
      "mlxl3-fullscreen-\(UUID())")
    let suite = "mlxl3.fullscreen.\(UUID())"
    let prefs = UserDefaults(suiteName: suite)!
    let presenter = CodeFullscreenPresenter.shared
    let native = presenter.usesNativeFullScreen
    presenter.usesNativeFullScreen = false
    defer {
      presenter.close()
      presenter.usesNativeFullScreen = native
      prefs.removePersistentDomain(forName: suite)
      try? FileManager.default.removeItem(at: root)
    }
    let studio = StudioModel(
      conversationFileURL: root.appendingPathComponent("history.json"), isPreview: true,
      preferences: prefs)
    let html = "<!doctype html><html><body><h1>Full screen</h1><script>document.title='ok'</script></body></html>"
    var closes = 0
    studio.presentCodeFullscreen(
      language: "html", source: html, canPreview: true, showingPreview: true,
      onClose: { closes += 1 })
    guard let previewWindow = presenter.window, let previewHost = previewWindow.contentView else {
      preconditionFailure("Full-screen preview opened no window")
    }
    require(previewWindow.isVisible, "Full-screen preview window is hidden")
    let screen = (previewWindow.screen ?? NSScreen.main)!.visibleFrame
    require(
      previewWindow.frame.width >= screen.width * 0.9 && previewWindow.frame.height >= screen.height * 0.9,
      "Full-screen window does not cover the screen: \(previewWindow.frame) vs \(screen)")
    require(
      try await waitFor { nativeViews(previewHost).contains { $0 is WKWebView } },
      "Full-screen preview never created its page")
    require(
      previewWindow.collectionBehavior.contains(.fullScreenPrimary),
      "Full-screen window cannot enter native full screen")
    try await Task.sleep(for: .milliseconds(600))
    try snapshot(previewHost, "preview")

    // Opening code replaces the preview window: its page goes and its onClose runs once.
    let code = "let café = \"é 👩‍💻\"\nprint(café)\n"
    var codeCloses = 0
    studio.presentCodeFullscreen(
      language: "swift", source: code, canPreview: false, showingPreview: true,
      onClose: { codeCloses += 1 })
    require(closes == 1, "Replaced preview window ran onClose \(closes) times")
    require(
      previewWindow.contentView == nil && !previewWindow.isVisible,
      "Replaced preview window kept its content or stayed visible")
    guard let codeWindow = presenter.window, codeWindow !== previewWindow,
      let codeHost = codeWindow.contentView
    else { preconditionFailure("Full-screen code opened no new window") }
    var editor: NSTextView?
    require(
      try await waitFor {
        codeHost.layoutSubtreeIfNeeded()
        editor = nativeViews(codeHost).compactMap { $0 as? NSTextView }.first {
          $0.accessibilityIdentifier() == "studio.code-editor"
        }
        return editor != nil
      }, "Full-screen code has no native source viewer")
    require(editor!.string.utf8.elementsEqual(code.utf8), "Full-screen code changed its text")
    try snapshot(codeHost, "code")
    require(!editor!.isEditable && editor!.isSelectable, "Full-screen code is not read-only")
    require(
      !nativeViews(codeHost).contains { $0 is WKWebView },
      "Code without a preview created WebKit (canPreview false must win over showingPreview)")
    presenter.close()
    require(codeCloses == 1 && presenter.window == nil, "Closing ran onClose \(codeCloses) times")
    require(codeWindow.contentView == nil, "Closed window kept its content")
    presenter.close()
    require(codeCloses == 1 && closes == 1, "A second close ran onClose again")

    // While the preview is full screen, the inline block shows a placeholder, not a page.
    let inline = NSHostingView(
      rootView: CodeBlockView.fullscreenForCheck(html).environmentObject(studio)
        .frame(width: 700).background(StudioTheme.canvas).preferredColorScheme(.dark))
    let inlineWindow = NSWindow(
      contentRect: NSRect(x: 60, y: 60, width: 760, height: 420), styleMask: [.titled],
      backing: .buffered, defer: false)
    inlineWindow.contentView = inline
    inlineWindow.orderFront(nil)
    defer {
      inlineWindow.contentView = nil
      inlineWindow.orderOut(nil)
    }
    try await Task.sleep(for: .milliseconds(800))
    inline.layoutSubtreeIfNeeded()
    require(
      !nativeViews(inline).contains { $0 is WKWebView },
      "Inline block ran a second page while the preview was full screen")
    try snapshot(inline, "inline-placeholder")
    print(
      "Code fullscreen passed: preview page and read-only code windows covering the screen, replacement and close tear content down with one onClose, inline placeholder without WebKit"
    )
  }

  @MainActor private static func runChecks() async throws {
    if CommandLine.arguments.contains("--check-code-fullscreen") {
      try await checkCodeFullscreen()
      return
    }
    if CommandLine.arguments.contains("--check-scroll-follow") {
      try await checkScrollFollowStability(exchanges: 4)
      try await checkScrollFollowStability(exchanges: 16)
      return
    }
    if CommandLine.arguments.contains("--check-tables") {
      try await MarkdownTableRegressionCheck.run()
      return
    }
    if CommandLine.arguments.contains("--check-long-visibility") {
      try await checkLongVisibility()
      return
    }
    if CommandLine.arguments.contains("--check-inline-preview") {
      try await checkInlinePreviewLifetime()
      return
    }
    checkFade()
    try await MarkdownTableRegressionCheck.run()
    try await checkScroll()
    // The streaming scroll-follow scenarios run in their own process (--check-scroll-follow)
    // so each fixture stays within check-desktop.sh's 90-second limit on CI runners.
    try await checkHTMLControls()
    try await checkCodeFullscreen()
    try await checkInlinePreviewLifetime()
    // These exact reply formulas used to fall back to raw $$ text.
    let formulas = [
      #"\mathbb{E}[T_n] = \sum_{i=0}^{n-1}\mathbb{E}[T_{i+1}-T_i] = e\,n\sum_{i=0}^{n-1}\frac{1}{n-i} = e\,n\left(1+\frac12+\frac13+\dots+\frac1n\right)."#,
      #"\boxed{\mathbb{E}[T_n] \approx e\,n\,\ln n}."#,
      #"\boxed{}"#, #"\boxed{x}"#, #"\boxed{\frac{1}{n}}"#,
      #"\boxed{\boxed{x+1}}"#, #"\boxed{x}_n^2"#,
      #"\frac{\boxed{x}}{1+\dots+n}"#, #"\left(\boxed{x}\right)"#,
    ]
    for formula in formulas {
      var parseError: NSError?
      let list = MTMathListBuilder.build(fromString: formula, error: &parseError)
      precondition(list != nil && parseError == nil, "Reply LaTeX rejected: \(formula)")
      let roundTrip = MTMathListBuilder.mathListToString(list)
      precondition(MTMathListBuilder.build(fromString: roundTrip) != nil)
      let copied = MTMathList(atoms: list!.atoms.map { $0.copy() })
      precondition(
        MTMathListBuilder.mathListToString(copied) == roundTrip,
        "Copy dropped the box or introduced invisible delimiters")
      let source = "Before.\n\n$$\n" + formula + "\n$$\n\nAfter."
      precondition(
        description(MarkdownParser.parse(source)) == [
          "0:paragraph:Before.", "1:math:" + formula, "2:paragraph:After.",
        ])
      for mode in [MTMathUILabelMode.text, .display] {
        let image = LatexImageCache.image(latex: formula, fontSize: 18, mode: mode)
        precondition(image != nil, "Production math image fell back to text")
        precondition(
          image!.size.width.isFinite && image!.size.height.isFinite && image!.size.width > 0
            && image!.size.height > 0)
        let bitmap = NSBitmapImageRep(data: image!.tiffRepresentation!)!
        precondition(bitmap.pixelsWide > 0 && bitmap.pixelsHigh > 0)
        precondition(
          (0..<bitmap.pixelsHigh).contains { y in
            (0..<bitmap.pixelsWide).contains { x in
              bitmap.colorAt(x: x, y: y)!.alphaComponent > 0
            }
          }, "Math image was blank")
      }
    }
    for formula in formulas.prefix(2) {
      for (open, close) in [("$", "$"), (#"\("#, #"\)"#), ("$$", "$$"), (#"\["#, #"\]"#)] {
        let pieces = InlineMathParser.parse("Before " + open + formula + close + " after")
        precondition(pieces.count == 3)
        guard case .math(let latex, let raw, _) = pieces[1] else {
          preconditionFailure("Inline formula lost its math renderer")
        }
        precondition(latex == formula && raw == open + formula + close)
      }
    }
    let plain = LatexImageCache.image(latex: "x", fontSize: 18, mode: .display)!
    let boxed = LatexImageCache.image(latex: #"\boxed{x}"#, fontSize: 18, mode: .display)!
    precondition(
      boxed.size.width > plain.size.width && boxed.size.height > plain.size.height,
      "Box command was stripped instead of framed")
    let emptyBox = LatexImageCache.image(latex: #"\boxed{}"#, fontSize: 18, mode: .display)!
    let frame = NSBitmapImageRep(data: emptyBox.tiffRepresentation!)!
    let w = frame.pixelsWide
    let h = frame.pixelsHigh
    precondition(
      frame.colorAt(x: w / 2, y: h / 2)!.alphaComponent == 0,
      "Frame was filled over its content")
    precondition(
      (0..<min(2, h)).contains { y in
        frame.colorAt(x: w / 2, y: y)!.alphaComponent > 0
      }
        && (max(0, h - 2)..<h).contains { y in
          frame.colorAt(x: w / 2, y: y)!.alphaComponent > 0
        }, "Top or bottom frame stroke missing")
    precondition(
      (0..<min(2, w)).contains { x in
        frame.colorAt(x: x, y: h / 2)!.alphaComponent > 0
      }
        && (max(0, w - 2)..<w).contains { x in
          frame.colorAt(x: x, y: h / 2)!.alphaComponent > 0
        }, "Left or right frame stroke missing")
    for invalid in [
      #"\boxed{x"#, #"\notASupportedCommand{x}"#,
      String(repeating: "x", count: 4097),
    ] {
      precondition(LatexImageCache.image(latex: invalid, fontSize: 18, mode: .display) == nil)
    }
    let codeMath = "```latex\n" + formulas[1] + "\n```"
    precondition(description(MarkdownParser.parse(codeMath)) == ["0:code:latex:" + formulas[1]])
    print(
      "LaTeX rendering checks passed: 9 formulas, 2 styles, parse/copy/roundtrip, actual pixels/frame, invalid input"
    )
    let pasteboard = NSPasteboard.withUniqueName()
    defer { pasteboard.releaseGlobally() }
    let answer =
      "# Été 👩‍💻\n\nFirst **paragraph**.\n\n```swift\nlet x = 73\n```\n\n$x^2$\n"
      + "\n$$\n" + formulas[0] + "\n$$\n\n$$\n" + formulas[1] + "\n$$\n"
    let message = ChatMessage(role: .assistant, content: "", isStreaming: true)
    pasteboard.setString("unchanged", forType: .string)
    precondition(!MessageClipboard.copy(message, to: pasteboard))
    precondition(pasteboard.string(forType: .string) == "unchanged", "Empty copy cleared clipboard")
    message.append("Private reasoning", phase: "thinking")
    message.append(answer, phase: "answer")
    message.startTool(id: "tool", serverName: "test", toolName: "lookup")
    message.finishTool(id: "tool", result: "Internal tool output", isError: false)
    message.append("\nFinal paragraph e\u{301}.\n", phase: "answer")
    let entire = answer + "\nFinal paragraph e\u{301}.\n"
    precondition(MessageClipboard.copy(message, to: pasteboard))
    precondition(
      pasteboard.string(forType: .string)?.utf8.elementsEqual(entire.utf8) == true,
      "Copy lost paragraphs/code/Unicode or included internal reasoning/tools")
    message.finish(stats: nil, fallbackAnswer: nil, cacheContext: nil)
    precondition(MessageClipboard.copy(message, to: pasteboard))
    precondition(pasteboard.string(forType: .string)?.utf8.elementsEqual(entire.utf8) == true)
    let fallback = ChatMessage(role: .assistant, content: "", isStreaming: true)
    fallback.finish(stats: nil, fallbackAnswer: "Fallback", cacheContext: nil)
    precondition(MessageClipboard.copy(fallback, to: pasteboard))
    precondition(pasteboard.string(forType: .string) == "Fallback")
    let interrupted = ChatMessage(role: .assistant, content: "Partial", isStreaming: true)
    interrupted.fail("Cancelled")
    precondition(MessageClipboard.copy(interrupted, to: pasteboard))
    precondition(pasteboard.string(forType: .string) == "Partial")
    let restored = ChatMessage(snapshot: message.snapshot)!
    precondition(MessageClipboard.copy(restored, to: pasteboard))
    precondition(pasteboard.string(forType: .string)?.utf8.elementsEqual(entire.utf8) == true)
    let user = ChatMessage(role: .user, content: "User question 👋")
    precondition(MessageClipboard.copy(user, to: pasteboard))
    precondition(pasteboard.string(forType: .string) == "User question 👋")

    // Native control rendering and its production clipboard action use only a
    // private pasteboard. Headless NSHostingView has no native AX descendants.
    let button = NSHostingView(
      rootView: MessageCopyButton(message: message, pasteboard: pasteboard))
    button.frame = NSRect(x: 0, y: 0, width: 140, height: 40)
    button.layoutSubtreeIfNeeded()
    precondition(button.fittingSize.height > 0, "Copy button failed to render")
    precondition(MessageClipboard.copy(button.rootView.message, to: button.rootView.pasteboard))
    precondition(pasteboard.string(forType: .string)?.utf8.elementsEqual(entire.utf8) == true)

    let worker = MarkdownPreparation()
    var cases = 0
    let prose = String(repeating: "é **bold** 👩‍💻.\n\n", count: 1_200)
    let table = "| A | B |\n| --- | ---: |\n" + String(repeating: "| é | `x\\|y` |\n", count: 2_000)
    let documents = [
      "", answer, prose, table, prose + table,
      "Before.\n\n$$\n" + formulas[0] + "\n$$\n\n$$\n" + formulas[1] + "\n$$",
      "````html\n" + String(repeating: "<div>é 👋</div>\n", count: 20_000),
      "~~~swift\nlet x = 73\n~~~\n\n## End\n",
      "\n$$\na^2+b^2\n$$\n\n> Quote\n\n- One\n1. Two\n---\n",
    ]
    for document in documents {
      for candidate in [
        document, document + "e", document + "e\u{301}", document + "\n```\nEnd.",
        String(document.prefix(7)), "Replacement", "",
      ] {
        let prepared = await worker.prepare(candidate)!
        let expectedChunks = StreamingTextChunker.chunks(candidate)
        precondition(
          prepared.map(\.chunk) == expectedChunks, "Worker changed chunk IDs/source/table state")
        for (actual, expected) in zip(prepared, expectedChunks) {
          precondition(
            description(actual.blocks) == description(MarkdownParser.parse(expected.source)),
            "Background preparation changed Markdown/fence/math/table rendering")
        }
        cases += 1
      }
    }
    let renderer = MarkdownRenderModel()
    func settle(_ expected: String) async throws {
      for _ in 0..<500 {
        if renderer.chunks.map(\.chunk.source).joined() == expected { return }
        try await Task.sleep(for: .milliseconds(10))
      }
      preconditionFailure("Preparation did not reach newest source")
    }
    renderer.request(documents[5])
    await Task.yield()
    renderer.request("Latest answer **73**")
    try await settle("Latest answer **73**")
    try await Task.sleep(for: .milliseconds(50))
    precondition(
      renderer.chunks.map(\.chunk.source).joined() == "Latest answer **73**",
      "Stale preparation replaced the latest answer")
    renderer.request("Cancelled replacement")
    renderer.cancel()
    try await Task.sleep(for: .milliseconds(50))
    precondition(
      renderer.chunks.map(\.chunk.source).joined() == "Latest answer **73**",
      "Cancelled/disappeared view published stale content")
    renderer.request("")
    try await settle("")
    var streamed = "```html\n"
    for _ in 0..<100 {
      streamed += "<div>é 👋</div>\n"
      renderer.request(streamed)
    }
    try await settle(streamed)
    renderer.cancel()
    renderer.request("Reappeared")
    try await settle("Reappeared")

    // Real bridge -> StudioModel -> full rendered reply -> copy -> history.
    let root = FileManager.default.temporaryDirectory.appendingPathComponent(
      "mlxl3-response-" + UUID().uuidString)
    try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
    defer { try? FileManager.default.removeItem(at: root) }
    let suite = "io.mlxl3.response-check." + UUID().uuidString
    let prefs = UserDefaults(suiteName: suite)!
    defer { prefs.removePersistentDomain(forName: suite) }
    setenv("MLXL3_EXECUTABLE", CommandLine.arguments[1], 1)
    let history = root.appendingPathComponent("conversations.json")
    let studio = StudioModel(conversationFileURL: history, preferences: prefs)
    defer { studio.ejectModel() }
    studio.models = [
      LocalModel(
        name: "render-stress", path: root.path, modelType: "fixture", format: "EXL3", bits: 3,
        sizeBytes: 1, modules: 1, addedAt: "", size: "1 B")
    ]
    studio.selectModel("render-stress")
    for _ in 0..<250 where !studio.engineState.isReady {
      try await Task.sleep(for: .milliseconds(20))
    }
    precondition(studio.engineState.isReady)
    studio.draft = "Generate a long file"
    studio.send()
    let host = NSHostingView(
      rootView: MessagesView(messages: studio.currentConversation!.messages).environmentObject(
        studio))
    host.frame = NSRect(x: 0, y: 0, width: 900, height: 700)
    for _ in 0..<500 where studio.isGenerating {
      host.layoutSubtreeIfNeeded()
      try await Task.sleep(for: .milliseconds(10))
    }
    precondition(!studio.isGenerating, "Response journey did not complete")
    let reply = studio.currentConversation!.messages.last!
    let expected =
      "# Result\n\n```html\n" + String(repeating: "<div>é 👋</div>\n", count: 20_000)
      + "```\n\nFinished: 73.\n"
    precondition(
      reply.content.utf8.elementsEqual(expected.utf8), "Bridge dropped/reordered fragments")
    precondition(MessageClipboard.copy(reply, to: pasteboard))
    precondition(pasteboard.string(forType: .string)?.utf8.elementsEqual(expected.utf8) == true)
    precondition(studio.persistNow())
    let reopened = StudioModel(conversationFileURL: history, isPreview: true, preferences: prefs)
    precondition(
      reopened.currentConversation?.messages.last?.content.utf8.elementsEqual(expected.utf8) == true
    )
    host.layoutSubtreeIfNeeded()
    print(
      "Response UI checks passed: complete copy, native control/clipboard action, \(cases) parser/chunk parity cases, stale/cancelled updates, long streaming bridge/render/history"
    )
  }
}
