import AppKit
import Foundation

/// FEAT-2026-12-02-USVG-NATIVE: the Images › SVG controller. Pure checks always run; the end-to-end run through the
/// real `mlxl3-rs svg` needs `MLXL3_USVG_MODEL` (a model folder), `MLXL3_USVG_IMAGE` and `MLXL3_EXECUTABLE` (Apple GPU).
@main
struct SVGVectorizerCheck {
    @MainActor
    static func main() async throws {
        let fm = FileManager.default
        let temp = fm.temporaryDirectory.appendingPathComponent("svg-check-" + UUID().uuidString, isDirectory: true)
        try fm.createDirectory(at: temp, withIntermediateDirectories: true)
        defer { try? fm.removeItem(at: temp) }

        // Pinned package: unique names, real digests, immutable URLs, published total.
        let files = SVGModelPackage.files
        precondition(files.count == 8 && Set(files.map(\.filename)).count == files.count)
        precondition(files.allSatisfy { $0.size > 0 && $0.sha256.count == 64 && $0.sha256.allSatisfy(\.isHexDigit) })
        precondition(files.allSatisfy {
            $0.url.absoluteString == "https://huggingface.co/0xzknw/Unlimited-SVG-EXL3-8bpw/resolve/"
                + "24945bccfb727fc56ca8dcb71f6f3bac390dcc02/" + $0.filename
        })
        precondition(SVGModelPackage.totalBytes == 4_094_853_210)
        for required in ["config.json", "model.safetensors", "model-vision.safetensors", "tokenizer.json"] {
            precondition(files.contains { $0.filename == required }, required)
        }

        // Discovery: exact sizes only (sparse files), managed folder before the HF snapshot.
        func populate(_ directory: URL, skip: String? = nil, shrink: String? = nil) throws {
            try fm.createDirectory(at: directory, withIntermediateDirectories: true)
            for file in files where file.filename != skip {
                let url = directory.appendingPathComponent(file.filename)
                precondition(fm.createFile(atPath: url.path, contents: nil))
                let handle = try FileHandle(forWritingTo: url)
                try handle.truncate(atOffset: UInt64(file.size - (file.filename == shrink ? 1 : 0)))
                try handle.close()
            }
        }
        let root = temp.appendingPathComponent("models"), hub = temp.appendingPathComponent("hub")
        precondition(SVGModelPackage.installedDirectory(modelsRoot: root, hubCache: hub) == nil)
        let snapshot = hub.appendingPathComponent("models--0xzknw--Unlimited-SVG-EXL3-8bpw/snapshots/0123456789012345678901234567890123456789")
        try populate(snapshot, shrink: "tokenizer.json")
        precondition(SVGModelPackage.installedDirectory(modelsRoot: root, hubCache: hub) == nil, "a truncated file is not installed")
        try fm.removeItem(at: snapshot)
        try populate(snapshot)
        precondition(SVGModelPackage.installedDirectory(modelsRoot: root, hubCache: hub)?.standardizedFileURL == snapshot.standardizedFileURL)
        let managed = SVGModelPackage.destination(modelsRoot: root)
        try populate(managed, skip: "model-vision.safetensors")
        precondition(SVGModelPackage.installedDirectory(modelsRoot: root, hubCache: hub)?.standardizedFileURL == snapshot.standardizedFileURL,
                     "a managed folder missing the vision tower is skipped")
        try fm.removeItem(at: managed)
        try populate(managed)
        precondition(SVGModelPackage.installedDirectory(modelsRoot: root, hubCache: hub) == managed)

        // Engine arguments and final-line parsing.
        let model = URL(fileURLWithPath: "/m"), image = URL(fileURLWithPath: "/a b/logo.png")
        precondition(SVGVectorizer.arguments(model: model, image: image, style: .graphic)
            == ["svg", "/m", "--image", "/a b/logo.png", "--max-tokens", "31708", "--temperature", "0.0", "--progress-every", "32"])
        precondition(SVGVectorizer.arguments(model: model, image: image, style: .photo)[7] == "0.6")
        precondition(SVGVectorizer.maxTokens + 1060 == 32768, "the whole declared context")
        let done = Data(#"{"event":"done","svg":"<svg></svg>","text":"<svg></svg>","tokens":7,"finished":true,"encode_seconds":1.5,"prefill_seconds":0.5,"decode_seconds":2.0}"#.utf8)
        let parsed = try SVGVectorizer.vectorization(from: done, source: image)
        precondition(parsed.svg == "<svg></svg>" && parsed.tokens == 7 && parsed.seconds == 4 && parsed.tokensPerSecond == 3.5)
        precondition(parsed.filename == "logo.svg")
        func failure(_ line: String) -> String? {
            do { _ = try SVGVectorizer.vectorization(from: Data(line.utf8), source: image); return nil } catch { return error.localizedDescription }
        }
        // A document cut by the token limit is closed and kept, marked incomplete.
        let cut = try SVGVectorizer.vectorization(from: Data(#"{"event":"done","svg":null,"text":"<svg a=\"1\"><g><path d=\"M0 0\"/><path d=\"M1","tokens":31708,"finished":false}"#.utf8), source: image)
        precondition(cut.svg == #"<svg a="1"><g><path d="M0 0"/></g></svg>"# && !cut.complete && cut.tokens == 31708)
        precondition(!cut.repeated && !parsed.repeated, "engines before 2.0.43 send no stop reason")
        // A loop stopped by the engine: the text before the repeated copies is closed and kept, marked repeated.
        let looped = try SVGVectorizer.vectorization(from: Data(#"{"event":"done","svg":null,"text":"<svg><path d=\"M0 0\"/><path d=\"M1 1 2","tokens":2305,"finished":false,"stop_reason":"repetition"}"#.utf8), source: image)
        precondition(looped.svg == #"<svg><path d="M0 0"/></svg>"# && !looped.complete && looped.repeated && looped.tokens == 2305)
        for reason in ["eos", "max_tokens"] {
            let line = #"{"event":"done","svg":"<svg></svg>","text":"<svg></svg>","tokens":7,"finished":true,"stop_reason":"\#(reason)"}"#
            let normal = try SVGVectorizer.vectorization(from: Data(line.utf8), source: image)
            precondition(!normal.repeated, reason)
        }
        let closedLoop = try SVGVectorizer.vectorization(from: Data(#"{"event":"done","svg":"<svg></svg>","text":"<svg></svg>","tokens":9,"finished":false,"stop_reason":"repetition"}"#.utf8), source: image)
        precondition(closedLoop.complete && closedLoop.repeated, "a loop after </svg> keeps the complete document")
        precondition(failure(#"{"event":"done","svg":"","tokens":3,"finished":true}"#) != nil, "no text, no SVG")
        precondition(failure(#"{"event":"done","svg":null,"text":"I cannot","tokens":3,"finished":true}"#) != nil)

        // Partial documents: cut after the last complete tag, open tags closed.
        precondition(SVGPartial.renderable("") == nil && SVGPartial.renderable("<sv") == nil)
        precondition(SVGPartial.renderable("<svg width=\"1") == nil, "the root tag is not complete yet")
        precondition(SVGPartial.renderable("noise <svg>") == "<svg></svg>")
        precondition(SVGPartial.renderable(#"<svg><g id="a>b"><rect/><text>Hel"#) == #"<svg><g id="a>b"><rect/><text></text></g></svg>"#)
        precondition(SVGPartial.renderable("<svg><g></g><g><circle r='2'/></g></svg> trailing") == "<svg><g></g><g><circle r='2'/></g></svg>")
        precondition(SVGPartial.renderable("<svg><!-- a > b --><g>") == "<svg><!-- a > b --><g></g></svg>")
        precondition(SVGPartial.renderable("<svg><!-- unfinished > comment") == "<svg></svg>")
        precondition(SVGPartial.renderable("<svg><style><![CDATA[ a>b {} ]]></style><g") == "<svg><style><![CDATA[ a>b {} ]]></style></svg>")
        // Exhaustive over every prefix of a realistic document: each rendering is well-formed XML, and grows.
        let document = """
        <svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 64 64"><!-- icon > test --><defs><linearGradient id="g">\
        <stop offset="0" stop-color="#fff"/></linearGradient></defs><g id="a" fill='url(#g)' data-x="1>0"><path d="M0 0H64V64Z"/>\
        <circle cx="32" cy="32" r="8"/></g><style><![CDATA[ g>path { opacity: .5 } ]]></style><text x="1">Hi &amp; bye</text></svg>
        """
        var previous = 0
        for end in document.indices {
            guard let partial = SVGPartial.renderable(String(document[..<end])) else { continue }
            precondition(XMLParser(data: Data(partial.utf8)).parse(), "malformed at prefix \(document.distance(from: document.startIndex, to: end)): \(partial)")
            precondition(partial.count >= previous || partial.hasSuffix("</svg>"))
            previous = partial.count
        }
        precondition(SVGPartial.renderable(document) == document)
        // Live preview: a document that paints nothing yet (only <defs>, metadata…) is not drawn, because its
        // transparent image replaced the waiting state and left the panel blank.
        precondition(SVGPartial.scan("<svg>")?.draws == false)
        precondition(SVGPartial.scan(#"<svg><defs><linearGradient id="g"><stop offset="0"/></linearGradient></defs>"#)?.draws == false)
        precondition(SVGPartial.scan("<svg><defs><g><path d='M0 0'/></g></defs><title>t</title><rect")?.draws == false,
                     "shapes inside <defs> do not paint, an unfinished tag is not drawn")
        precondition(SVGPartial.scan(#"<svg><clipPath id='c'><rect/></clipPath><use href='#c'/>"#)?.draws == true)
        precondition(SVGPartial.scan("<svg><g><circle r='2'>")?.draws == true)
        let firstShape = document.range(of: #"<path d="M0 0H64V64Z"/>"#)!.upperBound
        for end in document.indices {
            guard let scanned = SVGPartial.scan(String(document[..<end])) else { continue }
            precondition(scanned.draws == (end >= firstShape), "draws flips exactly at the first painted shape")
            precondition(scanned.document == SVGPartial.renderable(String(document[..<end])))
        }
        // The production controller keeps showing the code until something is drawn, then a painted image.
        let live = SVGVectorizer(modelsRoot: temp, hubCache: nil)
        let defsOnly = ##"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 8 8"><defs><linearGradient id="g"><stop offset="0" stop-color="#f00"/></linearGradient></defs>"##
        live.updateLive(defsOnly)
        precondition(live.livePreview == nil && live.liveText == defsOnly, "<defs> alone publish no image")
        live.updateLive(defsOnly + ##"<rect width="8" height="8" fill="url(#g)"/><rect wid"##)
        guard let drawn = live.livePreview else { fatalError("the first shape publishes an image") }
        precondition(paintedPixels(drawn) > 0, "the published live image is not transparent")
        precondition(failure(#"{"event":"error","message":"image: not found"}"#) == "image: not found")
        precondition(failure(#"{"event":"progress","tokens":32,"text":"<svg"}"#) != nil, "a progress line is not a result")
        precondition(failure("not json") != nil)
        print("svg-vectorizer: pure checks passed")

        // End to end through the production controller and the real engine.
        let environment = ProcessInfo.processInfo.environment
        guard let modelPath = environment["MLXL3_USVG_MODEL"], let imagePath = environment["MLXL3_USVG_IMAGE"],
              let engine = environment["MLXL3_EXECUTABLE"] else {
            print("svg-vectorizer: end-to-end NOT RUN (set MLXL3_USVG_MODEL, MLXL3_USVG_IMAGE, MLXL3_EXECUTABLE)")
            return
        }
        let linked = temp.appendingPathComponent("e2e")
        let folder = SVGModelPackage.destination(modelsRoot: linked)
        try fm.createDirectory(at: folder, withIntermediateDirectories: true)
        for file in files {
            try fm.createSymbolicLink(at: folder.appendingPathComponent(file.filename),
                                      withDestinationURL: URL(fileURLWithPath: modelPath).appendingPathComponent(file.filename))
        }
        let vectorizer = SVGVectorizer(modelsRoot: linked, hubCache: nil, executable: URL(fileURLWithPath: engine))
        await vectorizer.refresh()
        precondition(vectorizer.modelDirectory == folder, "the linked model must be found")
        precondition(!vectorizer.canRun, "no source image yet")
        vectorizer.choose(URL(fileURLWithPath: imagePath))
        precondition(vectorizer.canRun && vectorizer.sourcePreview != nil)
        let started = Date()
        vectorizer.run()
        precondition(vectorizer.running)
        var sawProgress = false, sawLivePreview = false
        while vectorizer.running {
            sawProgress = sawProgress || vectorizer.generatedTokens > 0
            if !sawLivePreview, let image = vectorizer.livePreview {
                precondition(paintedPixels(image) > 0, "the first live image paints something")
                sawLivePreview = true
            }
            precondition(Date().timeIntervalSince(started) < 300, "end-to-end run timed out")
            try await Task.sleep(for: .milliseconds(50))
        }
        if let error = vectorizer.error { fatalError("engine failed: \(error)") }
        guard let result = vectorizer.result else { fatalError("no result") }
        precondition(sawProgress, "progress events reached the controller")
        precondition(sawLivePreview, "the SVG was rendered while it was written")
        precondition(result.complete)
        precondition(result.svg.hasPrefix("<svg") && result.svg.hasSuffix("</svg>") && result.tokens > 0)
        precondition(XMLParser(data: Data(result.svg.utf8)).parse(), "the SVG is well-formed XML")
        guard let rendered = vectorizer.resultPreview, rendered.size.width > 0 else { fatalError("NSImage did not render the SVG") }
        print("svg-vectorizer: end-to-end passed: \(result.tokens) tokens, \(result.seconds) s, preview \(rendered.size)")

        // Cancellation stops the engine and leaves no result or error.
        vectorizer.run()
        while vectorizer.generatedTokens == 0 && vectorizer.running {
            precondition(Date().timeIntervalSince(started) < 600)
            try await Task.sleep(for: .milliseconds(20))
        }
        vectorizer.cancel()
        let cancelled = Date()
        while vectorizer.running {
            precondition(Date().timeIntervalSince(cancelled) < 10, "cancel must stop the engine")
            try await Task.sleep(for: .milliseconds(20))
        }
        precondition(vectorizer.error == nil)
        precondition(vectorizer.result.map { !$0.complete } ?? true, "a cancelled run keeps only an incomplete drawing")
        print("svg-vectorizer: cancellation passed (kept: \(vectorizer.result != nil))")
    }

    /// Pixels with visible alpha when the image is drawn into a 64 x 64 bitmap.
    static func paintedPixels(_ image: NSImage) -> Int {
        guard let rep = NSBitmapImageRep(bitmapDataPlanes: nil, pixelsWide: 64, pixelsHigh: 64, bitsPerSample: 8,
                                         samplesPerPixel: 4, hasAlpha: true, isPlanar: false, colorSpaceName: .deviceRGB,
                                         bytesPerRow: 0, bitsPerPixel: 0) else { return 0 }
        NSGraphicsContext.saveGraphicsState()
        NSGraphicsContext.current = NSGraphicsContext(bitmapImageRep: rep)
        image.draw(in: NSRect(x: 0, y: 0, width: 64, height: 64))
        NSGraphicsContext.restoreGraphicsState()
        return (0..<64).reduce(0) { sum, y in
            sum + (0..<64).filter { (rep.colorAt(x: $0, y: y)?.alphaComponent ?? 0) > 0.01 }.count
        }
    }
}
