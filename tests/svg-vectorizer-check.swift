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
            == ["svg", "/m", "--image", "/a b/logo.png", "--max-tokens", "7132", "--temperature", "0.0", "--progress-every", "32"])
        precondition(SVGVectorizer.arguments(model: model, image: image, style: .photo)[7] == "0.6")
        precondition(SVGVectorizer.maxTokens + 1060 == 8192, "stay within the calibrated range")
        let done = Data(#"{"event":"done","svg":"<svg></svg>","text":"<svg></svg>","tokens":7,"finished":true,"encode_seconds":1.5,"prefill_seconds":0.5,"decode_seconds":2.0}"#.utf8)
        let parsed = try SVGVectorizer.vectorization(from: done, source: image)
        precondition(parsed.svg == "<svg></svg>" && parsed.tokens == 7 && parsed.seconds == 4 && parsed.tokensPerSecond == 3.5)
        precondition(parsed.filename == "logo.svg")
        func failure(_ line: String) -> String? {
            do { _ = try SVGVectorizer.vectorization(from: Data(line.utf8), source: image); return nil } catch { return error.localizedDescription }
        }
        precondition(failure(#"{"event":"done","svg":null,"text":"<svg><path","tokens":7132,"finished":false}"#)?.contains("SVG") == true)
        precondition(failure(#"{"event":"done","svg":"","tokens":3,"finished":true}"#) != nil)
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
        var sawProgress = false
        while vectorizer.running {
            sawProgress = sawProgress || vectorizer.generatedTokens > 0
            precondition(Date().timeIntervalSince(started) < 300, "end-to-end run timed out")
            try await Task.sleep(for: .milliseconds(50))
        }
        if let error = vectorizer.error { fatalError("engine failed: \(error)") }
        guard let result = vectorizer.result else { fatalError("no result") }
        precondition(sawProgress, "progress events reached the controller")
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
        precondition(vectorizer.result == nil && vectorizer.error == nil)
        print("svg-vectorizer: cancellation passed")
    }
}
