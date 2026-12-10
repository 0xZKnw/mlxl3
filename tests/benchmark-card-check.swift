import AppKit
import Foundation
import SwiftUI

// The Lab benchmark card: values come only from the Lab's measurements, missing ones render as
// "—", nothing private reaches the picture, and the PNG has the advertised size.
// Optional argument: a folder where the rendered PNGs are written for visual review.
@main struct BenchmarkCardCheck {
    @MainActor static func main() async throws {
        _ = NSApplication.shared
        NSApp.setActivationPolicy(.accessory)
        var checks = 0
        func check(_ condition: @autoclosure () -> Bool, _ message: String) {
            checks += 1
            precondition(condition(), message)
        }
        let output = CommandLine.arguments.dropFirst().first.map { URL(fileURLWithPath: $0, isDirectory: true) }

        let secretPath = "/Users/alice/Private Models/LFM3-1.7B-EXL3-8bpw"
        func stats(decode: Double = 87.34, generated: Int = 512, mtp: (Int, Int, Int)? = nil, dflash: (Int, Int, Int)? = nil,
                   dspark: (Int, Int, Int)? = nil, endToEnd: Double? = 0.183) -> GenerationStats {
            var value = GenerationStats(ttftSeconds: 0.12, prefillTps: 1_843.6, decodeTps: decode, promptTokens: 1_204,
                                        generatedTokens: generated, peakMemoryGB: nil, modelSizeGB: nil,
                                        cachedPromptTokens: nil, evaluatedPromptTokens: nil, endToEndTTFTSeconds: endToEnd)
            if let mtp { (value.mtpAcceptedTokens, value.mtpProposedTokens, value.mtpBlocks) = mtp }
            if let dflash { (value.dflashAcceptedTokens, value.dflashProposedTokens, value.dflashBlocks) = dflash }
            if let dspark { (value.dsparkAcceptedTokens, value.dsparkProposedTokens, value.dsparkBlocks) = dspark }
            return value
        }
        func sample(_ stats: GenerationStats, model: String = "LFM3-1.7B-EXL3-8bpw-5d8cff98", bits: Double? = 8,
                    runtime: String = "mlx · 2.0.40 · Qwen profile fast · 1a2b3c4d · release · MLX 0.31.0",
                    hardware: String = "Mac16,6 · Apple M4 Max · 137438953472 B", mtp: Bool = false, dflash: Bool = false) -> LabSample {
            LabSample(model: model, modelPath: secretPath, bits: bits, mode: "agent", runtime: runtime, system: "Version 27.2",
                      hardware: hardware, context: 32_768, temperature: 0.7, topK: 40, mtp: mtp, dflash: dflash, stats: stats)
        }

        // A generation: every figure is the one the Lab recorded.
        let full = BenchmarkCard.generation(sample(stats(mtp: (300, 400, 120)), mtp: true), fallbackChip: "Other", fallbackMemory: 1)
        let entry = full.entries[0]
        check(full.entries.count == 1, "A generation card has one entry")
        check(entry.model == "LFM3-1.7B-EXL3-8bpw", "The download suffix is not part of the model name")
        check(entry.decodeTps == 87.34 && entry.prefillTps == 1_843.6, "Speeds must be the measured ones")
        check(entry.firstTokenSeconds == 0.183, "End-to-end first token is preferred over the engine-only one")
        check(entry.promptTokens == 1_204 && entry.outputTokens == 512, "Token counts must be the measured ones")
        check(entry.drafter == .mtp && entry.acceptance == 0.75, "MTP and its acceptance must come from the counters")
        check(full.chip == "Apple M4 Max" && full.memoryBytes == 137_438_953_472, "Recorded hardware beats the current Mac")
        check(full.engineVersion == "2.0.40", "Engine version parsed from the runtime identity")
        check(full.hardwareText == "Apple M4 Max · 128 GB", "Hardware line: \(full.hardwareText)")
        check(BenchmarkCard.speed(entry.decodeTps) == "87.3" && BenchmarkCard.speed(entry.prefillTps) == "1,844",
              "Speed formatting")
        check(BenchmarkCard.duration(0.183) == "183 ms" && BenchmarkCard.duration(1.4167) == "1.42 s", "Duration formatting")
        check(BenchmarkCard.bits(8) == "8 bpw" && BenchmarkCard.bits(2.49) == "2.49 bpw" && BenchmarkCard.bits(nil) == nil, "bpw formatting")
        check(BenchmarkCard.drafterText(entry) == "MTP · 75%", "Drafter text")

        // Drafters: the counters say which one ran; a switched-on drafter without counters is named alone.
        check(BenchmarkCard.drafter(stats(dflash: (60, 80, 20)), mtp: false, dflash: true) == (.dflash2, 0.75), "DFlash2 counters")
        check(BenchmarkCard.drafter(stats(dspark: (10, 40, 8)), mtp: false, dflash: false) == (.dspark, 0.25), "DSpark counters")
        check(BenchmarkCard.drafter(stats(), mtp: false, dflash: false) == (.none, nil), "No drafter")
        check(BenchmarkCard.drafter(stats(), mtp: true, dflash: false) == (.mtp, nil), "MTP on without counters")
        check(BenchmarkCard.drafter(stats(mtp: (5, 4, 1)), mtp: true, dflash: false) == (.mtp, nil), "Impossible acceptance is dropped")

        // Missing and invalid values: never invented, shown as "—".
        var broken = stats(decode: .nan, generated: 1, endToEnd: nil)
        broken = GenerationStats(ttftSeconds: -1, prefillTps: .infinity, decodeTps: broken.decodeTps, promptTokens: -1,
                                 generatedTokens: -1, peakMemoryGB: nil, modelSizeGB: nil, cachedPromptTokens: nil,
                                 evaluatedPromptTokens: nil)
        let sparse = BenchmarkCard.generation(sample(broken, model: "", bits: nil, runtime: "unknown", hardware: "garbage"),
                                              fallbackChip: nil, fallbackMemory: nil)
        let missing = sparse.entries[0]
        check([missing.decodeTps, missing.prefillTps, missing.firstTokenSeconds].allSatisfy { $0 == nil }, "Invalid speeds kept")
        check(missing.promptTokens == nil && missing.outputTokens == nil, "Negative token counts kept")
        check(missing.model == BenchmarkCard.missing && sparse.engineVersion == nil && sparse.chip == nil, "Missing identity invented")
        check(sparse.hardwareText == "— · —" && sparse.engineText == "Trellis engine —", "Missing hardware text")
        for value in [BenchmarkCard.speed(nil), BenchmarkCard.duration(nil), BenchmarkCard.tokens(nil), BenchmarkCard.memory(nil),
                      BenchmarkCard.speed(-3), BenchmarkCard.duration(.nan)] {
            check(value == BenchmarkCard.missing, "A missing value must render as —, got \(value)")
        }
        check(BenchmarkCard.engineVersion("direct-metal · 2.0.38-beta1 · abc") == "2.0.38-beta1", "Pre-release version")
        check(BenchmarkCard.engineVersion("preview") == nil && BenchmarkCard.engineVersion("MLX 0.31.0") == nil, "Not a version")

        // Privacy: no path, no prompt, no user name, whatever the model name holds.
        let hostile = BenchmarkCard.generation(sample(stats(), model: "/Users/alice/secret/My Model\u{7}"), fallbackChip: nil, fallbackMemory: nil)
        check(hostile.entries[0].model == "My Model", "Paths and control characters must be stripped: \(hostile.entries[0].model)")
        let long = BenchmarkCard.displayName(String(repeating: "m", count: 90))
        check(long.count == 48 && long.hasSuffix("…"), "Long names are shortened")
        let prompt = "My confidential prompt about project Falcon"
        for card in [full, sparse, hostile] {
            for text in card.allText {
                check(!text.contains("/Users") && !text.contains("alice") && !text.contains("Private Models") && !text.contains(prompt),
                      "Private data on the card: \(text)")
            }
            check(!card.fileName.contains("/") && card.fileName.hasSuffix(".png"), "File name must be a plain name")
        }

        // A comparison: completed runs only, side by side, with the engine's own measurements.
        let modelA = LocalModel(name: "Qwen3.6-35B-A3B-exl3-2.49bpw", path: secretPath, modelType: "qwen3_5_moe", format: "exl3",
                                bits: 2.49, sizeBytes: 1, modules: 1, addedAt: "", size: "")
        let modelB = LocalModel(name: "Inkling-2-Mini-EXL3-3.33bpw-5d8cff98", path: secretPath, modelType: "inkling2", format: "exl3",
                                bits: 3.33, sizeBytes: 1, modules: 1, addedAt: "", size: "")
        var runA = LabComparison.Run(model: modelA, target: nil)
        runA.phase = .complete; runA.answer = prompt; runA.decodeTps = 61.2; runA.generatedTokens = 300
        runA.stats = stats(decode: 61.2, generated: 300, dspark: (90, 120, 30)); runA.engineVersion = "2.0.40"
        var runB = LabComparison.Run(model: modelB, target: nil)
        runB.phase = .complete; runB.decodeTps = nil; runB.generatedTokens = 1
        runB.stats = nil; runB.engineVersion = "2.0.40"
        var failed = LabComparison.Run(model: modelB, target: nil)
        failed.phase = .failed
        let pair = BenchmarkCard.comparison([runA, runB], chip: "Apple M5", memory: 34_359_738_368)
        check(pair?.entries.count == 2 && pair?.engineVersion == "2.0.40", "Two completed runs, one engine version")
        check(pair?.entries[0].drafter == .dspark && pair?.entries[0].acceptance == 0.75, "Comparison drafter from counters")
        check(pair?.entries[1].prefillTps == nil && pair?.entries[1].drafter == nil && pair?.entries[1].model == "Inkling-2-Mini-EXL3-3.33bpw",
              "A run without stats keeps its gaps")
        check(pair?.allText.contains { $0.contains(prompt) || $0.contains("/Users") } == false, "The answer and paths stay off the card")
        check(BenchmarkCard.comparison([failed, failed]) == nil, "No card without a completed run")
        check(BenchmarkCard.comparison([runA, failed])?.entries.count == 1, "Failed runs are left out")
        var mixed = runB; mixed.engineVersion = "2.0.39"
        check(BenchmarkCard.comparison([runA, mixed])?.engineVersion == nil, "Different engine versions are not merged")
        var thinking = runA; thinking = LabComparison.Run(model: modelA, target: .balanced); thinking.phase = .complete
        check(BenchmarkCard.comparison([thinking])?.entries[0].detail == "Thinking target 1,024 tokens", "Thinking target label")

        // Rendering: the advertised size, with all values, with every value missing, and side by side.
        func pixels(_ png: Data) -> (width: Int, height: Int, iris: Int) {
            let image = NSBitmapImageRep(data: png)!
            var iris = 0
            // The decode figure sits in the upper three quarters; the footer link is below.
            for y in stride(from: 0, to: image.pixelsHigh * 3 / 4, by: 2) {
                for x in stride(from: 0, to: image.pixelsWide, by: 2) {
                    // Raw samples: the PNG carries an sRGB profile, the stored values are sRGB.
                    var sample = [Int](repeating: 0, count: 4)
                    image.getPixel(&sample, atX: x, y: y)
                    if abs(sample[0] - 0xBB) < 12, abs(sample[1] - 0xA4) < 12, abs(sample[2] - 0xF3) < 12 { iris += 1 }
                }
            }
            return (image.pixelsWide, image.pixelsHigh, iris)
        }
        var rendered: [(String, Data)] = []
        for (name, card) in [("generation", full), ("missing", sparse), ("comparison", pair!)] {
            guard let png = card.png() else { preconditionFailure("No PNG for \(name)") }
            let info = pixels(png)
            check(info.width == 2400 && info.height == 1350, "\(name) card is \(info.width)×\(info.height)")
            check(png.count > 50_000 && png.starts(with: [0x89, 0x50, 0x4E, 0x47]), "\(name) card is not a real PNG")
            rendered.append((name, png))
        }
        if let output {
            try FileManager.default.createDirectory(at: output, withIntermediateDirectories: true)
            for (name, png) in rendered { try png.write(to: output.appending(path: "benchmark-card-\(name).png")) }
        }
        let present = pixels(rendered[0].1).iris, absent = pixels(rendered[1].1).iris
        check(present > 3_000 && absent * 10 < present, "The measured decode figure is drawn in Iris (\(present) vs \(absent))")
        check(rendered[0].1 != rendered[1].1, "Missing values must change the picture")
        print("Benchmark card checks passed: \(checks) assertions (measured values, missing values, drafters, privacy, PNG rendering)")
    }
}
