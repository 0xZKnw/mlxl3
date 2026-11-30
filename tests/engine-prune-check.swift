import Foundation

/// `EngineRuntimeStore.pruneUnused` keeps the current and previous engines and removes the
/// rest: each update left about 200 MB behind (19 old engines, 3.9 GB, on one Mac).
@main struct EnginePruneCheck {
    static func main() throws {
        var checks = 0
        func check(_ value: Bool, _ label: String) {
            precondition(value, label)
            checks += 1
        }
        let files = FileManager.default
        let root = files.temporaryDirectory.appendingPathComponent("mlxl3-prune-" + UUID().uuidString)
        let outside = files.temporaryDirectory.appendingPathComponent("mlxl3-prune-outside-" + UUID().uuidString)
        defer { try? files.removeItem(at: root); try? files.removeItem(at: outside) }
        try files.createDirectory(at: root, withIntermediateDirectories: true)
        try files.createDirectory(at: outside, withIntermediateDirectories: true)
        try Data("keep".utf8).write(to: outside.appendingPathComponent("target"))
        let hex = { (c: Character) in String(repeating: c, count: 64) }
        func engine(_ version: String, _ c: Character) -> String { "engine-v\(version)-\(hex(c))" }
        func folder(_ name: String) throws {
            try files.createDirectory(at: root.appendingPathComponent(name), withIntermediateDirectories: true)
            try Data("x".utf8).write(to: root.appendingPathComponent(name).appendingPathComponent("mlxl3"))
        }
        func pointer(_ file: String, _ version: String, _ c: Character) throws {
            let value: [String: String] = ["version": version, "releaseTag": "engine-v" + version,
                                           "archiveSHA256": hex(c), "manifestSHA256": hex("f")]
            try JSONSerialization.data(withJSONObject: value).write(to: root.appendingPathComponent(file))
        }
        func exists(_ name: String) -> Bool { files.fileExists(atPath: root.appendingPathComponent(name).path) }

        let old = [engine("2.0.1", "a"), engine("2.0.1-beta.2", "a"), "v1.9.0"]
        let previous = engine("2.0.2", "b"), current = engine("2.0.3", "c")
        let staleStage = ".stage-" + UUID().uuidString, freshStage = ".stage-" + UUID().uuidString
        let unrelated = ["stage-fixture", "notes", "engine-vX-" + hex("a"), "v1.2", engine("2.0.4", "G"), ".stage-notauuid"]
        for name in old + [previous, current, staleStage, freshStage] + unrelated { try folder(name) }
        try files.setAttributes([.modificationDate: Date(timeIntervalSinceNow: -3 * 86_400)],
                                ofItemAtPath: root.appendingPathComponent(staleStage).path)
        try files.setAttributes([.modificationDate: Date(timeIntervalSinceNow: -3 * 86_400)],
                                ofItemAtPath: root.appendingPathComponent(".stage-notauuid").path)
        // A link and a plain file with engine names are never followed or removed.
        let link = engine("2.0.0", "d")
        try files.createSymbolicLink(at: root.appendingPathComponent(link), withDestinationURL: outside)
        let plain = engine("2.0.5", "e")
        try Data("file".utf8).write(to: root.appendingPathComponent(plain))

        check(EngineRuntimeStore.pruneUnused(root: root).isEmpty, "no current pointer: nothing removed")
        check(old.allSatisfy(exists), "old engines kept without a pointer")

        try pointer("current.json", "2.0.3", "c")
        try pointer("previous.json", "2.0.2", "b")
        let removed = Set(EngineRuntimeStore.pruneUnused(root: root))
        check(removed == Set(old + [staleStage]), "removed exactly the old engines and a stale stage: \(removed)")
        check(exists(current) && exists(previous), "current and previous engines kept")
        check(exists(freshStage), "an install in progress keeps its stage")
        check(unrelated.allSatisfy(exists), "unrelated or malformed names kept")
        check(exists(link) && files.fileExists(atPath: outside.appendingPathComponent("target").path), "links not followed")
        check(exists(plain), "plain files kept")
        check(EngineRuntimeStore.pruneUnused(root: root).isEmpty, "idempotent")

        for (name, valid) in [(engine("2.0.3", "c"), true), (engine("2.0.3-beta.1", "c"), true), ("v2.0.39", true),
                              (engine("2.0.3", "C"), false), ("engine-v2.0.3-" + hex("c").dropLast(), false),
                              ("v2.0", false), ("v2.0.3-beta.1", false), ("engine-v../x-" + hex("c"), false)] {
            check(EngineRuntimeStore.isEngineDirectoryName(name) == valid, "name \(name)")
        }
        print("Engine prune checks passed: \(checks)")
    }
}
