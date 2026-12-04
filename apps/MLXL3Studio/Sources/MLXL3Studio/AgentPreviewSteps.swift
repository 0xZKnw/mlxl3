import Foundation

/// AGENT-2026-12-04-LOGS-FIXES F6b: what `preview` does once the page has loaded, so the model
/// can get past a game's loading or title screen, play a few keys and look at the result:
/// waits, key presses, keys held together, clicks, typed text and up to `maximumSnapshots`
/// pictures. Checked here (the MCP server, then the helper again), run by `AgentPreview` as
/// DOM events: `KeyboardEvent` with `key`, `code` and the legacy `keyCode`, pointer and mouse
/// events at a point of the 960×640 window. Steps are normalized dictionaries, the form the
/// kernel passes to the helper as JSON.
enum AgentPreviewSteps {
  static let maximumSteps = 40
  static let maximumSnapshots = 4
  static let maximumKeys = 20
  static let maximumHeld = 6
  static let maximumTyped = 200
  static let maximumLabel = 60
  /// Seconds a step costs besides its own wait: a key tap holds the key 60 ms, so a game that
  /// reads its keys once per frame sees it; a typed character takes 20 ms.
  static let tapSeconds = 0.06
  static let typedSeconds = 0.02
  static let snapshotSeconds = 0.4
  static let clickSeconds = 0.06

  struct Invalid: Error, Equatable { let text: String }

  /// Seconds as the model reads them, whatever the Mac's language: "0.3", "1.5", "2".
  static func text(_ seconds: Double) -> String {
    let tenths = (seconds * 10).rounded()
    return tenths.truncatingRemainder(dividingBy: 10) == 0 ? String(Int(tenths / 10)) : String(format: "%.1f", tenths / 10)
  }

  /// `key`, `code` and `keyCode` of a key name: `Enter`, `Space`, `Escape`, `Tab`,
  /// `Backspace`, `Delete`, arrows (`ArrowUp` or `Up`), `Shift`, `Control`, `Alt`, `Meta`,
  /// `PageUp`, `PageDown`, `Home`, `End`, `F1`…`F12`, a letter, a digit or one printable sign.
  static func key(_ raw: String) -> [String: Any]? {
    let name = raw.trimmingCharacters(in: .whitespaces)
    let named: [String: (String, String, Int)] = [
      "enter": ("Enter", "Enter", 13), "return": ("Enter", "Enter", 13),
      "space": (" ", "Space", 32), "spacebar": (" ", "Space", 32),
      "escape": ("Escape", "Escape", 27), "esc": ("Escape", "Escape", 27),
      "tab": ("Tab", "Tab", 9), "backspace": ("Backspace", "Backspace", 8), "delete": ("Delete", "Delete", 46),
      "arrowup": ("ArrowUp", "ArrowUp", 38), "up": ("ArrowUp", "ArrowUp", 38),
      "arrowdown": ("ArrowDown", "ArrowDown", 40), "down": ("ArrowDown", "ArrowDown", 40),
      "arrowleft": ("ArrowLeft", "ArrowLeft", 37), "left": ("ArrowLeft", "ArrowLeft", 37),
      "arrowright": ("ArrowRight", "ArrowRight", 39), "right": ("ArrowRight", "ArrowRight", 39),
      "shift": ("Shift", "ShiftLeft", 16), "control": ("Control", "ControlLeft", 17), "ctrl": ("Control", "ControlLeft", 17),
      "alt": ("Alt", "AltLeft", 18), "option": ("Alt", "AltLeft", 18),
      "meta": ("Meta", "MetaLeft", 91), "cmd": ("Meta", "MetaLeft", 91), "command": ("Meta", "MetaLeft", 91),
      "pageup": ("PageUp", "PageUp", 33), "pagedown": ("PageDown", "PageDown", 34),
      "home": ("Home", "Home", 36), "end": ("End", "End", 35),
    ]
    if raw == " " { return ["key": " ", "code": "Space", "keyCode": 32] }
    let lower = name.lowercased()
    if let (key, code, keyCode) = named[lower] { return ["key": key, "code": code, "keyCode": keyCode] }
    if lower.count >= 2, lower.count <= 3, lower.first == "f", let number = Int(lower.dropFirst()), (1...12).contains(number) {
      return ["key": "F\(number)", "code": "F\(number)", "keyCode": 111 + number]
    }
    guard name.count == 1, let scalar = name.unicodeScalars.first, name.unicodeScalars.count == 1,
      scalar.value >= 0x21, scalar.value < 0x7F
    else { return nil }
    let character = Character(scalar)
    if character.isLetter {
      let upper = name.uppercased()
      return ["key": name, "code": "Key" + upper, "keyCode": Int(upper.unicodeScalars.first!.value)]
    }
    if character.isNumber { return ["key": name, "code": "Digit" + name, "keyCode": Int(scalar.value)] }
    return ["key": name, "code": "", "keyCode": 0]
  }

  static func number(_ value: Any?) -> Double? {
    if let text = value as? String { return Double(text.trimmingCharacters(in: .whitespaces)).flatMap { $0.isFinite ? $0 : nil } }
    guard let number = value as? NSNumber, CFGetTypeID(number) != CFBooleanGetTypeID(), number.doubleValue.isFinite
    else { return nil }
    return number.doubleValue
  }

  /// Key names given as one name, a list, or a "+"-joined text ("ArrowUp+ArrowLeft").
  static func keys(_ value: Any?, limit: Int, joined: Bool) throws -> [[String: Any]] {
    var names: [String]
    switch value {
    case let text as String:
      names = joined && text.count > 1 && text.contains("+") ? text.split(separator: "+").map(String.init) : [text]
    case let list as [Any]:
      guard list.allSatisfy({ $0 is String }) else { throw Invalid(text: "keys must be names such as \"Enter\" or \"ArrowUp\"") }
      names = list.map { $0 as! String }
    default: throw Invalid(text: "keys must be a name such as \"Enter\" or a list of names")
    }
    guard !names.isEmpty, names.count <= limit else { throw Invalid(text: "give 1 to \(limit) keys in one step") }
    return try names.map { name in
      guard let key = key(name) else {
        throw Invalid(text: "unknown key \"\(name.prefix(30))\": use a letter, a digit, Enter, Space, Escape, Tab, Backspace, ArrowUp/Down/Left/Right, Shift, Control, Alt, Meta or F1…F12")
      }
      return key
    }
  }

  /// The normalized steps of a `preview` call. `value`: the model's `steps` (a list, or its
  /// JSON text); `wait`: the older `wait` argument, seconds before the first step. Without
  /// steps the page runs `defaultWait` s; a picture is taken at the end unless the last step
  /// took one.
  static func parse(_ value: Any?, wait: Double?, defaultWait: Double) throws -> [[String: Any]] {
    var list: [Any] = []
    switch value {
    case nil, is NSNull: break
    case let text as String:
      guard let data = text.data(using: .utf8), let parsed = try? JSONSerialization.jsonObject(with: data) as? [Any] else {
        throw Invalid(text: "`steps` must be a list such as [{\"wait\": 3}, {\"press\": \"Enter\"}, {\"snapshot\": \"menu\"}]")
      }
      list = parsed
    case let array as [Any]: list = array
    default: throw Invalid(text: "`steps` must be a list of steps")
    }
    guard list.count <= maximumSteps else { throw Invalid(text: "at most \(maximumSteps) steps") }
    var steps: [[String: Any]] = []
    if let wait {
      guard wait >= 0 else { throw Invalid(text: "`wait` must be 0 or more seconds") }
      if wait > 0 { steps.append(["op": "wait", "seconds": wait]) }
    } else if list.isEmpty {
      steps.append(["op": "wait", "seconds": defaultWait])
    }
    for (index, item) in list.enumerated() {
      let at = "step \(index + 1)"
      guard let step = item as? [String: Any] else { throw Invalid(text: "\(at) must be an object such as {\"press\": \"Enter\"}") }
      let actions = ["wait", "press", "hold", "click", "type", "snapshot"].filter { step[$0] != nil && !(step[$0] is NSNull) }
      guard actions.count == 1, let action = actions.first else {
        throw Invalid(text: "\(at) must have exactly one of wait, press, hold, click, type or snapshot")
      }
      switch action {
      case "wait":
        guard let seconds = number(step["wait"]), seconds > 0 else { throw Invalid(text: "\(at): wait is a number of seconds above 0") }
        steps.append(["op": "wait", "seconds": seconds])
      case "press":
        do { steps.append(["op": "press", "keys": try keys(step["press"], limit: maximumKeys, joined: false)]) } catch let error as Invalid {
          throw Invalid(text: "\(at): \(error.text)")
        }
      case "hold":
        let seconds = step["seconds"] == nil ? 0.5 : number(step["seconds"]) ?? -1
        guard seconds > 0 else { throw Invalid(text: "\(at): hold's `seconds` is a number above 0") }
        do { steps.append(["op": "hold", "keys": try keys(step["hold"], limit: maximumHeld, joined: true), "seconds": seconds]) } catch let error as Invalid {
          throw Invalid(text: "\(at): \(error.text)")
        }
      case "click":
        if let point = step["click"] as? [Any], point.count == 2, let x = number(point[0]), let y = number(point[1]) {
          guard (0..<960).contains(x), (0..<640).contains(y) else {
            throw Invalid(text: "\(at): click [x, y] is a point of the 960×640 window, from its top left")
          }
          steps.append(["op": "click", "x": x, "y": y])
        } else if let selector = step["click"] as? String, !selector.isEmpty, selector.utf8.count <= 300, !selector.contains("\0") {
          steps.append(["op": "click", "selector": selector])
        } else {
          throw Invalid(text: "\(at): click is [x, y] in the 960×640 window or a CSS selector such as \"#start\"")
        }
      case "type":
        guard let text = step["type"] as? String, !text.isEmpty, text.count <= maximumTyped, !text.contains("\0") else {
          throw Invalid(text: "\(at): type is a text of 1 to \(maximumTyped) characters")
        }
        steps.append(["op": "type", "text": text])
      default:
        let label: String
        switch step["snapshot"] {
        case let text as String: label = String(text.prefix(maximumLabel))
        case let flag as NSNumber where CFGetTypeID(flag) == CFBooleanGetTypeID() && flag.boolValue: label = ""
        default: throw Invalid(text: "\(at): snapshot is a label (\"after jump\") or true")
        }
        steps.append(["op": "snapshot", "label": label])
      }
    }
    if steps.last?["op"] as? String != "snapshot" { steps.append(["op": "snapshot", "label": ""]) }
    let snapshots = steps.filter { $0["op"] as? String == "snapshot" }.count
    guard snapshots <= maximumSnapshots else {
      throw Invalid(text: "at most \(maximumSnapshots) snapshots, the last one included (one is taken at the end unless the last step is a snapshot)")
    }
    return steps
  }

  /// Seconds `steps` last, page load not included.
  static func duration(_ steps: [[String: Any]]) -> Double {
    steps.reduce(0) { total, step in
      switch step["op"] as? String {
      case "wait": return total + (number(step["seconds"]) ?? 0)
      case "press": return total + Double((step["keys"] as? [Any])?.count ?? 0) * tapSeconds
      case "hold": return total + (number(step["seconds"]) ?? 0)
      case "type": return total + Double((step["text"] as? String)?.count ?? 0) * typedSeconds
      case "click": return total + clickSeconds
      case "snapshot": return total + snapshotSeconds
      default: return total
      }
    }
  }

  /// One line of what a step did, for the report.
  static func describe(_ step: [String: Any]) -> String {
    func names() -> String { ((step["keys"] as? [[String: Any]]) ?? []).map { ($0["code"] as? String).flatMap { $0.isEmpty ? nil : $0 } ?? ($0["key"] as? String ?? "?") }.joined(separator: " ") }
    func seconds(_ value: Any?) -> String { text(number(value) ?? 0) + " s" }
    switch step["op"] as? String {
    case "wait": return "waited " + seconds(step["seconds"])
    case "press": return "pressed " + names()
    case "hold": return "held " + names().replacingOccurrences(of: " ", with: "+") + " for " + seconds(step["seconds"])
    case "click":
      if let selector = step["selector"] as? String { return "clicked " + selector }
      return "clicked at (\(Int(number(step["x"]) ?? 0)), \(Int(number(step["y"]) ?? 0)))"
    case "type": return "typed \"\((step["text"] as? String ?? "").prefix(40))\""
    case "snapshot": return "snapshot"
    default: return "?"
    }
  }
}
