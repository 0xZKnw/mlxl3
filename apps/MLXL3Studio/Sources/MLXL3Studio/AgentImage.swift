import CoreGraphics
import Foundation
import ImageIO

/// AGENT-2026-12-04-LOGS-FIXES F6: a picture as text, for models that read no image (Qwen4,
/// MiniCPM5 and most others in the engine): the logs show agents shipping a 3D scene or a
/// game they could never look at ("browser rendering can't be verified here"). `view_image`
/// and `preview` describe what is drawn: a brightness grid, a colour grid, the main colours,
/// and whether the picture is blank.
enum AgentImage {
  /// RGBA pixels, row by row from the top.
  struct Pixels: Equatable {
    let width: Int
    let height: Int
    let rgba: [UInt8]
  }

  /// Largest side a picture is scaled to before it is described.
  static let sampleSide = 192
  /// First line of what `--agent-image` prints, before the RGBA bytes.
  static let sampleTag = "MLXL3IMG"

  /// `--agent-image <file>`, which `view_image` runs inside the task's sandbox: ImageIO
  /// decodes the file there (a picture the model's code made never reaches a decoder outside
  /// it) as a thumbnail of at most `sampleSide` pixels, and prints
  /// `MLXL3IMG <width> <height> <picture width> <picture height>` then the RGBA rows.
  static func imageMode(arguments: [String]) -> Never {
    guard arguments.count == 3,
      let source = CGImageSourceCreateWithURL(URL(fileURLWithPath: arguments[2]) as CFURL, nil),
      CGImageSourceGetCount(source) > 0,
      let properties = CGImageSourceCopyPropertiesAtIndex(source, 0, nil) as? [CFString: Any],
      let width = (properties[kCGImagePropertyPixelWidth] as? NSNumber)?.intValue,
      let height = (properties[kCGImagePropertyPixelHeight] as? NSNumber)?.intValue,
      let thumbnail = CGImageSourceCreateThumbnailAtIndex(
        source, 0,
        [
          kCGImageSourceCreateThumbnailFromImageAlways: true, kCGImageSourceThumbnailMaxPixelSize: sampleSide,
          kCGImageSourceCreateThumbnailWithTransform: true, kCGImageSourceShouldCacheImmediately: true,
        ] as CFDictionary),
      let pixels = scaled(thumbnail)
    else {
      FileHandle.standardError.write(Data("not an image\n".utf8))
      exit(1)
    }
    FileHandle.standardOutput.write(
      Data("\(sampleTag) \(pixels.width) \(pixels.height) \(width) \(height)\n".utf8) + Data(pixels.rgba))
    exit(0)
  }

  /// What `imageMode` printed: the sample and the picture's own size; nil for anything else.
  static func sample(_ data: Data) -> (pixels: Pixels, width: Int, height: Int)? {
    guard let end = data.firstIndex(of: 10), end - data.startIndex <= 80 else { return nil }
    let fields = String(decoding: data[data.startIndex..<end], as: UTF8.self).split(separator: " ")
    guard fields.count == 5, fields[0] == sampleTag else { return nil }
    let numbers = fields.dropFirst().compactMap { Int($0) }
    guard numbers.count == 4, numbers.allSatisfy({ $0 > 0 }), numbers[0] <= sampleSide, numbers[1] <= sampleSide
    else { return nil }
    let bytes = [UInt8](data[(end + 1)...])
    guard bytes.count == numbers[0] * numbers[1] * 4 else { return nil }
    return (Pixels(width: numbers[0], height: numbers[1], rgba: bytes), numbers[2], numbers[3])
  }

  /// `image` drawn into RGBA rows from the top, its larger side at most `sampleSide`.
  static func scaled(_ image: CGImage) -> Pixels? {
    let scale = min(1, Double(sampleSide) / Double(max(1, max(image.width, image.height))))
    let width = max(1, Int(Double(image.width) * scale)), height = max(1, Int(Double(image.height) * scale))
    var rgba = [UInt8](repeating: 0, count: width * height * 4)
    let drawn = rgba.withUnsafeMutableBytes { buffer -> Bool in
      guard
        let context = CGContext(
          data: buffer.baseAddress, width: width, height: height, bitsPerComponent: 8, bytesPerRow: width * 4,
          space: CGColorSpaceCreateDeviceRGB(), bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue)
      else { return false }
      context.interpolationQuality = .medium
      context.draw(image, in: CGRect(x: 0, y: 0, width: width, height: height))
      return true
    }
    return drawn ? Pixels(width: width, height: height, rgba: rgba) : nil
  }

  /// Share of the picture that differs between two pictures of one size (any channel off by
  /// more than 24 of 255), nil when they cannot be compared.
  static func change(_ before: Pixels?, _ after: Pixels?) -> Double? {
    guard let before, let after, before.width == after.width, before.height == after.height,
      before.rgba.count == after.rgba.count, !before.rgba.isEmpty
    else { return nil }
    var changed = 0
    for index in stride(from: 0, to: before.rgba.count, by: 4) {
      for channel in 0..<3 where abs(Int(before.rgba[index + channel]) - Int(after.rgba[index + channel])) > 24 {
        changed += 1
        break
      }
    }
    return Double(changed) / Double(before.rgba.count / 4)
  }

  /// Colour names of the colour grid, by letter.
  static let colorNames: [(letter: Character, name: String)] = [
    ("k", "black"), ("w", "white"), ("s", "gray"), ("r", "red"), ("o", "orange"), ("y", "yellow"),
    ("g", "green"), ("c", "cyan"), ("b", "blue"), ("p", "purple"), ("m", "pink"), ("n", "brown"),
    (".", "transparent"),
  ]

  /// The letter of `colorNames` for one colour (alpha under 32: transparent).
  static func colorLetter(_ r: Double, _ g: Double, _ b: Double, _ a: Double) -> Character {
    guard a >= 32 else { return "." }
    let high = max(r, g, b), low = min(r, g, b), value = high / 255
    let saturation = high == 0 ? 0 : (high - low) / high
    if value < 0.16 { return "k" }
    if saturation < 0.18 { return value > 0.85 ? "w" : value < 0.3 ? "k" : "s" }
    var hue: Double
    if high == r { hue = (g - b) / (high - low) } else if high == g { hue = 2 + (b - r) / (high - low) } else { hue = 4 + (r - g) / (high - low) }
    hue = (hue * 60).truncatingRemainder(dividingBy: 360)
    if hue < 0 { hue += 360 }
    switch hue {
    case ..<15, 345...: return value < 0.55 && saturation > 0.4 ? "n" : (saturation < 0.5 && value > 0.7 ? "m" : "r")
    case ..<40: return value < 0.6 ? "n" : "o"
    case ..<70: return value < 0.45 ? "n" : "y"
    case ..<160: return "g"
    case ..<200: return "c"
    case ..<255: return "b"
    case ..<290: return "p"
    default: return "m"
    }
  }

  /// Text description of `pixels`: size, blank or not, the main colours, a brightness grid and
  /// a colour grid `columns` wide (rows halved: a character is about twice as tall as wide).
  /// `size` is the picture's own size when `pixels` is a scaled copy.
  static func describe(_ pixels: Pixels, size: (width: Int, height: Int)? = nil, columns wanted: Int = 48) -> String {
    let width = pixels.width, height = pixels.height
    guard width > 0, height > 0, pixels.rgba.count == width * height * 4 else { return "The image has no pixels." }
    let columns = max(1, min(wanted, width))
    let rows = max(1, min(height, Int((Double(columns) * Double(height) / Double(width) / 2).rounded())))
    let ramp = Array(" .:-=+*#%@")
    var brightness = "", colors = ""
    var counts: [Character: Int] = [:]
    var total = 0
    var looks = Set<String>()
    for row in 0..<rows {
      let top = row * height / rows, bottom = max(top + 1, (row + 1) * height / rows)
      for column in 0..<columns {
        let left = column * width / columns, right = max(left + 1, (column + 1) * width / columns)
        var sum = [0.0, 0.0, 0.0, 0.0], count = 0.0
        for y in top..<bottom {
          for x in left..<right {
            let at = (y * width + x) * 4
            for channel in 0..<4 { sum[channel] += Double(pixels.rgba[at + channel]) }
            count += 1
          }
        }
        let (r, g, b, a) = (sum[0] / count, sum[1] / count, sum[2] / count, sum[3] / count)
        let letter = colorLetter(r, g, b, a)
        counts[letter, default: 0] += 1
        total += 1
        colors.append(letter)
        let light = a < 32 ? 0 : (0.2126 * r + 0.7152 * g + 0.0722 * b) / 255
        let shade = ramp[min(ramp.count - 1, Int(light * Double(ramp.count)))]
        brightness.append(shade)
        looks.insert(String(letter) + String(shade))
      }
      brightness.append("\n")
      colors.append("\n")
    }
    let named = Dictionary(uniqueKeysWithValues: colorNames.map { ($0.letter, $0.name) })
    let main = counts.sorted { $0.value != $1.value ? $0.value > $1.value : $0.key < $1.key }
      .prefix(5).map { "\(named[$0.key] ?? "?") \(Int((Double($0.value) * 100 / Double(total)).rounded()))%" }
    let shown = size ?? (width, height)
    var lines = ["Image \(shown.width)×\(shown.height), shown as \(columns)×\(rows) cells. Main colours: \(main.joined(separator: ", "))."]
    // Blank: every cell has one colour and one brightness, so nothing shows at this grid's
    // resolution. Two flat halves, or a small sprite on a plain background, are not blank.
    if looks.count == 1 {
      lines.append("It looks blank: one flat colour (\(main.first ?? "?")), so nothing visible was drawn.")
    } else if (counts.values.max() ?? 0) * 100 >= total * 97 {
      lines.append("Almost all one colour (\(main.first ?? "?")): what is drawn is small or faint; look for it in the grids.")
    }
    lines.append("Brightness (space dark → @ bright):\n" + brightness)
    lines.append(
      "Colours (" + colorNames.filter { counts[$0.letter] != nil }.map { "\($0.letter) \($0.name)" }.joined(separator: ", ")
        + "):\n" + colors)
    return lines.joined(separator: "\n")
  }
}
