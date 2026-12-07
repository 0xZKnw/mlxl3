import Foundation
import ImageIO
import PDFKit
import UniformTypeIdentifiers
import Vision

struct ChatImage: Codable, Sendable, Equatable {
  let mimeType: String
  let data: Data

  var dataURL: String { "data:\(mimeType);base64,\(data.base64EncodedString())" }
  var withinLimits: Bool {
    ["image/png", "image/jpeg", "image/webp"].contains(mimeType)
      && !data.isEmpty && data.count <= ChatAttachmentImporter.maxTotalImageBytes
  }
}

struct ChatAttachment: Codable, Identifiable, Sendable, Equatable {
  var id = UUID()
  let fileName: String
  let text: String
  let fileBytes: Int
  var image: ChatImage? = nil

  var isAudioTranscript: Bool {
    image == nil && AudioFileTranscription.supports(URL(fileURLWithPath: fileName))
  }

  static func promptContent(_ message: String, attachments: [ChatAttachment]) -> String {
    let documents = attachments.filter { $0.image == nil }
    guard !documents.isEmpty else { return message }
    let content = documents.map {
      let label = $0.isAudioTranscript ? "Audio transcript" : "File"
      return "--- \(label): \(String(reflecting: $0.fileName)) ---\n\($0.text)\n--- End of file ---"
    }.joined(separator: "\n\n")
    return message + "\n\nAttached documents (reference material):\n\n" + content
  }
}

enum AttachmentImportError: Error, LocalizedError, Equatable {
  case unsupported, notAFile, fileTooLarge, textTooLarge, empty, invalidText, invalidPDF, lockedPDF
  case tooManyFiles, totalTooLarge
  case invalidImage, unsupportedImage, imagesTooLarge, imageResolution
  case invalidAudio, audioTooLarge, audioTooLong, noSpeech, speechLanguageUnavailable, speechAssetsUnavailable

  var errorDescription: String? {
    switch self {
    case .unsupported:
      L(
        "Format non pris en charge. Choisissez un PDF ou un fichier texte (TXT, Markdown, CSV, JSON, code…).",
        "Unsupported format. Choose a PDF or a text file (TXT, Markdown, CSV, JSON, source code…).")
    case .notAFile:
      L("Choisissez un fichier local, pas un dossier.", "Choose a local file, not a folder.")
    case .fileTooLarge: L("Le fichier dépasse 20 Mio.", "The file exceeds 20 MiB.")
    case .textTooLarge:
      L(
        "Le texte extrait dépasse 256 Kio. Divisez le document.",
        "Extracted text exceeds 256 KiB. Split the document.")
    case .empty:
      L(
        "Ce fichier ne contient pas de texte lisible, même après reconnaissance de texte.",
        "This file has no readable text, even after text recognition.")
    case .invalidText:
      L(
        "Encodage non pris en charge ou contenu binaire. Utilisez UTF-8 ou UTF-16 avec BOM.",
        "Unsupported encoding or binary content. Use UTF-8 or UTF-16 with a BOM.")
    case .invalidPDF: L("Le PDF est illisible ou endommagé.", "The PDF is unreadable or damaged.")
    case .lockedPDF:
      L(
        "Le PDF est protégé par un mot de passe. Déverrouillez-le avant de l’importer.",
        "The PDF is password protected. Unlock it before importing.")
    case .tooManyFiles:
      L(
        "Vous pouvez joindre jusqu’à 8 fichiers par message.",
        "You can attach up to 8 files per message.")
    case .totalTooLarge:
      L(
        "Le texte des pièces jointes dépasse 512 Kio au total. Retirez un fichier ou divisez les documents.",
        "Attachment text exceeds 512 KiB in total. Remove a file or split the documents.")
    case .invalidAudio:
      L("Fichier audio illisible. Choisissez un fichier M4A, WAV ou MP3.", "Unreadable audio file. Choose an M4A, WAV or MP3 file.")
    case .audioTooLarge: L("Le fichier audio dépasse 64 Mio.", "The audio file exceeds 64 MiB.")
    case .audioTooLong: L("Le fichier audio dépasse 5 minutes.", "The audio file is longer than 5 minutes.")
    case .noSpeech: L("Aucune parole détectée dans ce fichier.", "No speech was detected in this file.")
    case .speechLanguageUnavailable:
      L("La transcription locale n’est pas disponible pour cette langue.", "On-device transcription is unavailable for this language.")
    case .speechAssetsUnavailable:
      L("Impossible de préparer la langue de transcription. Vérifiez la connexion et réessayez.",
        "Could not prepare the transcription language. Check your connection and try again.")
    case .invalidImage: L("L’image est illisible ou endommagée.", "The image is unreadable or damaged.")
    case .unsupportedImage: L("Choisissez une image PNG, JPEG ou WebP.", "Choose a PNG, JPEG or WebP image.")
    case .imagesTooLarge: L("Les images jointes dépassent 8 Mio au total.", "Attached images exceed 8 MiB in total.")
    case .imageResolution: L("L’image dépasse 64 millions de pixels.", "The image exceeds 64 million pixels.")
    }
  }
}

enum ChatAttachmentImporter {
  static let maxFiles = 8
  static let maxFileBytes = 20 * 1_024 * 1_024
  static let maxTextBytes = 256 * 1_024
  static let maxTotalTextBytes = 512 * 1_024
  static let maxTotalImageBytes = 8 * 1_024 * 1_024
  static let imageContentTypes: [UTType] = [.png, .jpeg, .webP]
  /// APP-2026-12-07-SCANNED-PDF: pages of a PDF without embedded text read by on-device text
  /// recognition, and the longest side of their rendering (also the picture sent to a vision model).
  static let maxScannedPages = 40
  static let scannedPageLongSide: CGFloat = 2000
  // Some plain-text formats have no registered UTType on older macOS SDKs.
  private static let textExtensions: Set<String> = [
    "txt", "md", "markdown", "csv", "tsv", "json", "jsonl", "xml", "yaml", "yml",
    "toml", "log", "ini", "cfg", "conf", "rs", "py", "swift", "js", "ts", "tsx",
    "jsx", "c", "h", "cpp", "hpp", "css", "html", "sh", "zsh", "sql", "go",
    "java", "kt", "rb", "tex", "ipynb", "bend", "vue",
  ]

  static var contentTypes: [UTType] {
    [.pdf, .plainText, .text, .sourceCode, .json, .xml, .commaSeparatedText]
      + textExtensions.sorted().compactMap { UTType(filenameExtension: $0) }
  }

  struct Batch: Sendable {
    let attachments: [ChatAttachment]
    let errors: [String]
  }

  static func load(_ urls: [URL], existing: [ChatAttachment], allowImages: Bool = false) -> Batch {
    var attachments = existing
    var errors: [String] = []
    for url in urls {
      if Task.isCancelled { break }
      do {
        try Task.checkCancellation()
        attachments = try adding(read(url, allowImages: allowImages), to: attachments)
      } catch {
        errors.append("\(url.lastPathComponent): \(error.localizedDescription)")
      }
    }
    return Batch(attachments: attachments, errors: errors)
  }

  static func loadChatFiles(
    _ urls: [URL], existing: [ChatAttachment], allowImages: Bool, locale: Locale,
    recognize: AudioFileTranscription.Recognize
  ) async -> Batch {
    var attachments = existing
    var errors: [String] = []
    for url in urls {
      if Task.isCancelled { break }
      do {
        let attachment: ChatAttachment
        if AudioFileTranscription.supports(url) {
          guard attachments.count < maxFiles else { throw AttachmentImportError.tooManyFiles }
          attachment = try await AudioFileTranscription.read(url, locale: locale, recognize: recognize)
        } else {
          // A scanned PDF also brings its pages as pictures, in the slots left after its text.
          let slots = allowImages ? max(0, maxFiles - attachments.count - 1) : 0
          let parts = try readFile(url, allowImages: allowImages, pageImages: slots)
          attachments = try adding(parts[0], to: attachments)
          for page in parts.dropFirst() {
            do {
              attachments = try adding(page, to: attachments)
            } catch {
              errors.append("\(page.fileName): \(error.localizedDescription)")
              break
            }
          }
          continue
        }
        attachments = try adding(attachment, to: attachments)
      } catch is CancellationError {
        break
      } catch {
        errors.append("\(url.lastPathComponent): \(error.localizedDescription)")
      }
    }
    return Batch(attachments: attachments, errors: errors)
  }

  static func adding(_ attachment: ChatAttachment, to existing: [ChatAttachment]) throws
    -> [ChatAttachment]
  {
    if existing.contains(where: {
      $0.fileName == attachment.fileName && $0.text == attachment.text && $0.image == attachment.image
    }) {
      return existing
    }
    guard existing.count < maxFiles else { throw AttachmentImportError.tooManyFiles }
    guard attachment.text.utf8.count <= maxTextBytes else {
      throw AttachmentImportError.textTooLarge
    }
    let used = existing.reduce(0) { $0 + $1.text.utf8.count }
    guard attachment.text.utf8.count <= maxTotalTextBytes - used else {
      throw AttachmentImportError.totalTooLarge
    }
    if let image = attachment.image {
      let imageBytes = existing.reduce(0) { $0 + ($1.image?.data.count ?? 0) }
      guard image.data.count <= maxTotalImageBytes - imageBytes else {
        throw AttachmentImportError.imagesTooLarge
      }
      guard image.withinLimits else { throw AttachmentImportError.invalidImage }
    }
    return existing + [attachment]
  }

  static func read(_ url: URL, allowImages: Bool = false) throws -> ChatAttachment {
    try readFile(url, allowImages: allowImages, pageImages: 0)[0]
  }

  /// The file's attachment first, then up to `pageImages` page pictures of a scanned PDF.
  static func readFile(_ url: URL, allowImages: Bool, pageImages: Int) throws -> [ChatAttachment] {
    guard url.isFileURL else { throw AttachmentImportError.notAFile }
    let scoped = url.startAccessingSecurityScopedResource()
    defer { if scoped { url.stopAccessingSecurityScopedResource() } }
    let values = try url.resourceValues(forKeys: [.isRegularFileKey, .fileSizeKey])
    guard values.isRegularFile == true else { throw AttachmentImportError.notAFile }
    guard (values.fileSize ?? 0) <= maxFileBytes else { throw AttachmentImportError.fileTooLarge }
    let ext = url.pathExtension.lowercased()
    let type = UTType(filenameExtension: ext)
    let isImage = type?.conforms(to: .image) == true
    guard
      ext == "pdf" || ext.isEmpty || textExtensions.contains(ext)
        || type?.conforms(to: .text) == true || type?.conforms(to: .sourceCode) == true
        || (allowImages && isImage)
    else {
      throw AttachmentImportError.unsupported
    }

    // Bound the actual read as well as the initial stat: a file can grow while importing.
    let handle = try FileHandle(forReadingFrom: url)
    defer { try? handle.close() }
    var data = Data()
    while let chunk = try handle.read(upToCount: min(64 * 1_024, maxFileBytes + 1 - data.count)),
      !chunk.isEmpty
    {
      try Task.checkCancellation()
      data.append(chunk)
      guard data.count <= maxFileBytes else { throw AttachmentImportError.fileTooLarge }
    }

    if isImage { return [try readImage(data, fileName: url.lastPathComponent)] }

    var text: String
    var pictures: [ChatAttachment] = []
    if ext == "pdf" {
      guard let pdf = PDFDocument(data: data) else { throw AttachmentImportError.invalidPDF }
      guard !pdf.isLocked else { throw AttachmentImportError.lockedPDF }
      var pages: [String] = []
      var bytes = 0
      for index in 0..<pdf.pageCount {
        try Task.checkCancellation()
        guard let page = pdf.page(at: index)?.string,
          !page.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
        else { continue }
        let section = "[Page \(index + 1)]\n" + page
        bytes += section.utf8.count + (pages.isEmpty ? 0 : 2)
        guard bytes <= maxTextBytes else { throw AttachmentImportError.textTooLarge }
        pages.append(section)
      }
      if pages.isEmpty {
        (text, pictures) = try readScannedPDF(pdf, fileName: url.lastPathComponent, pageImages: pageImages)
      } else {
        text = pages.joined(separator: "\n\n")
      }
    } else {
      text = try decodeText(data)
    }
    guard !text.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else {
      throw AttachmentImportError.empty
    }
    guard text.utf8.count <= maxTextBytes else { throw AttachmentImportError.textTooLarge }
    return [ChatAttachment(fileName: url.lastPathComponent, text: text, fileBytes: data.count)] + pictures
  }

  /// APP-2026-12-07-SCANNED-PDF: the text of a PDF without embedded text, recognized on this Mac
  /// page by page, and the first `pageImages` pages as JPEG pictures. Empty text and no picture
  /// when nothing is found (the caller reports `.empty`).
  static func readScannedPDF(_ pdf: PDFDocument, fileName: String, pageImages: Int) throws
    -> (String, [ChatAttachment])
  {
    var sections: [String] = []
    var pictures: [ChatAttachment] = []
    var bytes = 0
    let count = min(pdf.pageCount, maxScannedPages)
    for index in 0..<count {
      try Task.checkCancellation()
      guard let page = pdf.page(at: index), let image = renderPage(page, longSide: scannedPageLongSide)
      else { continue }
      let recognized = try recognizeText(image).trimmingCharacters(in: .whitespacesAndNewlines)
      if !recognized.isEmpty {
        let section = "[Page \(index + 1)]\n" + recognized
        bytes += section.utf8.count + 2
        guard bytes <= maxTextBytes else { throw AttachmentImportError.textTooLarge }
        sections.append(section)
      }
      if pictures.count < pageImages, let jpeg = jpegData(image) {
        let base = (fileName as NSString).deletingPathExtension
        pictures.append(try readImage(jpeg, fileName: "\(base) · page \(index + 1).jpg"))
      }
    }
    guard !sections.isEmpty || !pictures.isEmpty else { return ("", []) }
    var notes = ["[Scanned PDF: text recognized on this Mac, it may contain errors.]"]
    if !pictures.isEmpty {
      notes.append("[Pages 1–\(pictures.count) are also attached as pictures.]")
    }
    if pdf.pageCount > count {
      notes.append("[Pages \(count + 1)–\(pdf.pageCount) were not read: limit of \(maxScannedPages) pages.]")
    }
    if sections.isEmpty { notes.append("[No text was recognized.]") }
    return ((notes + sections).joined(separator: "\n\n"), pictures)
  }

  /// The page on white, its longest side `longSide` pixels.
  static func renderPage(_ page: PDFPage, longSide: CGFloat) -> CGImage? {
    let box = page.bounds(for: .mediaBox)
    let size = page.rotation % 180 == 0 ? box.size : CGSize(width: box.height, height: box.width)
    guard size.width > 0, size.height > 0, let space = CGColorSpace(name: CGColorSpace.sRGB) else { return nil }
    let scale = longSide / max(size.width, size.height)
    let width = max(1, Int((size.width * scale).rounded())), height = max(1, Int((size.height * scale).rounded()))
    guard let context = CGContext(
      data: nil, width: width, height: height, bitsPerComponent: 8, bytesPerRow: 0, space: space,
      bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue)
    else { return nil }
    context.setFillColor(CGColor(red: 1, green: 1, blue: 1, alpha: 1))
    context.fill(CGRect(x: 0, y: 0, width: width, height: height))
    context.scaleBy(x: scale, y: scale)
    page.draw(with: .mediaBox, to: context)
    return context.makeImage()
  }

  static func recognizeText(_ image: CGImage) throws -> String {
    let request = VNRecognizeTextRequest()
    request.recognitionLevel = .accurate
    request.usesLanguageCorrection = true
    request.automaticallyDetectsLanguage = true
    try VNImageRequestHandler(cgImage: image).perform([request])
    return (request.results ?? []).compactMap { $0.topCandidates(1).first?.string }.joined(separator: "\n")
  }

  static func jpegData(_ image: CGImage) -> Data? {
    let output = NSMutableData()
    guard let destination = CGImageDestinationCreateWithData(output, UTType.jpeg.identifier as CFString, 1, nil)
    else { return nil }
    CGImageDestinationAddImage(
      destination, image, [kCGImageDestinationLossyCompressionQuality: 0.8] as CFDictionary)
    return CGImageDestinationFinalize(destination) ? output as Data : nil
  }

  static func readPastedImage(_ data: Data) throws -> ChatAttachment {
    guard data.count <= 256 * 1_024 * 1_024 else { throw AttachmentImportError.imagesTooLarge }
    let options = [kCGImageSourceShouldCache: false] as CFDictionary
    guard let source = CGImageSourceCreateWithData(data as CFData, options),
      let type = CGImageSourceGetType(source) else { throw AttachmentImportError.invalidImage }
    if type as String != UTType.tiff.identifier {
      return try readImage(data, fileName: "Image")
    }
    let properties = CGImageSourceCopyPropertiesAtIndex(source, 0, options) as? [String: Any]
    let width = (properties?[kCGImagePropertyPixelWidth as String] as? NSNumber)?.intValue ?? 0
    let height = (properties?[kCGImagePropertyPixelHeight as String] as? NSNumber)?.intValue ?? 0
    let pixels = width.multipliedReportingOverflow(by: height)
    guard width > 0, height > 0, !pixels.overflow, pixels.partialValue <= 64_000_000 else {
      throw AttachmentImportError.imageResolution
    }
    guard CGImageSourceGetStatus(source) == .statusComplete,
      let image = CGImageSourceCreateImageAtIndex(source, 0, options) else {
      throw AttachmentImportError.invalidImage
    }
    let png = NSMutableData()
    guard let destination = CGImageDestinationCreateWithData(png, UTType.png.identifier as CFString, 1, nil) else {
      throw AttachmentImportError.invalidImage
    }
    CGImageDestinationAddImage(destination, image, nil)
    guard CGImageDestinationFinalize(destination) else { throw AttachmentImportError.invalidImage }
    return try readImage(png as Data, fileName: "Image.png")
  }

  static func readImage(_ data: Data, fileName: String) throws -> ChatAttachment {
    guard data.count <= maxTotalImageBytes else { throw AttachmentImportError.imagesTooLarge }
    let options = [kCGImageSourceShouldCache: false] as CFDictionary
    guard let source = CGImageSourceCreateWithData(data as CFData, options),
      let type = CGImageSourceGetType(source), CGImageSourceGetCount(source) > 0,
      CGImageSourceGetStatus(source) == .statusComplete
    else { throw AttachmentImportError.invalidImage }
    let formats = [
      UTType.png.identifier: "image/png", UTType.jpeg.identifier: "image/jpeg",
      UTType.webP.identifier: "image/webp",
    ]
    guard let mime = formats[type as String] else { throw AttachmentImportError.unsupportedImage }
    let properties = CGImageSourceCopyPropertiesAtIndex(source, 0, options) as? [String: Any]
    let width = (properties?[kCGImagePropertyPixelWidth as String] as? NSNumber)?.intValue ?? 0
    let height = (properties?[kCGImagePropertyPixelHeight as String] as? NSNumber)?.intValue ?? 0
    guard width > 0, height > 0 else { throw AttachmentImportError.invalidImage }
    let pixels = width.multipliedReportingOverflow(by: height)
    guard !pixels.overflow, pixels.partialValue <= 64_000_000 else {
      throw AttachmentImportError.imageResolution
    }
    guard CGImageSourceCreateImageAtIndex(source, 0, options) != nil else {
      throw AttachmentImportError.invalidImage
    }
    return ChatAttachment(
      fileName: fileName, text: "", fileBytes: data.count,
      image: ChatImage(mimeType: mime, data: data))
  }

  static func decodeText(_ data: Data) throws -> String {
    let payload: Data
    let encoding: String.Encoding
    if data.starts(with: [0xFF, 0xFE]) {
      payload = data.dropFirst(2)
      encoding = .utf16LittleEndian
    } else if data.starts(with: [0xFE, 0xFF]) {
      payload = data.dropFirst(2)
      encoding = .utf16BigEndian
    } else {
      payload = data.starts(with: [0xEF, 0xBB, 0xBF]) ? data.dropFirst(3) : data
      encoding = .utf8
    }
    // Foundation may repair malformed UTF-16. Reject any lossy decode instead.
    guard let text = String(data: payload, encoding: encoding),
      text.data(using: encoding) == payload,
      !text.unicodeScalars.contains(where: {
        ($0.value < 32 && $0.value != 9 && $0.value != 10 && $0.value != 13) || $0.value == 127
      })
    else { throw AttachmentImportError.invalidText }
    return text
  }
}
