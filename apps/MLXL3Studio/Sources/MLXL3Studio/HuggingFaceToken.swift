import Foundation
import Security

/// The user's Hugging Face write token, kept in the login Keychain only. It is passed to
/// the publishing worker as `HF_TOKEN` and never shown, logged or written elsewhere.
enum HuggingFaceToken {
  static let service = "io.mlxl3.desktop.huggingface"
  static let account = "write-token"

  private static var query: [String: Any] {
    [
      kSecClass as String: kSecClassGenericPassword,
      kSecAttrService as String: service,
      kSecAttrAccount as String: account,
    ]
  }

  /// A plausible user access token: `hf_` followed by visible ASCII, no whitespace.
  static func isPlausible(_ token: String) -> Bool {
    token.hasPrefix("hf_") && token.count >= 8 && token.count <= 256
      && token.unicodeScalars.allSatisfy { $0.value > 0x20 && $0.value < 0x7f }
  }

  static func read() -> String? {
    var request = query
    request[kSecReturnData as String] = true
    request[kSecMatchLimit as String] = kSecMatchLimitOne
    var item: CFTypeRef?
    guard SecItemCopyMatching(request as CFDictionary, &item) == errSecSuccess,
      let data = item as? Data, let token = String(data: data, encoding: .utf8),
      isPlausible(token)
    else { return nil }
    return token
  }

  @discardableResult
  static func save(_ token: String) -> Bool {
    let token = token.trimmingCharacters(in: .whitespacesAndNewlines)
    guard isPlausible(token) else { return false }
    SecItemDelete(query as CFDictionary)
    var item = query
    item[kSecValueData as String] = Data(token.utf8)
    item[kSecAttrAccessible as String] = kSecAttrAccessibleWhenUnlockedThisDeviceOnly
    return SecItemAdd(item as CFDictionary, nil) == errSecSuccess
  }

  static func delete() {
    SecItemDelete(query as CFDictionary)
  }
}
