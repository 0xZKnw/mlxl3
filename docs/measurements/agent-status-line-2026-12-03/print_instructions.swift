// AGENT-2026-12-03-STATUS-LINE: prints what the Desktop app sends for an Agent task on a copy
// with default permissions: the system instructions (`AgentSandbox.instructions`) and the
// permissions written to project.json. Compiled with the production Agent sources.
import Foundation

@main
struct PrintInstructions {
  static func main() throws {
    let permissions = AgentPermissions()
    let encoded = try JSONEncoder().encode(permissions)
    let output: [String: Any] = [
      "instructions": AgentSandbox.instructions(for: permissions, direct: false),
      "permissions": try JSONSerialization.jsonObject(with: encoded),
      "tools": AgentTools.names(permissions),
    ]
    let data = try JSONSerialization.data(withJSONObject: output, options: [.prettyPrinted, .sortedKeys])
    FileHandle.standardOutput.write(data)
  }
}
