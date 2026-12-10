import Foundation

/// AGENT-2026-12-05-MINECRAFT-FIXES: pi's `screenshot` tool, for a model that reads images only.
/// A pi extension (plain JavaScript, loaded with `-e`) runs the app's `--agent-screenshot` helper
/// (`AgentPreview.screenshotMode`): the HTML file opens in the app's own web view, the steps
/// play (waits, keys, clicks, typing, snapshots), and each snapshot comes back to the model as a
/// 960×640 PNG with the page's report (JavaScript errors, resources that did not load, animation
/// frames, visible text). A model without vision never gets the tool: a picture described in text
/// served it badly.
enum PiScreenshot {
  static let fileName = "mlxl3-screenshot.js"

  /// Writes the extension under `directory` (outside pi's auto-discovered `extensions/`).
  static func install(in directory: URL) throws -> URL {
    let folder = directory.appendingPathComponent("mlxl3", isDirectory: true)
    try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
    let url = folder.appendingPathComponent(fileName)
    if (try? String(contentsOf: url, encoding: .utf8)) != source {
      try Data(source.utf8).write(to: url, options: .atomic)
    }
    return url
  }

  /// The app executable the extension runs as its helper.
  static let executableVariable = "MLXL3_SCREENSHOT_HELPER"

  static let source = #"""
    // Trellis Desktop: `screenshot` tool (written by the app; changes are overwritten).
    const { execFile } = require("node:child_process");
    const fs = require("node:fs");
    const os = require("node:os");
    const path = require("node:path");

    const STEP = {
      type: "object",
      description: "Exactly one of: wait (seconds), press (key or list of keys, one after another), hold (keys held together, with seconds), click ([x, y] in the 960x640 window, or a CSS selector such as '#start'), type (text), snapshot (a label).",
      properties: {
        wait: { type: "number" },
        press: { anyOf: [{ type: "string" }, { type: "array", items: { type: "string" } }] },
        hold: { anyOf: [{ type: "string" }, { type: "array", items: { type: "string" } }] },
        seconds: { type: "number" },
        click: { anyOf: [{ type: "array", items: { type: "number" }, minItems: 2, maxItems: 2 }, { type: "string" }] },
        type: { type: "string" },
        snapshot: { type: "string" },
      },
    };

    module.exports = function (pi) {
      pi.registerTool({
        name: "screenshot",
        label: "Screenshot",
        description:
          "Open an HTML file of the project in a 960x640 browser window, optionally play steps (waits, key presses, clicks, typing), " +
          "and look at the result: you receive each snapshot as an image, with the page's JavaScript errors, console errors, " +
          "resources that failed to load and whether animation frames ran. Without steps it waits 1.5 s and takes one snapshot; " +
          "otherwise a snapshot is taken at the end unless the last step took one (4 snapshots at most). " +
          "To look at an image file instead, use read.",
        promptSnippet: "Render an HTML file and see it as an image (steps: wait, press, hold, click, type, snapshot)",
        promptGuidelines: [
          "After writing or changing a web page, game or visual HTML file, use screenshot to check that it looks and behaves as intended; fix what you see before saying it is done.",
          "For a game, use screenshot steps to get past a title screen and play a few keys, with a snapshot after each phase.",
        ],
        parameters: {
          type: "object",
          properties: {
            path: { type: "string", description: "The .html file, relative to the working directory or absolute" },
            steps: { type: "array", items: STEP, description: "Optional steps, e.g. [{\"wait\": 2}, {\"click\": \"#play\"}, {\"press\": \"Enter\"}, {\"hold\": [\"w\"], \"seconds\": 1}, {\"snapshot\": \"after moving\"}]" },
            wait: { type: "number", description: "Seconds to wait after loading before the steps (default 1.5 when there are no steps)" },
          },
          required: ["path"],
        },
        async execute(_id, params, signal, _onUpdate, ctx) {
          const fail = (text) => ({ content: [{ type: "text", text }], details: {}, isError: true });
          const helper = process.env.MLXL3_SCREENSHOT_HELPER;
          if (!helper) return fail("screenshot is not available: the Trellis app did not provide its helper.");
          const raw = String(params.path || "").replace(/^@/, "");
          const file = path.resolve(ctx.cwd, raw);
          if (!/\.html?$/i.test(file)) return fail("screenshot opens an .html file");
          if (!fs.existsSync(file)) return fail(`${raw} does not exist`);
          // The page may load the files beside it: its folder, or the working directory when it is inside.
          const cwd = path.resolve(ctx.cwd);
          const root = file.startsWith(cwd + path.sep) ? cwd : path.dirname(file);
          const pictures = fs.mkdtempSync(path.join(os.tmpdir(), "mlxl3-screenshot-"));
          try {
            const args = [
              "--agent-screenshot", root, path.relative(root, file),
              params.steps == null ? "" : JSON.stringify(params.steps),
              params.wait == null ? "" : String(params.wait), pictures,
            ];
            const output = await new Promise((resolve, reject) => {
              execFile(helper, args, { timeout: 75000, maxBuffer: 4 << 20, signal }, (error, stdout) => {
                if (stdout && stdout.trim()) resolve(stdout);
                else reject(error || new Error("the screenshot helper gave no answer"));
              });
            });
            const line = output.trim().split("\n").pop();
            const reply = JSON.parse(line);
            if (!reply.ok) return fail(`screenshot: ${reply.error}`);
            const content = [{ type: "text", text: reply.value }];
            for (const picture of reply.pictures || []) {
              content.push({ type: "image", data: fs.readFileSync(picture).toString("base64"), mimeType: "image/png" });
            }
            return { content, details: { pictures: (reply.pictures || []).length } };
          } catch (error) {
            return fail(`screenshot failed: ${error && error.message ? error.message : error}`);
          } finally {
            fs.rmSync(pictures, { recursive: true, force: true });
          }
        },
      });
    };
    """#
}
