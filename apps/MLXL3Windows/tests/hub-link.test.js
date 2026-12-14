// trellis:// links (Hugging Face "Use this model → Trellis"): what Models shows for each payload the
// Rust parser (core/src/deeplink.rs) hands over, and that the link path never downloads.
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { test } from "node:test";
import { linkError, linkRefusal } from "../src/hub-link.js";
import { KEYS, translator } from "../src/i18n.js";

const app = readFileSync(new URL("../src/app.js", import.meta.url), "utf8");
const main = readFileSync(new URL("../src-tauri/src/main.rs", import.meta.url), "utf8");
const config = JSON.parse(readFileSync(new URL("../src-tauri/tauri.conf.json", import.meta.url), "utf8"));
const en = translator("en");
const fr = translator("fr");

test("an accepted link opens the repository", () => {
  assert.equal(linkError({ repo: "turboderp/Qwen3.8-27B-exl3", revision: null }, en), null);
  assert.equal(linkError({ repo: "a/b", revision: "4.0bpw" }, fr), null);
});

test("every parser error has a message in both languages", () => {
  for (const key of ["linkUnsupported", "linkParameter", "linkMissingRepo", "linkInvalidRepo", "linkInvalidRevision", "linkNotExl3", "linkNotice"]) {
    assert.ok(KEYS.includes(key), key);
  }
  assert.equal(linkError({ error: "linkInvalidRepo", name: null }, en), en("linkInvalidRepo"));
  assert.equal(linkError({ error: "linkParameter", name: "file" }, en), "Link parameter refused: file.");
  assert.equal(linkError({ error: "linkParameter", name: "file" }, fr), "Paramètre de lien refusé : file.");
});

test("malformed payloads are refused, never opened", () => {
  for (const payload of [null, undefined, "mlxl3://x", 7, {}, { repo: "" }, { repo: 3 }]) {
    assert.notEqual(linkError(payload, en), null, JSON.stringify(payload));
  }
  // An unknown error key falls back to the generic refusal instead of a missing translation.
  assert.equal(linkError({ error: "toString", name: null }, en), en("linkUnsupported"));
  assert.equal(linkError({ error: "linkParameter", name: "‮x".repeat(40) }, en).includes("‮"), false);
  assert.ok(linkError({ error: "linkParameter", name: "y".repeat(500) }, en).length < 80);
});

test("a repository without an EXL3 checkpoint is refused by name", () => {
  assert.equal(linkRefusal("Qwen/Qwen3-0.6B", 0, en),
    "Qwen/Qwen3-0.6B is not an EXL3 model: no complete EXL3 checkpoint at this revision. Trellis only downloads EXL3 models.");
  assert.equal(linkRefusal("a/b", 1, en), null);
});

function body(source, start) {
  const from = source.indexOf(start);
  assert.ok(from >= 0, start);
  const next = source.indexOf("\n}\n", from);
  return source.slice(from, next);
}

test("the link path opens a page and never starts a download", () => {
  for (const name of ["async function openHubLink", "function refuseHubLink"]) {
    const code = body(app, name);
    assert.doesNotMatch(code, /startDownload|hub_download|hub_resume/, name);
  }
  assert.match(app, /listen\("hub-link", \(\{ payload \}\) => openHubLink\(payload\)/);
  assert.match(app, /invoke\("hub_links_ready"\)/);
  for (const name of ["fn deliver_hub_link", "fn hub_link_payload", "fn hub_links_ready"]) {
    assert.doesNotMatch(body(main, name), /download/i, name);
  }
});

test("the installer registers Trellis and legacy MLXL3 links and a second launch hands over its link", () => {
  assert.deepEqual(config.plugins["deep-link"].desktop.schemes, ["trellis", "mlxl3"]);
  assert.match(main, /tauri_plugin_single_instance::init/);
  assert.ok(main.indexOf("tauri_plugin_single_instance::init") < main.indexOf("tauri_plugin_deep_link::init"),
    "single-instance must be registered first");
});
