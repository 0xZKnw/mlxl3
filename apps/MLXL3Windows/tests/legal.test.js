import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { test } from "node:test";
import { COPYRIGHT, LICENSE_ID, licenseUrl, REPOSITORY_URL, sourceUrl, TELEGRAM_URL } from "../src/legal.js";

const repo = "https://github.com/0xZKnw/trellis";

test("released versions link their own tag", () => {
  assert.equal(REPOSITORY_URL, repo);
  assert.equal(LICENSE_ID, "GPL-3.0-or-later");
  assert.match(COPYRIGHT, /MLXL3 contributors/);
  assert.equal(sourceUrl("2.2.1"), `${repo}/tree/v2.2.1`);
  assert.equal(licenseUrl("2.2.1"), `${repo}/blob/v2.2.1/LICENSE`);
  assert.equal(sourceUrl("10.0.30"), `${repo}/tree/v10.0.30`);
});

test("dev builds and malformed versions fall back to the repository", () => {
  for (const version of [undefined, null, 2, "", "0.0.0", "dev", "2.2", "2.2.1.0", "2.2.1-beta.1", "02.2.1", "2..1",
    "2.2.1\n", " 2.2.1", "2.2.1/../../x", "2.2.1?x", "١.٢.٣", "99999999999999999999.0.0"]) {
    assert.equal(sourceUrl(version), repo, String(version));
    assert.equal(licenseUrl(version), `${repo}/blob/main/LICENSE`, String(version));
  }
});

test("deterministic fuzz never builds a URL outside a release tag", () => {
  let state = 0x9e3779b9;
  const alphabet = "0123456789./-?#%a \n";
  for (let i = 0; i < 5000; i++) {
    let text = "";
    state = (Math.imul(state, 1664525) + 1013904223) >>> 0;
    for (let n = state >>> 28; n > 0; n--) {
      state = (Math.imul(state, 1664525) + 1013904223) >>> 0;
      text += alphabet[state % alphabet.length];
    }
    const url = sourceUrl(text);
    assert.ok(url === repo || /^https:\/\/github\.com\/0xZKnw\/trellis\/tree\/v[0-9]+\.[0-9]+\.[0-9]+$/.test(url), JSON.stringify(text));
  }
});

test("the installer ships the license and the settings page shows the notice", () => {
  const config = JSON.parse(readFileSync(new URL("../src-tauri/tauri.conf.json", import.meta.url), "utf8"));
  assert.equal(config.bundle.resources["../../../LICENSE"], "LICENSE");
  assert.match(config.bundle.copyright, /GPL-3\.0-or-later/);
  const license = readFileSync(new URL("../../../LICENSE", import.meta.url), "utf8");
  assert.match(license, /^\s+GNU GENERAL PUBLIC LICENSE\n\s+Version 3, 29 June 2007/);
  const html = readFileSync(new URL("../src/index.html", import.meta.url), "utf8");
  for (const id of ["legal-copyright", "open-license", "open-source"]) assert.ok(html.includes(`id="${id}"`), id);
  assert.ok(html.includes('data-i18n="licenseNotice"'));
});

test("settings offer a star link that opens the repository", () => {
  const html = readFileSync(new URL("../src/index.html", import.meta.url), "utf8");
  assert.ok(html.includes('id="open-star"'));
  assert.ok(html.includes('data-i18n="supportNotice"') && html.includes('data-i18n="starOnGitHub"'));
  const app = readFileSync(new URL("../src/app.js", import.meta.url), "utf8");
  assert.match(app, /\$\("open-star"\)\.onclick = \(\) => invoke\("open_url", \{ url: REPOSITORY_URL \}\)/);
});

test("settings offer the Telegram channel where releases are announced", () => {
  assert.equal(TELEGRAM_URL, "https://t.me/mlxl3");
  const html = readFileSync(new URL("../src/index.html", import.meta.url), "utf8");
  assert.ok(html.includes('<button id="open-telegram" class="glass-button" data-i18n="telegramChannel">'));
  const app = readFileSync(new URL("../src/app.js", import.meta.url), "utf8");
  assert.match(app, /\$\("open-telegram"\)\.onclick = \(\) => invoke\("open_url", \{ url: TELEGRAM_URL \}\)/);
});
