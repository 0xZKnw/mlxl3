import assert from "node:assert/strict";
import { Buffer } from "node:buffer";
import { after, before, test } from "node:test";
import { mkdir, readFile } from "node:fs/promises";
import { createServer } from "node:http";
import { createHash } from "node:crypto";
import { extname } from "node:path";
import { chromium } from "playwright";
import { FlowField, relief } from "./aurora.js";
import AxeBuilder from "@axe-core/playwright";
const root = new URL("./", import.meta.url);
const command = "brew install --cask 0xzknw/mlxl3/mlxl3-desktop";
const latestApi = "https://api.github.com/repos/0xZKnw/trellis/releases/latest";
const api = "https://api.github.com/repos/0xZKnw/trellis/releases?per_page=30";
const releases = "https://github.com/0xZKnw/trellis/releases";
function release(tag, day, prefix = "MLXL3") {
  return {
    name: "Trellis Desktop " + tag,
    tag_name: tag,
    draft: false,
    prerelease: tag.includes("-beta."),
    published_at: "2026-03-0" + day + "T12:00:00Z",
    assets: ["b123-Apple-Silicon.dmg", "Windows-x64-setup.exe"].map(
      (suffix) => {
        const name = prefix + "-Desktop-" + tag + "-" + suffix;
        return {
          name,
          state: "uploaded",
          size: 26014387,
          browser_download_url: releases + "/download/" + tag + "/" + name,
        };
      },
    ),
  };
}
const beta = release("v4.1.0-beta.2", 1);
const directLinks = (p) =>
  p.locator(".downloads a").evaluateAll((nodes) => nodes.map((a) => a.href));
let server, browser, origin;
before(async () => {
  server = createServer(async (req, res) => {
    try {
      const path = new URL(req.url, "http://localhost").pathname;
      const name = path === "/" ? "index.html" : path.slice(1);
      const data = await readFile(new URL(name, root));
      const mime = {
        ".html": "text/html",
        ".js": "text/javascript",
        ".css": "text/css",
        ".webp": "image/webp",
        ".ttf": "font/ttf",
        ".woff2": "font/woff2",
        ".png": "image/png",
        ".sh": "text/plain",
      };
      res.writeHead(200, {
        "Content-Type": mime[extname(name)] ?? "text/plain",
      });
      res.end(data);
    } catch {
      res.writeHead(404);
      res.end();
    }
  });
  await new Promise((resolve, reject) => {
    server.once("error", reject);
    server.listen(0, "127.0.0.1", resolve);
  });
  origin = `http://127.0.0.1:${server.address().port}`;
  browser = await chromium.launch({ args: ["--enable-unsafe-swiftshader"] });
});
after(async () => {
  await browser?.close();
  if (server?.listening) await new Promise((r) => server.close(r));
});
async function visit(
  options,
  fn,
  reply = { json: [beta] },
  latest = { json: { ...release("v2.5.20", 1), name: "MLXL3 Desktop" } },
) {
  const context = await browser.newContext({
    reducedMotion: "reduce",
    ...options,
  });
  const page = await context.newPage();
  try {
    page.setDefaultTimeout(6000);
    await page.route("https://api.github.com/**", (route) => {
      if (route.request().url() === latestApi) return route.fulfill(latest);
      assert.equal(route.request().url(), api);
      return route.fulfill(reply);
    });
    await page.goto(origin);
    await page.waitForLoadState("networkidle");
    await page.evaluate(() => document.fonts.ready);
    await fn(page);
  } finally {
    await context.close();
  }
}
test("Trellis domain serves the installer, metadata and legacy redirects", async () => {
  const site = "https://trellis.0xzknw.tech/";
  await visit({ javaScriptEnabled: false }, async (p) => {
    assert.equal(
      await p.locator('link[rel="canonical"]').getAttribute("href"),
      site,
    );
    assert.equal(
      await p.locator('meta[property="og:url"]').getAttribute("content"),
      site,
    );
    assert.equal(
      await p.locator('meta[property="og:image"]').getAttribute("content"),
      site + "assets/trellis-steel.png",
    );
    assert.equal(
      await p.locator("code").filter({ hasText: "curl -fsSL" }).textContent(),
      `curl -fsSL ${site}install.sh | bash`,
    );
  });
  const read = (file) => readFile(new URL(file, root), "utf8");
  assert.ok(
    (await read("robots.txt")).includes("Sitemap: " + site + "sitemap.xml"),
  );
  assert.ok((await read("sitemap.xml")).includes(`<loc>${site}</loc>`));
  const redirects = (await read("_redirects")).trim().split(/\r?\n/);
  for (const host of ["mlxl3.0xzknw.tech", "mlxl3.netlify.app"]) {
    assert.ok(redirects.includes(`https://${host}/* ${site}:splat 301!`));
  }
  assert.ok(!redirects.some((rule) => rule.startsWith(site)));
});
test("Trellis, official artwork, beta downloads and layout at 27 viewport and type sizes", async () => {
  await visit({}, async (p) => {
    assert.match(await p.title(), /^Trellis —/);
    assert.doesNotMatch(await p.locator("body").innerText(), /mlxl3/i);
    for (const [name, art] of [
      ["trellis", "AppIcon"],
      ["trellis-steel", "AppDockIcon"],
    ]) {
      assert.deepEqual(
        await readFile(new URL("assets/" + name + ".png", root)),
        await readFile(
          new URL("../apps/MLXL3Studio/Resources/" + art + ".png", root),
        ),
      );
    }
    const release =
      "https://github.com/0xZKnw/trellis/releases/download/v4.1.0-beta.2/MLXL3-Desktop-v4.1.0-beta.2-";
    assert.deepEqual(
      await p
        .locator(".downloads a")
        .evaluateAll((nodes) => nodes.map((a) => a.href)),
      [release + "b123-Apple-Silicon.dmg", release + "Windows-x64-setup.exe"],
    );
    for (const [width, height] of [
      [320, 568],
      [390, 844],
      [600, 760],
      [601, 800],
      [667, 375],
      [820, 1000],
      [821, 700],
      [1024, 768],
      [1440, 900],
    ]) {
      await p.setViewportSize({ width, height });
      for (const zoom of [100, 180, 200]) {
        await p.evaluate((v) => {
          document.documentElement.style.fontSize = v + "%";
        }, zoom);
        const result = await p.evaluate(() => {
          const overlaps = [];
          const boxes = [
            ...document.querySelectorAll("header,.emblem,.pitch,.bar"),
          ].map((node) => node.getBoundingClientRect());
          for (const [i, b] of boxes.entries())
            for (const a of boxes.slice(i + 1))
              if (
                b.left < a.right &&
                a.left < b.right &&
                b.top < a.bottom &&
                a.top < b.bottom
              )
                overlaps.push([a, b]);
          return {
            width: document.documentElement.scrollWidth,
            overlaps,
            bottom: document.querySelector(".meta").getBoundingClientRect()
              .bottom,
          };
        });
        const info = JSON.stringify({ width, height, zoom, result });
        assert.ok(result.width <= width, info);
        assert.equal(result.overlaps.length, 0, info);
        if (zoom === 100 && height >= 700)
          assert.ok(result.bottom <= height, info);
      }
      await p.evaluate(() => {
        document.documentElement.style.fontSize = "100%";
      });
      if (process.env.MLXL3_SCREENSHOTS && [390, 1440].includes(width)) {
        await mkdir(process.env.MLXL3_SCREENSHOTS, { recursive: true });
        await p.screenshot({
          path: process.env.MLXL3_SCREENSHOTS + "/fullscreen-" + width + ".png",
        });
        await p.screenshot({
          path: process.env.MLXL3_SCREENSHOTS + "/tour-" + width + ".png",
          fullPage: true,
        });
      }
    }
    for (const name of ["main.js", "aurora.js", "styles.css"]) {
      const hash = createHash("sha256")
        .update(await readFile(new URL(name, root)))
        .digest("hex")
        .slice(0, 12);
      assert.equal(
        await p
          .locator(`[src^="${name}"],[href^="${name}"]`)
          .getAttribute(name.endsWith(".css") ? "href" : "src"),
        name + "?v=" + hash,
      );
    }
    assert.equal(await p.locator("header nav svg").count(), 2);
    for (const [name, url] of [
      ["GitHub", "https://github.com/0xZKnw/trellis"],
      ["Discord", "https://discord.gg/9hU46NVNnY"],
    ])
      assert.equal(
        await p.getByRole("link", { name, exact: true }).getAttribute("href"),
        url,
      );
    assert.deepEqual(
      (await new AxeBuilder({ page: p }).analyze()).violations.map((v) => v.id),
      [],
    );
  });
});
test("copy exactly the stable install command, including from the keyboard", async () => {
  await visit(
    { permissions: ["clipboard-read", "clipboard-write"] },
    async (p) => {
      await p.getByRole("link", { name: "Homebrew · Stable" }).click();
      await p.locator("#install-command").waitFor();
      assert.equal(await p.locator("#install-command").innerText(), command);
      assert.equal(
        await p
          .locator('a[href="https://github.com/0xZKnw/homebrew-mlxl3"]')
          .count(),
        1,
      );
      await p.getByRole("button", { name: "Copy install command" }).focus();
      await p.keyboard.press("Enter");
      await p.waitForFunction(
        () => document.querySelector("#status").textContent === "Copied.",
      );
      assert.equal(
        await p.evaluate(() => navigator.clipboard.readText()),
        command,
      );
      const response = await p.request.get(origin + "/install.sh");
      assert.equal(response.status(), 200);
      assert.match(await response.text(), /--channel stable or --channel beta/);
    },
  );
});
test("unavailable clipboard selects the full command; no-JS page keeps links and command", async () => {
  await visit({}, async (p) => {
    await p.evaluate(() =>
      Object.defineProperty(navigator, "clipboard", {
        value: { writeText: () => Promise.reject(new Error("denied")) },
        configurable: true,
      }),
    );
    await p.locator("summary").last().click();
    await p.locator("#copy").click();
    await p.waitForFunction(() =>
      document.querySelector("#status").textContent.includes("selected"),
    );
    assert.equal(
      await p.evaluate(() => window.getSelection().toString()),
      command,
    );
  });
  await visit({ javaScriptEnabled: false }, async (p) => {
    assert.equal(await p.locator("#copy").isVisible(), false);
    assert.equal(await p.locator("#install-command").textContent(), command);
    assert.ok(await p.getByRole("link", { name: "Discord" }).isVisible());
    assert.deepEqual(await directLinks(p), [releases, releases]);
  });
});
test("continuous waves, local pointer response and motion preferences use the real renderer", async () => {
  await visit({ viewport: { width: 900, height: 600 } }, async (p) => {
    await p.locator(".hero.ready").waitFor();
    const plate = p.locator(".graphite-still");
    assert.ok(await plate.isVisible());
    const commands = await p.locator(".command").allTextContents();
    assert.equal(commands.length, 2);
    for (const text of commands) assert.doesNotMatch(text, /[❯>]/);
    const original = await plate.evaluate((c) => c.toDataURL());
    await p.evaluate(() => {
      const gl = document.querySelector("#graphite").getContext("webgl");
      if (!gl) throw new Error("WebGL required for animated-path test");
      const pending = new Map();
      let id = 0,
        draws = 0,
        sample;
      window.requestAnimationFrame = (callback) => {
        pending.set(++id, callback);
        return id;
      };
      window.cancelAnimationFrame = (id) => pending.delete(id);
      const draw = gl.drawArrays.bind(gl);
      gl.drawArrays = (...args) => {
        draw(...args);
        draws++;
        if (!sample) return;
        // Read inside the draw, before the compositor discards its buffer.
        for (const x of [430, 655]) {
          const data = new Uint8Array(130 * 100 * 4);
          gl.readPixels(x, 150, 130, 100, gl.RGBA, gl.UNSIGNED_BYTE, data);
          let hash = 2166136261,
            visible = 0;
          for (const value of data) {
            hash = Math.imul(hash ^ value, 16777619);
            if (value > 5) visible++;
          }
          sample.push({ hash, visible });
        }
      };
      window.advance = (frames) => {
        for (let step = 0; step < frames; step++) {
          sample = step === frames - 1 ? [] : undefined;
          const callbacks = [...pending.values()];
          pending.clear();
          for (const callback of callbacks) callback(1000 + step * 16);
        }
        return { sample, draws, pending: pending.size };
      };
    });
    const advance = (frames) => p.evaluate((n) => window.advance(n), frames);
    const motion = async (reduced) => {
      await p.emulateMedia({
        reducedMotion: reduced ? "reduce" : "no-preference",
      });
      await p.waitForFunction(
        (value) => document.querySelector(".graphite-still").hidden === value,
        !reduced,
        { polling: 10 },
      );
    };
    await p.mouse.move(720, 400);
    assert.equal((await advance(8)).draws, 0);
    assert.equal(await plate.evaluate((c) => c.toDataURL()), original);
    await motion(false);
    const start = (await advance(1)).sample;
    const idle = (await advance(46)).sample;
    assert.ok(idle.every((region) => region.visible > 100));
    assert.notEqual(start[1].hash, idle[1].hash);
    await motion(true);
    assert.equal((await advance(8)).pending, 0);
    assert.equal(await plate.evaluate((c) => c.toDataURL()), original);
    await motion(false);
    await p.mouse.move(660, 425);
    await p.mouse.move(750, 395, { steps: 8 });
    await p.mouse.move(899, 400);
    await advance(1);
    const ripple = (await advance(46)).sample;
    assert.ok(ripple[0].visible > 100);
    assert.notEqual(idle[1].hash, ripple[1].hash);
    await p.evaluate(() => {
      window.contextLoss = document
        .querySelector("#graphite")
        .getContext("webgl")
        .getExtension("WEBGL_lose_context");
      window.contextLoss.loseContext();
    });
    await p.waitForFunction(
      () => !document.querySelector(".graphite-still").hidden,
      undefined,
      { polling: 10 },
    );
    assert.equal((await advance(8)).pending, 0);
    assert.equal(await plate.evaluate((c) => c.toDataURL()), original);
    await p.evaluate(() => window.contextLoss.restoreContext());
    await p.waitForFunction(
      () => document.querySelector(".graphite-still").hidden,
      undefined,
      { polling: 10 },
    );
    assert.ok((await advance(8)).sample[1].visible > 100);
  });
});
test("without WebGL the textured background and installer remain usable", async () => {
  await visit({ reducedMotion: "no-preference" }, async (p) => {
    await p.addInitScript(() => {
      const get = window.HTMLCanvasElement.prototype.getContext;
      window.HTMLCanvasElement.prototype.getContext = function (type, ...args) {
        return type === "webgl" ? null : get.call(this, type, ...args);
      };
    });
    await p.reload();
    await p.locator(".hero.ready").waitFor();
    const plate = p.locator(".graphite-still");
    assert.ok(await plate.isVisible());
    assert.ok(
      await plate.evaluate((c) =>
        c
          .getContext("2d")
          .getImageData(0, 0, c.width, c.height)
          .data.some((v) => v > 90),
      ),
    );
    await p.locator("summary").last().click();
    assert.ok(
      await p.getByRole("button", { name: "Copy install command" }).isVisible(),
    );
  });
});

test("Eulerian grid projects velocity, transports passive dye and dissipates after release", () => {
  for (const [w, h] of [
    [8, 16],
    [32, 20],
    [64, 40],
    [20, 64],
  ]) {
    const f = new FlowField(w, h);
    assert.equal(f.step(1 / 60), false);
    const flux = () => {
      let squares = 0;
      for (let j = 0; j < h; j++)
        for (let i = 0; i < w; i++) {
          const k = j * w + i;
          squares +=
            (f.u[k] - (i ? f.u[k - 1] : 0) + f.v[k] - (j ? f.v[k - w] : 0)) **
            2;
        }
      return squares;
    };
    f.stir(0.25, 0.65, 0.77, 0.52);
    for (let row = 0; row < h; row++) {
      if (
        row / (h - 1) < 0.52 - 2.2 / (h - 1) - 0.075 ||
        row / (h - 1) > 0.65 + 2.2 / (h - 1) + 0.075
      )
        assert.ok(f.dye.slice(row * w, row * w + w).every((v) => v === 0));
    }
    const before = flux();
    f.project();
    assert.ok(before > 1 && flux() < before * 0.28);
    for (let i = 0; i < 16; i++) f.step(1 / 60);
    assert.ok(Math.max(...f.dye) > 0.1);
    assert.ok(f.dye.every((v) => Number.isFinite(v) && v >= 0 && v <= 1));
    // In a uniform rightward current a compact dye spot must move downstream.
    const tracer = new FlowField(32, 20);
    tracer.active = true;
    tracer.u.fill(7);
    tracer.dye[9 * 32 + 12] = 1;
    tracer.step(1 / 30);
    assert.ok(tracer.dye[9 * 32 + 13] > 0.1 && tracer.dye[9 * 32 + 11] === 0);
    for (let j = 0; j < h; j++) assert.equal(f.u[(j + 1) * w - 1], 0);
    for (let i = 0; i < w; i++) assert.equal(f.v[(h - 1) * w + i], 0);
    for (let step = 0; step < 750 && f.active; step++) f.step(1 / 60);
    assert.equal(f.active, false);
    assert.ok(f.dye.every((v) => v === 0));
    assert.deepEqual([...f.pixels.slice(0, 4)], [128, 128, 0, 255]);
  }
});

test("the light travels while ASCII changes shape on fixed Retina cells", async () => {
  await visit(
    {
      viewport: { width: 900, height: 600 },
      deviceScaleFactor: 2,
      reducedMotion: "no-preference",
    },
    async (p) => {
      // Seven alternating left/right bars make cell alignment and character changes observable.
      const fixtures = await p.evaluate(() => {
        const c = document.createElement("canvas");
        c.width = 140;
        c.height = 32;
        const ctx = c.getContext("2d");
        ctx.fillStyle = "white";
        for (let i = 0; i < 7; i++)
          ctx.fillRect(20 * i + (i % 2 ? 12 : 4), 8, 4, 16);
        const atlas = c.toDataURL().split(",")[1];
        c.width = 128;
        c.height = 256;
        ctx.fillStyle = "#f00000";
        ctx.fillRect(0, 171, 128, 5);
        ctx.globalAlpha = 0.59;
        ctx.fillRect(0, 124, 128, 31);
        return [atlas, c.toDataURL().split(",")[1]];
      });
      for (const [asset, source] of [
        ["ascii-glyphs.png", fixtures[0]],
        ["aurora-light.webp", fixtures[1]],
        ["trellis-steel.png", fixtures[0]],
      ]) {
        await p.route("**/assets/" + asset, (route) =>
          route.fulfill({
            contentType: "image/png",
            body: Buffer.from(source, "base64"),
          }),
        );
      }
      await p.addInitScript(() => {
        const proto = window.WebGLRenderingContext.prototype;
        const uniform = proto.uniform1f,
          draw = proto.drawArrays;
        proto.uniform1f = function (loc, value) {
          uniform.call(this, loc, window.testPhase ?? value);
        };
        proto.drawArrays = function (...args) {
          draw.apply(this, args);
          if (!window.captureCells) return;
          window.captureCells = false;
          const h = this.drawingBufferHeight,
            left = 1380,
            width = 80;
          const data = new Uint8Array(h * width * 4);
          this.readPixels(
            left,
            0,
            width,
            h,
            this.RGBA,
            this.UNSIGNED_BYTE,
            data,
          );
          const at = (x, y, ch) => data[((h - y - 1) * width + x) * 4 + ch];
          let ink = 0,
            escaped = 0;
          const alpha = [],
            signatures = [];
          for (let y = 0; y < h; y++) {
            alpha.push(
              Math.max(...Array.from({ length: width }, (_, x) => at(x, y, 3))),
            );
            for (let x = 0; x < width; x++) {
              const g = at(x, y, 1);
              if (g <= 3) continue;
              ink++;
              const sx = x % 10,
                sy = y % 16;
              if (
                (sx !== 2 && sx !== 3 && sx !== 6 && sx !== 7) ||
                sy < 4 ||
                sy > 11
              )
                escaped++;
            }
          }
          for (let y = 8; y < h; y += 16)
            for (let x = 0; x < width; x += 10) {
              const a = at(x + 2, y, 1),
                b = at(x + 6, y, 1);
              signatures.push(a + b > 9 ? a / (a + b) : -1);
            }
          window.cellSample = { alpha, ink, escaped, signatures };
        };
      });
      await p.reload();
      await p.waitForFunction(
        () =>
          document.querySelector(".hero.ready") &&
          document.querySelector(".graphite-still").hidden,
      );
      async function sample(t) {
        await p.evaluate((phase) => {
          window.cellSample = null;
          window.testPhase = phase;
          window.captureCells = true;
        }, t);
        await p.waitForFunction(() => window.cellSample);
        return p.evaluate(() => window.cellSample);
      }
      const first = await sample(0),
        later = await sample(3);
      const crest = (a) => a.indexOf(Math.max(...a));
      assert.equal(first.alpha.length, 1200);
      const old = crest(first.alpha);
      assert.ok(
        first.alpha[old] > 60 && Math.abs(crest(later.alpha) - old) > 30,
      );
      assert.ok(
        later.alpha[old] < first.alpha[old] * 0.04,
        "the old crest should clear",
      );
      for (const sample of [first, later]) {
        assert.ok(
          sample.ink > 700,
          "render enough of the real grid to check its borders",
        );
        assert.equal(
          sample.escaped,
          0,
          "glyph coverage escaped its fixed atlas shape",
        );
      }
      const changed = first.signatures.filter(
        (v, i) =>
          v >= 0 &&
          later.signatures[i] >= 0 &&
          Math.abs(v - later.signatures[i]) > 0.7,
      ).length;
      assert.ok(
        changed > 12,
        "passing light must replace the glyph within the same cell",
      );
    },
  );
});
test("tour: each of four views × both themes, keyboard preview and return to download", async () => {
  await visit({}, async (p) => {
    await p.getByRole("link", { name: "Explore Trellis" }).click();
    const radio = p.getByRole("radio");
    assert.equal(await radio.count(), 4);
    for (const light of [false, true]) {
      if (light)
        await p.getByRole("button", { name: "Use light theme" }).click();
      assert.equal(await p.locator("html.light").count(), Number(light));
      await radio.first().focus();
      for (const [name, file] of [
        ["Agent", "chat"],
        ["Models", "models-hub"],
        ["Images", "svg-result"],
        ["Server", "server-online"],
      ]) {
        assert.ok(await p.getByRole("radio", { name }).isChecked());
        const link = p.getByRole("link", {
          name: "Enlarge " + name + " preview",
        });
        assert.equal(await p.locator("figure a:visible").count(), 1);
        await link.focus();
        await p.keyboard.press("Enter");
        const photo = p.locator("dialog[open] img");
        assert.equal(
          await photo.getAttribute("src"),
          origin + "/assets/" + file + ".webp",
        );
        assert.deepEqual(
          await photo.evaluate(async (img) => {
            await img.decode();
            return [img.naturalWidth, img.naturalHeight];
          }),
          [2240, 1464],
        );
        await p.getByRole("button", { name: "Zoom in" }).click();
        assert.ok(
          await p
            .locator(".viewport")
            .evaluate((el) => el.scrollWidth > el.clientWidth),
        );
        await p.getByRole("button", { name: "Fit to screen" }).click();
        assert.ok(
          await p
            .locator(".viewport")
            .evaluate((el) => el.scrollWidth === el.clientWidth),
        );
        if (light)
          await p.getByRole("button", { name: "Close preview" }).click();
        else await p.keyboard.press("Escape");
        assert.ok(await link.evaluate((a) => document.activeElement === a));
        await p.getByRole("radio", { name }).focus();
        await p.keyboard.press("ArrowRight");
      }
      assert.ok(await radio.first().isChecked());
    }
    await p.locator("summary").first().click();
    await p.getByRole("link", { name: "System requirements" }).click();
    await p.locator("#requirements").waitFor();
    await p.getByRole("link", { name: "Back to downloads" }).click();
    assert.equal(new URL(p.url()).hash, "#download");
  });
});
test("Windows emphasis, motion pause and independent fallback when the atlas fails", async () => {
  await visit(
    {
      userAgent: "Mozilla/5.0 (Windows NT 10.0; Win64; x64)",
      reducedMotion: "no-preference",
    },
    async (p) => {
      assert.ok(
        await p
          .locator(".windows")
          .evaluate(
            (a) =>
              getComputedStyle(a).backgroundColor ===
              getComputedStyle(document.documentElement).color,
          ),
      );
      await p.getByRole("button", { name: "Pause animation" }).click();
      assert.ok(await p.locator(".graphite-still").isVisible());
      await p.getByRole("button", { name: "Play animation" }).click();
      assert.ok(await p.locator(".graphite-still").isHidden());
      await p.route("**/ascii-glyphs.png", (route) => route.abort());
      await p.reload();
      assert.equal(
        await p.locator(".emblem").evaluate((e) => getComputedStyle(e).opacity),
        "1",
      );
      assert.equal(await p.locator(".downloads a:visible").count(), 2);
    },
  );
});

test("mobile preview pans at full size and works without JavaScript as a direct link", async () => {
  for (const javaScriptEnabled of [true, false]) {
    await visit(
      {
        viewport: { width: 390, height: 844 },
        hasTouch: true,
        javaScriptEnabled,
      },
      async (p) => {
        await p.locator("label").nth(2).tap();
        const link = p.getByRole("link", { name: "Enlarge Images preview" });
        await link.tap();
        if (!javaScriptEnabled) {
          await p.waitForURL("**/assets/svg-result.webp");
          assert.equal(new URL(p.url()).pathname, "/assets/svg-result.webp");
          return;
        }
        await p.locator("#zoom").tap();
        const view = p.locator(".viewport");
        assert.ok(
          await view.evaluate((e) => {
            e.scrollLeft = 220;
            return e.scrollLeft === 220 && e.clientWidth <= 390;
          }),
        );
        await p.getByRole("button", { name: "Close preview" }).tap();
        assert.ok(await p.locator("dialog").isHidden());
        await p.getByRole("button", { name: "Use light theme" }).click();
        const report = await new AxeBuilder({ page: p }).analyze();
        assert.deepEqual(
          report.violations.map((v) => v.id),
          [],
        );
      },
    );
  }
});

test("gallery steps through every preview in both directions and returns to the selected view", async () => {
  await visit({ viewport: { width: 390, height: 844 } }, async (p) => {
    const files = ["chat", "models-hub", "svg-result", "server-online"];
    const dialog = p.getByRole("dialog");
    const link = p.locator("figure a:visible");
    await link.click();
    for (const [action, expected] of [
      ["ArrowLeft", [3, 2, 1, 0]],
      ["ArrowRight", [1, 2, 3, 0]],
      ["Next preview", [1, 2, 3, 0]],
      ["Previous preview", [3, 2, 1, 0]],
    ]) {
      for (const index of expected) {
        await p.locator("#zoom").click();
        if (action.startsWith("Arrow")) await p.keyboard.press(action);
        else await dialog.getByRole("button", { name: action }).click();
        assert.equal(
          await dialog.locator("img").getAttribute("src"),
          origin + "/assets/" + files[index] + ".webp",
        );
        assert.ok(await p.getByRole("radio").nth(index).isChecked());
        assert.equal(await p.locator("#zoom").textContent(), "Zoom in");
        assert.ok(
          await dialog.evaluate((el) => el.scrollWidth === el.clientWidth),
        );
      }
    }
    await p.keyboard.press("ArrowRight");
    await p.locator("#zoom").click();
    await p.locator(".viewport").focus();
    await p.keyboard.press("ArrowRight");
    assert.ok(await p.getByRole("radio", { name: "Models" }).isChecked());
    await p.keyboard.press("Escape");
    await p.locator("figure a:visible:focus").waitFor();
    assert.equal(await link.getAttribute("href"), "assets/models-hub.webp");
  });
});

test("The stable release stays selected even outside the list and during Windows packaging", async () => {
  const stable = release("v4.1.0", 3, "Trellis");
  const next = release("v4.2.0-beta.1", 4, "Trellis");
  for (const complete of [true, false]) {
    const assets = stable.assets.slice(0, complete ? 2 : 1);
    await visit(
      {},
      async (p) => {
        assert.deepEqual(await directLinks(p), [
          stable.assets[0].browser_download_url,
          complete ? stable.assets[1].browser_download_url : releases,
        ]);
        if (complete)
          assert.equal(
            await p.locator(".meta a").first().getAttribute("href"),
            releases + "/tag/v4.1.0",
          );
      },
      { json: [next, beta] },
      { json: { ...stable, assets } },
    );
  }
});

test("The preview channel ignores inconsistent tags and skips drafts and engine releases", async () => {
  const macOnly = release("v4.2.0-beta.1", 4, "Trellis");
  macOnly.assets.pop();
  const ignored = [
    null,
    { ...release("v5.0.0-beta.1", 5), draft: true },
    { ...release("v5.0.0-beta.1", 5), name: "MLXL3 Desktop" },
    release("engine-v5.0.0", 6),
    { ...release("v5.0.0-beta.1", 7), published_at: null },
    { ...release("v5.0.0-beta.1", 7), prerelease: false },
  ];
  await visit(
    {},
    async (p) => {
      assert.deepEqual(await directLinks(p), [
        macOnly.assets[0].browser_download_url,
        beta.assets[1].browser_download_url,
      ]);
      assert.match(
        await p.locator(".mac small").innerText(),
        /v4\.2\.0-beta\.1/,
      );
    },
    { json: [macOnly, ...ignored, beta] },
  );
});

test("incomplete or ambiguous installers, wrong URLs, bad responses and API limits keep the GitHub fallback", async () => {
  const broken = release("v4.1.0", 3);
  broken.assets[0].browser_download_url = "https://example.org/foreign.dmg";
  broken.assets.push(broken.assets[1]);
  const mismatch = release("v4.2.0", 4);
  mismatch.assets[0].size = 0;
  mismatch.assets[1].state = "new";
  for (const reply of [
    { json: [broken, mismatch, { ...beta, tag_name: "v5.0.0" }] },
    { json: { message: "invalid" } },
    { body: "{" },
    { status: 403 },
  ]) {
    await visit(
      {},
      async (p) => {
        assert.deepEqual(await directLinks(p), [releases, releases]);
        assert.equal(
          await p.locator(".meta a").first().innerText(),
          "Release notes",
        );
        assert.ok(await p.locator("#theme").isVisible());
      },
      reply,
    );
  }
});

test("relief is bounded and clears above the horizon across the 1025 × 257 sample grid", () => {
  let peak = 0;
  for (let x = 0; x <= 1024; x++)
    for (let y = -128; y <= 128; y++) {
      const ink = relief(x / 1024, y / 256);
      assert.ok(ink >= 0 && ink <= 1);
      if (y <= -32) assert.equal(ink, 0);
      peak = Math.max(peak, ink);
    }
  assert.ok(peak > 0.9);
});

test("a silent release API is cancelled after five seconds while the site remains usable", async () => {
  await visit({}, async (p) => {
    await p.clock.install();
    await p.addInitScript(() => {
      window.fetch = (_, { signal }) =>
        new Promise((_, reject) => {
          signal.addEventListener("abort", () => {
            window.cancelled = true;
            reject(signal.reason);
          });
        });
    });
    await p.reload();
    await p.clock.fastForward(5000);
    assert.equal(await p.evaluate(() => window.cancelled), true);
    assert.deepEqual(await directLinks(p), [releases, releases]);
    await p.getByRole("link", { name: "Explore Trellis" }).click();
    assert.equal(new URL(p.url()).hash, "#tour");
  });
});
test("closing the preview respects an immediate keyboard focus change", async () => {
  await visit({}, async (p) => {
    await p.locator("figure a:visible").click();
    const stayed = await p.evaluate(async () => {
      const dialog = document.querySelector("dialog");
      const radio = document.querySelector('input[name="view"]');
      if (!dialog?.open || !(radio instanceof window.HTMLInputElement))
        return false;
      const closed = new Promise((resolve) =>
        dialog.addEventListener("close", resolve, { once: true }),
      );
      dialog.close();
      radio.focus();
      await closed;
      return document.activeElement === radio;
    });
    assert.ok(stayed);
  });
});
