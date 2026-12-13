const button = document.querySelector("#copy");
const command = document.querySelector("#install-command");
const copyStatus = document.querySelector("#status");
if (button instanceof HTMLButtonElement && command && copyStatus) {
  button.hidden = false;
  button.addEventListener("click", async () => {
    button.disabled = true;
    copyStatus.textContent = "";
    /** @type {number | undefined} */
    let timeout;
    try {
      await Promise.race([
        navigator.clipboard.writeText(command.textContent ?? ""),
        new Promise((_, reject) => {
          timeout = window.setTimeout(
            () => reject(new Error("Clipboard timeout")),
            3000,
          );
        }),
      ]);
      copyStatus.textContent = "Copied.";
    } catch {
      const range = document.createRange();
      range.selectNodeContents(command);
      const selection = window.getSelection();
      selection?.removeAllRanges();
      selection?.addRange(range);
      copyStatus.textContent = "Command selected. Copy it from the selection.";
    } finally {
      window.clearTimeout(timeout);
      button.disabled = false;
    }
  });
}

const theme = document.querySelector("#theme");
const root = document.documentElement;
root.classList.toggle("pc", /Windows/i.test(navigator.userAgent));
if (theme instanceof HTMLButtonElement) {
  theme.hidden = false;
  theme.addEventListener("click", () => {
    const light = root.classList.toggle("light");
    theme.title = light ? "Use dark theme" : "Use light theme";
    theme.setAttribute("aria-label", theme.title);
    document
      .querySelector('meta[name="theme-color"]')
      ?.setAttribute("content", light ? "#f9f8f6" : "#1b1a19");
  });
}

const preview = document.querySelector("dialog");
const viewport = preview?.querySelector(".viewport");
const zoom = preview?.querySelector("#zoom");
if (preview && typeof preview.showModal === "function" && viewport && zoom) {
  zoom.addEventListener("click", () => {
    const large = viewport.classList.toggle("large");
    zoom.textContent = large ? "Fit to screen" : "Zoom in";
  });
  const slides = Array.from(document.querySelectorAll("figure a")).flatMap(
    (link) => {
      const label = link.closest("figure")?.previousElementSibling;
      const radio = label?.querySelector("input");
      const photo = link.querySelector("img");
      if (!(link instanceof HTMLAnchorElement) || !radio || !photo) return [];
      return [
        { link, radio, photo, title: label?.textContent?.trim() ?? "Trellis" },
      ];
    },
  );
  const caption = preview.querySelector("span");
  let current = 0;
  /** @param {number} index */
  const show = (index) => {
    current = (index + slides.length) % slides.length;
    const slide = slides[current];
    slide.radio.checked = true;
    viewport.classList.remove("large");
    zoom.textContent = "Zoom in";
    const enlarged = new window.Image(2240, 1464);
    enlarged.alt = slide.photo.alt;
    enlarged.src = slide.photo.src;
    if (caption) caption.textContent = slide.title;
    viewport.replaceChildren(enlarged);
    viewport.scrollTo(0, 0);
  };
  slides.forEach(({ link }, index) => {
    link.setAttribute("aria-haspopup", "dialog");
    link.addEventListener("click", (event) => {
      if (event.metaKey || event.ctrlKey || event.shiftKey || event.altKey)
        return;
      event.preventDefault();
      show(index);
      preview.showModal();
    });
  });
  preview
    .querySelector("#previous")
    ?.addEventListener("click", () => show(current - 1));
  preview
    .querySelector("#next")
    ?.addEventListener("click", () => show(current + 1));
  preview.addEventListener("keydown", (event) => {
    // At full size the arrows scroll the screenshot.
    if (
      event.altKey ||
      event.metaKey ||
      event.ctrlKey ||
      event.shiftKey ||
      (event.target === viewport && viewport.classList.contains("large"))
    )
      return;
    if (event.key !== "ArrowLeft" && event.key !== "ArrowRight") return;
    event.preventDefault();
    show(current + (event.key === "ArrowLeft" ? -1 : 1));
  });
  preview.addEventListener("close", () => {
    // close is queued. Respect keyboard navigation since the dialog closed.
    const focused = document.activeElement;
    if (
      !preview.open &&
      (!focused ||
        focused === document.body ||
        preview.contains(focused) ||
        slides.some(
          ({ link }) => focused === link && !link.getClientRects().length,
        ))
    )
      slides[current]?.link.focus({ preventScroll: true });
  });
}

// Keep both static links usable while GitHub responds or if it rate-limits us.
const releases = "https://github.com/0xZKnw/mlxl3/releases";
/** @param {unknown} data @param {"mac" | "windows"} platform */
function latestInstaller(data, platform) {
  if (!Array.isArray(data)) return;
  const extension =
    platform === "mac" ? "Apple-Silicon.dmg" : "Windows-x64-setup.exe";
  let latest;
  for (const release of data) {
    const tag = release?.tag_name;
    const date =
      typeof release?.published_at === "string"
        ? Date.parse(release.published_at)
        : NaN;
    if (
      release?.draft !== false ||
      !Number.isFinite(date) ||
      (latest && date <= latest.date) ||
      !/^Trellis\b/i.test(release.name) ||
      typeof tag !== "string" ||
      !/^v\d+\.\d+\.\d+(?:-[a-z]+\.\d+)?$/i.test(tag) ||
      !Array.isArray(release.assets)
    )
      continue;

    const files = release.assets.filter(
      /** @param {{name?: string}} asset */
      (asset) =>
        typeof asset?.name === "string" && asset.name.endsWith("-" + extension),
    );
    if (files.length !== 1) continue;
    const file = files[0];
    const match =
      /^(?:MLXL3|Trellis)-Desktop-(v[\d.a-z-]+?)(?:-b\d+)?-(Apple-Silicon\.dmg|Windows-x64-setup\.exe)$/i.exec(
        file.name,
      );
    const href = releases + "/download/" + tag + "/" + file.name;
    if (
      match?.[1] !== tag ||
      file.state !== "uploaded" ||
      file.browser_download_url !== href ||
      !Number.isSafeInteger(file.size) ||
      file.size <= 0
    )
      continue;
    latest = {
      date,
      tag,
      href,
      size: Math.max(1, Math.round(file.size / 1e6)),
    };
  }
  return latest;
}

async function updateDownloads() {
  const controller = new window.AbortController();
  const timeout = window.setTimeout(() => controller.abort(), 5000);
  try {
    const response = await window.fetch(
      "https://api.github.com/repos/0xZKnw/mlxl3/releases?per_page=30",
      {
        signal: controller.signal,
        referrerPolicy: "no-referrer",
        credentials: "omit",
      },
    );
    if (!response.ok) return;
    const data = await response.json();
    const mac = latestInstaller(data, "mac");
    const windows = latestInstaller(data, "windows");
    const shared = mac && mac.tag === windows?.tag;
    for (const [platform, file] of /** @type {const} */ ([
      ["mac", mac],
      ["windows", windows],
    ])) {
      const link = document.querySelector(".downloads ." + platform);
      const detail = link?.querySelector("small");
      if (!file || !(link instanceof HTMLAnchorElement) || !detail) continue;
      link.href = file.href;
      const hardware = platform === "mac" ? "Apple Silicon" : "Windows x64";
      detail.textContent =
        (shared ? hardware : file.tag) + " · " + file.size + " MB";
    }
    const notes = document.querySelector(".meta a");
    if (shared && notes instanceof HTMLAnchorElement) {
      notes.href = releases + "/tag/" + mac.tag;
      notes.textContent = mac.tag.replace("-beta.", " Beta ");
    }
  } catch {
    // Network failure, timeout or malformed JSON: keep the releases page.
  } finally {
    window.clearTimeout(timeout);
  }
}
void updateDownloads();
