# Trellis website

The English landing page uses the Graphite ASCII style from Trellis Desktop. The primary action offers Trellis Desktop for Apple Silicon and Windows x64. Windows browsers highlight the Windows installer. Both links and the four app previews work without JavaScript.

## Preview and checks

From this directory run `python3 -m http.server 4187 --bind 127.0.0.1` and open <http://127.0.0.1:4187/>. Fonts, artwork and scripts are local. External requests on page load only read public release metadata from GitHub without credentials or a referrer. There is no frontend build step.

Use `bun install --no-save --ignore-scripts` with the existing package lock and `bunx playwright install chromium` if needed. Run `bun run check`, `bun run lint`, `bun run format:check`, `bun run lint:shell`, `bun run format:shell:check` and `bun run test`. CI pins shfmt 3.14.1 and ShellCheck 0.11.0. Set `MLXL3_SCREENSHOTS=test-results` to save the mobile and desktop views. On macOS set `MLXL3_TEST_NATIVE_PLUTIL=1` to exercise the native JSON parser in the disposable installer tests.

## Artwork and interaction

The Schibsted Grotesk font, warm dark and light colors, and seven fixed glyphs match the desktop interface. The terminal command uses Geist Mono. Licenses accompany the fonts. The GitHub and Discord marks come from Simple Icons.

The white mark and steel icon are the original `AppIcon.png` and `AppDockIcon.png` in `apps/MLXL3Studio/Resources`. The renderer samples the steel fold and prints it in 5 × 8 CSS pixel cells. Four overlapping ridges use the Desktop light map to pick out highlights in the Graphite accent color. The steel fold blends into the print. The pointer moves the ink and hovering over the T reveals the steel original. The pause control and reduced motion use the static print, as does the WebGL fallback. Tabs outside the foreground and offscreen artwork suspend playback.

The four tour icons and screenshots come from the macOS Rune app at `48c5876de7946acaa335d7c549f60b0058c585c6`. These previews show a development build. Demo conversations, model sizes and statistics in the images are fixtures. Reproduce with `MLXL3_LANGUAGE=en` and the Rune executable using `--snap <file.png> --scene <scene> --at 1.0 --size 1120x732 --scale 2` for chat, models-hub, svg-result and server-online. Encode with `cwebp -lossless -z 6`.

## Release and hosting

The two links start on the GitHub releases page. The page uses GitHub’s latest stable release. While stable is MLXL3 2, the buttons show the newest published Trellis beta per platform among the first 30 releases. From Trellis 3 stable onward, a missing installer leaves the GitHub link in place. Homebrew always follows stable. The filenames can use either the MLXL3 or Trellis Desktop prefix. The displayed sizes are rounded decimal MB. If the builds differ, each button shows its own version. No version bump is needed when publishing a release. If the API fails, exceeds five seconds, or returns no matching installer, the corresponding link stays on the releases page.

In the screenshot viewer, use the previous and next buttons or left and right arrows to switch views. When zoomed, focus the image area to scroll with the arrow keys.

The macOS installer recognizes both bundle names and preserves the existing path on upgrade. The Terminal section keeps its stable channel separate from the Trellis downloads.

Deploy only index.html, styles.css, main.js, aurora.js, install.sh, assets/, _headers, _redirects, indexnow.txt, robots.txt and sitemap.xml. The primary domain is trellis.0xzknw.tech. Keep mlxl3.0xzknw.tech on the same Netlify site as a TLS alias so existing links, including `/install.sh`, redirect to the matching path. GitHub downloads and release metadata use 0xZKnw/trellis. CSS and script URL versions are the first 12 hex digits of their SHA-256 digest.
