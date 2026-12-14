// GPL-3.0 "Appropriate Legal Notices" shown in Settings → Updates.
export const REPOSITORY_URL = "https://github.com/0xZKnw/trellis";
// Public channel where every published release is announced.
export const TELEGRAM_URL = "https://t.me/mlxl3";
export const LICENSE_ID = "GPL-3.0-or-later";
export const COPYRIGHT = "Copyright © 2026 MLXL3 contributors";

// A release tag is a canonical triplet; dev builds (0.0.0) and anything else link the repository.
const CANONICAL = /^(0|[1-9][0-9]{0,18})\.(0|[1-9][0-9]{0,18})\.(0|[1-9][0-9]{0,18})$/;
const released = (version) => typeof version === "string" && CANONICAL.test(version) && version !== "0.0.0";

export function sourceUrl(version) {
  return released(version) ? `${REPOSITORY_URL}/tree/v${version}` : REPOSITORY_URL;
}

export function licenseUrl(version) {
  return `${REPOSITORY_URL}/blob/${released(version) ? `v${version}` : "main"}/LICENSE`;
}
