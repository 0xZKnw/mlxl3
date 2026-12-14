// trellis://models/download?repo=<owner>/<name>[&revision=<sha|branch>], the link behind
// Hugging Face's "Use this model → Trellis" button. The Rust side parses it (core/src/deeplink.rs)
// and hands over { repo, revision } or { error, name }; Models then opens the repository's page.
// Nothing here downloads: the user still picks a variant and clicks Download.

const ERROR_KEYS = new Set(["linkUnsupported", "linkParameter", "linkMissingRepo", "linkInvalidRepo", "linkInvalidRevision"]);

/** What a link the parser refused shows, or null for an accepted link. */
export function linkError(link, t) {
  if (!link || typeof link !== "object") return t("linkUnsupported");
  if (link.error === undefined || link.error === null) {
    return typeof link.repo === "string" && link.repo ? null : t("linkMissingRepo");
  }
  const key = ERROR_KEYS.has(link.error) ? link.error : "linkUnsupported";
  return t(key).replace("{name}", printable(link.name));
}

/** Refusal once the repository's details are known: a link only opens an EXL3 checkpoint. */
export function linkRefusal(repo, variantCount, t) {
  return variantCount > 0 ? null : t("linkNotExl3").replace("{repo}", repo);
}

// The engine already keeps a refused parameter name to 32 printable ASCII characters; this
// holds even if it did not.
function printable(name) {
  return String(name ?? "").slice(0, 32).replace(/[^\x20-\x7e]/g, "?");
}
