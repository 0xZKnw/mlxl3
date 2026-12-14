//! `trellis://models/download?repo=<owner>/<name>[&revision=<sha|branch>]`, the link behind
//! Hugging Face's "Use this model → Trellis" button. Same contract as the Mac app
//! (`HubDeepLink.swift`): the link only names a public repository; the app opens its page in
//! Models and waits for the user to click Download.

use serde::Serialize;

pub const SCHEME: &str = "trellis";
fn supported_scheme(scheme: &[u8]) -> bool {
    scheme.eq_ignore_ascii_case(SCHEME.as_bytes()) || scheme.eq_ignore_ascii_case(b"mlxl3")
}

#[cfg(kani)]
#[kani::proof]
#[kani::unwind(8)]
fn registered_schemes_match_ascii_case_variants() {
    let letters: [u8; 7] = kani::any();
    let len = if kani::any() { 5 } else { 7 };
    let s = &letters[..len];
    let expected = if len == 5 {
        b"mlxl3".as_slice()
    } else {
        b"trellis".as_slice()
    };
    let matches = (0..len).all(|i| s[i].to_ascii_lowercase() == expected[i]);
    assert_eq!(supported_scheme(s), matches);
    kani::cover!(matches && len == 5);
    kani::cover!(matches && len == 7);
}

/// Longer links are refused before parsing; a valid one is under 250 bytes.
pub const MAXIMUM_LENGTH: usize = 512;

#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct HubLink {
    pub repo: String,
    pub revision: Option<String>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum LinkError {
    /// Not `trellis://models/download`, or it carries a user, port, fragment or extra path.
    UnsupportedAction,
    TooLong,
    /// A parameter other than `repo` and `revision`, a repeated one, or one without a value.
    InvalidParameter(String),
    MissingRepository,
    InvalidRepository,
    InvalidRevision,
}

impl LinkError {
    /// The translation key the interface shows (`src/i18n.js`).
    pub fn key(&self) -> &'static str {
        match self {
            Self::UnsupportedAction | Self::TooLong => "linkUnsupported",
            Self::InvalidParameter(_) => "linkParameter",
            Self::MissingRepository => "linkMissingRepo",
            Self::InvalidRepository => "linkInvalidRepo",
            Self::InvalidRevision => "linkInvalidRevision",
        }
    }
}

pub fn parse(url: &str) -> Result<HubLink, LinkError> {
    if url.len() > MAXIMUM_LENGTH {
        return Err(LinkError::TooLong);
    }
    let (scheme, rest) = url.split_once("://").ok_or(LinkError::UnsupportedAction)?;
    if !supported_scheme(scheme.as_bytes()) || rest.contains('#') {
        return Err(LinkError::UnsupportedAction);
    }
    let (location, query) = rest.split_once('?').unwrap_or((rest, ""));
    let (host, path) = location
        .split_once('/')
        .ok_or(LinkError::UnsupportedAction)?;
    // No user, password or port: the host is exactly "models", the path exactly "download".
    if !host.eq_ignore_ascii_case("models") || path != "download" {
        return Err(LinkError::UnsupportedAction);
    }
    let mut repo = None;
    let mut revision = None;
    if !query.is_empty() {
        for item in query.split('&') {
            let (name, value) = match item.split_once('=') {
                Some((name, value)) => (decode(name), Some(decode(value))),
                None => (decode(item), None),
            };
            let name = name.ok_or_else(|| LinkError::InvalidParameter(printable(item)))?;
            let slot = match name.as_str() {
                "repo" => &mut repo,
                "revision" => &mut revision,
                _ => return Err(LinkError::InvalidParameter(printable(&name))),
            };
            match (slot.is_some(), value) {
                (false, Some(Some(value))) => *slot = Some(value),
                (false, Some(None)) if name == "repo" => return Err(LinkError::InvalidRepository),
                (false, Some(None)) => return Err(LinkError::InvalidRevision),
                _ => return Err(LinkError::InvalidParameter(name)),
            }
        }
    }
    let repo = repo
        .filter(|repo| !repo.is_empty())
        .ok_or(LinkError::MissingRepository)?;
    if !valid_repository(&repo) {
        return Err(LinkError::InvalidRepository);
    }
    if let Some(revision) = &revision
        && !valid_revision(revision)
    {
        return Err(LinkError::InvalidRevision);
    }
    Ok(HubLink { repo, revision })
}

/// Hugging Face's repository rules (huggingface_hub `validate_repo_id`): `owner/name`, each part
/// 1–96 of `A–Z a–z 0–9 - _ .`, not starting or ending with `-` or `.`, without `--` or `..`.
/// Stricter than `hub::valid_repo`, so a link the app accepts the downloader accepts too.
pub fn valid_repository(repo: &str) -> bool {
    let parts: Vec<_> = repo.split('/').collect();
    parts.len() == 2 && parts.iter().all(|part| valid_name(part, 96))
}

/// A 40-digit commit, or a branch or tag name such as `main` or `4.0bpw`; never a path.
pub fn valid_revision(revision: &str) -> bool {
    (revision.len() == 40 && revision.bytes().all(|byte| byte.is_ascii_hexdigit()))
        || valid_name(revision, 100)
}

fn valid_name(name: &str, limit: usize) -> bool {
    let bytes = name.as_bytes();
    (1..=limit).contains(&bytes.len())
        && bytes
            .iter()
            .all(|byte| byte.is_ascii_alphanumeric() || b"-_.".contains(byte))
        && !matches!(bytes[0], b'-' | b'.')
        && !matches!(bytes[bytes.len() - 1], b'-' | b'.')
        && !name.contains("--")
        && !name.contains("..")
}

/// Percent-decoding of one query component; `None` for a malformed escape or non-UTF-8 bytes.
/// `+` stays a plus sign (and is then refused by the name rules).
fn decode(text: &str) -> Option<String> {
    let bytes = text.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut index = 0;
    while index < bytes.len() {
        if bytes[index] == b'%' {
            let hex = bytes.get(index + 1..index + 3)?;
            let value = u8::from_str_radix(std::str::from_utf8(hex).ok()?, 16).ok()?;
            out.push(value);
            index += 3;
        } else {
            out.push(bytes[index]);
            index += 1;
        }
    }
    String::from_utf8(out).ok()
}

/// A refused name is shown back, so it is cut short and kept to printable ASCII.
fn printable(name: &str) -> String {
    name.chars()
        .take(32)
        .map(|c| {
            if c.is_ascii_graphic() || c == ' ' {
                c
            } else {
                '?'
            }
        })
        .collect()
}

/// A repository opened from a link is refused when it has no complete EXL3 checkpoint.
pub fn is_exl3(variant_count: usize) -> bool {
    variant_count > 0
}

#[cfg(test)]
mod tests {
    use super::*;

    fn link(repo: &str, revision: Option<&str>) -> Result<HubLink, LinkError> {
        Ok(HubLink {
            repo: repo.into(),
            revision: revision.map(Into::into),
        })
    }

    #[test]
    fn current_and_legacy_schemes_select_the_same_model() {
        assert_eq!(
            parse("trellis://models/download?repo=a/b"),
            parse("mlxl3://models/download?repo=a/b")
        );
    }

    #[test]
    fn accepts_the_documented_links() {
        assert_eq!(
            parse("mlxl3://models/download?repo=turboderp/Qwen3.8-27B-exl3"),
            link("turboderp/Qwen3.8-27B-exl3", None)
        );
        assert_eq!(
            parse("mlxl3://models/download?revision=4.0bpw&repo=a/b"),
            link("a/b", Some("4.0bpw"))
        );
        let sha = "25511dcbc1f7c099509361cf1e2e9de034c56e22";
        assert_eq!(
            parse(&format!("mlxl3://models/download?repo=a/b&revision={sha}")),
            link("a/b", Some(sha))
        );
        assert_eq!(parse("MLXL3://Models/download?repo=a/b"), link("a/b", None));
        assert_eq!(
            parse("mlxl3://models/download?repo=a%2Fb"),
            link("a/b", None)
        );
    }

    #[test]
    fn refuses_other_actions_and_url_shapes() {
        for url in [
            "https://models/download?repo=a/b",
            "mlxl3://model/download?repo=a/b",
            "mlxl3://models/install?repo=a/b",
            "mlxl3://models/download/?repo=a/b",
            "mlxl3://models/download/x?repo=a/b",
            "mlxl3://models?repo=a/b",
            "mlxl3://models/download?repo=a/b#x",
            "mlxl3://user@models/download?repo=a/b",
            "mlxl3://models:8080/download?repo=a/b",
            "mlxl3:models/download?repo=a/b",
            "mlxl3://models/../download?repo=a/b",
            "not a url",
        ] {
            assert_eq!(parse(url), Err(LinkError::UnsupportedAction), "{url}");
        }
        let long = format!("mlxl3://models/download?repo=a/b&x={}", "x".repeat(600));
        assert_eq!(parse(&long), Err(LinkError::TooLong));
    }

    #[test]
    fn refuses_bad_parameters_repositories_and_revisions() {
        let base = "mlxl3://models/download";
        assert_eq!(parse(base), Err(LinkError::MissingRepository));
        assert_eq!(
            parse(&format!("{base}?repo=")),
            Err(LinkError::MissingRepository)
        );
        assert_eq!(
            parse(&format!("{base}?repo=a/b&repo=c/d")),
            Err(LinkError::InvalidParameter("repo".into()))
        );
        assert_eq!(
            parse(&format!("{base}?repo=a/b&file=x")),
            Err(LinkError::InvalidParameter("file".into()))
        );
        for query in [
            "file=a/b",
            "file=a/b&repo=c/d",
            "REPO=a/b",
            "repo%00=a/b",
            "=a/b",
        ] {
            assert!(
                matches!(
                    parse(&format!("{base}?{query}")),
                    Err(LinkError::InvalidParameter(_))
                ),
                "{query}"
            );
        }
        assert_eq!(
            parse(&format!("{base}?repo=a/b&url=https://evil.example")),
            Err(LinkError::InvalidParameter("url".into()))
        );
        assert_eq!(
            parse(&format!("{base}?repo=a/b&revision")),
            Err(LinkError::InvalidParameter("revision".into()))
        );
        for repo in [
            "a",
            "a/",
            "/b",
            "a/b/c",
            "../b",
            "a/..",
            "a/b%2Fc",
            "..%2F..%2Fetc",
            "%2Fetc/passwd",
            "https://huggingface.co/a/b",
            "a/b%3Fx",
            "a/b%00",
            "a%0A/b",
            "-a/b",
            "a-/b",
            ".a/b",
            "a/b.",
            "a--x/b",
            "a/b..c",
            "a b/c",
            "a/b%20c",
            "a/%C3%A9",
            "a/b+c",
            "~/b",
            "a/b%5Cc",
            "a/%E9",
            "a/%zz",
            "a/%4",
        ] {
            assert_eq!(
                parse(&format!("{base}?repo={repo}")),
                Err(LinkError::InvalidRepository),
                "{repo}"
            );
        }
        for revision in [
            "refs/pr/1",
            "..%2Fmain",
            "-main",
            ".main",
            "main.",
            "a..b",
            "a%20b",
            "%00",
        ] {
            assert_eq!(
                parse(&format!("{base}?repo=a/b&revision={revision}")),
                Err(LinkError::InvalidRevision),
                "{revision}"
            );
        }
        let name = LinkError::InvalidParameter(printable("\u{202e}x".repeat(40).as_str()));
        assert!(
            matches!(name, LinkError::InvalidParameter(text) if text.len() <= 32 && text.is_ascii())
        );
    }

    /// Deterministic fuzz: whatever is accepted satisfies the downloader's own check.
    #[test]
    fn accepted_repositories_satisfy_the_downloader_rule() {
        let mut state = 0x6d6c786c33u64;
        let mut next = move || {
            state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = state;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^ (z >> 31)
        };
        let common = b"aZ09-_./";
        let risky = [
            "%2F", "%2E", "%", ":", "?", "&", "=", "#", "@", " ", "\\", "+", "~", "%C3%A9",
        ];
        let mut accepted = 0;
        for _ in 0..20_000 {
            let length = next() % 14;
            let mut repo = String::new();
            for _ in 0..length {
                if next() % 10 == 0 {
                    repo.push_str(risky[(next() % risky.len() as u64) as usize]);
                } else {
                    repo.push(common[(next() % common.len() as u64) as usize] as char);
                }
            }
            if let Ok(link) = parse(&format!("mlxl3://models/download?repo={repo}")) {
                accepted += 1;
                assert!(crate::hub::valid_repo(&link.repo), "{repo}");
                assert!(
                    !link.repo.starts_with('.') && !link.repo.contains("/."),
                    "{repo}"
                );
            }
        }
        assert!(accepted > 50, "{accepted}");
    }

    #[test]
    fn only_repositories_with_an_exl3_variant_are_offered() {
        assert!(!is_exl3(0));
        assert!(is_exl3(1));
    }
}
