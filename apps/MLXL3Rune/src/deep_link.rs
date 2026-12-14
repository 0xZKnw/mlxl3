//! `trellis://models/download?repo=<owner>/<name>[&revision=<sha|branch>]` (`HubDeepLink.swift`), the
//! link behind Hugging Face's "Use this model → Trellis" button. It only names a public repository: the
//! app opens that repository's page in Models and waits for the user to click Download.

use crate::i18n::{l, ls};

fn accepts_scheme(scheme: &str) -> bool {
    scheme.eq_ignore_ascii_case("mlxl3") || scheme.eq_ignore_ascii_case("trellis")
}
/// Longer links are refused before parsing; a valid one is under 250 bytes.
pub const MAXIMUM_LENGTH: usize = 512;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Link {
    pub repo: String,
    pub revision: Option<String>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Failure {
    UnsupportedAction,
    TooLong,
    InvalidParameter(String),
    MissingRepository,
    InvalidRepository,
    InvalidRevision,
}

impl Failure {
    pub fn message(&self) -> String {
        match self {
            Failure::UnsupportedAction | Failure::TooLong => l(
                "Ce lien Trellis n’est pas pris en charge.",
                "This Trellis link is not supported.",
            )
            .into(),
            Failure::InvalidParameter(name) => {
                let name = printable(name);
                ls(
                    format!("Paramètre de lien refusé : {name}."),
                    format!("Link parameter refused: {name}."),
                )
            }
            Failure::MissingRepository => l(
                "Le lien ne nomme aucun dépôt Hugging Face.",
                "The link names no Hugging Face repository.",
            )
            .into(),
            Failure::InvalidRepository => l(
                "Le lien ne nomme pas un dépôt Hugging Face valide (propriétaire/nom).",
                "The link does not name a valid Hugging Face repository (owner/name).",
            )
            .into(),
            Failure::InvalidRevision => l(
                "La révision du lien n’est ni un commit ni un nom de branche valide.",
                "The link’s revision is neither a commit nor a valid branch name.",
            )
            .into(),
        }
    }
}

/// A refused name is shown back, cut short and stripped of anything but plain ASCII.
fn printable(name: &str) -> String {
    name.chars()
        .take(32)
        .map(|c| {
            if (c as u32) >= 0x20 && (c as u32) < 0x7f {
                c
            } else {
                '?'
            }
        })
        .collect()
}

/// What `URL(string:)` and `URLComponents` read from a link (RFC 3986), as Foundation does it
/// since macOS 14: a component holding a character it does not allow is percent-encoded whole,
/// `%` included, instead of the link being refused; a host or port it cannot read is refused.
pub(crate) struct Parts {
    pub scheme: String,
    pub user: bool,
    pub host: Option<String>,
    pub port: bool,
    pub path: String,
    pub query: Option<String>,
    pub fragment: Option<String>,
}

fn hex(b: u8) -> Option<u8> {
    (b as char).to_digit(16).map(|d| d as u8)
}

fn unreserved(c: char) -> bool {
    c.is_ascii_alphanumeric() || "-._~".contains(c)
}
fn sub_delim(c: char) -> bool {
    "!$&'()*+,;=".contains(c)
}
fn pchar(c: char) -> bool {
    unreserved(c) || sub_delim(c) || c == ':' || c == '@'
}
fn in_path(c: char) -> bool {
    pchar(c) || c == '/'
}
fn in_query(c: char) -> bool {
    pchar(c) || c == '/' || c == '?'
}
fn in_userinfo(c: char) -> bool {
    unreserved(c) || sub_delim(c) || c == ':'
}
fn in_host(c: char) -> bool {
    unreserved(c) || sub_delim(c)
}

/// Valid as written: allowed characters and complete `%` escapes.
fn valid(text: &str, allowed: fn(char) -> bool) -> bool {
    let b = text.as_bytes();
    let mut i = 0;
    while i < b.len() {
        if b[i] == b'%' {
            if i + 2 >= b.len() || hex(b[i + 1]).is_none() || hex(b[i + 2]).is_none() {
                return false;
            }
            i += 3;
            continue;
        }
        let c = text[i..].chars().next().unwrap();
        if !allowed(c) {
            return false;
        }
        i += c.len_utf8();
    }
    true
}

/// The component as `URL(string:)` keeps it: unchanged when valid, else every character it does
/// not allow (and every `%`) percent-encoded.
fn component(text: &str, allowed: fn(char) -> bool) -> String {
    if valid(text, allowed) {
        return text.to_string();
    }
    let mut out = String::with_capacity(text.len() * 3);
    for c in text.chars() {
        if c != '%' && allowed(c) {
            out.push(c)
        } else {
            let mut buf = [0u8; 4];
            for b in c.encode_utf8(&mut buf).bytes() {
                out.push_str(&format!("%{b:02X}"))
            }
        }
    }
    out
}

/// Percent-decoding of a valid component: `None` when the bytes are not UTF-8.
pub(crate) fn decode(text: &str) -> Option<String> {
    let b = text.as_bytes();
    let mut out = Vec::with_capacity(b.len());
    let mut i = 0;
    while i < b.len() {
        if b[i] == b'%'
            && i + 2 < b.len()
            && let (Some(h), Some(l)) = (hex(b[i + 1]), hex(b[i + 2]))
        {
            out.push(h * 16 + l);
            i += 3;
        } else {
            out.push(b[i]);
            i += 1;
        }
    }
    String::from_utf8(out).ok()
}

/// `URL(string:)`, `nil` as `None`; with the absolute string's length.
pub(crate) fn split(text: &str) -> Option<(Parts, usize)> {
    let colon = text.find(':')?;
    let scheme = &text[..colon];
    let mut sc = scheme.chars();
    if !sc.next().is_some_and(|c| c.is_ascii_alphabetic())
        || !sc.all(|c| c.is_ascii_alphanumeric() || "+-.".contains(c))
    {
        return None;
    }
    let rest = &text[colon + 1..];
    let (rest, fragment) = match rest.find('#') {
        Some(i) => (&rest[..i], Some(&rest[i + 1..])),
        None => (rest, None),
    };
    let (rest, query) = match rest.find('?') {
        Some(i) => (&rest[..i], Some(&rest[i + 1..])),
        None => (rest, None),
    };
    let (authority, path) = match rest.strip_prefix("//") {
        Some(r) => {
            let end = r.find('/').unwrap_or(r.len());
            (Some(&r[..end]), &r[end..])
        }
        None => (None, rest),
    };
    let (mut user, mut host, mut port, mut authority_text) = (false, None, false, String::new());
    if let Some(a) = authority {
        let (userinfo, hostport) = match a.rfind('@') {
            Some(i) => (Some(&a[..i]), &a[i + 1..]),
            None => (None, a),
        };
        let (h, p) = if hostport.starts_with('[') {
            let end = hostport.find(']')?;
            (&hostport[..=end], hostport[end + 1..].strip_prefix(':'))
        } else {
            match hostport.find(':') {
                Some(i) => (&hostport[..i], Some(&hostport[i + 1..])),
                None => (hostport, None),
            }
        };
        if let Some(p) = p {
            if !p.bytes().all(|b| b.is_ascii_digit()) {
                return None;
            }
            port = !p.is_empty();
        }
        if !h.starts_with('[') && !valid(h, in_host) {
            return None;
        }
        host = if h.starts_with('[') {
            Some(h.to_string())
        } else {
            decode(h)
        };
        authority_text = format!(
            "{}{}",
            userinfo
                .map(|u| format!("{}@", component(u, in_userinfo)))
                .unwrap_or_default(),
            hostport
        );
        user = userinfo.is_some();
    }
    let path = component(path, in_path);
    let query = query.map(|q| component(q, in_query));
    let fragment = fragment.map(|f| component(f, in_query));
    let length = scheme.len()
        + 1
        + authority.map_or(0, |_| 2 + authority_text.len())
        + path.len()
        + query.as_ref().map_or(0, |q| 1 + q.len())
        + fragment.as_ref().map_or(0, |f| 1 + f.len());
    Some((
        Parts {
            scheme: scheme.to_string(),
            user,
            host,
            port,
            path,
            query,
            fragment,
        },
        length,
    ))
}

pub fn parse(text: &str) -> Result<Link, Failure> {
    if text.len() > MAXIMUM_LENGTH {
        return Err(Failure::TooLong);
    }
    let (parts, length) = split(text).ok_or(Failure::UnsupportedAction)?;
    if length > MAXIMUM_LENGTH {
        return Err(Failure::TooLong);
    }
    if !accepts_scheme(&parts.scheme)
        || !parts.host.is_some_and(|h| h.to_lowercase() == "models")
        || parts.path != "/download"
        || parts.user
        || parts.port
        || parts.fragment.is_some()
    {
        return Err(Failure::UnsupportedAction);
    }
    let (mut repo, mut revision) = (None::<String>, None::<String>);
    if let Some(query) = parts.query.filter(|q| !q.is_empty()) {
        for item in query.split('&') {
            let (name, value) = match item.split_once('=') {
                Some((n, v)) => (n, Some(v)),
                None => (item, None),
            };
            let name = decode(name).unwrap_or_default();
            let value = value.and_then(decode);
            match (name.as_str(), value) {
                ("repo", Some(v)) if repo.is_none() => repo = Some(v),
                ("revision", Some(v)) if revision.is_none() => revision = Some(v),
                _ => return Err(Failure::InvalidParameter(name)),
            }
        }
    }
    let repo = repo
        .filter(|r| !r.is_empty())
        .ok_or(Failure::MissingRepository)?;
    if !valid_repository(&repo) {
        return Err(Failure::InvalidRepository);
    }
    if let Some(r) = &revision
        && !valid_revision(r)
    {
        return Err(Failure::InvalidRevision);
    }
    Ok(Link { repo, revision })
}

/// Hugging Face's repository rules (`validate_repo_id`): `owner/name`, each part 1–96 of
/// `A–Z a–z 0–9 - _ .`, not starting or ending with `-` or `.`, without `--` or `..`.
pub fn valid_repository(repo: &str) -> bool {
    let parts: Vec<&str> = repo.split('/').collect();
    parts.len() == 2 && parts.iter().all(|p| valid_name(p, 96))
}

/// A 40-digit commit, or a branch or tag name such as `main` or `4.0bpw`; never a path.
pub fn valid_revision(revision: &str) -> bool {
    (revision.len() == 40 && revision.bytes().all(|b| b.is_ascii_hexdigit()))
        || valid_name(revision, 100)
}

fn valid_name(name: &str, limit: usize) -> bool {
    let b = name.as_bytes();
    (1..=limit).contains(&b.len())
        && b.iter()
            .all(|c| c.is_ascii_alphanumeric() || b"-_.".contains(c))
        && !b"-.".contains(&b[0])
        && !b"-.".contains(&b[b.len() - 1])
        && !name.contains("--")
        && !name.contains("..")
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Support {
    Supported,
    NoCheckpoint,
    UnsupportedArchitecture,
}

/// One entry per complete checkpoint variant: whether the engine runs its architecture (`None` unknown).
pub fn support(variants: &[Option<bool>]) -> Support {
    if variants.is_empty() {
        return Support::NoCheckpoint;
    }
    if variants.iter().any(|v| *v != Some(false)) {
        Support::Supported
    } else {
        Support::UnsupportedArchitecture
    }
}

pub fn refusal(support: Support, repo: &str) -> Option<String> {
    match support {
        Support::Supported => None,
        Support::NoCheckpoint => Some(ls(
            format!("Aucun checkpoint à treillis complet sur cette révision de {repo}."),
            format!("No complete trellis-quantized checkpoint at this revision of {repo}."),
        )),
        Support::UnsupportedArchitecture => Some(ls(
            format!("Trellis ne prend pas encore en charge l’architecture de {repo}."),
            format!("Trellis does not yet support the architecture of {repo}."),
        )),
    }
}

#[cfg(test)]
#[path = "deep_link_tests.rs"]
mod tests;

impl crate::State {
    /// `handleOpenURL`: a `trellis://` link opens its repository in Models, or says why it cannot.
    pub fn handle_open_url(&mut self, url: &str) {
        if self.accel.dry_run && !cfg!(test) {
            return;
        }
        if !split(url).is_some_and(|(p, _)| accepts_scheme(&p.scheme)) {
            return;
        }
        match parse(url) {
            Ok(link) => self.hub_open_link(&link),
            Err(failure) => self.hub_refuse_link(failure.message()),
        }
        // Pages drawn above Models would hide it; none of them holds unsaved work.
        if matches!(
            self.page,
            crate::Page::Settings | crate::Page::Mcp | crate::Page::Projects
        ) {
            self.page = self.base_page()
        }
        if !self.image.running {
            self.image.shown = false
        }
        if self.lab.compare.running {
            self.hub_link_waits_for_lab = true;
        } else {
            self.open_models_hub();
        }
    }

    /// `openModelManager` with `modelManagerShowsHub`.
    pub fn open_models_hub(&mut self) {
        let (detail, error, loading) = (
            self.lib.detail.take(),
            self.lib.error.take(),
            self.lib.loading_detail,
        );
        self.open_models();
        self.lib.tab = crate::models::Tab::Hub;
        (self.lib.detail, self.lib.error, self.lib.loading_detail) = (detail, error, loading);
    }
}
