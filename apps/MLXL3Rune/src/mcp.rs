//! MCP servers (`MCPConfiguration.swift`, `MCPManager.swift`): the user's `mcp.json`
//! (`$MLXL3_HOME` or `~/.config/mlxl3`), checked as the engine reads it, edited one server at a
//! time under a lock, written privately and atomically; Exa is added once.

use std::path::{Path, PathBuf};

use serde_json::{Map, Value};

use crate::i18n::l;

pub const MAXIMUM_CALL_TIMEOUT_SECONDS: i64 = 120;

pub fn invalid() -> String {
    l("Configuration MCP invalide. Utilisez une URL HTTPS ou une commande avec des arguments JSON valides ; callTimeoutSeconds doit être un entier de 1 à 120.",
      "Invalid MCP configuration. Use an HTTPS URL or a command with valid JSON arguments; callTimeoutSeconds must be an integer from 1 to 120.").into()
}

/// `mcpConfigurationURL`.
pub fn configuration_path() -> PathBuf {
    match std::env::var("MLXL3_HOME") {
        Ok(o) if !o.is_empty() => PathBuf::from(match o.strip_prefix('~') {
            Some(rest) if rest.is_empty() || rest.starts_with('/') => {
                format!("{}{rest}", std::env::var("HOME").unwrap_or_default())
            }
            _ => o,
        })
        .join("mcp.json"),
        _ => {
            PathBuf::from(std::env::var("HOME").unwrap_or_default()).join(".config/mlxl3/mcp.json")
        }
    }
}

/// `validCallTimeout`: absent, null, or an integer from 1 to 120 (not a fraction, not a boolean).
pub fn valid_call_timeout(v: Option<&Value>) -> bool {
    match v {
        None | Some(Value::Null) => true,
        Some(Value::Number(n)) => n
            .as_i64()
            .is_some_and(|i| (1..=MAXIMUM_CALL_TIMEOUT_SECONDS).contains(&i)),
        _ => false,
    }
}

fn read_object(path: &Path) -> Result<Map<String, Value>, String> {
    let data = std::fs::read(path).map_err(|e| e.to_string())?;
    match serde_json::from_slice::<Value>(&data) {
        Ok(Value::Object(o)) => Ok(o),
        _ => Err(invalid()),
    }
}

/// `ensureExa`: the file with Exa added when it has no `exa` server; a file the app cannot
/// read as version 1 is left as it is.
pub fn ensure_exa(path: &Path) -> Result<(), String> {
    let mut object = if path.exists() {
        let o = read_object(path).map_err(|_| preserved())?;
        if o.get("version").and_then(Value::as_i64) != Some(1)
            || !o.get("mcpServers").is_some_and(Value::is_object)
        {
            return Err(preserved());
        }
        o
    } else {
        serde_json::from_str(r#"{"version": 1, "mcpServers": {}}"#).unwrap()
    };
    let servers = object
        .get_mut("mcpServers")
        .and_then(Value::as_object_mut)
        .unwrap();
    if servers.contains_key("exa") {
        return Ok(());
    }
    servers.insert(
        "exa".into(),
        serde_json::json!({"url": "https://mcp.exa.ai/mcp", "enabled": true}),
    );
    if let Some(dir) = path.parent() {
        std::fs::create_dir_all(dir).map_err(|e| e.to_string())?
    }
    write_private(path, &Value::Object(object))
}

fn preserved() -> String {
    l(
        "Configuration MCP invalide : le fichier a été conservé.",
        "Invalid MCP configuration: the file was preserved.",
    )
    .into()
}

/// `servers(at:)`: the servers by name; none when there is no file.
pub fn servers(path: &Path) -> Result<Map<String, Value>, String> {
    if !path.exists() {
        return Ok(Map::new());
    }
    let o = read_object(path)?;
    if o.get("version").and_then(Value::as_i64) != Some(1) {
        return Err(invalid());
    }
    match o.get("mcpServers") {
        Some(Value::Object(s)) if s.values().all(Value::is_object) => Ok(s.clone()),
        _ => Err(invalid()),
    }
}

fn valid_name(name: &str) -> bool {
    !name.is_empty()
        && name
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'.' || b == b'_' || b == b'-')
}

/// The checks `saveServer` makes on a server's JSON.
pub fn check_server(json: &str) -> Result<Map<String, Value>, String> {
    let Ok(Value::Object(value)) = serde_json::from_str::<Value>(json) else {
        return Err(invalid());
    };
    for key in ["command", "url", "cwd"] {
        if value.get(key).is_some_and(|f| !f.is_string()) {
            return Err(invalid());
        }
    }
    let command = value.get("command").and_then(Value::as_str).unwrap_or("");
    if let Some(endpoint) = value.get("url").and_then(Value::as_str) {
        if !command.is_empty() || !remote_ok(endpoint) {
            return Err(invalid());
        }
    } else if command.is_empty() {
        return Err(invalid());
    }
    if value
        .get("args")
        .is_some_and(|a| !a.as_array().is_some_and(|a| a.iter().all(Value::is_string)))
    {
        return Err(invalid());
    }
    if value.get("env").is_some_and(|e| {
        !e.as_object()
            .is_some_and(|o| o.values().all(Value::is_string))
    }) {
        return Err(invalid());
    }
    if value.get("enabled").is_some_and(|e| !e.is_boolean()) {
        return Err(invalid());
    }
    if !valid_call_timeout(value.get("callTimeoutSeconds")) {
        return Err(invalid());
    }
    if let Some(h) = value.get("headers") {
        let ok = h.as_object().is_some_and(|o| {
            o.iter().all(|(k, v)| {
                v.as_str().is_some_and(|v| !v.contains(['\r', '\n']))
                    && !k.contains(['\r', '\n', ':'])
            })
        });
        if !ok {
            return Err(invalid());
        }
    }
    Ok(value)
}

/// `URL(string:)` with a host, no user or password, HTTPS (or HTTP to this Mac).
fn remote_ok(endpoint: &str) -> bool {
    let Some((scheme, rest)) = endpoint.split_once("://") else {
        return false;
    };
    let authority = rest.split(['/', '?', '#']).next().unwrap_or("");
    // A space in the path is percent-encoded (`URL(string:)` since macOS 14); not in the host.
    if authority.contains('@')
        || authority
            .chars()
            .any(|c| c.is_whitespace() || c.is_control() || "\\\"<>^`{|}".contains(c))
    {
        return false;
    }
    if let Some((_, port)) = authority.rsplit_once(':')
        && !authority.ends_with(']')
        && !port.bytes().all(|b| b.is_ascii_digit())
    {
        return false;
    }
    let host = if authority.starts_with('[') {
        authority.split_inclusive(']').next().unwrap_or("")
    } else {
        authority.rsplit_once(':').map_or(authority, |(h, _)| h)
    };
    if host.is_empty() {
        return false;
    }
    scheme == "https"
        || scheme == "http" && ["localhost", "127.0.0.1", "::1", "[::1]"].contains(&host)
}

/// `saveServer(name:json:at:)`: adds or replaces `name` (removes it for `None`), under `mcp.lock`.
pub fn save_server(name: &str, json: Option<&str>, path: &Path) -> Result<(), String> {
    if !valid_name(name) {
        return Err(invalid());
    }
    let server = json.map(check_server).transpose()?;
    let dir = path.parent().ok_or_else(invalid)?;
    std::fs::create_dir_all(dir).map_err(|e| e.to_string())?;
    let lock = Lock::exclusive(&path.with_extension("lock")).ok_or_else(invalid)?;
    let mut object: Map<String, Value> =
        serde_json::from_str(r#"{"version": 1, "mcpServers": {}}"#).unwrap();
    if path.exists() {
        let existing = read_object(path)?;
        if existing.get("version").and_then(Value::as_i64) != Some(1)
            || !existing
                .get("mcpServers")
                .and_then(Value::as_object)
                .is_some_and(|s| s.values().all(Value::is_object))
        {
            return Err(invalid());
        }
        object = existing;
    }
    let servers = object
        .get_mut("mcpServers")
        .and_then(Value::as_object_mut)
        .unwrap();
    match server {
        Some(s) => {
            servers.insert(name.into(), Value::Object(s));
        }
        None => {
            servers.remove(name);
        }
    }
    let out = write_private(path, &Value::Object(object));
    drop(lock);
    out
}

/// `open(O_CREAT | O_WRONLY, 0600)` then `flock(LOCK_EX)`, released and closed on drop.
struct Lock(i32);
impl Lock {
    fn exclusive(path: &Path) -> Option<Lock> {
        let c = std::ffi::CString::new(path.as_os_str().as_encoded_bytes()).ok()?;
        let fd = unsafe {
            libc::open(
                c.as_ptr(),
                libc::O_CREAT | libc::O_WRONLY | libc::O_CLOEXEC,
                0o600 as libc::c_uint,
            )
        };
        if fd < 0 {
            return None;
        }
        let lock = Lock(fd);
        (unsafe { libc::flock(fd, libc::LOCK_EX) } == 0).then_some(lock)
    }
}
impl Drop for Lock {
    fn drop(&mut self) {
        unsafe {
            libc::flock(self.0, libc::LOCK_UN);
            libc::close(self.0);
        }
    }
}

/// Pretty JSON with sorted keys, `0600` from the start, renamed over the file.
fn write_private(path: &Path, v: &Value) -> Result<(), String> {
    use std::io::Write;
    use std::os::unix::fs::OpenOptionsExt;
    let tmp = path
        .parent()
        .unwrap()
        .join(format!(".mcp-{}.tmp", crate::macos::uuid()));
    let result = (|| {
        let mut f = std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .mode(0o600)
            .open(&tmp)?;
        f.write_all(crate::tool_call::foundation_pretty(v).as_bytes())?;
        f.sync_all()?;
        std::fs::rename(&tmp, path)
    })();
    let _ = std::fs::remove_file(&tmp);
    result.map_err(|e| e.to_string())
}

/// A tool of the check's catalogue (`MCPToolDescriptor`).
#[derive(Clone, Debug, PartialEq)]
pub struct Tool {
    pub name: String,
    pub description: Option<String>,
}

pub fn tools_of(v: &Value) -> Vec<Tool> {
    v.as_array()
        .map(|a| {
            a.iter()
                .filter_map(|t| {
                    let f = t.get("function")?;
                    Some(Tool {
                        name: f.get("name")?.as_str()?.into(),
                        description: f
                            .get("description")
                            .and_then(Value::as_str)
                            .map(String::from),
                    })
                })
                .collect()
        })
        .unwrap_or_default()
}

#[cfg(test)]
#[path = "mcp_tests.rs"]
mod tests;
