//! `PiScreenshot`: pi's `screenshot` tool, for a model that reads images only. The extension (plain
//! JavaScript, loaded with `--extension`) runs the app's `--agent-screenshot` helper.

use std::path::{Path, PathBuf};

pub const FILE_NAME: &str = "mlxl3-screenshot.js";
pub const SOURCE: &str = include_str!("pi_screenshot.js");

/// Writes the extension under `directory` (outside pi's auto-discovered `extensions/`).
pub fn install(directory: &Path) -> std::io::Result<PathBuf> {
    install_extension(directory, FILE_NAME, SOURCE)
}

pub fn install_skills(directory: &Path) -> std::io::Result<PathBuf> {
    install_extension(directory, "mlxl3-skills.js", include_str!("pi_skills.js"))
}

fn install_extension(directory: &Path, name: &str, source: &str) -> std::io::Result<PathBuf> {
    let folder = directory.join("mlxl3");
    std::fs::create_dir_all(&folder)?;
    let url = folder.join(name);
    if std::fs::read_to_string(&url).ok().as_deref() != Some(source) {
        crate::store::atomic_write(&url, source.as_bytes())?
    }
    Ok(url)
}
