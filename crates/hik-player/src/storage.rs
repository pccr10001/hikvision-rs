//! Optional persistence of user-added NVRs (`nvr_list.json`).
//!
//! By default only non-secret fields (`name`, `addr`, `username`, `start_channel`,
//! `channel_count`, `auto_detect_channels`) are stored. Passwords are saved ONLY
//! when the user explicitly opts in via "Remember password".

use std::fs;
use std::path::PathBuf;

use serde::{Deserialize, Serialize};

fn default_true() -> bool {
    true
}

/// Serializable NVR entry stored in `nvr_list.json`.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct SavedNvr {
    pub name: String,
    pub addr: String,
    pub username: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub password: Option<String>,
    /// Legacy optional hint (channels are auto-discovered from the device upon login).
    #[serde(default)]
    pub start_channel: u32,
    /// Last discovered usable channel count (display hint only).
    #[serde(default)]
    pub channel_count: u32,
    #[serde(default = "default_true")]
    pub auto_detect_channels: bool,
}

/// Resolve the preferred `nvr_list.json` path (next to the executable, falling
/// back to `%LOCALAPPDATA%\hik-player\nvr_list.json` or current working directory).
pub fn config_file_path() -> PathBuf {
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            return dir.join("nvr_list.json");
        }
    }
    if let Ok(local_app_data) = std::env::var("LOCALAPPDATA") {
        return PathBuf::from(local_app_data)
            .join("hik-player")
            .join("nvr_list.json");
    }
    PathBuf::from("nvr_list.json")
}

/// Load saved NVRs from disk, returning an empty list if the file does not exist
/// or cannot be parsed.
pub fn load_saved_nvrs() -> Vec<SavedNvr> {
    let path = config_file_path();
    let Ok(raw) = fs::read_to_string(&path) else {
        return Vec::new();
    };
    serde_json::from_str(&raw).unwrap_or_default()
}

/// Persist the saved NVR list to disk (best-effort).
pub fn save_nvrs(list: &[SavedNvr]) -> std::io::Result<()> {
    let path = config_file_path();
    if let Some(parent) = path.parent() {
        let _ = fs::create_dir_all(parent);
    }
    let json = serde_json::to_string_pretty(list)
        .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))?;
    if fs::write(&path, &json).is_ok() {
        return Ok(());
    }

    // Fallback to %LOCALAPPDATA%\hik-player\nvr_list.json if exe dir is read-only.
    if let Ok(local_app_data) = std::env::var("LOCALAPPDATA") {
        let fallback_dir = PathBuf::from(local_app_data).join("hik-player");
        fs::create_dir_all(&fallback_dir)?;
        return fs::write(fallback_dir.join("nvr_list.json"), json);
    }
    Err(std::io::Error::new(
        std::io::ErrorKind::PermissionDenied,
        "unable to write nvr_list.json",
    ))
}
