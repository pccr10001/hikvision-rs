//! Windows Traditional Chinese / CJK system font setup for `egui`.

use std::fs;
use std::path::PathBuf;

use egui::{FontData, FontDefinitions, FontFamily};

/// Load a Windows system CJK font (`msjh.ttc` -> `msyh.ttc` -> `mingliu.ttc` -> `simhei.ttf`)
/// and register it as a fallback for both [`FontFamily::Proportional`] and
/// [`FontFamily::Monospace`] so Traditional Chinese UI text renders crisply with
/// zero missing glyphs.
pub fn install_cjk_fonts(ctx: &egui::Context) {
    let Some(bytes) = load_first_available_cjk_font() else {
        return;
    };

    let mut fonts = FontDefinitions::default();
    fonts
        .font_data
        .insert("cjk_ui".to_owned(), FontData::from_owned(bytes));

    fonts
        .families
        .entry(FontFamily::Proportional)
        .or_default()
        .push("cjk_ui".to_owned());
    fonts
        .families
        .entry(FontFamily::Monospace)
        .or_default()
        .push("cjk_ui".to_owned());

    ctx.set_fonts(fonts);
}

fn load_first_available_cjk_font() -> Option<Vec<u8>> {
    const FONT_NAMES: [&str; 4] = ["msjh.ttc", "msyh.ttc", "mingliu.ttc", "simhei.ttf"];

    let mut dirs = Vec::new();
    if let Ok(windir) = std::env::var("WINDIR") {
        dirs.push(PathBuf::from(windir).join("Fonts"));
    }
    let default_dir = PathBuf::from(r"C:\Windows\Fonts");
    if !dirs.iter().any(|d| d == &default_dir) {
        dirs.push(default_dir);
    }

    for dir in dirs {
        for name in FONT_NAMES {
            let path = dir.join(name);
            if let Ok(bytes) = fs::read(&path) {
                if !bytes.is_empty() {
                    return Some(bytes);
                }
            }
        }
    }
    None
}
