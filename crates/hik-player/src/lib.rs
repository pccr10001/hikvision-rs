//! Example desktop 1x1~4x4 multi-channel Hikvision preview player library.
//!
//! Exposes the headless 16-channel MFT [`decoder_pool`], pagination/layout [`state`],
//! NVR persistence [`storage`], Windows CJK [`fonts`], and `eframe`/`egui` UI [`app`]
//! so both the GUI binary and headless integration tests share the exact same pipeline.

pub mod app;
pub mod audio_out;
pub mod decoder_pool;
pub mod fonts;
pub mod playback_ui;
pub mod ptz_ui;
pub mod state;
pub mod storage;
