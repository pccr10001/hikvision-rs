//! `eframe`/`egui` desktop 1x1~4x4 multi-channel Hikvision preview player UI.

use std::collections::HashMap;
use std::sync::mpsc::{self, Receiver, Sender};
use std::sync::Arc;
use std::thread;
use std::time::{Duration, Instant};

use egui::{
    Align2, Color32, ColorImage, FontId, Key, Pos2, Rect, RichText, Rounding, Sense, Stroke,
    TextureHandle, TextureOptions, Vec2,
};
use hik_mft::{DecoderBackend, DecoderConfig};
use hik_rs::proto::filter_usable_channels;
use hik_rs::{
    ChannelInfo, GridLayout, MockNvrConfig, MockNvrServer, MockVideoPattern, MockVideoSource,
    NvrConfig, NvrSession, PreviewConfig, PreviewManager, SlotSpec, SlotState, SlotTelemetry,
    StreamPolicy, StreamType, MAX_PREVIEW_SLOTS,
};

use crate::audio_out::{AudioPlayer, AudioSlotTarget};
use crate::decoder_pool::{DecodeStats, DecoderPool, RepaintCallback};
use crate::fonts::install_cjk_fonts;
use crate::playback_ui::{PlaybackController, PlaybackTarget};
use crate::ptz_ui::{PtzChannelKey, PtzController, PtzTarget};
use crate::state::{normalize_nvr_addr, NvrEntry, PlayerState};
use crate::storage::{load_saved_nvrs, save_nvrs, SavedNvr};

// Theme palette
const BG_CANVAS: Color32 = Color32::from_rgb(13, 16, 21); // #0d1015
const BG_PANEL: Color32 = Color32::from_rgb(19, 24, 34);
const BG_CARD: Color32 = Color32::from_rgb(26, 32, 44); // #1a202c
const BG_TILE: Color32 = Color32::from_rgb(11, 14, 20);
const BORDER_SUBTLE: Color32 = Color32::from_rgb(40, 50, 66);
const ACCENT_BLUE: Color32 = Color32::from_rgb(59, 130, 246); // #3b82f6
const ACCENT_BLUE_DIM: Color32 = Color32::from_rgb(37, 99, 235);
const TEXT_PRIMARY: Color32 = Color32::from_rgb(236, 241, 248);
const TEXT_MUTED: Color32 = Color32::from_rgb(148, 163, 184);
const BADGE_SUB: Color32 = Color32::from_rgb(14, 165, 233);
const BADGE_MAIN: Color32 = Color32::from_rgb(245, 158, 11);
const BADGE_HW: Color32 = Color32::from_rgb(34, 197, 94);
const BADGE_SW: Color32 = Color32::from_rgb(234, 179, 8);
const BADGE_DEMO: Color32 = Color32::from_rgb(139, 92, 246);
const COLOR_ERR: Color32 = Color32::from_rgb(248, 113, 113);
const COLOR_WARN: Color32 = Color32::from_rgb(251, 191, 36);

/// Optional CLI auto-connect NVR specification.
#[derive(Debug, Clone)]
pub struct AutoNvrSpec {
    pub addr: String,
    pub username: String,
    pub password: String,
    pub start_channel: Option<u32>,
    pub channel_count: Option<u32>,
}

/// Startup options passed from CLI parsing into [`HikPlayerApp`].
#[derive(Debug, Clone)]
pub struct LaunchOptions {
    pub demo: bool,
    pub initial_layout: GridLayout,
    pub auto_nvr: Option<AutoNvrSpec>,
}

impl Default for LaunchOptions {
    fn default() -> Self {
        Self {
            demo: false,
            initial_layout: GridLayout::Grid4x4,
            auto_nvr: None,
        }
    }
}

#[derive(Clone)]
struct AddNvrForm {
    name: String,
    addr: String,
    username: String,
    password: String,
    show_password: bool,
    remember_password: bool,
    connecting: bool,
    error: Option<String>,
}

impl Default for AddNvrForm {
    fn default() -> Self {
        Self {
            name: String::new(),
            addr: String::new(),
            username: "admin".to_string(),
            password: String::new(),
            show_password: false,
            remember_password: false,
            connecting: false,
            error: None,
        }
    }
}

#[derive(Clone)]
struct PendingLoginMeta {
    from_modal: bool,
    name: String,
    addr: String,
    username: String,
    password: String,
    /// Optional explicit CLI `(start_channel, channel_count)` override;
    /// `None` uses automatic live channel discovery from the device.
    override_range: Option<(u32, u32)>,
    remember_password: bool,
    persist_to_saved: bool,
}

enum BgEvent {
    NvrLoginDone {
        meta: PendingLoginMeta,
        result: Result<(NvrSession, Vec<ChannelInfo>), String>,
    },
    DemoNvrReady {
        result: Result<(MockNvrServer, NvrSession, String, Vec<ChannelInfo>), String>,
    },
    NvrReconnectDone {
        nvr_id: String,
        result: Result<(NvrSession, Vec<ChannelInfo>), String>,
    },
    NvrChannelsRefreshed {
        nvr_id: String,
        all_channels: Vec<ChannelInfo>,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ViewMode {
    Live,
    Playback,
}

/// Main `eframe::App` desktop monitoring player.
pub struct HikPlayerApp {
    mode: ViewMode,
    state: PlayerState,
    preview: PreviewManager,
    decoder_pool: DecoderPool,
    audio_player: AudioPlayer,
    playback: PlaybackController,
    ptz: PtzController,
    demo_servers: HashMap<String, MockNvrServer>,

    // Saved NVR presets loaded from / persisted to nvr_list.json
    saved_nvrs: Vec<SavedNvr>,

    // UI chrome state
    sidebar_open: bool,
    show_add_modal: bool,
    add_form: AddNvrForm,
    demo_starting: bool,
    status_notice: Option<(String, bool)>, // (message, is_error)

    // Background task channel
    bg_tx: Sender<BgEvent>,
    bg_rx: Receiver<BgEvent>,
    repaint_cb: RepaintCallback,

    // Per-slot GPU textures & frame upload state (zero allocations after warmup)
    textures: [Option<TextureHandle>; MAX_PREVIEW_SLOTS],
    last_seq: [u64; MAX_PREVIEW_SLOTS],
    last_dims: [(u32, u32); MAX_PREVIEW_SLOTS],
    upload_scratch: Vec<u8>,
}

impl Drop for HikPlayerApp {
    fn drop(&mut self) {
        // Stop audio output and any active PTZ movement first.
        self.ptz.stop_active_move();
        self.audio_player.stop();
        self.playback.stop_all();
        // Stop TCP stream readers so AU/audio queues close immediately,
        // then join MFT decoder workers, then shut down any local mock servers.
        self.preview.stop_all();
        self.decoder_pool.stop_all();
        for (_, mut server) in self.demo_servers.drain() {
            server.stop();
        }
    }
}

impl HikPlayerApp {
    pub fn new(cc: &eframe::CreationContext<'_>, opts: LaunchOptions) -> Self {
        install_cjk_fonts(&cc.egui_ctx);
        apply_monitoring_theme(&cc.egui_ctx);

        let (bg_tx, bg_rx) = mpsc::channel();
        let repaint_ctx = cc.egui_ctx.clone();
        let repaint_cb: RepaintCallback = Arc::new(move || {
            repaint_ctx.request_repaint();
        });

        let saved_nvrs = load_saved_nvrs();
        let state = PlayerState::new(opts.initial_layout);
        let audio_player = AudioPlayer::new(state.volume, state.muted);
        let playback = PlaybackController::new(Arc::clone(&repaint_cb));
        let ptz = PtzController::new(Arc::clone(&repaint_cb));

        let mut app = Self {
            mode: ViewMode::Live,
            state,
            preview: PreviewManager::new(PreviewConfig::default()),
            decoder_pool: DecoderPool::new(),
            audio_player,
            playback,
            ptz,
            demo_servers: HashMap::new(),
            saved_nvrs,
            sidebar_open: true,
            show_add_modal: false,
            add_form: AddNvrForm::default(),
            demo_starting: false,
            status_notice: None,
            bg_tx,
            bg_rx,
            repaint_cb,
            textures: std::array::from_fn(|_| None),
            last_seq: [0; MAX_PREVIEW_SLOTS],
            last_dims: [(0, 0); MAX_PREVIEW_SLOTS],
            upload_scratch: Vec::new(),
        };

        if let Some(err) = app.decoder_pool.runtime_error() {
            app.status_notice = Some((format!("MFT decoder initialization failed: {err}"), true));
        }

        if opts.demo {
            app.spawn_demo_nvr(&cc.egui_ctx);
        }

        if let Some(auto) = opts.auto_nvr {
            let addr = normalize_nvr_addr(&auto.addr);
            let override_range = match (auto.start_channel, auto.channel_count) {
                (Some(s), Some(c)) => Some((s, c)),
                _ => None,
            };
            let meta = PendingLoginMeta {
                from_modal: false,
                name: String::new(),
                addr,
                username: auto.username,
                password: auto.password,
                override_range,
                remember_password: false,
                persist_to_saved: false,
            };
            app.spawn_nvr_login(meta, &cc.egui_ctx);
        }

        app
    }

    fn current_decoder_config(&self) -> DecoderConfig {
        DecoderConfig {
            prefer_hardware: self.state.prefer_hardware,
            low_latency: true,
        }
    }

    fn commit_reconcile(&mut self) {
        let desired = self.state.desired_slots();
        let changed = self.preview.reconcile_slots(&desired);
        for slot_idx in changed {
            if slot_idx < MAX_PREVIEW_SLOTS {
                self.textures[slot_idx] = None;
                self.last_seq[slot_idx] = 0;
                self.last_dims[slot_idx] = (0, 0);
            }
        }
        self.decoder_pool.sync_from_manager(
            &self.preview,
            self.current_decoder_config(),
            Some(Arc::clone(&self.repaint_cb)),
        );
        self.state.mark_reconciled();
    }

    fn resync_decoders_only(&mut self) {
        self.decoder_pool.sync_from_manager(
            &self.preview,
            self.current_decoder_config(),
            Some(Arc::clone(&self.repaint_cb)),
        );
    }

    fn sync_audio_target(&self, desired: &[Option<SlotSpec>]) {
        let target = self
            .state
            .active_audio_slot(desired)
            .and_then(|slot_idx| {
                self.preview
                    .slot_audio(slot_idx)
                    .map(|(generation, queue)| AudioSlotTarget {
                        slot_idx,
                        generation,
                        queue,
                    })
            });
        self.audio_player.sync_slot(target);
    }

    fn set_volume(&mut self, volume: f32) {
        let clamped = volume.clamp(0.0, 1.0);
        self.state.volume = clamped;
        if clamped > 0.0001 && self.state.muted {
            self.state.muted = false;
            self.audio_player.set_muted(false);
        }
        self.audio_player.set_volume(clamped);
    }

    fn toggle_mute(&mut self) {
        self.state.muted = !self.state.muted;
        self.audio_player.set_muted(self.state.muted);
    }

    fn resolve_default_playback_target(&self) -> Option<PlaybackTarget> {
        let desired = self.state.desired_slots();
        let preferred_spec = self
            .state
            .active_audio_slot(&desired)
            .and_then(|idx| desired.get(idx))
            .and_then(|s| s.as_ref());

        if let Some(spec) = preferred_spec {
            if let Some(nvr) = self.state.nvrs.iter().find(|n| n.id == spec.key.nvr_id) {
                let display_idx = nvr
                    .active_channels()
                    .iter()
                    .find(|c| c.channel == spec.key.channel)
                    .map(|c| c.display_index)
                    .unwrap_or(1);
                return Some(PlaybackTarget {
                    nvr_id: nvr.id.clone(),
                    nvr_name: nvr.name.clone(),
                    channel: spec.key.channel,
                    display_index: display_idx,
                    label: format!("CH{:02} ({})", display_idx, nvr.name),
                    session: nvr.session.clone(),
                });
            }
        }

        for nvr in &self.state.nvrs {
            if let Some(ch) = nvr.active_channels().into_iter().next() {
                return Some(PlaybackTarget {
                    nvr_id: nvr.id.clone(),
                    nvr_name: nvr.name.clone(),
                    channel: ch.channel,
                    display_index: ch.display_index,
                    label: format!("CH{:02} ({})", ch.display_index, nvr.name),
                    session: nvr.session.clone(),
                });
            }
        }
        None
    }

    fn resolve_active_ptz_target(&self, desired: &[Option<SlotSpec>]) -> Option<PtzTarget> {
        let slot_idx = self.state.active_audio_slot(desired)?;
        let spec = desired.get(slot_idx)?.as_ref()?;
        let nvr = self.state.nvrs.iter().find(|n| n.id == spec.key.nvr_id)?;
        let display_index = nvr
            .active_channels()
            .iter()
            .find(|c| c.channel == spec.key.channel)
            .map(|c| c.display_index)
            .unwrap_or(1);
        Some(PtzTarget {
            key: PtzChannelKey::new(spec.key.nvr_id.clone(), spec.key.channel),
            display_index,
            session: nvr.session.clone(),
        })
    }

    fn enter_playback_mode(&mut self, ctx: &egui::Context) {
        if self.mode == ViewMode::Playback {
            return;
        }
        self.ptz.stop_active_move();
        let target = self.resolve_default_playback_target();
        self.audio_player.sync_slot(None);
        self.preview.stop_all();
        self.decoder_pool.stop_all();
        for i in 0..MAX_PREVIEW_SLOTS {
            self.textures[i] = None;
            self.last_seq[i] = 0;
            self.last_dims[i] = (0, 0);
        }
        self.state.mark_reconciled();
        self.mode = ViewMode::Playback;
        if let Some(t) = target {
            self.playback.select_channel(t, ctx);
        }
    }

    fn enter_live_mode(&mut self, now: Instant) {
        if self.mode == ViewMode::Live {
            return;
        }
        self.audio_player.sync_slot(None);
        self.playback.stop_playback();
        self.mode = ViewMode::Live;
        self.state.request_immediate_reconcile(now);
    }

    fn spawn_nvr_login(&mut self, meta: PendingLoginMeta, ctx: &egui::Context) {
        let tx = self.bg_tx.clone();
        let repaint = ctx.clone();
        let cfg = NvrConfig::new(&meta.addr, &meta.username, &meta.password);

        if meta.from_modal {
            self.add_form.connecting = true;
            self.add_form.error = None;
        } else {
            self.status_notice = Some((format!("Connecting to {} ...", meta.addr), false));
        }

        thread::Builder::new()
            .name("hik-nvr-login".into())
            .spawn(move || {
                let result = NvrSession::connect(cfg)
                    .map(|session| {
                        let all_channels = if let Some((start_ch, count)) = meta.override_range {
                            (0..count)
                                .map(|idx| ChannelInfo {
                                    channel: start_ch + idx,
                                    display_index: idx + 1,
                                    is_digital: start_ch >= 33,
                                    enabled: true,
                                    online: true,
                                    camera_ip: None,
                                    name: format!("CH {}", idx + 1),
                                })
                                .collect()
                        } else {
                            session.discover_channels()
                        };
                        (session, all_channels)
                    })
                    .map_err(|e| e.to_string());
                let _ = tx.send(BgEvent::NvrLoginDone { meta, result });
                repaint.request_repaint();
            })
            .expect("failed to spawn NVR login thread");
    }

    fn spawn_demo_nvr(&mut self, ctx: &egui::Context) {
        if self.demo_starting {
            return;
        }
        self.demo_starting = true;
        self.status_notice = Some(("Starting local Demo NVR (32ch) ...".into(), false));

        let tx = self.bg_tx.clone();
        let repaint = ctx.clone();
        let demo_num = self.demo_servers.len() + 1;

        thread::Builder::new()
            .name("hik-demo-nvr-init".into())
            .spawn(move || {
                let mock_cfg = MockNvrConfig {
                    bind_addr: "127.0.0.1:0".to_string(),
                    username: "admin".to_string(),
                    password: "12345".to_string(),
                    serial: format!("DS-7832N-MOCK(DEMO){demo_num:04}"),
                    start_channel: 33,
                    channel_count: 32,
                    online_channels: None,
                    ptz_channels: vec![33, 34, 35, 36],
                    codec: hik_rs::Codec::H264,
                    fps: 15,
                    video_source: MockVideoSource::H264IpcmPattern(MockVideoPattern::default()),
                };

                let res = MockNvrServer::start(mock_cfg.clone())
                    .map_err(|e| format!("Failed to start Demo NVR: {e}"))
                    .and_then(|server| {
                        let addr = server.addr();
                        let nvr_cfg = NvrConfig::new(&addr, &mock_cfg.username, &mock_cfg.password);
                        match NvrSession::connect(nvr_cfg) {
                            Ok(session) => {
                                let all_channels = session.discover_channels();
                                Ok((server, session, addr, all_channels))
                            }
                            Err(e) => {
                                let mut s = server;
                                s.stop();
                                Err(format!("Failed to log in to Demo NVR: {e}"))
                            }
                        }
                    });

                let _ = tx.send(BgEvent::DemoNvrReady { result: res });
                repaint.request_repaint();
            })
            .expect("failed to spawn demo NVR init thread");
    }

    fn spawn_nvr_reconnect(&mut self, nvr_id: String, ctx: &egui::Context) {
        let Some(entry) = self.state.nvr_mut(&nvr_id) else {
            return;
        };
        if entry.reconnecting {
            return;
        }
        entry.reconnecting = true;
        entry.last_error = None;

        let cfg = NvrConfig::new(&entry.addr, &entry.username, &entry.password);
        let tx = self.bg_tx.clone();
        let repaint = ctx.clone();

        thread::Builder::new()
            .name("hik-nvr-reconnect".into())
            .spawn(move || {
                let result = NvrSession::connect(cfg)
                    .map(|session| {
                        let all_channels = session.discover_channels();
                        (session, all_channels)
                    })
                    .map_err(|e| e.to_string());
                let _ = tx.send(BgEvent::NvrReconnectDone { nvr_id, result });
                repaint.request_repaint();
            })
            .expect("failed to spawn NVR reconnect thread");
    }

    fn spawn_refresh_channels(&mut self, nvr_id: String, ctx: &egui::Context) {
        let Some(entry) = self.state.nvr_mut(&nvr_id) else {
            return;
        };
        if entry.refreshing_channels || entry.reconnecting {
            return;
        }
        entry.refreshing_channels = true;
        let session = entry.session.clone();
        let tx = self.bg_tx.clone();
        let repaint = ctx.clone();

        thread::Builder::new()
            .name("hik-nvr-refresh-ch".into())
            .spawn(move || {
                let all_channels = session.discover_channels();
                let _ = tx.send(BgEvent::NvrChannelsRefreshed {
                    nvr_id,
                    all_channels,
                });
                repaint.request_repaint();
            })
            .expect("failed to spawn channel refresh thread");
    }

    fn remove_nvr_by_id(&mut self, nvr_id: &str, now: Instant) {
        self.ptz.clear_nvr(nvr_id);
        if self
            .playback
            .target()
            .is_some_and(|t| t.nvr_id == nvr_id)
        {
            self.playback.stop_all();
        }
        self.preview.unregister_nvr(nvr_id);
        if let Some(removed) = self.state.remove_nvr(nvr_id, now) {
            if let Some(mut srv) = self.demo_servers.remove(nvr_id) {
                srv.stop();
            }
            self.status_notice = Some((format!("Removed NVR: {}", removed.name), false));
        }
        self.commit_reconcile();
    }

    fn upsert_saved_nvr(&mut self, saved: SavedNvr) {
        if let Some(existing) = self.saved_nvrs.iter_mut().find(|s| s.addr == saved.addr) {
            *existing = saved;
        } else {
            self.saved_nvrs.push(saved);
        }
        let _ = save_nvrs(&self.saved_nvrs);
    }

    fn delete_saved_nvr(&mut self, addr: &str) {
        self.saved_nvrs.retain(|s| s.addr != addr);
        let _ = save_nvrs(&self.saved_nvrs);
    }

    fn drain_bg_events(&mut self, now: Instant) {
        while let Ok(ev) = self.bg_rx.try_recv() {
            match ev {
                BgEvent::NvrLoginDone { meta, result } => {
                    if meta.from_modal {
                        self.add_form.connecting = false;
                    }
                    match result {
                        Ok((session, all_channels)) => {
                            let snap = session.snapshot();
                            let serial = snap.login.serial.clone();
                            let usable = filter_usable_channels(&all_channels);
                            let total_discovered = all_channels.len();
                            let usable_count = usable.len() as u32;
                            let start_channel = usable
                                .first()
                                .map(|c| c.channel)
                                .unwrap_or_else(|| snap.login.default_start_channel());
                            let display_name = if !meta.name.trim().is_empty() {
                                meta.name.trim().to_string()
                            } else if !serial.is_empty() {
                                serial.clone()
                            } else {
                                meta.addr.clone()
                            };

                            let id = self.state.allocate_nvr_id("nvr");
                            self.preview.register_nvr(id.clone(), session.clone());
                            self.ptz.probe_nvr_channels(&id, &session, &usable);

                            let entry = NvrEntry {
                                id,
                                name: display_name.clone(),
                                addr: meta.addr.clone(),
                                username: meta.username.clone(),
                                password: meta.password.clone(),
                                remember_password: meta.remember_password,
                                serial,
                                start_channel,
                                channel_count: usable_count,
                                all_channels,
                                channels: usable,
                                show_offline_channels: false,
                                auto_detect_channels: true,
                                is_demo: false,
                                expanded: self.state.nvrs.is_empty(),
                                reconnecting: false,
                                refreshing_channels: false,
                                last_error: None,
                                session,
                            };
                            self.state.add_nvr(entry, now);

                            if meta.persist_to_saved {
                                self.upsert_saved_nvr(SavedNvr {
                                    name: display_name.clone(),
                                    addr: meta.addr,
                                    username: meta.username,
                                    password: if meta.remember_password {
                                        Some(meta.password)
                                    } else {
                                        None
                                    },
                                    start_channel,
                                    channel_count: usable_count,
                                    auto_detect_channels: true,
                                });
                            }

                            if meta.from_modal {
                                self.show_add_modal = false;
                                self.add_form.error = None;
                            }
                            self.status_notice = Some((
                                format!(
                                    "Connected: {display_name} ({usable_count}/{total_discovered} active channels)"
                                ),
                                false,
                            ));
                        }
                        Err(err) => {
                            if meta.from_modal {
                                self.add_form.error = Some(err);
                            } else {
                                self.status_notice =
                                    Some((format!("Connection failed: {err}"), true));
                            }
                        }
                    }
                }
                BgEvent::DemoNvrReady { result } => {
                    self.demo_starting = false;
                    match result {
                        Ok((server, session, addr, all_channels)) => {
                            let snap = session.snapshot();
                            let usable = filter_usable_channels(&all_channels);
                            let ch_count = usable.len() as u32;
                            let start_ch = usable.first().map(|c| c.channel).unwrap_or(33);
                            let id = self.state.allocate_nvr_id("demo");
                            let demo_idx = self.demo_servers.len() + 1;
                            let name = if demo_idx == 1 {
                                "Demo NVR".to_string()
                            } else {
                                format!("Demo NVR #{demo_idx}")
                            };

                            self.preview.register_nvr(id.clone(), session.clone());
                            self.ptz.probe_nvr_channels(&id, &session, &usable);
                            self.demo_servers.insert(id.clone(), server);

                            let entry = NvrEntry {
                                id,
                                name: name.clone(),
                                addr,
                                username: "admin".to_string(),
                                password: "12345".to_string(),
                                remember_password: false,
                                serial: snap.login.serial,
                                start_channel: start_ch,
                                channel_count: ch_count,
                                all_channels,
                                channels: usable,
                                show_offline_channels: false,
                                auto_detect_channels: true,
                                is_demo: true,
                                expanded: self.state.nvrs.is_empty(),
                                reconnecting: false,
                                refreshing_channels: false,
                                last_error: None,
                                session,
                            };
                            self.state.add_nvr(entry, now);
                            self.status_notice = Some((
                                format!("Started {name} ({ch_count}ch animated stream)"),
                                false,
                            ));
                        }
                        Err(err) => {
                            self.status_notice = Some((err, true));
                        }
                    }
                }
                BgEvent::NvrReconnectDone { nvr_id, result } => {
                    match result {
                        Ok((new_session, all_channels)) => {
                            let new_serial = new_session.snapshot().login.serial;
                            let mut nvr_name = String::new();
                            let mut usable_cnt = 0usize;
                            if let Some(entry) = self.state.nvr_mut(&nvr_id) {
                                entry.reconnecting = false;
                                entry.refreshing_channels = false;
                                entry.last_error = None;
                                entry.session = new_session.clone();
                                if !new_serial.is_empty() {
                                    entry.serial = new_serial;
                                }
                                entry.set_discovered_channels(all_channels);
                                usable_cnt = entry.channels.len();
                                nvr_name = entry.name.clone();
                            }
                            // Force slots using this NVR to restart against the fresh session.
                            self.ptz.clear_nvr(&nvr_id);
                            if let Some(entry) = self.state.nvrs.iter().find(|n| n.id == nvr_id) {
                                self.ptz
                                    .probe_nvr_channels(&nvr_id, &new_session, &entry.channels);
                            }
                            self.preview.unregister_nvr(&nvr_id);
                            self.preview.register_nvr(nvr_id, new_session);
                            self.state.clamp_page();
                            self.state.request_immediate_reconcile(now);
                            self.status_notice = Some((
                                format!("Reconnected: {nvr_name} ({usable_cnt} active channels)"),
                                false,
                            ));
                        }
                        Err(err) => {
                            if let Some(entry) = self.state.nvr_mut(&nvr_id) {
                                entry.reconnecting = false;
                                entry.last_error = Some(err.clone());
                            }
                            self.status_notice = Some((format!("Reconnect failed: {err}"), true));
                        }
                    }
                }
                BgEvent::NvrChannelsRefreshed {
                    nvr_id,
                    all_channels,
                } => {
                    let total = all_channels.len();
                    let mut nvr_name = String::new();
                    let mut usable_cnt = 0usize;
                    if let Some(entry) = self.state.nvr_mut(&nvr_id) {
                        entry.refreshing_channels = false;
                        entry.set_discovered_channels(all_channels);
                        usable_cnt = entry.channels.len();
                        nvr_name = entry.name.clone();
                    }
                    if let Some(entry) = self.state.nvrs.iter().find(|n| n.id == nvr_id) {
                        self.ptz
                            .probe_nvr_channels(&nvr_id, &entry.session, &entry.channels);
                    }
                    self.state.clamp_page();
                    self.state.request_immediate_reconcile(now);
                    self.status_notice = Some((
                        format!("Refreshed channels: {nvr_name} ({usable_cnt}/{total} active)"),
                        false,
                    ));
                }
            }
        }
    }

    fn handle_global_shortcuts(&mut self, ctx: &egui::Context, now: Instant) {
        if self.show_add_modal || ctx.wants_keyboard_input() {
            return;
        }

        let live_mode = self.mode == ViewMode::Live;
        let mut mute_pressed = false;
        ctx.input(|i| {
            if i.key_pressed(Key::M) {
                mute_pressed = true;
            }
            if live_mode {
                if i.key_pressed(Key::Num1) {
                    self.state.set_layout(GridLayout::Grid1x1, now);
                } else if i.key_pressed(Key::Num2) {
                    self.state.set_layout(GridLayout::Grid2x2, now);
                } else if i.key_pressed(Key::Num3) {
                    self.state.set_layout(GridLayout::Grid3x3, now);
                } else if i.key_pressed(Key::Num4) {
                    self.state.set_layout(GridLayout::Grid4x4, now);
                } else if i.key_pressed(Key::Escape) {
                    self.state.restore_zoom(now);
                } else if i.key_pressed(Key::PageDown) || i.key_pressed(Key::ArrowRight) {
                    self.state.next_page(now, true);
                } else if i.key_pressed(Key::PageUp) || i.key_pressed(Key::ArrowLeft) {
                    self.state.prev_page(now, true);
                }
            }
        });
        if mute_pressed {
            self.toggle_mute();
        }
    }

    fn render_top_toolbar(&mut self, ctx: &egui::Context, now: Instant) {
        let mut switch_to: Option<ViewMode> = None;

        egui::TopBottomPanel::top("hik_top_toolbar")
            .exact_height(44.0)
            .frame(
                egui::Frame::none()
                    .fill(BG_PANEL)
                    .inner_margin(egui::Margin::symmetric(10.0, 6.0))
                    .stroke(Stroke::new(1.0, BORDER_SUBTLE)),
            )
            .show(ctx, |ui| {
                ui.horizontal_centered(|ui| {
                    // Sidebar toggle
                    let side_word = if self.mode == ViewMode::Live {
                        "Devices"
                    } else {
                        "Calendar"
                    };
                    let toggle_lbl = if self.sidebar_open {
                        format!("◀ {side_word}")
                    } else {
                        format!("▶ {side_word}")
                    };
                    if ui
                        .add(
                            egui::Button::new(RichText::new(toggle_lbl).size(13.0))
                                .fill(BG_CARD)
                                .rounding(Rounding::same(5.0)),
                        )
                        .clicked()
                    {
                        self.sidebar_open = !self.sidebar_open;
                    }

                    ui.separator();

                    // Live / Playback mode switch
                    let is_live = self.mode == ViewMode::Live;
                    if ui
                        .add(
                            egui::Button::new(
                                RichText::new("Live")
                                    .size(13.0)
                                    .strong()
                                    .color(if is_live { Color32::WHITE } else { TEXT_PRIMARY }),
                            )
                            .fill(if is_live { ACCENT_BLUE } else { BG_CARD })
                            .stroke(Stroke::new(
                                1.0,
                                if is_live { ACCENT_BLUE } else { BORDER_SUBTLE },
                            ))
                            .rounding(Rounding::same(5.0))
                            .min_size(Vec2::new(54.0, 28.0)),
                        )
                        .clicked()
                    {
                        switch_to = Some(ViewMode::Live);
                    }
                    if ui
                        .add(
                            egui::Button::new(
                                RichText::new("Playback")
                                    .size(13.0)
                                    .strong()
                                    .color(if !is_live { Color32::WHITE } else { TEXT_PRIMARY }),
                            )
                            .fill(if !is_live { ACCENT_BLUE } else { BG_CARD })
                            .stroke(Stroke::new(
                                1.0,
                                if !is_live { ACCENT_BLUE } else { BORDER_SUBTLE },
                            ))
                            .rounding(Rounding::same(5.0))
                            .min_size(Vec2::new(76.0, 28.0)),
                        )
                        .on_hover_text("Single-channel recording playback, timeline scrub & clip download")
                        .clicked()
                    {
                        switch_to = Some(ViewMode::Playback);
                    }

                    ui.separator();

                    if is_live {
                        // Layout presets 1x1 .. 4x4
                        for layout in GridLayout::all() {
                            let active = self.state.layout == layout;
                            let btn = egui::Button::new(
                                RichText::new(layout.label())
                                    .size(13.0)
                                    .strong()
                                    .color(if active { Color32::WHITE } else { TEXT_PRIMARY }),
                            )
                            .fill(if active { ACCENT_BLUE } else { BG_CARD })
                            .stroke(Stroke::new(
                                1.0,
                                if active { ACCENT_BLUE } else { BORDER_SUBTLE },
                            ))
                            .rounding(Rounding::same(5.0))
                            .min_size(Vec2::new(42.0, 28.0));

                            if ui.add(btn).clicked() {
                                self.state.set_layout(layout, now);
                            }
                        }

                        if let Some(restore) = &self.state.zoom_restore {
                            let back_text = format!("↩ Back {} (Esc)", restore.prev_layout.label());
                            if ui
                                .add(
                                    egui::Button::new(
                                        RichText::new(back_text).size(12.5).color(Color32::WHITE),
                                    )
                                    .fill(ACCENT_BLUE_DIM)
                                    .rounding(Rounding::same(5.0)),
                                )
                                .clicked()
                            {
                                self.state.restore_zoom(now);
                            }
                        }

                        ui.separator();

                        // Pagination controls
                        let total_pages = self.state.total_pages();
                        let cur_page = self.state.page;

                        if ui
                            .add_enabled(
                                cur_page > 0,
                                egui::Button::new(RichText::new("< Prev").size(12.5))
                                    .fill(BG_CARD)
                                    .rounding(Rounding::same(5.0)),
                            )
                            .clicked()
                        {
                            self.state.prev_page(now, false);
                        }

                        let page_text = format!("Page {} / {}", cur_page + 1, total_pages);
                        ui.label(
                            RichText::new(page_text)
                                .size(13.0)
                                .strong()
                                .color(TEXT_PRIMARY),
                        );

                        if ui
                            .add_enabled(
                                cur_page + 1 < total_pages,
                                egui::Button::new(RichText::new("Next >").size(12.5))
                                    .fill(BG_CARD)
                                    .rounding(Rounding::same(5.0)),
                            )
                            .clicked()
                        {
                            self.state.next_page(now, false);
                        }
                    } else {
                        let pb_title = self
                            .playback
                            .target()
                            .map(|t| format!("Single-Channel Playback · {}", t.label))
                            .unwrap_or_else(|| "Single-Channel Playback".into());
                        ui.label(
                            RichText::new(pb_title)
                                .size(13.0)
                                .strong()
                                .color(TEXT_PRIMARY),
                        );
                    }

                    // Right-aligned HUD, HW/SW toggle, volume/mute, and (in Live) stream policy
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        // HUD toggle
                        let hud_on = self.state.show_hud;
                        if ui
                            .add(
                                egui::Button::new(RichText::new("HUD").size(12.5).color(
                                    if hud_on { Color32::WHITE } else { TEXT_MUTED },
                                ))
                                .fill(if hud_on { ACCENT_BLUE_DIM } else { BG_CARD })
                                .rounding(Rounding::same(5.0)),
                            )
                            .on_hover_text("Toggle on-screen display overlay (OSD/HUD)")
                            .clicked()
                        {
                            self.state.show_hud = !self.state.show_hud;
                        }

                        // MFT backend preference toggle
                        let hw = self.state.prefer_hardware;
                        let hw_label = if hw { "D3D11 HW" } else { "SW MFT" };
                        let hw_color = if hw { BADGE_HW } else { BADGE_SW };
                        if ui
                            .add(
                                egui::Button::new(
                                    RichText::new(hw_label)
                                        .size(12.5)
                                        .strong()
                                        .color(Color32::from_rgb(10, 14, 20)),
                                )
                                .fill(hw_color)
                                .rounding(Rounding::same(5.0)),
                            )
                            .on_hover_text(
                                "Switch between Windows MFT D3D11 hardware and software decoders",
                            )
                            .clicked()
                        {
                            self.state.prefer_hardware = !self.state.prefer_hardware;
                            if self.mode == ViewMode::Live {
                                self.resync_decoders_only();
                            }
                        }

                        ui.separator();

                        // Audio volume percentage + slider + mute toggle (right-to-left order)
                        let muted = self.state.muted;
                        let vol_pct_display = if muted {
                            0u32
                        } else {
                            (self.state.volume * 100.0).round() as u32
                        };
                        ui.add_sized(
                            Vec2::new(36.0, 20.0),
                            egui::Label::new(
                                RichText::new(format!("{vol_pct_display:>3}%"))
                                    .size(12.0)
                                    .monospace()
                                    .color(if muted || vol_pct_display == 0 {
                                        TEXT_MUTED
                                    } else {
                                        TEXT_PRIMARY
                                    }),
                            ),
                        );

                        let mut vol_slider = (self.state.volume * 100.0).round() as u32;
                        let prev_slider = vol_slider;
                        ui.scope(|ui| {
                            ui.spacing_mut().slider_width = 84.0;
                            ui.add(
                                egui::Slider::new(&mut vol_slider, 0..=100)
                                    .show_value(false),
                            )
                            .on_hover_text("Audio playback volume (0%–100%)");
                        });
                        if vol_slider != prev_slider {
                            self.set_volume(vol_slider as f32 / 100.0);
                        }

                        let (mute_lbl, mute_bg, mute_fg) = if muted {
                            ("Muted", Color32::from_rgb(90, 32, 36), COLOR_ERR)
                        } else {
                            ("Audio", BG_CARD, BADGE_HW)
                        };
                        if ui
                            .add(
                                egui::Button::new(
                                    RichText::new(mute_lbl)
                                        .size(12.0)
                                        .strong()
                                        .color(mute_fg),
                                )
                                .fill(mute_bg)
                                .stroke(Stroke::new(
                                    1.0,
                                    if muted { COLOR_ERR } else { BORDER_SUBTLE },
                                ))
                                .rounding(Rounding::same(5.0))
                                .min_size(Vec2::new(52.0, 26.0)),
                            )
                            .on_hover_text("Mute / unmute audio (shortcut: M)")
                            .clicked()
                        {
                            self.toggle_mute();
                        }

                        if is_live {
                            ui.separator();

                            // Stream quality policy selector
                            let mut policy = self.state.stream_policy;
                            egui::ComboBox::from_id_salt("stream_policy_combo")
                                .selected_text(policy_label(policy))
                                .width(136.0)
                                .show_ui(ui, |ui| {
                                    ui.selectable_value(
                                        &mut policy,
                                        StreamPolicy::AutoByLayout,
                                        policy_label(StreamPolicy::AutoByLayout),
                                    );
                                    ui.selectable_value(
                                        &mut policy,
                                        StreamPolicy::SubOnly,
                                        policy_label(StreamPolicy::SubOnly),
                                    );
                                    ui.selectable_value(
                                        &mut policy,
                                        StreamPolicy::MainOnly,
                                        policy_label(StreamPolicy::MainOnly),
                                    );
                                });
                            if policy != self.state.stream_policy {
                                self.state.set_stream_policy(policy, now);
                            }
                            ui.label(RichText::new("Stream:").size(12.5).color(TEXT_MUTED));
                        }
                    });
                });
            });

        match switch_to {
            Some(ViewMode::Playback) => self.enter_playback_mode(ctx),
            Some(ViewMode::Live) => self.enter_live_mode(now),
            None => {}
        }
    }

    fn render_sidebar(
        &mut self,
        ctx: &egui::Context,
        now: Instant,
        desired: &[Option<SlotSpec>],
        telemetry: &[SlotTelemetry],
    ) {
        if !self.sidebar_open {
            return;
        }

        // Count active streaming slots per NVR and collect currently displayed channels.
        let mut active_streams_by_nvr: HashMap<String, usize> = HashMap::new();
        let mut live_channels: HashMap<(String, u32), SlotState> = HashMap::new();
        for (idx, spec_opt) in desired.iter().enumerate() {
            if let Some(spec) = spec_opt {
                if let Some(tel) = telemetry.get(idx) {
                    if tel.state == SlotState::Streaming {
                        *active_streams_by_nvr
                            .entry(spec.key.nvr_id.clone())
                            .or_insert(0) += 1;
                    }
                    live_channels.insert((spec.key.nvr_id.clone(), spec.key.channel), tel.state.clone());
                }
            }
        }

        let mut action_remove_nvr: Option<String> = None;
        let mut action_reconnect_nvr: Option<String> = None;
        let mut action_refresh_channels: Option<String> = None;
        let mut action_offline_toggled = false;
        let mut action_jump_ch: Option<(String, u32)> = None;
        let mut action_zoom_ch: Option<(String, u32)> = None;
        let mut action_connect_saved: Option<SavedNvr> = None;
        let mut action_delete_saved: Option<String> = None;

        egui::SidePanel::left("hik_device_sidebar")
            .default_width(276.0)
            .min_width(230.0)
            .max_width(400.0)
            .frame(
                egui::Frame::none()
                    .fill(BG_PANEL)
                    .inner_margin(egui::Margin::same(10.0))
                    .stroke(Stroke::new(1.0, BORDER_SUBTLE)),
            )
            .show(ctx, |ui| {
                ui.horizontal(|ui| {
                    ui.label(
                        RichText::new("Devices & Channels")
                            .size(15.0)
                            .strong()
                            .color(TEXT_PRIMARY),
                    );
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        let nvr_cnt = self.state.nvrs.len();
                        let label = if nvr_cnt == 1 {
                            "1 NVR".to_string()
                        } else {
                            format!("{nvr_cnt} NVRs")
                        };
                        ui.label(RichText::new(label).size(12.0).color(TEXT_MUTED));
                    });
                });

                ui.add_space(8.0);

                // Action buttons
                if ui
                    .add_sized(
                        Vec2::new(ui.available_width(), 32.0),
                        egui::Button::new(
                            RichText::new("+ Add NVR")
                                .size(13.5)
                                .strong()
                                .color(Color32::WHITE),
                        )
                        .fill(ACCENT_BLUE)
                        .rounding(Rounding::same(6.0)),
                    )
                    .clicked()
                {
                    self.add_form.error = None;
                    self.show_add_modal = true;
                }

                ui.add_space(6.0);

                ui.horizontal(|ui| {
                    let demo_btn = egui::Button::new(
                        RichText::new(if self.demo_starting {
                            "Starting Demo NVR..."
                        } else {
                            "+ Add Demo NVR (32ch)"
                        })
                        .size(13.0)
                        .color(TEXT_PRIMARY),
                    )
                    .fill(BG_CARD)
                    .stroke(Stroke::new(1.0, BADGE_DEMO))
                    .rounding(Rounding::same(6.0));

                    if ui
                        .add_enabled(
                            !self.demo_starting,
                            demo_btn.min_size(Vec2::new(ui.available_width(), 30.0)),
                        )
                        .clicked()
                    {
                        self.spawn_demo_nvr(ctx);
                    }
                });

                if let Some((msg, is_err)) = &self.status_notice {
                    ui.add_space(6.0);
                    egui::Frame::none()
                        .fill(if *is_err {
                            Color32::from_rgb(60, 22, 26)
                        } else {
                            Color32::from_rgb(22, 36, 56)
                        })
                        .rounding(Rounding::same(5.0))
                        .inner_margin(egui::Margin::symmetric(8.0, 5.0))
                        .show(ui, |ui| {
                            ui.label(
                                RichText::new(msg)
                                    .size(11.5)
                                    .color(if *is_err { COLOR_ERR } else { TEXT_PRIMARY }),
                            );
                        });
                }

                // NVR filter dropdown
                if !self.state.nvrs.is_empty() {
                    ui.add_space(8.0);
                    let mut filter = self.state.selected_nvr_filter.clone();
                    let current_label = match &filter {
                        None => format!("All NVRs ({} ch)", self.state.total_channel_count()),
                        Some(id) => self
                            .state
                            .nvrs
                            .iter()
                            .find(|n| &n.id == id)
                            .map(|n| format!("{} ({}ch)", n.name, n.active_channel_count()))
                            .unwrap_or_else(|| "All NVRs".into()),
                    };

                    ui.horizontal(|ui| {
                        ui.label(RichText::new("Filter:").size(12.0).color(TEXT_MUTED));
                        let combo_w = (ui.available_width() - 2.0).max(110.0);
                        egui::ComboBox::from_id_salt("nvr_filter_combo")
                            .selected_text(&current_label)
                            .width(combo_w)
                            .truncate()
                            .show_ui(ui, |ui| {
                                ui.selectable_value(
                                    &mut filter,
                                    None,
                                    format!("All NVRs ({} ch)", self.state.total_channel_count()),
                                );
                                for nvr in &self.state.nvrs {
                                    ui.selectable_value(
                                        &mut filter,
                                        Some(nvr.id.clone()),
                                        format!("{} ({}ch)", nvr.name, nvr.active_channel_count()),
                                    );
                                }
                            })
                            .response
                            .on_hover_text(&current_label);
                    });
                    if filter != self.state.selected_nvr_filter {
                        self.state.set_nvr_filter(filter, now);
                    }
                }

                ui.add_space(6.0);
                ui.separator();

                egui::ScrollArea::vertical()
                    .auto_shrink([false, false])
                    .show(ui, |ui| {
                        if self.state.nvrs.is_empty() {
                            ui.add_space(12.0);
                            ui.label(
                                RichText::new("No NVR connected yet.\nClick \"+ Add NVR\" above to connect a device, or \"+ Add Demo NVR (32ch)\" to try 16-channel decoding and scroll paging.")
                                    .size(12.0)
                                    .color(TEXT_MUTED),
                            );
                        }

                        for nvr in &mut self.state.nvrs {
                            let active_cnt =
                                active_streams_by_nvr.get(&nvr.id).copied().unwrap_or(0);

                            egui::Frame::none()
                                .fill(BG_CARD)
                                .stroke(Stroke::new(1.0, BORDER_SUBTLE))
                                .rounding(Rounding::same(6.0))
                                .inner_margin(egui::Margin::same(8.0))
                                .show(ui, |ui| {
                                    ui.horizontal(|ui| {
                                        let arrow = if nvr.expanded { "▾" } else { "▸" };
                                        if ui
                                            .add(
                                                egui::Button::new(
                                                    RichText::new(format!("{arrow} {}", nvr.name))
                                                        .size(13.5)
                                                        .strong()
                                                        .color(TEXT_PRIMARY),
                                                )
                                                .frame(false),
                                            )
                                            .clicked()
                                        {
                                            nvr.expanded = !nvr.expanded;
                                        }
                                        if nvr.is_demo {
                                            egui::Frame::none()
                                                .fill(BADGE_DEMO)
                                                .rounding(Rounding::same(3.0))
                                                .inner_margin(egui::Margin::symmetric(4.0, 1.0))
                                                .show(ui, |ui| {
                                                    ui.label(
                                                        RichText::new("DEMO")
                                                            .size(10.0)
                                                            .strong()
                                                            .color(Color32::WHITE),
                                                    );
                                                });
                                        }
                                    });

                                    ui.label(
                                        RichText::new(&nvr.addr)
                                            .size(11.5)
                                            .monospace()
                                            .color(TEXT_MUTED),
                                    );
                                    if !nvr.serial.is_empty() {
                                        ui.label(
                                            RichText::new(format!("Serial: {}", nvr.serial))
                                                .size(11.0)
                                                .color(TEXT_MUTED),
                                        );
                                    }
                                    let usable_cnt = nvr.channels.len();
                                    let total_cnt = nvr.all_channels.len().max(usable_cnt);
                                    let chan_summary = if total_cnt > usable_cnt {
                                        format!(
                                            "Active: {usable_cnt}/{total_cnt} ch · Live: {active_cnt}"
                                        )
                                    } else {
                                        format!(
                                            "Active: {} ch · Live: {active_cnt}",
                                            nvr.active_channel_count()
                                        )
                                    };
                                    ui.label(
                                        RichText::new(chan_summary)
                                            .size(11.5)
                                            .color(if active_cnt > 0 {
                                                BADGE_HW
                                            } else {
                                                TEXT_MUTED
                                            }),
                                    );

                                    if let Some(err) = &nvr.last_error {
                                        ui.label(
                                            RichText::new(format!("Error: {err}"))
                                                .size(11.0)
                                                .color(COLOR_ERR),
                                        );
                                    }

                                    ui.add_space(4.0);
                                    ui.horizontal(|ui| {
                                        if nvr.reconnecting {
                                            ui.spinner();
                                            ui.label(
                                                RichText::new("Reconnecting...")
                                                    .size(11.5)
                                                    .color(TEXT_MUTED),
                                            );
                                        } else {
                                            if ui
                                                .add(
                                                    egui::Button::new(
                                                        RichText::new("Reconnect").size(11.5),
                                                    )
                                                    .fill(BG_PANEL)
                                                    .rounding(Rounding::same(4.0)),
                                                )
                                                .clicked()
                                            {
                                                action_reconnect_nvr = Some(nvr.id.clone());
                                            }

                                            if nvr.refreshing_channels {
                                                ui.spinner();
                                            } else if ui
                                                .add(
                                                    egui::Button::new(
                                                        RichText::new("Refresh").size(11.5),
                                                    )
                                                    .fill(BG_PANEL)
                                                    .rounding(Rounding::same(4.0)),
                                                )
                                                .on_hover_text(
                                                    "Re-query active and online channels from this NVR",
                                                )
                                                .clicked()
                                            {
                                                action_refresh_channels = Some(nvr.id.clone());
                                            }
                                        }

                                        if ui
                                            .add(
                                                egui::Button::new(
                                                    RichText::new("Remove")
                                                        .size(11.5)
                                                        .color(COLOR_ERR),
                                                )
                                                .fill(BG_PANEL)
                                                .rounding(Rounding::same(4.0)),
                                            )
                                            .clicked()
                                        {
                                            action_remove_nvr = Some(nvr.id.clone());
                                        }
                                    });

                                    // Expandable channel tree
                                    if nvr.expanded {
                                        ui.add_space(4.0);
                                        ui.separator();
                                        let offline_cnt = nvr.offline_channel_count();
                                        if offline_cnt > 0 {
                                            let prev = nvr.show_offline_channels;
                                            ui.checkbox(
                                                &mut nvr.show_offline_channels,
                                                RichText::new(format!(
                                                    "Show offline channels ({offline_cnt})"
                                                ))
                                                .size(11.5)
                                                .color(TEXT_MUTED),
                                            );
                                            if nvr.show_offline_channels != prev {
                                                action_offline_toggled = true;
                                            }
                                        }
                                        for ch_info in nvr.active_channels() {
                                            let ch = ch_info.channel;
                                            let live_state =
                                                live_channels.get(&(nvr.id.clone(), ch));
                                            let (dot, dot_color) = match live_state {
                                                Some(SlotState::Streaming) => ("●", BADGE_HW),
                                                Some(SlotState::Connecting | SlotState::Buffering) => {
                                                    ("●", BADGE_SUB)
                                                }
                                                Some(SlotState::Reconnecting { .. }) => {
                                                    ("●", COLOR_WARN)
                                                }
                                                Some(SlotState::Error(_)) => ("●", COLOR_ERR),
                                                _ if ch_info.online => ("○", TEXT_MUTED),
                                                _ => ("×", Color32::from_rgb(100, 110, 125)),
                                            };

                                            let has_ptz = self
                                                .ptz
                                                .is_supported(&PtzChannelKey::new(&nvr.id, ch));
                                            let ptz_tag = if has_ptz { " [PTZ]" } else { "" };
                                            let row_text = match &ch_info.camera_ip {
                                                Some(ip) => format!(
                                                    "{dot} CH {:02}{ptz_tag}  {ip}",
                                                    ch_info.display_index
                                                ),
                                                None => format!(
                                                    "{dot} CH {:02}{ptz_tag}",
                                                    ch_info.display_index
                                                ),
                                            };
                                            let text_color = if live_state.is_some() {
                                                dot_color
                                            } else if ch_info.online {
                                                TEXT_PRIMARY
                                            } else {
                                                TEXT_MUTED
                                            };
                                            let tip = format!(
                                                "Channel {} (Device ID {} · {})",
                                                ch_info.display_index,
                                                ch,
                                                if ch_info.online { "Online" } else { "Offline" }
                                            );
                                            let resp = ui
                                                .add(
                                                    egui::Label::new(
                                                        RichText::new(row_text)
                                                            .size(12.0)
                                                            .color(text_color),
                                                    )
                                                    .sense(Sense::click()),
                                                )
                                                .on_hover_text(tip);
                                            if resp.double_clicked() {
                                                action_zoom_ch = Some((nvr.id.clone(), ch));
                                            } else if resp.clicked() {
                                                action_jump_ch = Some((nvr.id.clone(), ch));
                                            }
                                        }
                                    }
                                });
                            ui.add_space(6.0);
                        }

                        // Saved NVR presets not currently connected
                        let connected_addrs: Vec<&str> =
                            self.state.nvrs.iter().map(|n| n.addr.as_str()).collect();
                        let disconnected_saved: Vec<SavedNvr> = self
                            .saved_nvrs
                            .iter()
                            .filter(|s| !connected_addrs.contains(&s.addr.as_str()))
                            .cloned()
                            .collect();

                        if !disconnected_saved.is_empty() {
                            ui.add_space(8.0);
                            ui.separator();
                            ui.add_space(4.0);
                            ui.label(
                                RichText::new("Saved Devices (nvr_list.json)")
                                    .size(12.5)
                                    .strong()
                                    .color(TEXT_MUTED),
                            );
                            ui.add_space(4.0);

                            for saved in disconnected_saved {
                                egui::Frame::none()
                                    .fill(Color32::from_rgb(20, 26, 36))
                                    .stroke(Stroke::new(1.0, BORDER_SUBTLE))
                                    .rounding(Rounding::same(5.0))
                                    .inner_margin(egui::Margin::same(7.0))
                                    .show(ui, |ui| {
                                        ui.label(
                                            RichText::new(&saved.name)
                                                .size(12.5)
                                                .strong()
                                                .color(TEXT_PRIMARY),
                                        );
                                        ui.label(
                                            RichText::new(format!(
                                                "{} · {} ({}ch)",
                                                saved.addr, saved.username, saved.channel_count
                                            ))
                                            .size(11.0)
                                            .color(TEXT_MUTED),
                                        );
                                        ui.add_space(3.0);
                                        ui.horizontal(|ui| {
                                            let btn_lbl = if saved.password.is_some() {
                                                "Connect"
                                            } else {
                                                "Fill Form"
                                            };
                                            if ui
                                                .add(
                                                    egui::Button::new(
                                                        RichText::new(btn_lbl).size(11.5),
                                                    )
                                                    .fill(ACCENT_BLUE_DIM)
                                                    .rounding(Rounding::same(4.0)),
                                                )
                                                .clicked()
                                            {
                                                action_connect_saved = Some(saved.clone());
                                            }
                                            if ui
                                                .add(
                                                    egui::Button::new(
                                                        RichText::new("Delete")
                                                            .size(11.5)
                                                            .color(COLOR_ERR),
                                                    )
                                                    .fill(BG_PANEL)
                                                    .rounding(Rounding::same(4.0)),
                                                )
                                                .clicked()
                                            {
                                                action_delete_saved = Some(saved.addr.clone());
                                            }
                                        });
                                    });
                                ui.add_space(5.0);
                            }
                        }
                    });
            });

        if let Some(id) = action_reconnect_nvr {
            self.spawn_nvr_reconnect(id, ctx);
        }
        if let Some(id) = action_refresh_channels {
            self.spawn_refresh_channels(id, ctx);
        }
        if action_offline_toggled {
            self.state.clamp_page();
            self.state.request_immediate_reconcile(now);
        }
        if let Some(id) = action_remove_nvr {
            self.remove_nvr_by_id(&id, now);
        }
        if let Some((nvr_id, ch)) = action_zoom_ch {
            self.state.zoom_to_channel(&nvr_id, ch, now);
        } else if let Some((nvr_id, ch)) = action_jump_ch {
            self.state.jump_to_channel_debounced(&nvr_id, ch, now);
        }
        if let Some(saved) = action_connect_saved {
            if let Some(password) = saved.password {
                let meta = PendingLoginMeta {
                    from_modal: false,
                    name: saved.name,
                    addr: normalize_nvr_addr(&saved.addr),
                    username: saved.username,
                    password,
                    override_range: None,
                    remember_password: true,
                    persist_to_saved: false,
                };
                self.spawn_nvr_login(meta, ctx);
            } else {
                self.add_form = AddNvrForm {
                    name: saved.name,
                    addr: saved.addr,
                    username: saved.username,
                    password: String::new(),
                    show_password: false,
                    remember_password: false,
                    connecting: false,
                    error: None,
                };
                self.show_add_modal = true;
            }
        }
        if let Some(addr) = action_delete_saved {
            self.delete_saved_nvr(&addr);
        }
    }

    fn render_add_nvr_modal(&mut self, ctx: &egui::Context) {
        if !self.show_add_modal {
            return;
        }

        let mut open = self.show_add_modal;
        let mut submit = false;
        let mut cancel = false;

        egui::Window::new("Add Hikvision NVR")
            .open(&mut open)
            .collapsible(false)
            .resizable(false)
            .anchor(Align2::CENTER_CENTER, Vec2::ZERO)
            .fixed_size(Vec2::new(430.0, 0.0))
            .frame(
                egui::Frame::window(&ctx.style())
                    .fill(BG_CARD)
                    .stroke(Stroke::new(1.0, ACCENT_BLUE_DIM))
                    .rounding(Rounding::same(8.0))
                    .inner_margin(egui::Margin::same(16.0)),
            )
            .show(ctx, |ui| {
                let busy = self.add_form.connecting;

                egui::Grid::new("add_nvr_form_grid")
                    .num_columns(2)
                    .spacing([12.0, 10.0])
                    .min_col_width(86.0)
                    .show(ui, |ui| {
                        ui.label(RichText::new("Device Name").color(TEXT_PRIMARY));
                        let name_resp = ui.add_enabled(
                            !busy,
                            egui::TextEdit::singleline(&mut self.add_form.name)
                                .desired_width(290.0)
                                .hint_text("Optional; defaults to serial or address"),
                        );
                        if name_resp.lost_focus() && ui.input(|i| i.key_pressed(Key::Enter)) {
                            submit = true;
                        }
                        ui.end_row();

                        ui.label(RichText::new("Address").color(TEXT_PRIMARY));
                        ui.vertical(|ui| {
                            let resp = ui.add_enabled(
                                !busy,
                                egui::TextEdit::singleline(&mut self.add_form.addr)
                                    .desired_width(290.0)
                                    .hint_text("192.168.1.64:8000"),
                            );
                            if resp.lost_focus() && ui.input(|i| i.key_pressed(Key::Enter)) {
                                submit = true;
                            }
                            let trimmed = self.add_form.addr.trim();
                            if !trimmed.is_empty() && !trimmed.contains(':') {
                                ui.label(
                                    RichText::new(format!(
                                        "Will connect to {}",
                                        normalize_nvr_addr(trimmed)
                                    ))
                                    .size(11.0)
                                    .color(BADGE_SUB),
                                );
                            } else {
                                ui.label(
                                    RichText::new("Defaults to port :8000 if omitted")
                                        .size(11.0)
                                        .color(TEXT_MUTED),
                                );
                            }
                        });
                        ui.end_row();

                        ui.label(RichText::new("Username").color(TEXT_PRIMARY));
                        let user_resp = ui.add_enabled(
                            !busy,
                            egui::TextEdit::singleline(&mut self.add_form.username)
                                .desired_width(290.0)
                                .hint_text("admin"),
                        );
                        if user_resp.lost_focus() && ui.input(|i| i.key_pressed(Key::Enter)) {
                            submit = true;
                        }
                        ui.end_row();

                        ui.label(RichText::new("Password").color(TEXT_PRIMARY));
                        ui.horizontal(|ui| {
                            let pw_resp = ui.add_enabled(
                                !busy,
                                egui::TextEdit::singleline(&mut self.add_form.password)
                                    .password(!self.add_form.show_password)
                                    .desired_width(234.0),
                            );
                            if pw_resp.lost_focus() && ui.input(|i| i.key_pressed(Key::Enter)) {
                                submit = true;
                            }
                            let eye_lbl = if self.add_form.show_password {
                                "Hide"
                            } else {
                                "Show"
                            };
                            if ui
                                .add_enabled(
                                    !busy,
                                    egui::Button::new(eye_lbl).min_size(Vec2::new(48.0, 22.0)),
                                )
                                .clicked()
                            {
                                self.add_form.show_password = !self.add_form.show_password;
                            }
                        });
                        ui.end_row();

                        ui.label("");
                        ui.add_enabled(
                            !busy,
                            egui::Checkbox::new(
                                &mut self.add_form.remember_password,
                                "Remember password (saved to nvr_list.json only if checked)",
                            ),
                        );
                        ui.end_row();
                    });

                ui.add_space(6.0);
                ui.label(
                    RichText::new(
                        "Active channels are discovered automatically after login; no manual channel range needed.",
                    )
                    .size(11.5)
                    .color(TEXT_MUTED),
                );

                ui.add_space(10.0);

                if self.add_form.connecting {
                    ui.horizontal(|ui| {
                        ui.spinner();
                        ui.label(
                            RichText::new(
                                "Connecting over TCP/8000 and authenticating with RSA-1024...",
                            )
                            .size(12.5)
                            .color(BADGE_SUB),
                        );
                    });
                    ui.add_space(8.0);
                }

                if let Some(err) = &self.add_form.error {
                    egui::Frame::none()
                        .fill(Color32::from_rgb(65, 22, 26))
                        .stroke(Stroke::new(1.0, COLOR_ERR))
                        .rounding(Rounding::same(5.0))
                        .inner_margin(egui::Margin::same(8.0))
                        .show(ui, |ui| {
                            ui.label(RichText::new(err).size(12.0).color(COLOR_ERR));
                        });
                    ui.add_space(8.0);
                }

                ui.separator();
                ui.add_space(6.0);
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if ui
                        .add_enabled(
                            !busy,
                            egui::Button::new(
                                RichText::new("Connect & Add")
                                    .size(13.0)
                                    .strong()
                                    .color(Color32::WHITE),
                            )
                            .fill(ACCENT_BLUE)
                            .rounding(Rounding::same(5.0))
                            .min_size(Vec2::new(104.0, 28.0)),
                        )
                        .clicked()
                    {
                        submit = true;
                    }

                    if ui
                        .add(
                            egui::Button::new(RichText::new("Cancel").size(13.0))
                                .fill(BG_PANEL)
                                .rounding(Rounding::same(5.0))
                                .min_size(Vec2::new(72.0, 28.0)),
                        )
                        .clicked()
                    {
                        cancel = true;
                    }
                });
            });

        if cancel {
            self.show_add_modal = false;
            self.add_form.connecting = false;
            return;
        }
        if !open && !self.add_form.connecting {
            self.show_add_modal = false;
            return;
        }

        if submit && !self.add_form.connecting {
            let addr = normalize_nvr_addr(&self.add_form.addr);
            if addr.is_empty() {
                self.add_form.error = Some("Please enter an NVR IP or hostname.".into());
            } else if self.add_form.username.trim().is_empty() {
                self.add_form.error = Some("Please enter a username.".into());
            } else {
                let meta = PendingLoginMeta {
                    from_modal: true,
                    name: self.add_form.name.clone(),
                    addr,
                    username: self.add_form.username.trim().to_string(),
                    password: self.add_form.password.clone(),
                    override_range: None,
                    remember_password: self.add_form.remember_password,
                    persist_to_saved: true,
                };
                self.spawn_nvr_login(meta, ctx);
            }
        }
    }

    fn render_video_grid(
        &mut self,
        ctx: &egui::Context,
        now: Instant,
        desired: &[Option<SlotSpec>],
        telemetry: &[SlotTelemetry],
        decode_stats: &[DecodeStats],
    ) {
        let mut clicked_slot: Option<usize> = None;
        let mut double_clicked_slot: Option<usize> = None;
        let mut canvas_rect = Rect::NOTHING;
        let pointer_over_ptz = self
            .ptz
            .last_overlay_rect()
            .zip(ctx.input(|i| i.pointer.hover_pos()))
            .is_some_and(|(r, p)| r.contains(p));

        egui::CentralPanel::default()
            .frame(
                egui::Frame::none()
                    .fill(BG_CANVAS)
                    .inner_margin(egui::Margin::same(6.0)),
            )
            .show(ctx, |ui| {
                let grid_rect = ui.available_rect_before_wrap();
                canvas_rect = grid_rect;
                ui.advance_cursor_after_rect(grid_rect);

                // Mouse wheel pagination when hovering over the central video grid
                // (ignore occluded areas behind modals or the floating PTZ control pad).
                if !self.show_add_modal && !pointer_over_ptz && ui.rect_contains_pointer(grid_rect) {
                    let delta_y = ctx.input(|i| i.raw_scroll_delta.y);
                    if delta_y.abs() > 0.001 {
                        self.state.handle_wheel_scroll(delta_y, now);
                    }
                }

                let rows = self.state.layout.rows();
                let cols = self.state.layout.cols();
                let gap = if rows == 1 { 0.0 } else { 4.0 };
                let cell_w = ((grid_rect.width() - gap * (cols.saturating_sub(1) as f32))
                    / cols as f32)
                    .max(16.0);
                let cell_h = ((grid_rect.height() - gap * (rows.saturating_sub(1) as f32))
                    / rows as f32)
                    .max(16.0);

                for r in 0..rows {
                    for c in 0..cols {
                        let slot_idx = r * cols + c;
                        let min_x = grid_rect.min.x + c as f32 * (cell_w + gap);
                        let min_y = grid_rect.min.y + r as f32 * (cell_h + gap);
                        let tile_rect = Rect::from_min_size(Pos2::new(min_x, min_y), Vec2::new(cell_w, cell_h));

                        let spec_opt = desired.get(slot_idx).and_then(|s| s.as_ref());
                        let active_spec = self.preview.slot_spec(slot_idx);
                        let switching = match (spec_opt, active_spec.as_ref()) {
                            (Some(want), Some(cur)) => want.key != cur.key,
                            (Some(_), None) => self.state.is_reconcile_pending(),
                            _ => false,
                        };

                        // Update GPU texture only when a newer decoded frame arrived for this slot.
                        if spec_opt.is_none() || switching {
                            if spec_opt.is_none() && self.textures[slot_idx].is_some() {
                                self.textures[slot_idx] = None;
                                self.last_seq[slot_idx] = 0;
                                self.last_dims[slot_idx] = (0, 0);
                            }
                        } else {
                            let frame_arc = self.decoder_pool.slot_frame(slot_idx);
                            let mut reset_tex = false;
                            let updated = if let Ok(mut slot) = frame_arc.lock() {
                                if slot.frame_seq == 0 && self.last_seq[slot_idx] != 0 {
                                    reset_tex = true;
                                    None
                                } else {
                                    slot.take_frame_into(
                                        self.last_seq[slot_idx],
                                        &mut self.upload_scratch,
                                    )
                                }
                            } else {
                                None
                            };

                            if reset_tex {
                                self.textures[slot_idx] = None;
                                self.last_seq[slot_idx] = 0;
                                self.last_dims[slot_idx] = (0, 0);
                            } else if let Some((w, h, _pts, seq)) = updated {
                                let image = ColorImage::from_rgba_unmultiplied(
                                    [w as usize, h as usize],
                                    &self.upload_scratch,
                                );
                                if let Some(tex) = &mut self.textures[slot_idx] {
                                    if self.last_dims[slot_idx] == (w, h) {
                                        tex.set(image, TextureOptions::LINEAR);
                                    } else {
                                        *tex = ctx.load_texture(
                                            format!("hik-video-slot-{slot_idx}"),
                                            image,
                                            TextureOptions::LINEAR,
                                        );
                                    }
                                } else {
                                    self.textures[slot_idx] = Some(ctx.load_texture(
                                        format!("hik-video-slot-{slot_idx}"),
                                        image,
                                        TextureOptions::LINEAR,
                                    ));
                                }
                                self.last_seq[slot_idx] = seq;
                                self.last_dims[slot_idx] = (w, h);
                            }
                        }

                        // Tile interaction (ignore clicks that hit the floating PTZ overlay)
                        let tile_id = ui.make_persistent_id(("hik_video_tile", slot_idx));
                        let resp = ui.interact(tile_rect, tile_id, Sense::click());
                        if !pointer_over_ptz {
                            if resp.double_clicked() {
                                double_clicked_slot = Some(slot_idx);
                            } else if resp.clicked() {
                                clicked_slot = Some(slot_idx);
                            }
                        }

                        let painter = ui.painter_at(tile_rect);
                        let rounding = Rounding::same(3.0);
                        painter.rect_filled(tile_rect, rounding, BG_TILE);

                        // Video frame (aspect-ratio-preserving letterbox)
                        let mut has_video = false;
                        if !switching && spec_opt.is_some() {
                            if let Some(tex) = &self.textures[slot_idx] {
                                let (w, h) = self.last_dims[slot_idx];
                                if w > 0 && h > 0 {
                                    let dst = letterbox_rect(tile_rect, w as f32, h as f32);
                                    painter.image(
                                        tex.id(),
                                        dst,
                                        Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0)),
                                        Color32::WHITE,
                                    );
                                    has_video = true;
                                }
                            }
                        }

                        let tel = telemetry.get(slot_idx);
                        let dec = decode_stats.get(slot_idx);

                        // Status center overlay when no live video frame is drawn yet
                        if !has_video {
                            let (title, detail, color) = if let Some(spec) = spec_opt {
                                if switching {
                                    (
                                        format!("Switching · {}", spec.label),
                                        Some("Waiting for page settle...".to_string()),
                                        BADGE_SUB,
                                    )
                                } else if let Some(d) = dec.filter(|d| {
                                    d.frames_decoded == 0 && d.last_decode_error.is_some()
                                }) {
                                    (
                                        "MFT Decode Error".to_string(),
                                        d.last_decode_error.clone(),
                                        COLOR_ERR,
                                    )
                                } else {
                                    match tel.map(|t| &t.state) {
                                        Some(SlotState::Connecting) => (
                                            "Connecting...".to_string(),
                                            Some(spec.label.clone()),
                                            TEXT_MUTED,
                                        ),
                                        Some(SlotState::Buffering) => (
                                            "Buffering · Waiting for keyframe...".to_string(),
                                            Some(spec.label.clone()),
                                            BADGE_SUB,
                                        ),
                                        Some(SlotState::Streaming) => (
                                            "Initializing decoder...".to_string(),
                                            Some(spec.label.clone()),
                                            BADGE_SUB,
                                        ),
                                        Some(SlotState::Reconnecting {
                                            attempt,
                                            next_retry_ms,
                                        }) => (
                                            format!(
                                                "Reconnecting (attempt {attempt}, retry in {:.1}s)",
                                                *next_retry_ms as f32 / 1000.0
                                            ),
                                            tel.and_then(|t| t.last_error.clone()),
                                            COLOR_WARN,
                                        ),
                                        Some(SlotState::Error(err)) => {
                                            ("Stream Error".to_string(), Some(err.clone()), COLOR_ERR)
                                        }
                                        _ => (
                                            "Preparing stream...".to_string(),
                                            Some(spec.label.clone()),
                                            TEXT_MUTED,
                                        ),
                                    }
                                }
                            } else if self.state.nvrs.is_empty() && slot_idx == 0 {
                                (
                                    "No NVR Connected".to_string(),
                                    Some(
                                        "Click \"+ Add NVR\" or \"+ Add Demo NVR (32ch)\" on the left"
                                            .into(),
                                    ),
                                    TEXT_MUTED,
                                )
                            } else {
                                ("Empty Slot".to_string(), None, Color32::from_rgb(78, 90, 110))
                            };

                            let center = tile_rect.center();
                            let font_sz = if cols <= 2 { 15.0 } else { 12.5 };
                            painter.text(
                                if detail.is_some() {
                                    Pos2::new(center.x, center.y - 9.0)
                                } else {
                                    center
                                },
                                Align2::CENTER_CENTER,
                                title,
                                FontId::proportional(font_sz),
                                color,
                            );
                            if let Some(sub) = detail {
                                let short = truncate_chars(&sub, 44);
                                painter.text(
                                    Pos2::new(center.x, center.y + 11.0),
                                    Align2::CENTER_CENTER,
                                    short,
                                    FontId::proportional((font_sz - 2.0).max(10.5)),
                                    TEXT_MUTED,
                                );
                            }
                        }

                        // Translucent HUD overlay (top & bottom bars)
                        let active_audio_slot = self.state.active_audio_slot(desired);
                        if self.state.show_hud {
                            if let Some(spec) = spec_opt {
                                draw_tile_hud(
                                    &painter,
                                    tile_rect,
                                    spec,
                                    tel,
                                    dec,
                                    cols,
                                    active_audio_slot == Some(slot_idx),
                                    self.state.muted,
                                );
                            }
                        }

                        // Tile border highlight
                        let selected = self.state.selected_slot == Some(slot_idx);
                        let border_stroke = if selected {
                            Stroke::new(2.0, ACCENT_BLUE)
                        } else if resp.hovered() && spec_opt.is_some() {
                            Stroke::new(1.5, Color32::from_rgb(96, 165, 250))
                        } else {
                            Stroke::new(1.0, BORDER_SUBTLE)
                        };
                        painter.rect_stroke(tile_rect.shrink(0.5), rounding, border_stroke);
                    }
                }
            });

        if let Some(idx) = double_clicked_slot {
            self.state.toggle_slot_zoom(idx, now);
        } else if let Some(idx) = clicked_slot {
            self.state.selected_slot = Some(idx);
        }

        // Float the PTZ control pad directly in the bottom-right corner of the video
        // area whenever the focused channel is confirmed to support PTZ.
        if !self.show_add_modal && canvas_rect != Rect::NOTHING {
            let ptz_target = self.resolve_active_ptz_target(desired);
            self.ptz
                .render_floating_overlay(ctx, canvas_rect, self.state.show_hud, ptz_target);
        }
    }

    fn render_bottom_status_bar(
        &self,
        ctx: &egui::Context,
        desired: &[Option<SlotSpec>],
        telemetry: &[SlotTelemetry],
        decode_stats: &[DecodeStats],
    ) {
        let cap = self.state.layout.capacity();
        let assigned_count = desired.iter().take(cap).filter(|s| s.is_some()).count();

        let mut streaming_count = 0usize;
        let mut total_fps = 0.0f32;
        let mut total_kbps = 0.0f32;
        let mut hw_count = 0usize;
        let mut sw_count = 0usize;

        for idx in 0..cap {
            if desired.get(idx).and_then(|s| s.as_ref()).is_none() {
                continue;
            }
            if let Some(tel) = telemetry.get(idx) {
                if tel.state == SlotState::Streaming {
                    streaming_count += 1;
                }
                total_kbps += tel.bitrate_kbps;
            }
            if let Some(dec) = decode_stats.get(idx) {
                total_fps += dec.decode_fps;
                match &dec.backend {
                    Some(DecoderBackend::HardwareD3D11(_)) => hw_count += 1,
                    Some(DecoderBackend::Software(_)) => sw_count += 1,
                    None => {}
                }
            }
        }

        let total_mbps = total_kbps / 1000.0;

        egui::TopBottomPanel::bottom("hik_bottom_statusbar")
            .exact_height(28.0)
            .frame(
                egui::Frame::none()
                    .fill(BG_PANEL)
                    .inner_margin(egui::Margin::symmetric(10.0, 4.0))
                    .stroke(Stroke::new(1.0, BORDER_SUBTLE)),
            )
            .show(ctx, |ui| {
                ui.horizontal_centered(|ui| {
                    ui.label(
                        RichText::new(format!(
                            "NVRs: {}  ·  Channels: {}  ·  {} / {} Live",
                            self.state.nvrs.len(),
                            self.state.visible_channel_count(),
                            streaming_count,
                            assigned_count
                        ))
                        .size(12.0)
                        .color(TEXT_PRIMARY),
                    );

                    ui.separator();

                    ui.label(
                        RichText::new(format!(
                            "Decode: {total_fps:.1} fps  ·  Bitrate: {total_mbps:.2} Mbps"
                        ))
                        .size(12.0)
                        .monospace()
                        .color(TEXT_PRIMARY),
                    );

                    ui.separator();

                    ui.label(
                        RichText::new(format!("HW: {hw_count} | SW: {sw_count}"))
                            .size(12.0)
                            .monospace()
                            .color(if hw_count > 0 { BADGE_HW } else { TEXT_MUTED }),
                    );

                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        ui.label(
                            RichText::new(
                                "Scroll: Page · Double-click: Zoom 1x1 · Click: Audio · Keys 1-4 / M: Mute",
                            )
                            .size(11.5)
                            .color(TEXT_MUTED),
                        );
                    });
                });
            });
    }
}

impl eframe::App for HikPlayerApp {
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        let now = Instant::now();

        self.drain_bg_events(now);
        self.ptz.drain_events();
        self.handle_global_shortcuts(ctx, now);

        // Execute debounced or immediate reconcile once due (Live mode only).
        if self.mode == ViewMode::Live && self.state.should_reconcile(now) {
            self.commit_reconcile();
        }

        self.render_top_toolbar(ctx, now);

        match self.mode {
            ViewMode::Live => {
                let desired = self.state.desired_slots();
                self.sync_audio_target(&desired);
                let telemetry = self.preview.all_telemetry();
                let decode_stats = self.decoder_pool.all_stats();

                self.render_bottom_status_bar(ctx, &desired, &telemetry, &decode_stats);
                self.render_sidebar(ctx, now, &desired, &telemetry);
                self.render_video_grid(ctx, now, &desired, &telemetry, &decode_stats);
            }
            ViewMode::Playback => {
                // Auto-select a default channel if an NVR just finished connecting in Playback mode.
                if self.playback.target().is_none() {
                    if let Some(t) = self.resolve_default_playback_target() {
                        self.playback.select_channel(t, ctx);
                    }
                }
                let dec_cfg = self.current_decoder_config();
                self.playback.render(
                    ctx,
                    &self.state.nvrs,
                    self.sidebar_open,
                    self.state.show_hud,
                    dec_cfg,
                );
                self.audio_player.sync_slot(self.playback.audio_target());
            }
        }

        self.render_add_nvr_modal(ctx);

        // Never drop/mutate textures after `render_video_grid` has already submitted
        // their `TextureId`s for this frame: schedule an immediate repaint so
        // `commit_reconcile()` runs cleanly at the start of the next frame.
        let after = Instant::now();
        if self.mode == ViewMode::Live && self.state.should_reconcile(after) {
            ctx.request_repaint();
        } else if let Some(rem) = self.state.time_until_reconcile(after) {
            if self.mode == ViewMode::Live {
                ctx.request_repaint_after(rem.max(Duration::from_millis(5)));
            } else {
                ctx.request_repaint_after(Duration::from_millis(200));
            }
        } else {
            // Keep telemetry/spinners smoothly refreshed even while idle.
            ctx.request_repaint_after(Duration::from_millis(250));
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn draw_tile_hud(
    painter: &egui::Painter,
    tile_rect: Rect,
    spec: &SlotSpec,
    tel: Option<&SlotTelemetry>,
    dec: Option<&DecodeStats>,
    cols: usize,
    is_audio_slot: bool,
    audio_muted: bool,
) {
    let compact = cols >= 4;
    let bar_h: f32 = if compact { 20.0 } else { 24.0 };
    let font_sz: f32 = if compact { 10.5 } else { 12.0 };
    let badge_font = FontId::monospace((font_sz - 1.0).max(9.5));

    // Top translucent bar
    let top_rect = Rect::from_min_max(
        tile_rect.min,
        Pos2::new(tile_rect.max.x, (tile_rect.min.y + bar_h).min(tile_rect.max.y)),
    );
    painter.rect_filled(top_rect, Rounding::ZERO, Color32::from_black_alpha(150));

    let pad_x = 6.0;
    let cy_top = top_rect.center().y;

    // Channel title on left
    let title_galley = painter.layout_no_wrap(
        truncate_chars(&spec.label, if compact { 18 } else { 32 }),
        FontId::proportional(font_sz),
        Color32::WHITE,
    );
    let title_w = title_galley.size().x;
    painter.galley(
        Pos2::new(top_rect.min.x + pad_x, cy_top - title_galley.size().y * 0.5),
        title_galley,
        Color32::WHITE,
    );

    // SUB / MAIN pill next to channel title
    let (stream_tag, stream_col) = match spec.key.stream_type {
        StreamType::Main => ("MAIN", BADGE_MAIN),
        StreamType::Sub => ("SUB", BADGE_SUB),
        StreamType::Third => ("3RD", BADGE_DEMO),
    };
    let mut left_cursor = top_rect.min.x + pad_x + title_w + 6.0;
    let pill_galley = painter.layout_no_wrap(
        stream_tag.to_string(),
        badge_font.clone(),
        Color32::from_rgb(10, 14, 20),
    );
    let pill_w = pill_galley.size().x + 8.0;
    let pill_h = (bar_h - 6.0).max(12.0);
    if left_cursor + pill_w < top_rect.max.x - 40.0 {
        let pill_rect = Rect::from_center_size(
            Pos2::new(left_cursor + pill_w * 0.5, cy_top),
            Vec2::new(pill_w, pill_h),
        );
        painter.rect_filled(pill_rect, Rounding::same(3.0), stream_col);
        painter.galley(
            Pos2::new(
                pill_rect.center().x - pill_galley.size().x * 0.5,
                pill_rect.center().y - pill_galley.size().y * 0.5,
            ),
            pill_galley,
            Color32::from_rgb(10, 14, 20),
        );
        left_cursor += pill_w + 4.0;
    }

    // Active audio indicator pill on the focused audio slot
    if is_audio_slot {
        let audio_codec = tel.and_then(|t| t.audio_codec);
        let (aud_tag, aud_bg, aud_fg) = if audio_muted {
            ("MUTED".to_string(), Color32::from_rgb(75, 85, 100), TEXT_PRIMARY)
        } else if let Some(codec) = audio_codec {
            let tag = if compact {
                "AUD".to_string()
            } else {
                format!("AUD {}", codec.label())
            };
            (tag, BADGE_HW, Color32::from_rgb(10, 14, 20))
        } else {
            ("AUD".to_string(), Color32::from_rgb(56, 70, 92), TEXT_PRIMARY)
        };
        let aud_galley = painter.layout_no_wrap(aud_tag, badge_font.clone(), aud_fg);
        let aud_w = aud_galley.size().x + 8.0;
        if left_cursor + aud_w < top_rect.max.x - 40.0 {
            let aud_rect = Rect::from_center_size(
                Pos2::new(left_cursor + aud_w * 0.5, cy_top),
                Vec2::new(aud_w, pill_h),
            );
            painter.rect_filled(aud_rect, Rounding::same(3.0), aud_bg);
            painter.galley(
                Pos2::new(
                    aud_rect.center().x - aud_galley.size().x * 0.5,
                    aud_rect.center().y - aud_galley.size().y * 0.5,
                ),
                aud_galley,
                aud_fg,
            );
            left_cursor += aud_w + 4.0;
        }
    }

    // Top-right: HW/SW badge + codec/resolution
    let mut right_cursor = top_rect.max.x - pad_x;
    if let Some(badge) = dec.and_then(|d| d.backend_badge()) {
        let bg = if badge == "HW" { BADGE_HW } else { BADGE_SW };
        let g = painter.layout_no_wrap(
            badge.to_string(),
            badge_font.clone(),
            Color32::from_rgb(10, 14, 20),
        );
        let bw = g.size().x + 8.0;
        let br = Rect::from_center_size(
            Pos2::new(right_cursor - bw * 0.5, cy_top),
            Vec2::new(bw, pill_h),
        );
        painter.rect_filled(br, Rounding::same(3.0), bg);
        painter.galley(
            Pos2::new(
                br.center().x - g.size().x * 0.5,
                br.center().y - g.size().y * 0.5,
            ),
            g,
            Color32::from_rgb(10, 14, 20),
        );
        right_cursor -= bw + 6.0;
    }

    let codec_opt = dec
        .and_then(|d| d.codec)
        .or_else(|| tel.and_then(|t| t.codec));
    let dims = dec
        .filter(|d| d.width > 0 && d.height > 0)
        .map(|d| (d.width, d.height));

    let meta_text = match (codec_opt, dims) {
        (Some(c), Some((w, h))) => format!("{c} {w}×{h}"),
        (Some(c), None) => format!("{c}"),
        (None, Some((w, h))) => format!("{w}×{h}"),
        (None, None) => String::new(),
    };
    if !meta_text.is_empty() && right_cursor > left_cursor + 12.0 {
        painter.text(
            Pos2::new(right_cursor, cy_top),
            Align2::RIGHT_CENTER,
            meta_text,
            FontId::monospace((font_sz - 0.5).max(9.5)),
            Color32::from_rgb(210, 220, 234),
        );
    }

    // Bottom translucent bar
    let bot_h = if compact { 18.0 } else { 21.0 };
    let bot_rect = Rect::from_min_max(
        Pos2::new(tile_rect.min.x, (tile_rect.max.y - bot_h).max(top_rect.max.y)),
        tile_rect.max,
    );
    painter.rect_filled(bot_rect, Rounding::ZERO, Color32::from_black_alpha(140));
    let cy_bot = bot_rect.center().y;

    let fps = dec
        .map(|d| d.decode_fps)
        .filter(|&f| f > 0.0)
        .or_else(|| tel.map(|t| t.input_fps))
        .unwrap_or(0.0);
    let kbps = tel.map(|t| t.bitrate_kbps).unwrap_or(0.0);
    let bitrate_str = if kbps >= 1000.0 {
        format!("{:.2} Mbps", kbps / 1000.0)
    } else {
        format!("{kbps:.0} kbps")
    };

    painter.text(
        Pos2::new(bot_rect.min.x + pad_x, cy_bot),
        Align2::LEFT_CENTER,
        format!("{fps:.1} fps · {bitrate_str}"),
        FontId::monospace((font_sz - 0.5).max(9.5)),
        Color32::from_rgb(220, 228, 240),
    );

    let dropped = tel.map(|t| t.dropped_aus).unwrap_or(0);
    let dec_errs = dec.map(|d| d.decode_errors).unwrap_or(0);
    if dropped > 0 {
        painter.text(
            Pos2::new(bot_rect.max.x - pad_x, cy_bot),
            Align2::RIGHT_CENTER,
            format!("Drop {dropped}"),
            FontId::monospace((font_sz - 0.5).max(9.5)),
            COLOR_WARN,
        );
    } else if dec_errs > 0 {
        painter.text(
            Pos2::new(bot_rect.max.x - pad_x, cy_bot),
            Align2::RIGHT_CENTER,
            format!("Err {dec_errs}"),
            FontId::monospace((font_sz - 0.5).max(9.5)),
            COLOR_ERR,
        );
    }
}

fn letterbox_rect(bounds: Rect, src_w: f32, src_h: f32) -> Rect {
    if src_w <= 0.0 || src_h <= 0.0 || bounds.width() <= 0.0 || bounds.height() <= 0.0 {
        return bounds;
    }
    let scale = (bounds.width() / src_w).min(bounds.height() / src_h);
    let w = src_w * scale;
    let h = src_h * scale;
    Rect::from_center_size(bounds.center(), Vec2::new(w, h))
}

fn truncate_chars(s: &str, max_chars: usize) -> String {
    let count = s.chars().count();
    if count <= max_chars {
        s.to_string()
    } else {
        let mut out: String = s.chars().take(max_chars.saturating_sub(1)).collect();
        out.push('…');
        out
    }
}

fn policy_label(policy: StreamPolicy) -> &'static str {
    match policy {
        StreamPolicy::SubOnly => "Sub Only",
        StreamPolicy::AutoByLayout => "Auto (1x1 Main)",
        StreamPolicy::MainOnly => "Main Only",
    }
}

fn apply_monitoring_theme(ctx: &egui::Context) {
    let mut visuals = egui::Visuals::dark();
    visuals.panel_fill = BG_PANEL;
    visuals.window_fill = BG_CARD;
    visuals.extreme_bg_color = BG_CANVAS;
    visuals.faint_bg_color = BG_CARD;
    visuals.selection.bg_fill = ACCENT_BLUE;
    visuals.selection.stroke = Stroke::new(1.0, Color32::WHITE);
    visuals.widgets.noninteractive.bg_fill = BG_PANEL;
    visuals.widgets.noninteractive.bg_stroke = Stroke::new(1.0, BORDER_SUBTLE);
    visuals.widgets.noninteractive.fg_stroke = Stroke::new(1.0, TEXT_PRIMARY);
    visuals.widgets.inactive.bg_fill = BG_CARD;
    visuals.widgets.inactive.bg_stroke = Stroke::new(1.0, BORDER_SUBTLE);
    visuals.widgets.inactive.fg_stroke = Stroke::new(1.0, TEXT_PRIMARY);
    visuals.widgets.hovered.bg_fill = Color32::from_rgb(38, 48, 66);
    visuals.widgets.hovered.bg_stroke = Stroke::new(1.0, ACCENT_BLUE);
    visuals.widgets.active.bg_fill = ACCENT_BLUE_DIM;
    visuals.widgets.active.bg_stroke = Stroke::new(1.0, ACCENT_BLUE);
    visuals.window_rounding = Rounding::same(8.0);
    ctx.set_visuals(visuals);
}
