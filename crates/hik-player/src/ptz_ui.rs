//! Floating bottom-right PTZ control overlay for Live view.
//!
//! Automatically probes each channel's PTZ capability in a dedicated background
//! thread (`hik-ptz-probe`) after connecting, and renders a sleek translucent
//! control pad anchored to the bottom-right corner of the video canvas whenever
//! the currently selected channel supports PTZ.
//!
//! All PTZ start/stop and preset commands run strictly in FIFO order on a
//! separate background thread (`hik-ptz-ctrl`) so capability probing never
//! delays a stop command and releasing the mouse anywhere guarantees an
//! immediate stop.

use std::collections::HashMap;
use std::sync::mpsc::{self, Receiver, Sender};
use std::thread;

use egui::{
    Align2, Color32, FontId, Pos2, Rect, RichText, Rounding, Sense, Stroke, Vec2,
};
use hik_rs::{
    ChannelInfo, NvrSession, PtzCapability, PtzCommand, PtzPresetAction, PTZ_SPEED_MAX,
    PTZ_SPEED_MIN,
};

use crate::decoder_pool::RepaintCallback;

/// Stream-type-independent channel identifier for PTZ capability & control.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct PtzChannelKey {
    pub nvr_id: String,
    pub channel: u32,
}

impl PtzChannelKey {
    pub fn new(nvr_id: impl Into<String>, channel: u32) -> Self {
        Self {
            nvr_id: nvr_id.into(),
            channel,
        }
    }
}

// Palette matching app.rs
const BG_OVERLAY: Color32 = Color32::from_rgba_premultiplied(14, 19, 28, 224);
const BG_BTN: Color32 = Color32::from_rgb(28, 36, 50);
const BG_BTN_HOVER: Color32 = Color32::from_rgb(42, 54, 76);
const BORDER_OVERLAY: Color32 = Color32::from_rgb(56, 76, 108);
const BORDER_BTN: Color32 = Color32::from_rgb(52, 66, 88);
const ACCENT_BLUE: Color32 = Color32::from_rgb(59, 130, 246);
const ACCENT_BLUE_DIM: Color32 = Color32::from_rgb(37, 99, 235);
const TEXT_PRIMARY: Color32 = Color32::from_rgb(236, 241, 248);
const TEXT_MUTED: Color32 = Color32::from_rgb(148, 163, 184);
const COLOR_OK: Color32 = Color32::from_rgb(34, 197, 94);
const COLOR_ERR: Color32 = Color32::from_rgb(239, 68, 68);
const COLOR_STOP: Color32 = Color32::from_rgb(185, 56, 62);

/// Active live channel targeted by the floating PTZ control overlay.
#[derive(Clone)]
pub struct PtzTarget {
    pub key: PtzChannelKey,
    pub display_index: u32,
    pub session: NvrSession,
}

#[derive(Debug, Clone)]
enum PtzCapState {
    Probing,
    Ready(PtzCapability),
}

enum ProbeJob {
    Probe {
        key: PtzChannelKey,
        session: NvrSession,
    },
}

enum CtrlJob {
    Move {
        key: PtzChannelKey,
        session: NvrSession,
        cmd: PtzCommand,
        stop: bool,
        speed: Option<u8>,
    },
    Preset {
        key: PtzChannelKey,
        session: NvrSession,
        action: PtzPresetAction,
        preset_index: u32,
    },
}

enum PtzEvent {
    CapabilityReady {
        key: PtzChannelKey,
        cap: PtzCapability,
    },
    CommandDone {
        key: PtzChannelKey,
        desc: String,
        result: Result<(), String>,
    },
}

struct ActiveMove {
    key: PtzChannelKey,
    session: NvrSession,
    cmd: PtzCommand,
    speed: Option<u8>,
}

/// Manages asynchronous PTZ capability probing, FIFO command execution, and the
/// floating bottom-right PTZ control overlay.
pub struct PtzController {
    caps: HashMap<PtzChannelKey, PtzCapState>,
    probe_tx: Sender<ProbeJob>,
    ctrl_tx: Sender<CtrlJob>,
    ev_rx: Receiver<PtzEvent>,

    speed: u8,
    preset_num: u32,
    collapsed: bool,
    active_move: Option<ActiveMove>,
    status: Option<(PtzChannelKey, String, bool)>,
    last_overlay_rect: Option<Rect>,
}

impl Drop for PtzController {
    fn drop(&mut self) {
        self.stop_active_move();
    }
}

impl PtzController {
    pub fn new(repaint_cb: RepaintCallback) -> Self {
        let (probe_tx, probe_rx) = mpsc::channel::<ProbeJob>();
        let (ctrl_tx, ctrl_rx) = mpsc::channel::<CtrlJob>();
        let (ev_tx, ev_rx) = mpsc::channel::<PtzEvent>();

        // Dedicated background thread for capability probing
        let ev_tx_probe = ev_tx.clone();
        let repaint_probe = repaint_cb.clone();
        thread::Builder::new()
            .name("hik-ptz-probe".into())
            .spawn(move || {
                while let Ok(job) = probe_rx.recv() {
                    match job {
                        ProbeJob::Probe { key, session } => {
                            let cap = session.ptz_capability(key.channel).unwrap_or_default();
                            let _ = ev_tx_probe.send(PtzEvent::CapabilityReady { key, cap });
                            repaint_probe();
                        }
                    }
                }
            })
            .expect("failed to spawn hik-ptz-probe thread");

        // Dedicated FIFO thread for PTZ start/stop & preset commands (never blocked by probing)
        thread::Builder::new()
            .name("hik-ptz-ctrl".into())
            .spawn(move || {
                while let Ok(job) = ctrl_rx.recv() {
                    match job {
                        CtrlJob::Move {
                            key,
                            session,
                            cmd,
                            stop,
                            speed,
                        } => {
                            let res = session
                                .ptz_control(key.channel, cmd, stop, speed)
                                .map_err(|e| e.to_string());
                            let desc = if stop {
                                format!("Stopped {}", cmd.label())
                            } else if let Some(s) = speed {
                                format!("{} (spd {s})", cmd.label())
                            } else {
                                cmd.label().to_string()
                            };
                            let _ = ev_tx.send(PtzEvent::CommandDone {
                                key,
                                desc,
                                result: res,
                            });
                            repaint_cb();
                        }
                        CtrlJob::Preset {
                            key,
                            session,
                            action,
                            preset_index,
                        } => {
                            let res = session
                                .ptz_preset(key.channel, action, preset_index)
                                .map_err(|e| e.to_string());
                            let desc = format!("{} #{preset_index}", action.label());
                            let _ = ev_tx.send(PtzEvent::CommandDone {
                                key,
                                desc,
                                result: res,
                            });
                            repaint_cb();
                        }
                    }
                }
            })
            .expect("failed to spawn hik-ptz-ctrl thread");

        Self {
            caps: HashMap::new(),
            probe_tx,
            ctrl_tx,
            ev_rx,
            speed: 4,
            preset_num: 1,
            collapsed: false,
            active_move: None,
            status: None,
            last_overlay_rect: None,
        }
    }

    /// Process completed capability probes and command results.
    pub fn drain_events(&mut self) {
        while let Ok(ev) = self.ev_rx.try_recv() {
            match ev {
                PtzEvent::CapabilityReady { key, cap } => {
                    self.caps.insert(key, PtzCapState::Ready(cap));
                }
                PtzEvent::CommandDone { key, desc, result } => match result {
                    Ok(()) => {
                        self.status = Some((key, desc, false));
                    }
                    Err(err) => {
                        self.status = Some((key, format!("{desc} failed: {err}"), true));
                    }
                },
            }
        }
    }

    /// Queue a background capability probe for `key` if not already cached or in flight.
    pub fn ensure_probed(&mut self, key: PtzChannelKey, session: &NvrSession) {
        if self.caps.contains_key(&key) {
            return;
        }
        self.caps.insert(key.clone(), PtzCapState::Probing);
        let _ = self.probe_tx.send(ProbeJob::Probe {
            key,
            session: session.clone(),
        });
    }

    /// Probe PTZ capability for all usable channels of a newly connected or refreshed NVR.
    pub fn probe_nvr_channels(
        &mut self,
        nvr_id: &str,
        session: &NvrSession,
        channels: &[ChannelInfo],
    ) {
        for ch in channels {
            if !ch.online && channels.iter().any(|c| c.online) {
                continue;
            }
            let key = PtzChannelKey::new(nvr_id, ch.channel);
            self.ensure_probed(key, session);
        }
    }

    /// Remove cached capabilities for `nvr_id` and stop any active move on it.
    pub fn clear_nvr(&mut self, nvr_id: &str) {
        if self
            .active_move
            .as_ref()
            .is_some_and(|m| m.key.nvr_id == nvr_id)
        {
            self.stop_active_move();
        }
        self.caps.retain(|k, _| k.nvr_id != nvr_id);
        if self.status.as_ref().is_some_and(|(k, _, _)| k.nvr_id == nvr_id) {
            self.status = None;
        }
    }

    /// Returns `true` if `key` has been confirmed to support PTZ.
    pub fn is_supported(&self, key: &PtzChannelKey) -> bool {
        matches!(self.caps.get(key), Some(PtzCapState::Ready(c)) if c.supported)
    }

    /// Bounding rectangle occupied by the floating overlay on the last frame (if visible).
    pub fn last_overlay_rect(&self) -> Option<Rect> {
        self.last_overlay_rect
    }

    /// Immediately send a stop command if any PTZ movement is currently held active.
    pub fn stop_active_move(&mut self) {
        if let Some(m) = self.active_move.take() {
            let _ = self.ctrl_tx.send(CtrlJob::Move {
                key: m.key,
                session: m.session,
                cmd: m.cmd,
                stop: true,
                speed: m.speed,
            });
        }
    }

    fn start_move(&mut self, target: &PtzTarget, cmd: PtzCommand, speed_supported: bool) {
        if let Some(cur) = &self.active_move {
            if cur.key == target.key && cur.cmd == cmd {
                return;
            }
        }
        self.stop_active_move();
        let speed = if speed_supported {
            Some(self.speed.clamp(PTZ_SPEED_MIN, PTZ_SPEED_MAX))
        } else {
            None
        };
        self.active_move = Some(ActiveMove {
            key: target.key.clone(),
            session: target.session.clone(),
            cmd,
            speed,
        });
        let _ = self.ctrl_tx.send(CtrlJob::Move {
            key: target.key.clone(),
            session: target.session.clone(),
            cmd,
            stop: false,
            speed,
        });
    }

    fn send_preset(&mut self, target: &PtzTarget, action: PtzPresetAction) {
        let idx = self.preset_num.max(1);
        let _ = self.ctrl_tx.send(CtrlJob::Preset {
            key: target.key.clone(),
            session: target.session.clone(),
            action,
            preset_index: idx,
        });
    }

    /// Render the floating PTZ control pad anchored to the bottom-right corner of
    /// `canvas_rect` when `target` is confirmed to support PTZ.
    pub fn render_floating_overlay(
        &mut self,
        ctx: &egui::Context,
        canvas_rect: Rect,
        show_hud: bool,
        target: Option<PtzTarget>,
    ) -> Option<Rect> {
        self.drain_events();

        let Some(target) = target else {
            self.stop_active_move();
            self.last_overlay_rect = None;
            return None;
        };

        // Ensure the currently focused channel is probed immediately.
        self.ensure_probed(target.key.clone(), &target.session);

        // If user switched to a different channel while holding a PTZ key, stop the old one!
        if self
            .active_move
            .as_ref()
            .is_some_and(|m| m.key != target.key)
        {
            self.stop_active_move();
        }

        // Safety release: if primary pointer button is no longer held down anywhere, stop movement!
        let pointer_down = ctx.input(|i| i.pointer.primary_down());
        if !pointer_down && self.active_move.is_some() {
            self.stop_active_move();
        }

        let cap = match self.caps.get(&target.key) {
            Some(PtzCapState::Ready(c)) if c.supported => c.clone(),
            _ => {
                self.last_overlay_rect = None;
                return None;
            }
        };

        if canvas_rect.width() < 120.0 || canvas_rect.height() < 100.0 {
            self.last_overlay_rect = None;
            return None;
        }

        // Clear bottom tile HUD bar when HUD is visible
        let bottom_inset = if show_hud { 28.0 } else { 12.0 };
        let anchor = Pos2::new(
            (canvas_rect.max.x - 12.0).max(canvas_rect.min.x + 12.0),
            (canvas_rect.max.y - bottom_inset).max(canvas_rect.min.y + 40.0),
        );

        let mut want_start: Option<PtzCommand> = None;
        let mut want_stop_all = false;
        let mut want_preset: Option<PtzPresetAction> = None;
        let mut any_hold_button_down = false;

        let area_resp = egui::Area::new(egui::Id::new("hik_ptz_floating_pad"))
            .order(egui::Order::Foreground)
            .interactable(true)
            .pivot(Align2::RIGHT_BOTTOM)
            .fixed_pos(anchor)
            .show(ctx, |ui| {
                egui::Frame::none()
                    .fill(BG_OVERLAY)
                    .stroke(Stroke::new(1.0, BORDER_OVERLAY))
                    .rounding(Rounding::same(10.0))
                    .inner_margin(egui::Margin::symmetric(10.0, 8.0))
                    .show(ui, |ui| {
                        if self.collapsed {
                            ui.horizontal(|ui| {
                                ui.spacing_mut().item_spacing.x = 6.0;
                                if ui
                                    .add(
                                        egui::Button::new(
                                            RichText::new(format!(
                                                "PTZ · CH{:02}",
                                                target.display_index
                                            ))
                                            .size(12.0)
                                            .strong()
                                            .color(Color32::WHITE),
                                        )
                                        .fill(ACCENT_BLUE_DIM)
                                        .rounding(Rounding::same(6.0)),
                                    )
                                    .on_hover_text("Expand PTZ control pad")
                                    .clicked()
                                {
                                    self.collapsed = false;
                                }
                            });
                            return;
                        }

                        let pad_w = 212.0f32;
                        ui.set_min_width(pad_w);
                        ui.set_max_width(pad_w);

                        // Header bar: channel title + collapse button
                        ui.horizontal(|ui| {
                            ui.label(
                                RichText::new("●")
                                    .size(10.0)
                                    .color(if self.active_move.is_some() {
                                        ACCENT_BLUE
                                    } else {
                                        COLOR_OK
                                    }),
                            );
                            ui.label(
                                RichText::new(format!("PTZ · CH{:02}", target.display_index))
                                    .size(12.5)
                                    .strong()
                                    .color(TEXT_PRIMARY),
                            );
                            ui.with_layout(
                                egui::Layout::right_to_left(egui::Align::Center),
                                |ui| {
                                    if ui
                                        .add_sized(
                                            Vec2::new(22.0, 20.0),
                                            egui::Button::new(
                                                RichText::new("-").size(13.0).color(TEXT_MUTED),
                                            )
                                            .fill(BG_BTN)
                                            .rounding(Rounding::same(4.0)),
                                        )
                                        .on_hover_text("Collapse PTZ pad")
                                        .clicked()
                                    {
                                        self.collapsed = true;
                                    }
                                },
                            );
                        });

                        ui.add_space(6.0);

                        // 1. 3x3 Directional Pad (Pan / Tilt)
                        if cap.pan_tilt {
                            let btn_size = Vec2::new(64.0, 32.0);
                            let gap = 5.0f32;
                            type DpadCell = Option<(PtzCommand, (f32, f32))>;
                            let dirs: [[DpadCell; 3]; 3] = [
                                [
                                    Some((PtzCommand::UpLeft, (-0.707, -0.707))),
                                    Some((PtzCommand::TiltUp, (0.0, -1.0))),
                                    Some((PtzCommand::UpRight, (0.707, -0.707))),
                                ],
                                [
                                    Some((PtzCommand::PanLeft, (-1.0, 0.0))),
                                    None, // Center Stop button
                                    Some((PtzCommand::PanRight, (1.0, 0.0))),
                                ],
                                [
                                    Some((PtzCommand::DownLeft, (-0.707, 0.707))),
                                    Some((PtzCommand::TiltDown, (0.0, 1.0))),
                                    Some((PtzCommand::DownRight, (0.707, 0.707))),
                                ],
                            ];

                            egui::Grid::new("hik_ptz_dpad_grid")
                                .min_col_width(btn_size.x)
                                .max_col_width(btn_size.x)
                                .spacing([gap, gap])
                                .show(ui, |ui| {
                                    for row in &dirs {
                                        for cell in row {
                                            match cell {
                                                Some((cmd, vec_dir)) => {
                                                    let is_active = self
                                                        .active_move
                                                        .as_ref()
                                                        .is_some_and(|m| m.cmd == *cmd);
                                                    let resp = draw_arrow_button(
                                                        ui,
                                                        btn_size,
                                                        *vec_dir,
                                                        is_active,
                                                        cmd.label(),
                                                    );
                                                    if resp.is_pointer_button_down_on() {
                                                        any_hold_button_down = true;
                                                        want_start = Some(*cmd);
                                                    }
                                                }
                                                None => {
                                                    let resp = draw_stop_button(ui, btn_size);
                                                    if resp.clicked() {
                                                        want_stop_all = true;
                                                    }
                                                }
                                            }
                                        }
                                        ui.end_row();
                                    }
                                });
                            ui.add_space(6.0);
                        }

                        // 2. Lens controls: Zoom, Focus, Iris (hold to adjust)
                        if cap.zoom || cap.pan_tilt {
                            ui.horizontal(|ui| {
                                ui.spacing_mut().item_spacing.x = 6.0;
                                let half_w = ((pad_w - 6.0) * 0.5).floor();
                                for (lbl, cmd) in [
                                    ("Zoom -", PtzCommand::ZoomOut),
                                    ("Zoom +", PtzCommand::ZoomIn),
                                ] {
                                    let active = self
                                        .active_move
                                        .as_ref()
                                        .is_some_and(|m| m.cmd == cmd);
                                    let resp = hold_text_button(
                                        ui,
                                        Vec2::new(half_w, 26.0),
                                        lbl,
                                        active,
                                        cmd.label(),
                                    );
                                    if resp.is_pointer_button_down_on() {
                                        any_hold_button_down = true;
                                        want_start = Some(cmd);
                                    }
                                }
                            });
                            ui.add_space(4.0);
                        }

                        if cap.focus || cap.iris {
                            ui.horizontal(|ui| {
                                ui.spacing_mut().item_spacing.x = 4.0;
                                let mut btns: Vec<(&str, PtzCommand)> = Vec::new();
                                if cap.focus {
                                    btns.push(("Foc-", PtzCommand::FocusFar));
                                    btns.push(("Foc+", PtzCommand::FocusNear));
                                }
                                if cap.iris {
                                    btns.push(("Iris-", PtzCommand::IrisClose));
                                    btns.push(("Iris+", PtzCommand::IrisOpen));
                                }
                                let n = btns.len().max(1) as f32;
                                let bw = ((pad_w - 4.0 * (n - 1.0)) / n).floor();
                                for (lbl, cmd) in btns {
                                    let active = self
                                        .active_move
                                        .as_ref()
                                        .is_some_and(|m| m.cmd == cmd);
                                    let resp = hold_text_button(
                                        ui,
                                        Vec2::new(bw, 24.0),
                                        lbl,
                                        active,
                                        cmd.label(),
                                    );
                                    if resp.is_pointer_button_down_on() {
                                        any_hold_button_down = true;
                                        want_start = Some(cmd);
                                    }
                                }
                            });
                            ui.add_space(6.0);
                        }

                        // 3. Speed selector (1..=7)
                        if cap.speed_supported {
                            ui.horizontal(|ui| {
                                ui.spacing_mut().item_spacing.x = 6.0;
                                ui.label(RichText::new("Speed").size(11.5).color(TEXT_MUTED));
                                ui.spacing_mut().slider_width = 116.0;
                                ui.add(
                                    egui::Slider::new(
                                        &mut self.speed,
                                        PTZ_SPEED_MIN..=PTZ_SPEED_MAX,
                                    )
                                    .step_by(1.0)
                                    .show_value(false),
                                );
                                ui.label(
                                    RichText::new(format!("{}", self.speed))
                                        .size(12.0)
                                        .strong()
                                        .monospace()
                                        .color(TEXT_PRIMARY),
                                );
                            });
                            ui.add_space(5.0);
                        }

                        // 4. Preset controls (Go / Set / Del)
                        if cap.presets || cap.max_presets > 0 {
                            let max_p = cap.max_presets.max(255);
                            if self.preset_num > max_p {
                                self.preset_num = max_p;
                            }
                            ui.horizontal(|ui| {
                                ui.spacing_mut().item_spacing.x = 4.0;
                                ui.label(RichText::new("Preset").size(11.5).color(TEXT_MUTED));
                                ui.add_sized(
                                    Vec2::new(42.0, 22.0),
                                    egui::DragValue::new(&mut self.preset_num)
                                        .range(1..=max_p)
                                        .speed(0.2),
                                );
                                if ui
                                    .add_sized(
                                        Vec2::new(36.0, 22.0),
                                        egui::Button::new(
                                            RichText::new("Go")
                                                .size(11.0)
                                                .strong()
                                                .color(Color32::WHITE),
                                        )
                                        .fill(ACCENT_BLUE_DIM)
                                        .rounding(Rounding::same(4.0)),
                                    )
                                    .on_hover_text("Move camera to this preset")
                                    .clicked()
                                {
                                    want_preset = Some(PtzPresetAction::Goto);
                                }
                                if ui
                                    .add_sized(
                                        Vec2::new(36.0, 22.0),
                                        egui::Button::new(
                                            RichText::new("Set").size(11.0).color(TEXT_PRIMARY),
                                        )
                                        .fill(BG_BTN)
                                        .rounding(Rounding::same(4.0)),
                                    )
                                    .on_hover_text("Save current position to this preset")
                                    .clicked()
                                {
                                    want_preset = Some(PtzPresetAction::Set);
                                }
                                if ui
                                    .add_sized(
                                        Vec2::new(34.0, 22.0),
                                        egui::Button::new(
                                            RichText::new("Del").size(11.0).color(TEXT_MUTED),
                                        )
                                        .fill(BG_BTN)
                                        .rounding(Rounding::same(4.0)),
                                    )
                                    .on_hover_text("Clear this preset")
                                    .clicked()
                                {
                                    want_preset = Some(PtzPresetAction::Clear);
                                }
                            });
                            ui.add_space(4.0);
                        }

                        // 5. Compact 1-line status footer
                        let (st_text, st_color) = if let Some(m) = &self.active_move {
                            let spd_s = m
                                .speed
                                .map(|s| format!(" (spd {s})"))
                                .unwrap_or_default();
                            (format!("Moving: {}{spd_s}", m.cmd.label()), ACCENT_BLUE)
                        } else if let Some((k, msg, is_err)) = &self.status {
                            if *k == target.key {
                                (
                                    msg.clone(),
                                    if *is_err { COLOR_ERR } else { TEXT_MUTED },
                                )
                            } else {
                                ("Hold button to move, release to stop".into(), TEXT_MUTED)
                            }
                        } else {
                            ("Hold button to move, release to stop".into(), TEXT_MUTED)
                        };
                        ui.add(
                            egui::Label::new(
                                RichText::new(&st_text).size(10.5).color(st_color),
                            )
                            .truncate(),
                        )
                        .on_hover_text(&st_text);
                    });
            });

        // Apply PTZ state transitions after UI closure
        if want_stop_all {
            if self.active_move.is_some() {
                self.stop_active_move();
            } else {
                // Explicit stop sends TiltUp stop as a safe universal halt if idle
                let speed = if cap.speed_supported {
                    Some(self.speed.clamp(PTZ_SPEED_MIN, PTZ_SPEED_MAX))
                } else {
                    None
                };
                let _ = self.ctrl_tx.send(CtrlJob::Move {
                    key: target.key.clone(),
                    session: target.session.clone(),
                    cmd: PtzCommand::PanAuto,
                    stop: true,
                    speed,
                });
            }
        } else if let Some(cmd) = want_start {
            self.start_move(&target, cmd, cap.speed_supported);
        } else if !any_hold_button_down && self.active_move.is_some() {
            self.stop_active_move();
        }

        if let Some(action) = want_preset {
            self.send_preset(&target, action);
        }

        let rect = area_resp.response.rect;
        self.last_overlay_rect = Some(rect);
        Some(rect)
    }
}

/// Custom vector-painted directional arrow button (avoids font-glyph gaps and
/// responds immediately on mouse down via `Sense::click_and_drag`).
fn draw_arrow_button(
    ui: &mut egui::Ui,
    size: Vec2,
    dir: (f32, f32),
    active: bool,
    tooltip: &str,
) -> egui::Response {
    let (rect, resp) = ui.allocate_exact_size(size, Sense::click_and_drag());
    let pressed = active || resp.is_pointer_button_down_on();
    let bg = if pressed {
        ACCENT_BLUE
    } else if resp.hovered() {
        BG_BTN_HOVER
    } else {
        BG_BTN
    };
    let border = if pressed || resp.hovered() {
        ACCENT_BLUE
    } else {
        BORDER_BTN
    };
    let painter = ui.painter_at(rect);
    painter.rect_filled(rect, Rounding::same(6.0), bg);
    painter.rect_stroke(rect.shrink(0.5), Rounding::same(6.0), Stroke::new(1.0, border));

    // Crisp filled triangle pointing along `dir = (dx, dy)`
    let c = rect.center();
    let (dx, dy) = dir;
    let px = -dy;
    let py = dx;
    let tip = Pos2::new(c.x + dx * 6.5, c.y + dy * 6.5);
    let base_l = Pos2::new(c.x - dx * 4.5 + px * 5.5, c.y - dy * 4.5 + py * 5.5);
    let base_r = Pos2::new(c.x - dx * 4.5 - px * 5.5, c.y - dy * 4.5 - py * 5.5);
    let fg = if pressed { Color32::WHITE } else { TEXT_PRIMARY };
    painter.add(egui::Shape::convex_polygon(
        vec![tip, base_l, base_r],
        fg,
        Stroke::NONE,
    ));

    resp.on_hover_text(tooltip)
}

fn draw_stop_button(ui: &mut egui::Ui, size: Vec2) -> egui::Response {
    let (rect, resp) = ui.allocate_exact_size(size, Sense::click());
    let bg = if resp.is_pointer_button_down_on() {
        COLOR_ERR
    } else if resp.hovered() {
        COLOR_STOP
    } else {
        Color32::from_rgb(56, 30, 36)
    };
    let painter = ui.painter_at(rect);
    painter.rect_filled(rect, Rounding::same(6.0), bg);
    painter.rect_stroke(
        rect.shrink(0.5),
        Rounding::same(6.0),
        Stroke::new(1.0, Color32::from_rgb(130, 56, 64)),
    );
    let sq = Rect::from_center_size(rect.center(), Vec2::splat(9.0));
    painter.rect_filled(sq, Rounding::same(1.5), Color32::WHITE);
    resp.on_hover_text("Stop PTZ movement")
}

fn hold_text_button(
    ui: &mut egui::Ui,
    size: Vec2,
    label: &str,
    active: bool,
    tooltip: &str,
) -> egui::Response {
    let (rect, resp) = ui.allocate_exact_size(size, Sense::click_and_drag());
    let pressed = active || resp.is_pointer_button_down_on();
    let bg = if pressed {
        ACCENT_BLUE
    } else if resp.hovered() {
        BG_BTN_HOVER
    } else {
        BG_BTN
    };
    let border = if pressed || resp.hovered() {
        ACCENT_BLUE
    } else {
        BORDER_BTN
    };
    let painter = ui.painter_at(rect);
    painter.rect_filled(rect, Rounding::same(5.0), bg);
    painter.rect_stroke(rect.shrink(0.5), Rounding::same(5.0), Stroke::new(1.0, border));
    painter.text(
        rect.center(),
        Align2::CENTER_CENTER,
        label,
        FontId::proportional(11.5),
        if pressed { Color32::WHITE } else { TEXT_PRIMARY },
    );
    resp.on_hover_text(tooltip)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;
    use std::time::{Duration, Instant};
    use hik_rs::{MockNvrConfig, MockNvrServer, NvrConfig};

    #[test]
    fn floating_ptz_overlay_shows_only_on_supported_channels_at_bottom_right() {
        let mut mock = MockNvrServer::start(MockNvrConfig {
            channel_count: 2,
            ptz_channels: vec![33],
            ..Default::default()
        })
        .expect("start mock nvr");
        let session = NvrSession::connect(NvrConfig::new(mock.addr(), "admin", "12345"))
            .expect("connect mock nvr");

        let mut ptz = PtzController::new(Arc::new(|| {}));
        let k33 = PtzChannelKey::new("nvr-1", 33);
        let k34 = PtzChannelKey::new("nvr-1", 34);
        ptz.ensure_probed(k33.clone(), &session);
        ptz.ensure_probed(k34.clone(), &session);

        // Wait for background probes to finish
        let deadline = Instant::now() + Duration::from_secs(3);
        while Instant::now() < deadline {
            ptz.drain_events();
            if matches!(ptz.caps.get(&k33), Some(PtzCapState::Ready(_)))
                && matches!(ptz.caps.get(&k34), Some(PtzCapState::Ready(_)))
            {
                break;
            }
            thread::sleep(Duration::from_millis(10));
        }
        assert!(ptz.is_supported(&k33), "ch 33 should be PTZ-capable");
        assert!(!ptz.is_supported(&k34), "ch 34 should NOT be PTZ-capable");

        let canvas = Rect::from_min_size(Pos2::new(280.0, 44.0), Vec2::new(1080.0, 748.0));
        let ctx = egui::Context::default();
        let raw = egui::RawInput {
            screen_rect: Some(Rect::from_min_size(Pos2::ZERO, Vec2::new(1360.0, 820.0))),
            ..Default::default()
        };

        // Non-PTZ channel 34 -> overlay stays hidden (None)
        let mut hidden_rect = Some(Rect::NOTHING);
        let _ = ctx.run(raw.clone(), |ctx| {
            hidden_rect = ptz.render_floating_overlay(
                ctx,
                canvas,
                true,
                Some(PtzTarget {
                    key: k34.clone(),
                    display_index: 2,
                    session: session.clone(),
                }),
            );
        });
        assert!(hidden_rect.is_none(), "PTZ pad must stay hidden on non-PTZ channel");

        // PTZ channel 33 -> overlay floats cleanly in bottom-right of canvas
        let mut shown_rect = None;
        for _ in 0..3 {
            let _ = ctx.run(raw.clone(), |ctx| {
                shown_rect = ptz.render_floating_overlay(
                    ctx,
                    canvas,
                    true,
                    Some(PtzTarget {
                        key: k33.clone(),
                        display_index: 1,
                        session: session.clone(),
                    }),
                );
            });
        }
        let r = shown_rect.expect("PTZ pad must appear on PTZ-capable channel");
        assert!(
            r.min.x >= canvas.min.x && r.max.x <= canvas.max.x,
            "PTZ pad horizontally outside canvas: pad={r:?} canvas={canvas:?}"
        );
        assert!(
            r.min.y >= canvas.min.y && r.max.y <= canvas.max.y,
            "PTZ pad vertically outside canvas: pad={r:?} canvas={canvas:?}"
        );
        // Verify bottom-right anchoring
        assert!(
            (r.max.x - (canvas.max.x - 12.0)).abs() <= 2.0,
            "expected right edge anchored near {}, got {}",
            canvas.max.x - 12.0,
            r.max.x
        );
        assert!(
            (r.max.y - (canvas.max.y - 28.0)).abs() <= 2.0,
            "expected bottom edge anchored near {}, got {}",
            canvas.max.y - 28.0,
            r.max.y
        );

        mock.stop();
    }
}
