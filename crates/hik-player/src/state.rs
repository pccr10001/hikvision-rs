//! Headless player state: NVR registry, channel flattening, grid layout,
//! pagination, zoom/restore, wheel coalescing, and debounced slot reconciliation.

use std::time::{Duration, Instant};

use hik_rs::proto::filter_usable_channels;
use hik_rs::{
    ChannelInfo, ChannelKey, GridLayout, NvrSession, SlotSpec, StreamPolicy, MAX_PREVIEW_SLOTS,
};

/// Debounce delay before committing `PreviewManager::reconcile_slots` after
/// wheel or keyboard pagination so rapid scrolling never churns TCP sockets.
pub const PAGE_DEBOUNCE: Duration = Duration::from_millis(150);

/// Cooldown between mouse-wheel / trackpad page flips so one smooth gesture
/// flips exactly one page instead of skipping several pages at once.
pub const WHEEL_COOLDOWN: Duration = Duration::from_millis(120);

/// Minimum accumulated scroll delta (in egui points) before triggering a page flip.
const WHEEL_THRESHOLD: f32 = 1.0;

/// Connected NVR registered in the player.
#[derive(Clone)]
pub struct NvrEntry {
    pub id: String,
    pub name: String,
    pub addr: String,
    pub username: String,
    pub password: String,
    pub remember_password: bool,
    pub serial: String,
    /// Legacy fallback start channel when `channels` is empty.
    pub start_channel: u32,
    /// Active usable channel count (mirrors `channels.len()` when discovered).
    pub channel_count: u32,
    /// All channels reported by the device (including offline/unconfigured slots).
    pub all_channels: Vec<ChannelInfo>,
    /// Usable (online / enabled) channels automatically discovered from the device.
    pub channels: Vec<ChannelInfo>,
    /// Whether to also show offline/unconfigured channels for this NVR.
    pub show_offline_channels: bool,
    pub auto_detect_channels: bool,
    pub is_demo: bool,
    pub expanded: bool,
    pub reconnecting: bool,
    pub refreshing_channels: bool,
    pub last_error: Option<String>,
    pub session: NvrSession,
}

impl NvrEntry {
    /// End channel number (inclusive), or `start_channel` if `channel_count == 0`.
    pub fn end_channel(&self) -> u32 {
        if let Some(last) = self.channels.last() {
            return last.channel;
        }
        if self.channel_count == 0 {
            self.start_channel
        } else {
            self.start_channel + self.channel_count - 1
        }
    }

    /// Replace discovered channels and recompute usable channels.
    pub fn set_discovered_channels(&mut self, all: Vec<ChannelInfo>) {
        let usable = filter_usable_channels(&all);
        if let Some(first) = usable.first() {
            self.start_channel = first.channel;
        }
        self.channel_count = usable.len() as u32;
        self.channels = usable;
        self.all_channels = all;
    }

    /// Channels currently active for display (either usable-only or all discovered).
    pub fn active_channels(&self) -> Vec<ChannelInfo> {
        if self.show_offline_channels && !self.all_channels.is_empty() {
            return self.all_channels.clone();
        }
        if !self.channels.is_empty() {
            return self.channels.clone();
        }
        (0..self.channel_count)
            .map(|idx| ChannelInfo {
                channel: self.start_channel + idx,
                display_index: idx + 1,
                is_digital: self.start_channel >= 33,
                enabled: true,
                online: true,
                camera_ip: None,
                name: format!("CH {}", idx + 1),
            })
            .collect()
    }

    /// Number of channels currently active for display.
    pub fn active_channel_count(&self) -> usize {
        if self.show_offline_channels && !self.all_channels.is_empty() {
            self.all_channels.len()
        } else if !self.channels.is_empty() {
            self.channels.len()
        } else {
            self.channel_count as usize
        }
    }

    /// Number of offline/unconfigured channels discovered on this NVR.
    pub fn offline_channel_count(&self) -> usize {
        self.all_channels.len().saturating_sub(self.channels.len())
    }
}

/// One flattened channel in the active view list.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ChannelItem {
    pub nvr_id: String,
    pub nvr_name: String,
    pub channel: u32,
    pub index_in_nvr: u32,
    pub label: String,
}

/// Saved multi-view position restored when leaving double-click 1x1 zoom.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ZoomRestore {
    pub prev_layout: GridLayout,
    pub prev_page: usize,
    pub target_nvr_id: String,
    pub target_channel: u32,
}

/// Direction of a wheel-triggered page change.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PageStep {
    Prev,
    Next,
}

/// Coalesces discrete wheel notches and smooth trackpad gestures into clean
/// single-page flips with a short cooldown.
#[derive(Debug, Default)]
pub struct WheelPaginator {
    accum_y: f32,
    last_scroll: Option<Instant>,
    last_flip: Option<Instant>,
}

impl WheelPaginator {
    pub fn new() -> Self {
        Self::default()
    }

    /// Feed a vertical scroll delta (`delta_y < 0` = scroll down -> next page;
    /// `delta_y > 0` = scroll up -> previous page).
    pub fn feed(&mut self, delta_y: f32, now: Instant) -> Option<PageStep> {
        if delta_y.abs() <= 0.1 {
            return None;
        }

        // Ignore inertial follow-up ticks immediately after a page flip.
        if let Some(prev_flip) = self.last_flip {
            if now.duration_since(prev_flip) < WHEEL_COOLDOWN {
                self.accum_y = 0.0;
                self.last_scroll = Some(now);
                return None;
            }
        }

        // Reset stale accumulation after a pause or when scroll direction reverses.
        if let Some(prev_scroll) = self.last_scroll {
            if now.duration_since(prev_scroll) > Duration::from_millis(250) {
                self.accum_y = 0.0;
            }
        }
        if (self.accum_y > 0.0 && delta_y < 0.0) || (self.accum_y < 0.0 && delta_y > 0.0) {
            self.accum_y = 0.0;
        }

        self.last_scroll = Some(now);
        self.accum_y += delta_y;

        if self.accum_y.abs() >= WHEEL_THRESHOLD {
            let step = if self.accum_y < 0.0 {
                PageStep::Next
            } else {
                PageStep::Prev
            };
            self.accum_y = 0.0;
            self.last_flip = Some(now);
            Some(step)
        } else {
            None
        }
    }
}

/// Pure player navigation, layout, NVR registry, and reconcile scheduling state.
pub struct PlayerState {
    pub nvrs: Vec<NvrEntry>,
    pub selected_nvr_filter: Option<String>,
    pub layout: GridLayout,
    pub page: usize,
    pub stream_policy: StreamPolicy,
    pub prefer_hardware: bool,
    pub show_hud: bool,
    pub volume: f32,
    pub muted: bool,
    pub selected_slot: Option<usize>,
    pub zoom_restore: Option<ZoomRestore>,
    pub wheel: WheelPaginator,
    next_nvr_seq: u64,
    pending_reconcile_at: Option<Instant>,
}

impl Default for PlayerState {
    fn default() -> Self {
        Self::new(GridLayout::Grid4x4)
    }
}

impl PlayerState {
    pub fn new(initial_layout: GridLayout) -> Self {
        Self {
            nvrs: Vec::new(),
            selected_nvr_filter: None,
            layout: initial_layout,
            page: 0,
            stream_policy: StreamPolicy::AutoByLayout,
            prefer_hardware: true,
            show_hud: true,
            volume: 0.8,
            muted: false,
            selected_slot: None,
            zoom_restore: None,
            wheel: WheelPaginator::new(),
            next_nvr_seq: 0,
            pending_reconcile_at: None,
        }
    }

    /// Return the active grid slot whose audio should be played (`0..layout.capacity()`).
    ///
    /// * In `1x1` layout: slot `0` whenever occupied.
    /// * In multi-view layouts: the currently selected occupied tile, falling back
    ///   to the first occupied tile on the current page.
    pub fn active_audio_slot(&self, desired: &[Option<SlotSpec>]) -> Option<usize> {
        let cap = self.layout.capacity().min(desired.len());
        if cap == 0 {
            return None;
        }
        if self.layout == GridLayout::Grid1x1 {
            return desired[0].as_ref().map(|_| 0);
        }
        if let Some(sel) = self.selected_slot {
            if sel < cap && desired[sel].is_some() {
                return Some(sel);
            }
        }
        desired.iter().take(cap).position(|s| s.is_some())
    }

    /// Generate a unique NVR identifier.
    pub fn allocate_nvr_id(&mut self, prefix: &str) -> String {
        self.next_nvr_seq += 1;
        format!("{prefix}-{}", self.next_nvr_seq)
    }

    /// Register a newly connected NVR and schedule immediate stream reconciliation.
    pub fn add_nvr(&mut self, entry: NvrEntry, now: Instant) {
        self.nvrs.push(entry);
        self.clamp_page();
        self.request_immediate_reconcile(now);
    }

    /// Remove an NVR by ID and return the removed entry if found.
    pub fn remove_nvr(&mut self, nvr_id: &str, now: Instant) -> Option<NvrEntry> {
        let pos = self.nvrs.iter().position(|n| n.id == nvr_id)?;
        let removed = self.nvrs.remove(pos);

        if self.selected_nvr_filter.as_deref() == Some(nvr_id) {
            self.selected_nvr_filter = None;
        }
        if self
            .zoom_restore
            .as_ref()
            .is_some_and(|z| z.target_nvr_id == nvr_id)
        {
            self.zoom_restore = None;
        }
        self.clamp_page();
        self.request_immediate_reconcile(now);
        Some(removed)
    }

    /// Look up a mutable NVR entry by ID.
    pub fn nvr_mut(&mut self, nvr_id: &str) -> Option<&mut NvrEntry> {
        self.nvrs.iter_mut().find(|n| n.id == nvr_id)
    }

    /// Total channel count across all connected NVRs.
    pub fn total_channel_count(&self) -> usize {
        self.nvrs.iter().map(NvrEntry::active_channel_count).sum()
    }

    /// Total channel count matching the active NVR filter.
    pub fn visible_channel_count(&self) -> usize {
        self.nvrs
            .iter()
            .filter(|n| {
                self.selected_nvr_filter
                    .as_deref()
                    .is_none_or(|id| id == n.id)
            })
            .map(NvrEntry::active_channel_count)
            .sum()
    }

    /// Flattened channel list for the active NVR filter.
    pub fn visible_channels(&self) -> Vec<ChannelItem> {
        let multi_nvr = self.nvrs.len() > 1 && self.selected_nvr_filter.is_none();
        let mut out = Vec::with_capacity(self.visible_channel_count());
        for nvr in &self.nvrs {
            if let Some(filter) = &self.selected_nvr_filter {
                if &nvr.id != filter {
                    continue;
                }
            }
            for ch_info in nvr.active_channels() {
                let label = if multi_nvr {
                    format!("{} · CH{:02}", nvr.name, ch_info.display_index)
                } else {
                    format!("{} CH{:02}", nvr.name, ch_info.display_index)
                };
                out.push(ChannelItem {
                    nvr_id: nvr.id.clone(),
                    nvr_name: nvr.name.clone(),
                    channel: ch_info.channel,
                    index_in_nvr: ch_info.display_index,
                    label,
                });
            }
        }
        out
    }

    /// Number of pages for the active layout and visible channels (at least 1).
    pub fn total_pages(&self) -> usize {
        let count = self.visible_channel_count();
        if count == 0 {
            1
        } else {
            count.div_ceil(self.layout.capacity())
        }
    }

    /// Clamp `page` to `0..total_pages()`.
    pub fn clamp_page(&mut self) {
        let max_page = self.total_pages().saturating_sub(1);
        if self.page > max_page {
            self.page = max_page;
        }
    }

    /// Set the active NVR filter (`None` = all NVRs) and reconcile immediately.
    pub fn set_nvr_filter(&mut self, filter: Option<String>, now: Instant) {
        if self.selected_nvr_filter == filter {
            return;
        }
        self.selected_nvr_filter = filter;
        self.zoom_restore = None;
        self.page = 0;
        self.selected_slot = None;
        self.clamp_page();
        self.request_immediate_reconcile(now);
    }

    /// Switch grid layout via toolbar button or keyboard `1..=4`, preserving
    /// the first visible channel on the current page.
    pub fn set_layout(&mut self, new_layout: GridLayout, now: Instant) {
        if self.layout == new_layout {
            return;
        }
        let first_idx = self.page.saturating_mul(self.layout.capacity());
        self.layout = new_layout;
        self.zoom_restore = None;
        self.page = first_idx / new_layout.capacity();
        self.clamp_page();
        if let Some(sel) = self.selected_slot {
            if sel >= new_layout.capacity() {
                self.selected_slot = None;
            }
        }
        self.request_immediate_reconcile(now);
    }

    /// Change the stream quality policy (`SubOnly`, `AutoByLayout`, `MainOnly`).
    pub fn set_stream_policy(&mut self, policy: StreamPolicy, now: Instant) {
        if self.stream_policy == policy {
            return;
        }
        self.stream_policy = policy;
        self.request_immediate_reconcile(now);
    }

    /// Advance to the next page (clamped). Returns `true` if the page changed.
    pub fn next_page(&mut self, now: Instant, debounced: bool) -> bool {
        let max_page = self.total_pages().saturating_sub(1);
        if self.page < max_page {
            self.page += 1;
            if self.layout != GridLayout::Grid1x1 {
                self.zoom_restore = None;
            }
            self.schedule_reconcile(now, debounced);
            true
        } else {
            false
        }
    }

    /// Move to the previous page (clamped). Returns `true` if the page changed.
    pub fn prev_page(&mut self, now: Instant, debounced: bool) -> bool {
        if self.page > 0 {
            self.page -= 1;
            if self.layout != GridLayout::Grid1x1 {
                self.zoom_restore = None;
            }
            self.schedule_reconcile(now, debounced);
            true
        } else {
            false
        }
    }

    /// Jump to an explicit 0-based page index.
    pub fn set_page(&mut self, page: usize, now: Instant, debounced: bool) -> bool {
        let clamped = page.min(self.total_pages().saturating_sub(1));
        if clamped != self.page {
            self.page = clamped;
            if self.layout != GridLayout::Grid1x1 {
                self.zoom_restore = None;
            }
            self.schedule_reconcile(now, debounced);
            true
        } else {
            false
        }
    }

    /// Feed a mouse wheel scroll event; flips page with 150ms debounced reconcile.
    pub fn handle_wheel_scroll(&mut self, delta_y: f32, now: Instant) -> bool {
        match self.wheel.feed(delta_y, now) {
            Some(PageStep::Next) => self.next_page(now, true),
            Some(PageStep::Prev) => self.prev_page(now, true),
            None => false,
        }
    }

    /// Jump to the page containing `(nvr_id, channel)` and highlight its slot.
    pub fn jump_to_channel(&mut self, nvr_id: &str, channel: u32, now: Instant) -> bool {
        self.jump_to_channel_inner(nvr_id, channel, now, false)
    }

    /// Same as [`Self::jump_to_channel`] but schedules a debounced reconcile so
    /// the first click of a sidebar double-click does not churn 16 streams before
    /// the second click lands.
    pub fn jump_to_channel_debounced(&mut self, nvr_id: &str, channel: u32, now: Instant) -> bool {
        self.jump_to_channel_inner(nvr_id, channel, now, true)
    }

    fn jump_to_channel_inner(
        &mut self,
        nvr_id: &str,
        channel: u32,
        now: Instant,
        debounced: bool,
    ) -> bool {
        if self
            .selected_nvr_filter
            .as_deref()
            .is_some_and(|f| f != nvr_id)
        {
            self.selected_nvr_filter = None;
        }
        let channels = self.visible_channels();
        let Some(flat_idx) = channels
            .iter()
            .position(|c| c.nvr_id == nvr_id && c.channel == channel)
        else {
            return false;
        };

        let cap = self.layout.capacity();
        self.page = flat_idx / cap;
        self.selected_slot = Some(flat_idx % cap);
        if self.layout != GridLayout::Grid1x1 {
            self.zoom_restore = None;
        }
        self.schedule_reconcile(now, debounced);
        true
    }

    /// Zoom directly into 1x1 for `(nvr_id, channel)`, remembering the previous
    /// multi-view layout and page so double-click or `Esc` restores it.
    pub fn zoom_to_channel(&mut self, nvr_id: &str, channel: u32, now: Instant) -> bool {
        if self
            .selected_nvr_filter
            .as_deref()
            .is_some_and(|f| f != nvr_id)
        {
            self.selected_nvr_filter = None;
        }
        let channels = self.visible_channels();
        let Some(flat_idx) = channels
            .iter()
            .position(|c| c.nvr_id == nvr_id && c.channel == channel)
        else {
            return false;
        };

        if self.layout != GridLayout::Grid1x1 {
            self.zoom_restore = Some(ZoomRestore {
                prev_layout: self.layout,
                prev_page: self.page,
                target_nvr_id: nvr_id.to_string(),
                target_channel: channel,
            });
        }
        self.layout = GridLayout::Grid1x1;
        self.page = flat_idx;
        self.selected_slot = Some(0);
        self.request_immediate_reconcile(now);
        true
    }

    /// Handle double-click on grid slot `slot_idx`:
    /// * In 2x2 / 3x3 / 4x4: zoom into 1x1 on that occupied tile.
    /// * In 1x1: restore the previous multi-view layout & page (or fall back
    ///   cleanly to `4x4` containing the current channel if entered directly).
    pub fn toggle_slot_zoom(&mut self, slot_idx: usize, now: Instant) -> bool {
        if self.layout == GridLayout::Grid1x1 {
            if self.restore_zoom(now) {
                return true;
            }
            let target_layout = GridLayout::Grid4x4;
            let flat_idx = self.page;
            self.layout = target_layout;
            self.page = flat_idx / target_layout.capacity();
            self.clamp_page();
            self.selected_slot = Some(flat_idx % target_layout.capacity());
            self.request_immediate_reconcile(now);
            return true;
        }

        let cap = self.layout.capacity();
        if slot_idx >= cap {
            return false;
        }
        let flat_idx = self.page.saturating_mul(cap) + slot_idx;
        let channels = self.visible_channels();
        let Some(item) = channels.get(flat_idx) else {
            return false;
        };

        self.zoom_restore = Some(ZoomRestore {
            prev_layout: self.layout,
            prev_page: self.page,
            target_nvr_id: item.nvr_id.clone(),
            target_channel: item.channel,
        });
        self.layout = GridLayout::Grid1x1;
        self.page = flat_idx;
        self.selected_slot = Some(0);
        self.request_immediate_reconcile(now);
        true
    }

    /// Restore the multi-view layout and page saved before double-click zoom.
    pub fn restore_zoom(&mut self, now: Instant) -> bool {
        let Some(restore) = self.zoom_restore.take() else {
            return false;
        };
        self.layout = restore.prev_layout;
        self.page = restore.prev_page;
        self.clamp_page();
        self.selected_slot = None;
        self.request_immediate_reconcile(now);
        true
    }

    /// Compute the desired 16-slot specification for the current layout, page, and stream policy.
    pub fn desired_slots(&self) -> Vec<Option<SlotSpec>> {
        let mut out = vec![None; MAX_PREVIEW_SLOTS];
        let cap = self.layout.capacity();
        let stream_type = self.stream_policy.resolve(self.layout);
        let channels = self.visible_channels();
        let start = self.page.saturating_mul(cap);

        for (slot_idx, slot) in out.iter_mut().take(cap).enumerate() {
            if let Some(item) = channels.get(start + slot_idx) {
                *slot = Some(SlotSpec {
                    key: ChannelKey {
                        nvr_id: item.nvr_id.clone(),
                        channel: item.channel,
                        stream_type,
                    },
                    label: item.label.clone(),
                    codec_hint: None,
                });
            }
        }
        out
    }

    /// Schedule reconciliation either immediately or after [`PAGE_DEBOUNCE`].
    pub fn schedule_reconcile(&mut self, now: Instant, debounced: bool) {
        if debounced {
            self.request_debounced_reconcile(now);
        } else {
            self.request_immediate_reconcile(now);
        }
    }

    pub fn request_debounced_reconcile(&mut self, now: Instant) {
        self.pending_reconcile_at = Some(now + PAGE_DEBOUNCE);
    }

    pub fn request_immediate_reconcile(&mut self, now: Instant) {
        self.pending_reconcile_at = Some(now);
    }

    pub fn is_reconcile_pending(&self) -> bool {
        self.pending_reconcile_at.is_some()
    }

    pub fn should_reconcile(&self, now: Instant) -> bool {
        self.pending_reconcile_at.is_some_and(|at| now >= at)
    }

    pub fn time_until_reconcile(&self, now: Instant) -> Option<Duration> {
        self.pending_reconcile_at
            .map(|at| at.saturating_duration_since(now))
    }

    pub fn mark_reconciled(&mut self) {
        self.pending_reconcile_at = None;
    }
}

/// Normalize a user-supplied NVR address so omitting `:port` defaults to `:8000`.
pub fn normalize_nvr_addr(input: &str) -> String {
    let trimmed = input.trim();
    if trimmed.is_empty() {
        return String::new();
    }
    if trimmed.starts_with('[') {
        if trimmed.ends_with(']') {
            return format!("{trimmed}:8000");
        }
        if trimmed.ends_with("]:") {
            return format!("{trimmed}8000");
        }
        return trimmed.to_string();
    }
    if let Some(colon) = trimmed.rfind(':') {
        let port_part = &trimmed[colon + 1..];
        if port_part.is_empty() {
            return format!("{trimmed}8000");
        }
        return trimmed.to_string();
    }
    format!("{trimmed}:8000")
}

/// Parse CLI layout strings (`1x1`, `2x2`, `3x3`, `4x4`, or `1`..`4`).
pub fn parse_layout_arg(s: &str) -> Option<GridLayout> {
    match s.trim().to_ascii_lowercase().as_str() {
        "1" | "1x1" => Some(GridLayout::Grid1x1),
        "2" | "2x2" => Some(GridLayout::Grid2x2),
        "3" | "3x3" => Some(GridLayout::Grid3x3),
        "4" | "4x4" => Some(GridLayout::Grid4x4),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normalize_addr_appends_default_port() {
        assert_eq!(normalize_nvr_addr("192.168.1.64"), "192.168.1.64:8000");
        assert_eq!(normalize_nvr_addr(" 192.168.1.64:8001 "), "192.168.1.64:8001");
        assert_eq!(normalize_nvr_addr("nvr.local:"), "nvr.local:8000");
        assert_eq!(normalize_nvr_addr("[::1]"), "[::1]:8000");
        assert_eq!(normalize_nvr_addr("[::1]:8000"), "[::1]:8000");
        assert_eq!(normalize_nvr_addr("   "), "");
    }

    #[test]
    fn wheel_paginator_coalesces_and_cools_down() {
        let mut wp = WheelPaginator::new();
        let t0 = Instant::now();

        // Single mouse wheel notch down -> Next
        assert_eq!(wp.feed(-40.0, t0), Some(PageStep::Next));
        // Inertial ticks within 120ms cooldown -> ignored
        assert_eq!(wp.feed(-40.0, t0 + Duration::from_millis(30)), None);
        assert_eq!(wp.feed(-40.0, t0 + Duration::from_millis(90)), None);
        // After cooldown -> next notch flips again
        assert_eq!(
            wp.feed(40.0, t0 + Duration::from_millis(130)),
            Some(PageStep::Prev)
        );

        // Trackpad small deltas accumulate cleanly after cooldown
        let t1 = t0 + Duration::from_millis(300);
        assert_eq!(wp.feed(-0.4, t1), None);
        assert_eq!(wp.feed(-0.4, t1 + Duration::from_millis(10)), None);
        assert_eq!(
            wp.feed(-0.4, t1 + Duration::from_millis(20)),
            Some(PageStep::Next)
        );
    }

    #[test]
    fn layout_parser_handles_presets() {
        assert_eq!(parse_layout_arg("1x1"), Some(GridLayout::Grid1x1));
        assert_eq!(parse_layout_arg("2X2"), Some(GridLayout::Grid2x2));
        assert_eq!(parse_layout_arg("3"), Some(GridLayout::Grid3x3));
        assert_eq!(parse_layout_arg("4x4"), Some(GridLayout::Grid4x4));
        assert_eq!(parse_layout_arg("5x5"), None);
    }

    #[test]
    fn double_click_in_1x1_always_exits_even_without_zoom_restore() {
        let mut st = PlayerState::new(GridLayout::Grid1x1);
        let t0 = Instant::now();
        // Entered 1x1 directly (no zoom_restore) -> double-click exits cleanly to 4x4.
        assert!(st.toggle_slot_zoom(0, t0));
        assert_eq!(st.layout, GridLayout::Grid4x4);
        assert_eq!(st.page, 0);
        assert!(st.should_reconcile(t0));
    }

    #[test]
    fn defaults_to_auto_stream_policy_and_resolves_active_audio_slot() {
        let mut st = PlayerState::default();
        assert_eq!(st.stream_policy, StreamPolicy::AutoByLayout);
        assert!(!st.muted);
        assert!((st.volume - 0.8).abs() < 1e-6);

        let dummy_spec = |ch: u32| {
            Some(SlotSpec {
                key: ChannelKey {
                    nvr_id: "nvr-1".into(),
                    channel: ch,
                    stream_type: hik_rs::StreamType::Sub,
                },
                label: format!("CH {ch}"),
                codec_hint: None,
            })
        };
        let mut desired = vec![None; MAX_PREVIEW_SLOTS];
        assert_eq!(st.active_audio_slot(&desired), None);

        desired[0] = dummy_spec(33);
        desired[3] = dummy_spec(36);
        // Defaults to first occupied slot when none selected.
        assert_eq!(st.active_audio_slot(&desired), Some(0));

        // Follows selected occupied slot in multi-view.
        st.selected_slot = Some(3);
        assert_eq!(st.active_audio_slot(&desired), Some(3));

        // Falls back to first occupied slot if selected slot is empty.
        st.selected_slot = Some(5);
        assert_eq!(st.active_audio_slot(&desired), Some(0));

        // Always uses slot 0 in 1x1 layout.
        st.layout = GridLayout::Grid1x1;
        st.selected_slot = Some(3);
        assert_eq!(st.active_audio_slot(&desired), Some(0));
    }
}
