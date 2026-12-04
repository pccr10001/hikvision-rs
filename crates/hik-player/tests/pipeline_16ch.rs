//! End-to-end headless 16-channel pipeline integration test:
//! `MockNvrServer` (32ch) -> `NvrSession` -> `PreviewManager` (16 concurrent TCP streams)
//! -> `DecoderPool` (16 concurrent Windows `MftDecoder` workers) -> RGBA8 `FrameSlot`s,
//! plus mouse-wheel pagination with 150ms debounce, layout switching (`4x4 -> 2x2 -> 1x1`),
//! `AutoByLayout` main-stream upgrade (`640x368`), double-click zoom/restore, and HW/SW toggle.

use std::time::{Duration, Instant};

use hik_mft::{DecoderBackend, DecoderConfig};
use hik_player::decoder_pool::{DecoderPool, FrameSlot};
use hik_player::state::{NvrEntry, PlayerState, PAGE_DEBOUNCE};
use hik_rs::{
    Codec, GridLayout, MockNvrConfig, MockNvrServer, MockVideoPattern, MockVideoSource, NvrConfig,
    NvrSession, PreviewConfig, PreviewManager, StreamPolicy, StreamType, MAX_PREVIEW_SLOTS,
};

/// Sample a grid of pixels in the lower 75% of a frame and return the per-channel
/// median `(R, G, B)` so the moving animation bars cannot skew the background hue.
fn sample_median_rgb(slot: &FrameSlot) -> (u8, u8, u8) {
    let w = slot.width as usize;
    let h = slot.height as usize;
    assert!(w >= 64 && h >= 64);
    assert_eq!(slot.rgba.len(), w * h * 4);

    let mut rs = Vec::with_capacity(25);
    let mut gs = Vec::with_capacity(25);
    let mut bs = Vec::with_capacity(25);

    for iy in 0..5 {
        let y = (h * (35 + iy * 13)) / 100;
        for ix in 0..5 {
            let x = (w * (12 + ix * 19)) / 100;
            let off = (y * w + x) * 4;
            rs.push(slot.rgba[off]);
            gs.push(slot.rgba[off + 1]);
            bs.push(slot.rgba[off + 2]);
        }
    }
    rs.sort_unstable();
    gs.sort_unstable();
    bs.sort_unstable();
    let mid = rs.len() / 2;
    (rs[mid], gs[mid], bs[mid])
}

fn color_distance_sq(a: (u8, u8, u8), b: (u8, u8, u8)) -> i32 {
    let dr = a.0 as i32 - b.0 as i32;
    let dg = a.1 as i32 - b.1 as i32;
    let db = a.2 as i32 - b.2 as i32;
    dr * dr + dg * dg + db * db
}

fn wait_for_slots_decoded(
    pool: &DecoderPool,
    slot_range: std::ops::Range<usize>,
    expected_w: u32,
    expected_h: u32,
    timeout: Duration,
) -> Vec<(u8, u8, u8)> {
    let deadline = Instant::now() + timeout;
    loop {
        let mut all_ready = true;
        let mut colors = Vec::with_capacity(slot_range.len());

        for idx in slot_range.clone() {
            let frame_arc = pool.slot_frame(idx);
            let slot = frame_arc.lock().expect("FrameSlot poisoned");
            if slot.frame_seq >= 1
                && slot.width == expected_w
                && slot.height == expected_h
                && slot.rgba.len() == (expected_w * expected_h * 4) as usize
            {
                colors.push(sample_median_rgb(&slot));
            } else {
                all_ready = false;
                break;
            }
        }

        if all_ready {
            return colors;
        }
        if Instant::now() >= deadline {
            let diag: Vec<String> = slot_range
                .clone()
                .map(|i| {
                    let st = pool.slot_stats(i);
                    let f = pool.slot_frame(i);
                    let g = f.lock().unwrap();
                    format!(
                        "slot[{i}]: seq={} {}x{} decoded={} errs={} backend={:?} last_err={:?}",
                        g.frame_seq,
                        g.width,
                        g.height,
                        st.frames_decoded,
                        st.decode_errors,
                        st.backend,
                        st.last_decode_error
                    )
                })
                .collect();
            panic!(
                "timed out waiting for slots {:?} to decode {}x{}:\n{}",
                slot_range,
                expected_w,
                expected_h,
                diag.join("\n")
            );
        }
        std::thread::sleep(Duration::from_millis(25));
    }
}

fn assert_distinct_channel_colors(colors: &[(u8, u8, u8)], label: &str) {
    assert_eq!(colors.len(), 16, "{label}: expected 16 slot colors");
    for i in 0..colors.len() {
        for j in (i + 1)..colors.len() {
            let d2 = color_distance_sq(colors[i], colors[j]);
            assert!(
                d2 >= 100,
                "{label}: slots {i} ({:?}) and {j} ({:?}) colors too similar (dist^2={d2})",
                colors[i],
                colors[j]
            );
        }
    }
}

#[test]
fn pipeline_16ch_decode_pagination_and_layout_upgrade() {
    // 1. Start a 32-channel local Mock NVR speaking the real Hikvision TCP/8000 protocol.
    let mock_cfg = MockNvrConfig {
        bind_addr: "127.0.0.1:0".to_string(),
        username: "admin".to_string(),
        password: "12345".to_string(),
        serial: "DS-7832N-MOCK(TEST)0001".to_string(),
        start_channel: 33,
        channel_count: 32,
        online_channels: None,
        codec: Codec::H264,
        fps: 15,
        video_source: MockVideoSource::H264IpcmPattern(MockVideoPattern::default()),
        ..Default::default()
    };
    let mut server = MockNvrServer::start(mock_cfg.clone()).expect("start MockNvrServer");
    let addr = server.addr();

    let session =
        NvrSession::connect(NvrConfig::new(&addr, &mock_cfg.username, &mock_cfg.password))
            .expect("login to MockNvrServer");
    let snap = session.snapshot();
    assert_eq!(snap.login.inferred_channel_count(), Some(32));
    let all_channels = session.discover_channels();
    let usable_channels = session.usable_channels();
    assert_eq!(usable_channels.len(), 32);
    assert_eq!(usable_channels[0].channel, 33);

    let mut preview = PreviewManager::new(PreviewConfig {
        dial_stagger: Duration::from_millis(10),
        max_concurrent_dials: 8,
        ..PreviewConfig::default()
    });
    let mut decoder_pool = DecoderPool::new();
    let mut state = PlayerState::new(GridLayout::Grid4x4);

    let nvr_id = state.allocate_nvr_id("demo");
    preview.register_nvr(nvr_id.clone(), session.clone());

    let t0 = Instant::now();
    state.add_nvr(
        NvrEntry {
            id: nvr_id.clone(),
            name: "Mock32".into(),
            addr: addr.clone(),
            username: mock_cfg.username.clone(),
            password: mock_cfg.password.clone(),
            remember_password: false,
            serial: snap.login.serial,
            start_channel: 33,
            channel_count: usable_channels.len() as u32,
            all_channels,
            channels: usable_channels,
            show_offline_channels: false,
            auto_detect_channels: true,
            is_demo: true,
            expanded: true,
            reconnecting: false,
            refreshing_channels: false,
            last_error: None,
            session,
        },
        t0,
    );

    assert_eq!(state.total_pages(), 2);
    assert_eq!(state.page, 0);
    assert!(state.should_reconcile(t0));

    // =========================================================================
    // Stage 1: Page 0 (4x4, 16 simultaneous sub-streams CH 33..=48 @ 320x192)
    // =========================================================================
    let desired_p0 = state.desired_slots();
    assert_eq!(desired_p0.len(), MAX_PREVIEW_SLOTS);
    for (i, slot) in desired_p0.iter().enumerate() {
        let spec = slot.as_ref().expect("page 0 slot occupied");
        assert_eq!(spec.key.channel, 33 + i as u32);
        assert_eq!(spec.key.stream_type, StreamType::Sub);
    }

    let changed_p0 = preview.reconcile_slots(&desired_p0);
    assert_eq!(changed_p0.len(), 16);
    decoder_pool.sync_from_manager(&preview, DecoderConfig::default(), None);
    state.mark_reconciled();

    let colors_p0 = wait_for_slots_decoded(&decoder_pool, 0..16, 320, 192, Duration::from_secs(15));
    assert_distinct_channel_colors(&colors_p0, "Page 0 (CH 33..48)");

    let mut hw_count = 0usize;
    let mut sw_count = 0usize;
    for i in 0..16 {
        let st = decoder_pool.slot_stats(i);
        assert_eq!(st.codec, Some(Codec::H264));
        assert!(st.frames_decoded >= 1);
        match st.backend {
            Some(DecoderBackend::HardwareD3D11(_)) => hw_count += 1,
            Some(DecoderBackend::Software(_)) => sw_count += 1,
            None => panic!("slot {i} missing backend"),
        }
    }
    println!(
        "[Stage 1] 16/16 Page 0 sub-streams decoded @ 320x192 (HW={hw_count}, SW={sw_count}, mock active={})",
        server.active_streams()
    );

    // =========================================================================
    // Stage 2: Wheel pagination Page 0 -> Page 1 (CH 49..=64) with 150ms debounce
    // =========================================================================
    let t_scroll = Instant::now();
    assert!(state.handle_wheel_scroll(-40.0, t_scroll));
    assert_eq!(state.page, 1);
    assert!(state.is_reconcile_pending());
    assert!(!state.should_reconcile(t_scroll));
    assert!(state.should_reconcile(t_scroll + PAGE_DEBOUNCE));

    let desired_p1 = state.desired_slots();
    for (i, slot) in desired_p1.iter().enumerate() {
        let spec = slot.as_ref().expect("page 1 slot occupied");
        assert_eq!(spec.key.channel, 49 + i as u32);
        assert_eq!(spec.key.stream_type, StreamType::Sub);
    }

    let changed_p1 = preview.reconcile_slots(&desired_p1);
    assert_eq!(changed_p1.len(), 16);
    decoder_pool.sync_from_manager(&preview, DecoderConfig::default(), None);
    state.mark_reconciled();

    let colors_p1 = wait_for_slots_decoded(&decoder_pool, 0..16, 320, 192, Duration::from_secs(15));
    assert_distinct_channel_colors(&colors_p1, "Page 1 (CH 49..64)");
    println!(
        "[Stage 2] 16/16 Page 1 sub-streams decoded @ 320x192 (CH 49..64, mock active={})",
        server.active_streams()
    );

    // =========================================================================
    // Stage 3: Layout switch 4x4 -> 2x2 -> double-click 1x1 with AutoByLayout
    //          (Main stream upgrade to 640x368) & zoom restore
    // =========================================================================
    let t_layout = Instant::now();
    state.set_stream_policy(StreamPolicy::AutoByLayout, t_layout);
    state.set_layout(GridLayout::Grid2x2, t_layout);

    // Page 1 of 4x4 started at flat index 16 (CH 49), so 2x2 lands on page 4 (CH 49..=52).
    assert_eq!(state.layout, GridLayout::Grid2x2);
    assert_eq!(state.page, 4);
    let desired_2x2 = state.desired_slots();
    for (i, slot) in desired_2x2.iter().enumerate().take(4) {
        let spec = slot.as_ref().expect("2x2 slot occupied");
        assert_eq!(spec.key.channel, 49 + i as u32);
        assert_eq!(spec.key.stream_type, StreamType::Sub);
    }
    for (i, slot) in desired_2x2.iter().enumerate().skip(4) {
        assert!(slot.is_none(), "slot {i} should be empty in 2x2");
    }

    // Slots 0..4 had identical ChannelKeys (CH 49..52 Sub) from Page 1, so only 4..16 change!
    let changed_2x2 = preview.reconcile_slots(&desired_2x2);
    assert_eq!(changed_2x2.len(), 12);
    decoder_pool.sync_from_manager(&preview, DecoderConfig::default(), None);
    state.mark_reconciled();

    let _ = wait_for_slots_decoded(&decoder_pool, 0..4, 320, 192, Duration::from_secs(10));
    for i in 4..16 {
        let frame_arc = decoder_pool.slot_frame(i);
        let g = frame_arc.lock().unwrap();
        assert_eq!(g.frame_seq, 0, "inactive slot {i} should be cleared");
    }
    println!("[Stage 3a] 2x2 sub-streams active on slots 0..4, slots 4..16 cleanly stopped");

    // Double-click slot 2 (CH 51) -> zoom to 1x1 -> AutoByLayout upgrades to Main (640x368)!
    let t_zoom = Instant::now();
    assert!(state.toggle_slot_zoom(2, t_zoom));
    assert_eq!(state.layout, GridLayout::Grid1x1);
    assert!(state.zoom_restore.is_some());

    let desired_1x1 = state.desired_slots();
    let zoom_spec = desired_1x1[0].as_ref().expect("1x1 slot 0 occupied");
    assert_eq!(zoom_spec.key.channel, 51);
    assert_eq!(zoom_spec.key.stream_type, StreamType::Main);
    assert!(desired_1x1[1..].iter().all(|s| s.is_none()));

    preview.reconcile_slots(&desired_1x1);
    decoder_pool.sync_from_manager(&preview, DecoderConfig::default(), None);
    state.mark_reconciled();

    let colors_1x1 = wait_for_slots_decoded(&decoder_pool, 0..1, 640, 368, Duration::from_secs(10));
    assert_eq!(colors_1x1.len(), 1);
    println!(
        "[Stage 3b] 1x1 AutoByLayout Main stream decoded @ 640x368 (CH 51, rgb={:?})",
        colors_1x1[0]
    );

    // Switch decoder preference to software MFT mid-stream without tearing down TCP socket.
    let sw_cfg = DecoderConfig {
        prefer_hardware: false,
        low_latency: true,
    };
    decoder_pool.sync_from_manager(&preview, sw_cfg, None);
    let sw_deadline = Instant::now() + Duration::from_secs(10);
    loop {
        let st = decoder_pool.slot_stats(0);
        if matches!(st.backend, Some(DecoderBackend::Software(_)))
            && st.frames_decoded >= 1
            && st.width == 640
            && st.height == 368
        {
            println!("[Stage 3c] Software MFT mid-stream switch succeeded: {:?}", st.backend);
            break;
        }
        assert!(
            Instant::now() < sw_deadline,
            "timed out waiting for software MFT switch: {:?}",
            st
        );
        std::thread::sleep(Duration::from_millis(25));
    }

    // Restore zoom back to 2x2 page 4 (CH 49..=52 Sub).
    assert!(state.restore_zoom(Instant::now()));
    assert_eq!(state.layout, GridLayout::Grid2x2);
    assert_eq!(state.page, 4);
    assert!(state.zoom_restore.is_none());

    // Clean teardown
    preview.stop_all();
    decoder_pool.stop_all();

    let stop_deadline = Instant::now() + Duration::from_secs(5);
    while server.active_streams() > 0 && Instant::now() < stop_deadline {
        std::thread::sleep(Duration::from_millis(20));
    }
    assert_eq!(server.active_streams(), 0, "all mock streams must close cleanly");
    server.stop();
}
