//! Optional live NVR end-to-end verification (`#[ignore]` by default).
//!
//! Run manually against a reachable Hikvision NVR:
//! ```powershell
//! $env:HIK_LIVE_ADDR = "192.168.x.x:8000"
//! $env:HIK_LIVE_USER = "admin"
//! $env:HIK_LIVE_PASS = "password"
//! cargo test --release -p hik-player --test live_nvr -- --ignored --nocapture
//! ```

use std::env;
use std::time::{Duration, Instant};

use hik_mft::{DecodedFrame, DecoderConfig, MftDecoder, VideoCodec};
use hik_player::decoder_pool::DecoderPool;
use hik_rs::client::StreamType;
use hik_rs::preview::{
    ChannelKey, PreviewConfig, PreviewManager, SlotSpec, SlotState, MAX_PREVIEW_SLOTS,
};
use hik_rs::rtp::Codec;
use hik_rs::session::{NvrConfig, NvrSession};

fn live_config() -> (String, String, String) {
    let addr = env::var("HIK_LIVE_ADDR").expect("set HIK_LIVE_ADDR=<ip:port>");
    let user = env::var("HIK_LIVE_USER").expect("set HIK_LIVE_USER=<user>");
    let pass = env::var("HIK_LIVE_PASS").expect("set HIK_LIVE_PASS=<password>");
    (addr, user, pass)
}

fn decode_sample(
    session: &NvrSession,
    channel: u32,
    st: StreamType,
) -> (u32, u32, Codec, String, usize) {
    let mut media = session
        .open_channel_stream(channel, st, None)
        .expect("open_channel_stream");
    let mut dec: Option<MftDecoder> = None;
    let mut decoded_frames = 0usize;
    let mut dims = (0u32, 0u32);
    let mut codec_out = Codec::H264;
    let mut backend = String::new();
    let mut frames: Vec<DecodedFrame> = Vec::new();
    let start = Instant::now();

    while start.elapsed() < Duration::from_secs(6) && decoded_frames < 5 {
        let au = media.next_access_unit().expect("next_access_unit");
        codec_out = au.codec;
        if dec.is_none() {
            if !au.is_keyframe {
                continue;
            }
            let mft_codec = match au.codec {
                Codec::H264 => VideoCodec::H264,
                Codec::H265 => VideoCodec::H265,
            };
            let d = MftDecoder::new(mft_codec, DecoderConfig::default()).expect("MftDecoder::new");
            backend = format!("{:?}", d.backend());
            dec = Some(d);
        }
        if let Some(d) = dec.as_mut() {
            frames.clear();
            d.decode_access_unit(&au.data, au.pts_100ns, au.is_keyframe, &mut frames)
                .expect("MftDecoder::decode_access_unit");
            for f in frames.drain(..) {
                dims = (f.width, f.height);
                assert!(
                    f.rgba.iter().any(|&b| b != 0),
                    "decoded RGBA frame should not be all-zero"
                );
                d.recycle_buffer(f.rgba);
                decoded_frames += 1;
            }
        }
    }
    assert!(
        decoded_frames >= 1,
        "expected >= 1 decoded frame on ch={channel} {st}"
    );
    (dims.0, dims.1, codec_out, backend, decoded_frames)
}

#[test]
#[ignore]
fn live_nvr_main_sub_and_16ch_mft_decode() {
    let (addr, user, pass) = live_config();
    let cfg = NvrConfig::new(&addr, &user, &pass);
    let session = NvrSession::connect(cfg).expect("NvrSession::connect");
    let snap = session.snapshot();
    println!(
        "Live login OK: serial={} start_dchan={} ip_chan_num={} user_id=0x{:08x}",
        snap.login.serial, snap.login.start_dchan, snap.login.ip_chan_num, snap.v99_auth.user_id
    );

    let usable = session.usable_channels();
    assert!(!usable.is_empty(), "device should report usable channels");
    println!(
        "Auto-discovered {} usable channels (first: #{} wire={} ip={:?})",
        usable.len(),
        usable[0].display_index,
        usable[0].channel,
        usable[0].camera_ip
    );
    let ch1 = usable[0].channel;

    let (mw, mh, mc, mb, mcnt) = decode_sample(&session, ch1, StreamType::Main);
    println!("Main ch={ch1}: {mw}x{mh} codec={mc:?} backend={mb} decoded={mcnt}");

    let (sw, sh, sc, sb, scnt) = decode_sample(&session, ch1, StreamType::Sub);
    println!("Sub  ch={ch1}: {sw}x{sh} codec={sc:?} backend={sb} decoded={scnt}");

    // Test up to 16 simultaneous sub-streams via PreviewManager + DecoderPool (exact hik-player path)
    // for 12 seconds so the 10-second preview heartbeat and delayed re-open are exercised too.
    let mut preview = PreviewManager::new(PreviewConfig::default());
    preview.register_nvr("live", session.clone());
    let mut pool = DecoderPool::new();

    let desired: Vec<Option<SlotSpec>> = (0..MAX_PREVIEW_SLOTS)
        .map(|slot| {
            usable.get(slot).map(|info| SlotSpec {
                key: ChannelKey {
                    nvr_id: "live".to_string(),
                    channel: info.channel,
                    stream_type: StreamType::Sub,
                },
                label: info.name.clone(),
                codec_hint: None,
            })
        })
        .collect();
    preview.reconcile_slots(&desired);
    pool.sync_from_manager(&preview, DecoderConfig::default(), None);

    std::thread::sleep(Duration::from_secs(12));

    let mut decoded_slots = 0usize;
    let mut streaming_slots = 0usize;
    for slot in 0..MAX_PREVIEW_SLOTS {
        let t = preview.slot_telemetry(slot);
        let st = pool.slot_stats(slot);
        let frame_arc = pool.slot_frame(slot);
        let fg = frame_arc.lock().expect("FrameSlot lock");
        if t.state == SlotState::Streaming {
            streaming_slots += 1;
        }
        if st.frames_decoded > 0 {
            decoded_slots += 1;
        }
        println!(
            "  slot {:2} (ch {:2}): state={:?} codec={:?} dims={}x{} decoded={} fps={:.1} backend={:?} pkts={} net_err={:?} dec_err={:?}",
            slot,
            ch1 + slot as u32,
            t.state,
            t.codec,
            fg.width,
            fg.height,
            st.frames_decoded,
            st.decode_fps,
            st.backend_badge(),
            t.packets_rx,
            t.last_error,
            st.last_decode_error
        );
    }
    println!(
        "16ch summary after 12s: streaming={streaming_slots}/16 decoded_slots={decoded_slots}/16"
    );

    // Delayed stream open on the SAME session after >12s to validate server_tick tracking!
    let (dw, dh, dc, db, dcnt) = decode_sample(&session, ch1, StreamType::Sub);
    println!("Delayed (>12s) Sub ch={ch1}: {dw}x{dh} codec={dc:?} backend={db} decoded={dcnt}");

    drop(pool);
    drop(preview);

    assert!(decoded_slots >= 1, "expected at least 1 live channel decoded");
    assert!(dcnt >= 1, "delayed stream open after >12s must succeed");
}

#[test]
#[ignore]
fn live_nvr_16ch_main_zero_drop() {
    let (addr, user, pass) = live_config();
    let session = NvrSession::connect(NvrConfig::new(&addr, &user, &pass)).expect("connect");
    let usable = session.usable_channels();
    assert!(!usable.is_empty(), "device should report usable channels");

    let mut preview = PreviewManager::new(PreviewConfig::default());
    preview.register_nvr("live", session);
    let mut pool = DecoderPool::new();

    let count = usable.len().min(MAX_PREVIEW_SLOTS);
    let desired: Vec<Option<SlotSpec>> = (0..MAX_PREVIEW_SLOTS)
        .map(|slot| {
            usable.get(slot).map(|info| SlotSpec {
                key: ChannelKey {
                    nvr_id: "live".into(),
                    channel: info.channel,
                    stream_type: StreamType::Main,
                },
                label: info.name.clone(),
                codec_hint: None,
            })
        })
        .collect();

    preview.reconcile_slots(&desired);
    pool.sync_from_manager(&preview, DecoderConfig::default(), None);
    std::thread::sleep(Duration::from_secs(8));

    let mut total_dropped = 0u64;
    let mut total_dec_errors = 0u64;
    for (slot, ch_info) in usable.iter().enumerate().take(count) {
        let t = preview.slot_telemetry(slot);
        let st = pool.slot_stats(slot);
        total_dropped += t.dropped_aus;
        total_dec_errors += st.decode_errors;
        println!(
            "  slot {:2} ch={:2}: state={:?} codec={:?} {}x{} in_fps={:.1} dec_fps={:.1} aus={} drop={} dec={} derr={} kbps={:.0} be={:?}",
            slot,
            ch_info.channel,
            t.state,
            t.codec,
            st.width,
            st.height,
            t.input_fps,
            st.decode_fps,
            t.access_units_rx,
            t.dropped_aus,
            st.frames_decoded,
            st.decode_errors,
            t.bitrate_kbps,
            st.backend_badge()
        );
    }

    drop(pool);
    drop(preview);

    assert_eq!(total_dropped, 0, "16ch main streams should not drop AUs on keyframe bursts");
    assert_eq!(total_dec_errors, 0, "16ch main streams should decode without MFT errors");
}

#[test]
#[ignore]
fn live_nvr_double_click_zoom_stress() {
    use hik_player::state::{NvrEntry, PlayerState};
    use hik_rs::StreamPolicy;

    let (addr, user, pass) = live_config();
    let session = NvrSession::connect(NvrConfig::new(&addr, &user, &pass)).expect("connect");
    let snap = session.snapshot();
    let all_channels = session.discover_channels();
    let usable = hik_rs::proto::filter_usable_channels(&all_channels);

    let mut state = PlayerState::new(hik_rs::GridLayout::Grid4x4);
    let nvr_id = state.allocate_nvr_id("live");
    let mut preview = PreviewManager::new(PreviewConfig::default());
    preview.register_nvr(nvr_id.clone(), session.clone());
    let mut pool = DecoderPool::new();

    state.add_nvr(
        NvrEntry {
            id: nvr_id,
            name: "Live".into(),
            addr,
            username: user,
            password: pass,
            remember_password: false,
            serial: snap.login.serial,
            start_channel: usable[0].channel,
            channel_count: usable.len() as u32,
            all_channels,
            channels: usable,
            show_offline_channels: false,
            auto_detect_channels: true,
            is_demo: false,
            expanded: true,
            reconnecting: false,
            refreshing_channels: false,
            last_error: None,
            session,
        },
        Instant::now(),
    );

    let commit = |state: &mut PlayerState, preview: &mut PreviewManager, pool: &mut DecoderPool, label: &str| {
        let t0 = Instant::now();
        let desired = state.desired_slots();
        let changed = preview.reconcile_slots(&desired);
        let t_prev = t0.elapsed();
        pool.sync_from_manager(preview, DecoderConfig::default(), None);
        let t_tot = t0.elapsed();
        state.mark_reconciled();
        println!(
            "[{label}] layout={} page={} changed={:?} reconcile_ms={:.1} total_ms={:.1}",
            state.layout,
            state.page,
            changed.len(),
            t_prev.as_secs_f64() * 1000.0,
            t_tot.as_secs_f64() * 1000.0
        );
    };

    for policy in [StreamPolicy::SubOnly, StreamPolicy::AutoByLayout, StreamPolicy::MainOnly] {
        println!("\n=== Testing policy: {policy:?} ===");
        state.set_stream_policy(policy, Instant::now());
        commit(&mut state, &mut preview, &mut pool, "init 4x4");
        std::thread::sleep(Duration::from_secs(4));

        // Double-click slot 5 -> 1x1
        assert!(state.toggle_slot_zoom(5, Instant::now()));
        commit(&mut state, &mut preview, &mut pool, "zoom slot 5 -> 1x1");
        std::thread::sleep(Duration::from_secs(4));
        let t0 = preview.slot_telemetry(0);
        let s0 = pool.slot_stats(0);
        println!(
            "  1x1 slot 0: state={:?} codec={:?} {}x{} in_fps={:.1} dec_fps={:.1} dec={} drop={} derr={} nerr={:?} lde={:?}",
            t0.state, t0.codec, s0.width, s0.height, t0.input_fps, s0.decode_fps,
            s0.frames_decoded, t0.dropped_aus, s0.decode_errors, t0.last_error, s0.last_decode_error
        );
        assert!(s0.frames_decoded > 0, "1x1 slot 0 must decode frames for {policy:?}");

        // Double-click 1x1 -> restore 4x4
        assert!(state.toggle_slot_zoom(0, Instant::now()));
        commit(&mut state, &mut preview, &mut pool, "restore 1x1 -> 4x4");
        std::thread::sleep(Duration::from_secs(4));
        let mut ok_cnt = 0;
        for i in 0..16 {
            let t = preview.slot_telemetry(i);
            let s = pool.slot_stats(i);
            if s.frames_decoded > 0 {
                ok_cnt += 1;
            } else {
                println!(
                    "  RESTORE MISSING slot {i}: state={:?} in_fps={:.1} dec={} derr={} nerr={:?} lde={:?}",
                    t.state, t.input_fps, s.frames_decoded, s.decode_errors, t.last_error, s.last_decode_error
                );
            }
        }
        println!("  4x4 restored decoded slots: {ok_cnt}/16");

        // Double-click slot 0 -> 1x1 (same slot 0!)
        assert!(state.toggle_slot_zoom(0, Instant::now()));
        commit(&mut state, &mut preview, &mut pool, "zoom slot 0 -> 1x1");
        std::thread::sleep(Duration::from_secs(3));
        let t0 = preview.slot_telemetry(0);
        let s0 = pool.slot_stats(0);
        println!(
            "  1x1 slot 0 (from slot 0): state={:?} {}x{} dec_fps={:.1} dec={} derr={} lde={:?}",
            t0.state, s0.width, s0.height, s0.decode_fps, s0.frames_decoded, s0.decode_errors, s0.last_decode_error
        );
        assert!(state.toggle_slot_zoom(0, Instant::now()));
        commit(&mut state, &mut preview, &mut pool, "restore slot 0 -> 4x4");
    }
}

#[test]
#[ignore]
fn live_nvr_audio_g711_and_aac_mft_decode() {
    use hik_mft::MftAacDecoder;
    use hik_player::audio_out::{AudioPlayer, AudioSlotTarget};
    use hik_rs::{
        aac_lc_audio_specific_config, decode_audio_to_pcm16, AudioCodec, AudioFrame,
    };

    let (addr, user, pass) = live_config();
    let session = NvrSession::connect(NvrConfig::new(&addr, &user, &pass)).expect("connect");
    let usable = session.usable_channels();
    assert!(!usable.is_empty(), "device should report usable channels");

    // Probe first channel (ch 33 on DS-7832N -> G.711 A-law) and last/ch 63 (-> AAC-LC).
    let mut probe_channels = vec![usable[0].channel];
    if let Some(ch63) = usable.iter().find(|c| c.channel == 63) {
        if ch63.channel != probe_channels[0] {
            probe_channels.push(ch63.channel);
        }
    } else if let Some(last) = usable.last() {
        if last.channel != probe_channels[0] {
            probe_channels.push(last.channel);
        }
    }

    let mut verified_g711 = false;
    let mut verified_aac = false;

    for ch in probe_channels {
        let mut media = session
            .open_channel_stream(ch, StreamType::Sub, None)
            .expect("open_channel_stream");
        let mut frames: Vec<AudioFrame> = Vec::new();
        let start = Instant::now();
        while start.elapsed() < Duration::from_secs(5) && frames.len() < 15 {
            let _ = media.next_access_unit().expect("next_access_unit");
            media.drain_audio_frames(&mut frames);
        }
        let elapsed_ms = start.elapsed().as_millis();

        let info = media.audio_info();
        println!(
            "ch={ch}: IMKH audio_info={info:?}, audio_pkts={}, extracted_frames={}, elapsed_ms={elapsed_ms}",
            media.audio_packets_rx(),
            frames.len()
        );
        assert!(
            !frames.is_empty(),
            "ch={ch} should yield extracted AudioFrames"
        );

        let first = &frames[0];
        let mut pcm: Vec<i16> = Vec::new();
        let (out_sr, out_ch) = match first.codec {
            AudioCodec::G711Alaw | AudioCodec::G711Ulaw | AudioCodec::Pcm16Le => {
                for f in &frames {
                    assert!(decode_audio_to_pcm16(f, &mut pcm));
                }
                verified_g711 = true;
                (first.sample_rate, first.channels)
            }
            AudioCodec::Aac => {
                let asc = aac_lc_audio_specific_config(first.sample_rate, first.channels);
                let mut dec = MftAacDecoder::new(first.sample_rate, first.channels, Some(&asc))
                    .expect("MftAacDecoder::new");
                let mut fmt = (first.sample_rate, first.channels);
                for f in &frames {
                    fmt = dec
                        .decode_frame(&f.payload, &mut pcm)
                        .expect("MftAacDecoder::decode_frame");
                }
                verified_aac = true;
                fmt
            }
        };

        let peak = pcm.iter().map(|&s| s.unsigned_abs()).max().unwrap_or(0);
        println!(
            "  decoded codec={} out={}Hz {}ch total_samples={} peak_abs={peak}",
            first.codec,
            out_sr,
            out_ch,
            pcm.len()
        );
        assert!(
            pcm.len() >= 1024,
            "ch={ch} ({}) produced too few PCM samples: {}",
            first.codec,
            pcm.len()
        );
    }

    assert!(verified_g711 || verified_aac, "at least one live audio codec verified");

    // Verify PreviewManager::slot_audio + SlotTelemetry.audio_codec + AudioPlayer integration.
    let mut preview = PreviewManager::new(PreviewConfig::default());
    preview.register_nvr("live", session);
    let mut desired = vec![None; MAX_PREVIEW_SLOTS];
    desired[0] = Some(SlotSpec {
        key: ChannelKey {
            nvr_id: "live".into(),
            channel: usable[0].channel,
            stream_type: StreamType::Sub,
        },
        label: usable[0].name.clone(),
        codec_hint: None,
    });
    preview.reconcile_slots(&desired);

    // Muted AudioPlayer exercises the full queue/sync/shutdown path silently in CI/automated tests.
    let mut audio_player = AudioPlayer::new(0.8, true);
    if let Some((gen_id, q)) = preview.slot_audio(0) {
        audio_player.sync_slot(Some(AudioSlotTarget {
            slot_idx: 0,
            generation: gen_id,
            queue: q,
        }));
    }

    let deadline = Instant::now() + Duration::from_secs(5);
    let mut tel = preview.slot_telemetry(0);
    while Instant::now() < deadline && tel.audio_packets_rx < 5 {
        std::thread::sleep(Duration::from_millis(50));
        tel = preview.slot_telemetry(0);
    }
    println!(
        "PreviewManager slot 0 audio telemetry: codec={:?} audio_pkts={}",
        tel.audio_codec, tel.audio_packets_rx
    );
    assert!(tel.audio_codec.is_some(), "slot telemetry should report audio_codec");
    assert!(tel.audio_packets_rx >= 5, "slot telemetry should count audio packets");

    audio_player.stop();
    preview.stop_all();
}

#[test]
#[ignore]
fn live_nvr_playback_search_mft_decode_and_mp4_download() {
    use hik_rs::{
        decode_audio_to_pcm16, snap_playback_time, DownloadFormat, HikTime,
    };

    let (addr, user, pass) = live_config();
    let session = NvrSession::connect(NvrConfig::new(&addr, &user, &pass)).expect("connect");

    let dev_time = session.device_time().expect("device_time");
    println!("Live NVR device_time: {dev_time}");
    assert!(dev_time.year >= 2020);

    let span = session
        .record_time_span(33)
        .expect("record_time_span")
        .expect("ch 33 should have recorded span");
    println!("ch 33 record_time_span: {} .. {}", span.begin, span.end);

    let days = session
        .find_recorded_days_in_month(33, span.end.year, span.end.month)
        .expect("find_recorded_days_in_month");
    println!(
        "ch 33 recorded days in {:04}-{:02}: {:?}",
        span.end.year, span.end.month, days
    );
    assert!(!days.is_empty());

    let day_start = HikTime::day_start(span.end.year, span.end.month, span.end.day);
    let day_end = HikTime::day_end(span.end.year, span.end.month, span.end.day);
    let segs = session
        .find_records(33, day_start, day_end)
        .expect("find_records");
    println!("ch 33 segments on {}: {}", span.end.format_date(), segs.len());
    assert!(!segs.is_empty(), "expected recordings on latest day");
    for (i, s) in segs.iter().take(5).enumerate() {
        println!(
            "  seg[{i}]: {} {}..{} ({}s, {:.2} MB)",
            s.file_name,
            s.start.format_hms(),
            s.end.format_hms(),
            s.duration_secs(),
            s.size_bytes as f64 / (1024.0 * 1024.0)
        );
    }

    // Verify auto-snap lands inside a recording when targeting midnight gap.
    let snapped = snap_playback_time(&segs, day_start).expect("snap_playback_time");
    assert!(segs.iter().any(|s| s.contains(snapped)));

    // 1. Live single-channel playback + MFT video decode + G.711A audio decode on ch 33 (H.265)
    let seg = &segs[0];
    let clip_end = seg.start.add_secs(6).min(seg.end);
    let mut pb = session
        .open_playback_stream(33, seg.start, clip_end)
        .expect("open_playback_stream");
    let mut dec: Option<MftDecoder> = None;
    let mut frames: Vec<DecodedFrame> = Vec::new();
    let mut audio_tmp = Vec::new();
    let mut pcm = Vec::new();
    let mut decoded_video = 0usize;
    let mut decoded_audio_frames = 0usize;
    let mut dims = (0u32, 0u32);

    while let Some(pau) = pb.next_access_unit().expect("next_access_unit") {
        audio_tmp.clear();
        pb.drain_audio_frames(&mut audio_tmp);
        for af in audio_tmp.drain(..) {
            if decode_audio_to_pcm16(&af, &mut pcm) {
                decoded_audio_frames += 1;
            }
        }
        if dec.is_none() {
            if !pau.au.is_keyframe {
                continue;
            }
            let vc = match pau.au.codec {
                Codec::H264 => VideoCodec::H264,
                Codec::H265 => VideoCodec::H265,
            };
            dec = Some(MftDecoder::new(vc, DecoderConfig::default()).expect("MftDecoder::new"));
        }
        if let Some(d) = dec.as_mut() {
            frames.clear();
            d.decode_access_unit(&pau.au.data, pau.au.pts_100ns, pau.au.is_keyframe, &mut frames)
                .expect("decode playback AU");
            for f in frames.drain(..) {
                dims = (f.width, f.height);
                assert!(f.rgba.iter().any(|&b| b != 0));
                d.recycle_buffer(f.rgba);
                decoded_video += 1;
            }
        }
        if decoded_video >= 30 {
            break;
        }
    }
    pb.disconnect();
    println!(
        "Live playback ch 33: decoded {decoded_video} video frames ({}x{}), {decoded_audio_frames} audio frames ({} PCM samples)",
        dims.0,
        dims.1,
        pcm.len()
    );
    assert!(decoded_video >= 10, "expected >= 10 decoded playback frames");
    assert!(decoded_audio_frames >= 5, "expected >= 5 decoded playback audio frames");

    // 2. Download 6-second clip as standard playable MP4 and verify ISO-BMFF boxes
    let out_mp4 = env::var("HIK_LIVE_KEEP_MP4")
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|_| std::env::temp_dir().join("hik_rs_live_ch33_clip.mp4"));
    let keep = env::var("HIK_LIVE_KEEP_MP4").is_ok();
    let mut max_frac = 0.0f32;
    let stats = session
        .download_clip(
            33,
            seg.start,
            clip_end,
            &out_mp4,
            DownloadFormat::Mp4,
            None,
            |p| {
                if let Some(f) = p.fraction() {
                    if f > max_frac {
                        max_frac = f;
                    }
                }
            },
        )
        .expect("download_clip MP4");
    let mp4_bytes = std::fs::read(&out_mp4).expect("read MP4");
    println!(
        "Live MP4 download ch 33: file={} bytes, video_frames={}, audio_frames={}, max_progress={:.0}% -> {}",
        mp4_bytes.len(),
        stats.video_frames,
        stats.audio_frames,
        max_frac * 100.0,
        out_mp4.display()
    );
    if !keep {
        let _ = std::fs::remove_file(&out_mp4);
    }
    assert!(stats.video_frames >= 25);
    assert_eq!(&mp4_bytes[4..8], b"ftyp");
    assert!(mp4_bytes.windows(4).any(|w| w == b"moov"));
    assert!(mp4_bytes.windows(4).any(|w| w == b"hvc1"));
    assert!(mp4_bytes.windows(4).any(|w| w == b"hvcC"));
    assert!(mp4_bytes.windows(4).any(|w| w == b"alaw"));
}
