//! Live TCP/8000 diagnostic probe against a Hikvision NVR (single login).
//!
//! ```text
//! cargo run --release --bin hikprobe -- <host[:port]> <user> <password> [channel=33] [stream_type=1]
//! ```

use std::env;
use std::process::exit;
use std::time::{Duration, Instant};

use hik_rs::client::StreamType;
use hik_rs::session::{NvrConfig, NvrSession};

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.len() < 4 {
        eprintln!("usage: hikprobe <host[:port]> <user> <password> [channel=33] [stream_type=1]");
        exit(2);
    }
    let addr = if args[1].contains(':') {
        args[1].clone()
    } else {
        format!("{}:8000", args[1])
    };
    let user = &args[2];
    let pass = &args[3];
    let channel: u32 = args.get(4).and_then(|s| s.parse().ok()).unwrap_or(33);
    let stream_arg: Option<u32> = args.get(5).and_then(|s| s.parse().ok());

    let cfg = NvrConfig::new(&addr, user, pass);
    let session = match NvrSession::connect(cfg) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("login failed: {e}");
            exit(1);
        }
    };
    let snap = session.snapshot();
    println!("Login OK:");
    println!("  serial        : {}", snap.login.serial);
    println!(
        "  S2 chans      : analog={} (start={}), ip={} (start_dchan={})",
        snap.login.analog_chan_num,
        snap.login.start_chan,
        snap.login.ip_chan_num,
        snap.login.start_dchan
    );
    println!(
        "  v99_auth      : user_id=0x{:08x} s1=0x{:08x} s2=0x{:08x} ms_tick={}",
        snap.v99_auth.user_id,
        snap.v99_auth.s1_session,
        snap.v99_auth.s2_session,
        snap.v99_auth.ms_tick
    );

    if args.get(4).map(|s| s.as_str()) == Some("--channels") {
        let raw_ip = session.v99_request(
            hik_rs::proto::CMD_GET_IPPARACFG_V40,
            &0u32.to_be_bytes(),
        );
        println!(
            "\nRaw IPPARACFG_V40 (0x00110154): {:?}",
            raw_ip.as_ref().map(|b| (b.len(), &b[..b.len().min(24)]))
        );
        let raw_st = session.v99_request(hik_rs::proto::CMD_GET_DIGITAL_CHANNEL_STATE, &[]);
        println!(
            "Raw DIGITAL_CHANNEL_STATE (0x0011611d): {:?}",
            raw_st.as_ref().map(|b| (b.len(), &b[..b.len().min(24)]))
        );
        let all = session.discover_channels();
        let usable = hik_rs::proto::filter_usable_channels(&all);
        println!(
            "\nDiscovered {} total channels, {} usable:",
            all.len(),
            usable.len()
        );
        for c in &all {
            println!(
                "  #{:2} wire_ch={:3} {:7} enabled={:<5} online={:<5} ip={}",
                c.display_index,
                c.channel,
                if c.is_digital { "IP" } else { "Analog" },
                c.enabled,
                c.online,
                c.camera_ip.as_deref().unwrap_or("-")
            );
        }
        return;
    }

    let modes: Vec<StreamType> = match stream_arg {
        Some(v) => vec![StreamType::from_u32(v).unwrap_or(StreamType::Sub)],
        None => vec![StreamType::Main, StreamType::Sub],
    };

    for st in modes {
        println!("\nOpening ch={channel} stream_type={st} ...");
        if env::var("HIK_DUMP_RTP").is_ok() {
            dump_raw_rtp(&session, channel, st);
            continue;
        }
        let mut media = match session.open_channel_stream(channel, st, None) {
            Ok(m) => m,
            Err(e) => {
                eprintln!("  open failed: {e}");
                continue;
            }
        };
        let start = Instant::now();
        let mut aus = 0usize;
        let mut keyframes = 0usize;
        let mut first_kf_bytes = 0usize;
        let mut total_au_bytes = 0usize;
        while start.elapsed() < Duration::from_secs(4) {
            match media.next_access_unit() {
                Ok(au) => {
                    aus += 1;
                    total_au_bytes += au.data.len();
                    if au.is_keyframe {
                        keyframes += 1;
                        if first_kf_bytes == 0 {
                            first_kf_bytes = au.data.len();
                        }
                    }
                    if keyframes >= 1 && aus >= 15 {
                        break;
                    }
                }
                Err(e) => {
                    eprintln!("  stream error after {aus} AUs: {e}");
                    break;
                }
            }
        }
        println!(
            "  result: rx={}B rtp={} codec={:?} aus={} keyframes={} first_kf={}B total_au={}B elapsed={:.2}s",
            media.bytes_rx(),
            media.packets_rx(),
            media.detect_codec(),
            aus,
            keyframes,
            first_kf_bytes,
            total_au_bytes,
            start.elapsed().as_secs_f32()
        );
    }
}

fn dump_raw_rtp(session: &NvrSession, channel: u32, st: StreamType) {
    use hik_rs::client::build_stream_request_v99;
    use hik_rs::proto::stream::{StreamEvent, StreamParser};
    use hik_rs::rtp::Codec;
    use std::io::{Read, Write};
    use std::net::TcpStream;

    let snap = session.snapshot();
    let mut s = TcpStream::connect(&snap.addr).expect("connect");
    let _ = s.set_read_timeout(Some(Duration::from_secs(3)));
    let req = build_stream_request_v99(&snap.v99_auth, channel, st.as_u32());
    s.write_all(&req).expect("write");

    let mut parser = StreamParser::new();
    let mut buf = [0u8; 16384];
    let mut shown = 0usize;
    let start = Instant::now();
    while start.elapsed() < Duration::from_secs(3) && shown < 25 {
        let Ok(n) = s.read(&mut buf) else { break };
        if n == 0 {
            break;
        }
        let mut evs = Vec::new();
        parser.feed(&buf[..n], &mut evs);
        for ev in evs {
            match ev {
                StreamEvent::MediaHeader(m) => {
                    println!(
                        "  IMKH({}B): {:02x?}",
                        m.raw.len(),
                        &m.raw[..m.raw.len().min(24)]
                    );
                }
                StreamEvent::Rtp(p) => {
                    shown += 1;
                    let sniff = Codec::sniff(&p.payload);
                    println!(
                        "  RTP#{:2}: pt={} ssrc=0x{:08x} seq={} ts={} m={} len={} sniff={:?} head={:02x?}",
                        shown,
                        p.payload_type,
                        p.ssrc,
                        p.sequence,
                        p.timestamp,
                        p.marker,
                        p.payload.len(),
                        sniff,
                        &p.payload[..p.payload.len().min(12)]
                    );
                    if shown >= 25 {
                        break;
                    }
                }
            }
        }
    }
}
