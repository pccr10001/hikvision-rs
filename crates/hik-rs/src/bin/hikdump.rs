//! Offline validator: turn a captured port-8000 media stream (raw bytes as they
//! arrive from the device, i.e. the TCP payload only) into an Annex-B elementary
//! stream that any decoder can read.
//!
//! ```text
//! hikdump <capture.bin> <out.h265|out.h264> [--codec h264|h265]
//! ```

use std::env;
use std::fs;
use std::process::exit;

use hik_rs::{
    rtp::depacketize::Codec,
    Depacketizer, StreamEvent, StreamParser,
};

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.len() < 3 {
        eprintln!("usage: hikdump <capture.bin> <out.es> [--codec h264|h265]");
        exit(2);
    }
    let input = fs::read(&args[1]).unwrap_or_else(|e| {
        eprintln!("cannot read {}: {e}", args[1]);
        exit(1);
    });
    let mut codec = None;
    let mut i = 3;
    while i < args.len() {
        if args[i] == "--codec" && i + 1 < args.len() {
            codec = Codec::from_name(&args[i + 1]);
        }
        i += 1;
    }

    let mut parser = StreamParser::new();
    let mut events = Vec::new();
    parser.feed(&input, &mut events);

    let mut media_header = None;
    let mut rtp_count = 0usize;
    let mut payload_bytes = 0usize;
    let mut depack: Option<Depacketizer> = codec.map(Depacketizer::new);
    let mut es = Vec::new();

    for ev in &events {
        match ev {
            StreamEvent::MediaHeader(m) => {
                media_header = Some(m.clone());
                if depack.is_none() {
                    // the IMKH block carries the codec id; fall back to sniffing
                    depack = Some(Depacketizer::new(Codec::H265));
                }
            }
            StreamEvent::Rtp(p) => {
                rtp_count += 1;
                payload_bytes += p.payload.len();
                if let Some(d) = depack.as_mut() {
                    d.push(&p.payload, &mut es);
                }
            }
        }
    }

    fs::write(&args[2], &es).unwrap_or_else(|e| {
        eprintln!("cannot write {}: {e}", args[2]);
        exit(1);
    });

    println!("capture      : {} ({} bytes)", args[1], input.len());
    if let Some(h) = &media_header {
        println!(
            "media header : {} bytes, first4={:?}, codec_hint={:?}",
            h.raw.len(),
            String::from_utf8_lossy(&h.raw[..4.min(h.raw.len())]),
            h.codec_hint
        );
    }
    println!("rtp packets  : {rtp_count}");
    println!("rtp payload  : {payload_bytes} bytes");
    println!("annexb out   : {} bytes -> {}", es.len(), args[2]);
    if rtp_count == 0 {
        eprintln!("no RTP packets found - is this a port-8000 media capture?");
        exit(1);
    }
}
