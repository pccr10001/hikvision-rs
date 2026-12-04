//! Desktop 1x1~4x4 Hikvision multi-channel preview player binary.
//!
//! CLI flags:
//! * `--demo`: auto-start an in-process 32-channel Mock NVR (H.264 I_PCM animated streams)
//! * `--nvr <host:port> <user> <pass> [start_ch] [ch_count]`: auto-connect a real NVR
//! * `--layout 1x1|2x2|3x3|4x4`: initial grid layout (default: `4x4`)

use std::env;
use std::process;

use hik_player::app::{AutoNvrSpec, HikPlayerApp, LaunchOptions};
use hik_player::state::parse_layout_arg;

fn print_usage() {
    eprintln!(
        "Usage: hik-player [OPTIONS]\n\
         \n\
         Options:\n\
           --demo                                            Auto-start 32-channel local Mock NVR\n\
           --nvr <host[:port]> <user> <pass> [start] [count] Auto-connect a real Hikvision NVR\n\
           --layout <1x1|2x2|3x3|4x4>                        Initial multi-view grid (default: 4x4)\n\
           -h, --help                                        Show this help message"
    );
}

fn parse_cli_args() -> Result<LaunchOptions, String> {
    let args: Vec<String> = env::args().skip(1).collect();
    let mut opts = LaunchOptions::default();
    let mut i = 0;

    while i < args.len() {
        match args[i].as_str() {
            "-h" | "--help" => {
                print_usage();
                process::exit(0);
            }
            "--demo" => {
                opts.demo = true;
                i += 1;
            }
            "--layout" => {
                let Some(val) = args.get(i + 1) else {
                    return Err("--layout requires a value (1x1|2x2|3x3|4x4)".into());
                };
                opts.initial_layout = parse_layout_arg(val)
                    .ok_or_else(|| format!("invalid --layout value: {val} (expected 1x1|2x2|3x3|4x4)"))?;
                i += 2;
            }
            "--nvr" => {
                if i + 3 >= args.len() {
                    return Err("--nvr requires <host[:port]> <user> <pass> [start_ch] [ch_count]".into());
                }
                let addr = args[i + 1].clone();
                let username = args[i + 2].clone();
                let password = args[i + 3].clone();
                i += 4;

                let mut start_channel = None;
                let mut channel_count = None;

                if let Some(next) = args.get(i) {
                    if !next.starts_with('-') {
                        let parsed = next
                            .parse::<u32>()
                            .map_err(|_| format!("invalid start_ch for --nvr: {next}"))?;
                        start_channel = Some(parsed.max(1));
                        i += 1;
                    }
                }
                if let Some(next) = args.get(i) {
                    if !next.starts_with('-') {
                        let parsed = next
                            .parse::<u32>()
                            .map_err(|_| format!("invalid ch_count for --nvr: {next}"))?;
                        channel_count = Some(parsed.clamp(1, 256));
                        i += 1;
                    }
                }

                opts.auto_nvr = Some(AutoNvrSpec {
                    addr,
                    username,
                    password,
                    start_channel,
                    channel_count,
                });
            }
            other => {
                return Err(format!("unknown argument: {other}"));
            }
        }
    }

    Ok(opts)
}

fn main() -> eframe::Result<()> {
    let opts = match parse_cli_args() {
        Ok(o) => o,
        Err(msg) => {
            eprintln!("error: {msg}\n");
            print_usage();
            process::exit(2);
        }
    };

    let native_options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_title("HIK-RS Multi-View Monitor (MFT)")
            .with_inner_size([1360.0, 860.0])
            .with_min_inner_size([920.0, 600.0]),
        ..Default::default()
    };

    eframe::run_native(
        "HIK-RS Multi-View Monitor",
        native_options,
        Box::new(move |cc| Ok(Box::new(HikPlayerApp::new(cc, opts)))),
    )
}
