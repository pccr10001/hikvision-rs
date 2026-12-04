//! PTZ diagnostic: log in, send one PTZ command over the v99 channel and report
//! exactly what the device answers.
//!
//! ```text
//! cargo run --bin hikptz -- <host[:port]> <user> <password> [channel=33] [cmd=21] [stop=0]
//! ```
//!
//! Command numbers follow the SDK: 11 zoom in, 12 zoom out, 13 focus near,
//! 14 focus far, 15 iris open, 16 iris close, 21 tilt up, 22 tilt down,
//! 23 pan left, 24 pan right, 25..28 diagonals. `stop=1` releases the movement.

use std::env;
use std::process::exit;

use hik_rs::client::CMD_PTZ;
use hik_rs::session::{NvrConfig, NvrSession};

fn main() {
    let a: Vec<String> = env::args().collect();
    if a.len() < 4 {
        eprintln!("usage: hikptz <host[:port]> <user> <password> [channel=33] [cmd=21] [stop=0]");
        exit(2);
    }
    let addr = if a[1].contains(':') {
        a[1].clone()
    } else {
        format!("{}:8000", a[1])
    };
    let channel: u32 = a.get(4).and_then(|s| s.parse().ok()).unwrap_or(33);
    let cmd: u32 = a.get(5).and_then(|s| s.parse().ok()).unwrap_or(21);
    let stop: bool = a
        .get(6)
        .map(|s| s == "1" || s.eq_ignore_ascii_case("true"))
        .unwrap_or(false);

    let cfg = NvrConfig::new(&addr, &a[2], &a[3]);
    let session = match NvrSession::connect(cfg) {
        Ok(s) => s,
        Err(e) => {
            println!("login failed: {e}");
            exit(1);
        }
    };
    println!("logged in: {}", addr);
    println!("  serial     : {}", session.snapshot().login.serial);
    println!("  user id    : {}", session.snapshot().v99_auth.user_id);

    let value: i32 = if stop {
        -((cmd as i32) + 1)
    } else {
        cmd as i32
    };
    let mut body = [0u8; 8];
    body[0..4].copy_from_slice(&channel.to_be_bytes());
    body[4..8].copy_from_slice(&value.to_be_bytes());

    println!("PTZ channel {channel} cmd {cmd} (value {value}) stop={stop}");
    // hold the movement for a moment so the camera actually moves
    match session.v99_request(CMD_PTZ, &body) {
        Ok(payload) => {
            println!("  accepted, reply payload {} bytes", payload.len());
        }
        Err(e) => println!("  device answer: {e}"),
    }
    if !stop && cmd != 0 {
        std::thread::sleep(std::time::Duration::from_millis(700));
        let value = -((cmd as i32) + 1);
        body[4..8].copy_from_slice(&value.to_be_bytes());
        match session.v99_request(CMD_PTZ, &body) {
            Ok(_) => println!("  release accepted"),
            Err(e) => println!("  release answer: {e}"),
        }
    }
}
