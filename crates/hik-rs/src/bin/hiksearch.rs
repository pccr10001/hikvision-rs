//! Record search CLI demo: login, query recording span, and list today's segments.
use std::env;

use hik_rs::{HikTime, NvrConfig, NvrSession};

fn main() {
    let a: Vec<String> = env::args().collect();
    if a.len() < 4 {
        eprintln!("usage: hiksearch <host:port> <user> <password> [channel]");
        std::process::exit(2);
    }
    let ch: u32 = a.get(4).and_then(|s| s.parse().ok()).unwrap_or(33);
    let session = match NvrSession::connect(NvrConfig::new(&a[1], &a[2], &a[3])) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("login failed: {e}");
            std::process::exit(1);
        }
    };
    let snap = session.snapshot();
    println!("logged in, serial {}", snap.login.serial);

    let now = session.device_time().ok();
    if let Some(t) = now {
        println!("device time: {t}");
    }
    if let Ok(Some(span)) = session.record_time_span(ch) {
        println!("ch {ch} record span: {} .. {}", span.begin, span.end);
    }

    let day = now.unwrap_or(HikTime::new(2026, 1, 1, 0, 0, 0));
    let start = HikTime::day_start(day.year, day.month, day.day);
    let end = HikTime::day_end(day.year, day.month, day.day);
    match session.find_records(ch, start, end) {
        Ok(segs) => {
            println!("ch {ch} on {}: {} segment(s)", day.format_date(), segs.len());
            for (i, s) in segs.iter().take(20).enumerate() {
                println!(
                    "  [{i:2}] {}  {} .. {} ({}s, {:.2} MB)",
                    s.file_name,
                    s.start.format_hms(),
                    s.end.format_hms(),
                    s.duration_secs(),
                    s.size_bytes as f64 / (1024.0 * 1024.0)
                );
            }
        }
        Err(e) => eprintln!("search failed: {e}"),
    }
}
