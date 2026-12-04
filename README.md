# hik-rs

Clean-room Rust implementation of the Hikvision private protocol on **TCP/8000** — authentication, automatic channel discovery, live video/audio streaming, multi-channel preview, record search, playback, clip export, and PTZ control — together with a native Windows Media Foundation decoder and a desktop player.

Nothing in this workspace links, loads, or ships any vendor SDK DLL or `ffmpeg`.

## Features

| Area | State |
|---|---|
| Login handshake (`C1`/`S1`/`C2`/`S2`, RSA-1024, SHA-256/MD5, auth & lockout error parsing) | Complete |
| Session management (`NvrSession`, keepalive heartbeat, disconnect/reconnect, single-flight relogin) | Complete |
| Automatic channel discovery (`discover_channels` / `usable_channels`) | Complete |
| Live streaming (RTP over TCP, H.264 & H.265 depacketization + `AccessUnitAssembler`, G.711A/μ, PCM, AAC audio) | Complete |
| 16-channel concurrent preview engine (`PreviewManager`, `ConnectionPacer`, keyframe-preserving `BoundedAuQueue`, auto stream switching) | Complete |
| Record search, playback & clip download (`device_time`, `record_time_span`, `find_records`, `find_recorded_days_in_month`, MPEG-2 PS playback, pure-Rust `.mp4` / `.mpg` export) | Complete |
| PTZ control & capability probing (`ptz_capability`, `ptz_control` with speed `1–7`, `ptz_preset`, `hikptz` CLI) | Complete |
| Windows Media Foundation decoder (`hik-mft`: D3D11 hardware H.264/H.265 + software fallback + AAC audio) | Complete |
| Desktop player (`hik-player`: 1×1–4×4 live view, double-click zoom, wheel paging, multi-NVR, audio volume/mute, floating PTZ control pad, single-channel playback with calendar, zoomable timeline & clip download) | Complete |

## Quick start

```bash
# Run the full offline test suite (uses the built-in pure-Rust MockNvrServer)
cargo test --workspace

# Launch the desktop player with the built-in 32-channel Demo NVR
cargo run --release -p hik-player -- --demo

# Connect the desktop player directly to an NVR
cargo run --release -p hik-player -- --nvr 10.0.0.10:8000 admin secret --layout 4x4
```

### CLI utilities

```bash
# Verify login and print device info
cargo run --bin hiklogin -- 10.0.0.10:8000 admin secret

# Probe channels and live main/sub stream diagnostics
cargo run --bin hikprobe -- 10.0.0.10:8000 admin secret

# Query device time, archive span, and recordings for a channel
cargo run --bin hiksearch -- 10.0.0.10:8000 admin secret 33

# Send a PTZ command (11=zoom in, 12=zoom out, 21=up, 22=down, 23=left, 24=right)
cargo run --bin hikptz -- 10.0.0.10:8000 admin secret 33 21

# Convert an offline port-8000 media capture into an Annex-B elementary stream
cargo run --bin hikdump -- capture.bin out.h265
```

## Workspace layout

```text
crates/
  hik-rs/src/
    proto/
      frame.rs         Packet framing (request/reply headers, length prefix)
      login.rs         C1/S1/C2/S2 handshake, error/lockout parsing, channel inference
      usercode.rs      Credential proof derivation (Y1 / payload / Y2)
      checksum.rs      v99 (0x63) command header & AES-128 checksum
      channels.rs      IP/analog channel discovery and active-channel filtering
      stream.rs        IMKH media header + chunk framing + RTP payload filtering
    rtp/               RTP parser, H.264/H.265 depacketizer, AccessUnitAssembler
    audio.rs           Pure-Rust G.711 A-law/μ-law, PCM, and RFC 3640 AAC extraction
    playback.rs        Record search, calendar queries, MPEG-2 PS demuxer & playback stream
    mp4.rs             Pure-Rust ISO-BMFF (.mp4) muxer for H.264/H.265 + audio clips
    ptz.rs             PTZ capability probing (`<PTZAbility>`), movement/speed & preset builders
    rsa.rs             RSA-1024, PKCS#1 v1.5, 140-byte DER public key
    md5.rs, sha256.rs  Hash primitives
    client.rs          Low-level TCP client (`Device`, `StreamType`, `CMD_PTZ`)
    session.rs         Shared `NvrSession`, keepalive/reconnect, `OwnedMediaStream`
    preview.rs         16-slot `PreviewManager`, `ConnectionPacer`, `BoundedAuQueue`
    mock_nvr.rs        In-process TCP/8000 mock NVR + pure-Rust H.264 I_PCM generator
    bin/               CLI tools: `hiklogin`, `hikprobe`, `hiksearch`, `hikptz`, `hikdump`
  hik-mft/src/         Windows Media Foundation D3D11/SW video (H.264/H.265) & AAC decoder
  hik-player/src/      Desktop live & playback viewer (`egui`/`wgpu`, Windows `waveOut` audio)
docs/
  PROTOCOL.md          TCP/8000 binary wire format reference
```

## Library examples

### Connect, discover usable channels, and stream live video + audio

```rust
use hik_rs::{NvrConfig, NvrSession, StreamType};

fn main() -> Result<(), hik_rs::Error> {
    let session = NvrSession::connect(NvrConfig::new("10.0.0.10:8000", "admin", "secret"))?;
    let channels = session.usable_channels();
    let ch = channels.first().expect("no active channels");

    let mut stream = session.open_channel_stream(ch.channel, StreamType::Sub, None)?;
    loop {
        let au = stream.next_access_unit()?; // Complete Annex-B H.264/H.265 frame
        while let Some(audio) = stream.try_pop_audio() {
            let _ = audio.data.len();
        }
        let _ = (au.codec, au.is_keyframe, au.data.len());
    }
}
```

### Search recordings and download a playable MP4 clip

```rust
use std::path::Path;
use hik_rs::{DownloadFormat, HikTime, NvrConfig, NvrSession};

fn main() -> Result<(), hik_rs::Error> {
    let session = NvrSession::connect(NvrConfig::new("10.0.0.10:8000", "admin", "secret"))?;
    let ch = session.usable_channels()[0].channel;
    let now = session.device_time()?;

    let segments = session.find_records(
        ch,
        HikTime::day_start(now.year, now.month, now.day),
        HikTime::day_end(now.year, now.month, now.day),
    )?;

    if let Some(seg) = segments.first() {
        session.download_clip(
            ch,
            seg.start,
            seg.end,
            Path::new("clip.mp4"),
            DownloadFormat::Mp4,
            None,
            |_progress| {},
        )?;
    }
    Ok(())
}
```

### PTZ capability check, movement, and presets

```rust
use std::{thread, time::Duration};
use hik_rs::{NvrConfig, NvrSession, PtzCommand, PtzPresetAction};

fn main() -> Result<(), hik_rs::Error> {
    let session = NvrSession::connect(NvrConfig::new("10.0.0.10:8000", "admin", "secret"))?;
    let ch = session.usable_channels()[0].channel;

    let cap = session.ptz_capability(ch)?;
    if cap.supported {
        session.ptz_control(ch, PtzCommand::TiltUp, false, Some(4))?;
        thread::sleep(Duration::from_millis(500));
        session.ptz_control(ch, PtzCommand::TiltUp, true, Some(4))?;

        if cap.presets {
            session.ptz_preset(ch, PtzPresetAction::Goto, 1)?;
        }
    }
    Ok(())
}
```

## Protocol documentation

See [`docs/PROTOCOL.md`](docs/PROTOCOL.md) for the TCP/8000 wire format (login handshake, v99 command framing, live RTP streaming, audio headers, record search, MPEG-2 PS playback, and PTZ).

## License

Licensed under the [MIT License](LICENSE).
