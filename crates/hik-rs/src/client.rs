//! TCP client: login handshake plus the preview/playback stream plumbing.
//!
//! Command packets are built by patching byte templates captured from the vendor
//! SDK.  Only the fields we could identify with certainty are substituted:
//!
//! * `[4..8]`  session counter (little endian)
//! * `[8..12]` session id returned in the first reply header
//! * `[20..24]` session token returned in the login reply (S2)
//! * `[32..36]` channel
//! * `[36..40]` stream type
//!
//! Everything else is constant on every capture we have, so it is kept verbatim.

use std::io::{Read, Write};
use std::net::TcpStream;
use std::time::Duration;

use crate::proto::checksum::{build_v99_header, V99SessionAuth};
use crate::proto::frame::{
    parse_frame, request_header, Family, Frame, MAGIC, REQUEST_HDR_LEN,
};
use crate::proto::login::{
    build_c1, build_c2_with_password, describe_status, format_login_error, parse_s1, parse_s2,
    LoginOptions, LoginResult,
};
use crate::proto::stream::{is_video_rtp_pt, MediaInfo, OwnedRtp, StreamEvent, StreamParser};
use crate::rsa::{PrivateKey, Rng};
use crate::rtp::depacketize::Codec;
use crate::rtp::Depacketizer;
use crate::Error;

/// Command ids seen in captures.
pub const CMD_STREAM_REQ: u16 = 0x0000;
/// v99 (`0x63`) command id for TCP real-time preview (main/sub stream selected in body `[4..8]`).
pub const CMD_PREVIEW_TCP: u32 = 0x0003_0000;
/// v99 (`0x63`) command id for preview keepalive heartbeat sent on the media TCP socket.
pub const CMD_PREVIEW_HEARTBEAT: u32 = 0x0003_0006;
/// v99 (`0x63`) command id for PTZ control.
pub const CMD_PTZ: u32 = 0x0003_0200;
/// v99 (`0x63`) command id for `FindFile_V50` record search.
pub const CMD_FIND_FILES: u32 = 0x0011_1040;

/// Maximum RTP packets buffered while auto-detecting the video codec.
pub(crate) const MAX_SNIFF_PACKETS: usize = 128;

/// Hikvision stream type selector sent in the 44-byte preview request (`[36..40]` BE).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum StreamType {
    Main = 0,
    #[default]
    Sub = 1,
    Third = 2,
}

impl StreamType {
    pub const fn as_u32(self) -> u32 {
        self as u32
    }

    pub const fn from_u32(v: u32) -> Option<Self> {
        match v {
            0 => Some(StreamType::Main),
            1 => Some(StreamType::Sub),
            2 => Some(StreamType::Third),
            _ => None,
        }
    }

    pub const fn label(self) -> &'static str {
        match self {
            StreamType::Main => "Main",
            StreamType::Sub => "Sub",
            StreamType::Third => "Third",
        }
    }
}

impl std::fmt::Display for StreamType {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.label())
    }
}

/// Shared C1/S1/C2/S2 login handshake over an already-connected TCP stream.
pub(crate) fn perform_login_on_stream(
    stream: &mut TcpStream,
    pending: &mut Vec<u8>,
    user: &str,
    password: &str,
    options: &LoginOptions,
) -> Result<(V99SessionAuth, LoginResult, Vec<u8>), Error> {
    let mut rng = Rng::from_entropy();
    let key = PrivateKey::generate(1024, &mut rng);

    // --- C1: username + public key
    let c1 = build_c1(user, &key.public_der())?;
    stream.write_all(&c1)?;

    // --- S1: encrypted session random + per-user salt
    // Note: Real Hikvision NVRs return status `0x0100_0063` (16777315) on a valid
    // S1 challenge along with the 192-byte body (128B RSA blob + 64B salt), while
    // C1 rejections (e.g. status 14 bad key, 0x99 locked out) carry an empty/short body.
    let s1 = read_frame_from_stream(stream, pending)?;
    if s1.header.family != Family::Reply {
        return Err(Error::Protocol("expected a reply to C1".into()));
    }
    if std::env::var("HIK_DEBUG").is_ok() {
        eprintln!(
            "S1 session=0x{:08x} status=0x{:08x} ({}) body_len={}",
            s1.header.session,
            s1.header.status,
            describe_status(s1.header.status),
            s1.body.len()
        );
    }
    if s1.body.len() < 128 + crate::proto::login::SALT_LEN {
        return Err(Error::Auth(format!(
            "C1 rejected: {}",
            format_login_error(&s1)
        )));
    }
    let s1_session = s1.header.session;
    let challenge = parse_s1(&s1, &key)?;
    let random_hex = challenge.random_hex.clone();

    // --- C2: credential block
    let c2 = build_c2_with_password(user, password, options, &challenge)?;
    if std::env::var("HIK_DEBUG").is_ok() {
        eprintln!(
            "C2 {}",
            c2.iter().map(|b| format!("{:02x}", b)).collect::<String>()
        );
    }
    stream.write_all(&c2)?;

    // --- S2: device info (status 1) or an error frame
    let s2 = read_frame_from_stream(stream, pending)?;
    if std::env::var("HIK_DEBUG").is_ok() {
        eprintln!(
            "S2 session=0x{:08x} status=0x{:08x} ({}) body_len={}",
            s2.header.session,
            s2.header.status,
            describe_status(s2.header.status),
            s2.body.len()
        );
    }
    if s2.header.status != 1 {
        return Err(Error::Auth(format_login_error(&s2)));
    }
    let login = parse_s2(&s2)?;
    let user_id = u32::from_be_bytes(login.session_token);
    let auth = V99SessionAuth::from_login(
        user_id,
        s1_session,
        s2.header.session,
        &random_hex,
        false,
    );
    Ok((auth, login, random_hex))
}

fn read_frame_from_stream(stream: &mut TcpStream, pending: &mut Vec<u8>) -> Result<Frame, Error> {
    loop {
        if let Some((frame, used)) = parse_frame(pending).map_err(Error::Io)? {
            pending.drain(..used);
            return Ok(frame);
        }
        let mut buf = [0u8; 8192];
        let n = stream.read(&mut buf)?;
        if n == 0 {
            return Err(Error::Protocol("connection closed by device".into()));
        }
        pending.extend_from_slice(&buf[..n]);
    }
}

pub struct Device {
    stream: TcpStream,
    /// session id from the first login reply header (`S1.header.session`)
    pub edge_session: u32,
    /// Full v99 (`0x63`) command authentication context derived from S1/S2.
    pub v99_auth: V99SessionAuth,
    pub login: LoginResult,
    /// received bytes not yet consumed
    pending: Vec<u8>,
    seq: u32,
    random_hex: Vec<u8>,
    pub codec: Option<Codec>,
}

impl Device {
    pub fn login(
        addr: &str,
        user: &str,
        password: &str,
        options: &LoginOptions,
    ) -> Result<Device, Error> {
        let stream = TcpStream::connect(addr)?;
        stream.set_nodelay(true)?;
        stream.set_read_timeout(Some(Duration::from_secs(10)))?;
        let mut dev = Device {
            stream,
            edge_session: 0,
            v99_auth: V99SessionAuth::from_login(0, 0, 0, &[], false),
            login: LoginResult::default(),
            pending: Vec::new(),
            seq: 0,
            random_hex: Vec::new(),
            codec: None,
        };
        dev.do_login(user, password, options)?;
        Ok(dev)
    }

    fn do_login(
        &mut self,
        user: &str,
        password: &str,
        options: &LoginOptions,
    ) -> Result<(), Error> {
        let (v99_auth, login, random_hex) =
            perform_login_on_stream(&mut self.stream, &mut self.pending, user, password, options)?;
        self.edge_session = v99_auth.s1_session;
        self.v99_auth = v99_auth;
        self.login = login;
        self.random_hex = random_hex;
        Ok(())
    }

    fn read_frame(&mut self) -> Result<Frame, Error> {
        read_frame_from_stream(&mut self.stream, &mut self.pending)
    }

    /// The 32 ASCII hex characters the device encrypted to us in S1.
    pub fn session_random(&self) -> Vec<u8> {
        self.random_hex.clone()
    }

    /// Session token used by follow-up connections (first 4 bytes of S2 body).
    pub fn token(&self) -> [u8; 4] {
        self.login.session_token
    }

    /// Kick off a preview/playback stream and return a reader over the media frames.
    pub fn open_stream(
        &mut self,
        channel: u32,
        stream_type: u32,
        codec: Option<Codec>,
    ) -> Result<MediaStream<'_>, Error> {
        let req = build_stream_request_v99(&self.v99_auth, channel, stream_type);
        self.stream.write_all(&req)?;
        Ok(MediaStream {
            dev: self,
            parser: StreamParser::new(),
            media_header: None,
            depack: codec.map(Depacketizer::new),
            codec,
            sniff_buf: Vec::new(),
            es: Vec::new(),
        })
    }

    /// PTZ control.  `command` uses the SDK numbering (21 = tilt up, 22 = tilt
    /// down, 23 = pan left, 24 = pan right, 25 = zoom in, 26 = zoom out …);
    /// `stop` releases the movement.
    ///
    /// The frame layout was captured from the vendor SDK:
    /// `hdr[12..16] = 00 03 02 00`, body = `channel be32 | command i32`
    /// (release is encoded as `-(command + 1)`).
    pub fn ptz(&mut self, channel: u32, command: u32, stop: bool) -> Result<Frame, Error> {
        let mut t = [0u8; 40];
        let hdr = build_v99_header(CMD_PTZ, 8, &self.v99_auth);
        t[..32].copy_from_slice(&hdr);
        t[32..36].copy_from_slice(&channel.to_be_bytes());
        let value: i32 = if stop {
            -((command as i32) + 1)
        } else {
            command as i32
        };
        t[36..40].copy_from_slice(&value.to_be_bytes());
        self.stream.write_all(&t)?;
        self.read_frame()
    }

    /// Record search.  `start`/`end` are `(year, month, day, hour, minute, second)`.
    ///
    /// The frame layout was captured from the vendor SDK (`FindFile_V50`):
    /// header `[12..16] = 00 11 10 40`, body = `channel be32 | … | 0xff | …`
    /// with two 6-field big-endian timestamps at body+36 and body+60.
    /// Returns the raw reply frame; the record list lives in the reply body.
    pub fn find_files(
        &mut self,
        channel: u32,
        start: [u32; 6],
        end: [u32; 6],
    ) -> Result<Frame, Error> {
        let mut t = [0u8; 180];
        let hdr = build_v99_header(CMD_FIND_FILES, 180 - 32, &self.v99_auth);
        t[..32].copy_from_slice(&hdr);
        // body
        t[32..36].copy_from_slice(&channel.to_be_bytes());
        t[40..44].copy_from_slice(&0xffu32.to_be_bytes()); // stream type: all
        for (i, v) in start.iter().enumerate() {
            t[68 + i * 4..72 + i * 4].copy_from_slice(&v.to_be_bytes());
        }
        for (i, v) in end.iter().enumerate() {
            t[92 + i * 4..96 + i * 4].copy_from_slice(&v.to_be_bytes());
        }
        self.stream.write_all(&t)?;
        self.read_frame()
    }

    /// Send a raw command frame and read one reply (used for search / PTZ).
    pub fn transact(&mut self, body: &[u8]) -> Result<Frame, Error> {
        self.seq = self.seq.wrapping_add(1);
        let mut frame = Vec::with_capacity(REQUEST_HDR_LEN + body.len());
        let hdr = request_header(CMD_STREAM_REQ, body.len(), 0x5a);
        frame.extend_from_slice(&hdr);
        frame.extend_from_slice(body);
        self.stream.write_all(&frame)?;
        self.read_frame()
    }
}

/// Build a signed 44-byte v99 (`0x63`) TCP real-time preview request.
///
/// Header `[8..12]` carries the 4-round AES-128 v99 command checksum computed
/// from `auth`; body is `channel (BE u32) | stream_type (BE u32) | 00 00 04 01`.
pub fn build_stream_request_v99(
    auth: &V99SessionAuth,
    channel: u32,
    stream_type: u32,
) -> Vec<u8> {
    let hdr = build_v99_header(CMD_PREVIEW_TCP, 12, auth);
    let mut out = Vec::with_capacity(44);
    out.extend_from_slice(&hdr);
    out.extend_from_slice(&channel.to_be_bytes());
    out.extend_from_slice(&stream_type.to_be_bytes());
    out.extend_from_slice(&[0x00, 0x00, 0x04, 0x01]);
    out
}

/// Build a signed 32-byte v99 (`0x63`) preview heartbeat (`cmd = 0x0003_0006`,
/// empty body) to keep a TCP media stream alive on the NVR.
pub fn build_preview_heartbeat(auth: &V99SessionAuth) -> [u8; 32] {
    build_v99_header(CMD_PREVIEW_HEARTBEAT, 0, auth)
}

/// Build the preview/playback request from the captured 44-byte template with a
/// caller-supplied `[8..12]` checksum word (low-level / test helper).
///
/// Prefer [`build_stream_request_v99`] when communicating with a real Hikvision
/// NVR so header `[8..12]` carries the authenticated v99 checksum.
pub fn build_stream_request(
    checksum_word: u32,
    token: [u8; 4],
    channel: u32,
    stream_type: u32,
) -> Vec<u8> {
    // template captured from `NET_DVR_RealPlay_V40` (TCP link mode), channel 33
    let mut t: [u8; 44] = [
        0x00, 0x00, 0x00, 0x2c, 0x63, 0x00, 0x00, 0x00, 0x44, 0xe1, 0xda, 0x57, 0x00, 0x03, 0x00,
        0x00, 0x01, 0x00, 0x00, 0x7f, 0x1a, 0xdb, 0xb8, 0x5b, 0xc8, 0x7f, 0x54, 0x03, 0xbc, 0x20,
        0x00, 0x00, 0x00, 0x00, 0x00, 0x21, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x04, 0x01,
    ];
    t[0..4].copy_from_slice(&(44u32).to_be_bytes());
    t[8..12].copy_from_slice(&checksum_word.to_be_bytes());
    t[20..24].copy_from_slice(&token);
    t[32..36].copy_from_slice(&channel.to_be_bytes());
    t[36..40].copy_from_slice(&stream_type.to_be_bytes());
    let _ = MAGIC;
    t.to_vec()
}

/// Streaming reader: turns device bytes into Annex-B elementary stream chunks.
pub struct MediaStream<'a> {
    dev: &'a mut Device,
    parser: StreamParser,
    media_header: Option<MediaInfo>,
    depack: Option<Depacketizer>,
    codec: Option<Codec>,
    sniff_buf: Vec<OwnedRtp>,
    es: Vec<u8>,
}

impl<'a> MediaStream<'a> {
    /// Codec sniffed from incoming RTP payloads (or explicitly supplied), once known.
    pub fn detect_codec(&self) -> Option<Codec> {
        self.codec.or(self.depack.as_ref().map(|d| d.codec()))
    }

    /// The `IMKH` media header sent at the start of the stream, once received.
    pub fn media_header(&self) -> Option<&MediaInfo> {
        self.media_header.as_ref()
    }

    /// Read more data and return the elementary-stream bytes produced so far.
    pub fn next_es(&mut self) -> Result<&[u8], Error> {
        self.es.clear();
        loop {
            let mut buf = [0u8; 16384];
            let n = self.dev.stream.read(&mut buf)?;
            if n == 0 {
                return Err(Error::Protocol("media connection closed".into()));
            }
            let mut events = Vec::new();
            self.parser.feed(&buf[..n], &mut events);
            for ev in events {
                match ev {
                    StreamEvent::MediaHeader(m) => {
                        self.media_header = Some(m);
                    }
                    StreamEvent::Rtp(p) => {
                        if !is_video_rtp_pt(p.payload_type) || p.payload.is_empty() {
                            continue;
                        }
                        if let Some(d) = self.depack.as_mut() {
                            d.push(&p.payload, &mut self.es);
                        } else {
                            let detected = Codec::sniff(&p.payload);
                            if self.sniff_buf.len() >= MAX_SNIFF_PACKETS {
                                self.sniff_buf.remove(0);
                            }
                            self.sniff_buf.push(p);
                            if let Some(c) = detected {
                                self.codec = Some(c);
                                self.dev.codec = Some(c);
                                let mut d = Depacketizer::new(c);
                                for buffered in self.sniff_buf.drain(..) {
                                    d.push(&buffered.payload, &mut self.es);
                                }
                                self.depack = Some(d);
                            }
                        }
                    }
                }
            }
            if !self.es.is_empty() {
                return Ok(&self.es);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn build_stream_request_matches_captured_template_and_substream_be() {
        let captured: [u8; 44] = [
            0x00, 0x00, 0x00, 0x2c, 0x63, 0x00, 0x00, 0x00, 0x44, 0xe1, 0xda, 0x57, 0x00, 0x03,
            0x00, 0x00, 0x01, 0x00, 0x00, 0x7f, 0x1a, 0xdb, 0xb8, 0x5b, 0xc8, 0x7f, 0x54, 0x03,
            0xbc, 0x20, 0x00, 0x00, 0x00, 0x00, 0x00, 0x21, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
            0x04, 0x01,
        ];
        let main_req = build_stream_request(
            0x44e1_da57,
            [0x1a, 0xdb, 0xb8, 0x5b],
            33,
            StreamType::Main.as_u32(),
        );
        assert_eq!(main_req.len(), 44);
        assert_eq!(main_req.as_slice(), &captured);

        let sub_req = build_stream_request(
            0x44e1_da57,
            [0x1a, 0xdb, 0xb8, 0x5b],
            48,
            StreamType::Sub.as_u32(),
        );
        assert_eq!(&sub_req[32..36], &[0x00, 0x00, 0x00, 0x30]);
        assert_eq!(&sub_req[36..40], &[0x00, 0x00, 0x00, 0x01]);
        assert_eq!(&sub_req[40..44], &[0x00, 0x00, 0x04, 0x01]);
    }

    #[test]
    fn stream_type_roundtrip_and_display() {
        assert_eq!(StreamType::from_u32(0), Some(StreamType::Main));
        assert_eq!(StreamType::from_u32(1), Some(StreamType::Sub));
        assert_eq!(StreamType::from_u32(2), Some(StreamType::Third));
        assert_eq!(StreamType::from_u32(3), None);
        assert_eq!(StreamType::Main.as_u32(), 0);
        assert_eq!(StreamType::Sub.as_u32(), 1);
        assert_eq!(StreamType::Third.as_u32(), 2);
        assert_eq!(format!("{}", StreamType::Main), "Main");
        assert_eq!(format!("{}", StreamType::Sub), "Sub");
        assert_eq!(format!("{}", StreamType::Third), "Third");
    }
}
