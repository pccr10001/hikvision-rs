//! Packet framing for the Hikvision private protocol on TCP/8000.
//!
//! Everything observed on the wire is a length-prefixed record:
//!
//! ```text
//! +--------+--------+--------+--------+--------- ... ---------+
//! | u32 BE length   | u32 BE session  | header fields | body  |
//! +--------+--------+--------+--------+--------- ... ---------+
//! ```
//!
//! Two header shapes were observed:
//!
//! * **request/session header** (used by login C1/C2 and by command packets)
//!   ```text
//!   0  u32  length
//!   4  u32  session id (client picks 0x5a)
//!   8  u32  flags (0)
//!   12 u32  0x0000_0100
//!   16 u16  command          (0x0105 = login)
//!   18 u16  0x4b3d           constant framing magic
//!   20 u32  0x0000_0101
//!   24 u32  0x0354_7fc8      constant
//!   28 u8   0xbc, 0x20       constant
//!   30 u16  variant          (0x006f for login, 0x0000 for stream request)
//!   32 ...  body
//!   ```
//!
//! * **reply header** (16 bytes)
//!   ```text
//!   0  u32  length
//!   4  u32  session id
//!   8  u32  status/flags
//!   12 u16  command echo
//!   14 u16  0x4b3d
//!   16 ...  body
//!   ```
//!
//! The framing layer is deliberately dumb: it only splits on the big-endian
//! length and validates the magic.  Semantics live in the protocol modules.

use std::io;

pub const MAGIC: u16 = 0x4b3d;
pub const CMD_LOGIN: u16 = 0x0105;
/// constant found at offset 24 in every request header
pub const TS_CONST: u32 = 0x0354_7fc8;
pub const VARIANT_LOGIN: u16 = 0x006f;
pub const VARIANT_STREAM: u16 = 0x0000;

pub const REQUEST_HDR_LEN: usize = 32;
pub const REPLY_HDR_LEN: usize = 16;

/// Default client session id observed from the vendor SDK.
pub const CLIENT_SESSION: u32 = 0x5a;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Family {
    Request,
    Reply,
}

#[derive(Debug, Clone)]
pub struct Header {
    pub family: Family,
    pub len: u32,
    /// session id (request) / reply session id
    pub session: u32,
    /// request: flags (usually 0); reply: status word
    pub status: u32,
    /// request: [12..16] as u32 (0x100 for login)
    pub flags2: u32,
    pub cmd: u16,
    pub magic: u16,
}

#[derive(Debug, Clone)]
pub struct Frame {
    pub header: Header,
    /// payload after the fixed header
    pub body: Vec<u8>,
    /// raw bytes of the whole frame (length prefix included)
    pub raw: Vec<u8>,
}

impl Frame {
    pub fn is_ok(&self) -> bool {
        // Successful replies carry status 1 for the login handshake and the
        // device info frame; error frames carry a small positive code.
        self.header.status != 0 && self.header.status < 0x100
    }

    /// device level error code for a reply frame (0 when the frame looks fine)
    pub fn device_error(&self) -> u32 {
        match self.header.family {
            Family::Reply => self.header.status,
            Family::Request => 0,
        }
    }
}

/// Build the 32-byte request header observed from the vendor SDK.
///
/// ```text
/// 0  u32 BE total length
/// 4  u32 LE session (0x5a)
/// 8  u32   0
/// 12 u32 LE 0x0000_0100
/// 16 u16 LE command
/// 18 u16 LE 0x4b3d
/// 20 u32 BE 0x0000_0101
/// 24 u32 BE 0x0100_007f   (constant, looks like a client address marker)
/// 28 u32 BE 0x0354_7fc8   (constant)
/// ```
pub fn request_header(cmd: u16, body_len: usize, session: u32) -> [u8; REQUEST_HDR_LEN] {
    let total = (REQUEST_HDR_LEN + body_len) as u32;
    let mut h = [0u8; REQUEST_HDR_LEN];
    h[0..4].copy_from_slice(&total.to_be_bytes());
    h[4..8].copy_from_slice(&session.to_le_bytes());
    h[8..12].copy_from_slice(&0u32.to_be_bytes());
    h[12..16].copy_from_slice(&0x0000_0100u32.to_le_bytes());
    h[16..18].copy_from_slice(&cmd.to_le_bytes());
    h[18..20].copy_from_slice(&MAGIC.to_le_bytes());
    h[20..24].copy_from_slice(&0x0000_0101u32.to_be_bytes());
    h[24..28].copy_from_slice(&0x0100_007fu32.to_be_bytes());
    h[28..32].copy_from_slice(&TS_CONST.to_le_bytes());
    h
}

/// Serialise a request frame: header + body.
pub fn build_request(cmd: u16, session: u32, body: &[u8]) -> Vec<u8> {
    let h = request_header(cmd, body.len(), session);
    let mut out = Vec::with_capacity(REQUEST_HDR_LEN + body.len());
    out.extend_from_slice(&h);
    out.extend_from_slice(body);
    out
}

/// Parse one frame from `buf`.  Returns `Ok(None)` when more bytes are needed.
pub fn parse_frame(buf: &[u8]) -> io::Result<Option<(Frame, usize)>> {
    if buf.len() < 4 {
        return Ok(None);
    }
    let len = u32::from_be_bytes([buf[0], buf[1], buf[2], buf[3]]) as usize;
    if len < REPLY_HDR_LEN {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("frame length {len} below minimum"),
        ));
    }
    if len > 8 * 1024 * 1024 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("frame length {len} too large"),
        ));
    }
    if buf.len() < len {
        return Ok(None);
    }
    let raw = buf[..len].to_vec();
    // Identify the family by looking at the magic position.
    // Check reply magic ([14..16]) first: on a Request frame [12..16] holds flags2
    // (0x0000_0100, never 0x4b3d), whereas on an S1 Reply frame [18..20] falls
    // inside random RSA ciphertext and has a 1-in-65536 chance of matching MAGIC.
    //
    // Modern Hikvision firmware also emits magicless 16-byte Reply headers
    // (`[12..16] == [0, 0, 0, 0]`, non-zero status at `[8..12]`) on login failure
    // (e.g. `len = 108`, `status = 3` wrong password, or `status = 0x99` locked out)
    // and on v99 command error replies (`len = 16`, `status = 0x1e` / `0x97`).
    let (family, hdr_len, magic) = {
        let rep_magic = u16::from_le_bytes([raw[14], raw[15]]);
        let req_magic = if raw.len() >= 20 {
            u16::from_le_bytes([raw[18], raw[19]])
        } else {
            0
        };
        let status_word = u32::from_be_bytes([raw[8], raw[9], raw[10], raw[11]]);
        if rep_magic == MAGIC {
            (Family::Reply, REPLY_HDR_LEN, MAGIC)
        } else if raw[12..16] == [0, 0, 0, 0] && status_word != 0 {
            // Magicless 16-byte error reply; checked before req_magic because
            // Request headers always have status_word == 0 and flags2 != 0,
            // whereas body bytes [2..4] of a magicless Reply could coincidentally
            // match MAGIC (0x3d 0x4b).
            (Family::Reply, REPLY_HDR_LEN, 0)
        } else if req_magic == MAGIC {
            (Family::Request, REQUEST_HDR_LEN, MAGIC)
        } else {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!(
                    "no framing magic at either header position (len {} first {:02x?})",
                    raw.len(),
                    &raw[..16.min(raw.len())]
                ),
            ));
        }
    };
    let header = match family {
        Family::Request => Header {
            family,
            len: len as u32,
            session: u32::from_be_bytes([raw[4], raw[5], raw[6], raw[7]]),
            status: 0,
            flags2: u32::from_be_bytes([raw[12], raw[13], raw[14], raw[15]]),
            cmd: u16::from_le_bytes([raw[16], raw[17]]),
            magic,
        },
        Family::Reply => Header {
            family,
            len: len as u32,
            session: u32::from_be_bytes([raw[4], raw[5], raw[6], raw[7]]),
            status: u32::from_be_bytes([raw[8], raw[9], raw[10], raw[11]]),
            flags2: 0,
            cmd: u16::from_le_bytes([raw[12], raw[13]]),
            magic,
        },
    };
    let body = raw[hdr_len..].to_vec();
    Ok(Some((Frame { header, body, raw }, len)))
}

/// Incremental frame reader over any `Read`.
pub struct FrameReader<R: io::Read> {
    inner: R,
    buf: Vec<u8>,
}

impl<R: io::Read> FrameReader<R> {
    pub fn new(inner: R) -> Self {
        FrameReader {
            inner,
            buf: Vec::with_capacity(64 * 1024),
        }
    }

    pub fn read_frame(&mut self) -> io::Result<Option<Frame>> {
        loop {
            if let Some((f, used)) = parse_frame(&self.buf)? {
                self.buf.drain(..used);
                return Ok(Some(f));
            }
            let mut tmp = [0u8; 8192];
            let n = self.inner.read(&mut tmp)?;
            if n == 0 {
                if self.buf.is_empty() {
                    return Ok(None);
                }
                return Err(io::Error::new(
                    io::ErrorKind::UnexpectedEof,
                    "stream ended mid-frame",
                ));
            }
            self.buf.extend_from_slice(&tmp[..n]);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// header bytes copied verbatim from a captured SDK login request
    const CAPTURED_C1: &str = "000000e05a000000000000000001000005013d4b000001010100007fc87f5403";

    #[test]
    fn request_header_matches_capture() {
        let expect = CAPTURED_C1.to_string();
        let got = hex_str(&request_header(CMD_LOGIN, 192, CLIENT_SESSION));
        for (i, (a, b)) in got.as_bytes().chunks(2).zip(expect.as_bytes().chunks(2)).enumerate() {
            if a != b {
                panic!(
                    "byte {i} differs: generated {} expected {}",
                    String::from_utf8_lossy(a),
                    String::from_utf8_lossy(b)
                );
            }
        }
        assert_eq!(got.len(), expect.len(), "header length");
    }

    fn hex_str(b: &[u8]) -> String {
        b.iter().map(|x| format!("{:02x}", x)).collect()
    }

    #[test]
    fn round_trip_request() {
        let body = vec![7u8; 100];
        let raw = build_request(CMD_LOGIN, CLIENT_SESSION, &body);
        let (f, used) = parse_frame(&raw).unwrap().unwrap();
        assert_eq!(used, raw.len());
        assert_eq!(f.header.family, Family::Request);
        assert_eq!(f.header.cmd, CMD_LOGIN);
        assert_eq!(f.body.len(), 100);
    }

    #[test]
    fn reply_header_parses() {
        // 16-byte reply header captured from the device
        let mut raw = vec![0u8; 16];
        raw[0..4].copy_from_slice(&(16u32).to_be_bytes());
        raw[4..8].copy_from_slice(&0x0100_0063u32.to_be_bytes());
        raw[8..12].copy_from_slice(&1u32.to_be_bytes());
        raw[12..14].copy_from_slice(&CMD_LOGIN.to_le_bytes());
        raw[14..16].copy_from_slice(&MAGIC.to_le_bytes());
        let (f, _) = parse_frame(&raw).unwrap().unwrap();
        assert_eq!(f.header.family, Family::Reply);
        assert_eq!(f.header.cmd, CMD_LOGIN);
        assert_eq!(f.header.status, 1);
    }

    #[test]
    fn magicless_wrong_password_reply_parses() {
        // Exact 16-byte header captured on real Hikvision NVR when password is wrong:
        // len = 108 (0x6c), session = 0, status = 3, reserved/magic = 0.
        let mut raw = vec![0u8; 108];
        raw[..16].copy_from_slice(&[
            0x00, 0x00, 0x00, 0x6c, 0x00, 0x00, 0x00, 0x00,
            0x00, 0x00, 0x00, 0x03, 0x00, 0x00, 0x00, 0x00,
        ]);
        // Even if body[2..4] (raw[18..20]) coincidentally equals MAGIC,
        // it must still parse as Family::Reply, not Family::Request.
        raw[18..20].copy_from_slice(&MAGIC.to_le_bytes());

        let (f, used) = parse_frame(&raw).unwrap().unwrap();
        assert_eq!(used, 108);
        assert_eq!(f.header.family, Family::Reply);
        assert_eq!(f.header.session, 0);
        assert_eq!(f.header.status, 3);
        assert_eq!(f.header.cmd, 0);
        assert_eq!(f.header.magic, 0);
        assert_eq!(f.body.len(), 92);
    }

    #[test]
    fn magicless_zero_status_frame_rejected() {
        let mut raw = vec![0u8; 16];
        raw[0..4].copy_from_slice(&(16u32).to_be_bytes());
        // status == 0 and [12..16] == 0: must NOT be accepted as a valid frame
        let err = parse_frame(&raw).unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::InvalidData);
    }
}
