//! The login handshake (`cmd = 0x0105`).
//!
//! Wire flow, all of it observed from the vendor SDK against a real NVR:
//!
//! ```text
//! C1  header32 | bc 20 6f 00 | user[32] | 0[16] | rsa_pub_der[140]
//! S1  header16 | rsa_pkcs1v15(rsa_pub, random_hex32) [128] | salt_hex[64]
//! C2  header32 | bc 20 6f 00 | user_code[16] | 0[16] | password_proof[16]
//! S2  header16 | device info + session token
//! ```
//!
//! * `user_code` (called `Y1` in the notes) turned out to depend **only on the
//!   username** - it is constant for every password of the same account.
//! * `password_proof` (`Y2`) = `MD5(B' || MD5(A' || payload))` where
//!   `payload = hex(SHA256(username || salt || password))` and `A'/B'` are the
//!   session random XORed with `0x36`/`0x5c` — see [`crate::proto::usercode`].
//!   [`ProofScheme`] is kept only for experiments.

use crate::md5::{hex, md5, unhex};
use crate::proto::frame::{
    build_request, parse_frame, Frame, CMD_LOGIN, CLIENT_SESSION,
};
use crate::rsa::PrivateKey;
use crate::Error;

/// Body marker that precedes the credential fields.
pub const LOGIN_MARKER: [u8; 4] = [0xbc, 0x20, 0x6f, 0x00];

pub const USER_FIELD: usize = 32;
pub const SALT_LEN: usize = 64;

/// How to compute the 16-byte password proof block.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ProofScheme {
    /// `AES-128-ECB(key = random_bytes, password || random padding)`
    AesEcbRandom,
    /// `AES-128-ECB(key = md5(random_hex), password padded with zeroes)`
    AesEcbMd5Random,
    /// `AES-128-CBC(key = random_bytes, iv = 0, password padded)`
    AesCbcRandomZeroIv,
    /// `password ^ keystream derived from the random`
    XorKeystream,
    /// send an all-zero block (used to probe whether the device checks it)
    Zero,
    /// use a literal 16 bytes (replay/experiment)
    Literal([u8; 16]),
}

#[derive(Debug, Clone)]
pub struct LoginOptions {
    pub scheme: ProofScheme,
    /// override the per-user code instead of using [`known_user_code`]
    pub user_code: Option<[u8; 16]>,
}

impl Default for LoginOptions {
    fn default() -> Self {
        LoginOptions {
            scheme: ProofScheme::AesEcbRandom,
            user_code: None,
        }
    }
}

/// Values recovered so far for `user_code`.  The transform is still unknown, so
/// values observed from the vendor SDK are pinned here; unknowns yield `None`
/// and the caller can pass `LoginOptions::user_code`.
pub fn known_user_code(user: &str) -> Option<[u8; 16]> {
    let hexs = match user {
        "admin" => "6a423c496a3692549032d9ce4a68b9fc",
        _ => return None,
    };
    let v = unhex(hexs)?;
    let mut out = [0u8; 16];
    out.copy_from_slice(&v);
    Some(out)
}

/// Everything the proof function may need.
pub struct ProofContext<'a> {
    pub user: &'a str,
    pub password: &'a str,
    pub user_code: &'a [u8; 16],
    /// the 32 ascii hex characters the device encrypted to us
    pub random_hex: &'a [u8],
    /// the 64 ascii hex characters sent by the device
    pub salt_hex: &'a [u8],
}

impl<'a> ProofContext<'a> {
    pub fn random_bytes(&self) -> [u8; 16] {
        let mut out = [0u8; 16];
        if let Some(v) = unhex(&String::from_utf8_lossy(self.random_hex)) {
            if v.len() == 16 {
                out.copy_from_slice(&v);
            }
        }
        out
    }
    pub fn salt_bytes(&self) -> Vec<u8> {
        unhex(&String::from_utf8_lossy(self.salt_hex)).unwrap_or_default()
    }
}

/// Compute the password proof block for the configured scheme.
pub fn password_proof(scheme: &ProofScheme, ctx: &ProofContext<'_>) -> [u8; 16] {
    use aes::cipher::{BlockEncrypt, KeyInit};
    let pw = ctx.password.as_bytes();
    let mut block = [0u8; 16];
    let n = pw.len().min(16);
    block[..n].copy_from_slice(&pw[..n]);
    let key = ctx.random_bytes();
    match scheme {
        ProofScheme::Zero => [0u8; 16],
        ProofScheme::Literal(v) => *v,
        ProofScheme::XorKeystream => {
            // md5(pw) as a keystream seed mixed with the session random
            let ks = md5(&[pw, &key].concat());
            let mut out = [0u8; 16];
            for i in 0..16 {
                out[i] = block[i] ^ ks[i];
            }
            out
        }
        ProofScheme::AesEcbRandom => {
            let c = aes::Aes128::new((&key).into());
            let mut b = block.into();
            c.encrypt_block(&mut b);
            b.into()
        }
        ProofScheme::AesEcbMd5Random => {
            let k = md5(ctx.random_hex);
            let c = aes::Aes128::new((&k).into());
            let mut b = block.into();
            c.encrypt_block(&mut b);
            b.into()
        }
        ProofScheme::AesCbcRandomZeroIv => {
            let c = aes::Aes128::new((&key).into());
            let mut prev = [0u8; 16];
            let mut out = [0u8; 16];
            for i in 0..16 {
                prev[i] ^= block[i];
            }
            let mut b = prev.into();
            c.encrypt_block(&mut b);
            out.copy_from_slice(b.as_slice());
            out
        }
    }
}

/// The first client packet.
pub fn build_c1(user: &str, pubkey_der: &[u8]) -> Result<Vec<u8>, Error> {
    if pubkey_der.len() != 140 {
        return Err(Error::Protocol(format!(
            "device only accepts a 140-byte PKCS#1 public key, got {}",
            pubkey_der.len()
        )));
    }
    let mut body = Vec::with_capacity(4 + USER_FIELD + 16 + 140);
    body.extend_from_slice(&LOGIN_MARKER);
    let mut u = [0u8; USER_FIELD];
    let bytes = user.as_bytes();
    let n = bytes.len().min(USER_FIELD);
    u[..n].copy_from_slice(&bytes[..n]);
    body.extend_from_slice(&u);
    body.extend_from_slice(&[0u8; 16]);
    body.extend_from_slice(pubkey_der);
    Ok(build_request(CMD_LOGIN, CLIENT_SESSION, &body))
}

/// Parsed device reply to C1.
pub struct Challenge {
    pub random_hex: Vec<u8>,
    pub salt_hex: Vec<u8>,
    /// the whole S1 body (RSA blob + salt); the password proof reads a 64-byte
    /// window out of it
    pub body: Vec<u8>,
}

pub fn parse_s1(frame: &Frame, key: &PrivateKey) -> Result<Challenge, Error> {
    if frame.body.len() < 128 + SALT_LEN {
        return Err(Error::Protocol(format!(
            "login challenge too short: {}",
            frame.body.len()
        )));
    }
    let blob = &frame.body[..128];
    let salt = &frame.body[128..128 + SALT_LEN];
    if std::env::var("HIK_DEBUG").is_ok() {
        eprintln!(
            "S1 family={:?} hdrlen_src={:?} raw_len={} body={} blob={} raw0_24={:02x?}",
            frame.header.family,
            frame.header.len,
            frame.raw.len(),
            frame.body.len(),
            blob.len(),
            &frame.raw[..24.min(frame.raw.len())]
        );
    }
    let random = key
        .decrypt_pkcs1v15(blob)
        .ok_or_else(|| Error::Protocol("could not decrypt session random".into()))?;
    Ok(Challenge {
        random_hex: random,
        salt_hex: salt.to_vec(),
        body: frame.body.clone(),
    })
}

/// The second client packet: the credential block.
pub fn build_c2(
    user: &str,
    options: &LoginOptions,
    challenge: &Challenge,
) -> Result<Vec<u8>, Error> {
    let user_code = options
        .user_code
        .or_else(|| known_user_code(user))
        .ok_or_else(|| {
            Error::Auth(format!(
                "no user code known for {user:?}; pass LoginOptions::user_code"
            ))
        })?;
    let ctx = ProofContext {
        user,
        password: "",
        user_code: &user_code,
        random_hex: &challenge.random_hex,
        salt_hex: &challenge.salt_hex,
    };
    let proof = password_proof(&options.scheme, &ctx);
    let mut body = Vec::with_capacity(52);
    body.extend_from_slice(&LOGIN_MARKER);
    body.extend_from_slice(&user_code);
    body.extend_from_slice(&[0u8; 16]);
    body.extend_from_slice(&proof);
    Ok(build_request(CMD_LOGIN, CLIENT_SESSION, &body))
}

/// Build the credential block (C2) with the recovered algorithm:
/// `user_code = f(username)`, `proof = password_proof(username, password, s1_body)`.
pub fn build_c2_with_password(
    user: &str,
    password: &str,
    options: &LoginOptions,
    challenge: &Challenge,
) -> Result<Vec<u8>, Error> {
    // real algorithm: both blocks are bound to the session random
    let user_code = options.user_code.unwrap_or_else(|| {
        crate::proto::usercode::user_code_with_random(user, &challenge.random_hex)
    });
    let proof = crate::proto::usercode::password_proof(
        user,
        password,
        &challenge.body,
        &challenge.random_hex,
    )
    .ok_or_else(|| Error::Protocol("S1 body too short for the password proof".into()))?;
    let mut body = Vec::with_capacity(52);
    body.extend_from_slice(&LOGIN_MARKER);
    body.extend_from_slice(&user_code);
    body.extend_from_slice(&[0u8; 16]);
    body.extend_from_slice(&proof);
    Ok(build_request(CMD_LOGIN, CLIENT_SESSION, &body))
}

/// Device information returned on a successful login.
#[derive(Debug, Clone, Default)]
pub struct LoginResult {
    pub serial: String,
    pub analog_chan_num: u8,
    pub start_chan: u8,
    pub start_dchan: u8,
    pub ip_chan_num: u8,
    pub session_token: [u8; 4],
    pub raw: Vec<u8>,
}

impl LoginResult {
    /// Infer channel count from `ip_chan_num` (if populated) or common Hikvision
    /// NVR/DVR serial prefixes such as `DS-7832`, `DS-7816`, `DS-7808`, `DS-7804`,
    /// `DS-8632`, `DS-9664`, `DS-96128`, `iDS-7732`, etc.
    pub fn inferred_channel_count(&self) -> Option<u32> {
        if self.ip_chan_num > 0 {
            return Some(self.ip_chan_num as u32);
        }
        infer_channels_from_serial(&self.serial)
    }

    /// Default starting IP channel number (`start_dchan` if non-zero, otherwise 33
    /// which is Hikvision's standard first IP channel on NVRs).
    pub fn default_start_channel(&self) -> u32 {
        if self.start_dchan != 0 {
            self.start_dchan as u32
        } else {
            33
        }
    }
}

fn infer_channels_from_serial(serial: &str) -> Option<u32> {
    let upper = serial.to_ascii_uppercase();
    let idx = upper.find("DS-")?;
    let after = &upper[idx + 3..];
    let digits: String = after.chars().take_while(|c| c.is_ascii_digit()).collect();
    // Hikvision NVR/DVR model numbers start with series 7x/8x/9x followed by
    // 2-digit (04/08/16/24/32/64) or 3-digit (128/256) channel count.
    if digits.len() == 4 {
        let first = digits.as_bytes()[0];
        if matches!(first, b'7' | b'8' | b'9') {
            let count: u32 = digits[2..4].parse().ok()?;
            if matches!(count, 4 | 8 | 16 | 24 | 32 | 64) {
                return Some(count);
            }
        }
    } else if digits.len() == 5 {
        let first = digits.as_bytes()[0];
        if matches!(first, b'7' | b'8' | b'9') {
            let count: u32 = digits[2..5].parse().ok()?;
            if matches!(count, 128 | 256) {
                return Some(count);
            }
        }
    }
    None
}

/// Parse the S2 frame (device info + session token used by later connections).
pub fn parse_s2(frame: &Frame) -> Result<LoginResult, Error> {
    let body = &frame.body;
    if body.len() < 4 {
        return Err(Error::Protocol("login reply too short".into()));
    }
    let mut token = [0u8; 4];
    token.copy_from_slice(&body[..4]);
    // serial number is the first printable NUL terminated run after the token
    let mut serial = String::new();
    let mut start = None;
    for (i, b) in body.iter().enumerate().skip(4) {
        if b.is_ascii_alphanumeric() || *b == b'-' || *b == b'(' || *b == b')' || *b == b'/' {
            if start.is_none() {
                start = Some(i);
            }
        } else if let Some(s) = start {
            if i - s > 8 {
                serial = String::from_utf8_lossy(&body[s..i]).to_string();
                break;
            }
            start = None;
        }
    }
    // S2 body layout (from NET_DVR_DEVICEINFO_V30 wire framing):
    // [53]=byChanNum (analog), [54]=byStartChan, [70]=byStartDChan, [78]=byIPChanNum
    let analog_chan_num = body.get(53).copied().unwrap_or(0);
    let start_chan = body.get(54).copied().unwrap_or(0);
    let start_dchan = body.get(70).copied().unwrap_or(0);
    let ip_chan_num = body.get(78).copied().unwrap_or(0);
    Ok(LoginResult {
        serial,
        analog_chan_num,
        start_chan,
        start_dchan,
        ip_chan_num,
        session_token: token,
        raw: body.clone(),
    })
}

/// Convenience: read one frame and make sure it is a login reply with a body.
pub fn expect_reply(buf: &[u8]) -> Result<Option<(Frame, usize)>, Error> {
    let parsed = parse_frame(buf).map_err(Error::Io)?;
    Ok(parsed)
}

/// Structured login failure details extracted from a non-OK S1/S2 reply frame.
///
/// Modern Hikvision firmware returns a 108-byte (`16B` header + `92B` body)
/// magicless reply on wrong password (`status = 3`) or lockout (`status = 0x99`):
/// when `body[0x56] & 0x04 != 0`, `body[0x57]` holds remaining retry attempts
/// and `body[0x58..0x5c]` holds remaining lockout seconds.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LoginFailureInfo {
    pub status: u32,
    pub retry_times_left: Option<u8>,
    pub lock_seconds_left: Option<u32>,
}

/// Extract login failure details (status, remaining retries, lockout duration)
/// from a device reply frame.
pub fn parse_login_failure(frame: &Frame) -> LoginFailureInfo {
    let status = frame.header.status;
    let mut retry_times_left = None;
    let mut lock_seconds_left = None;
    if (status == 3 || status == 0x99)
        && frame.body.len() >= 92
        && (frame.body[0x56] & 0x04) != 0
    {
        retry_times_left = Some(frame.body[0x57]);
        let raw_le = u32::from_le_bytes([
            frame.body[0x58],
            frame.body[0x59],
            frame.body[0x5a],
            frame.body[0x5b],
        ]);
        let raw_be = u32::from_be_bytes([
            frame.body[0x58],
            frame.body[0x59],
            frame.body[0x5a],
            frame.body[0x5b],
        ]);
        let secs = if raw_be > 86_400 && raw_le <= 86_400 {
            raw_le
        } else {
            raw_be
        };
        if secs > 0 {
            lock_seconds_left = Some(secs);
        }
    }
    LoginFailureInfo {
        status,
        retry_times_left,
        lock_seconds_left,
    }
}

/// Format a clear, human-readable authentication failure message from a reply frame.
pub fn format_login_error(frame: &Frame) -> String {
    let info = parse_login_failure(frame);
    let desc = describe_status(info.status);
    let mut msg = format!("device returned status {} (0x{:08x}: {})", info.status, info.status, desc);
    match (info.retry_times_left, info.lock_seconds_left) {
        (Some(retries), Some(secs)) => {
            msg.push_str(&format!(
                " [remaining attempts: {retries}, lock remaining: {secs}s]"
            ));
        }
        (Some(retries), None) => {
            msg.push_str(&format!(" [remaining attempts: {retries}]"));
        }
        (None, Some(secs)) => {
            msg.push_str(&format!(" [lock remaining: {secs}s]"));
        }
        (None, None) => {}
    }
    msg
}

/// Human readable meaning of the small device error codes seen on login.
pub fn describe_status(status: u32) -> &'static str {
    match status {
        1 => "ok",
        2 => "already logged in / session busy",
        3 => "wrong username or password",
        4 => "channel error",
        7 => "command not supported",
        10 => "device timed out processing the command",
        12 => "wrong command sequence",
        13 => "no authority (the account lacks permission for this operation)",
        23 => "operation not supported by this channel",
        14 => "bad request (public key rejected: use the 140-byte PKCS#1 form)",
        0x1e => "invalid session token / user id",
        0x97 => "invalid communication (v99 command header check [8..12] rejected)",
        0x99 => "account locked (too many failed attempts)",
        0x0100_0063 => "challenge issued (continue with C2)",
        _ => "unknown",
    }
}

/// Full password proof per the recovered algorithm (see `proto::usercode`).
pub fn real_password_proof(
    username: &str,
    password: &str,
    s1_body: &[u8],
    random_hex: &[u8],
) -> Option<[u8; 16]> {
    crate::proto::usercode::password_proof(username, password, s1_body, random_hex)
}

/// Hashes the protocol uses for logging/debugging in our tools.
pub fn proof_debug(scheme: &ProofScheme, ctx: &ProofContext<'_>, proof: &[u8; 16]) -> String {
    format!(
        "scheme={:?} user={} rand={} salt={} proof={}",
        scheme,
        ctx.user,
        String::from_utf8_lossy(ctx.random_hex),
        hex(&ctx.salt_bytes()),
        hex(proof)
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::proto::frame::{Family, REPLY_HDR_LEN};
    use crate::rsa::Rng;

    #[test]
    fn c1_layout_matches_capture_prefix() {
        let mut rng = Rng::from_entropy();
        let key = PrivateKey::generate(1024, &mut rng);
        let c1 = build_c1("admin", &key.public_der()).unwrap();
        assert_eq!(c1.len(), 224);
        assert_eq!(&c1[..4], &(224u32).to_be_bytes());
        assert_eq!(&c1[4..8], &[0x5a, 0, 0, 0]);
        assert_eq!(&c1[16..20], &[0x05, 0x01, 0x3d, 0x4b]);
        assert_eq!(&c1[32..36], &LOGIN_MARKER);
        assert_eq!(&c1[36..41], b"admin");
        assert_eq!(&c1[68..84], &[0u8; 16]);
        assert_eq!(c1[84..].len(), 140);
    }

    #[test]
    fn c2_layout_is_84_bytes() {
        let rand = b"000102030405060708090a0b0c0d0e0f";
        let challenge = Challenge {
            random_hex: rand.to_vec(),
            salt_hex: vec![b'0'; 64],
            body: {
                let mut b = vec![0u8; 192];
                b[128..192].copy_from_slice(&[b'0'; 64]);
                b
            },
        };
        let opts = LoginOptions::default();
        let c2 = build_c2_with_password("admin", "secret123", &opts, &challenge).unwrap();
        assert_eq!(c2.len(), 84);
        assert_eq!(&c2[32..36], &LOGIN_MARKER);
        assert_eq!(
            &c2[36..52],
            &crate::proto::usercode::user_code_with_random("admin", rand)
        );
        assert_eq!(&c2[52..68], &[0u8; 16]);
    }

    #[test]
    fn s1_parse_roundtrip() {
        let mut rng = Rng::from_entropy();
        let key = PrivateKey::generate(1024, &mut rng);
        let random = b"fac5cd84bdb87f220a339e542fdc9d46";
        let blob = key.encrypt_pkcs1v15(random, &mut rng);
        let mut body = blob.clone();
        body.extend_from_slice(&[b'a'; 64]);
        let frame = Frame {
            header: crate::proto::frame::Header {
                family: Family::Reply,
                len: (REPLY_HDR_LEN + body.len()) as u32,
                session: 1,
                status: 1,
                flags2: 0,
                cmd: CMD_LOGIN,
                magic: crate::proto::frame::MAGIC,
            },
            body: body.clone(),
            raw: body,
        };
        let ch = parse_s1(&frame, &key).unwrap();
        assert_eq!(ch.random_hex, random);
        assert_eq!(ch.salt_hex.len(), 64);
    }

    #[test]
    fn login_result_infers_nvr_channels_and_start_channel() {
        let cases = [
            ("DS-7832N-K21620200101AAWR12345678WCVU", Some(32)),
            ("DS-7816N-F2", Some(16)),
            ("DS-7808N-K1", Some(8)),
            ("DS-7804N-F1", Some(4)),
            ("DS-8632N-I8", Some(32)),
            ("DS-9664N-I8", Some(64)),
            ("DS-96128N-I16", Some(128)),
            ("iDS-7732NXI-I4/16P/S", Some(32)),
            ("DS-7832N-MOCK(DEMO)0001", Some(32)),
            ("DS-2CD2142FWD-I", None),
            ("", None),
        ];
        for (serial, expected) in cases {
            let r = LoginResult {
                serial: serial.to_string(),
                ..Default::default()
            };
            assert_eq!(r.inferred_channel_count(), expected, "serial={serial}");
            assert_eq!(r.default_start_channel(), 33);
        }

        let explicit = LoginResult {
            serial: "DS-7808N".to_string(),
            start_dchan: 1,
            ip_chan_num: 24,
            ..Default::default()
        };
        assert_eq!(explicit.inferred_channel_count(), Some(24));
        assert_eq!(explicit.default_start_channel(), 1);
    }

    #[test]
    fn parse_and_format_magicless_wrong_password_and_lockout_replies() {
        use crate::proto::frame::parse_frame;

        // 1. Exact 108-byte magicless wrong-password reply with zeroed body (no retry flag)
        let mut raw = vec![0u8; 108];
        raw[..16].copy_from_slice(&[
            0x00, 0x00, 0x00, 0x6c, 0x00, 0x00, 0x00, 0x00,
            0x00, 0x00, 0x00, 0x03, 0x00, 0x00, 0x00, 0x00,
        ]);
        let (frame, _) = parse_frame(&raw).unwrap().unwrap();
        let info = parse_login_failure(&frame);
        assert_eq!(
            info,
            LoginFailureInfo {
                status: 3,
                retry_times_left: None,
                lock_seconds_left: None,
            }
        );
        let msg = format_login_error(&frame);
        assert!(msg.contains("status 3"), "msg={msg}");
        assert!(msg.contains("wrong username or password"), "msg={msg}");

        // 2. Wrong password with remaining retry attempts flag (body[0x56] & 0x04 != 0)
        raw[16 + 0x56] = 0x04;
        raw[16 + 0x57] = 5;
        let (frame2, _) = parse_frame(&raw).unwrap().unwrap();
        let info2 = parse_login_failure(&frame2);
        assert_eq!(info2.retry_times_left, Some(5));
        assert_eq!(info2.lock_seconds_left, None);
        let msg2 = format_login_error(&frame2);
        assert!(msg2.contains("remaining attempts: 5"), "msg2={msg2}");

        // 3. Account locked (status = 0x99) with BE lockout seconds (1800s = 30 min)
        raw[8..12].copy_from_slice(&0x99u32.to_be_bytes());
        raw[16 + 0x57] = 0;
        raw[16 + 0x58..16 + 0x5c].copy_from_slice(&1800u32.to_be_bytes());
        let (frame3, _) = parse_frame(&raw).unwrap().unwrap();
        let info3 = parse_login_failure(&frame3);
        assert_eq!(info3.status, 0x99);
        assert_eq!(info3.retry_times_left, Some(0));
        assert_eq!(info3.lock_seconds_left, Some(1800));
        let msg3 = format_login_error(&frame3);
        assert!(msg3.contains("account locked"), "msg3={msg3}");
        assert!(msg3.contains("lock remaining: 1800s"), "msg3={msg3}");
    }
}
