//! Hikvision v99 (`0x63`) command header authentication checksum.
//!
//! Every post-login TCP/8000 v99 command packet carries a 32-byte header:
//!
//! ```text
//!  0..4   u32 BE  total packet length (32 + body_len)
//!  4..8   bytes   [0x63, 0x00, 0x00, 0x00]   (protocol version 99)
//!  8..12  u32 BE  v99 command checksum       (this module)
//! 12..16  u32 BE  command id                 (e.g. 0x0003_0000 preview main TCP,
//!                                                  0x0013_0000 preview sub TCP,
//!                                                  0x0003_0006 preview heartbeat)
//! 16..20  bytes   client IPv4 marker         (default 01 00 00 7f)
//! 20..24  u32 BE  user_id / session_token    (S2 body [0..4])
//! 24..30  bytes   client 6-byte MAC          (default c8 7f 54 03 bc 20)
//! 30..32  u16 BE  reserved / flags           (0x0000)
//! ```
//!
//! The checksum at `[8..12]` binds `(user_id, s2_session, cmd, client_mac,
//! session_random[0..16], server_tick)` using 4-round AES-128-ECB (FIPS-197
//! key schedule and round functions truncated to `Nr = 4` rounds), folding the
//! 16-byte ciphertext into 4 bytes via column XOR and adding the estimated
//! device clock tick (`s1_session + elapsed`).
//!
//! If the checksum does not match, the NVR rejects the command with a 16-byte
//! error frame carrying status `0x97` (`151`, `NET_DVR_INVALID_COMMUNICATION`).

use std::time::Instant;

/// Default client IPv4 bytes matching the C1/C2 login headers (`127.0.0.1` in LE/reversed order).
pub const DEFAULT_CLIENT_IP: [u8; 4] = [0x01, 0x00, 0x00, 0x7f];

/// Default 6-byte client MAC matching the C1/C2 login headers (`c8:7f:54:03:bc:20`).
pub const DEFAULT_CLIENT_MAC: [u8; 6] = [0xc8, 0x7f, 0x54, 0x03, 0xbc, 0x20];

/// Fallback AES-128 key used by the protocol if no session key is provided.
pub const DEFAULT_FALLBACK_KEY: [u8; 16] = [
    0x6a, 0x78, 0xa3, 0x61, 0x1f, 0x6e, 0xb5, 0x67, 0xad, 0x7a, 0xfe, 0x68, 0xca, 0x6f, 0xce, 0x64,
];

/// v99 protocol byte placed at header offset 4.
pub const V99_PROTO_VERSION: u8 = 0x63;

/// Per-login authentication state required to sign v99 (`0x63`) command headers.
#[derive(Debug, Clone)]
pub struct V99SessionAuth {
    /// Authenticated user id (`u32::from_be_bytes(S2.body[0..4])`).
    pub user_id: u32,
    /// Base device tick returned in `S1.header.session` (`S1[4..8]`).
    pub s1_session: u32,
    /// Session nonce returned in `S2.header.session` (`S2[4..8]`).
    pub s2_session: u32,
    /// 16-byte AES-128 key taken from the first 16 ASCII bytes of the
    /// RSA-decrypted S1 challenge random string `R`.
    pub aes_key: [u8; 16],
    /// 4-byte client IP marker placed at header `[16..20]`.
    pub client_ip: [u8; 4],
    /// 6-byte client MAC placed at header `[24..30]` and mixed into the checksum.
    pub client_mac: [u8; 6],
    /// Monotonic local instant recorded when the login completed.
    pub login_instant: Instant,
    /// Whether the device clock tick advances in milliseconds (`true`) or seconds (`false`).
    pub ms_tick: bool,
}

impl V99SessionAuth {
    /// Construct session auth state from login outputs.
    pub fn from_login(
        user_id: u32,
        s1_session: u32,
        s2_session: u32,
        random_hex: &[u8],
        ms_tick: bool,
    ) -> Self {
        let mut aes_key = DEFAULT_FALLBACK_KEY;
        if random_hex.len() >= 16 {
            aes_key.copy_from_slice(&random_hex[..16]);
        }
        Self {
            user_id,
            s1_session,
            s2_session,
            aes_key,
            client_ip: DEFAULT_CLIENT_IP,
            client_mac: DEFAULT_CLIENT_MAC,
            login_instant: Instant::now(),
            ms_tick,
        }
    }

    /// Estimate the current device tick based on elapsed time since login.
    pub fn current_server_tick(&self) -> u32 {
        let elapsed = self.login_instant.elapsed();
        let delta = if self.ms_tick {
            elapsed.as_millis() as u32
        } else {
            elapsed.as_secs() as u32
        };
        self.s1_session.wrapping_add(delta)
    }

    /// Compute the v99 header `[8..12]` checksum (host-order `u32`) for `cmd` at the current time.
    pub fn command_checksum(&self, cmd: u32) -> u32 {
        v99_command_checksum(
            self.user_id,
            self.s2_session,
            cmd,
            self.client_mac,
            self.aes_key,
            self.current_server_tick(),
        )
    }

    /// Compute the v99 header `[8..12]` checksum with an explicit `server_tick` (deterministic).
    pub fn command_checksum_at(&self, cmd: u32, server_tick: u32) -> u32 {
        v99_command_checksum(
            self.user_id,
            self.s2_session,
            cmd,
            self.client_mac,
            self.aes_key,
            server_tick,
        )
    }

    /// Session token bytes in wire big-endian order (`[20..24]`).
    pub fn token_bytes(&self) -> [u8; 4] {
        self.user_id.to_be_bytes()
    }
}

/// Build a signed 32-byte v99 (`0x63`) command header.
pub fn build_v99_header(cmd: u32, body_len: usize, auth: &V99SessionAuth) -> [u8; 32] {
    build_v99_header_at(cmd, body_len, auth, auth.current_server_tick())
}

/// Build a signed 32-byte v99 (`0x63`) command header using an explicit `server_tick`.
pub fn build_v99_header_at(
    cmd: u32,
    body_len: usize,
    auth: &V99SessionAuth,
    server_tick: u32,
) -> [u8; 32] {
    let total = (32 + body_len) as u32;
    let checksum = auth.command_checksum_at(cmd, server_tick);
    let mut h = [0u8; 32];
    h[0..4].copy_from_slice(&total.to_be_bytes());
    h[4] = V99_PROTO_VERSION;
    h[8..12].copy_from_slice(&checksum.to_be_bytes());
    h[12..16].copy_from_slice(&cmd.to_be_bytes());
    h[16..20].copy_from_slice(&auth.client_ip);
    h[20..24].copy_from_slice(&auth.user_id.to_be_bytes());
    h[24..30].copy_from_slice(&auth.client_mac);
    // [30..32] remain 0x0000
    h
}

/// Expected `dwUserID` (`S2.body[0..4]`) derived from `S1.header.session` and `client_mac`.
///
/// Modern Hikvision devices bind the returned `dwUserID` to the S1 session
/// value and the client MAC address sent in C1/C2.
pub fn expected_user_id_from_s1(s1_session: u32, client_mac: [u8; 6]) -> u32 {
    let sum = ((client_mac[0] & 0xf0) as u32)
        + ((client_mac[1] & 0x01) as u32)
        + ((client_mac[2] & 0xf2) as u32)
        + ((client_mac[3] & 0x03) as u32)
        + ((client_mac[4] & 0xf4) as u32)
        + ((client_mac[5] & 0x05) as u32);
    s1_session.wrapping_add(sum.wrapping_mul(5))
}

/// Compute the Hikvision v99 command checksum (host-order `u32`, serialized big-endian at `[8..12]`).
pub fn v99_command_checksum(
    user_id: u32,
    s2_session: u32,
    cmd: u32,
    client_mac: [u8; 6],
    aes_key: [u8; 16],
    server_tick: u32,
) -> u32 {
    let val: u32 = ((client_mac[0] as u32) & user_id)
        .wrapping_add((client_mac[1] as u32) & (user_id >> 5))
        .wrapping_add((client_mac[2] as u32) & (user_id >> 10))
        .wrapping_add((client_mac[3] as u32) & (user_id >> 15))
        .wrapping_add((client_mac[4] as u32) & (user_id >> 20))
        .wrapping_add((client_mac[5] as u32) & (user_id >> 25))
        .wrapping_add(cmd.wrapping_mul(2))
        .wrapping_add(s2_session);

    let mut block = [0u8; 16];
    block[0..4].copy_from_slice(&val.to_le_bytes());

    let enc = aes128_encrypt_rounds(block, aes_key, 4);
    let folded = [
        enc[0] ^ enc[4] ^ enc[8] ^ enc[12],
        enc[1] ^ enc[5] ^ enc[9] ^ enc[13],
        enc[2] ^ enc[6] ^ enc[10] ^ enc[14],
        enc[3] ^ enc[7] ^ enc[11] ^ enc[15],
    ];
    u32::from_le_bytes(folded).wrapping_add(server_tick)
}

// ---------------------------------------------------------------------------
// Standard FIPS-197 AES-128 with configurable round count (Nr = 4 for v99)
// ---------------------------------------------------------------------------

const SBOX: [u8; 256] = [
    0x63, 0x7c, 0x77, 0x7b, 0xf2, 0x6b, 0x6f, 0xc5, 0x30, 0x01, 0x67, 0x2b, 0xfe, 0xd7, 0xab, 0x76,
    0xca, 0x82, 0xc9, 0x7d, 0xfa, 0x59, 0x47, 0xf0, 0xad, 0xd4, 0xa2, 0xaf, 0x9c, 0xa4, 0x72, 0xc0,
    0xb7, 0xfd, 0x93, 0x26, 0x36, 0x3f, 0xf7, 0xcc, 0x34, 0xa5, 0xe5, 0xf1, 0x71, 0xd8, 0x31, 0x15,
    0x04, 0xc7, 0x23, 0xc3, 0x18, 0x96, 0x05, 0x9a, 0x07, 0x12, 0x80, 0xe2, 0xeb, 0x27, 0xb2, 0x75,
    0x09, 0x83, 0x2c, 0x1a, 0x1b, 0x6e, 0x5a, 0xa0, 0x52, 0x3b, 0xd6, 0xb3, 0x29, 0xe3, 0x2f, 0x84,
    0x53, 0xd1, 0x00, 0xed, 0x20, 0xfc, 0xb1, 0x5b, 0x6a, 0xcb, 0xbe, 0x39, 0x4a, 0x4c, 0x58, 0xcf,
    0xd0, 0xef, 0xaa, 0xfb, 0x43, 0x4d, 0x33, 0x85, 0x45, 0xf9, 0x02, 0x7f, 0x50, 0x3c, 0x9f, 0xa8,
    0x51, 0xa3, 0x40, 0x8f, 0x92, 0x9d, 0x38, 0xf5, 0xbc, 0xb6, 0xda, 0x21, 0x10, 0xff, 0xf3, 0xd2,
    0xcd, 0x0c, 0x13, 0xec, 0x5f, 0x97, 0x44, 0x17, 0xc4, 0xa7, 0x7e, 0x3d, 0x64, 0x5d, 0x19, 0x73,
    0x60, 0x81, 0x4f, 0xdc, 0x22, 0x2a, 0x90, 0x88, 0x46, 0xee, 0xb8, 0x14, 0xde, 0x5e, 0x0b, 0xdb,
    0xe0, 0x32, 0x3a, 0x0a, 0x49, 0x06, 0x24, 0x5c, 0xc2, 0xd3, 0xac, 0x62, 0x91, 0x95, 0xe4, 0x79,
    0xe7, 0xc8, 0x37, 0x6d, 0x8d, 0xd5, 0x4e, 0xa9, 0x6c, 0x56, 0xf4, 0xea, 0x65, 0x7a, 0xae, 0x08,
    0xba, 0x78, 0x25, 0x2e, 0x1c, 0xa6, 0xb4, 0xc6, 0xe8, 0xdd, 0x74, 0x1f, 0x4b, 0xbd, 0x8b, 0x8a,
    0x70, 0x3e, 0xb5, 0x66, 0x48, 0x03, 0xf6, 0x0e, 0x61, 0x35, 0x57, 0xb9, 0x86, 0xc1, 0x1d, 0x9e,
    0xe1, 0xf8, 0x98, 0x11, 0x69, 0xd9, 0x8e, 0x94, 0x9b, 0x1e, 0x87, 0xe9, 0xce, 0x55, 0x28, 0xdf,
    0x8c, 0xa1, 0x89, 0x0d, 0xbf, 0xe6, 0x42, 0x68, 0x41, 0x99, 0x2d, 0x0f, 0xb0, 0x54, 0xbb, 0x16,
];

const RCON: [u8; 10] = [0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80, 0x1b, 0x36];

#[inline]
fn xtime(x: u8) -> u8 {
    (x << 1) ^ if x & 0x80 != 0 { 0x1b } else { 0 }
}

/// Encrypt one 16-byte block with FIPS-197 AES-128 truncated to `rounds` (`1..=10`).
pub fn aes128_encrypt_rounds(mut state: [u8; 16], key: [u8; 16], rounds: usize) -> [u8; 16] {
    assert!((1..=10).contains(&rounds), "AES-128 rounds must be 1..=10");

    // Expand key to (rounds + 1) * 16 bytes.
    let mut rk = [0u8; 11 * 16];
    rk[..16].copy_from_slice(&key);
    let total_words = (rounds + 1) * 4;
    for w in 4..total_words {
        let mut t = [
            rk[(w - 1) * 4],
            rk[(w - 1) * 4 + 1],
            rk[(w - 1) * 4 + 2],
            rk[(w - 1) * 4 + 3],
        ];
        if w % 4 == 0 {
            t = [
                SBOX[t[1] as usize] ^ RCON[w / 4 - 1],
                SBOX[t[2] as usize],
                SBOX[t[3] as usize],
                SBOX[t[0] as usize],
            ];
        }
        for b in 0..4 {
            rk[w * 4 + b] = rk[(w - 4) * 4 + b] ^ t[b];
        }
    }

    // Initial AddRoundKey
    for i in 0..16 {
        state[i] ^= rk[i];
    }

    // Full rounds 1..rounds
    for r in 1..rounds {
        sub_bytes(&mut state);
        shift_rows(&mut state);
        mix_columns(&mut state);
        let base = r * 16;
        for i in 0..16 {
            state[i] ^= rk[base + i];
        }
    }

    // Final round (SubBytes + ShiftRows + AddRoundKey, no MixColumns)
    sub_bytes(&mut state);
    shift_rows(&mut state);
    let base = rounds * 16;
    for i in 0..16 {
        state[i] ^= rk[base + i];
    }
    state
}

#[inline]
fn sub_bytes(s: &mut [u8; 16]) {
    for b in s.iter_mut() {
        *b = SBOX[*b as usize];
    }
}

#[inline]
fn shift_rows(s: &mut [u8; 16]) {
    // Row 1: shift left by 1
    let t = s[1];
    s[1] = s[5];
    s[5] = s[9];
    s[9] = s[13];
    s[13] = t;
    // Row 2: shift left by 2
    s.swap(2, 10);
    s.swap(6, 14);
    // Row 3: shift left by 3 (= right by 1)
    let t = s[15];
    s[15] = s[11];
    s[11] = s[7];
    s[7] = s[3];
    s[3] = t;
}

#[inline]
fn mix_columns(s: &mut [u8; 16]) {
    for c in 0..4 {
        let i = c * 4;
        let a0 = s[i];
        let a1 = s[i + 1];
        let a2 = s[i + 2];
        let a3 = s[i + 3];
        let t = a0 ^ a1 ^ a2 ^ a3;
        s[i] = a0 ^ t ^ xtime(a0 ^ a1);
        s[i + 1] = a1 ^ t ^ xtime(a1 ^ a2);
        s[i + 2] = a2 ^ t ^ xtime(a2 ^ a3);
        s[i + 3] = a3 ^ t ^ xtime(a3 ^ a0);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use aes::cipher::{BlockEncrypt, KeyInit};

    #[test]
    fn aes128_10_rounds_matches_fips197_and_aes_crate() {
        // FIPS-197 Appendix B test vector
        let key: [u8; 16] = [
            0x2b, 0x7e, 0x15, 0x16, 0x28, 0xae, 0xd2, 0xa6, 0xab, 0xf7, 0x15, 0x88, 0x09, 0xcf,
            0x4f, 0x3c,
        ];
        let pt: [u8; 16] = [
            0x32, 0x43, 0xf6, 0xa8, 0x88, 0x5a, 0x30, 0x8d, 0x31, 0x31, 0x98, 0xa2, 0xe0, 0x37,
            0x07, 0x34,
        ];
        let expected: [u8; 16] = [
            0x39, 0x25, 0x84, 0x1d, 0x02, 0xdc, 0x09, 0xfb, 0xdc, 0x11, 0x85, 0x97, 0x19, 0x6a,
            0x0b, 0x32,
        ];
        assert_eq!(aes128_encrypt_rounds(pt, key, 10), expected);

        // Cross-check with `aes::Aes128` on a second arbitrary block
        let key2 = *b"0123456789abcdef";
        let pt2 = [0x11, 0x22, 0x33, 0x44, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
        let cipher = aes::Aes128::new((&key2).into());
        let mut blk = pt2.into();
        cipher.encrypt_block(&mut blk);
        let expected2: [u8; 16] = blk.into();
        assert_eq!(aes128_encrypt_rounds(pt2, key2, 10), expected2);
    }

    #[test]
    fn user_id_offset_matches_live_nvr_observation() {
        // Observed across live DS-7832N logins with DEFAULT_CLIENT_MAC:
        // dwUserID - s1_session == 0x08e8 (2280).
        let s1 = 0x1234_5678u32;
        assert_eq!(
            expected_user_id_from_s1(s1, DEFAULT_CLIENT_MAC),
            s1.wrapping_add(0x08e8)
        );
    }

    #[test]
    fn v99_header_structure_is_32_bytes_and_deterministic() {
        let auth = V99SessionAuth::from_login(
            0x1adb_b85b,
            0x1adb_af73,
            0x0000_0042,
            b"0123456789abcdef0123456789abcdef",
            false,
        );
        let hdr = build_v99_header_at(0x0003_0000, 12, &auth, 0x1adb_af73);
        assert_eq!(&hdr[0..4], &44u32.to_be_bytes());
        assert_eq!(&hdr[4..8], &[0x63, 0, 0, 0]);
        assert_eq!(&hdr[12..16], &0x0003_0000u32.to_be_bytes());
        assert_eq!(&hdr[16..20], &DEFAULT_CLIENT_IP);
        assert_eq!(&hdr[20..24], &0x1adb_b85bu32.to_be_bytes());
        assert_eq!(&hdr[24..30], &DEFAULT_CLIENT_MAC);
        assert_eq!(&hdr[30..32], &[0, 0]);
        // Changing server_tick shifts checksum by the exact same delta.
        let hdr2 = build_v99_header_at(0x0003_0000, 12, &auth, 0x1adb_af73 + 5);
        let c1 = u32::from_be_bytes([hdr[8], hdr[9], hdr[10], hdr[11]]);
        let c2 = u32::from_be_bytes([hdr2[8], hdr2[9], hdr2[10], hdr2[11]]);
        assert_eq!(c2.wrapping_sub(c1), 5);
    }
}
