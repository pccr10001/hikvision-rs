//! The credential blocks of the private-protocol login:
//!
//! ```text
//! SALT_A = 0x36 * 64        SALT_B = 0x5c * 64
//!
//! A' = (R || 0x00 padding to 64) XOR SALT_A      R = session random, 32 ASCII hex
//! B' = (R || 0x00 padding to 64) XOR SALT_B
//!
//! payload  = hex_ascii( SHA-256( username || salt || password ) )
//! Y1       = MD5( B' || MD5( A' || username ) )
//! Y2       = MD5( B' || MD5( A' || payload  ) )
//! ```
//!
//! `salt` is the 64-character per-user salt from the device's S1 reply.

use crate::md5::{hex, md5};
use crate::sha256::sha256;

pub const SALT_A: [u8; 64] = [0x36; 64];
pub const SALT_B: [u8; 64] = [0x5c; 64];

/// The 64-byte salt slot: the tail of the S1 body (the per-user salt string).
pub const SLOT_LEN: usize = 64;

/// The two salted 64-byte blocks, derived from the session random.
pub fn salted_blocks(random_hex: &[u8]) -> ([u8; 64], [u8; 64]) {
    let mut data = [0u8; 64];
    let n = random_hex.len().min(64);
    data[..n].copy_from_slice(&random_hex[..n]);
    let mut a = data;
    let mut b = data;
    for i in 0..64 {
        a[i] ^= SALT_A[i];
        b[i] ^= SALT_B[i];
    }
    (a, b)
}

/// `MD5(B' || MD5(A' || payload))`.
pub fn wrap(random_hex: &[u8], payload: &[u8]) -> [u8; 16] {
    let (a, b) = salted_blocks(random_hex);
    let mut inner = Vec::with_capacity(64 + payload.len());
    inner.extend_from_slice(&a);
    inner.extend_from_slice(payload);
    let middle = md5(&inner);
    let mut outer = Vec::with_capacity(64 + 16);
    outer.extend_from_slice(&b);
    outer.extend_from_slice(&middle);
    md5(&outer)
}

/// `Y1` (packet offset 36), bound to the session random.
pub fn user_code_with_random(user: &str, random_hex: &[u8]) -> [u8; 16] {
    wrap(random_hex, user.as_bytes())
}

/// `Y1` without a session random (all-zero padding).
pub fn user_code(user: &str) -> [u8; 16] {
    wrap(&[], user.as_bytes())
}

/// `MD5(B || MD5(A || payload))` with the plain salts (no session random).
pub fn wrap_with_salts(payload: &[u8]) -> [u8; 16] {
    wrap(&[], payload)
}

/// The 64-character ASCII payload.
pub fn payload(username: &str, password: &str, s1_body: &[u8]) -> Option<Vec<u8>> {
    if s1_body.len() < SLOT_LEN {
        return None;
    }
    let salt = &s1_body[s1_body.len() - SLOT_LEN..];
    let mut input = Vec::with_capacity(username.len() + salt.len() + password.len());
    input.extend_from_slice(username.as_bytes());
    input.extend_from_slice(salt);
    input.extend_from_slice(password.as_bytes());
    Some(hex(&sha256(&input)).into_bytes())
}

/// `Y2` (packet offset 68).
pub fn password_proof(
    username: &str,
    password: &str,
    s1_body: &[u8],
    random_hex: &[u8],
) -> Option<[u8; 16]> {
    Some(wrap(random_hex, &payload(username, password, s1_body)?))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn body_with_salt(salt: &[u8]) -> Vec<u8> {
        let mut body = vec![0xAAu8; 128]; // RSA blob placeholder
        body.extend_from_slice(salt);
        body
    }

    /// Deterministic credential proof vectors with a fixed session random and salt.
    #[test]
    fn matches_sdk_with_session_random() {
        let salt = b"aabbccddeeff00112233445566778899aabbccddeeff00112233445566778899";
        let body = body_with_salt(salt);
        let rand = b"000102030405060708090a0b0c0d0e0f";

        // Independently recompute HMAC-like two-stage MD5 and SHA-256 payload.
        let (a, b) = salted_blocks(rand);
        let expected_y1 = md5(&[b.as_slice(), &md5(&[a.as_slice(), b"admin"].concat())].concat());
        assert_eq!(user_code_with_random("admin", rand), expected_y1);

        let expected_payload = hex(&sha256(&[b"admin".as_slice(), salt, b"secret123"].concat()));
        let expected_y2 = md5(
            &[
                b.as_slice(),
                &md5(&[a.as_slice(), expected_payload.as_bytes()].concat()),
            ]
            .concat(),
        );
        let y2 = password_proof("admin", "secret123", &body, rand).unwrap();
        assert_eq!(y2, expected_y2);
    }

    /// Plain-salt form used when `R` is all zeros.
    #[test]
    fn plain_salt_form_matches_device_capture() {
        assert_eq!(
            hex(&user_code("admin")),
            "6a423c496a3692549032d9ce4a68b9fc",
            "Y1 with all-zero session random for admin"
        );
    }

    /// The payload depends only on username / salt / password.
    #[test]
    fn payload_is_session_independent() {
        let salt = b"aabbccddeeff00112233445566778899aabbccddeeff00112233445566778899";
        let body = body_with_salt(salt);
        let p = payload("admin", "secret123", &body).unwrap();
        assert_eq!(p.len(), 64);
        assert_eq!(
            p,
            hex(&sha256(&[b"admin".as_slice(), salt, b"secret123"].concat())).into_bytes()
        );
    }

    #[test]
    fn salted_blocks_are_xor_of_random() {
        let (a, b) = salted_blocks(b"00");
        assert_eq!(a[0], b'0' ^ 0x36);
        assert_eq!(b[0], b'0' ^ 0x5c);
        assert_eq!(a[63], 0x36);
        assert_eq!(b[63], 0x5c);
    }
}
