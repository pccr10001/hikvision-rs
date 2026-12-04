//! Minimal RSA-1024 (PKCS#1 v1.5) support, enough for the login handshake.
//!
//! The device hands back `RSA_pkcs1v15(cli_pub, 32 ascii hex chars)`; we need to
//! generate that key pair, publish the public half in the PKCS#1 DER form the
//! device accepts (140 bytes) and decrypt the blob afterwards.

use num_bigint::{BigUint, RandBigInt};
use num_traits::One;

/// xorshift64* – good enough to seed prime search; not used for secrets that
/// outlive the handshake.
pub struct Rng(u64);

impl Rng {
    pub fn from_entropy() -> Self {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos() as u64)
            .unwrap_or(0x9e37_79b9_7f4a_7c15);
        let pid = std::process::id() as u64;
        Rng(nanos ^ (pid << 32) ^ 0x2545_f491_4f6c_dd1d)
    }

    pub fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    pub fn fill(&mut self, buf: &mut [u8]) {
        for chunk in buf.chunks_mut(8) {
            let v = self.next_u64().to_le_bytes();
            let n = chunk.len();
            chunk.copy_from_slice(&v[..n]);
        }
    }
}

impl rand::RngCore for Rng {
    fn next_u32(&mut self) -> u32 {
        self.next_u64() as u32
    }
    fn next_u64(&mut self) -> u64 {
        Rng::next_u64(self)
    }
    fn fill_bytes(&mut self, dest: &mut [u8]) {
        self.fill(dest)
    }
    fn try_fill_bytes(&mut self, dest: &mut [u8]) -> std::result::Result<(), rand::Error> {
        self.fill(dest);
        Ok(())
    }
}

fn modpow(base: &BigUint, exp: &BigUint, m: &BigUint) -> BigUint {
    base.modpow(exp, m)
}

fn is_probable_prime(n: &BigUint, rounds: usize, rng: &mut Rng) -> bool {
    let one = BigUint::one();
    let two = BigUint::from(2u32);
    if n < &two {
        return false;
    }
    if n % &two == BigUint::from(0u32) {
        return n == &two;
    }
    let n_minus_1 = n - &one;
    let mut d = n_minus_1.clone();
    let mut s = 0u32;
    while d.clone() % &two == BigUint::from(0u32) {
        d /= &two;
        s += 1;
    }
    'outer: for _ in 0..rounds {
        let a = rng.gen_biguint_below(&(n - &two)) + &two;
        let mut x = modpow(&a, &d, n);
        if x == one || x == n_minus_1 {
            continue;
        }
        for _ in 0..s.saturating_sub(1) {
            x = modpow(&x, &two, n);
            if x == n_minus_1 {
                continue 'outer;
            }
        }
        return false;
    }
    true
}

fn gen_prime(bits: u64, rng: &mut Rng) -> BigUint {
    loop {
        let mut cand = rng.gen_biguint(bits);
        // force top two bits and the low bit
        cand |= BigUint::from(1u32) << (bits - 1);
        cand |= BigUint::from(1u32) << (bits - 2);
        cand |= BigUint::from(1u32);
        if is_probable_prime(&cand, 24, rng) {
            return cand;
        }
    }
}

#[derive(Clone, Debug)]
pub struct PublicKey {
    pub n: BigUint,
    pub e: BigUint,
    pub bits: u64,
}

impl PublicKey {
    /// Parse a PKCS#1 `RSAPublicKey` DER: `SEQUENCE { INTEGER n, INTEGER e }`.
    pub fn from_pkcs1_der(der: &[u8]) -> Option<PublicKey> {
        let (tag, seq_val, rest) = read_der_tlv(der)?;
        if tag != 0x30 || !rest.is_empty() {
            return None;
        }
        let (n_tag, n_val, rem) = read_der_tlv(seq_val)?;
        if n_tag != 0x02 || n_val.is_empty() {
            return None;
        }
        let (e_tag, e_val, rem) = read_der_tlv(rem)?;
        if e_tag != 0x02 || e_val.is_empty() || !rem.is_empty() {
            return None;
        }
        // DER positive INTEGERs may carry a leading 0x00 sign byte.
        let n_bytes = if n_val.len() > 1 && n_val[0] == 0x00 {
            &n_val[1..]
        } else {
            n_val
        };
        let e_bytes = if e_val.len() > 1 && e_val[0] == 0x00 {
            &e_val[1..]
        } else {
            e_val
        };
        let n = BigUint::from_bytes_be(n_bytes);
        let e = BigUint::from_bytes_be(e_bytes);
        if n <= BigUint::one() || e <= BigUint::one() {
            return None;
        }
        let bits = n.bits().div_ceil(8) * 8;
        if bits < 128 {
            return None;
        }
        Some(PublicKey { n, e, bits })
    }

    /// Encrypt a message with PKCS#1 v1.5 (type 2) padding.
    pub fn encrypt_pkcs1v15(&self, msg: &[u8], rng: &mut Rng) -> Vec<u8> {
        let len = (self.bits / 8) as usize;
        assert!(msg.len() + 11 <= len);
        let mut block = Vec::with_capacity(len);
        block.push(0x00);
        block.push(0x02);
        let pad_len = len - msg.len() - 3;
        for _ in 0..pad_len {
            loop {
                let v = (rng.next_u64() & 0xff) as u8;
                if v != 0 {
                    block.push(v);
                    break;
                }
            }
        }
        block.push(0x00);
        block.extend_from_slice(msg);
        let m = BigUint::from_bytes_be(&block);
        let c = modpow(&m, &self.e, &self.n);
        let mut raw = c.to_bytes_be();
        if raw.len() < len {
            let mut pad = vec![0u8; len - raw.len()];
            pad.extend_from_slice(&raw);
            raw = pad;
        }
        raw
    }
}

fn read_der_tlv(buf: &[u8]) -> Option<(u8, &[u8], &[u8])> {
    if buf.len() < 2 {
        return None;
    }
    let tag = buf[0];
    let len_byte = buf[1];
    let (len, hdr_len) = if len_byte < 0x80 {
        (len_byte as usize, 2usize)
    } else {
        let num_bytes = (len_byte & 0x7f) as usize;
        if num_bytes == 0 || num_bytes > 4 || buf.len() < 2 + num_bytes {
            return None;
        }
        let mut len = 0usize;
        for &b in &buf[2..2 + num_bytes] {
            len = (len << 8) | (b as usize);
        }
        (len, 2 + num_bytes)
    };
    let end = hdr_len.checked_add(len)?;
    if end > buf.len() {
        return None;
    }
    Some((tag, &buf[hdr_len..end], &buf[end..]))
}

#[derive(Clone)]
pub struct PrivateKey {
    pub n: BigUint,
    pub e: BigUint,
    pub d: BigUint,
    pub bits: u64,
}

impl PrivateKey {
    pub fn generate(bits: u64, rng: &mut Rng) -> PrivateKey {
        let e = BigUint::from(65537u32);
        loop {
            let p = gen_prime(bits / 2, rng);
            let q = gen_prime(bits / 2, rng);
            if p == q {
                continue;
            }
            let n = &p * &q;
            if n.bits() < bits {
                continue;
            }
            let one = BigUint::one();
            let phi = (&p - &one) * (&q - &one);
            // d = e^-1 mod phi  (e is prime, phi is even, gcd = 1 for our sizes)
            match modinv(&e, &phi) {
                Some(d) => {
                    return PrivateKey {
                        n,
                        e,
                        d,
                        bits,
                    }
                }
                None => continue,
            }
        }
    }

    pub fn modulus_bytes(&self) -> Vec<u8> {
        let len = (self.bits / 8) as usize;
        let raw = self.n.to_bytes_be();
        let mut out = vec![0u8; len];
        let start = len.saturating_sub(raw.len());
        out[start..].copy_from_slice(&raw[raw.len().saturating_sub(len)..]);
        out
    }

    /// PKCS#1 `RSAPublicKey` DER: `SEQUENCE { INTEGER n, INTEGER e }`.
    /// For a 1024-bit key this is exactly 140 bytes, which is what the device
    /// insists on (a full SubjectPublicKeyInfo is rejected).
    pub fn public_der(&self) -> Vec<u8> {
        let n = self.modulus_bytes();
        // INTEGER n (leading 0x00 keeps it positive)
        let mut inner = vec![0x02, 0x81, 0x81, 0x00];
        inner.extend_from_slice(&n);
        // INTEGER e
        let e = self.e.to_bytes_be();
        inner.push(0x02);
        inner.push(e.len() as u8);
        inner.extend_from_slice(&e);
        let mut out = Vec::with_capacity(inner.len() + 4);
        out.push(0x30);
        if inner.len() < 0x80 {
            out.push(inner.len() as u8);
        } else {
            out.push(0x81);
            out.push(inner.len() as u8);
        }
        out.extend_from_slice(&inner);
        out
    }

    /// Decrypt a PKCS#1 v1.5 (type 2) block.
    pub fn decrypt_pkcs1v15(&self, cipher: &[u8]) -> Option<Vec<u8>> {
        let c = BigUint::from_bytes_be(cipher);
        let m = modpow(&c, &self.d, &self.n);
        let len = (self.bits / 8) as usize;
        let mut raw = m.to_bytes_be();
        if raw.len() < len {
            let mut pad = vec![0u8; len - raw.len()];
            pad.extend_from_slice(&raw);
            raw = pad;
        }
        if raw.len() != len || raw[0] != 0x00 || raw[1] != 0x02 {
            return None;
        }
        // 00 02 <nonzero padding> 00 <message>
        let mut i = 2;
        while i < raw.len() && raw[i] != 0 {
            i += 1;
        }
        if i >= raw.len() || i < 10 {
            return None;
        }
        Some(raw[i + 1..].to_vec())
    }

    /// Return the corresponding public key.
    pub fn public_key(&self) -> PublicKey {
        PublicKey {
            n: self.n.clone(),
            e: self.e.clone(),
            bits: self.bits,
        }
    }

    /// Encrypt with our own public key (used by tests / the forgery proxy port).
    pub fn encrypt_pkcs1v15(&self, msg: &[u8], rng: &mut Rng) -> Vec<u8> {
        self.public_key().encrypt_pkcs1v15(msg, rng)
    }
}

fn modinv(a: &BigUint, m: &BigUint) -> Option<BigUint> {
    // extended euclid over BigInt
    use num_bigint::{BigInt, Sign};
    let to_bigint = |b: &BigUint| BigInt::from_biguint(Sign::Plus, b.clone());
    let a = to_bigint(a);
    let m = to_bigint(m);
    let (mut old_r, mut r) = (a.clone(), m.clone());
    let (mut old_s, mut s) = (BigInt::from(1), BigInt::from(0));
    while r != BigInt::from(0) {
        let q = &old_r / &r;
        let new_r = &old_r - &q * &r;
        old_r = std::mem::replace(&mut r, new_r);
        let new_s = &old_s - &q * &s;
        old_s = std::mem::replace(&mut s, new_s);
    }
    if old_r != BigInt::from(1) {
        return None;
    }
    let mut inv = old_s % &m;
    if inv.sign() == Sign::Minus {
        inv += &m;
    }
    inv.to_biguint()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn der_length_is_140_for_1024() {
        let mut rng = Rng::from_entropy();
        let k = PrivateKey::generate(1024, &mut rng);
        let der = k.public_der();
        assert_eq!(der.len(), 140, "device only accepts the 140-byte PKCS#1 form");
        assert_eq!(&der[..7], &[0x30, 0x81, 0x89, 0x02, 0x81, 0x81, 0x00]);
        assert_eq!(&der[der.len() - 5..], &[0x02, 0x03, 0x01, 0x00, 0x01]);
    }

    #[test]
    fn pkcs1_roundtrip() {
        let mut rng = Rng::from_entropy();
        let k = PrivateKey::generate(1024, &mut rng);
        let msg = b"000102030405060708090a0b0c0d0e0f";
        let ct = k.encrypt_pkcs1v15(msg, &mut rng);
        assert_eq!(ct.len(), 128);
        assert_eq!(k.decrypt_pkcs1v15(&ct).unwrap(), msg);
    }

    #[test]
    fn public_key_from_der_roundtrip() {
        let mut rng = Rng::from_entropy();
        let priv_key = PrivateKey::generate(1024, &mut rng);
        let der = priv_key.public_der();
        let pub_key = PublicKey::from_pkcs1_der(&der).expect("parse valid PKCS#1 DER");
        assert_eq!(pub_key.n, priv_key.n);
        assert_eq!(pub_key.e, priv_key.e);
        assert_eq!(pub_key.bits, 1024);

        let msg = b"fac5cd84bdb87f220a339e542fdc9d46";
        let ct = pub_key.encrypt_pkcs1v15(msg, &mut rng);
        assert_eq!(ct.len(), 128);
        assert_eq!(priv_key.decrypt_pkcs1v15(&ct).unwrap(), msg);

        assert!(PublicKey::from_pkcs1_der(&[]).is_none());
        assert!(PublicKey::from_pkcs1_der(&der[..der.len() - 1]).is_none());
    }
}
