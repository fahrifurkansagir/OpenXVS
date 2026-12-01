//! Pure-`core`, zero-unsafe FIPS 180-4 SHA-256 and MAVLink 2.0 13-byte frame signing.
//!
//! Strictly authentication hashing only (ZERO encryption, ZERO TLS/AES, ZERO external crates).

use crate::error::MavlinkError;

/// Exact MAVLink 2.0 signing key length (32 bytes).
pub const MAVLINK_SIGNING_KEY_LEN: usize = 32;
/// Exact MAVLink 2.0 signature trailer length: `link_id (1) + timestamp_48 (6) + sha256[:6] (6) = 13 B`.
pub const MAVLINK_SIGNATURE_LEN: usize = 13;
/// Maximum valid 48-bit MAVLink 2.0 signing timestamp (`2^48 - 1`).
pub const MAVLINK_MAX_TIMESTAMP_48: u64 = (1u64 << 48) - 1;

const SHA256_K: [u32; 64] = [
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
];

const SHA256_H0: [u32; 8] = [
    0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19,
];

/// Compact `#![no_std]`, zero-unsafe streaming FIPS 180-4 SHA-256 hasher.
#[derive(Clone)]
pub struct Sha256 {
    state: [u32; 8],
    block: [u8; 64],
    block_len: usize,
    total_len: u64,
}

impl Default for Sha256 {
    fn default() -> Self {
        Self::new()
    }
}

impl Sha256 {
    /// Construct a fresh SHA-256 hasher state.
    pub const fn new() -> Self {
        Self {
            state: SHA256_H0,
            block: [0u8; 64],
            block_len: 0,
            total_len: 0,
        }
    }

    /// Feed bytes into the SHA-256 stream.
    pub fn update(&mut self, mut data: &[u8]) {
        self.total_len = self.total_len.wrapping_add(data.len() as u64);

        if self.block_len > 0 {
            let needed = 64 - self.block_len;
            if data.len() < needed {
                self.block[self.block_len..self.block_len + data.len()].copy_from_slice(data);
                self.block_len += data.len();
                return;
            }
            let (head, tail) = data.split_at(needed);
            self.block[self.block_len..64].copy_from_slice(head);
            let blk = self.block;
            compress(&mut self.state, &blk);
            self.block_len = 0;
            data = tail;
        }

        while data.len() >= 64 {
            let (chunk, rest) = data.split_at(64);
            let mut blk = [0u8; 64];
            blk.copy_from_slice(chunk);
            compress(&mut self.state, &blk);
            data = rest;
        }

        if !data.is_empty() {
            self.block[..data.len()].copy_from_slice(data);
            self.block_len = data.len();
        }
    }

    /// Finalize and return the 32-byte SHA-256 digest.
    pub fn finalize(mut self) -> [u8; 32] {
        let bit_len = self.total_len.wrapping_mul(8);
        self.block[self.block_len] = 0x80;
        self.block_len += 1;

        if self.block_len > 56 {
            let mut i = self.block_len;
            while i < 64 {
                self.block[i] = 0;
                i += 1;
            }
            let blk = self.block;
            compress(&mut self.state, &blk);
            self.block = [0u8; 64];
            self.block_len = 0;
        } else {
            let mut i = self.block_len;
            while i < 56 {
                self.block[i] = 0;
                i += 1;
            }
        }

        self.block[56..64].copy_from_slice(&bit_len.to_be_bytes());
        let blk = self.block;
        compress(&mut self.state, &blk);

        let mut out = [0u8; 32];
        for (i, word) in self.state.iter().enumerate() {
            out[i * 4..i * 4 + 4].copy_from_slice(&word.to_be_bytes());
        }
        out
    }

    /// One-shot convenience SHA-256 digest.
    pub fn digest(data: &[u8]) -> [u8; 32] {
        let mut h = Self::new();
        h.update(data);
        h.finalize()
    }
}

fn compress(state: &mut [u32; 8], block: &[u8; 64]) {
    let mut w = [0u32; 64];
    for (i, slot) in w.iter_mut().enumerate().take(16) {
        let off = i * 4;
        *slot = u32::from_be_bytes([block[off], block[off + 1], block[off + 2], block[off + 3]]);
    }
    for i in 16..64 {
        let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
        let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
        w[i] = w[i - 16]
            .wrapping_add(s0)
            .wrapping_add(w[i - 7])
            .wrapping_add(s1);
    }

    let mut a = state[0];
    let mut b = state[1];
    let mut c = state[2];
    let mut d = state[3];
    let mut e = state[4];
    let mut f = state[5];
    let mut g = state[6];
    let mut h = state[7];

    for i in 0..64 {
        let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
        let ch = (e & f) ^ ((!e) & g);
        let temp1 = h
            .wrapping_add(s1)
            .wrapping_add(ch)
            .wrapping_add(SHA256_K[i])
            .wrapping_add(w[i]);
        let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
        let maj = (a & b) ^ (a & c) ^ (b & c);
        let temp2 = s0.wrapping_add(maj);

        h = g;
        g = f;
        f = e;
        e = d.wrapping_add(temp1);
        d = c;
        c = b;
        b = a;
        a = temp1.wrapping_add(temp2);
    }

    state[0] = state[0].wrapping_add(a);
    state[1] = state[1].wrapping_add(b);
    state[2] = state[2].wrapping_add(c);
    state[3] = state[3].wrapping_add(d);
    state[4] = state[4].wrapping_add(e);
    state[5] = state[5].wrapping_add(f);
    state[6] = state[6].wrapping_add(g);
    state[7] = state[7].wrapping_add(h);
}

/// MAVLink 2.0 SHA-256 signing parameters for outbound frames (`incompat_flags |= 0x01`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SigningParams<'a> {
    pub secret_key: &'a [u8; MAVLINK_SIGNING_KEY_LEN],
    pub link_id: u8,
    pub timestamp_48: u64,
}

/// Constant-time equality comparison for 6-byte MAVLink 2.0 SHA-256 signature tags.
#[inline]
pub fn ct_eq_6(a: &[u8; 6], b: &[u8; 6]) -> bool {
    let mut diff: u8 = 0;
    let mut i = 0;
    while i < 6 {
        diff |= a[i] ^ b[i];
        i += 1;
    }
    diff == 0
}

/// Compute the exact 13-byte MAVLink 2.0 signature trailer (`link_id || ts48_le || sha256[:6]`).
///
/// Matches official MAVLink 2.0 signing specification and OpenXVS Python `pod_daa_codec.py` /
/// `px4_mavlink.py`: `SHA256(secret_key[32] || unsigned_frame || sig_hdr[7])[0..6]`.
pub fn compute_mavlink_v2_signature(
    secret_key: &[u8; MAVLINK_SIGNING_KEY_LEN],
    unsigned_frame: &[u8],
    link_id: u8,
    timestamp_48: u64,
) -> Result<[u8; MAVLINK_SIGNATURE_LEN], MavlinkError> {
    if timestamp_48 > MAVLINK_MAX_TIMESTAMP_48 {
        return Err(MavlinkError::TimestampOutOfRange(timestamp_48));
    }
    let ts_bytes = timestamp_48.to_le_bytes();
    let mut sig_hdr = [0u8; 7];
    sig_hdr[0] = link_id;
    sig_hdr[1..7].copy_from_slice(&ts_bytes[0..6]);

    let mut hasher = Sha256::new();
    hasher.update(secret_key);
    hasher.update(unsigned_frame);
    hasher.update(&sig_hdr);
    let digest = hasher.finalize();

    let mut trailer = [0u8; MAVLINK_SIGNATURE_LEN];
    trailer[0..7].copy_from_slice(&sig_hdr);
    trailer[7..13].copy_from_slice(&digest[0..6]);
    Ok(trailer)
}

/// Verify a received 13-byte MAVLink 2.0 signature trailer in constant time.
pub fn verify_mavlink_v2_signature(
    secret_key: &[u8; MAVLINK_SIGNING_KEY_LEN],
    unsigned_frame: &[u8],
    trailer: &[u8; MAVLINK_SIGNATURE_LEN],
    msgid: u32,
) -> Result<(u8, u64), MavlinkError> {
    let sig_hdr = &trailer[0..7];
    let mut rx_tag = [0u8; 6];
    rx_tag.copy_from_slice(&trailer[7..13]);

    let mut hasher = Sha256::new();
    hasher.update(secret_key);
    hasher.update(unsigned_frame);
    hasher.update(sig_hdr);
    let digest = hasher.finalize();

    let mut calc_tag = [0u8; 6];
    calc_tag.copy_from_slice(&digest[0..6]);

    if !ct_eq_6(&rx_tag, &calc_tag) {
        return Err(MavlinkError::SignatureMismatch { msgid });
    }

    let link_id = sig_hdr[0];
    let ts_48 = u64::from_le_bytes([
        sig_hdr[1], sig_hdr[2], sig_hdr[3], sig_hdr[4], sig_hdr[5], sig_hdr[6], 0, 0,
    ]);
    Ok((link_id, ts_48))
}
