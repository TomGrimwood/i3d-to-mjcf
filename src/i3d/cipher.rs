//! The `.i3d.shapes` stream cipher: 64-byte blocks, symmetric.

use super::keys::KEY_CONST;

const WORDS: usize = 16;
const BLOCK: usize = WORDS * 4;

pub struct Cipher {
    key: [u32; WORDS],
}

impl Cipher {
    #[must_use]
    pub fn new(seed: u8) -> Self {
        let start = usize::from(seed) << 4;
        let mut key = [0; WORDS];
        key.copy_from_slice(&KEY_CONST[start..start + WORDS]);
        key[8] = 0;
        key[9] = 0;
        Self { key }
    }

    /// Cipher `buf` in place from block `block`; returns the next block.
    pub fn apply(&self, buf: &mut [u8], mut block: u64) -> u64 {
        for chunk in buf.chunks_mut(BLOCK) {
            let mut key = self.key;
            key[8] = block as u32;
            key[9] = (block >> 32) as u32;
            let mut t = key;
            for _ in 0..10 {
                mix_a(&mut t, 0x0, 0xC, 0x4, 0x8);
                mix_a(&mut t, 0x5, 0x1, 0x9, 0xD);
                mix_a(&mut t, 0xA, 0x6, 0xE, 0x2);
                mix_a(&mut t, 0xF, 0xB, 0x3, 0x7);
                mix_b(&mut t, 0x3, 0x0, 0x1, 0x2);
                mix_b(&mut t, 0x4, 0x5, 0x6, 0x7);
                mix_a(&mut t, 0xA, 0x9, 0xB, 0x8);
                mix_b(&mut t, 0xE, 0xF, 0xC, 0xD);
            }
            for (i, byte) in chunk.iter_mut().enumerate() {
                let word = key[i / 4].wrapping_add(t[i / 4]);
                *byte ^= word.to_le_bytes()[i % 4];
            }
            block += 1;
        }
        block
    }
}

fn mix_a(k: &mut [u32; WORDS], a: usize, b: usize, c: usize, d: usize) {
    k[c] ^= k[b].wrapping_add(k[a]).rotate_left(7);
    k[d] ^= k[c].wrapping_add(k[a]).rotate_left(9);
    k[b] ^= k[c].wrapping_add(k[d]).rotate_left(13);
    k[a] ^= k[b].wrapping_add(k[d]).rotate_right(14);
}

fn mix_b(k: &mut [u32; WORDS], a: usize, b: usize, c: usize, d: usize) {
    k[c] ^= k[b].wrapping_add(k[a]).rotate_left(7);
    k[d] ^= k[b].wrapping_add(k[c]).rotate_left(9);
    k[a] ^= k[c].wrapping_add(k[d]).rotate_left(13);
    k[b] ^= k[d].wrapping_add(k[a]).rotate_right(14);
}
