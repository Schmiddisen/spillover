//! Writes stems as 32-bit float WAV files.

use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;

pub fn save(path: &Path, channels: &[Vec<f32>; 2], rate: u32) -> std::io::Result<()> {
    let samples = channels[0].len() as u32;
    let size = samples * 8;
    let mut f = BufWriter::with_capacity(1 << 20, File::create(path)?);
    let mut put = |b: &[u8]| f.write_all(b);
    put(b"RIFF")?;
    put(&(50 + size).to_le_bytes())?;
    put(b"WAVEfmt ")?;
    put(&18u32.to_le_bytes())?;
    put(&3u16.to_le_bytes())?; // floats
    put(&2u16.to_le_bytes())?;
    put(&rate.to_le_bytes())?;
    put(&(rate * 8).to_le_bytes())?;
    put(&8u16.to_le_bytes())?;
    put(&32u16.to_le_bytes())?;
    put(&0u16.to_le_bytes())?;
    put(b"fact")?;
    put(&4u32.to_le_bytes())?;
    put(&samples.to_le_bytes())?;
    put(b"data")?;
    put(&size.to_le_bytes())?;
    for (l, r) in channels[0].iter().zip(&channels[1]) {
        put(&l.to_le_bytes())?;
        put(&r.to_le_bytes())?;
    }
    f.flush()
}
