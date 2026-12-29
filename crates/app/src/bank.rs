//! The sound of one song and its stems, readable while it is still being filled.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering::Acquire, Ordering::Release};

/// Frames per block.
const BLOCK: usize = 8192;
/// Stems may briefly be louder than a file can hold; this leaves room for them.
const SCALE: f32 = 16_384.0;

type Block = OnceLock<Box<[[i16; 2]]>>;

/// One recording at [`Bank::RATE`], filled from the start on.
struct Tape {
    blocks: Vec<Block>,
}

impl Tape {
    fn new(frames: usize) -> Self {
        Self { blocks: (0..frames.div_ceil(BLOCK)).map(|_| OnceLock::new()).collect() }
    }

    fn at(&self, frame: usize) -> [f32; 2] {
        self.blocks
            .get(frame / BLOCK)
            .and_then(|b| b.get())
            .and_then(|b| b.get(frame % BLOCK))
            .map_or([0.0; 2], |s| s.map(|v| v as f32 / SCALE))
    }
}

pub struct Bank {
    song: Tape,
    stems: [Tape; 4],
    frames: usize,
    /// Frames for which every stem is there.
    ready: AtomicU64,
}

impl Bank {
    pub const RATE: u32 = spillover_engine::model::RATE;

    /// A bank with the song itself, and no stems yet.
    pub fn new(song: &[Vec<f32>; 2]) -> Self {
        let frames = song[0].len();
        let bank = Self { song: Tape::new(frames), stems: std::array::from_fn(|_| Tape::new(frames)), frames, ready: AtomicU64::new(0) };
        for (i, block) in bank.song.blocks.iter().enumerate() {
            let range = i * BLOCK..((i + 1) * BLOCK).min(frames);
            let _ = block.set(pack(&song[0][range.clone()], &song[1][range]));
        }
        bank
    }

    pub fn frames(&self) -> usize {
        self.frames
    }

    /// Bytes it takes in memory once it is full.
    pub fn size(&self) -> usize {
        self.frames * size_of::<[i16; 2]>() * 5
    }

    pub fn ready(&self) -> usize {
        self.ready.load(Acquire) as usize
    }

    pub fn song(&self, frame: usize) -> [f32; 2] {
        self.song.at(frame)
    }

    pub fn stem(&self, stem: usize, frame: usize) -> [f32; 2] {
        self.stems[stem].at(frame)
    }
}

fn pack(left: &[f32], right: &[f32]) -> Box<[[i16; 2]]> {
    left.iter().zip(right).map(|(l, r)| [*l, *r].map(|v| (v * SCALE).round() as i16)).collect()
}

/// Fills a bank from stretches of any length that follow each other.
pub struct Filler {
    bank: std::sync::Arc<Bank>,
    waiting: [[Vec<f32>; 2]; 4],
    block: usize,
}

impl Filler {
    pub fn new(bank: std::sync::Arc<Bank>) -> Self {
        Self { bank, waiting: Default::default(), block: 0 }
    }

    /// The next stretch of every stem, all equally long.
    pub fn push(&mut self, stems: [&[Vec<f32>; 2]; 4]) {
        for (waiting, new) in self.waiting.iter_mut().zip(stems) {
            for (w, n) in waiting.iter_mut().zip(new) {
                w.extend_from_slice(n);
            }
        }
        while self.block * BLOCK < self.bank.frames {
            let size = BLOCK.min(self.bank.frames - self.block * BLOCK);
            if self.waiting.iter().flatten().any(|w| w.len() < size) {
                return;
            }
            for (tape, waiting) in self.bank.stems.iter().zip(&mut self.waiting) {
                let _ = tape.blocks[self.block].set(pack(&waiting[0][..size], &waiting[1][..size]));
                waiting.iter_mut().for_each(|w| drop(w.drain(..size)));
            }
            self.block += 1;
            self.bank.ready.store((self.block * BLOCK).min(self.bank.frames) as u64, Release);
        }
    }
}

/// Loudest sample in every hundredth of a second.
pub const PEAK: usize = Bank::RATE as usize / 100;

pub fn peaks(sound: &[Vec<f32>; 2]) -> Vec<f32> {
    let loudest = |c: &[f32]| c.iter().fold(0f32, |m, x| m.max(x.abs()));
    sound[0].chunks(PEAK).zip(sound[1].chunks(PEAK)).map(|(l, r)| loudest(l).max(loudest(r))).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;

    #[test]
    fn uneven_stretches_come_back_in_place() {
        let frames = BLOCK * 2 + 777;
        let ramp = |k: f32| -> [Vec<f32>; 2] {
            let c: Vec<f32> = (0..frames).map(|i| k * i as f32 / frames as f32).collect();
            [c.clone(), c]
        };
        let bank = Arc::new(Bank::new(&ramp(1.0)));
        let stems = [ramp(0.1), ramp(0.2), ramp(0.3), ramp(0.4)];
        let mut filler = Filler::new(bank.clone());
        let mut at = 0;
        for size in [100, BLOCK, 5000, frames] {
            let end = (at + size).min(frames);
            let part = stems.each_ref().map(|s| s.each_ref().map(|c| c[at..end].to_vec()));
            filler.push(part.each_ref());
            assert!(bank.ready() <= end);
            at = end;
        }
        assert_eq!(bank.ready(), frames);
        for i in [0, BLOCK - 1, BLOCK, frames - 1] {
            assert!((bank.song(i)[0] - i as f32 / frames as f32).abs() < 1e-4);
            assert!((bank.stem(3, i)[1] - 0.4 * i as f32 / frames as f32).abs() < 1e-4);
        }
        assert_eq!(bank.stem(0, frames), [0.0; 2]);
    }
}
