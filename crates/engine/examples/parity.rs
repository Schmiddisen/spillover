//! Compares one chunk with the output of the original.
//!
//! parity <weights folder> <clip.wav> <reference.f32> <small|large> <cpu|gpu> [passes] [repeats]
//!
//! The reference holds [stems, 2, samples] as raw 32-bit floats.

use std::path::Path;
use std::time::Instant;

use spillover_engine::{Device, Model, Options, Splitter, decode, model::CHUNK};

fn main() {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let model = if a[3] == "large" {
        Model::Large
    } else {
        Model::Small
    };
    let device = if a[4] == "cpu" {
        Device::Cpu
    } else {
        Device::Gpu
    };
    let number = |i: usize, or: usize| a.get(i).map_or(or, |v| v.parse().expect("a number"));
    let clip = decode(Path::new(&a[1])).expect("the clip opens");
    let mix = clip.channels.map(|c| c[..CHUNK].to_vec());
    let reference = std::fs::read(&a[2]).expect("the reference opens");
    let reference: Vec<f32> = reference
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        .collect();
    let started = Instant::now();
    // Only the networks the reference covers.
    let stems = if model == Model::Large {
        vec![spillover_engine::Stem::Vocals]
    } else {
        vec![]
    };
    let mut splitter = Splitter::load(
        &[a[0].clone().into()],
        &Options {
            model,
            device,
            gpu: None,
            stems, turns: None },
    )
    .expect("the model loads");
    println!(
        "{} loaded in {:.2} s",
        splitter.device,
        started.elapsed().as_secs_f32()
    );
    for _ in 0..number(6, 1) {
        let started = Instant::now();
        let out = splitter.chunk(&mix, number(5, 1), false);
        println!("chunk took {:.3} s", started.elapsed().as_secs_f32());
        for ((stem, ours), theirs) in out.iter().zip(reference.as_chunks::<{ 2 * CHUNK }>().0) {
            let (mut signal, mut noise, mut worst) = (0f64, 0f64, 0f32);
            for (a, b) in ours.iter().flatten().zip(theirs) {
                signal += (*b as f64).powi(2);
                noise += (*a as f64 - *b as f64).powi(2);
                worst = worst.max((a - b).abs());
            }
            println!(
                "  {:7} {:6.1} dB below the stem, worst sample off by {worst:.2e}",
                stem.name(),
                10.0 * (signal / noise).log10()
            );
        }
    }
}
