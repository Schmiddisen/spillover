//! How long work will take on this computer, guessed before there is a model to try.

use crate::cpu;
use crate::gpu::Gpu;
use crate::model::{CHUNK, Model, Quality, RATE};
use crate::splitter::{Device, cpu_name};

/// Seconds spent finding out. GPUs that rest take a while to wake up.
const TRIAL: f64 = 0.4;

#[derive(Debug, Clone)]
pub struct Machine {
    /// Of the GPU or processor.
    pub name: String,
    pub gpu: bool,
    /// Multiplications per second.
    speed: f64,
}

impl Machine {
    pub fn measure(device: Device, gpu: Option<&str>) -> Self {
        if device != Device::Cpu
            && let Ok((gpu, name)) = Gpu::open(gpu)
        {
            return Self { name, gpu: true, speed: gpu.speed(TRIAL) };
        }
        Self { name: cpu_name(), gpu: false, speed: cpu::speed(TRIAL) }
    }

    /// Seconds of work on a song this long.
    pub fn seconds(&self, model: Model, quality: Quality, song: f32) -> f32 {
        let hop = CHUNK / quality.overlap();
        // Songs are padded by what does not overlap at their ends.
        let chunks = ((song as f64 * RATE as f64 + (CHUNK - hop) as f64) / hop as f64).ceil();
        // Multiplications a chunk is worth, by how long it took where the speed was known.
        let work = match (model, quality.passes()) {
            (Model::Small, _) => 4.2e12,
            (Model::Large, 1) => 5.2e13,
            (Model::Large, _) => 1.46e14,
        };
        (chunks * work / self.speed) as f32
    }
}
