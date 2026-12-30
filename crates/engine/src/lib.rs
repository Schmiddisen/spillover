//! Stem Fission, a music source separation model by Facebook Research, in Rust.
//!
//! [`Splitter`] loads a released model onto a GPU or the processor and splits
//! songs into vocals, drums, bass and the rest, exactly as the original does.

#[cfg(target_arch = "x86_64")]
mod avx;
pub mod checkpoint;
mod cpu;
pub mod decode;
pub mod dsp;
mod gpu;
pub mod model;
mod machine;
mod net;
mod splitter;
pub mod wav;

pub use decode::{Audio, decode, is_supported};
#[doc(hidden)]
pub use gpu::Gpu;
pub use machine::Machine;
pub use model::{Model, Quality, Stem, folder_name};
pub use splitter::{Device, Event, Look, Options, Splitter, Stems, locate};

#[derive(Debug)]
pub enum Error {
    Io(std::io::Error),
    Decode(String),
    Weights(String),
    Gpu(String),
    Empty,
    /// The caller asked to stop.
    Stopped,
}

impl std::error::Error for Error {}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        match self {
            Error::Io(e) => write!(f, "{e}"),
            Error::Decode(e) => write!(f, "This file cannot be read: {e}"),
            Error::Weights(e) => write!(f, "The model cannot be loaded: {e}"),
            Error::Gpu(e) => write!(f, "The GPU cannot be used: {e}"),
            Error::Empty => write!(f, "There is no sound in this file"),
            Error::Stopped => write!(f, "Stopped"),
        }
    }
}

impl From<std::io::Error> for Error {
    fn from(e: std::io::Error) -> Self {
        Error::Io(e)
    }
}
