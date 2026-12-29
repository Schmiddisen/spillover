//! The released models and the shape of their networks.

pub const RATE: u32 = 44_100;
pub const WINDOW: usize = 2048;
pub const HOP: usize = 441;
pub const BINS: usize = WINDOW / 2 + 1;
/// Songs are separated in chunks of 8 seconds.
pub const CHUNK: usize = 8 * RATE as usize;
/// Width of the attention heads in the separators.
pub const HEAD: usize = 64;
/// Width of the encoder's features.
pub const FEATURES: usize = 1024;
/// Mel frames and bins covered by one token of the encoder.
pub const PATCH: (usize, usize) = (4, 16);
/// Encoder tokens per time step.
pub const PATCHES: usize = 8;

pub const WEIGHTS_URL: &str = "https://huggingface.co/facebook/stem-fission/resolve/main";

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Stem {
    Vocals,
    Drums,
    Bass,
    Other,
}

impl Stem {
    pub const ALL: [Stem; 4] = [Stem::Vocals, Stem::Drums, Stem::Bass, Stem::Other];

    pub fn name(self) -> &'static str {
        match self {
            Stem::Vocals => "vocals",
            Stem::Drums => "drums",
            Stem::Bass => "bass",
            Stem::Other => "other",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Model {
    Small,
    Large,
}

/// A file of weights on Hugging Face. Its name ends in the start of its SHA-256.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Weights {
    pub file: &'static str,
    pub bytes: u64,
    pub sha256: &'static str,
}

#[derive(Debug, Clone, Copy)]
pub struct EncoderShape {
    pub dim: usize,
    pub depth: usize,
    pub heads: usize,
}

#[derive(Debug, Clone, Copy)]
pub struct SeparatorShape {
    pub stems: usize,
    pub dim: usize,
    pub heads: usize,
    pub bands: usize,
    pub spectral_dim: usize,
    pub spectral_heads: usize,
    pub feature_layers: usize,
    /// Refinement passes with their own embedding, or 0 for a single pass.
    pub passes: usize,
    pub strides: [usize; 8],
    pub conv_kernel: usize,
    pub value_gain: bool,
}

impl SeparatorShape {
    /// Sources the network estimates: the stems, and the rest when it refines.
    pub fn outputs(&self) -> usize {
        self.stems + (self.passes > 0) as usize
    }

    pub fn inputs(&self) -> usize {
        if self.passes > 0 { self.outputs() } else { 1 }
    }
}

const SMALL: SeparatorShape = SeparatorShape {
    stems: 4,
    dim: 384,
    heads: 6,
    bands: 128,
    spectral_dim: 128,
    spectral_heads: 4,
    feature_layers: 25,
    passes: 0,
    strides: [1, 2, 4, 8, 8, 4, 2, 1],
    conv_kernel: 9,
    value_gain: true,
};

const LARGE: SeparatorShape = SeparatorShape {
    stems: 1,
    dim: 512,
    heads: 8,
    bands: 256,
    spectral_dim: 192,
    spectral_heads: 8,
    feature_layers: 33,
    passes: 3,
    strides: [1; 8],
    conv_kernel: 0,
    value_gain: false,
};

impl Model {
    pub const ALL: [Model; 2] = [Model::Small, Model::Large];

    pub fn name(self) -> &'static str {
        match self {
            Model::Small => "v1-Small",
            Model::Large => "v1-Large",
        }
    }

    /// What people call it.
    pub fn title(self) -> &'static str {
        match self {
            Model::Small => "Small",
            Model::Large => "Large",
        }
    }

    pub fn encoder(self) -> (EncoderShape, Weights) {
        match self {
            Model::Small => (
                EncoderShape { dim: 1024, depth: 24, heads: 16 },
                Weights {
                    file: "stem-fission-v1-Small-encoder-da2aaa09.pt",
                    bytes: 1_612_655_987,
                    sha256: "da2aaa09c546e89a4cb7329797e0dc8c7430befb42652e62fe184f6b71b3ceee",
                },
            ),
            Model::Large => (
                EncoderShape { dim: 1280, depth: 32, heads: 16 },
                Weights {
                    file: "stem-fission-v1-Large-encoder-8045edcd.pt",
                    bytes: 3_358_700_595,
                    sha256: "8045edcdb23bb2c459b9a8ffc6d4654a3938d0bc255d7e64f1b551ba56318269",
                },
            ),
        }
    }

    /// The networks of this model, and the stems each one returns, in order.
    pub fn separators(self) -> (SeparatorShape, &'static [(&'static [Stem], Weights)]) {
        match self {
            Model::Small => (
                SMALL,
                &[(
                    &[Stem::Drums, Stem::Bass, Stem::Other, Stem::Vocals],
                    Weights {
                        file: "stem-fission-v1-Small-separator-967e9642.pt",
                        bytes: 161_745_483,
                        sha256: "967e9642af28005e741453542be00846cccb0dbd58bff67c0164514f60ebcef3",
                    },
                )],
            ),
            Model::Large => (
                LARGE,
                &[
                    (
                        &[Stem::Vocals],
                        Weights {
                            file: "stem-fission-v1-Large-vocals-9b7b98a7.pt",
                            bytes: 259_305_076,
                            sha256: "9b7b98a72ad7f755ece33f4487fbeaedb1675a5706ea5548097a0d4332ce6331",
                        },
                    ),
                    (
                        &[Stem::Drums],
                        Weights {
                            file: "stem-fission-v1-Large-drums-d6cba0a7.pt",
                            bytes: 259_293_975,
                            sha256: "d6cba0a7d0a549e09a0ade99a0e9678b76b4d3e05b6840b868324fe23a35fac2",
                        },
                    ),
                    (
                        &[Stem::Bass],
                        Weights {
                            file: "stem-fission-v1-Large-bass-ebeedc44.pt",
                            bytes: 259_293_690,
                            sha256: "ebeedc44bbda1b64a4640c20b218326ae4bb34ce2ac99e070b604f1d72b54f5d",
                        },
                    ),
                ],
            ),
        }
    }

    /// Every file this model needs.
    pub fn weights(self) -> impl Iterator<Item = Weights> {
        std::iter::once(self.encoder().1).chain(self.separators().1.iter().map(|(_, w)| *w))
    }

    /// Bytes a graphics card should have to keep all of it there, with room for the desktop.
    /// Smaller ones get the encoder anew for every chunk.
    pub fn memory(self) -> u64 {
        match self {
            Model::Small => 2_700_000_000,
            Model::Large => 5_700_000_000,
        }
    }

    /// Bytes of graphics memory it was seen to use, with all of it there or taking turns.
    pub fn uses(self, turns: bool) -> u64 {
        match (self, turns) {
            (Model::Small, false) => 2_300_000_000,
            (Model::Small, true) => 1_400_000_000,
            (Model::Large, false) => 4_400_000_000,
            (Model::Large, true) => 2_600_000_000,
        }
    }

    pub fn default_quality(self) -> Quality {
        match self {
            Model::Small => Quality::High,
            Model::Large => Quality::Highest,
        }
    }

    /// Qualities that differ. Medium only leaves out refinement, which the small model
    /// does not do anyway.
    pub fn qualities(self) -> &'static [Quality] {
        match self {
            Model::Small => &[Quality::High, Quality::Highest],
            Model::Large => &Quality::ALL,
        }
    }

    /// The one of [`Self::qualities`] that `quality` amounts to.
    pub fn quality(self, quality: Quality) -> Quality {
        if self.qualities().contains(&quality) { quality } else { self.default_quality() }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Quality {
    Medium,
    High,
    Highest,
}

impl Quality {
    pub const ALL: [Quality; 3] = [Quality::Medium, Quality::High, Quality::Highest];

    pub fn name(self) -> &'static str {
        match self {
            Quality::Medium => "medium",
            Quality::High => "high",
            Quality::Highest => "highest",
        }
    }

    /// Refinement passes, which only the large model makes.
    pub fn passes(self) -> usize {
        if self == Quality::Medium { 1 } else { 3 }
    }

    /// Chunks that cover each sample.
    pub fn overlap(self) -> usize {
        if self == Quality::Highest { 4 } else { 2 }
    }
}

/// Name for the folder with the stems of `song`, which tells results of different
/// models and qualities apart.
pub fn folder_name(song: &std::path::Path, model: Model, quality: Quality) -> String {
    let name = song.file_stem().unwrap_or_default().to_string_lossy();
    let name = if name.is_empty() { "Song".into() } else { name };
    format!("{name} ({}, {})", model.title(), model.quality(quality).name())
}
