//! Closed native geometry set for DeepSeek-V4.1 and its DSpark drafter.
//!
//! The existing DeepSeek-V4-0731 entrypoints retain their original geometry
//! and shaders. These shapes select only the separately registered V4.1 ops.

/// Checkpoint and oracle geometries admitted by the V4.1 native primitives.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum DeepSeek41Shape {
    Main,
    Dspark,
    SyntheticMain,
    SyntheticDspark,
}

impl DeepSeek41Shape {
    pub const fn hidden_dim(self) -> usize {
        match self {
            Self::Main | Self::Dspark => 5120,
            Self::SyntheticMain | Self::SyntheticDspark => 1024,
        }
    }

    pub const fn experts(self) -> usize {
        match self {
            Self::Main => 384,
            Self::Dspark => 128,
            Self::SyntheticMain => 16,
            Self::SyntheticDspark => 8,
        }
    }

    pub const fn top_k(self) -> usize {
        match self {
            Self::Main | Self::SyntheticMain => 6,
            Self::Dspark | Self::SyntheticDspark => 3,
        }
    }

    pub const fn intermediate_dim(self) -> usize {
        match self {
            Self::Main | Self::Dspark => 2304,
            Self::SyntheticMain | Self::SyntheticDspark => 512,
        }
    }
}
