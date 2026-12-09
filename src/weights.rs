//! Shared DFN3 weights: FP16 matrices, FP32 biases and convolution taps.

#[cfg(not(target_endian = "little"))]
compile_error!("dfn3_rs weights require little-endian storage");

use crate::dsp::{FFT, HOP};
use bytemuck::{Pod, Zeroable};
use std::io::{Error, ErrorKind, Read};
use std::path::Path;

/// The two upstream DeepFilterNet3 exports.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ModelKind {
    /// 30 ms of algorithmic delay.
    Standard,
    /// 10 ms of algorithmic delay and a larger network.
    LowLatency,
}

impl ModelKind {
    /// Size of the packed weights, which identifies the model.
    pub const fn weights_size(self) -> usize {
        match self {
            Self::Standard => 4_301_760,
            Self::LowLatency => 19_537_344,
        }
    }

    /// Algorithmic delay in samples: 1,440 (30 ms) or 480 (10 ms).
    pub const fn delay(self) -> usize {
        FFT - HOP + self.lookahead() * HOP
    }

    /// Name of the packed weight file written by `scripts/pack_weights.py`. The version changes
    /// with the packed format, so files from older releases can stay alongside newer ones.
    pub const fn file_name(self) -> &'static str {
        match self {
            Self::Standard => "dfn3_v1.bin",
            Self::LowLatency => "dfn3_ll_v1.bin",
        }
    }

    pub(crate) const fn lookahead(self) -> usize {
        match self {
            Self::Standard => 2,
            Self::LowLatency => 0,
        }
    }

    fn from_size(size: usize) -> Option<Self> {
        [Self::Standard, Self::LowLatency]
            .into_iter()
            .find(|kind| kind.weights_size() == size)
    }
}

#[cfg(feature = "embedded-model")]
#[repr(C, align(64))]
struct Aligned<T: ?Sized>(T);

// Put the bytes themselves, rather than a pointer, in a discoverable PE section.
#[cfg(feature = "embedded-model")]
#[cfg_attr(target_os = "windows", unsafe(link_section = ".dfn3"))]
static STANDARD: Aligned<[u8; ModelKind::Standard.weights_size()]> =
    Aligned(*include_bytes!("../weights/dfn3_v1.bin"));
#[cfg(feature = "embedded-model")]
#[cfg_attr(target_os = "windows", unsafe(link_section = ".dfn3"))]
static LOW_LATENCY: Aligned<[u8; ModelKind::LowLatency.weights_size()]> =
    Aligned(*include_bytes!("../weights/dfn3_ll_v1.bin"));

/// A validated view of packed weights, shared by any number of denoisers.
/// External storage must remain alive for the lifetime of the process.
#[derive(Clone, Copy)]
pub struct Model {
    bytes: &'static [u8],
    kind: ModelKind,
}

impl std::fmt::Debug for Model {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Model")
            .field("kind", &self.kind)
            .field("bytes", &self.bytes.len())
            .finish()
    }
}

impl Model {
    /// Borrow one of the library's embedded models without allocating.
    #[cfg(feature = "embedded-model")]
    pub fn embedded(kind: ModelKind) -> Self {
        let bytes: &'static [u8] = match kind {
            ModelKind::Standard => &STANDARD.0,
            ModelKind::LowLatency => &LOW_LATENCY.0,
        };
        Self { bytes, kind }
    }

    /// Reads a packed weight file into aligned memory that lives for the rest of the process.
    /// Load each model once, outside the audio callback, and share it between denoisers.
    pub fn load(path: impl AsRef<Path>) -> std::io::Result<Self> {
        #[derive(Clone, Copy, Pod, Zeroable)]
        #[repr(C, align(64))]
        struct Block([u8; 64]);

        let mut file = std::fs::File::open(path)?;
        let size = usize::try_from(file.metadata()?.len()).unwrap_or(usize::MAX);
        if ModelKind::from_size(size).is_none() {
            return Err(Error::new(ErrorKind::InvalidData, ModelError::Size));
        }
        // Model sizes are multiples of 64, so the blocks hold exactly the file.
        let mut blocks = vec![Block([0; 64]); size / 64];
        file.read_exact(bytemuck::cast_slice_mut(&mut blocks))?;
        let blocks: &'static [Block] = blocks.leak();
        Self::from_bytes(bytemuck::cast_slice(blocks))
            .map_err(|err| Error::new(ErrorKind::InvalidData, err))
    }

    /// Borrow external weights without allocating or copying.
    /// The bytes must use this library's packed tensor layout and little-endian
    /// representation. The size, which identifies the model, and the 64-byte base
    /// alignment are checked here.
    pub fn from_bytes(bytes: &'static [u8]) -> Result<Self, ModelError> {
        let kind = ModelKind::from_size(bytes.len()).ok_or(ModelError::Size)?;
        if !(bytes.as_ptr() as usize).is_multiple_of(64) {
            return Err(ModelError::Alignment);
        }
        Ok(Self { bytes, kind })
    }

    /// Which model the weights belong to.
    pub fn kind(self) -> ModelKind {
        self.kind
    }

    #[cfg(all(test, feature = "embedded-model"))]
    pub(crate) fn bytes(self) -> &'static [u8] {
        self.bytes
    }
}

/// External weights have the wrong size or base alignment.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ModelError {
    Size,
    Alignment,
}

impl std::fmt::Display for ModelError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::Size => "weight blob size matches no known model",
            Self::Alignment => "weight blob must be aligned to 64 bytes",
        })
    }
}

impl std::error::Error for ModelError {}

pub(crate) fn expand(w: u16) -> f32 {
    let magnitude = u32::from(w & 0x7fff);
    let normal = (magnitude << 13) + (112 << 23);
    let subnormal = ((magnitude as f32) * (1. / 16_777_216.)).to_bits();
    let special = (magnitude << 13) | 0x7f80_0000;
    let value = if magnitude < 1024 {
        subnormal
    } else if magnitude >= 0x7c00 {
        special
    } else {
        normal
    };
    f32::from_bits(value | (u32::from(w & 0x8000) << 16))
}

/// Matrix packed as `[n / 16][k][16]`.
/// `n` is padded to a multiple of 16.
#[derive(Clone, Copy)]
pub(crate) struct Mat {
    pub k: usize,
    pub n: usize,
    pub w: &'static [u16],
}

/// `groups` independent matrices stored back to back (block-diagonal linear).
#[derive(Clone, Copy)]
pub(crate) struct Grouped {
    pub groups: usize,
    pub mat: Mat,
}

impl Grouped {
    pub fn group(&self, g: usize) -> Mat {
        let len = self.mat.k * self.mat.n;
        Mat {
            w: &self.mat.w[g * len..][..len],
            ..self.mat
        }
    }
}

#[derive(Clone, Copy)]
pub(crate) struct Gru {
    pub w: Mat,
    pub r: Mat,
    pub bias_w: &'static [f32],
    pub bias_r: &'static [f32],
}

/// Sequential reader; every tensor starts on a 64-byte boundary.
pub(crate) struct Reader {
    bytes: &'static [u8],
}

impl Reader {
    pub fn new(model: Model) -> Self {
        Self { bytes: model.bytes }
    }

    /// Validated tensors start at 64-byte boundaries, so the cast cannot fail.
    /// scripts/pack_weights.py writes little-endian data.
    fn tensor<T: Pod>(&mut self, len: usize) -> &'static [T] {
        let size = len * size_of::<T>();
        let (head, rest) = self.bytes.split_at(size.next_multiple_of(64));
        self.bytes = rest;
        bytemuck::cast_slice(&head[..size])
    }

    /// Returns a padded FP32 tensor, including padding used by SIMD bias loads.
    pub fn take(&mut self, len: usize) -> &'static [f32] {
        self.tensor(len.next_multiple_of(16))
    }

    pub fn mat(&mut self, k: usize, n: usize) -> Mat {
        let n = n.next_multiple_of(16);
        Mat {
            k,
            n,
            w: self.tensor(k * n),
        }
    }

    pub fn grouped(&mut self, groups: usize, k: usize, n: usize) -> Grouped {
        let n = n.next_multiple_of(16);
        let w = self.tensor(groups * k * n);
        Grouped {
            groups,
            mat: Mat { k, n, w },
        }
    }

    /// A GRU whose input is as wide as its hidden state, as in every DFN3 layer.
    pub fn gru(&mut self, h: usize) -> Gru {
        Gru {
            w: self.mat(h, 3 * h),
            r: self.mat(h, 3 * h),
            bias_w: self.take(3 * h),
            bias_r: self.take(3 * h),
        }
    }

    pub fn finish(self) {
        assert!(self.bytes.is_empty(), "weight blob layout mismatch");
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn binary16_expansion_preserves_all_bit_patterns() {
        for w in 0..=u16::MAX {
            let exponent = (w >> 10) & 31;
            let mantissa = u32::from(w & 1023);
            let reference = match exponent {
                0 => ((mantissa as f32) * 2_f32.powi(-24)).to_bits(),
                31 => 0x7f80_0000 | (mantissa << 13),
                e => (u32::from(e + 112) << 23) | (mantissa << 13),
            } | (u32::from(w & 0x8000) << 16);
            assert_eq!(super::expand(w).to_bits(), reference);
        }
    }
}
