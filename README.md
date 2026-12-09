# dfn3_rs

A standalone Rust library for streaming speech enhancement, derived from
[DeepFilterNet3](https://github.com/Rikorose/DeepFilterNet) and optimized for
48 kHz mono audio. The embedded model uses FP16 matrices with FP32 computation,
recurrent state, normalization, biases, and DSP. Construction allocates;
processing, parameter updates, and reset perform no heap allocations, locks, or
file I/O.

## Fork history

This is a fork of a fork:

1. [TanixLu/dfn3_rs 0.1.2][tanix]: the original allocation-free Rust port of
   DeepFilterNet3, without tract or ONNX at runtime.
2. [orvia-audio/dfn3_rs](https://github.com/orvia-audio/dfn3_rs): batches two
   channels per weight read on AVX2 (`process_pair`), splits identical streams
   (`copy_stream_from`), speeds up the portable kernel and shares FFT plans and
   scratch buffers.
3. This fork:
   - Fixes the ERB decoder's transposed convolutions, which read the previous
     frame's activations instead of zero padding. Above 12 kHz the error against
     upstream's tract pipeline drops from about -30 dB to -80 dB.
   - Adds upstream's low-latency model behind the `low-latency` feature: 10 ms
     of delay instead of 30 ms. Its output stays within about -75 dB of tract.
   - Stores every weight matrix in FP16, making inference 1.13x (standard) and
     1.2x (low-latency) faster at the same accuracy against tract.
   - Runs every inference stage by default. The previous -10/30/20 dB thresholds
     lowered wideband PESQ by 0.6 to 0.8 on average, and by up to 1.2, on
     upstream's speech mixed with two noise recordings at 0, 10 and 20 dB.
   - Adds `scripts/pack_weights.py`, which regenerates both weight files from
     upstream's ONNX exports.

Comparisons used upstream DeepFilterNet at revision `7b14b89`.

[tanix]: https://github.com/TanixLu/dfn3_rs/tree/d65d0d12227dc8076ee9ac33b4ff52b1c2e7f1bb

## Models

|                       | Standard (default)    | Low-latency           |
| --------------------- | --------------------- | --------------------- |
| Cargo feature         |                       | `low-latency`         |
| Algorithmic delay     | 1,440 samples (30 ms) | 480 samples (10 ms)   |
| Weights               | 4,301,760 bytes       | 19,537,344 bytes      |
| Time per 10 ms frame* | 0.15 ms               | 0.59 ms               |

\* One thread of an Intel Core Ultra X7 358H, all stages running.

The feature selects the model at compile time; `ALGORITHM_DELAY`, `WEIGHTS_SIZE`
and the embedded weights follow it. x86-64 CPUs with AVX2, FMA and F16C use
SIMD kernels; other CPUs, including Apple silicon, use a portable path.

## Usage

```rust
use dfn3_rs::{Denoiser, FRAME_SIZE};

let mut denoiser = Denoiser::new(); // Allocates: construct outside the audio callback.
denoiser.set_attenuation_limit(24.0); // Optional: keep some background noise.

// Finite, normalized 48 kHz mono PCM in blocks of FRAME_SIZE (480) samples.
let input = [0.0_f32; FRAME_SIZE];
let mut output = [0.0_f32; FRAME_SIZE];
let local_snr_db = denoiser.process(&input, &mut output); // Delayed by ALGORITHM_DELAY.
```

`process_frame(&mut frame)` works in place. Audio I/O, resampling to 48 kHz,
buffering into 480-sample frames, channel routing, gain, and limiting are up to
the caller; output is not clipped. To flush the end of a stream, zero-pad the
last partial frame and process `ALGORITHM_DELAY / FRAME_SIZE` more zero frames.
Offline, drop the first `ALGORITHM_DELAY` output samples to compensate the delay.

`reset()` starts an unrelated stream and keeps the thresholds and attenuation
target. Before real-time use, process a few low-level nonzero frames and reset,
so the first callback does not pay to page in the weights.

### Noise reduction strength

`set_attenuation_limit(db)` limits how much noise is removed: 0 dB returns the
delayed input and 100 dB or more removes the limit (the default).
`set_attenuation_limit_smooth(db, duration)` ramps to a new limit sample by
sample; repeating the current target does not restart the ramp. Call either
between frames on the processing thread with finite values. The limit mixes the
enhanced output with a sample-aligned delayed copy of the input, which matches
upstream's spectral blend up to FFT rounding.

### Stage skipping

`set_thresholds(min, max_erb, max_df)` lets frames skip work based on the
model's local SNR estimate: below `min` the frame is muted, above `max_erb` it
passes through, and above `max_df` the deep filter is skipped. The default,
-15/35/35 dB, never skips because the estimate lies between -15 and 35 dB.
Upstream tract's -10/30/20 saves CPU but lowers quality (see Fork history).

### Silence and bypass

Exact digital silence puts the model to sleep after six frames, and a 0 dB
attenuation limit bypasses it; quiet nonzero audio always runs the model. When
audio resumes, delayed dry audio plays for one algorithmic delay while the model
warms up, then enhancement fades in over 20 ms. Recurrent state is discarded
while asleep. The delay never changes, and the reported local SNR is -15 dB
while the model is skipped.

### Multiple channels

Use one `Denoiser` per channel. `Denoiser::process_pair(&mut left, &mut right,
&inputs, &mut outputs)` processes two channels with one pass over the weights on
AVX2 CPUs and otherwise falls back to two `process` calls; the results match
processing each channel separately. `copy_stream_from(&source)` splits a channel
off another that has been receiving the same audio, without restarting it.

### External weights

The default `embedded-model` feature compiles the weights in (on Windows, into
the read-only `.dfn3` PE section). Without it, `Denoiser::new` and
`Model::embedded` are unavailable: load the file produced by
`scripts/pack_weights.py` into 64-byte-aligned memory that lives for the rest of
the process, then pass `Model::from_bytes(bytes)?` to `Denoiser::with_model`.
`from_bytes` checks the size against `WEIGHTS_SIZE` and the alignment; the model
is a copyable view that any number of denoisers can share.

## Building

`cargo build --release`, `cargo clippy --all-targets -- -D warnings` and
`cargo test --release`; add `--features low-latency` for the low-latency model.
`realfft` is the only dependency.

## License

MIT OR Apache-2.0. See [NOTICE](NOTICE), [LICENSE-MIT](LICENSE-MIT), and
[LICENSE-APACHE](LICENSE-APACHE) for model provenance and attribution.
