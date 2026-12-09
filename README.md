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
   - Adds upstream's low-latency model, chosen per denoiser at runtime: 10 ms of
     delay instead of 30 ms. Its output stays within about -75 dB of tract.
   - Loads weight files at runtime with `Model::load`, so applications can ship
     the weights separately from the binary.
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

|                       | Standard               | Low-latency              |
| --------------------- | ---------------------- | ------------------------ |
| `ModelKind`           | `Standard`             | `LowLatency`             |
| Algorithmic delay     | 1,440 samples (30 ms)  | 480 samples (10 ms)      |
| Weight file           | `dfn3_v1.bin`          | `dfn3_ll_v1.bin`         |
| Weights               | 4,301,760 bytes        | 19,537,344 bytes         |
| Time per 10 ms frame* | 0.15 ms                | 0.59 ms                  |

\* One thread of an Intel Core Ultra X7 358H, all stages running.

One build runs either model: each denoiser uses the model of the weights it is
given, and `denoiser.delay()` reports its delay in samples. x86-64 CPUs with
AVX2, FMA and F16C use SIMD kernels; other CPUs, including Apple silicon, use a
portable path.

## Usage

```rust
use dfn3_rs::{Denoiser, FRAME_SIZE};

let mut denoiser = Denoiser::new(); // Allocates: construct outside the audio callback.
denoiser.set_attenuation_limit(24.0); // Optional: keep some background noise.

// Normalized 48 kHz mono PCM in blocks of FRAME_SIZE (480) samples.
let input = [0.0_f32; FRAME_SIZE];
let mut output = [0.0_f32; FRAME_SIZE];
let local_snr_db = denoiser.process(&input, &mut output); // Delayed by denoiser.delay().
```

`process_frame(&mut frame)` works in place. Audio I/O, resampling to 48 kHz,
buffering into 480-sample frames, channel routing, gain, and limiting are up to
the caller; output is not clipped. To flush the end of a stream, zero-pad the
last partial frame and process `delay() / FRAME_SIZE` more zero frames. Offline,
drop the first `delay()` output samples to compensate the delay.

NaN input samples are treated as silence and samples beyond ±`INPUT_LIMIT`
(1000, 60 dB above full scale) are clamped, so corrupt input from an upstream
stage cannot leave the model in a broken state.

`reset()` starts an unrelated stream and keeps the thresholds and attenuation
target. Before real-time use, process a few low-level nonzero frames and reset,
so the first callback does not pay to page in the weights.

### Noise reduction strength

`set_attenuation_limit(db)` limits how much noise is removed: 0 dB returns the
delayed input and 100 dB or more removes the limit (the default).
`set_attenuation_limit_smooth(db, duration)` ramps to a new limit sample by
sample; repeating the current target does not restart the ramp. Call either
between frames on the processing thread; NaN is ignored. The limit mixes the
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

### Weights

The default `embedded-model` feature compiles both models in (on Windows, into
the read-only `.dfn3` PE section). `Model::embedded(kind)` selects one, and
`Denoiser::new()` uses the standard model.

To ship the weights separately, for example in a resources package, build with
`default-features = false` and load the files at startup:

```rust
use dfn3_rs::{Denoiser, Model, ModelKind};

// Once per model and process, outside the audio callback.
let model = Model::load(models_dir.join(ModelKind::LowLatency.file_name()))?;
// Per channel; every denoiser shares the loaded weights.
let mut denoiser = Denoiser::with_model(model);
```

`Model::load` reads the file into memory kept for the rest of the process and
rejects files whose size matches no model. File names carry the packed format's
version, so the files only change, and only need downloading again, when the
format does. `weights/` holds both files, and `scripts/pack_weights.py`
regenerates them from upstream's ONNX exports. `Model::from_bytes` accepts
weights already in 64-byte-aligned memory that lives for the rest of the process.

## Building

`cargo build --release`, `cargo clippy --all-targets -- -D warnings` and
`cargo test --release`, which covers both models. The dependencies are `realfft`
and `bytemuck`.

## License

MIT OR Apache-2.0. See [NOTICE](NOTICE), [LICENSE-MIT](LICENSE-MIT), and
[LICENSE-APACHE](LICENSE-APACHE) for model provenance and attribution.
