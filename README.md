# Maolan Vocal

Native RVC voice conversion in Rust with Burn.

## Convert speech

Run from this crate with the two [trained VCTK voices](voices/README.md) installed.

```sh
cargo run -- infer --direction male-to-female --input-wav speech.wav --output-wav feminine.wav
cargo run -- infer --direction female-to-male --input-wav speech.wav --output-wav masculine.wav
```

The presets select target speakers p231 and p226 and transpose the source pitch by +7 and −7 semitones respectively. Override with `--pitch-shift-semitones`, including zero. Use `--burnpack` to select another converted voice with its adjacent JSON manifest and `--speaker-id` for a multispeaker checkpoint. Set `RVC_VOICE_DIR` to move the preset voices.

Native inference extracts HuBERT features from 16 kHz audio, estimates pitch with RMVPE for F0 generators, runs the speaker-conditioned inverse flow and synthesizes the waveform at the generator sample rate. Non-F0 models apply any requested pitch shift after synthesis. The pipeline resamples the result to the requested output rate. Model locations default to `~/repos/HuBERT-burn/hubert_v2.bpk` and `~/repos/RMVPE-burn/rmvpe.bpk`. Override them with `--hubert` and `--rmvpe` or `HUBERT_BPK` and `RMVPE_BPK`. Select `--backend cpu` for Flex execution.

## Library use

The crate exposes both the `vocal` CLI and a reusable Rust library. Inference
accepts and returns mono `f32` samples, so callers do not need to use WAV files:

```rust
use maolan_vocal::{BackendChoice, RvcConfig, RvcPipeline};

let mut config = RvcConfig::default();
config.backend = BackendChoice::Vulkan;
config.burnpack_path = Some("rvc_model.bpk".into());

let pipeline = RvcPipeline::new(config)?;
let converted = pipeline.infer(&input_samples, input_sample_rate)?;
let output_sample_rate = pipeline.target_sr();
```

The `audio` module provides WAV helpers, while `burn_rvc` exposes model
inspection and PyTorch conversion tools. Inference is synchronous; GUI callers
should run it on a worker thread.

Maolan depends on this library and re-exports `RvcPipeline`, `RvcConfig` as
`VocalConfig`, and `BackendChoice` as `VocalBackendChoice`.

## Compute backends

Inference uses Burn 0.22 with Vulkan by default on FreeBSD, Linux, and Windows,
and Metal by default on macOS. Use `--backend cpu` for explicit CPU execution
through Burn's Flex backend, or `--backend vulkan` / `--backend metal` to select
a GPU API explicitly. GPU initialization errors are reported instead of silently
falling back to another backend.

## CLI

### Create config

```bash
cargo run --release -- new-config --output config.json
```

### Inference

```bash
cargo run --release -- infer \
  --backend vulkan \
  --input-wav input.wav \
  --output-wav output.wav \
  --burnpack rvc_model.bpk \
  --config config.json \
  --pitch-shift-semitones 3 \
  --rms-mix-rate 0.3 \
  --target-sr 48000
```

### Inspect a burnpack

```bash
cargo run --release -- inspect-burnpack --model rvc_model.bpk
```

### Convert PyTorch checkpoint to burnpack

```bash
cargo run --release -- convert-pth \
  --input model.pth \
  --output model.bpk \
  --top-level-key state_dict \
  --f32
```

Convert an RVC checkpoint and generate its adjacent JSON manifest. The converter
reads the embedded architecture configuration, preserves tensor layouts, and
converts half-precision weights to F32:

```bash
cargo run --release -- convert-rvc \
  --input model.pth \
  --output rvc_model.bpk
# writes rvc_model.bpk and rvc_model.json
```

Official pretrained checkpoints do not embed their architecture metadata. Supply
an upstream JSON config and the model settings explicitly in that case:

```bash
cargo run --release -- convert-rvc \
  --input f0G40k.pth \
  --output f0G40k.bpk \
  --config 40k.json \
  --version v2 \
  --f0 true
```

## Project layout

- `src/lib.rs`: public library API
- `src/main.rs`: CLI (`infer`, `new-config`)
- `src/config.rs`: RVC config schema
- `src/audio.rs`: WAV I/O
- `src/runtime.rs`: backend selection and tensor-based audio/model processing
- `src/retrieval.rs`: retrieval index storage
- `src/pipeline.rs`: end-to-end inference pipeline and sequential post-processing

## Compatibility

Manifest-backed standard RVC checkpoints use native inference. Legacy BurnPacks without a manifest and configurations without a model retain the earlier audio effects path. Native conversion currently runs without a FAISS retrieval index.
