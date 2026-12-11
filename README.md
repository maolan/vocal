# Maolan Vocal

Native RVC voice conversion in Rust with Burn.

## Convert speech

Run native inference with the default F0-conditioned 40 kHz generator:

```sh
cargo run -- infer --input-wav speech.wav --output-wav converted.wav
```

The default is a pretrained generator base rather than a finished target voice. With the two [trained VCTK voices](voices/README.md) installed, use the target-speaker presets instead:

```sh
cargo run -- infer --direction male-to-female --input-wav speech.wav --output-wav feminine.wav
cargo run -- infer --direction female-to-male --input-wav speech.wav --output-wav masculine.wav
```

The presets select target speakers p231 and p226 and transpose the source pitch by +7 and −7 semitones respectively. Override with `--pitch-shift-semitones`, including zero. Use `--burnpack` to select another converted voice with its adjacent JSON manifest and `--speaker-id` for a multispeaker checkpoint. Set `RVC_VOICE_DIR` to move the preset voices.

Native inference extracts HuBERT features from 16 kHz audio, estimates pitch with RMVPE for F0 generators, runs the speaker-conditioned inverse flow and synthesizes the waveform at the generator sample rate. Non-F0 models apply any requested pitch shift after synthesis. The pipeline resamples the result to the requested output rate. Select `--backend cpu` for Flex execution.

### Model downloads

Model resolution follows Maolan Generate's Hugging Face workflow. Without local overrides, inference downloads the required files into the standard Hugging Face cache with progress output and reuses cached snapshots on later runs:

- HuBERT: [`maolandaw/HuBERT`](https://huggingface.co/maolandaw/HuBERT)
- RMVPE: [`maolandaw/RMVPE`](https://huggingface.co/maolandaw/RMVPE), downloaded only for F0-conditioned generators
- RVC v2 generators: [`maolandaw/RVC-v2`](https://huggingface.co/maolandaw/RVC-v2)

`f0G40k.bpk` is the default, so inference selects and downloads it with its adjacent JSON manifest when `--burnpack` is omitted. Use `--burnpack` only to select a different generator or a local checkpoint. The available Hub names are `G32k.bpk`, `G40k.bpk`, `G48k.bpk`, `f0G32k.bpk`, `f0G40k.bpk`, and `f0G48k.bpk`. These are pretrained generator bases, not finished target-speaker voices.

An existing `--burnpack` path is used locally. A missing custom path is an error rather than a Hub lookup. Override the companion models with `--hubert` and `--rmvpe` or `HUBERT_BPK` and `RMVPE_BPK`; explicit paths must exist. `HF_HUB_CACHE`, `HUGGINGFACE_HUB_CACHE`, and `HF_HOME` control the download cache location. The first run needs network access; subsequent runs reuse the cached files through `hf-hub`.

## Library use

The crate exposes both the `vocal` CLI and a reusable Rust library. Inference
accepts and returns mono `f32` samples, so callers do not need to use WAV files:

```rust
use maolan_vocal::{BackendChoice, RvcConfig, RvcPipeline};

let mut config = RvcConfig::default();
config.backend = BackendChoice::Vulkan;

let pipeline = RvcPipeline::new(config)?;
let converted = pipeline.infer(&input_samples, input_sample_rate)?;
let output_sample_rate = pipeline.target_sr();
```

The `audio` module provides WAV helpers, while `burn_rvc` exposes model
inspection and PyTorch conversion tools. Inference is synchronous; GUI callers
should run it on a worker thread.

Maolan launches a sibling `maolan-vocal` worker for audio-clip conversion. The
worker uses this library in a separate OS process, with length-prefixed JSON IPC
for requests, model-download progress, errors, and completion. The DAW itself
does not initialize the RVC pipeline or its GPU backend.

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
- `src/download.rs`: Hugging Face model resolution and cached downloads
- `src/download_progress.rs`: download progress display
- `src/audio.rs`: WAV I/O
- `src/runtime.rs`: backend selection and tensor-based audio/model processing
- `src/retrieval.rs`: retrieval index storage
- `src/pipeline.rs`: end-to-end inference pipeline and sequential post-processing

## Compatibility

Manifest-backed standard RVC checkpoints use native inference. Legacy BurnPacks without a manifest retain the earlier audio effects path. Explicitly setting `burnpack_path` to `None` in Rust or `null` in JSON also selects that path instead of the default native generator. Native conversion currently runs without a FAISS retrieval index.
