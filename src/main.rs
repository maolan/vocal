use anyhow::{Context, Result, anyhow, bail, ensure};
use clap::{Parser, Subcommand};
use std::io::{self, Write};
use std::panic::{self, AssertUnwindSafe};
use std::path::PathBuf;

use maolan_vocal::{
    BackendChoice, RvcConfig, RvcPipeline, audio, burn_rvc,
    download::ensure_rvc_v2_model,
    download_progress::ipc_stdout,
    ipc::{
        IPC_MODE_ENV, VocalError, VocalProgress, VocalRequest, VocalResponse, read_ipc_message,
        write_ipc_message,
    },
};

#[derive(Parser, Debug)]
#[command(name = "vocal", about = "Rust RVC-style voice conversion pipeline")]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Clone, Copy, Debug, clap::ValueEnum)]
enum Direction {
    MaleToFemale,
    FemaleToMale,
}

#[derive(Subcommand, Debug)]
enum Commands {
    Infer {
        #[arg(
            long,
            value_enum,
            help = "Compute backend (default: metal on macOS, vulkan elsewhere)"
        )]
        backend: Option<BackendChoice>,
        #[arg(long)]
        input_wav: PathBuf,
        /// Local HuBERT BurnPack; downloads maolandaw/HuBERT when omitted.
        #[arg(long)]
        hubert: Option<PathBuf>,
        /// Select a VCTK target voice and a starting pitch shift.
        #[arg(long, value_enum)]
        direction: Option<Direction>,
        /// Local RMVPE BurnPack; downloads maolandaw/RMVPE when required and omitted.
        #[arg(long)]
        rmvpe: Option<PathBuf>,
        #[arg(long)]
        speaker_id: Option<usize>,
        #[arg(long)]
        output_wav: PathBuf,
        #[arg(long)]
        config: Option<PathBuf>,
        /// Local BurnPack or RVC-v2 filename (default: f0G40k.bpk).
        #[arg(long)]
        burnpack: Option<PathBuf>,
        #[arg(long, allow_hyphen_values = true)]
        pitch_shift_semitones: Option<i32>,
        #[arg(long)]
        index_mix: Option<f32>,
        #[arg(long)]
        rms_mix_rate: Option<f32>,
        #[arg(long)]
        target_sr: Option<u32>,
        #[arg(long, default_value_t = false)]
        force_female_extreme: bool,
    },
    NewConfig {
        #[arg(long)]
        output: PathBuf,
    },
    InspectBurnpack {
        #[arg(long)]
        model: PathBuf,
    },
    DumpBurnpack {
        #[arg(long)]
        model: PathBuf,
        #[arg(long, default_value_t = 200)]
        limit: usize,
    },
    ConvertPth {
        #[arg(long)]
        input: PathBuf,
        #[arg(long)]
        output: PathBuf,
        #[arg(long)]
        top_level_key: Option<String>,
        #[arg(long)]
        f32: bool,
    },
    ConvertRvc {
        #[arg(long)]
        input: PathBuf,
        #[arg(long)]
        output: PathBuf,
        #[arg(long)]
        config: Option<PathBuf>,
        #[arg(long)]
        version: Option<String>,
        #[arg(long)]
        f0: Option<bool>,
    },
}

fn main() -> Result<()> {
    if std::env::var_os(IPC_MODE_ENV).is_some() {
        return run_ipc();
    }

    let cli = Cli::parse();
    match cli.command {
        Commands::NewConfig { output } => {
            let cfg = RvcConfig::default();
            let text = serde_json::to_string_pretty(&cfg)?;
            std::fs::write(&output, text)
                .with_context(|| format!("failed writing {}", output.display()))?;
            println!("wrote {}", output.display());
        }
        Commands::InspectBurnpack { model } => {
            let model = burn_rvc::BurnRvcModel::from_burnpack(ensure_rvc_v2_model(&model)?)?;
            println!("{}", model.summary());
            if let Some(name) = model.first_tensor_name() {
                println!("first_tensor={name}");
            }
        }
        Commands::DumpBurnpack { model, limit } => {
            let model = burn_rvc::BurnRvcModel::from_burnpack(ensure_rvc_v2_model(&model)?)?;
            for line in model.dump_tensors(limit) {
                println!("{line}");
            }
        }
        Commands::ConvertPth {
            input,
            output,
            top_level_key,
            f32,
        } => {
            let conversion =
                burn_rvc::convert_pth_with_options(&input, &output, top_level_key.as_deref(), f32)?;
            println!(
                "converted {} tensors: {} -> {}",
                conversion.tensors.len(),
                input.display(),
                output.display()
            );
        }
        Commands::ConvertRvc {
            input,
            output,
            config,
            version,
            f0,
        } => {
            let options = burn_rvc::RvcConversionOptions {
                config_path: config,
                version,
                f0,
            };
            let conversion = burn_rvc::convert_rvc_to_burnpack(&input, &output, options)?;
            println!(
                "converted {} tensors: {} -> {} (manifest {})",
                conversion.tensors.len(),
                input.display(),
                output.display(),
                output.with_extension("json").display()
            );
        }
        Commands::Infer {
            backend,
            input_wav,
            hubert,
            direction,
            rmvpe,
            speaker_id,
            output_wav,
            config,
            burnpack,
            pitch_shift_semitones,
            index_mix,
            rms_mix_rate,
            target_sr,
            force_female_extreme,
        } => {
            let mut cfg = if let Some(path) = config {
                let text = std::fs::read_to_string(&path)
                    .with_context(|| format!("failed reading {}", path.display()))?;
                serde_json::from_str::<RvcConfig>(&text).context("invalid config JSON")?
            } else {
                RvcConfig::default()
            };

            cfg.hubert_path = hubert.or(cfg.hubert_path);
            cfg.rmvpe_path = rmvpe.or(cfg.rmvpe_path);
            if let Some(id) = speaker_id {
                cfg.speaker_id = id;
            }
            if let Some(backend) = backend {
                cfg.backend = backend;
            }
            if let Some(direction) = direction {
                let (model, shift) = match direction {
                    Direction::MaleToFemale => ("p231.bpk", 7),
                    Direction::FemaleToMale => ("p226.bpk", -7),
                };
                let dir = std::env::var_os("RVC_VOICE_DIR")
                    .map(PathBuf::from)
                    .unwrap_or_else(|| PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("voices"));
                cfg.burnpack_path = Some(dir.join(model));
                cfg.pitch_shift_semitones = shift;
            }
            if let Some(shift) = pitch_shift_semitones {
                cfg.pitch_shift_semitones = shift;
            }
            if let Some(value) = index_mix {
                cfg.index_mix = value;
            }
            if let Some(value) = rms_mix_rate {
                cfg.rms_mix_rate = value;
            }
            if let Some(value) = target_sr {
                cfg.target_sr = value;
            }
            cfg.force_female_extreme |= force_female_extreme;
            if let Some(path) = burnpack {
                cfg.burnpack_path = Some(path);
            }

            if !(0.0..=1.0).contains(&cfg.index_mix) {
                bail!("--index-mix must be in [0,1]");
            }
            if !(0.0..=1.0).contains(&cfg.rms_mix_rate) {
                bail!("--rms-mix-rate must be in [0,1]");
            }

            let pipe = RvcPipeline::new(cfg)?;
            let (x, sr) = audio::read_wav_mono(&input_wav)?;
            let y = pipe.infer(&x, sr)?;
            audio::write_wav_mono(&output_wav, &y, pipe.target_sr())?;
            println!("wrote {}", output_wav.display());
        }
    }
    Ok(())
}

fn run_ipc() -> Result<()> {
    let mut stdin = io::stdin().lock();
    let mut stdout = ipc_stdout();
    let request: VocalRequest = read_ipc_message(&mut stdin)?;
    match panic::catch_unwind(AssertUnwindSafe(|| run_conversion(&request, &mut stdout))) {
        Ok(Ok(response)) => {
            write_ipc_message(&mut stdout, &response)?;
            Ok(())
        }
        Ok(Err(err)) => {
            let error = VocalError {
                error: format!("{err:#}"),
            };
            let _ = write_ipc_message(&mut stdout, &error);
            Err(err)
        }
        Err(payload) => {
            let message = payload
                .downcast_ref::<&str>()
                .map(|value| (*value).to_string())
                .or_else(|| payload.downcast_ref::<String>().cloned())
                .unwrap_or_else(|| "unknown panic".to_string());
            let err = anyhow!("vocal worker panicked: {message}");
            let _ = write_ipc_message(
                &mut stdout,
                &VocalError {
                    error: err.to_string(),
                },
            );
            Err(err)
        }
    }
}

fn run_conversion(request: &VocalRequest, stdout: &mut impl Write) -> Result<VocalResponse> {
    ensure!(request.length_frames > 0, "clip region must not be empty");
    ensure!(request.config.target_sr > 0, "invalid output sample rate");
    progress(stdout, "input", 0.0, "Reading clip audio")?;
    let (samples, channels, source_rate) = audio::read_wav_interleaved(&request.input_path)?;
    let target_rate = request.config.target_sr;
    let source_offset = timeline_frame_to_source(request.offset_frames, source_rate, target_rate);
    let source_length = timeline_frame_to_source(request.length_frames, source_rate, target_rate);
    let mono = mono_region(&samples, channels, source_offset, source_length)?;

    progress(stdout, "model", 0.1, "Loading voice models")?;
    let pipeline =
        RvcPipeline::new(request.config.clone()).context("failed to load RVC pipeline")?;
    progress(stdout, "conversion", 0.4, "Converting clip")?;
    let converted = pipeline.infer(&mono, source_rate)?;
    let frames = converted.len();
    let rendered = duplicate_channels(&converted, channels);

    if let Some(parent) = request.output_path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent)
            .with_context(|| format!("failed to create {}", parent.display()))?;
    }
    progress(stdout, "output", 0.9, "Writing converted clip")?;
    audio::write_wav_interleaved(&request.output_path, &rendered, channels, target_rate)?;
    Ok(VocalResponse {
        channels,
        frames,
        sample_rate_hz: target_rate,
    })
}

fn timeline_frame_to_source(frame: usize, source_rate: u32, timeline_rate: u32) -> usize {
    let scaled =
        (frame as u128 * source_rate as u128 + timeline_rate as u128 / 2) / timeline_rate as u128;
    usize::try_from(scaled).unwrap_or(usize::MAX)
}

fn mono_region(
    samples: &[f32],
    channels: usize,
    offset_frames: usize,
    length_frames: usize,
) -> Result<Vec<f32>> {
    ensure!(channels > 0, "audio must have at least one channel");
    ensure!(
        samples.len().is_multiple_of(channels),
        "interleaved input is not a whole number of frames"
    );
    let input_frames = samples.len() / channels;
    ensure!(
        offset_frames < input_frames,
        "clip offset is outside the source"
    );
    let end = offset_frames
        .saturating_add(length_frames)
        .min(input_frames);
    ensure!(end > offset_frames, "clip region must not be empty");

    let mut mono = Vec::with_capacity(end - offset_frames);
    for frame in offset_frames..end {
        let start = frame * channels;
        let sum = samples[start..start + channels].iter().sum::<f32>();
        mono.push(sum / channels as f32);
    }
    Ok(mono)
}

fn duplicate_channels(samples: &[f32], channels: usize) -> Vec<f32> {
    let mut output = Vec::with_capacity(samples.len() * channels);
    for &sample in samples {
        for _ in 0..channels {
            output.push(sample);
        }
    }
    output
}

fn progress(stdout: &mut impl Write, phase: &str, progress: f32, operation: &str) -> Result<()> {
    write_ipc_message(
        stdout,
        &VocalProgress {
            phase: phase.to_string(),
            progress,
            operation: operation.to_string(),
        },
    )
}

#[cfg(test)]
mod tests {
    use super::{duplicate_channels, mono_region, timeline_frame_to_source};

    #[test]
    fn timeline_region_is_scaled_to_source_rate() {
        assert_eq!(timeline_frame_to_source(48_000, 16_000, 48_000), 16_000);
        assert_eq!(timeline_frame_to_source(9_600, 16_000, 48_000), 3_200);
        assert_eq!(timeline_frame_to_source(1_600, 48_000, 16_000), 4_800);
    }

    #[test]
    fn region_contains_only_requested_frames() {
        let samples = [0.0, 1.0, 0.5, -0.5, 1.0, 1.0, -1.0, -1.0];
        let mono = mono_region(&samples, 2, 1, 2).expect("region");
        assert_eq!(mono, vec![0.0, 1.0]);
    }

    #[test]
    fn output_channels_match_input_channels() {
        assert_eq!(
            duplicate_channels(&[0.25, -0.5], 2),
            [0.25, 0.25, -0.5, -0.5]
        );
    }
}
