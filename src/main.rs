use anyhow::{Context, Result, bail};
use clap::{Parser, Subcommand};
use std::path::PathBuf;

use maolan_vocal::{
    BackendChoice, RvcConfig, RvcPipeline, audio, burn_rvc, download::ensure_rvc_v2_model,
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
