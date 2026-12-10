use anyhow::Result;

use crate::burn_rvc::BurnRvcModel;
use crate::config::RvcConfig;
use crate::retrieval::FeatureIndex;
use crate::runtime::{Compute, StyleFrame};

pub struct RvcPipeline {
    cfg: RvcConfig,
    compute: Compute,
    index: FeatureIndex,
    native: Option<NativePipeline>,
    burn_model: Option<BurnRvcModel>,
}

impl RvcPipeline {
    pub fn new(cfg: RvcConfig) -> Result<Self> {
        let compute = Compute::new(cfg.backend)?;
        let native = if cfg.hubert_path.is_some()
            || cfg.rmvpe_path.is_some()
            || cfg
                .burnpack_path
                .as_ref()
                .is_some_and(|p| p.with_extension("json").exists())
        {
            Some(NativePipeline::load(&cfg, &compute.device)?)
        } else {
            None
        };
        let burn_model = if native.is_some() {
            None
        } else {
            match &cfg.burnpack_path {
                Some(path) => Some(BurnRvcModel::from_burnpack(path)?),
                None => None,
            }
        };
        Ok(Self {
            cfg,
            compute,
            index: FeatureIndex::empty(),
            native,
            burn_model,
        })
    }

    pub fn target_sr(&self) -> u32 {
        self.cfg.target_sr
    }

    pub fn infer(&self, x: &[f32], sr: u32) -> Result<Vec<f32>> {
        if let Some(native) = &self.native {
            return native.infer(x, sr, &self.compute, &self.cfg);
        }
        let x48 = self.compute.resample_linear(x, sr, self.cfg.target_sr)?;
        let (units, f0) = self
            .compute
            .analyze(&x48, self.cfg.target_sr, self.cfg.hop_length)?;
        let _units = self
            .compute
            .blend(&self.index, &units, self.cfg.index_mix)?;
        let shift_ratio = 2.0_f32.powf(self.cfg.pitch_shift_semitones as f32 / 12.0);
        let f0 = self.compute.multiply(&f0, shift_ratio)?;
        let mut y = self
            .compute
            .pitch_shift_at_rate(&x48, shift_ratio, self.cfg.target_sr)?;

        if self.cfg.rms_mix_rate > 0.0 {
            let in_r = self.compute.rms(&x48)?;
            let out_r = self.compute.rms(&y)?;
            if out_r > 1.0e-7 {
                let gain = (in_r / out_r).powf(self.cfg.rms_mix_rate.clamp(0.0, 1.0));
                y = self.compute.multiply(&y, gain)?;
            }
        }
        if let Some(model) = &self.burn_model {
            apply_burnpack_voice_coloration(
                &self.compute,
                &self.cfg,
                &mut y,
                &f0,
                model.profile,
                model.neural.as_ref(),
            )?;
            if self.cfg.pitch_shift_semitones == 0 {
                let auto_semitones = if self.cfg.force_female_extreme { 12 } else { 7 };
                let ratio = 2.0_f32.powf(auto_semitones as f32 / 12.0);
                y = self
                    .compute
                    .pitch_shift_at_rate(&y, ratio, self.cfg.target_sr)?;
            }

            let mut lp = 0.0_f32;
            let mut hp_prev_x = 0.0_f32;
            let mut hp_prev_y = 0.0_f32;
            let lp_alpha = if self.cfg.force_female_extreme {
                0.30
            } else {
                0.22
            };
            let hp_alpha = if self.cfg.force_female_extreme {
                0.975
            } else {
                0.95
            };
            for s in &mut y {
                let x = *s;
                lp += lp_alpha * (x - lp);
                let hp = hp_alpha * (hp_prev_y + x - hp_prev_x);
                hp_prev_x = x;
                hp_prev_y = hp;
                let shaped = if self.cfg.force_female_extreme {
                    (lp * 0.35 + hp * 1.05).tanh()
                } else {
                    (lp * 0.55 + hp * 0.75).tanh()
                };
                *s = shaped.clamp(-0.98, 0.98);
            }
        }
        self.compute.finish()?;
        Ok(y)
    }
}

fn apply_burnpack_voice_coloration(
    compute: &Compute,
    cfg: &RvcConfig,
    y: &mut [f32],
    f0: &[f32],
    profile: crate::burn_rvc::RvcProfile,
    neural: Option<&crate::burn_rvc::NeuralCore>,
) -> Result<()> {
    if y.is_empty() {
        return Ok(());
    }
    let source = y.to_vec();
    let feminine_shift = 1.0 + profile.femininity * 0.35 * profile.speaker_strength;
    let frame_styles: Option<Vec<StyleFrame>> = neural
        .map(|core| compute.neural_styles(core, &source, f0, cfg.hop_length, feminine_shift))
        .transpose()?;

    let mut lp = 0.0_f32;
    let mut hp_prev_x = 0.0_f32;
    let mut hp_prev_y = 0.0_f32;
    let mut fir_hist = [0.0_f32; 7];
    let nyq = (cfg.target_sr as f32 * 0.5).max(1.0);
    let formant_hz = (900.0 * profile.formant_shift).clamp(200.0, 4_000.0);
    let lp_alpha = (formant_hz / nyq).clamp(0.01, 0.95);
    let hp_alpha = (0.92 + profile.brightness * 0.06).clamp(0.90, 0.995);
    let drive = 1.0 + profile.drive * 3.0;
    let identity_mix = if cfg.force_female_extreme {
        1.0
    } else {
        (0.82 + 0.16 * profile.speaker_strength).clamp(0.80, 0.99)
    };
    let mut tilt_lp = 0.0_f32;
    let mut band_lp = [0.0_f32; 8];
    let mut up_hists: Vec<Vec<Vec<f32>>> = neural
        .map(|n| {
            n.up_kernels
                .iter()
                .map(|stage| {
                    stage
                        .kernels
                        .iter()
                        .map(|k| vec![0.0_f32; k.len()])
                        .collect()
                })
                .collect()
        })
        .unwrap_or_default();
    let mut res_hists: Vec<Vec<Vec<f32>>> = neural
        .map(|n| {
            n.res_stages
                .iter()
                .map(|stage| {
                    stage
                        .kernels
                        .iter()
                        .map(|k| vec![0.0_f32; k.len()])
                        .collect()
                })
                .collect()
        })
        .unwrap_or_default();

    for (i, s) in y.iter_mut().enumerate() {
        let mut neural_tilt = 0.0_f32;
        let mut neural_air = 0.0_f32;
        let mut neural_formant = 1.0_f32;
        let mut band_gains = [0.0_f32; 8];
        if let Some(styles) = &frame_styles {
            let frame = i.checked_div(cfg.hop_length).unwrap_or(0);
            let style = styles
                .get(frame.min(styles.len().saturating_sub(1)))
                .copied()
                .unwrap_or_default();
            neural_tilt = style.tilt;
            neural_air = style.air;
            neural_formant = style.formant;
            band_gains = style.band_gains;
        }

        let x = *s;
        lp = lp + lp_alpha * (x - lp);
        let hp = hp_alpha * (hp_prev_y + x - hp_prev_x);
        hp_prev_x = x;
        hp_prev_y = hp;
        let airy =
            hp * (0.08 + 0.08 * profile.femininity * profile.speaker_strength + neural_air * 0.08);
        let formant_mix = (0.75 + profile.brightness * 0.25) * neural_formant.clamp(0.7, 1.4);
        // Source-filter style transform: preserve content while shifting timbre.
        tilt_lp += 0.03 * (x - tilt_lp);
        let tilt_hp = x - tilt_lp;
        let tilt = (0.75 + neural_tilt * 0.35).clamp(0.45, 1.35);
        // Optional checkpoint-derived decoder FIR shaping.
        let mut decoder_shaped = x;
        if let Some(core) = neural {
            fir_hist.rotate_right(1);
            fir_hist[0] = x;
            let mut pre = 0.0_f32;
            let mut post = 0.0_f32;
            for (k, v) in fir_hist.iter().enumerate() {
                pre += *v * core.conv_pre_kernel[k];
                post += *v * core.conv_post_kernel[k];
            }
            decoder_shaped = (pre * 0.6 + post * 0.4).tanh();

            // Decoder upsample-stack inspired shaping (simplified).
            if !core.up_kernels.is_empty() && up_hists.len() == core.up_kernels.len() {
                let mut stage_in = x;
                for (stage_idx, stage) in core.up_kernels.iter().enumerate() {
                    let stage_hists = &mut up_hists[stage_idx];
                    let mut accum = 0.0_f32;
                    let mut n = 0usize;
                    for (g, kernel) in stage.kernels.iter().enumerate() {
                        let hist = &mut stage_hists[g];
                        if hist.is_empty() {
                            continue;
                        }
                        hist.rotate_right(1);
                        hist[0] = stage_in;
                        let mut yk = 0.0_f32;
                        for i in 0..kernel.len() {
                            yk += hist[i] * kernel[i];
                        }
                        accum += yk;
                        n += 1;
                    }
                    if n > 0 {
                        stage_in = (accum / n as f32).tanh();
                    }
                }
                decoder_shaped = (decoder_shaped * 0.6 + stage_in * 0.4).tanh();
            }

            // Lightweight residual stack approximation from dec.resblocks.
            if !core.res_stages.is_empty() && res_hists.len() == core.res_stages.len() {
                let mut rs = decoder_shaped;
                for (si, stage) in core.res_stages.iter().enumerate() {
                    let stage_hists = &mut res_hists[si];
                    let mut branch_sum = 0.0_f32;
                    let mut branch_n = 0usize;
                    for (g, kernel) in stage.kernels.iter().enumerate() {
                        let hist = &mut stage_hists[g];
                        if hist.is_empty() {
                            continue;
                        }
                        hist.rotate_right(1);
                        hist[0] = rs;
                        let mut yk = 0.0_f32;
                        for (i, kv) in kernel.iter().enumerate() {
                            yk += hist[i] * *kv;
                        }
                        let gain = stage.gains.get(g).copied().unwrap_or(0.25);
                        branch_sum += yk * gain;
                        branch_n += 1;
                    }
                    if branch_n > 0 {
                        rs = (rs + (branch_sum / branch_n as f32) * 0.03).tanh();
                    }
                }
                decoder_shaped = (decoder_shaped * 0.5 + rs * 0.5).tanh();
            }
        }

        // Multi-channel conditioned path (decoder-style coarse approximation).
        let mut ch_sum = 0.0_f32;
        for c in 0..8 {
            let alpha = (0.03 + 0.08 * (c as f32 / 7.0)).clamp(0.01, 0.2);
            band_lp[c] += alpha * (x - band_lp[c]);
            let band = if c % 2 == 0 {
                band_lp[c]
            } else {
                x - band_lp[c]
            };
            ch_sum += band * band_gains[c];
        }
        let cond_shaped = (ch_sum * 0.35).tanh();

        let transformed =
            (lp * formant_mix + tilt_hp * tilt + airy + decoder_shaped * 0.25 + cond_shaped * 0.35)
                .tanh()
                * drive.tanh().max(0.6);
        let out = x * (1.0 - identity_mix) + transformed * identity_mix;
        *s = out.clamp(-0.98, 0.98);
    }
    Ok(())
}

struct NativePipeline {
    hubert: crate::hubert::HubertEncoder,
    pitch: Option<crate::rmvpe::Rmvpe>,
    generator: crate::native::Generator,
}
impl NativePipeline {
    fn load(cfg: &RvcConfig, device: &burn::tensor::Device) -> Result<Self> {
        use anyhow::Context;
        let companion = |path: &Option<std::path::PathBuf>, env: &str, relative: &str| {
            path.clone()
                .or_else(|| std::env::var_os(env).map(Into::into))
                .or_else(|| {
                    std::env::var_os("HOME")
                        .map(|h| std::path::PathBuf::from(h).join("repos").join(relative))
                })
                .with_context(|| format!("set {env} to the BurnPack path"))
        };
        let generator = crate::native::Generator::load(
            cfg.burnpack_path
                .as_deref()
                .context("native inference requires a generator BurnPack")?,
            device.clone(),
        )?;
        let hubert = crate::hubert::HubertEncoder::load(
            companion(&cfg.hubert_path, "HUBERT_BPK", "HuBERT-burn/hubert_v2.bpk")?,
            device.clone(),
        )?;
        let pitch = if generator.uses_pitch() {
            Some(crate::rmvpe::Rmvpe::load(
                &companion(&cfg.rmvpe_path, "RMVPE_BPK", "RMVPE-burn/rmvpe.bpk")?,
                device.clone(),
            )?)
        } else {
            None
        };
        Ok(Self {
            hubert,
            pitch,
            generator,
        })
    }
    fn infer(&self, x: &[f32], sr: u32, compute: &Compute, cfg: &RvcConfig) -> Result<Vec<f32>> {
        use burn::tensor::{Int, Tensor, TensorData};
        anyhow::ensure!(sr > 0 && cfg.target_sr > 0, "invalid sample rate");
        if x.is_empty() {
            return Ok(Vec::new());
        }
        let input = compute.resample_linear(x, sr, 16000)?;
        let rate = self.generator.sample_rate();
        let hop = rate as usize / 100;
        let ratio = 2f32.powf(cfg.pitch_shift_semitones as f32 / 12.);
        anyhow::ensure!(ratio.is_finite() && ratio > 0., "invalid pitch shift");
        let mut out = Vec::new();
        // Include real context on either side and discard it after synthesis.
        let (chunk, context) = match cfg.backend {
            crate::BackendChoice::Vulkan => (6400, 1920),
            _ => (64000, 5120),
        };
        for start in (0..input.len()).step_by(chunk) {
            let end = (start + chunk).min(input.len());
            let n = (end - start).div_ceil(160);
            let frames = n + 2 * context / 160;
            let padded = (0..frames * 160 + 400)
                .map(|i| {
                    let last = input.len() - 1;
                    let pos = (start + i).abs_diff(context) % (2 * last).max(1);
                    input[pos.min(2 * last - pos)]
                })
                .collect::<Vec<_>>();
            let units = self.hubert.encode_version(&padded, self.generator.v1())?;
            let indices = Tensor::<1, Int>::from_data(
                TensorData::new(
                    (0..frames).map(|i| (i / 2) as i32).collect::<Vec<_>>(),
                    [frames],
                ),
                &compute.device,
            );
            let units = units.select(0, indices);
            let mut pitch = if let Some(model) = &self.pitch {
                model.estimate(&padded)?
            } else {
                vec![0.; frames]
            };
            pitch.truncate(frames);
            for f in &mut pitch {
                *f *= ratio;
            }
            let y = self.generator.render(units, &pitch, cfg.speaker_id)?;
            let offset = context / 160 * hop;
            out.extend_from_slice(&y[offset..offset + n * hop]);
        }
        out.truncate((input.len() as f64 * rate as f64 / 16000.).round() as usize);
        if self.pitch.is_none() && cfg.pitch_shift_semitones != 0 {
            out = compute.pitch_shift_at_rate(&out, ratio, rate)?;
        }
        let mut y = compute.resample_linear(&out, rate, cfg.target_sr)?;
        y.resize(
            (x.len() as f64 * cfg.target_sr as f64 / sr as f64).round() as usize,
            0.,
        );
        if cfg.rms_mix_rate > 0. {
            let rms = compute.rms(&y)?;
            if rms > 1e-7 {
                y = compute.multiply(
                    &y,
                    (compute.rms(x)? / rms).powf(cfg.rms_mix_rate.clamp(0., 1.)),
                )?;
            }
        }
        compute.finish()?;
        Ok(y)
    }
}
