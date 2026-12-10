use anyhow::{Context, Result, anyhow, bail};
use burn::tensor::{Device, Int, Tensor, TensorData, kind::Basic};
use clap::ValueEnum;
use serde::{Deserialize, Serialize};

use crate::burn_rvc::NeuralCore;
use crate::retrieval::FeatureIndex;

#[derive(Clone, Copy, Debug, Default, Deserialize, Eq, PartialEq, Serialize, ValueEnum)]
#[serde(rename_all = "lowercase")]
pub enum BackendChoice {
    Cpu,
    #[cfg_attr(not(target_os = "macos"), default)]
    Vulkan,
    #[cfg_attr(target_os = "macos", default)]
    Metal,
}

impl std::fmt::Display for BackendChoice {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.name())
    }
}

impl BackendChoice {
    fn device(self) -> Result<Device> {
        match self {
            Self::Cpu => Ok(Device::flex()),
            Self::Vulkan => gpu_device(burn::tensor::wgpu::WgpuBackend::Vulkan, "Vulkan"),
            Self::Metal => gpu_device(burn::tensor::wgpu::WgpuBackend::Metal, "Metal"),
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::Cpu => "cpu",
            Self::Vulkan => "vulkan",
            Self::Metal => "metal",
        }
    }
}

fn gpu_device(api: burn::tensor::wgpu::WgpuBackend, name: &str) -> Result<Device> {
    Device::wgpu_options()
        .graphics_api(api)
        .memory_config(burn::tensor::wgpu::MemoryConfiguration::ExclusivePages)
        .init()
        .map_err(|error| anyhow!("failed to initialize {name}: {error}"))
}

pub struct Compute {
    pub(crate) device: Device,
}

#[derive(Clone, Copy, Debug)]
pub struct StyleFrame {
    pub tilt: f32,
    pub air: f32,
    pub formant: f32,
    pub band_gains: [f32; 8],
}

impl Default for StyleFrame {
    fn default() -> Self {
        Self {
            tilt: 0.0,
            air: 0.0,
            formant: 1.0,
            band_gains: [0.0; 8],
        }
    }
}

impl Compute {
    pub fn new(backend: BackendChoice) -> Result<Self> {
        Ok(Self {
            device: backend.device()?,
        })
    }

    pub fn finish(&self) -> Result<()> {
        self.device.sync()?;
        self.device.memory_cleanup();
        Ok(())
    }

    pub fn resample_linear(&self, x: &[f32], in_sr: u32, out_sr: u32) -> Result<Vec<f32>> {
        if in_sr == 0 || out_sr == 0 {
            bail!("sample rates must be greater than zero");
        }
        if in_sr == out_sr || x.is_empty() {
            return Ok(x.to_vec());
        }
        let ratio = out_sr as f64 / in_sr as f64;
        let out_len = ((x.len() as f64) * ratio).round().max(1.0) as usize;
        let mut lower = Vec::with_capacity(out_len);
        let mut upper = Vec::with_capacity(out_len);
        let mut fractions = Vec::with_capacity(out_len);
        for i in 0..out_len {
            let position = i as f64 / ratio;
            let i0 = position.floor() as usize;
            lower.push(i0 as i32);
            upper.push((i0 + 1).min(x.len() - 1) as i32);
            fractions.push((position - i0 as f64) as f32);
        }
        self.interpolate(x, lower, upper, fractions)
    }

    pub fn pitch_shift_at_rate(&self, x: &[f32], ratio: f32, sample_rate: u32) -> Result<Vec<f32>> {
        if x.is_empty() || ratio == 1.0 {
            return Ok(x.to_vec());
        }
        let mut config = timestretch::SessionConfig {
            source_sample_rate: sample_rate,
            output_sample_rate: sample_rate,
            channels: 1,
            ..Default::default()
        };
        config.parameters.pitch = timestretch::PitchRatio::new(f64::from(ratio))?;
        Ok(timestretch::render(x, config)?.samples)
    }

    pub fn pitch_shift(&self, x: &[f32], ratio: f32) -> Result<Vec<f32>> {
        self.pitch_shift_at_rate(x, ratio, 48_000)
    }

    fn interpolate(
        &self,
        x: &[f32],
        lower: Vec<i32>,
        upper: Vec<i32>,
        fractions: Vec<f32>,
    ) -> Result<Vec<f32>> {
        let len = fractions.len();
        let source = self.tensor_1(x);
        let lower = self.indices(lower);
        let upper = self.indices(upper);
        let a = Tensor::<1>::from_data(TensorData::new(fractions, [len]), &self.device);
        let y = source
            .clone()
            .select(0, lower)
            .mul(Tensor::ones_like(&a) - a.clone())
            + source.select(0, upper) * a;
        self.read_vec(y)
    }

    pub fn analyze(&self, x: &[f32], sr: u32, hop: usize) -> Result<(Vec<Vec<f32>>, Vec<f32>)> {
        if hop == 0 {
            bail!("hop length must be greater than zero");
        }
        if x.is_empty() {
            return Ok((Vec::new(), Vec::new()));
        }
        let frame_count = x.len().div_ceil(hop);
        let (frames, lengths) = sequential_frames(x, hop);
        let features = self.feature_matrix(frames, &lengths, hop)?;
        let lengths_tensor = Tensor::<1>::from_data(
            TensorData::new(
                lengths.iter().map(|&len| len as f32).collect::<Vec<_>>(),
                [frame_count],
            ),
            &self.device,
        );
        let pair_counts = lengths_tensor.clone().sub_scalar(1.0).clamp_min(0.0);
        let zcr = features
            .clone()
            .slice([0..frame_count, 2..3])
            .reshape([frame_count]);
        let f0 = (zcr * pair_counts.clone() * (0.5 * sr as f32) / lengths_tensor)
            .clamp(50.0, 1200.0)
            .reshape([frame_count, 1]);
        let analysis = Tensor::cat(vec![features, f0], 1);
        let values = self.read_vec(analysis)?;
        let mut units = Vec::with_capacity(frame_count);
        let mut f0 = Vec::with_capacity(frame_count);
        for row in values.as_chunks::<4>().0 {
            units.push(row[..3].to_vec());
            f0.push(row[3]);
        }
        Ok((units, f0))
    }

    fn feature_matrix(
        &self,
        frames: Vec<f32>,
        lengths: &[usize],
        width: usize,
    ) -> Result<Tensor<2>> {
        let frame_count = lengths.len();
        let mut mask = vec![0.0_f32; frames.len()];
        let mut pair_mask = vec![0.0_f32; frame_count * (width - 1)];
        for (frame, &len) in lengths.iter().enumerate() {
            let offset = frame * width;
            mask[offset..offset + len].fill(1.0);
            if len > 1 {
                let pair_offset = frame * (width - 1);
                pair_mask[pair_offset..pair_offset + len - 1].fill(1.0);
            }
        }
        let frames =
            Tensor::<2>::from_data(TensorData::new(frames, [frame_count, width]), &self.device);
        let mask =
            Tensor::<2>::from_data(TensorData::new(mask, [frame_count, width]), &self.device);
        let denominators = Tensor::<2>::from_data(
            TensorData::new(
                lengths.iter().map(|&len| len as f32).collect::<Vec<_>>(),
                [frame_count, 1],
            ),
            &self.device,
        );
        let mean = (frames.clone() * mask.clone())
            .sum_dim(1)
            .div(denominators.clone());
        let energy = (frames.clone() * frames.clone() * mask)
            .sum_dim(1)
            .div(denominators);

        let signs = frames.greater_equal_scalar(0.0).float();
        let left = signs.clone().slice([0..frame_count, 0..width - 1]);
        let right = signs.slice([0..frame_count, 1..width]);
        let pair_mask = Tensor::<2>::from_data(
            TensorData::new(pair_mask, [frame_count, width - 1]),
            &self.device,
        );
        let crossings = (left.not_equal(right).float() * pair_mask).sum_dim(1);
        let pair_denominators = denominators_for_pairs(lengths, &self.device);
        let zcr = crossings.div(pair_denominators);
        Ok(Tensor::cat(vec![mean, energy, zcr], 1))
    }

    pub fn blend(
        &self,
        index: &FeatureIndex,
        units: &[Vec<f32>],
        mix: f32,
    ) -> Result<Vec<Vec<f32>>> {
        if index.bank.is_empty() || mix <= 0.0 || units.is_empty() {
            return Ok(units.to_vec());
        }
        let dimensions = units[0].len();
        if dimensions == 0
            || units.iter().any(|unit| unit.len() != dimensions)
            || index.bank.iter().any(|row| row.len() != dimensions)
        {
            bail!("retrieval features must have consistent, non-zero dimensions");
        }
        let frames = units.len();
        let bank_size = index.bank.len();
        let queries = Tensor::<2>::from_data(
            TensorData::new(
                units.iter().flatten().copied().collect::<Vec<_>>(),
                [frames, dimensions],
            ),
            &self.device,
        );
        let bank = Tensor::<2>::from_data(
            TensorData::new(
                index.bank.iter().flatten().copied().collect::<Vec<_>>(),
                [bank_size, dimensions],
            ),
            &self.device,
        );
        let difference = queries
            .clone()
            .unsqueeze_dim::<3>(1)
            .sub(bank.clone().unsqueeze_dim::<3>(0));
        let nearest = (difference.clone() * difference)
            .sum_dim(2)
            .reshape([frames, bank_size])
            .argmin(1)
            .reshape([frames]);
        let amount = mix.clamp(0.0, 1.0);
        let blended =
            queries.clone().mul_scalar(1.0 - amount) + bank.select(0, nearest).mul_scalar(amount);
        Ok(self
            .read_vec(blended)?
            .chunks_exact(dimensions)
            .map(<[f32]>::to_vec)
            .collect())
    }

    pub fn multiply(&self, values: &[f32], gain: f32) -> Result<Vec<f32>> {
        if values.is_empty() || gain == 1.0 {
            return Ok(values.to_vec());
        }
        let output = self.tensor_1(values).mul_scalar(gain);
        self.read_vec(output)
    }

    pub fn rms(&self, values: &[f32]) -> Result<f32> {
        if values.is_empty() {
            return Ok(0.0);
        }
        let tensor = self.tensor_1(values);
        let rms = (tensor.clone() * tensor).mean().sqrt();
        Ok(self.read_vec(rms)?[0])
    }

    pub fn neural_styles(
        &self,
        core: &NeuralCore,
        source: &[f32],
        f0: &[f32],
        hop: usize,
        feminine_shift: f32,
    ) -> Result<Vec<StyleFrame>> {
        if source.is_empty() || hop == 0 {
            return Ok(Vec::new());
        }
        let frame_count = source.len().div_ceil(hop);
        let width = hop.max(32);
        let mut frames = vec![0.0_f32; frame_count * width];
        let mut lengths = Vec::with_capacity(frame_count);
        let mut pitch_indices = Vec::with_capacity(frame_count);
        for frame in 0..frame_count {
            let start = (frame * hop).saturating_sub(hop / 2);
            let end = (start + width).min(source.len());
            let len = end.saturating_sub(start);
            frames[frame * width..frame * width + len].copy_from_slice(&source[start..start + len]);
            lengths.push(len);
            let hz = f0
                .get(frame.min(f0.len().saturating_sub(1)))
                .copied()
                .unwrap_or(160.0)
                .clamp(50.0, 1200.0)
                * feminine_shift;
            let pitch = (((hz - 50.0) / 1150.0) * 255.0).round().clamp(0.0, 255.0) as i32;
            pitch_indices.push(pitch);
        }
        let units = self.read_vec(self.feature_matrix(frames, &lengths, width)?)?;
        let mut expanded = Vec::with_capacity(frame_count * 768);
        for frame in 0..frame_count {
            let unit = &units[frame * 3..frame * 3 + 3];
            for i in 0..768 {
                let u = unit[i % 3];
                let h = ((i as f32 * 0.017).sin() * 0.5 + 0.5) * unit[(i + 1) % 3];
                expanded.push(u * 0.7 + h * 0.3);
            }
        }

        let phone = Tensor::<2>::from_data(
            TensorData::new(core.emb_phone_w.clone(), [192, 768]),
            &self.device,
        );
        let phone_bias = self.tensor_1(&core.emb_phone_b).reshape([1, 192]);
        let input =
            Tensor::<2>::from_data(TensorData::new(expanded, [frame_count, 768]), &self.device);
        let pitch_weights = Tensor::<2>::from_data(
            TensorData::new(core.emb_pitch_w.clone(), [256, 192]),
            &self.device,
        );
        let pitch = pitch_weights.select(0, self.indices(pitch_indices));
        let z = (input.matmul(phone.swap_dims(0, 1)) + phone_bias + pitch).tanh();

        let speaker = Tensor::<2>::from_data(
            TensorData::new(core.emb_g_w.clone(), [core.emb_g_rows, 256]),
            &self.device,
        )
        .select(0, self.indices(vec![core.default_speaker as i32]));
        let cond_weights = Tensor::<2>::from_data(
            TensorData::new(core.cond_w.clone(), [512, 256]),
            &self.device,
        );
        let cond_bias = self.tensor_1(&core.cond_b).reshape([1, 512]);
        let cond = (speaker.matmul(cond_weights.swap_dims(0, 1)) + cond_bias).tanh();

        let means = z
            .reshape([frame_count, 3, 64])
            .mean_dim(2)
            .reshape([frame_count, 3]);
        let cond_means = cond
            .clone()
            .slice([0..1, 0..192])
            .reshape([1, 3, 64])
            .mean_dim(2)
            .reshape([1, 3])
            .repeat_dim(0, frame_count);
        let m0 = means.clone().slice([0..frame_count, 0..1]);
        let m1 = means.clone().slice([0..frame_count, 1..2]);
        let m2 = means.slice([0..frame_count, 2..3]);
        let c0 = cond_means.clone().slice([0..frame_count, 0..1]);
        let c1 = cond_means.clone().slice([0..frame_count, 1..2]);
        let c2 = cond_means.slice([0..frame_count, 2..3]);
        let tilt = (m1 + c1.mul_scalar(0.4)).tanh();
        let air = (m0.abs() + c0.abs()).mul_scalar(0.35).clamp(0.0, 1.0);
        let formant = (m2 + c2.mul_scalar(0.5))
            .mul_scalar(0.25)
            .add_scalar(1.0)
            .clamp(0.7, 1.4);
        let bands = cond
            .reshape([1, 8, 64])
            .mean_dim(2)
            .reshape([1, 8])
            .tanh()
            .mul_scalar(0.9)
            .repeat_dim(0, frame_count);
        let styles = self.read_vec(Tensor::cat(vec![tilt, air, formant, bands], 1))?;
        Ok(styles
            .as_chunks::<11>()
            .0
            .iter()
            .map(|values| StyleFrame {
                tilt: values[0],
                air: values[1],
                formant: values[2],
                band_gains: values[3..11].try_into().unwrap_or([0.0; 8]),
            })
            .collect())
    }

    fn tensor_1(&self, values: &[f32]) -> Tensor<1> {
        Tensor::from_data(
            TensorData::new(values.to_vec(), [values.len()]),
            &self.device,
        )
    }

    fn indices(&self, values: Vec<i32>) -> Tensor<1, Int> {
        let len = values.len();
        Tensor::from_data(TensorData::new(values, [len]), &self.device)
    }

    fn read_vec<const D: usize, K: Basic>(&self, tensor: Tensor<D, K>) -> Result<Vec<f32>> {
        tensor
            .try_into_data()?
            .convert_dtype(burn::tensor::DType::F32)
            .try_to_vec::<f32>()
            .context("failed converting tensor output to f32")
    }
}

fn sequential_frames(x: &[f32], hop: usize) -> (Vec<f32>, Vec<usize>) {
    let frame_count = x.len().div_ceil(hop);
    let mut frames = vec![0.0_f32; frame_count * hop];
    let mut lengths = Vec::with_capacity(frame_count);
    for (frame, chunk) in x.chunks(hop).enumerate() {
        frames[frame * hop..frame * hop + chunk.len()].copy_from_slice(chunk);
        lengths.push(chunk.len());
    }
    (frames, lengths)
}

fn denominators_for_pairs(lengths: &[usize], device: &Device) -> Tensor<2> {
    Tensor::from_data(
        TensorData::new(
            lengths
                .iter()
                .map(|&len| len.saturating_sub(1).max(1) as f32)
                .collect::<Vec<_>>(),
            [lengths.len(), 1],
        ),
        device,
    )
}
