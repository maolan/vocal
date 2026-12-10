//! RMVPE pitch estimation for mono 16 kHz input.
use crate::native::Weights;
use anyhow::Result;
use burn::tensor::{
    Device, Tensor, TensorData,
    activation::{relu, sigmoid},
    module::{avg_pool2d, conv_transpose2d, conv2d},
    ops::{AvgPoolOptions, ConvOptions, ConvTransposeOptions},
};
use rustfft::{FftPlanner, num_complex::Complex32};
use std::path::Path;

pub struct Rmvpe(Weights);
impl Rmvpe {
    pub fn load(path: &Path, device: Device) -> Result<Self> {
        Ok(Self(Weights::load(path, device)?))
    }
    fn conv(&self, x: Tensor<4>, n: &str) -> Result<Tensor<4>> {
        let w = self.0.w::<4>(&format!("{n}.weight"))?;
        let pad = w.dims()[2] / 2;
        let b = format!("{n}.bias");
        Ok(conv2d(
            x,
            w,
            self.0.has(&b).then(|| self.0.w(&b)).transpose()?,
            ConvOptions::new_with_padding([1; 2], [(pad, pad); 2], [1; 2], 1),
        ))
    }
    fn bn(&self, x: Tensor<4>, n: &str) -> Result<Tensor<4>> {
        let c = x.dims()[1];
        let get = |key| -> Result<Tensor<4>> {
            Ok(self.0.w::<1>(&format!("{n}.{key}"))?.reshape([1, c, 1, 1]))
        };
        Ok(
            (x - get("running_mean")?) / (get("running_var")? + 1e-5).sqrt() * get("weight")?
                + get("bias")?,
        )
    }
    fn blocks(&self, mut x: Tensor<4>, prefix: &str) -> Result<Tensor<4>> {
        for i in 0..4 {
            let n = format!("{prefix}.{i}");
            let mut h = x.clone();
            for (conv, bn) in [(0, 1), (3, 4)] {
                h = relu(self.bn(
                    self.conv(h, &format!("{n}.conv.{conv}"))?,
                    &format!("{n}.conv.{bn}"),
                )?);
            }
            let shortcut = format!("{n}.shortcut");
            if self.0.has(&format!("{shortcut}.weight")) {
                x = self.conv(x, &shortcut)?;
            }
            x = x + h;
        }
        Ok(x)
    }
    fn gru(&self, x: Tensor<2>, reverse: bool) -> Result<Tensor<2>> {
        let suffix = if reverse { "_reverse" } else { "" };
        let n = |k: &str| format!("fc.0.gru.{k}_l0{suffix}");
        let ih = x.matmul(self.0.w::<2>(&n("weight_ih"))?.transpose())
            + self.0.w::<1>(&n("bias_ih"))?.reshape([1, 768]);
        let wh = self.0.w::<2>(&n("weight_hh"))?.transpose();
        let bh = self.0.w::<1>(&n("bias_hh"))?.reshape([1, 768]);
        let t = ih.dims()[0];
        let mut h = Tensor::<2>::zeros([1, 256], &self.0.device);
        let mut states = Vec::with_capacity(t);
        for step in 0..t {
            let i = if reverse { t - 1 - step } else { step };
            let input = ih.clone().slice([i..i + 1, 0..768]);
            let prev = h.clone().matmul(wh.clone()) + bh.clone();
            let gate = |x: &Tensor<2>, k| x.clone().slice([0..1, k * 256..(k + 1) * 256]);
            let r = sigmoid(gate(&input, 0) + gate(&prev, 0));
            let z = sigmoid(gate(&input, 1) + gate(&prev, 1));
            let candidate = (gate(&input, 2) + r * gate(&prev, 2)).tanh();
            h = candidate.clone() + z * (h - candidate);
            states.push(h.clone());
        }
        if reverse {
            states.reverse()
        }
        Ok(Tensor::cat(states, 0))
    }
    pub fn estimate(&self, samples: &[f32]) -> Result<Vec<f32>> {
        if samples.is_empty() {
            return Ok(Vec::new());
        }
        let frames = samples.len() / 160 + 1;
        let t = frames.next_multiple_of(32);
        let mel = log_mel(samples, t);
        let mut x = self.bn(
            Tensor::from_data(TensorData::new(mel, [1, 1, t, 128]), &self.0.device),
            "unet.encoder.bn",
        )?;
        let mut skips = Vec::new();
        for i in 0..5 {
            x = self.blocks(x, &format!("unet.encoder.layers.{i}.conv"))?;
            skips.push(x.clone());
            x = avg_pool2d(x, AvgPoolOptions::new([2; 2]));
        }
        for i in 0..4 {
            x = self.blocks(x, &format!("unet.intermediate.layers.{i}.conv"))?;
        }
        for (i, skip) in skips.into_iter().rev().enumerate() {
            let n = format!("unet.decoder.layers.{i}");
            x = conv_transpose2d(
                x,
                self.0.w(&format!("{n}.conv1.0.weight"))?,
                None,
                ConvTransposeOptions::new([2; 2], [1; 2], [1; 2], [1; 2], 1),
            );
            x = relu(self.bn(x, &format!("{n}.conv1.1"))?);
            x = self.blocks(Tensor::cat(vec![x, skip], 1), &format!("{n}.conv2"))?;
        }
        let x = self.conv(x, "cnn")?.swap_dims(1, 2).reshape([t, 384]);
        let h = Tensor::cat(vec![self.gru(x.clone(), false)?, self.gru(x, true)?], 1);
        let probs = sigmoid(
            h.matmul(self.0.w::<2>("fc.1.weight")?.transpose())
                + self.0.w::<1>("fc.1.bias")?.reshape([1, 360]),
        )
        .to_data()
        .try_to_vec::<f32>()?;
        Ok(probs
            .as_chunks::<360>()
            .0
            .iter()
            .take(frames)
            .map(|row| {
                let peak = (0..360)
                    .max_by(|&i, &j| row[i].total_cmp(&row[j]))
                    .unwrap_or(0);
                if row[peak] <= 0.03 {
                    return 0.;
                }
                let mut sum = 0.;
                let mut total = 0.;
                for (i, &p) in row
                    .iter()
                    .enumerate()
                    .take((peak + 5).min(360))
                    .skip(peak.saturating_sub(4))
                {
                    sum += p * (1997.3794 + 20. * i as f32);
                    total += p;
                }
                10. * 2f32.powf(sum / total / 1200.)
            })
            .collect())
    }
}
fn log_mel(samples: &[f32], padded: usize) -> Vec<f32> {
    let mel = |f: f32| 2595. * (1. + f / 700.).log10();
    let edges = (0..130)
        .map(|i| {
            700. * (10f32.powf((mel(30.) + (mel(8000.) - mel(30.)) * i as f32 / 129.) / 2595.) - 1.)
        })
        .collect::<Vec<_>>();
    let filters = edges
        .windows(3)
        .map(|e| {
            (0..513)
                .filter_map(|k| {
                    let hz = k as f32 * 16000. / 1024.;
                    let v = ((hz - e[0]) / (e[1] - e[0])).min((e[2] - hz) / (e[2] - e[1]));
                    (v > 0.).then_some((k, v * 2. / (e[2] - e[0])))
                })
                .collect::<Vec<_>>()
        })
        .collect::<Vec<_>>();
    let fft = FftPlanner::new().plan_fft_forward(1024);
    let window = (0..1024)
        .map(|k| 0.5 - 0.5 * (std::f32::consts::TAU * k as f32 / 1024.).cos())
        .collect::<Vec<_>>();
    let mut buf = vec![Complex32::default(); 1024];
    let mut out = vec![0.; padded * 128];
    let last = samples.len() - 1;
    for t in 0..=samples.len() / 160 {
        for k in 0..1024 {
            let index = (t * 160 + k).abs_diff(512) % (2 * last).max(1);
            buf[k] = Complex32::new(samples[index.min(2 * last - index)] * window[k], 0.);
        }
        fft.process(&mut buf);
        let mag = buf[..513].iter().map(|z| z.norm()).collect::<Vec<_>>();
        for (i, filter) in filters.iter().enumerate() {
            out[t * 128 + i] = filter
                .iter()
                .map(|&(k, w)| mag[k] * w)
                .sum::<f32>()
                .max(1e-5)
                .ln();
        }
    }
    out
}
