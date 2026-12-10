//! RVC v2 prior encoder, inverse coupling flow and waveform decoder.
use anyhow::{Context, Result, ensure};
use burn::tensor::{
    Device, Distribution, Int, Tensor, TensorData,
    activation::{leaky_relu, relu, sigmoid, softmax},
    module::{conv_transpose1d, conv1d},
    ops::{ConvOptions, ConvTransposeOptions},
};
use burn_store::{BurnpackStore, ModuleStore};
use serde::Deserialize;
use std::{collections::BTreeMap, path::Path};

pub(crate) struct Weights {
    pub device: Device,
    tensors: BTreeMap<String, burn_store::burn_pack::Tensor>,
}
impl Weights {
    pub fn load(path: &Path, device: Device) -> Result<Self> {
        let mut store = BurnpackStore::from_file(path);
        Ok(Self {
            device,
            tensors: store.get_all_tensors()?.clone(),
        })
    }
    pub fn has(&self, n: &str) -> bool {
        self.tensors.contains_key(n)
    }
    pub fn w<const D: usize>(&self, n: &str) -> Result<Tensor<D>> {
        let v = self
            .tensors
            .get(n)
            .with_context(|| format!("missing tensor {n}"))?;
        ensure!(v.shape.len() == D, "wrong rank for {n}");
        Ok(Tensor::from_data(
            burn_store::bridge::to_data(v)?,
            &self.device,
        ))
    }
    fn kernel(&self, n: &str) -> Result<Tensor<3>> {
        if self.has(&format!("{n}.weight")) {
            return self.w(&format!("{n}.weight"));
        }
        let v: Tensor<3> = self.w(&format!("{n}.weight_v"))?;
        let g: Tensor<3> = self.w(&format!("{n}.weight_g"))?;
        let norm = v.clone().square().sum_dim(1).sum_dim(2).sqrt();
        Ok(v * (g / norm))
    }
    fn conv(
        &self,
        x: Tensor<3>,
        n: &str,
        stride: usize,
        pad: usize,
        dil: usize,
    ) -> Result<Tensor<3>> {
        let bias = format!("{n}.bias");
        Ok(conv1d(
            x,
            self.kernel(n)?,
            self.has(&bias).then(|| self.w(&bias)).transpose()?,
            ConvOptions::new_with_padding([stride], [(pad, pad)], [dil], 1),
        ))
    }
    fn norm(&self, x: Tensor<3>, n: &str) -> Result<Tensor<3>> {
        let c = x.dims()[1];
        let y = x.clone() - x.mean_dim(1);
        Ok(y.clone() / (y.square().mean_dim(1) + 1e-5).sqrt()
            * self.w::<1>(&format!("{n}.gamma"))?.reshape([1, c, 1])
            + self.w::<1>(&format!("{n}.beta"))?.reshape([1, c, 1]))
    }
}
#[derive(Deserialize)]
struct Manifest {
    version: String,
    f0: bool,
    sample_rate: u32,
    speakers: usize,
    config: Vec<serde_json::Value>,
}
pub struct Generator {
    w: Weights,
    manifest: Manifest,
    rates: Vec<usize>,
}
impl Generator {
    pub fn load(path: &Path, device: Device) -> Result<Self> {
        let manifest: Manifest =
            serde_json::from_slice(&std::fs::read(path.with_extension("json"))?)?;
        ensure!(
            matches!(manifest.version.as_str(), "v1" | "v2")
                && manifest.config.len() == 18
                && manifest.config[9] == "1",
            "unsupported RVC generator architecture"
        );
        let expected = [
            (2, serde_json::json!(192)),
            (3, serde_json::json!(192)),
            (5, serde_json::json!(2)),
            (6, serde_json::json!(6)),
            (7, serde_json::json!(3)),
            (10, serde_json::json!([3, 7, 11])),
            (11, serde_json::json!([[1, 3, 5], [1, 3, 5], [1, 3, 5]])),
            (16, serde_json::json!(256)),
        ];
        ensure!(
            expected
                .iter()
                .all(|(i, value)| &manifest.config[*i] == value),
            "unsupported RVC encoder or residual block dimensions"
        );
        let rates: Vec<usize> = serde_json::from_value(manifest.config[12].clone())?;
        ensure!(
            !rates.is_empty()
                && rates.iter().all(|r| *r > 0)
                && rates.iter().try_fold(100usize, |a, r| a.checked_mul(*r))
                    == Some(manifest.sample_rate as usize),
            "invalid generator upsample rates"
        );
        Ok(Self {
            w: Weights::load(path, device)?,
            manifest,
            rates,
        })
    }
    pub fn sample_rate(&self) -> u32 {
        self.manifest.sample_rate
    }
    pub(crate) fn v1(&self) -> bool {
        self.manifest.version == "v1"
    }
    pub fn uses_pitch(&self) -> bool {
        self.manifest.f0
    }
    pub fn render(&self, units: Tensor<2>, pitch: &[f32], speaker: usize) -> Result<Vec<f32>> {
        let w = &self.w;
        let [t, width] = units.dims();
        ensure!(
            width == (if self.v1() { 256 } else { 768 })
                && t > 0
                && pitch.len() == t
                && speaker < self.manifest.speakers,
            "invalid RVC input or speaker ID"
        );
        let mut x = units.matmul(w.w::<2>("enc_p.emb_phone.weight")?.transpose())
            + w.w::<1>("enc_p.emb_phone.bias")?.reshape([1, 192]);
        if self.uses_pitch() {
            let mel = |f: f32| 1127. * (1. + f / 700.).ln();
            let indices = pitch
                .iter()
                .map(|&f| {
                    ((mel(f) - mel(50.)) * 254. / (mel(1100.) - mel(50.)) + 1.)
                        .round()
                        .clamp(1., 255.) as i32
                })
                .collect::<Vec<_>>();
            x = x + w.w::<2>("enc_p.emb_pitch.weight")?.select(
                0,
                Tensor::<1, Int>::from_data(TensorData::new(indices, [t]), &w.device),
            );
        }
        let mut x = leaky_relu(x * 192f32.sqrt(), 0.1)
            .transpose()
            .reshape([1, 192, t]);
        // The final column of either lookup is a zero sentinel outside the attention window.
        let layout = |width: usize, entries: Vec<i32>| {
            Tensor::<3, Int>::from_data(TensorData::new(entries, [1, t, width]), &w.device)
                .repeat_dim(0, 2)
        };
        let relative = layout(
            t,
            (0..t)
                .flat_map(|i| {
                    (0..t).map(move |j| {
                        let d = j as i32 - i as i32 + 10;
                        if (0..21).contains(&d) { d } else { 21 }
                    })
                })
                .collect(),
        );
        let absolute = layout(
            21,
            (0..t)
                .flat_map(|i| {
                    (0..21).map(move |j| {
                        let k = i as i32 + j - 10;
                        if (0..t as i32).contains(&k) {
                            k
                        } else {
                            t as i32
                        }
                    })
                })
                .collect(),
        );
        for i in 0..6 {
            let a = format!("enc_p.encoder.attn_layers.{i}");
            let project = |suffix: &str| -> Result<Tensor<3>> {
                Ok(w.conv(x.clone(), &format!("{a}.conv_{suffix}"), 1, 0, 1)?
                    .reshape([2, 96, t])
                    .swap_dims(1, 2))
            };
            let q = project("q")? / 96f32.sqrt();
            let k = project("k")?;
            let v = project("v")?;
            let mut scores = q.clone().matmul(k.swap_dims(1, 2));
            let rel_k = w.w::<3>(&format!("{a}.emb_rel_k"))?;
            let rel_v = w.w::<3>(&format!("{a}.emb_rel_v"))?;
            let zero = Tensor::zeros([2, t, 1], &w.device);
            let logits = Tensor::cat(vec![q.matmul(rel_k.swap_dims(1, 2)), zero.clone()], 2);
            scores = scores + logits.gather(2, relative.clone());
            let probs = softmax(scores, 2);
            let local = Tensor::cat(vec![probs.clone(), zero], 2).gather(2, absolute.clone());
            let rel = local.matmul(rel_v);
            let context = (probs.matmul(v) + rel).swap_dims(1, 2).reshape([1, 192, t]);
            x = w.norm(
                x + w.conv(context, &format!("{a}.conv_o"), 1, 0, 1)?,
                &format!("enc_p.encoder.norm_layers_1.{i}"),
            )?;
            let f = format!("enc_p.encoder.ffn_layers.{i}");
            let h = relu(w.conv(x.clone(), &format!("{f}.conv_1"), 1, 1, 1)?);
            x = w.norm(
                x + w.conv(h, &format!("{f}.conv_2"), 1, 1, 1)?,
                &format!("enc_p.encoder.norm_layers_2.{i}"),
            )?;
        }
        let stats = w.conv(x, "enc_p.proj", 1, 0, 1)?;
        let noise = Tensor::random([1, 192, t], Distribution::Normal(0., 1.), &w.device);
        let mut z = stats.clone().slice([0..1, 0..192, 0..t])
            + stats.slice([0..1, 192..384, 0..t]).exp() * noise * 0.66666;
        let g = w
            .w::<2>("emb_g.weight")?
            .slice([speaker..speaker + 1, 0..256])
            .reshape([1, 256, 1]);
        for flow in [6, 4, 2, 0] {
            let p = format!("flow.flows.{flow}");
            z = z.flip([1]);
            let first = z.clone().slice([0..1, 0..96, 0..t]);
            let second = z.slice([0..1, 96..192, 0..t]);
            let mut h = w.conv(first.clone(), &format!("{p}.pre"), 1, 0, 1)?;
            let cond = w.conv(g.clone(), &format!("{p}.enc.cond_layer"), 1, 0, 1)?;
            let mut skip = Tensor::zeros([1, 192, t], &w.device);
            for i in 0..3 {
                let act = w.conv(h.clone(), &format!("{p}.enc.in_layers.{i}"), 1, 2, 1)?
                    + cond.clone().slice([0..1, i * 384..(i + 1) * 384, 0..1]);
                let act = act.clone().slice([0..1, 0..192, 0..t]).tanh()
                    * sigmoid(act.slice([0..1, 192..384, 0..t]));
                let r = w.conv(act, &format!("{p}.enc.res_skip_layers.{i}"), 1, 0, 1)?;
                if i < 2 {
                    h = h + r.clone().slice([0..1, 0..192, 0..t]);
                    skip = skip + r.slice([0..1, 192..384, 0..t]);
                } else {
                    skip = skip + r;
                }
            }
            z = Tensor::cat(
                vec![first, second - w.conv(skip, &format!("{p}.post"), 1, 0, 1)?],
                1,
            );
        }
        let mut x = w.conv(z, "dec.conv_pre", 1, 3, 1)? + w.conv(g, "dec.cond", 1, 0, 1)?;
        let source = if self.uses_pitch() {
            let hop = self.sample_rate() as usize / 100;
            let mut phase = 0f64;
            let mut sine = Vec::with_capacity(t * hop);
            let mut amplitude = Vec::with_capacity(t * hop);
            for &f in pitch {
                for _ in 0..hop {
                    phase = (phase + f as f64 / self.sample_rate() as f64).fract();
                    sine.push(if f > 0. {
                        (phase * std::f64::consts::TAU).sin() as f32 * 0.1
                    } else {
                        0.
                    });
                    amplitude.push(if f > 0. { 0.003f32 } else { 0.033333 });
                }
            }
            let shape = [1, 1, t * hop];
            let tensor = |v| Tensor::<3>::from_data(TensorData::new(v, shape), &w.device);
            let s = tensor(sine)
                + tensor(amplitude)
                    * Tensor::random(shape, Distribution::Normal(0., 1.), &w.device);
            Some(
                (s * w.w::<2>("dec.m_source.l_linear.weight")?.reshape([1, 1, 1])
                    + w.w::<1>("dec.m_source.l_linear.bias")?.reshape([1, 1, 1]))
                .tanh(),
            )
        } else {
            None
        };
        for (i, &rate) in self.rates.iter().enumerate() {
            let p = format!("dec.ups.{i}");
            let kernel = w.kernel(&p)?;
            let pad = (kernel.dims()[2] - rate) / 2;
            x = conv_transpose1d(
                leaky_relu(x, 0.1),
                kernel,
                Some(w.w(&format!("{p}.bias"))?),
                ConvTransposeOptions::new([rate], [pad], [0], [1], 1),
            );
            if let Some(s) = &source {
                let stride = self.rates[i + 1..].iter().product::<usize>();
                x = x + w.conv(
                    s.clone(),
                    &format!("dec.noise_convs.{i}"),
                    stride,
                    stride / 2,
                    1,
                )?;
            }
            let mut sum = Tensor::zeros_like(&x);
            for (j, kernel) in [3, 7, 11].into_iter().enumerate() {
                let mut h = x.clone();
                for (layer, dil) in [1, 3, 5].into_iter().enumerate() {
                    let p = format!("dec.resblocks.{}", i * 3 + j);
                    let y = w.conv(
                        leaky_relu(h.clone(), 0.1),
                        &format!("{p}.convs1.{layer}"),
                        1,
                        (kernel - 1) * dil / 2,
                        dil,
                    )?;
                    h = h + w.conv(
                        leaky_relu(y, 0.1),
                        &format!("{p}.convs2.{layer}"),
                        1,
                        kernel / 2,
                        1,
                    )?;
                }
                sum = sum + h;
            }
            x = sum / 3.;
            w.device.sync()?;
        }
        let y = w
            .conv(leaky_relu(x, 0.01), "dec.conv_post", 1, 3, 1)?
            .tanh();
        Ok(y.to_data().try_to_vec::<f32>()?)
    }
}
