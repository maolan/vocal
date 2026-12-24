use anyhow::{Context, Result, bail, ensure};
use std::io;
use std::path::Path;

use oxideav_core::{
    AudioFrame, CodecId, CodecParameters, Decoder, Frame, MediaType, Packet, RuntimeContext,
    SampleFormat, StreamInfo, TimeBase,
};

pub fn read_wav_interleaved(path: &Path) -> Result<(Vec<f32>, usize, u32)> {
    decode_wav_f32(path).with_context(|| format!("failed reading {}", path.display()))
}

pub fn read_wav_mono(path: &Path) -> Result<(Vec<f32>, u32)> {
    let (samples, channels, sample_rate) = read_wav_interleaved(path)?;
    if channels != 1 {
        bail!("{} must be mono (has {channels} channels)", path.display());
    }
    Ok((samples, sample_rate))
}

pub fn write_wav_mono(path: &Path, x: &[f32], sr: u32) -> Result<()> {
    write_wav_interleaved(path, x, 1, sr)
}

pub fn write_wav_interleaved(path: &Path, x: &[f32], channels: usize, sr: u32) -> Result<()> {
    ensure!(channels > 0, "audio must have at least one channel");
    ensure!(
        x.len().is_multiple_of(channels),
        "interleaved audio length is not a whole number of frames"
    );
    ensure!(sr > 0, "audio sample rate must be greater than zero");
    let bytes = pack_interleaved_samples_s16(x);

    let mut ctx = RuntimeContext::new();
    oxideav_basic::register(&mut ctx);

    let stream = audio_stream_info("pcm_s16le", channels, sr, SampleFormat::S16);
    let file = std::fs::File::create(path)
        .with_context(|| format!("failed creating {}", path.display()))?;
    let output: Box<dyn oxideav_core::WriteSeek> = Box::new(file);
    let mut mux = ctx
        .containers
        .open_muxer("wav", output, std::slice::from_ref(&stream))
        .map_err(oxideav_err_to_io)
        .with_context(|| format!("failed opening wav muxer for {}", path.display()))?;
    mux.write_header().map_err(oxideav_err_to_io)?;
    let packet = Packet::new(0, TimeBase::new(1, sr as i64), bytes);
    mux.write_packet(&packet).map_err(oxideav_err_to_io)?;
    mux.write_trailer().map_err(oxideav_err_to_io)?;
    Ok(())
}

fn decode_wav_f32(path: &Path) -> io::Result<(Vec<f32>, usize, u32)> {
    let mut ctx = RuntimeContext::new();
    oxideav_basic::register(&mut ctx);
    let file = std::fs::File::open(path)
        .map_err(|e| io::Error::other(format!("failed to open '{}': {e}", path.display())))?;
    let mut input: Box<dyn oxideav_core::ReadSeek> = Box::new(file);
    let extension = path.extension().and_then(|extension| extension.to_str());
    let container = ctx
        .containers
        .probe_input(&mut *input, extension)
        .map_err(oxideav_err_to_io)?;
    let mut demuxer = ctx
        .containers
        .open_demuxer(&container, input, &ctx.codecs)
        .map_err(oxideav_err_to_io)?;
    let stream = demuxer
        .streams()
        .iter()
        .find(|stream| stream.params.media_type == MediaType::Audio)
        .cloned()
        .ok_or_else(|| {
            io::Error::other(format!("No usable audio track in '{}'", path.display()))
        })?;
    let channels = stream.params.channels.unwrap_or(1).max(1) as usize;
    let sample_rate = stream.params.sample_rate.unwrap_or(48_000);
    let stream_index = stream.index;
    demuxer.set_active_streams(&[stream_index]);
    let mut decoder = ctx
        .codecs
        .first_decoder(&stream.params)
        .map_err(oxideav_err_to_io)?;
    let mut samples = Vec::new();

    loop {
        match demuxer.next_packet() {
            Ok(packet) => {
                if packet.stream_index != stream_index {
                    continue;
                }
                decoder.send_packet(&packet).map_err(oxideav_err_to_io)?;
                drain_decoder_frames(&mut *decoder, &stream.params, &mut samples)?;
            }
            Err(oxideav_core::Error::Eof) => break,
            Err(error) => return Err(oxideav_err_to_io(error)),
        }
    }
    decoder.flush().map_err(oxideav_err_to_io)?;
    drain_decoder_frames(&mut *decoder, &stream.params, &mut samples)?;

    if samples.is_empty() {
        return Err(io::Error::other(format!(
            "No samples decoded from '{}'",
            path.display()
        )));
    }

    Ok((samples, channels, sample_rate))
}

fn drain_decoder_frames(
    decoder: &mut dyn Decoder,
    stream_params: &CodecParameters,
    out: &mut Vec<f32>,
) -> io::Result<()> {
    loop {
        let output = decoder.output_params();
        let params = output.as_ref().unwrap_or(stream_params);
        let format = params.sample_format.unwrap_or(SampleFormat::S16);
        let channels = params.channels.unwrap_or(1).max(1) as usize;
        match decoder.receive_frame() {
            Ok(Frame::Audio(frame)) => {
                out.extend_from_slice(&unpack_audio_frame(&frame, format, channels)?);
            }
            Ok(_) => {}
            Err(oxideav_core::Error::NeedMore | oxideav_core::Error::Eof) => return Ok(()),
            Err(error) => return Err(oxideav_err_to_io(error)),
        }
    }
}

fn unpack_audio_frame(
    frame: &AudioFrame,
    format: SampleFormat,
    channels: usize,
) -> io::Result<Vec<f32>> {
    let bytes_per_sample = format.bytes_per_sample();
    if channels == 0 || frame.samples == 0 {
        return Ok(Vec::new());
    }
    let total = frame
        .samples
        .checked_mul(channels as u32)
        .ok_or_else(|| io::Error::other("OxideAV frame sample count overflow"))?
        as usize;
    let mut out = Vec::with_capacity(total);

    let planar = frame.data.len() >= channels && frame.data.len() > 1;
    if planar {
        for index in 0..frame.samples as usize {
            for plane in frame.data.iter().take(channels) {
                let start = index * bytes_per_sample;
                let end = start + bytes_per_sample;
                if end > plane.len() {
                    return Err(io::Error::other("OxideAV frame plane is truncated"));
                }
                out.push(sample_bytes_to_f32(&plane[start..end], format)?);
            }
        }
    } else {
        let plane = frame
            .data
            .first()
            .ok_or_else(|| io::Error::other("OxideAV packed frame has no plane"))?;
        if plane.len() < total * bytes_per_sample {
            return Err(io::Error::other(format!(
                "OxideAV frame plane is truncated: {} bytes for {total} samples",
                plane.len()
            )));
        }
        for bytes in plane[..total * bytes_per_sample].chunks_exact(bytes_per_sample) {
            out.push(sample_bytes_to_f32(bytes, format)?);
        }
    }

    Ok(out)
}

fn sample_bytes_to_f32(bytes: &[u8], format: SampleFormat) -> io::Result<f32> {
    let sample = match format {
        SampleFormat::U8 | SampleFormat::U8P => (bytes[0] as f32 - 128.0) / 128.0,
        SampleFormat::S8 => bytes[0] as i8 as f32 / i8::MAX as f32,
        SampleFormat::S16 | SampleFormat::S16P => {
            f32::from(i16::from_le_bytes([bytes[0], bytes[1]])) / f32::from(i16::MAX)
        }
        SampleFormat::S24 => {
            let value = i32::from_le_bytes([
                bytes[0],
                bytes[1],
                bytes[2],
                if bytes[2] & 0x80 != 0 { 0xff } else { 0 },
            ]);
            value as f32 / 8_388_607.0
        }
        SampleFormat::S32 | SampleFormat::S32P => {
            i32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]) as f32 / i32::MAX as f32
        }
        SampleFormat::F32 | SampleFormat::F32P => {
            f32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]])
        }
        SampleFormat::F64 | SampleFormat::F64P => f64::from_le_bytes(
            bytes[..8]
                .try_into()
                .map_err(|_| io::Error::other("OxideAV frame contains a truncated F64 sample"))?,
        ) as f32,
        _ => {
            return Err(io::Error::other(format!(
                "Unsupported OxideAV sample format {format:?}"
            )));
        }
    };
    Ok(sample)
}

fn pack_interleaved_samples_s16(samples: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(samples.len().saturating_mul(2));
    for &sample in samples {
        let s = sample.clamp(-1.0, 1.0);
        let q = (s * i16::MAX as f32)
            .round()
            .clamp(i16::MIN as f32, i16::MAX as f32) as i16;
        out.extend_from_slice(&q.to_le_bytes());
    }
    out
}

fn audio_codec_params(
    codec_id: &str,
    channels: usize,
    sample_rate: u32,
    sample_format: SampleFormat,
) -> CodecParameters {
    let mut params = CodecParameters::audio(CodecId::new(codec_id));
    params.media_type = MediaType::Audio;
    params.channels = Some(channels as u16);
    params.sample_rate = Some(sample_rate);
    params.sample_format = Some(sample_format);
    params
}

fn audio_stream_info(
    codec_id: &str,
    channels: usize,
    sample_rate: u32,
    sample_format: SampleFormat,
) -> StreamInfo {
    let params = audio_codec_params(codec_id, channels, sample_rate, sample_format);
    StreamInfo {
        index: 0,
        time_base: TimeBase::new(1, sample_rate as i64),
        duration: None,
        start_time: Some(0),
        params,
    }
}

fn oxideav_err_to_io(e: oxideav_core::Error) -> io::Error {
    io::Error::other(format!("OxideAV error: {e}"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wav_round_trip_uses_oxideav_for_stereo_audio() {
        let path = std::env::temp_dir().join(format!(
            "maolan_vocal_oxideav_round_trip_{}.wav",
            std::process::id()
        ));
        let samples = [0.0, 0.25, -0.25, 0.75, -0.75, 1.0];
        let result = (|| {
            write_wav_interleaved(&path, &samples, 2, 44_100)?;
            read_wav_interleaved(&path)
        })();
        std::fs::remove_file(&path).expect("remove test wav");
        let (decoded, channels, sample_rate) = result.expect("round-trip WAV audio");

        assert_eq!(channels, 2);
        assert_eq!(sample_rate, 44_100);
        assert_eq!(decoded.len(), samples.len());
        for (actual, expected) in decoded.iter().zip(samples) {
            assert!((actual - expected).abs() <= 1.0 / i16::MAX as f32);
        }
    }
}
