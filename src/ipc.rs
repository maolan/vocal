use crate::RvcConfig;
use serde::{Deserialize, Serialize, de::DeserializeOwned};
use std::io::{Read, Write};
use std::path::PathBuf;

pub const IPC_MODE_ENV: &str = "MAOLAN_BURN_SOCKETPAIR";

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct VocalRequest {
    pub input_path: PathBuf,
    pub output_path: PathBuf,
    pub offset_frames: usize,
    pub length_frames: usize,
    pub config: RvcConfig,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct VocalProgress {
    pub phase: String,
    pub progress: f32,
    pub operation: String,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct VocalError {
    pub error: String,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct VocalResponse {
    pub channels: usize,
    pub frames: usize,
    pub sample_rate_hz: u32,
}

pub fn read_ipc_message<T: DeserializeOwned>(reader: &mut impl Read) -> anyhow::Result<T> {
    use anyhow::Context;

    let mut len_bytes = [0_u8; 8];
    reader
        .read_exact(&mut len_bytes)
        .context("failed to read IPC message length")?;
    let len = u64::from_le_bytes(len_bytes);
    let len = usize::try_from(len).context("IPC message length is too large")?;
    let mut payload = vec![0_u8; len];
    reader
        .read_exact(&mut payload)
        .context("failed to read IPC message payload")?;
    serde_json::from_slice(&payload).context("failed to decode IPC JSON message")
}

pub fn write_ipc_message<T: Serialize>(writer: &mut impl Write, value: &T) -> anyhow::Result<()> {
    use anyhow::Context;

    let payload = serde_json::to_vec(value).context("failed to encode IPC JSON message")?;
    let len = u64::try_from(payload.len()).context("IPC payload is too large")?;
    writer
        .write_all(&len.to_le_bytes())
        .context("failed to write IPC message length")?;
    writer
        .write_all(&payload)
        .context("failed to write IPC message payload")?;
    writer.flush().context("failed to flush IPC JSON message")
}
