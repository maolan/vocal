use crate::download_progress::download_progress;
use anyhow::{Context, Result, bail};
use huggingface_hub::HFClientSync;
use std::path::{Path, PathBuf};

pub const HUBERT_REPO_ID: &str = "maolandaw/HuBERT";
pub const RMVPE_REPO_ID: &str = "maolandaw/RMVPE";
pub const RVC_V2_REPO_ID: &str = "maolandaw/RVC-v2";
pub const DEFAULT_RVC_V2_FILENAME: &str = "f0G40k.bpk";
pub const RVC_V2_FILENAMES: [&str; 6] = [
    "G32k.bpk",
    "G40k.bpk",
    "G48k.bpk",
    "f0G32k.bpk",
    "f0G40k.bpk",
    "f0G48k.bpk",
];

const HUBERT_FILENAME: &str = "hubert_v2.bpk";
const RMVPE_FILENAME: &str = "rmvpe.bpk";

fn split_repo_id(repo_id: &str) -> Result<(&str, &str)> {
    let (owner, name) = repo_id
        .split_once('/')
        .ok_or_else(|| anyhow::anyhow!("invalid Hugging Face repo id: {repo_id}"))?;
    Ok((owner, name))
}

fn ensure_repo_snapshot_dir(repo_id: &str, required_files: &[&str]) -> Result<PathBuf> {
    let (owner, name) = split_repo_id(repo_id)?;
    let client = HFClientSync::new().context("failed to initialize Hugging Face client")?;
    let repo = client.model(owner, name);

    let mut snapshot_dir: Option<PathBuf> = None;
    for relative_path in required_files {
        let cached_path = repo
            .download_file()
            .filename(*relative_path)
            .progress(download_progress(relative_path))
            .send()
            .with_context(|| format!("failed to fetch {repo_id}/{relative_path}"))?;
        let file_snapshot_dir = cached_path.parent().ok_or_else(|| {
            anyhow::anyhow!(
                "cached Hugging Face file {} has no parent directory",
                cached_path.display()
            )
        })?;
        match &snapshot_dir {
            Some(existing) if existing != file_snapshot_dir => {
                bail!(
                    "required files for {repo_id} resolved to multiple snapshot directories: {} and {}",
                    existing.display(),
                    file_snapshot_dir.display()
                );
            }
            Some(_) => {}
            None => snapshot_dir = Some(file_snapshot_dir.to_path_buf()),
        }
    }

    snapshot_dir.ok_or_else(|| anyhow::anyhow!("no files resolved for {repo_id}"))
}

fn ensure_local_file(path: &Path) -> Result<PathBuf> {
    if path.is_file() {
        Ok(path.to_path_buf())
    } else {
        bail!(
            "model file {} does not exist or is not a file",
            path.display()
        )
    }
}

/// Resolve HuBERT from an explicit local file or the standard Hugging Face cache.
pub fn ensure_hubert_model(local_path: Option<&Path>) -> Result<PathBuf> {
    if let Some(path) = local_path {
        return ensure_local_file(path);
    }
    let snapshot = ensure_repo_snapshot_dir(
        HUBERT_REPO_ID,
        &[HUBERT_FILENAME, "config.json", "preprocessor_config.json"],
    )?;
    Ok(snapshot.join(HUBERT_FILENAME))
}

/// Resolve RMVPE from an explicit local file or the standard Hugging Face cache.
pub fn ensure_rmvpe_model(local_path: Option<&Path>) -> Result<PathBuf> {
    if let Some(path) = local_path {
        return ensure_local_file(path);
    }
    let snapshot = ensure_repo_snapshot_dir(RMVPE_REPO_ID, &[RMVPE_FILENAME, "rmvpe.json"])?;
    Ok(snapshot.join(RMVPE_FILENAME))
}

/// Resolve an existing generator or download a named upstream RVC v2 generator.
pub fn ensure_rvc_v2_model(path: &Path) -> Result<PathBuf> {
    if path.exists() {
        return ensure_local_file(path);
    }
    let Some(filename) = path
        .to_str()
        .filter(|_| path.components().count() == 1)
        .filter(|filename| RVC_V2_FILENAMES.contains(filename))
    else {
        bail!(
            "generator BurnPack {} does not exist; use an existing local path or one of {}",
            path.display(),
            RVC_V2_FILENAMES.join(", ")
        );
    };
    let manifest = format!("{}.json", filename.strip_suffix(".bpk").unwrap_or(filename));
    let snapshot = ensure_repo_snapshot_dir(RVC_V2_REPO_ID, &[filename, &manifest])?;
    Ok(snapshot.join(filename))
}
