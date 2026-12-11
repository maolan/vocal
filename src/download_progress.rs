use huggingface_hub::progress::{DownloadEvent, ProgressEvent, ProgressHandler};
use std::io::{self, Write};
use std::sync::Mutex;

#[derive(Default)]
struct DisplayState {
    completed: u64,
    total: u64,
    last_line: String,
}

pub struct CliDownloadProgress {
    filename: String,
    state: Mutex<DisplayState>,
}

pub fn download_progress(filename: &str) -> CliDownloadProgress {
    CliDownloadProgress {
        filename: filename.to_string(),
        state: Mutex::new(DisplayState::default()),
    }
}

impl CliDownloadProgress {
    fn display(&self, completed: u64, total: u64, finished: bool) {
        let Ok(mut state) = self.state.lock() else {
            return;
        };
        state.completed = completed.max(state.completed);
        state.total = total.max(state.total);
        let line = progress_line(&self.filename, state.completed, state.total, finished);
        if line == state.last_line {
            return;
        }
        state.last_line.clone_from(&line);
        let terminator = if finished { "\n" } else { "" };
        eprint!("\r\x1b[2K{line}{terminator}");
        let _ = io::stderr().flush();
    }
}

impl ProgressHandler for CliDownloadProgress {
    fn on_progress(&self, event: &ProgressEvent) {
        let ProgressEvent::Download(event) = event else {
            return;
        };
        match event {
            DownloadEvent::Start { total_bytes, .. } => self.display(0, *total_bytes, false),
            DownloadEvent::Progress { files } => {
                if let Some(file) = files.iter().find(|file| file.filename == self.filename) {
                    self.display(file.bytes_completed, file.total_bytes, false);
                }
            }
            DownloadEvent::AggregateProgress {
                bytes_completed,
                total_bytes,
                ..
            } => self.display(*bytes_completed, *total_bytes, false),
            DownloadEvent::Complete => {
                let (completed, total) = self
                    .state
                    .lock()
                    .map(|state| (state.completed, state.total))
                    .unwrap_or((0, 0));
                self.display(completed.max(total), total, true);
            }
        }
    }
}

fn progress_line(filename: &str, completed: u64, total: u64, finished: bool) -> String {
    if total == 0 {
        let status = if finished { "ready" } else { "starting" };
        return format!("[download] {filename}: {status}");
    }
    let percent = (completed as f64 * 100.0 / total as f64).clamp(0.0, 100.0);
    format!(
        "[download] {filename}: {percent:5.1}% ({}/{})",
        format_bytes(completed),
        format_bytes(total)
    )
}

fn format_bytes(bytes: u64) -> String {
    const MEBIBYTE: f64 = 1024.0 * 1024.0;
    const GIBIBYTE: f64 = 1024.0 * MEBIBYTE;
    let bytes = bytes as f64;
    if bytes >= GIBIBYTE {
        format!("{:.2} GiB", bytes / GIBIBYTE)
    } else {
        format!("{:.1} MiB", bytes / MEBIBYTE)
    }
}
