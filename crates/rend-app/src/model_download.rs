use rend_core::models;
use sha2::{Digest, Sha256};
use std::fs::{self, File};
use std::io::{self, Read};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

pub const NAME: &str = "qwen2.5-0.5b-instruct-q3_k_m.gguf";
pub const SOURCE: &str = "Qwen/Qwen2.5-0.5B-Instruct-GGUF";
pub const REVISION: &str = "9217f5db79a29953eb74d5343926648285ec7e67";
pub const SIZE: u64 = 432_041_824;
pub const SHA256: &str = "590d2479d401db206fe12a4562294d2de6211e06338a6e34fbad64b32f1469d0";

fn invalid(message: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message.into())
}

/// Streaming verification keeps the extra checksum buffer at 1 MiB.
pub fn verify_file(path: &Path, expected_size: u64, expected_sha256: &str) -> io::Result<()> {
    verify_file_with_cancel(path, expected_size, expected_sha256, None)
}

fn verify_file_with_cancel(
    path: &Path,
    expected_size: u64,
    expected_sha256: &str,
    cancel: Option<&AtomicBool>,
) -> io::Result<()> {
    let mut file = File::open(path)?;
    let actual_size = file.metadata()?.len();
    if actual_size != expected_size {
        return Err(invalid(format!(
            "download size mismatch: got {actual_size}, expected {expected_size} bytes"
        )));
    }
    let mut hasher = Sha256::new();
    let mut buffer = [0_u8; 1024 * 1024];
    loop {
        if cancel.is_some_and(|flag| flag.load(Ordering::Relaxed)) {
            return Err(io::Error::new(
                io::ErrorKind::Interrupted,
                "verification cancelled",
            ));
        }
        let count = file.read(&mut buffer)?;
        if count == 0 {
            break;
        }
        hasher.update(&buffer[..count]);
    }
    let actual_sha256 = format!("{:x}", hasher.finalize());
    if actual_sha256 != expected_sha256 {
        return Err(invalid(format!(
            "download checksum mismatch: got {actual_sha256}, expected {expected_sha256}"
        )));
    }
    Ok(())
}

pub fn verified_curated_file(path: &Path) -> io::Result<()> {
    verify_file(path, SIZE, SHA256)?;
    models::check_gguf_header(path)?;
    Ok(())
}

pub fn partial_path(directory: &Path) -> PathBuf {
    directory.join(format!("{NAME}.part"))
}

pub fn download(directory: &Path, cancel: &AtomicBool) -> Result<PathBuf, String> {
    fs::create_dir_all(directory).map_err(|e| e.to_string())?;
    if cancel.load(Ordering::Relaxed) {
        return Err("Model download cancelled.".to_string());
    }
    let target = directory.join(NAME);
    if target.exists() {
        return verified_curated_file(&target)
            .map(|()| target)
            .map_err(|e| format!("Existing model was left unchanged: {e}. Delete it to retry."));
    }
    let partial = partial_path(directory);
    if partial.exists() {
        fs::remove_file(&partial).map_err(|e| format!("Cannot clear old partial download: {e}"))?;
    }
    let url = format!("https://huggingface.co/{SOURCE}/resolve/{REVISION}/{NAME}");
    let result = (|| {
        let mut child = Command::new("curl")
            .args([
                "--proto",
                "=https",
                "--proto-redir",
                "=https",
                "--tlsv1.2",
                "--location",
                "--max-redirs",
                "5",
                "--fail",
                "--silent",
                "--show-error",
                "--retry",
                "2",
                "--max-time",
                "1200",
                "--output",
            ])
            .arg(&partial)
            .arg(&url)
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .map_err(|e| format!("Could not start curl: {e}"))?;
        loop {
            if cancel.load(Ordering::Relaxed) {
                let _ = child.kill();
                let _ = child.wait();
                return Err("Model download cancelled.".to_string());
            }
            match child.try_wait() {
                Ok(Some(status)) if status.success() => break,
                Ok(Some(status)) => return Err(format!("Model download failed: {status}")),
                Ok(None) => std::thread::sleep(Duration::from_millis(100)),
                Err(error) => return Err(format!("Could not monitor download: {error}")),
            }
        }
        verify_file_with_cancel(&partial, SIZE, SHA256, Some(cancel)).map_err(|e| {
            if e.kind() == io::ErrorKind::Interrupted {
                "Model download cancelled.".to_string()
            } else {
                format!("Publisher file verification failed: {e}")
            }
        })?;
        models::check_gguf_header(&partial)
            .map_err(|e| format!("Verified file has an invalid GGUF header: {e}"))?;
        if cancel.load(Ordering::Relaxed) {
            return Err("Model download cancelled.".to_string());
        }
        fs::rename(&partial, &target).map_err(|e| format!("Could not finalize model: {e}"))?;
        Ok(target)
    })();
    if result.is_err() {
        let _ = fs::remove_file(&partial);
    }
    result
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn checksum_rejects_wrong_bytes_and_size() {
        let path = std::env::temp_dir().join(format!("rend-hash-test-{}", std::process::id()));
        fs::write(&path, b"abc").unwrap();
        const ABC: &str = "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad";
        assert!(verify_file(&path, 3, ABC).is_ok());
        assert!(verify_file(&path, 4, ABC).is_err());
        assert!(verify_file(&path, 3, SHA256).is_err());
        let cancelled = AtomicBool::new(true);
        assert_eq!(
            verify_file_with_cancel(&path, 3, ABC, Some(&cancelled))
                .unwrap_err()
                .kind(),
            io::ErrorKind::Interrupted
        );
        fs::remove_file(path).unwrap();
    }

    #[test]
    fn cancellation_before_network_leaves_no_model() {
        let directory =
            std::env::temp_dir().join(format!("rend-cancel-test-{}", std::process::id()));
        fs::create_dir_all(&directory).unwrap();
        let cancel = AtomicBool::new(true);
        assert!(download(&directory, &cancel).is_err());
        assert!(!directory.join(NAME).exists());
        assert!(!partial_path(&directory).exists());
        fs::remove_dir_all(directory).unwrap();
    }

    #[test]
    #[ignore = "downloads a 432 MB publisher model over HTTPS"]
    fn publisher_model_download_and_hash() {
        let directory = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../models");
        let path = download(&directory, &AtomicBool::new(false)).unwrap();
        verified_curated_file(&path).unwrap();
    }
}
