//! Pinned Windows preview engine setup. This external engine is not SCF-integrated.
use crate::model_download;
use rend_core::paths;
use std::collections::HashSet;
use std::fs::{self, File};
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;
use zip::ZipArchive;

pub const RELEASE: &str = "b11160";
pub const ARCHIVE: &str = "llama-b11160-bin-win-cpu-x64.zip";
pub const SIZE: u64 = 18_561_557;
pub const SHA256: &str = "b144d125972c57eb30062524269b31bf981dfb81d36fad6a1494e18814a06acc";

pub fn root() -> PathBuf {
    paths::data_dir().join("engine")
}

pub fn installed_exe() -> PathBuf {
    root().join(RELEASE).join("llama-completion.exe")
}

pub fn is_installed() -> bool {
    installed_exe().is_file()
        && fs::read_to_string(root().join(RELEASE).join("verified.sha256"))
            .is_ok_and(|digest| digest == SHA256)
}

pub fn partial_path() -> PathBuf {
    root().join(format!("{ARCHIVE}.part"))
}

fn required(name: &str) -> bool {
    matches!(
        name,
        "llama-completion.exe"
            | "llama-completion-impl.dll"
            | "llama-common.dll"
            | "llama.dll"
            | "ggml.dll"
            | "ggml-base.dll"
            | "libomp.dll"
            | "LICENSE-LLVM-OpenMP"
    ) || (name.starts_with("ggml-cpu-") && name.ends_with(".dll"))
}

fn version_ok(exe: &Path) -> Result<(), String> {
    let output = Command::new(exe)
        .arg("--version")
        .stdin(Stdio::null())
        .output()
        .map_err(|e| format!("Local engine could not start: {e}"))?;
    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    if !output.status.success()
        || !(stdout.contains("build 11160") || stderr.contains("build 11160"))
    {
        return Err("Local engine version/compatibility check failed".into());
    }
    Ok(())
}

fn remove_flat_stage(stage: &Path) -> io::Result<()> {
    if !stage.exists() {
        return Ok(());
    }
    if !fs::symlink_metadata(stage)?.file_type().is_dir() {
        return Err(io::Error::other("engine directory is not a real directory"));
    }
    for entry in fs::read_dir(stage)? {
        let entry = entry?;
        let name = entry.file_name();
        let name = name.to_string_lossy();
        if !entry.file_type()?.is_file() || !(required(&name) || name == "verified.sha256") {
            return Err(io::Error::other(
                "engine directory contains an unexpected entry",
            ));
        }
        fs::remove_file(entry.path())?;
    }
    fs::remove_dir(stage)
}

pub fn install_verified_archive(
    archive: &Path,
    directory: &Path,
    cancel: &AtomicBool,
) -> Result<PathBuf, String> {
    model_download::verify_file(archive, SIZE, SHA256)
        .map_err(|e| format!("Engine archive integrity check failed: {e}"))?;
    if cancel.load(Ordering::Relaxed) {
        return Err("Engine setup cancelled".into());
    }
    fs::create_dir_all(directory).map_err(|e| e.to_string())?;
    let target = directory.join(RELEASE);
    if target.exists() {
        if is_installed_at(&target) {
            return version_ok(&target.join("llama-completion.exe")).map(|()| target);
        }
        remove_flat_stage(&target)
            .map_err(|e| format!("Cannot clear incomplete engine setup: {e}"))?;
    }
    fs::create_dir(&target).map_err(|e| format!("Cannot create engine directory: {e}"))?;
    let result = (|| {
        let file = File::open(archive).map_err(|e| e.to_string())?;
        let mut zip = ZipArchive::new(file).map_err(|e| e.to_string())?;
        if zip.len() > 128 {
            return Err("Engine archive has too many entries".into());
        }
        let mut names = HashSet::new();
        let mut total_bytes = 0_u64;
        for index in 0..zip.len() {
            let entry = zip.by_index(index).map_err(|e| e.to_string())?;
            let name = entry.name();
            if entry.is_dir()
                || entry.is_symlink()
                || entry.enclosed_name().is_none()
                || name.contains(['/', '\\', ':'])
                || name == "."
                || name == ".."
                || !names.insert(name.to_ascii_lowercase())
            {
                return Err("Unsafe or duplicate engine archive entry".into());
            }
            total_bytes = total_bytes
                .checked_add(entry.size())
                .ok_or("Engine archive size overflow")?;
            if entry.size() > 16 * 1024 * 1024 || total_bytes > 128 * 1024 * 1024 {
                return Err("Engine archive extraction limit exceeded".into());
            }
        }
        if !names.contains("llama-completion.exe") {
            return Err("Engine archive lacks the completion executable".into());
        }
        for index in 0..zip.len() {
            if cancel.load(Ordering::Relaxed) {
                return Err("Engine setup cancelled".into());
            }
            let mut entry = zip.by_index(index).map_err(|e| e.to_string())?;
            if !required(entry.name()) {
                continue;
            }
            let path = target.join(entry.name());
            let mut output = File::create(&path).map_err(|e| e.to_string())?;
            let copied = io::copy(&mut entry, &mut output).map_err(|e| e.to_string())?;
            if copied != entry.size() {
                return Err("Engine file extraction was incomplete".into());
            }
            output.flush().map_err(|e| e.to_string())?;
        }
        if cancel.load(Ordering::Relaxed) {
            return Err("Engine setup cancelled".into());
        }
        version_ok(&target.join("llama-completion.exe"))?;
        fs::write(target.join("verified.sha256"), SHA256).map_err(|e| e.to_string())?;
        Ok(target.clone())
    })();
    if result.is_err() {
        let _ = remove_flat_stage(&target);
    }
    result
}

fn is_installed_at(target: &Path) -> bool {
    target.join("llama-completion.exe").is_file()
        && fs::read_to_string(target.join("verified.sha256")).is_ok_and(|digest| digest == SHA256)
}

pub fn download(cancel: &AtomicBool) -> Result<PathBuf, String> {
    if cancel.load(Ordering::Relaxed) {
        return Err("Engine setup cancelled".into());
    }
    let directory = root();
    fs::create_dir_all(&directory).map_err(|e| e.to_string())?;
    let installed = installed_exe();
    if is_installed() {
        version_ok(&installed)?;
        return Ok(installed);
    }
    let partial = partial_path();
    if partial.exists() {
        fs::remove_file(&partial).map_err(|e| e.to_string())?;
    }
    let url =
        format!("https://github.com/ggml-org/llama.cpp/releases/download/{RELEASE}/{ARCHIVE}");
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
            .map_err(|e| format!("Could not start engine download: {e}"))?;
        loop {
            if cancel.load(Ordering::Relaxed) {
                let _ = child.kill();
                let _ = child.wait();
                return Err("Engine setup cancelled".into());
            }
            match child.try_wait() {
                Ok(Some(status)) if status.success() => break,
                Ok(Some(status)) => return Err(format!("Engine download failed: {status}")),
                Ok(None) => std::thread::sleep(Duration::from_millis(100)),
                Err(e) => return Err(format!("Could not monitor engine download: {e}")),
            }
        }
        install_verified_archive(&partial, &directory, cancel)?;
        Ok(installed)
    })();
    let _ = fs::remove_file(&partial);
    result
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cancellation_before_network_leaves_no_install() {
        let cancel = AtomicBool::new(true);
        assert!(download(&cancel).is_err());
    }

    #[test]
    #[ignore = "requires REND_TEST_ENGINE_ARCHIVE with the pinned official Windows release ZIP"]
    fn installs_verified_official_engine() {
        let archive = PathBuf::from(std::env::var("REND_TEST_ENGINE_ARCHIVE").unwrap());
        let target = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../target/engine-install-test");
        let installed =
            install_verified_archive(&archive, &target, &AtomicBool::new(false)).unwrap();
        version_ok(&installed.join("llama-completion.exe")).unwrap();
    }

    #[test]
    #[ignore = "downloads and installs the pinned official Windows engine under the user's Rend data directory"]
    fn downloads_official_engine_and_launches() {
        let installed = download(&AtomicBool::new(false)).unwrap();
        assert!(is_installed());
        version_ok(&installed).unwrap();
    }
}
