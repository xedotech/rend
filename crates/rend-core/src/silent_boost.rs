use crate::cool_scheduler::CoolScheduler;
use crate::genperf;
#[cfg(target_os = "linux")]
use std::collections::BTreeSet;
use std::fs;
use std::io;
use std::path::{Path, PathBuf};
use std::thread;
use std::time::Duration;

#[cfg(target_os = "linux")]
fn decode_file_url(url: &str) -> Option<PathBuf> {
    let raw = url.strip_prefix("file://")?;
    if !raw.starts_with('/') {
        return None;
    }
    let bytes = raw.as_bytes();
    let mut decoded = Vec::new();
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%' && i + 2 < bytes.len() {
            let hex = std::str::from_utf8(&bytes[i + 1..i + 3]).ok()?;
            decoded.push(u8::from_str_radix(hex, 16).ok()?);
            i += 3;
        } else {
            decoded.push(bytes[i]);
            i += 1;
        }
    }
    Some(PathBuf::from(String::from_utf8(decoded).ok()?))
}

/// File hints are advisory. No process memory is changed and no kernel driver
/// or system-wide RAM multiplier is installed.
#[cfg(target_os = "linux")]
pub fn discover(max_files: usize, watch: &[PathBuf]) -> Vec<PathBuf> {
    let mut seen = BTreeSet::new();
    let mut found = Vec::new();
    for dir in watch {
        if dir.is_file() {
            if seen.insert(dir.clone()) {
                found.push(dir.clone());
            }
            if found.len() >= max_files {
                return found;
            }
            continue;
        }
        if let Ok(entries) = fs::read_dir(dir) {
            for entry in entries.flatten().take(128) {
                if entry.file_type().is_ok_and(|t| t.is_file()) && seen.insert(entry.path()) {
                    found.push(entry.path());
                }
                if found.len() >= max_files {
                    return found;
                }
            }
        }
    }
    let recent = std::env::var_os("XDG_DATA_HOME")
        .map(PathBuf::from)
        .or_else(|| std::env::var_os("HOME").map(|h| PathBuf::from(h).join(".local/share")));
    if let Some(recent) = recent {
        if let Ok(xml) = fs::read_to_string(recent.join("recently-used.xbel")) {
            for section in xml.split("href=\"file://").skip(1).take(256) {
                if let Some(end) = section.find('"') {
                    if let Some(path) = decode_file_url(&format!("file://{}", &section[..end])) {
                        if path.is_file() && seen.insert(path.clone()) {
                            found.push(path);
                        }
                        if found.len() >= max_files {
                            return found;
                        }
                    }
                }
            }
        }
    }
    if let Ok(pids) = fs::read_dir("/proc") {
        for pid in pids.flatten().take(512) {
            if !pid
                .file_name()
                .to_string_lossy()
                .chars()
                .all(|c| c.is_ascii_digit())
            {
                continue;
            }
            if let Ok(fds) = fs::read_dir(pid.path().join("fd")) {
                for fd in fds.flatten().take(128) {
                    if let Ok(path) = fs::read_link(fd.path()) {
                        if path.is_file() && seen.insert(path.clone()) {
                            found.push(path);
                        }
                    }
                    if found.len() >= max_files {
                        return found;
                    }
                }
            }
            if let Ok(maps) = fs::read_to_string(pid.path().join("maps")) {
                for line in maps.lines().take(4096) {
                    if let Some(path) = line.split_whitespace().find(|token| token.starts_with('/'))
                    {
                        let path = PathBuf::from(path);
                        if path.is_file() && seen.insert(path.clone()) {
                            found.push(path);
                        }
                        if found.len() >= max_files {
                            return found;
                        }
                    }
                }
            }
            if found.len() >= max_files {
                break;
            }
        }
    }
    found
}
#[cfg(not(target_os = "linux"))]
pub fn discover(_max_files: usize, _watch: &[PathBuf]) -> Vec<PathBuf> {
    Vec::new()
}

pub fn run(watch: &[PathBuf], state: &Path, once: bool) -> io::Result<()> {
    if !cfg!(target_os = "linux") {
        return Err(io::Error::new(
            io::ErrorKind::Unsupported,
            "Linux daemon only",
        ));
    }
    if let Some(parent) = state.parent() {
        fs::create_dir_all(parent)?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            fs::set_permissions(parent, fs::Permissions::from_mode(0o700))?;
        }
    }
    let owner = std::process::id().to_string();
    fs::write(state, &owner)?;
    let stats = state.with_extension("stats");
    let watched_file = watch.iter().find(|path| path.is_file());
    let mut advised_total = 0_u64;
    let mut watched_file_advised = false;
    fs::write(&stats, "advised_total=0\nwatched_file_advised=no\n")?;
    let scheduler = CoolScheduler::laptop();
    while fs::read_to_string(state).ok().as_deref() == Some(owner.as_str()) {
        if scheduler.sample().prefetch {
            for path in discover(32, watch) {
                // Cap work and ignore files we cannot access as the current user.
                if fs::metadata(&path).is_ok_and(|m| m.len() <= 256 * 1024 * 1024)
                    && genperf::advise(&path).is_ok()
                {
                    advised_total += 1;
                    if watched_file.is_some_and(|file| file == &path) {
                        watched_file_advised = true;
                    }
                }
            }
        }
        fs::write(
            &stats,
            format!(
                "advised_total={advised_total}\nwatched_file_advised={}\n",
                if watched_file_advised { "yes" } else { "no" }
            ),
        )?;
        if once {
            break;
        }
        thread::sleep(Duration::from_secs(15));
    }
    if fs::read_to_string(state).ok().as_deref() == Some(owner.as_str()) {
        let _ = fs::remove_file(state);
    }
    Ok(())
}

#[cfg(all(test, target_os = "linux"))]
mod tests {
    use super::*;
    #[cfg(target_os = "linux")]
    #[test]
    fn opted_in_watch_file_takes_priority_under_limit() {
        let dir = std::env::temp_dir().join(format!(
            "rend-watch-test-{}-{:?}",
            std::process::id(),
            std::thread::current().id()
        ));
        fs::create_dir_all(&dir).unwrap();
        let file = dir.join("workload.bin");
        fs::write(&file, b"sample").unwrap();
        assert_eq!(discover(1, std::slice::from_ref(&dir)), vec![file.clone()]);
        assert_eq!(discover(1, std::slice::from_ref(&file)), vec![file]);
        fs::remove_dir_all(dir).unwrap();
    }
}
