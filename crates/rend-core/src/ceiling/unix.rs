//! Unix ceilings: Linux cgroup v2/v1 memory controllers, then
//! `RLIMIT_DATA`; macOS is measure-only.

use super::{CeilingRun, Mechanism};
use std::ffi::OsString;
use std::io;
use std::os::unix::process::CommandExt;
use std::path::Path;
use std::process::Command;
use std::time::Instant;

#[cfg(target_os = "linux")]
use std::ffi::CString;
#[cfg(target_os = "linux")]
use std::fs;
#[cfg(target_os = "linux")]
use std::os::unix::ffi::OsStrExt;
#[cfg(target_os = "linux")]
use std::path::PathBuf;

/// Name prefix of cgroups Rend creates; `self_charge` trusts only these.
#[cfg(target_os = "linux")]
const CGROUP_PREFIX: &str = "rend-ceiling-";

/// A cgroup created for one run; removed on drop once its tasks have exited.
#[cfg(target_os = "linux")]
struct Cgroup {
    dir: PathBuf,
    v2: bool,
}

#[cfg(target_os = "linux")]
impl Drop for Cgroup {
    fn drop(&mut self) {
        let _ = fs::remove_dir(&self.dir);
    }
}

#[cfg(target_os = "linux")]
struct Mount {
    point: PathBuf,
    root: String,
    v2: bool,
}

/// Parses /proc/self/mountinfo for the memory-capable cgroup hierarchies.
#[cfg(target_os = "linux")]
fn cgroup_mounts() -> Vec<Mount> {
    let Ok(info) = fs::read_to_string("/proc/self/mountinfo") else {
        return Vec::new();
    };
    let mut mounts = Vec::new();
    for line in info.lines() {
        let Some((left, right)) = line.split_once(" - ") else {
            continue;
        };
        let fields: Vec<&str> = left.split(' ').collect();
        let tail: Vec<&str> = right.split(' ').collect();
        if fields.len() < 5 || tail.len() < 3 {
            continue;
        }
        let v2 = tail[0] == "cgroup2";
        let v1_memory = tail[0] == "cgroup" && tail[2].split(',').any(|o| o == "memory");
        if v2 || v1_memory {
            mounts.push(Mount {
                point: PathBuf::from(unescape_mount(fields[4])),
                root: unescape_mount(fields[3]),
                v2,
            });
        }
    }
    mounts
}

#[cfg(target_os = "linux")]
fn unescape_mount(field: &str) -> String {
    field.replace("\\040", " ").replace("\\011", "\t")
}

/// This process's cgroup path within the v2 hierarchy or the v1 memory one.
#[cfg(target_os = "linux")]
fn own_cgroup(v2: bool) -> Option<String> {
    let groups = fs::read_to_string("/proc/self/cgroup").ok()?;
    groups.lines().find_map(|line| {
        let mut parts = line.splitn(3, ':');
        let (id, controllers, path) = (parts.next()?, parts.next()?, parts.next()?);
        let hit = if v2 {
            id == "0" && controllers.is_empty()
        } else {
            controllers.split(',').any(|c| c == "memory")
        };
        hit.then(|| path.to_string())
    })
}

#[cfg(target_os = "linux")]
fn cgroup_dir(mount: &Mount) -> Option<PathBuf> {
    let own = own_cgroup(mount.v2)?;
    let relative = if mount.root == "/" {
        own.as_str()
    } else {
        own.strip_prefix(&mount.root)?
    };
    Some(mount.point.join(relative.trim_start_matches('/')))
}

/// Candidate parents where a child memory cgroup can be created.
#[cfg(target_os = "linux")]
fn candidate_parents() -> Vec<(PathBuf, bool)> {
    let mut out = Vec::new();
    let mounts = cgroup_mounts();
    // Prefer v2 when the unified hierarchy is mounted with the memory controller.
    for mount in mounts.iter().filter(|m| m.v2) {
        let controllers =
            fs::read_to_string(mount.point.join("cgroup.controllers")).unwrap_or_default();
        if !controllers.split_whitespace().any(|c| c == "memory") {
            continue;
        }
        if let Some(own) = cgroup_dir(mount) {
            // A v2 cgroup that holds processes cannot also host controllers
            // for children, so the parent (sibling placement) is tried too.
            if let Some(parent) = own.parent().filter(|p| p.starts_with(&mount.point)) {
                out.push((parent.to_path_buf(), true));
            }
            out.push((own, true));
        }
    }
    for mount in mounts.iter().filter(|m| !m.v2) {
        if let Some(own) = cgroup_dir(mount) {
            out.push((own, false));
        }
        out.push((mount.point.clone(), false));
    }
    out
}

#[cfg(target_os = "linux")]
fn v2_memory_delegated(parent: &Path) -> bool {
    fs::read_to_string(parent.join("cgroup.subtree_control"))
        .is_ok_and(|s| s.split_whitespace().any(|c| c == "memory"))
}

#[cfg(target_os = "linux")]
fn writable(dir: &Path) -> bool {
    CString::new(dir.as_os_str().as_bytes())
        .map(|c| unsafe { libc::access(c.as_ptr(), libc::W_OK) } == 0)
        .unwrap_or(false)
}

#[cfg(target_os = "linux")]
fn create_cgroup(limit_bytes: u64) -> Option<Cgroup> {
    let unique = format!(
        "{CGROUP_PREFIX}{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0)
    );
    for (parent, v2) in candidate_parents() {
        if !writable(&parent) || (v2 && !v2_memory_delegated(&parent)) {
            continue;
        }
        let dir = parent.join(&unique);
        if fs::create_dir(&dir).is_err() {
            continue;
        }
        let group = Cgroup { dir, v2 };
        let configured = if v2 {
            let ok = fs::write(group.dir.join("memory.max"), limit_bytes.to_string()).is_ok();
            // Absent when swap accounting is off; then there is no swap escape either.
            let _ = fs::write(group.dir.join("memory.swap.max"), "0");
            ok
        } else {
            let ok = fs::write(
                group.dir.join("memory.limit_in_bytes"),
                limit_bytes.to_string(),
            )
            .is_ok();
            let _ = fs::write(
                group.dir.join("memory.memsw.limit_in_bytes"),
                limit_bytes.to_string(),
            );
            ok
        };
        if configured {
            return Some(group);
        }
    }
    None
}

#[cfg(target_os = "linux")]
fn read_u64(path: &Path) -> Option<u64> {
    fs::read_to_string(path).ok()?.trim().parse().ok()
}

#[cfg(target_os = "linux")]
fn keyed(path: &Path, key: &str) -> Option<u64> {
    fs::read_to_string(path).ok()?.lines().find_map(|line| {
        let (k, v) = line.split_once(' ')?;
        (k == key).then(|| v.trim().parse().ok()).flatten()
    })
}

/// The kernel charge of this process's own memory cgroup when it has a
/// finite limit (for example a node launched under `--cap-mib`).
pub fn self_charge() -> Option<super::Charge> {
    #[cfg(target_os = "linux")]
    {
        const UNLIMITED: u64 = 1 << 60;
        for mount in cgroup_mounts() {
            let Some(dir) = cgroup_dir(&mount) else {
                continue;
            };
            // Only a cgroup Rend created for this run speaks for this process;
            // an enclosing container or session cgroup also holds other work.
            if !dir
                .file_name()
                .is_some_and(|n| n.to_string_lossy().starts_with(CGROUP_PREFIX))
            {
                continue;
            }
            let (current, peak, limit) = if mount.v2 {
                (
                    read_u64(&dir.join("memory.current")),
                    read_u64(&dir.join("memory.peak")),
                    read_u64(&dir.join("memory.max")),
                )
            } else {
                (
                    read_u64(&dir.join("memory.usage_in_bytes")),
                    read_u64(&dir.join("memory.max_usage_in_bytes")),
                    read_u64(&dir.join("memory.limit_in_bytes")),
                )
            };
            if let (Some(current), Some(limit)) = (current, limit) {
                if limit < UNLIMITED {
                    return Some(super::Charge {
                        mechanism: if mount.v2 {
                            Mechanism::CgroupV2
                        } else {
                            Mechanism::CgroupV1
                        },
                        current,
                        peak,
                        limit,
                    });
                }
            }
        }
        None
    }
    #[cfg(not(target_os = "linux"))]
    {
        None
    }
}

pub fn available() -> Mechanism {
    #[cfg(target_os = "linux")]
    {
        for (parent, v2) in candidate_parents() {
            if writable(&parent) && (!v2 || v2_memory_delegated(&parent)) {
                return if v2 {
                    Mechanism::CgroupV2
                } else {
                    Mechanism::CgroupV1
                };
            }
        }
        Mechanism::RlimitData
    }
    #[cfg(target_os = "macos")]
    {
        Mechanism::Unenforced
    }
    #[cfg(not(any(target_os = "linux", target_os = "macos")))]
    {
        Mechanism::RlimitData
    }
}

/// Async-signal-safe decimal formatting for use between fork and exec.
#[cfg(target_os = "linux")]
fn format_pid(mut pid: u32, buf: &mut [u8; 12]) -> usize {
    let mut digits = [0u8; 10];
    let mut n = 0;
    loop {
        digits[n] = b'0' + (pid % 10) as u8;
        n += 1;
        pid /= 10;
        if pid == 0 {
            break;
        }
    }
    for i in 0..n {
        buf[i] = digits[n - 1 - i];
    }
    buf[n] = b'\n';
    n + 1
}

pub fn run_capped(
    program: &OsString,
    args: &[OsString],
    limit_bytes: u64,
    allow_unenforced: bool,
) -> Result<CeilingRun, String> {
    let mut command = Command::new(program);
    command.args(args);

    #[cfg(target_os = "linux")]
    let group = create_cgroup(limit_bytes);
    #[cfg(not(target_os = "linux"))]
    let group: Option<()> = None;

    #[cfg(target_os = "linux")]
    let mechanism = match &group {
        Some(g) if g.v2 => Mechanism::CgroupV2,
        Some(_) => Mechanism::CgroupV1,
        None => Mechanism::RlimitData,
    };
    #[cfg(target_os = "macos")]
    let mechanism = Mechanism::Unenforced;
    #[cfg(not(any(target_os = "linux", target_os = "macos")))]
    let mechanism = Mechanism::RlimitData;

    if !mechanism.enforced() && !allow_unenforced {
        return Err(
            "this OS offers no kernel memory ceiling Rend can apply to a launched program; \
             pass --allow-unenforced to run measure-only"
                .into(),
        );
    }

    #[cfg(target_os = "linux")]
    if let Some(g) = &group {
        let procs = CString::new(g.dir.join("cgroup.procs").as_os_str().as_bytes())
            .map_err(|_| "cgroup path contains NUL")?;
        // SAFETY: only async-signal-safe libc calls run between fork and exec.
        unsafe {
            command.pre_exec(move || {
                let fd = libc::open(procs.as_ptr(), libc::O_WRONLY | libc::O_CLOEXEC);
                if fd < 0 {
                    return Err(io::Error::last_os_error());
                }
                let mut buf = [0u8; 12];
                let len = format_pid(libc::getpid() as u32, &mut buf);
                let written = libc::write(fd, buf.as_ptr().cast(), len);
                libc::close(fd);
                if written < 0 {
                    return Err(io::Error::last_os_error());
                }
                Ok(())
            });
        }
    }
    if mechanism == Mechanism::RlimitData {
        let limit = limit_bytes as libc::rlim_t;
        // SAFETY: setrlimit is async-signal-safe.
        unsafe {
            command.pre_exec(move || {
                let rl = libc::rlimit {
                    rlim_cur: limit,
                    rlim_max: limit,
                };
                if libc::setrlimit(libc::RLIMIT_DATA, &rl) != 0 {
                    return Err(io::Error::last_os_error());
                }
                Ok(())
            });
        }
    }
    let _ = &group;
    // If the supervising process dies, the capped workload dies with it.
    #[cfg(target_os = "linux")]
    // SAFETY: prctl is async-signal-safe.
    unsafe {
        command.pre_exec(|| {
            if libc::prctl(libc::PR_SET_PDEATHSIG, libc::SIGKILL) != 0 {
                return Err(io::Error::last_os_error());
            }
            Ok(())
        });
    }

    let start = Instant::now();
    let child = command
        .spawn()
        .map_err(|e| format!("launch {} failed: {e}", Path::new(program).display()))?;
    let pid = child.id() as libc::pid_t;
    let mut status: libc::c_int = 0;
    // SAFETY: zeroed rusage is a valid out-parameter.
    let mut usage: libc::rusage = unsafe { std::mem::zeroed() };
    loop {
        // SAFETY: waits for our own child; std's Child is not waited afterwards.
        let r = unsafe { libc::wait4(pid, &mut status, 0, &mut usage) };
        if r == pid {
            break;
        }
        let error = io::Error::last_os_error();
        if error.kind() != io::ErrorKind::Interrupted {
            return Err(format!("wait4 failed: {error}"));
        }
    }
    let elapsed_s = start.elapsed().as_secs_f64();
    drop(child);
    let (exit_code, signal) = if libc::WIFEXITED(status) {
        (Some(libc::WEXITSTATUS(status)), None)
    } else if libc::WIFSIGNALED(status) {
        (None, Some(libc::WTERMSIG(status)))
    } else {
        (None, None)
    };
    // Linux reports ru_maxrss in KiB; macOS in bytes.
    let maxrss = usage.ru_maxrss.max(0) as u64;
    let peak_rss_bytes = Some(if cfg!(target_os = "macos") {
        maxrss
    } else {
        maxrss * 1024
    });

    #[cfg(target_os = "linux")]
    let (peak_charged_bytes, limit_hit) = match &group {
        Some(g) if g.v2 => (
            read_u64(&g.dir.join("memory.peak")),
            keyed(&g.dir.join("memory.events"), "oom_kill").map(|n| n > 0),
        ),
        Some(g) => (
            read_u64(&g.dir.join("memory.max_usage_in_bytes")),
            keyed(&g.dir.join("memory.oom_control"), "oom_kill")
                .map(|n| n > 0)
                .or(Some(signal == Some(libc::SIGKILL))),
        ),
        None => (None, None),
    };
    #[cfg(not(target_os = "linux"))]
    let (peak_charged_bytes, limit_hit) = (None, None);

    Ok(CeilingRun {
        mechanism,
        limit_bytes,
        exit_code,
        signal,
        elapsed_s,
        peak_charged_bytes,
        peak_rss_bytes,
        limit_hit,
    })
}

#[cfg(all(test, target_os = "linux"))]
mod tests {
    use super::*;

    #[test]
    fn pid_formatting_is_decimal_with_newline() {
        let mut buf = [0u8; 12];
        let n = format_pid(40213, &mut buf);
        assert_eq!(&buf[..n], b"40213\n");
        let n = format_pid(0, &mut buf);
        assert_eq!(&buf[..n], b"0\n");
    }
}
