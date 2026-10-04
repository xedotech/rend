//! Linux cap for `perf-launch --cap-mib`.
//!
//! `RLIMIT_AS` is applied in the child before `exec`, so it covers the new
//! program's virtual address space. A cgroup v2 `memory.max` is added only
//! when this process's cgroup already delegates the memory controller. That
//! controller is a resident-charge ceiling; `RLIMIT_AS` is not.

use std::fs;
use std::io::{self, ErrorKind};
use std::os::unix::process::CommandExt;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::time::Instant;

const RLIMIT_AS: i32 = 9;

#[repr(C)]
struct RLimit {
    rlim_cur: u64,
    rlim_max: u64,
}

#[repr(C)]
struct Timeval {
    sec: i64,
    usec: i64,
}

#[repr(C)]
struct RUsage {
    ru_utime: Timeval,
    ru_stime: Timeval,
    ru_maxrss: i64,
    ru_ixrss: i64,
    ru_idrss: i64,
    ru_isrss: i64,
    ru_minflt: i64,
    ru_majflt: i64,
    ru_nswap: i64,
    ru_inblock: i64,
    ru_oublock: i64,
    ru_msgsnd: i64,
    ru_msgrcv: i64,
    ru_nsignals: i64,
    ru_nvcsw: i64,
    ru_nivcsw: i64,
}

extern "C" {
    fn setrlimit(resource: i32, rlim: *const RLimit) -> i32;
    fn wait4(pid: i32, status: *mut i32, options: i32, usage: *mut RUsage) -> i32;
}

pub struct CapRun {
    pub exit_code: i32,
    pub peak_rss_bytes: u64,
    pub method: &'static str,
    pub note: String,
    pub elapsed_s: f64,
}

pub fn run_capped(program: &str, args: &[String], limit_bytes: u64) -> Result<CapRun, String> {
    if limit_bytes == 0 {
        return Err("memory cap must be non-zero".into());
    }
    let cgroup = match CgroupSlot::try_prepare(limit_bytes) {
        Ok(slot) => slot,
        Err(error) => {
            return Err(error);
        }
    };
    let started = Instant::now();
    let mut command = Command::new(program);
    command.args(args).stdin(Stdio::null());
    unsafe {
        command.pre_exec(move || {
            let limit = RLimit {
                rlim_cur: limit_bytes,
                rlim_max: limit_bytes,
            };
            if setrlimit(RLIMIT_AS, &limit) != 0 {
                return Err(io::Error::last_os_error());
            }
            Ok(())
        });
    }
    let mut child = command
        .spawn()
        .map_err(|error| format!("capped launch failed: {error}"))?;
    if let Some(slot) = &cgroup {
        let pid_file = slot.path.join("cgroup.procs");
        if let Err(error) = fs::write(&pid_file, child.id().to_string()) {
            let pid = child.id();
            let _ = child.kill();
            let _ = child.wait();
            return Err(format!(
                "failed to place pid {pid} in {}: {error}",
                pid_file.display()
            ));
        }
    }
    let (exit_code, rusage_rss) = reap(child)?;
    let (method, peak_rss, note) = if let Some(slot) = &cgroup {
        let cgroup_peak = read_u64(&slot.path.join("memory.peak")).ok();
        (
            "cgroup-memory.max+rlimit-as",
            cgroup_peak.unwrap_or(rusage_rss),
            "cgroup v2 memory.max charges the child after spawn returns, and RLIMIT_AS caps virtual address space from before exec. Page cache outside the cgroup is not charged. The spawn-to-move window is not closed.",
        )
    } else {
        (
            "rlimit-as",
            rusage_rss,
            "RLIMIT_AS caps virtual address space for the new program. This cgroup does not delegate the memory controller, so resident DRAM and page cache are not capped.",
        )
    };
    Ok(CapRun {
        exit_code,
        peak_rss_bytes: peak_rss,
        method,
        note: note.into(),
        elapsed_s: started.elapsed().as_secs_f64(),
    })
}

pub fn memory_controller_delegated(subtree_control: &str) -> bool {
    subtree_control
        .split_whitespace()
        .any(|token| token == "memory")
}

struct CgroupSlot {
    path: PathBuf,
}

impl CgroupSlot {
    fn try_prepare(limit_bytes: u64) -> Result<Option<Self>, String> {
        let Some(parent) = delegated_parent() else {
            return Ok(None);
        };
        match Self::create(&parent, limit_bytes) {
            Ok(slot) => Ok(Some(slot)),
            Err(error) => Err(format!(
                "cgroup memory controller is delegated but the child cap could not be created: {error}"
            )),
        }
    }

    fn create(parent: &Path, limit_bytes: u64) -> io::Result<Self> {
        let path = parent.join(format!(
            "rend-cap-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|stamp| stamp.as_nanos())
                .unwrap_or(0)
        ));
        fs::create_dir(&path)?;
        if let Err(error) = fs::write(path.join("memory.max"), limit_bytes.to_string()) {
            let _ = fs::remove_dir(&path);
            return Err(error);
        }
        match fs::write(path.join("memory.swap.max"), "0") {
            Ok(()) => {}
            Err(error) if error.kind() == ErrorKind::NotFound => {}
            Err(_) => {
                // Swap may remain available. The caller still has RLIMIT_AS.
            }
        }
        Ok(Self { path })
    }
}

impl Drop for CgroupSlot {
    fn drop(&mut self) {
        let _ = fs::remove_dir(&self.path);
    }
}

fn delegated_parent() -> Option<PathBuf> {
    let text = fs::read_to_string("/proc/self/cgroup").ok()?;
    let relative = text.lines().find_map(|line| {
        let mut parts = line.splitn(3, ':');
        let id = parts.next()?;
        let controllers = parts.next()?;
        let path = parts.next()?;
        (id == "0" && controllers.is_empty()).then_some(path)
    })?;
    let parent = Path::new("/sys/fs/cgroup").join(relative.trim_start_matches('/'));
    let control = fs::read_to_string(parent.join("cgroup.subtree_control")).ok()?;
    memory_controller_delegated(&control).then_some(parent)
}

fn read_u64(path: &Path) -> io::Result<u64> {
    let text = fs::read_to_string(path)?;
    text.trim()
        .parse()
        .map_err(|error| io::Error::new(ErrorKind::InvalidData, error))
}

fn reap(child: Child) -> Result<(i32, u64), String> {
    let pid = child.id() as i32;
    let mut status = 0;
    let mut usage = std::mem::MaybeUninit::<RUsage>::zeroed();
    let waited = unsafe { wait4(pid, &mut status, 0, usage.as_mut_ptr()) };
    if waited < 0 {
        let error = io::Error::last_os_error();
        drop(child);
        return Err(format!("wait failed: {error}"));
    }
    std::mem::forget(child);
    let usage = unsafe { usage.assume_init() };
    let peak = u64::try_from(usage.ru_maxrss)
        .unwrap_or(0)
        .saturating_mul(1024);
    Ok((exit_code_from_status(status), peak))
}

fn exit_code_from_status(status: i32) -> i32 {
    if status & 0x7f == 0 {
        (status >> 8) & 0xff
    } else {
        128 + (status & 0x7f)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn subtree_control_needs_a_memory_token() {
        assert!(memory_controller_delegated("cpu memory io"));
        assert!(!memory_controller_delegated("cpu io"));
        assert!(!memory_controller_delegated("memory.max"));
        assert!(!memory_controller_delegated(""));
    }

    #[test]
    fn rlimit_allows_a_small_program_and_stops_a_large_touch() {
        let source = std::env::temp_dir().join(format!("rend-cap-{}.c", std::process::id()));
        let binary = std::env::temp_dir().join(format!("rend-cap-{}", std::process::id()));
        std::fs::write(
            &source,
            r#"
            #include <stdlib.h>
            #include <string.h>
            int main(int argc, char **argv) {
                size_t n = argc > 1 ? strtoul(argv[1], 0, 10) : 1;
                unsigned char *p = malloc(n);
                if (!p) return 2;
                memset(p, 1, n);
                return 0;
            }
            "#,
        )
        .unwrap();
        let compiled = Command::new("gcc")
            .args(["-O2", "-o"])
            .arg(&binary)
            .arg(&source)
            .status()
            .expect("gcc");
        assert!(compiled.success());
        let small = run_capped(
            binary.to_str().unwrap(),
            &[format!("{}", 64 * 1024)],
            256 * 1024 * 1024,
        )
        .unwrap();
        assert_eq!(small.exit_code, 0, "{}", small.note);
        assert_eq!(small.method, "rlimit-as");
        assert!(small.peak_rss_bytes > 0, "ru_maxrss should be sampled");
        let large = run_capped(
            binary.to_str().unwrap(),
            &[format!("{}", 64 * 1024 * 1024)],
            8 * 1024 * 1024,
        )
        .unwrap();
        assert_ne!(
            large.exit_code, 0,
            "64 MiB touch must fail under an 8 MiB virtual cap"
        );
        let _ = std::fs::remove_file(&source);
        let _ = std::fs::remove_file(&binary);
    }
}
