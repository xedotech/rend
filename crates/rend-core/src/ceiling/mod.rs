//! Kernel-enforced memory ceilings for a launched workload, per platform.
//!
//! Each backend names exactly what the kernel limits, because the mechanisms
//! differ: a Windows Job Object caps committed private bytes; a Linux cgroup
//! caps resident memory *including* page cache (and swap when accounted);
//! `RLIMIT_DATA` caps private writable address space. macOS exposes no
//! per-process hard limit usable here, so it is measure-only and must be
//! requested explicitly. A `BudgetTracker` lease is never a substitute.

use std::ffi::OsString;

#[cfg(unix)]
mod unix;
#[cfg(windows)]
pub mod windows;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mechanism {
    /// Windows Job Object `LIMIT_PROCESS_MEMORY` (committed private bytes).
    WindowsJobCommit,
    /// Linux cgroup v2 `memory.max` + `memory.swap.max=0`.
    CgroupV2,
    /// Linux cgroup v1 `memory.limit_in_bytes` (+ `memsw` when available).
    CgroupV1,
    /// `setrlimit(RLIMIT_DATA)`: private writable mappings and heap.
    RlimitData,
    /// No kernel limit; peak resident set is measured only.
    Unenforced,
}

impl Mechanism {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::WindowsJobCommit => "windows-job-commit",
            Self::CgroupV2 => "linux-cgroup-v2",
            Self::CgroupV1 => "linux-cgroup-v1",
            Self::RlimitData => "rlimit-data",
            Self::Unenforced => "unenforced",
        }
    }
    pub fn enforced(self) -> bool {
        self != Self::Unenforced
    }
    /// What the kernel actually limits, in plain words.
    pub fn limits(self) -> &'static str {
        match self {
            Self::WindowsJobCommit => "committed private memory (not resident set or page cache)",
            Self::CgroupV2 | Self::CgroupV1 => {
                "resident memory including page cache charged to the workload; swap disallowed where accounted"
            }
            Self::RlimitData => {
                "private writable address space (heap, anonymous maps, thread stacks); not page cache"
            }
            Self::Unenforced => "nothing: measurement only",
        }
    }
}

pub struct CeilingRun {
    pub mechanism: Mechanism,
    pub limit_bytes: u64,
    /// Exit code, or None when terminated by a signal.
    pub exit_code: Option<i32>,
    pub signal: Option<i32>,
    pub elapsed_s: f64,
    /// Kernel-reported peak charged to the ceiling (commit or cgroup usage).
    pub peak_charged_bytes: Option<u64>,
    /// Peak resident set of the direct child from `wait4`/rusage.
    pub peak_rss_bytes: Option<u64>,
    /// True when the kernel reports the limit was hit (OOM kill or failcnt).
    pub limit_hit: Option<bool>,
}

impl CeilingRun {
    pub fn success(&self) -> bool {
        self.exit_code == Some(0)
    }
    pub fn summary(&self) -> String {
        let bytes = |v: Option<u64>| v.map(|b| b.to_string()).unwrap_or_else(|| "n/a".into());
        let status = match (self.exit_code, self.signal) {
            (Some(code), _) => format!("exit {code}"),
            (None, Some(sig)) => format!("signal {sig}"),
            _ => "unknown exit".into(),
        };
        format!(
            "{status}; mechanism {} ({}); limit {} bytes; kernel peak charged {} bytes; peak RSS {} bytes; limit hit {}; elapsed {:.3}s",
            self.mechanism.as_str(),
            self.mechanism.limits(),
            self.limit_bytes,
            bytes(self.peak_charged_bytes),
            bytes(self.peak_rss_bytes),
            self.limit_hit
                .map(|hit| if hit { "yes" } else { "no" })
                .unwrap_or("unknown"),
            self.elapsed_s
        )
    }
    pub fn json(&self) -> String {
        let num = |v: Option<u64>| v.map(|b| b.to_string()).unwrap_or_else(|| "null".into());
        let int = |v: Option<i32>| v.map(|b| b.to_string()).unwrap_or_else(|| "null".into());
        format!(
            "{{\"mechanism\":\"{}\",\"enforced\":{},\"limits\":\"{}\",\"limit_bytes\":{},\"exit_code\":{},\"signal\":{},\"elapsed_s\":{:.3},\"peak_charged_bytes\":{},\"peak_rss_bytes\":{},\"limit_hit\":{}}}",
            self.mechanism.as_str(),
            self.mechanism.enforced(),
            self.mechanism.limits(),
            self.limit_bytes,
            int(self.exit_code),
            int(self.signal),
            self.elapsed_s,
            num(self.peak_charged_bytes),
            num(self.peak_rss_bytes),
            self.limit_hit
                .map(|v| v.to_string())
                .unwrap_or_else(|| "null".into())
        )
    }
}

/// Live kernel accounting for the ceiling this process itself runs under.
#[derive(Clone, Copy, Debug)]
pub struct Charge {
    pub mechanism: Mechanism,
    pub current: u64,
    pub peak: Option<u64>,
    pub limit: u64,
}

/// Reads the ceiling Rend itself placed this process under (for example a
/// node relaunched by `--cap-mib`). Enclosing container limits are ignored.
pub fn self_charge() -> Option<Charge> {
    #[cfg(unix)]
    {
        unix::self_charge()
    }
    #[cfg(windows)]
    {
        None
    }
}

/// Makes a child process exit when its parent does, where the OS allows it
/// (Linux `PR_SET_PDEATHSIG`). Used for helpers the desktop app launches so
/// a crashed or killed app never leaves decode jobs or nodes behind.
pub fn die_with_parent(command: &mut std::process::Command) {
    #[cfg(target_os = "linux")]
    {
        use std::os::unix::process::CommandExt;
        // SAFETY: prctl is async-signal-safe.
        unsafe {
            command.pre_exec(|| {
                if libc::prctl(libc::PR_SET_PDEATHSIG, libc::SIGTERM) != 0 {
                    return Err(std::io::Error::last_os_error());
                }
                Ok(())
            });
        }
    }
    #[cfg(not(target_os = "linux"))]
    let _ = command;
}

/// The strongest mechanism this host can apply right now, without side effects.
pub fn available() -> Mechanism {
    #[cfg(unix)]
    {
        unix::available()
    }
    #[cfg(windows)]
    {
        Mechanism::WindowsJobCommit
    }
}

/// Runs `program args…` under a hard ceiling of `limit_bytes`. Refuses when
/// only measurement is possible unless `allow_unenforced` is set.
pub fn run_capped(
    program: &OsString,
    args: &[OsString],
    limit_bytes: u64,
    allow_unenforced: bool,
) -> Result<CeilingRun, String> {
    if limit_bytes < 4096 {
        return Err("memory ceiling must be at least one page".into());
    }
    #[cfg(unix)]
    {
        unix::run_capped(program, args, limit_bytes, allow_unenforced)
    }
    #[cfg(windows)]
    {
        let _ = allow_unenforced;
        let mut cmd = windows::quote_arg(&program.to_string_lossy());
        for arg in args {
            cmd.push(' ');
            cmd.push_str(&windows::quote_arg(&arg.to_string_lossy()));
        }
        let run = windows::run_capped(&cmd, limit_bytes)?;
        Ok(CeilingRun {
            mechanism: Mechanism::WindowsJobCommit,
            limit_bytes,
            exit_code: Some(run.exit_code as i32),
            signal: None,
            elapsed_s: run.elapsed_s,
            peak_charged_bytes: Some(run.peak_process_memory_used),
            peak_rss_bytes: None,
            limit_hit: None,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tiny_limits_are_rejected_before_launch() {
        assert!(run_capped(&"true".into(), &[], 1, true).is_err());
    }

    #[test]
    fn mechanisms_describe_what_they_limit() {
        assert!(!Mechanism::Unenforced.enforced());
        assert!(Mechanism::CgroupV1.limits().contains("page cache"));
        assert!(Mechanism::RlimitData.limits().contains("not page cache"));
    }

    #[cfg(unix)]
    #[test]
    fn unenforced_run_is_refused_without_opt_in() {
        if available() == Mechanism::Unenforced {
            let error = run_capped(&"true".into(), &[], 1 << 30, false)
                .err()
                .unwrap();
            assert!(error.contains("no kernel memory ceiling"));
        }
    }

    #[test]
    fn enclosing_container_limits_are_not_reported_as_rend_ceilings() {
        // Tests never run inside a cgroup Rend created, whatever the sandbox.
        assert!(self_charge().is_none());
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn linux_ceiling_runs_a_small_program_and_reports_peaks() {
        let run = run_capped(&"true".into(), &[], 256 << 20, false).unwrap();
        assert!(run.mechanism.enforced());
        assert!(run.success(), "{}", run.summary());
        assert!(run.peak_rss_bytes.unwrap_or(0) > 0);
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn linux_ceiling_stops_an_allocation_above_the_limit() {
        // Touches 64 MiB under a 16 MiB ceiling: must not complete normally.
        let script = "b = bytearray(64 * 1024 * 1024)\nfor i in range(0, len(b), 4096): b[i] = 1";
        let python = ["python3", "/usr/bin/python3", "/usr/local/bin/python3"]
            .into_iter()
            .find(|p| {
                std::process::Command::new(p)
                    .arg("-c")
                    .arg("0")
                    .status()
                    .is_ok()
            });
        let Some(python) = python else { return };
        let run = run_capped(
            &python.into(),
            &["-c".into(), script.into()],
            16 << 20,
            false,
        )
        .unwrap();
        assert!(!run.success(), "{}", run.summary());
    }
}
