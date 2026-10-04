//! Facts about this computer, and helpers for starting Rend's own tools.

use std::path::PathBuf;
use std::process::Command;
use std::time::{SystemTime, UNIX_EPOCH};

pub struct Machine {
    pub os: String,
    pub ram_bytes: Option<u64>,
    pub cores: usize,
    /// True where Rend can have the operating system enforce a memory limit.
    pub enforces_limits: bool,
}

impl Machine {
    pub fn detect() -> Self {
        Self {
            os: os_name(),
            ram_bytes: total_ram(),
            cores: std::thread::available_parallelism()
                .map(|n| n.get())
                .unwrap_or(1),
            enforces_limits: cfg!(windows),
        }
    }

    pub fn summary(&self) -> String {
        let ram = self
            .ram_bytes
            .map(|b| format!(" · {:.0} GB", (b as f64 / 1e9).round()))
            .unwrap_or_default();
        format!("{}{ram} · {} cores", self.os, self.cores)
    }
}

#[cfg(windows)]
fn os_name() -> String {
    #[repr(C)]
    struct OsVersionInfo {
        size: u32,
        major: u32,
        minor: u32,
        build: u32,
        platform: u32,
        service_pack: [u16; 128],
    }
    #[link(name = "ntdll")]
    extern "system" {
        fn RtlGetVersion(info: *mut OsVersionInfo) -> i32;
    }
    let mut info = OsVersionInfo {
        size: std::mem::size_of::<OsVersionInfo>() as u32,
        major: 0,
        minor: 0,
        build: 0,
        platform: 0,
        service_pack: [0; 128],
    };
    // SAFETY: `info` is a correctly sized, writable OSVERSIONINFOW.
    if unsafe { RtlGetVersion(&mut info) } != 0 {
        return "Windows".into();
    }
    match (info.major, info.build) {
        (10, build) if build >= 22_000 => "Windows 11".into(),
        (10, _) => "Windows 10".into(),
        (major, _) => format!("Windows {major}.{}", info.minor),
    }
}

#[cfg(target_os = "linux")]
fn os_name() -> String {
    std::fs::read_to_string("/etc/os-release")
        .ok()
        .and_then(|text| {
            text.lines()
                .find_map(|line| line.strip_prefix("PRETTY_NAME="))
                .map(|name| name.trim_matches('"').to_owned())
        })
        .unwrap_or_else(|| "Linux".into())
}

#[cfg(not(any(windows, target_os = "linux")))]
fn os_name() -> String {
    if cfg!(target_os = "macos") {
        "macOS".into()
    } else {
        std::env::consts::OS.into()
    }
}

#[cfg(windows)]
fn total_ram() -> Option<u64> {
    #[repr(C)]
    struct MemoryStatus {
        length: u32,
        load: u32,
        total_phys: u64,
        avail_phys: u64,
        total_page: u64,
        avail_page: u64,
        total_virtual: u64,
        avail_virtual: u64,
        avail_extended: u64,
    }
    #[link(name = "kernel32")]
    extern "system" {
        fn GlobalMemoryStatusEx(buffer: *mut MemoryStatus) -> i32;
    }
    let mut status = MemoryStatus {
        length: std::mem::size_of::<MemoryStatus>() as u32,
        load: 0,
        total_phys: 0,
        avail_phys: 0,
        total_page: 0,
        avail_page: 0,
        total_virtual: 0,
        avail_virtual: 0,
        avail_extended: 0,
    };
    // SAFETY: `status` is a correctly sized, writable MEMORYSTATUSEX.
    (unsafe { GlobalMemoryStatusEx(&mut status) } != 0).then_some(status.total_phys)
}

#[cfg(target_os = "linux")]
fn total_ram() -> Option<u64> {
    let text = std::fs::read_to_string("/proc/meminfo").ok()?;
    let kib: u64 = text
        .lines()
        .find_map(|line| line.strip_prefix("MemTotal:"))?
        .trim()
        .trim_end_matches("kB")
        .trim()
        .parse()
        .ok()?;
    Some(kib * 1024)
}

#[cfg(target_os = "macos")]
fn total_ram() -> Option<u64> {
    use std::os::raw::{c_char, c_int, c_void};
    extern "C" {
        fn sysctlbyname(
            name: *const c_char,
            old: *mut c_void,
            old_len: *mut usize,
            new: *mut c_void,
            new_len: usize,
        ) -> c_int;
    }
    let mut value: u64 = 0;
    let mut len = std::mem::size_of::<u64>();
    // SAFETY: the name is NUL-terminated and `value` holds `len` bytes.
    let rc = unsafe {
        sysctlbyname(
            c"hw.memsize".as_ptr(),
            (&mut value as *mut u64).cast(),
            &mut len,
            std::ptr::null_mut(),
            0,
        )
    };
    (rc == 0).then_some(value)
}

#[cfg(not(any(windows, target_os = "linux", target_os = "macos")))]
fn total_ram() -> Option<u64> {
    None
}

/// Rend's command-line tool next to this app: `rend-cli.exe` in a Windows
/// package, `rend-cli` inside the macOS bundle, `rend` on Linux and in
/// development builds. Never returns the running app itself, which matters on
/// case-insensitive file systems where `rend.exe` would match `Rend.exe`.
pub fn cli_path() -> Option<PathBuf> {
    let me = std::env::current_exe().ok()?;
    let dir = me.parent()?.to_path_buf();
    let names: &[&str] = if cfg!(windows) {
        &["rend-cli.exe", "rend.exe"]
    } else if cfg!(target_os = "macos") {
        &["rend-cli"]
    } else {
        &["rend", "rend-cli"]
    };
    let me = me.canonicalize().unwrap_or(me);
    names
        .iter()
        .map(|name| dir.join(name))
        .filter(|path| path.is_file())
        .find(|path| path.canonicalize().map_or(true, |p| p != me))
}

/// Keeps console tools from flashing a terminal window over the app on Windows.
pub fn hide_console(command: &mut Command) {
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        command.creation_flags(CREATE_NO_WINDOW);
    }
    #[cfg(not(windows))]
    let _ = command;
}

pub fn now() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

pub fn documents_dir() -> Option<PathBuf> {
    std::env::var_os("USERPROFILE")
        .or_else(|| std::env::var_os("HOME"))
        .map(|home| PathBuf::from(home).join("Documents"))
}

// ---------- watching a child process's memory (Windows) ----------
//
// Same guarded, std-only FFI style as rend-core's diagnose/windows.rs: any
// failure returns None and the caller simply reports a little less.

#[cfg(windows)]
mod child_mem {
    #![allow(non_snake_case, non_camel_case_types, clippy::upper_case_acronyms)]

    use std::sync::atomic::{AtomicU64, Ordering};

    type BOOL = i32;
    type DWORD = u32;
    type HANDLE = *mut core::ffi::c_void;

    const PROCESS_QUERY_LIMITED_INFORMATION: DWORD = 0x1000;
    /// Lets the handle notice the process exiting, not just read its counters.
    const SYNCHRONIZE: DWORD = 0x0010_0000;
    const WAIT_TIMEOUT: DWORD = 0x102;

    #[repr(C)]
    #[derive(Default)]
    struct ProcessMemoryCounters {
        cb: DWORD,
        page_faults: DWORD,
        peak_working: usize,
        working: usize,
        quota_peak_paged: usize,
        quota_paged: usize,
        quota_peak_nonpaged: usize,
        quota_nonpaged: usize,
        pagefile: usize,
        peak_pagefile: usize,
    }

    #[link(name = "kernel32")]
    extern "system" {
        fn OpenProcess(access: DWORD, inherit: BOOL, pid: DWORD) -> HANDLE;
        fn K32GetProcessMemoryInfo(
            process: HANDLE,
            counters: *mut ProcessMemoryCounters,
            size: DWORD,
        ) -> BOOL;
        fn WaitForSingleObject(handle: HANDLE, ms: DWORD) -> DWORD;
        fn CloseHandle(handle: HANDLE) -> BOOL;
    }

    /// Closes a real handle on drop; invalid handles pass through unharmed.
    struct HandleGuard(HANDLE);
    impl Drop for HandleGuard {
        fn drop(&mut self) {
            if !self.0.is_null() && self.0 != (-1isize) as HANDLE {
                // SAFETY: the handle came from OpenProcess and is closed once.
                unsafe { CloseHandle(self.0) };
            }
        }
    }

    fn open(pid: u32, access: DWORD) -> Option<HandleGuard> {
        // SAFETY: asks only for the given rights on the process id.
        let handle = unsafe { OpenProcess(access, 0, pid) };
        if handle.is_null() || handle == (-1isize) as HANDLE {
            None
        } else {
            Some(HandleGuard(handle))
        }
    }

    /// One read of the process memory counters: (current committed bytes,
    /// kernel-tracked peak committed bytes). Commit — not working set — is
    /// the quantity the Job Object's PeakProcessMemoryUsed counts, so the
    /// fallback and the job report the same metric.
    fn memory_snapshot(process: HANDLE) -> Option<(u64, u64)> {
        let mut counters = ProcessMemoryCounters {
            cb: std::mem::size_of::<ProcessMemoryCounters>() as DWORD,
            ..Default::default()
        };
        // SAFETY: `counters` is a correctly sized, writable
        // PROCESS_MEMORY_COUNTERS and `process` is a live query handle.
        let ok = unsafe { K32GetProcessMemoryInfo(process, &mut counters, counters.cb) };
        (ok != 0).then_some((counters.pagefile as u64, counters.peak_pagefile as u64))
    }

    /// (current committed, kernel-tracked peak committed) of `pid` in
    /// bytes, or None when the process cannot be opened — usually because it
    /// already exited and no handle to it remains.
    pub fn process_memory_snapshot(pid: u32) -> Option<(u64, u64)> {
        let guard = open(pid, PROCESS_QUERY_LIMITED_INFORMATION)?;
        memory_snapshot(guard.0)
    }

    /// Samples the child's committed memory about every 100 ms until it
    /// exits, keeping the highest figure seen in `peak`. The handle asks
    /// for SYNCHRONIZE so the wait below doubles as the poll cadence and
    /// the exit check, and the sample taken as the process signals already
    /// carries the kernel's final peak — the periodic reads of the live
    /// value are the backup in case that last read fails.
    pub fn watch_peak_memory(pid: u32, peak: &AtomicU64) {
        let Some(guard) = open(pid, PROCESS_QUERY_LIMITED_INFORMATION | SYNCHRONIZE) else {
            return;
        };
        loop {
            // SAFETY: waits up to 100 ms on our own process handle, which
            // holds the SYNCHRONIZE right the wait requires.
            let wait = unsafe { WaitForSingleObject(guard.0, 100) };
            if let Some((working, kernel_peak)) = memory_snapshot(guard.0) {
                peak.fetch_max(working.max(kernel_peak), Ordering::Relaxed);
            }
            if wait != WAIT_TIMEOUT {
                // Signaled means the child exited; anything else is a
                // failure — either way the watch is over.
                break;
            }
        }
    }
}

#[cfg(windows)]
pub use child_mem::{process_memory_snapshot, watch_peak_memory};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn this_machine_reports_cores() {
        let machine = Machine::detect();
        assert!(machine.cores >= 1);
        assert!(!machine.os.is_empty());
    }

    #[cfg(windows)]
    #[test]
    fn this_process_reports_a_peak() {
        let (working, peak) = process_memory_snapshot(std::process::id()).unwrap();
        assert!(working > 0 && peak >= working);
    }

    #[cfg(windows)]
    #[test]
    fn a_finished_child_still_reports_its_peak() {
        use std::sync::atomic::{AtomicU64, Ordering};
        // `cmd /c exit` ends at once; the Child handle keeps the process
        // object openable so the watch still reads the final kernel peak.
        let mut child = std::process::Command::new("cmd")
            .args(["/c", "exit 0"])
            .spawn()
            .unwrap();
        let pid = child.id();
        let _ = child.wait();
        let peak = AtomicU64::new(0);
        watch_peak_memory(pid, &peak);
        assert!(peak.load(Ordering::Relaxed) > 0);
    }
}
