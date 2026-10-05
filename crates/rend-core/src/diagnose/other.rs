//! Non-Windows fallback for the read-only scan: the report stays honest
//! (`supported: false`) and carries the basics the platform does expose.

use super::Report;

pub fn collect() -> Report {
    let mut report = Report::blank(super::platform_name(), false);
    report.os.name = os_name();
    report.os.arch = std::env::consts::ARCH.into();
    report.cpu.logical = std::thread::available_parallelism()
        .map(|n| n.get() as u32)
        .unwrap_or(0);
    fill_memory(&mut report);
    report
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

#[cfg(target_os = "macos")]
fn os_name() -> String {
    "macOS".into()
}

#[cfg(not(any(target_os = "linux", target_os = "macos")))]
fn os_name() -> String {
    std::env::consts::OS.into()
}

#[cfg(target_os = "linux")]
fn fill_memory(report: &mut Report) {
    let Ok(text) = std::fs::read_to_string("/proc/meminfo") else {
        return;
    };
    let kib = |key: &str| -> Option<u64> {
        text.lines()
            .find_map(|line| line.strip_prefix(key))?
            .trim()
            .trim_end_matches("kB")
            .trim()
            .parse::<u64>()
            .ok()
            .map(|v| v * 1024)
    };
    report.memory.total_bytes = kib("MemTotal:");
    report.memory.available_bytes = kib("MemAvailable:");
}

#[cfg(target_os = "macos")]
fn fill_memory(report: &mut Report) {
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
    if rc == 0 {
        report.memory.total_bytes = Some(value);
    }
}

#[cfg(not(any(target_os = "linux", target_os = "macos")))]
fn fill_memory(_report: &mut Report) {}
