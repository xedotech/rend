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

    pub fn ram_text(&self) -> String {
        match self.ram_bytes {
            Some(bytes) => format!(
                "{:.0} GB ({:.1} GiB usable)",
                (bytes as f64 / 1e9).round(),
                bytes as f64 / 1_073_741_824.0
            ),
            None => "Unknown".into(),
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

/// "Just now", "12 min ago", "3 h ago", "Yesterday", "4 days ago".
pub fn ago(when: u64, now: u64) -> String {
    let seconds = now.saturating_sub(when);
    match seconds {
        0..=59 => "Just now".into(),
        60..=3_599 => format!("{} min ago", seconds / 60),
        3_600..=86_399 => format!("{} h ago", seconds / 3_600),
        86_400..=172_799 => "Yesterday".into(),
        _ => format!("{} days ago", seconds / 86_400),
    }
}

pub fn documents_dir() -> Option<PathBuf> {
    std::env::var_os("USERPROFILE")
        .or_else(|| std::env::var_os("HOME"))
        .map(|home| PathBuf::from(home).join("Documents"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn relative_times_read_plainly() {
        assert_eq!(ago(100, 100), "Just now");
        assert_eq!(ago(0, 125), "2 min ago");
        assert_eq!(ago(0, 7_300), "2 h ago");
        assert_eq!(ago(0, 90_000), "Yesterday");
        assert_eq!(ago(0, 400_000), "4 days ago");
    }

    #[test]
    fn this_machine_reports_cores() {
        let machine = Machine::detect();
        assert!(machine.cores >= 1);
        assert!(!machine.os.is_empty());
    }
}
