//! Host and process memory facts from the operating system, for honest
//! physical reporting next to `BudgetTracker` reservations.

/// Physical memory installed in this host, in bytes.
pub fn host_total_bytes() -> Option<u64> {
    #[cfg(target_os = "linux")]
    {
        meminfo_kib("MemTotal:").map(|k| k * 1024)
    }
    #[cfg(target_os = "macos")]
    {
        let mut value: u64 = 0;
        let mut len = std::mem::size_of::<u64>();
        let name = c"hw.memsize";
        // SAFETY: sysctlbyname writes at most `len` bytes into `value`.
        let r = unsafe {
            libc::sysctlbyname(
                name.as_ptr(),
                (&mut value as *mut u64).cast(),
                &mut len,
                std::ptr::null_mut(),
                0,
            )
        };
        (r == 0).then_some(value)
    }
    #[cfg(windows)]
    {
        win::memory_status().map(|s| s.ullTotalPhys)
    }
    #[cfg(not(any(target_os = "linux", target_os = "macos", windows)))]
    {
        None
    }
}

/// Memory the OS reports as available for new work without swapping.
pub fn host_available_bytes() -> Option<u64> {
    #[cfg(target_os = "linux")]
    {
        meminfo_kib("MemAvailable:").map(|k| k * 1024)
    }
    #[cfg(windows)]
    {
        win::memory_status().map(|s| s.ullAvailPhys)
    }
    #[cfg(not(any(target_os = "linux", windows)))]
    {
        None
    }
}

/// (current, peak) resident set of this process, in bytes. Current may be
/// None where the OS offers only a lifetime peak through portable APIs.
pub fn self_rss() -> (Option<u64>, Option<u64>) {
    #[cfg(target_os = "linux")]
    {
        let status = std::fs::read_to_string("/proc/self/status").unwrap_or_default();
        let field = |key: &str| {
            status.lines().find_map(|line| {
                let rest = line.strip_prefix(key)?;
                rest.trim()
                    .trim_end_matches("kB")
                    .trim()
                    .parse::<u64>()
                    .ok()
            })
        };
        (
            field("VmRSS:").map(|k| k * 1024),
            field("VmHWM:").map(|k| k * 1024),
        )
    }
    #[cfg(target_os = "macos")]
    {
        // SAFETY: zeroed rusage is a valid out-parameter.
        let mut usage: libc::rusage = unsafe { std::mem::zeroed() };
        let r = unsafe { libc::getrusage(libc::RUSAGE_SELF, &mut usage) };
        (None, (r == 0).then_some(usage.ru_maxrss.max(0) as u64))
    }
    #[cfg(windows)]
    {
        match win::process_memory() {
            Some(c) => (
                Some(c.WorkingSetSize as u64),
                Some(c.PeakWorkingSetSize as u64),
            ),
            None => (None, None),
        }
    }
    #[cfg(not(any(target_os = "linux", target_os = "macos", windows)))]
    {
        (None, None)
    }
}

#[cfg(target_os = "linux")]
fn meminfo_kib(key: &str) -> Option<u64> {
    std::fs::read_to_string("/proc/meminfo")
        .ok()?
        .lines()
        .find_map(|line| {
            let rest = line.strip_prefix(key)?;
            rest.trim().trim_end_matches("kB").trim().parse().ok()
        })
}

/// Scale tier from installed memory. Rend is not limited to 8–16 GiB PCs;
/// the tier only picks conservative defaults and labels.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Tier {
    /// Laptops and small desktops, under 24 GiB.
    Edge,
    /// Workstations, 24–192 GiB.
    Workstation,
    /// Servers and rack nodes, above 192 GiB.
    Server,
}

impl Tier {
    pub fn from_bytes(total: u64) -> Self {
        const GIB: u64 = 1 << 30;
        if total < 24 * GIB {
            Self::Edge
        } else if total <= 192 * GIB {
            Self::Workstation
        } else {
            Self::Server
        }
    }
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Edge => "edge",
            Self::Workstation => "workstation",
            Self::Server => "server",
        }
    }
    /// Default node ceiling: a fraction of installed RAM that leaves the
    /// OS and other work room. Operators override it explicitly.
    pub fn default_ceiling(self, total: u64) -> u64 {
        match self {
            Self::Edge => total / 4,
            Self::Workstation => total / 2,
            Self::Server => total / 4 * 3,
        }
    }
}

#[cfg(windows)]
#[allow(non_snake_case, clippy::upper_case_acronyms)]
mod win {
    #[repr(C)]
    pub struct MEMORYSTATUSEX {
        pub dwLength: u32,
        pub dwMemoryLoad: u32,
        pub ullTotalPhys: u64,
        pub ullAvailPhys: u64,
        pub ullTotalPageFile: u64,
        pub ullAvailPageFile: u64,
        pub ullTotalVirtual: u64,
        pub ullAvailVirtual: u64,
        pub ullAvailExtendedVirtual: u64,
    }
    #[repr(C)]
    pub struct PROCESS_MEMORY_COUNTERS {
        pub cb: u32,
        pub PageFaultCount: u32,
        pub PeakWorkingSetSize: usize,
        pub WorkingSetSize: usize,
        pub QuotaPeakPagedPoolUsage: usize,
        pub QuotaPagedPoolUsage: usize,
        pub QuotaPeakNonPagedPoolUsage: usize,
        pub QuotaNonPagedPoolUsage: usize,
        pub PagefileUsage: usize,
        pub PeakPagefileUsage: usize,
    }
    #[link(name = "kernel32")]
    extern "system" {
        fn GlobalMemoryStatusEx(buffer: *mut MEMORYSTATUSEX) -> i32;
        fn GetCurrentProcess() -> *mut core::ffi::c_void;
        fn K32GetProcessMemoryInfo(
            process: *mut core::ffi::c_void,
            counters: *mut PROCESS_MEMORY_COUNTERS,
            cb: u32,
        ) -> i32;
    }
    pub fn memory_status() -> Option<MEMORYSTATUSEX> {
        // SAFETY: the struct is plain data; dwLength is set as the API requires.
        unsafe {
            let mut s: MEMORYSTATUSEX = std::mem::zeroed();
            s.dwLength = std::mem::size_of::<MEMORYSTATUSEX>() as u32;
            (GlobalMemoryStatusEx(&mut s) != 0).then_some(s)
        }
    }
    pub fn process_memory() -> Option<PROCESS_MEMORY_COUNTERS> {
        // SAFETY: counters is plain data sized by cb.
        unsafe {
            let mut c: PROCESS_MEMORY_COUNTERS = std::mem::zeroed();
            c.cb = std::mem::size_of::<PROCESS_MEMORY_COUNTERS>() as u32;
            (K32GetProcessMemoryInfo(GetCurrentProcess(), &mut c, c.cb) != 0).then_some(c)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tiers_cover_laptops_to_servers() {
        const GIB: u64 = 1 << 30;
        assert_eq!(Tier::from_bytes(8 * GIB), Tier::Edge);
        assert_eq!(Tier::from_bytes(64 * GIB), Tier::Workstation);
        assert_eq!(Tier::from_bytes(1024 * GIB), Tier::Server);
        assert!(Tier::Server.default_ceiling(1024 * GIB) > 512 * GIB);
    }

    #[cfg(any(target_os = "linux", target_os = "macos", windows))]
    #[test]
    fn host_and_process_memory_are_reported() {
        assert!(host_total_bytes().unwrap() > 0);
        assert!(self_rss().1.unwrap() > 0);
    }
}
