#[cfg(target_os = "linux")]
use std::fs::File;
use std::io;
use std::path::Path;
use std::time::Instant;

/// What one `advise` call did.
///
/// `bytes` is what the call covered: on Linux the kernel is handed a hint for
/// the whole file, so this is the file's size and `read_through` is false —
/// the hint itself reads nothing and returns almost immediately. On Windows
/// there is no equivalent hint, so the file is read end to end through a
/// user-mode buffer; `read_through` is then true and `bytes`/`seconds` are a
/// real measured pull into the OS file cache. Callers phrase their reports
/// from `read_through` so a hint is never described as a measured read.
#[derive(Clone, Copy, Debug, Default)]
pub struct Advice {
    pub bytes: u64,
    pub seconds: f64,
    pub read_through: bool,
}

/// What a directory warm-up did.
#[derive(Clone, Copy, Debug, Default)]
pub struct DirAdvice {
    pub files: usize,
    pub bytes: u64,
    pub seconds: f64,
}

/// `advise_dir` stops past this many covered bytes. On Windows every advised
/// byte is a real read through the process, so an uncapped walk could hold the
/// disk for minutes; 2 GiB is far more than a project folder needs warmed.
const DIR_MAX_BYTES: u64 = 2 * 1024 * 1024 * 1024;

/// Advisory cache warming. It cannot accelerate CPU-bound phases.
#[cfg(target_os = "linux")]
pub fn advise(path: &Path) -> io::Result<Advice> {
    use std::os::fd::AsRawFd;
    use std::os::raw::c_int;
    extern "C" {
        fn posix_fadvise(fd: c_int, offset: i64, len: i64, advice: c_int) -> c_int;
    }
    let started = Instant::now();
    let file = File::open(path)?;
    let meta = file.metadata()?;
    if !meta.is_file() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "expected regular file",
        ));
    }
    for advice in [2, 3] {
        // Linux POSIX_FADV_SEQUENTIAL, POSIX_FADV_WILLNEED
        let code = unsafe { posix_fadvise(file.as_raw_fd(), 0, 0, advice) };
        if code != 0 {
            return Err(io::Error::from_raw_os_error(code));
        }
    }
    Ok(Advice {
        bytes: meta.len(),
        seconds: started.elapsed().as_secs_f64(),
        read_through: false,
    })
}

/// Windows has no `posix_fadvise`; the best-effort user-mode equivalent is to
/// open the file with the sequential-scan hint and read it through, which
/// pulls its pages into the OS file cache for the next reader.
#[cfg(windows)]
pub fn advise(path: &Path) -> io::Result<Advice> {
    let (bytes, seconds) = windows::read_ahead(path)?;
    Ok(Advice {
        bytes,
        seconds,
        read_through: true,
    })
}

#[cfg(not(any(target_os = "linux", windows)))]
pub fn advise(_path: &Path) -> io::Result<Advice> {
    Err(io::Error::new(
        io::ErrorKind::Unsupported,
        "advisory prefetch is not implemented on this platform",
    ))
}

/// Warms up to `max_files` files in `dir`, stopping early once
/// `DIR_MAX_BYTES` have been covered so a huge tree cannot run away.
pub fn advise_dir(dir: &Path, max_files: usize) -> io::Result<DirAdvice> {
    let started = Instant::now();
    let mut done = DirAdvice::default();
    for entry in std::fs::read_dir(dir)? {
        if done.files >= max_files || done.bytes >= DIR_MAX_BYTES {
            break;
        }
        let entry = entry?;
        if entry.file_type()?.is_file() {
            // `advise` reads a file end to end, so a file bigger than the
            // remaining budget is skipped whole — the cap stays a cap.
            let fits = entry
                .metadata()
                .map(|m| done.bytes + m.len() <= DIR_MAX_BYTES)
                .unwrap_or(false);
            // A file that cannot be opened (locked, denied) is skipped, not
            // fatal: the counts report only what was really warmed.
            if fits {
                if let Ok(one) = advise(&entry.path()) {
                    done.bytes += one.bytes;
                    done.files += 1;
                }
            }
        }
    }
    done.seconds = started.elapsed().as_secs_f64();
    Ok(done)
}

/// Windows: asks the scheduler for a bigger CPU share for `child`
/// (ABOVE_NORMAL_PRIORITY_CLASS), one step above normal. The honest effect is
/// a scheduling advantage only while the machine is CPU-saturated, and it
/// ends when the process exits — the child gets no extra memory and no
/// reserved core.
#[cfg(windows)]
pub fn raise_priority(child: &std::process::Child) -> io::Result<()> {
    use std::os::windows::io::AsRawHandle;
    #[allow(clippy::upper_case_acronyms)]
    type HANDLE = *mut core::ffi::c_void;
    const ABOVE_NORMAL_PRIORITY_CLASS: u32 = 0x8000;
    #[link(name = "kernel32")]
    extern "system" {
        fn SetPriorityClass(process: HANDLE, class: u32) -> i32;
    }
    // SAFETY: a std Child's raw handle is the real process handle with full
    // access (this process spawned it) and stays alive as long as `child`
    // does. The class only reweights scheduling between competing threads.
    let ok =
        unsafe { SetPriorityClass(child.as_raw_handle() as HANDLE, ABOVE_NORMAL_PRIORITY_CLASS) };
    if ok == 0 {
        Err(io::Error::last_os_error())
    } else {
        Ok(())
    }
}

/// The Windows read-ahead: `CreateFileW` with `FILE_FLAG_SEQUENTIAL_SCAN`
/// tells the cache manager to read the file in large sequential runs, then a
/// plain `ReadFile` loop walks it end to end through one reusable 1 MiB
/// buffer. Same guarded, std-only FFI style as `diagnose/windows.rs`: any
/// failure returns the OS error and nothing is left open.
#[cfg(windows)]
mod windows {
    #![allow(non_snake_case, non_camel_case_types, clippy::upper_case_acronyms)]

    use std::io;
    use std::os::windows::ffi::OsStrExt;
    use std::path::Path;
    use std::ptr;
    use std::time::Instant;

    type BOOL = i32;
    type DWORD = u32;
    type HANDLE = *mut core::ffi::c_void;
    type WCHAR = u16;

    const GENERIC_READ: DWORD = 0x8000_0000;
    const FILE_SHARE_READ: DWORD = 0x1;
    const FILE_SHARE_WRITE: DWORD = 0x2;
    const OPEN_EXISTING: DWORD = 3;
    const FILE_FLAG_SEQUENTIAL_SCAN: DWORD = 0x0800_0000;
    const FILE_ATTRIBUTE_NORMAL: DWORD = 0x80;
    const CHUNK: usize = 1024 * 1024;

    #[link(name = "kernel32")]
    extern "system" {
        fn CreateFileW(
            name: *const WCHAR,
            access: DWORD,
            share: DWORD,
            attrs: *const u8,
            disposition: DWORD,
            flags: DWORD,
            template: HANDLE,
        ) -> HANDLE;
        fn ReadFile(
            handle: HANDLE,
            buffer: *mut u8,
            len: DWORD,
            read: *mut DWORD,
            overlapped: *mut u8,
        ) -> BOOL;
        fn CloseHandle(handle: HANDLE) -> BOOL;
    }

    /// Closes a real handle on drop; invalid handles pass through unharmed.
    struct HandleGuard(HANDLE);
    impl Drop for HandleGuard {
        fn drop(&mut self) {
            if !self.0.is_null() && self.0 != (-1isize) as HANDLE {
                // SAFETY: the handle was opened by this module and is closed once.
                unsafe { CloseHandle(self.0) };
            }
        }
    }

    /// Reads `path` end to end, returning (bytes read, wall seconds). The
    /// caller reports both, so a slow or partial pull can never be dressed up
    /// as a faster one.
    pub fn read_ahead(path: &Path) -> io::Result<(u64, f64)> {
        if !path.metadata()?.is_file() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "expected regular file",
            ));
        }
        let wide: Vec<WCHAR> = path
            .as_os_str()
            .encode_wide()
            .chain(std::iter::once(0))
            .collect();
        // SAFETY: `wide` is NUL-terminated UTF-16; share flags let the app
        // that launches next open the same file, and the synchronous handle
        // is guarded and closed once. No OVERLAPPED flag: reads below are
        // plain sequential calls, which is what the cache hint pairs with.
        let handle = unsafe {
            CreateFileW(
                wide.as_ptr(),
                GENERIC_READ,
                FILE_SHARE_READ | FILE_SHARE_WRITE,
                ptr::null(),
                OPEN_EXISTING,
                FILE_FLAG_SEQUENTIAL_SCAN | FILE_ATTRIBUTE_NORMAL,
                ptr::null_mut(),
            )
        };
        if handle.is_null() || handle == (-1isize) as HANDLE {
            return Err(io::Error::last_os_error());
        }
        let handle = HandleGuard(handle);
        let mut buffer = vec![0u8; CHUNK];
        let started = Instant::now();
        let mut total = 0u64;
        loop {
            let mut got: DWORD = 0;
            // SAFETY: `buffer` is CHUNK writable bytes, `got` is a writable
            // DWORD, and `handle` is a live synchronous file handle this
            // function owns until the guard drops.
            let ok = unsafe {
                ReadFile(
                    handle.0,
                    buffer.as_mut_ptr(),
                    buffer.len() as DWORD,
                    &mut got,
                    ptr::null_mut(),
                )
            };
            if ok == 0 {
                return Err(io::Error::last_os_error());
            }
            if got == 0 {
                break;
            }
            total += u64::from(got);
        }
        Ok((total, started.elapsed().as_secs_f64()))
    }
}

/// Windows Silent Boost: the OS-level assist that is real and reversible —
/// switching the active power plan. `start` saves the current scheme GUID
/// to a state file and activates High performance; `stop` restores the saved
/// scheme. The mechanism is `PowerSetActiveScheme`, the same call Control
/// Panel makes — no driver, no registry surgery, no persistence beyond the
/// one state file the user can delete. `bench` measures a fixed CPU probe
/// OFF vs ON and reports the ratio, whatever it is. The FFI lives in
/// `diagnose::windows` so one declaration serves read and write paths.
#[cfg(windows)]
use crate::diagnose::windows::{active_scheme_guid, scheme_label, set_scheme_guid, Guid};

#[cfg(windows)]
const SCHEME_HIGH_PERFORMANCE: Guid = Guid::new(
    0x8c5e7fda,
    0xe8bf,
    0x4a96,
    [0x9a, 0x85, 0xa6, 0xe2, 0x3a, 0x8c, 0x63, 0x5c],
);

/// What the power-plan assist reports back.
#[cfg(windows)]
pub struct BoostInfo {
    /// True when a boost state file exists — meaning *we* switched the plan
    /// and `stop` has a scheme to restore, not just "High performance is on".
    pub boost_active: bool,
    /// Label of the scheme active right now.
    pub scheme: &'static str,
}

#[cfg(windows)]
pub fn boost_status(state: &Path) -> BoostInfo {
    BoostInfo {
        boost_active: state.is_file(),
        scheme: active_scheme_guid()
            .map(|g| scheme_label(&g))
            .unwrap_or("unknown"),
    }
}

/// Records the restore point, then switches to High performance. The file
/// is written *before* the switch so a failed write can never leave the
/// plan changed with no marker; a failed switch removes the marker again.
/// Errors loudly when the scheme does not exist on this Windows install.
#[cfg(windows)]
pub fn boost_begin(state: &Path) -> Result<String, String> {
    let current = active_scheme_guid().ok_or("Windows refused to name the active power plan")?;
    if state.is_file() {
        return Err("Silent Boost is already on — run `stop` first if it looks wrong".into());
    }
    if let Some(dir) = state.parent() {
        std::fs::create_dir_all(dir)
            .map_err(|e| format!("could not create the state folder: {e}"))?;
    }
    std::fs::write(state, current.render())
        .map_err(|e| format!("could not save the restore point: {e}"))?;
    if let Err(code) = set_scheme_guid(&SCHEME_HIGH_PERFORMANCE) {
        let _ = std::fs::remove_file(state);
        return Err(format!("Windows could not switch to High performance (error {code}); no such plan may exist on this install"));
    }
    Ok(format!(
        "on: power plan {} → high_performance (restore point saved)",
        scheme_label(&current)
    ))
}

/// Restores the scheme saved by `boost_begin`. Missing state with a
/// non-default plan is reported, not silently "fixed".
#[cfg(windows)]
pub fn boost_end(state: &Path) -> Result<String, String> {
    let saved = std::fs::read_to_string(state).map_err(|_| {
        "no restore point saved — Silent Boost was not switched on by Rend".to_string()
    })?;
    let guid = Guid::parse(&saved).ok_or_else(|| "saved power plan is unreadable".to_string())?;
    set_scheme_guid(&guid)
        .map_err(|code| format!("Windows refused to restore the plan (error {code})"))?;
    let _ = std::fs::remove_file(state);
    Ok(format!(
        "off: power plan restored to {}",
        scheme_label(&guid)
    ))
}

/// A fixed CPU-bound probe — wall seconds for `iters` rounds of dependent
/// floating-point work. Single-threaded on purpose: power plans move a
/// laptop's clock ceiling, which shows up per-core, not across threads.
#[cfg(windows)]
pub fn cpu_probe_seconds(iters: u32) -> f64 {
    let mut acc = 0.5_f64;
    let start = Instant::now();
    for i in 0..iters {
        acc = (acc * 1.0000001 + (i as f64).sqrt() * 1e-9).sin().abs() + 0.25;
    }
    std::hint::black_box(acc);
    start.elapsed().as_secs_f64()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_file(bytes: usize) -> std::path::PathBuf {
        let file =
            std::env::temp_dir().join(format!("rend-genperf-{}-{}.bin", std::process::id(), bytes));
        std::fs::write(&file, vec![7u8; bytes]).unwrap();
        file
    }

    #[cfg(any(target_os = "linux", windows))]
    #[test]
    fn advise_reports_the_whole_file() {
        let file = temp_file(3 * 1024 * 1024 + 17);
        let done = advise(&file).unwrap();
        assert_eq!(done.bytes, (3 * 1024 * 1024 + 17) as u64);
        assert!(done.seconds >= 0.0);
        // Windows read-through must be honest about having moved the bytes.
        #[cfg(windows)]
        assert!(done.read_through);
        #[cfg(target_os = "linux")]
        assert!(!done.read_through);
        std::fs::remove_file(file).unwrap();
    }

    #[cfg(any(target_os = "linux", windows))]
    #[test]
    fn advise_rejects_directories_and_missing_files() {
        let dir = std::env::temp_dir();
        let error = advise(&dir).unwrap_err();
        assert_eq!(error.kind(), io::ErrorKind::InvalidInput);
        let missing = dir.join(format!("rend-no-such-{}", std::process::id()));
        assert!(advise(&missing).is_err());
    }

    #[cfg(any(target_os = "linux", windows))]
    #[test]
    fn advise_dir_counts_files_and_respects_the_cap() {
        let dir = std::env::temp_dir().join(format!("rend-genperf-dir-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        for i in 0..4 {
            std::fs::write(dir.join(format!("f{i}.bin")), vec![1u8; 1024]).unwrap();
        }
        let all = advise_dir(&dir, 512).unwrap();
        assert_eq!(all.files, 4);
        assert_eq!(all.bytes, 4096);
        let two = advise_dir(&dir, 2).unwrap();
        assert_eq!(two.files, 2);
        assert_eq!(two.bytes, 2048);
        std::fs::remove_dir_all(dir).unwrap();
    }

    /// whoami.exe ships with Windows and exits at once — a real spawned exe
    /// keeps the handle test closer to a launched app than `cmd /c exit`.
    #[cfg(windows)]
    #[test]
    fn raise_priority_sets_above_normal_on_a_spawned_child() {
        use std::os::windows::io::AsRawHandle;
        extern "system" {
            fn GetPriorityClass(process: *mut core::ffi::c_void) -> u32;
        }
        let mut child = std::process::Command::new(r"C:\Windows\System32\whoami.exe")
            .stdin(std::process::Stdio::null())
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .spawn()
            .unwrap();
        raise_priority(&child).unwrap();
        // SAFETY: the child's raw handle is alive for the duration of `child`.
        let class = unsafe { GetPriorityClass(child.as_raw_handle() as _) };
        assert_eq!(class, 0x8000);
        let _ = child.wait();
    }
}
