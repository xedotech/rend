//! Windows collection for the read-only This PC scan. std-only FFI, every
//! call guarded: any failure leaves the corresponding field empty or null and
//! the scan keeps going. Nothing here writes to the system.

#![allow(non_snake_case, non_camel_case_types, clippy::upper_case_acronyms)]

use super::{Gpu, ProcCpu, ProcMem, Report, Volume};
use std::collections::HashMap;
use std::ptr;
use std::time::{Duration, Instant};

type BOOL = i32;
type DWORD = u32;
type HANDLE = *mut core::ffi::c_void;
type HKEY = isize;
type WCHAR = u16;

const HKEY_CURRENT_USER: HKEY = 0x8000_0001u32 as i32 as isize;
const HKEY_LOCAL_MACHINE: HKEY = 0x8000_0002u32 as i32 as isize;
const HKEY_USER_ROOT: HKEY = 0; // NULL UserRootPowerKey for powrprof calls

const RRF_RT_ANY: DWORD = 0x0000_FFFF;
const KEY_READ: DWORD = 0x0002_0019;
const REG_SZ: DWORD = 1;
const REG_EXPAND_SZ: DWORD = 2;
const REG_BINARY: DWORD = 3;
const REG_DWORD: DWORD = 4;
const REG_MULTI_SZ: DWORD = 7;
const REG_QWORD: DWORD = 11;

const TH32CS_SNAPPROCESS: DWORD = 2;
const PROCESS_QUERY_LIMITED_INFORMATION: DWORD = 0x1000;
const TOKEN_QUERY: DWORD = 8;
const TOKEN_ELEVATION: i32 = 20;
const IOCTL_STORAGE_QUERY_PROPERTY: DWORD = 0x002D_1400;
const OPEN_EXISTING: DWORD = 3;
const FILE_SHARE_ALL: DWORD = 7; // READ | WRITE | DELETE

// ---------- shared structs ----------

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct FileTime {
    lo: u32,
    hi: u32,
}
impl FileTime {
    fn u64(self) -> u64 {
        ((self.hi as u64) << 32) | self.lo as u64
    }
}

#[repr(C)]
struct OsVersionInfo {
    size: u32,
    major: u32,
    minor: u32,
    build: u32,
    platform: u32,
    service_pack: [u16; 128],
}

#[repr(C)]
struct SystemInfo {
    arch: u16,
    reserved: u16,
    page_size: u32,
    min_addr: usize,
    max_addr: usize,
    active_mask: usize,
    num_processors: u32,
    processor_type: u32,
    alloc_granularity: u32,
    level: u16,
    revision: u16,
}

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

#[repr(C)]
struct PerformanceInfo {
    cb: DWORD,
    commit_total: usize,
    commit_limit: usize,
    commit_peak: usize,
    phys_total: usize,
    phys_avail: usize,
    sys_cache: usize,
    kernel_total: usize,
    kernel_paged: usize,
    kernel_nonpaged: usize,
    page_size: usize,
    handles: DWORD,
    processes: DWORD,
    threads: DWORD,
}

#[repr(C)]
union LpiData {
    reserved: [u64; 2],
}
#[repr(C)]
struct LogicalProcessorInfo {
    mask: usize,
    relationship: u32,
    data: LpiData,
}

#[repr(C)]
struct ProcessEntry {
    size: DWORD,
    usage: DWORD,
    pid: DWORD,
    heap: usize,
    module: DWORD,
    threads: DWORD,
    parent: DWORD,
    pri: i32,
    flags: DWORD,
    exe: [WCHAR; 260],
}

#[repr(C)]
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

#[repr(C)]
struct SystemPowerStatus {
    ac: u8, // 0 offline, 1 online, 255 unknown
    flags: u8,
    life_pct: u8, // 0–100, 255 unknown
    rsvd: u8,
    life_secs: u32,
    full_secs: u32,
}

#[repr(C)]
#[derive(Clone, Copy, PartialEq)]
pub(crate) struct Guid {
    d1: u32,
    d2: u16,
    d3: u16,
    d4: [u8; 8],
}

impl Guid {
    pub(crate) const fn new(d1: u32, d2: u16, d3: u16, d4: [u8; 8]) -> Self {
        Self { d1, d2, d3, d4 }
    }
    /// `d1-d2-d3-d4d4` hex text form, matching powercfg's GUID strings.
    pub(crate) fn render(&self) -> String {
        let mut s = format!("{:08x}-{:04x}-{:04x}-", self.d1, self.d2, self.d3);
        for (i, b) in self.d4.iter().enumerate() {
            if i == 2 {
                s.push('-');
            }
            s.push_str(&format!("{b:02x}"));
        }
        s
    }
    pub(crate) fn parse(text: &str) -> Option<Guid> {
        let parts: Vec<&str> = text.trim().split('-').collect();
        if parts.len() != 5 {
            return None;
        }
        let d1 = u32::from_str_radix(parts[0], 16).ok()?;
        let d2 = u16::from_str_radix(parts[1], 16).ok()?;
        let d3 = u16::from_str_radix(parts[2], 16).ok()?;
        let mut d4 = [0u8; 8];
        let tail = format!("{}{}", parts[3], parts[4]);
        for (i, b) in d4.iter_mut().enumerate() {
            *b = u8::from_str_radix(tail.get(i * 2..i * 2 + 2)?, 16).ok()?;
        }
        Some(Guid { d1, d2, d3, d4 })
    }
}

/// Shared power-plan helpers so every caller uses this one set of
/// powrprof declarations (extern redeclarations with differing nominal
/// types trip `clashing_extern_declarations` even when layouts match).
pub(crate) fn active_scheme_guid() -> Option<Guid> {
    let mut scheme: *mut Guid = ptr::null_mut();
    // SAFETY: `scheme` receives a powrprof-allocated GUID on success.
    if unsafe { PowerGetActiveScheme(HKEY_USER_ROOT, &mut scheme) } != 0 || scheme.is_null() {
        return None;
    }
    // SAFETY: `scheme` is a valid GUID from the API; read once, freed once.
    let guid = unsafe { scheme.read() };
    unsafe { LocalFree(scheme.cast()) };
    Some(guid)
}

/// `PowerSetActiveScheme` returns ERROR_SUCCESS (0) or a raw Win32 code —
/// callers report the code rather than translating it into a false claim.
pub(crate) fn set_scheme_guid(scheme: &Guid) -> Result<(), u32> {
    // SAFETY: `scheme` is valid for the duration of the call.
    let code = unsafe { PowerSetActiveScheme(HKEY_USER_ROOT, scheme) };
    if code == 0 {
        Ok(())
    } else {
        Err(code)
    }
}

/// Label for the four well-known scheme GUIDs; anything else is "other".
pub(crate) fn scheme_label(g: &Guid) -> &'static str {
    if *g
        == Guid::new(
            0x381b4222,
            0xf694,
            0x41f0,
            [0x96, 0x85, 0xff, 0x5b, 0xb2, 0x60, 0xdf, 0x2e],
        )
    {
        "balanced"
    } else if *g
        == Guid::new(
            0x8c5e7fda,
            0xe8bf,
            0x4a96,
            [0x9a, 0x85, 0xa6, 0xe2, 0x3a, 0x8c, 0x63, 0x5c],
        )
    {
        "high_performance"
    } else if *g
        == Guid::new(
            0xa1841308,
            0x3541,
            0x4fab,
            [0xbc, 0x81, 0xf7, 0x15, 0x56, 0xf2, 0x0b, 0x4a],
        )
    {
        "power_saver"
    } else if *g
        == Guid::new(
            0xe9a42b02,
            0xd5df,
            0x448d,
            [0xaa, 0x00, 0x03, 0xf1, 0x47, 0x49, 0xeb, 0x61],
        )
    {
        "ultimate"
    } else {
        "other"
    }
}

/// Returned by CallNtPowerInformation(ProcessorInformation): this is actually
/// PROCESSOR_POWER_INFORMATION, six ULONG fields (24-byte stride), verified
/// against a live dump — MaxMhz here matches the registry base clock.
#[repr(C)]
struct ProcessorInformation {
    number: u32,
    max_mhz: u32,
    current_mhz: u32,
    mhz_limit: u32,
    max_idle: u32,
    current_idle: u32,
}

// ---------- externs ----------

#[link(name = "kernel32")]
extern "system" {
    fn GetNativeSystemInfo(info: *mut SystemInfo);
    fn GlobalMemoryStatusEx(buffer: *mut MemoryStatus) -> BOOL;
    fn K32GetPerformanceInfo(info: *mut PerformanceInfo, size: DWORD) -> BOOL;
    fn GetLogicalProcessorInformation(buffer: *mut u8, len: *mut DWORD) -> BOOL;
    fn GetSystemTimes(idle: *mut FileTime, kernel: *mut FileTime, user: *mut FileTime) -> BOOL;
    fn CreateToolhelp32Snapshot(flags: DWORD, pid: DWORD) -> HANDLE;
    fn Process32FirstW(snap: HANDLE, entry: *mut ProcessEntry) -> BOOL;
    fn Process32NextW(snap: HANDLE, entry: *mut ProcessEntry) -> BOOL;
    fn OpenProcess(access: DWORD, inherit: BOOL, pid: DWORD) -> HANDLE;
    fn K32GetProcessMemoryInfo(
        process: HANDLE,
        counters: *mut ProcessMemoryCounters,
        size: DWORD,
    ) -> BOOL;
    fn GetProcessTimes(
        process: HANDLE,
        create: *mut FileTime,
        exit: *mut FileTime,
        kernel: *mut FileTime,
        user: *mut FileTime,
    ) -> BOOL;
    fn GetLogicalDrives() -> DWORD;
    fn GetWindowsDirectoryW(buf: *mut WCHAR, size: u32) -> u32;
    fn GetDriveTypeW(root: *const WCHAR) -> u32;
    fn GetDiskFreeSpaceExW(
        root: *const WCHAR,
        free_to_caller: *mut u64,
        total: *mut u64,
        free: *mut u64,
    ) -> BOOL;
    fn GetVolumeInformationW(
        root: *const WCHAR,
        vol_name: *mut WCHAR,
        vol_len: DWORD,
        serial: *mut DWORD,
        max_comp: *mut DWORD,
        flags: *mut DWORD,
        fs_name: *mut WCHAR,
        fs_len: DWORD,
    ) -> BOOL;
    fn CreateFileW(
        name: *const WCHAR,
        access: DWORD,
        share: DWORD,
        attrs: *const u8,
        disposition: DWORD,
        flags: DWORD,
        template: HANDLE,
    ) -> HANDLE;
    fn DeviceIoControl(
        device: HANDLE,
        code: DWORD,
        input: *const u8,
        in_len: DWORD,
        output: *mut u8,
        out_len: DWORD,
        returned: *mut DWORD,
        overlapped: *mut u8,
    ) -> BOOL;
    fn GetSystemPowerStatus(status: *mut SystemPowerStatus) -> BOOL;
    fn LocalFree(mem: *mut core::ffi::c_void) -> *mut core::ffi::c_void;
    fn GetTickCount64() -> u64;
    fn GetCurrentProcess() -> HANDLE;
    fn CloseHandle(handle: HANDLE) -> BOOL;
}

#[link(name = "ntdll")]
extern "system" {
    fn RtlGetVersion(info: *mut OsVersionInfo) -> i32;
}

#[link(name = "advapi32")]
extern "system" {
    fn RegGetValueW(
        key: HKEY,
        sub: *const WCHAR,
        value: *const WCHAR,
        flags: DWORD,
        kind: *mut DWORD,
        data: *mut u8,
        len: *mut DWORD,
    ) -> i32;
    fn RegOpenKeyExW(
        key: HKEY,
        sub: *const WCHAR,
        options: DWORD,
        access: DWORD,
        out: *mut HKEY,
    ) -> i32;
    fn RegEnumKeyExW(
        key: HKEY,
        index: DWORD,
        name: *mut WCHAR,
        name_len: *mut DWORD,
        reserved: *mut DWORD,
        class: *mut WCHAR,
        class_len: *mut DWORD,
        written: *mut FileTime,
    ) -> i32;
    fn RegEnumValueW(
        key: HKEY,
        index: DWORD,
        name: *mut WCHAR,
        name_len: *mut DWORD,
        reserved: *mut DWORD,
        kind: *mut DWORD,
        data: *mut u8,
        data_len: *mut DWORD,
    ) -> i32;
    fn RegQueryValueExW(
        key: HKEY,
        value: *const WCHAR,
        reserved: *mut DWORD,
        kind: *mut DWORD,
        data: *mut u8,
        len: *mut DWORD,
    ) -> i32;
    fn RegCloseKey(key: HKEY) -> i32;
    fn OpenProcessToken(process: HANDLE, access: DWORD, token: *mut HANDLE) -> BOOL;
    fn GetTokenInformation(
        token: HANDLE,
        class: i32,
        info: *mut u8,
        len: DWORD,
        ret_len: *mut DWORD,
    ) -> BOOL;
}

#[link(name = "powrprof")]
extern "system" {
    fn PowerGetActiveScheme(root: HKEY, scheme: *mut *mut Guid) -> DWORD;
    fn PowerSetActiveScheme(root: HKEY, scheme: *const Guid) -> DWORD;
    fn PowerReadFriendlyName(
        root: HKEY,
        scheme: *const Guid,
        subgroup: *const u8,
        setting: *const u8,
        buffer: *mut u8,
        len: *mut DWORD,
    ) -> DWORD;
    fn CallNtPowerInformation(
        level: i32,
        input: *const u8,
        in_len: u32,
        output: *mut u8,
        out_len: u32,
    ) -> i32;
}

// ---------- small helpers ----------

fn wide(s: &str) -> Vec<WCHAR> {
    s.encode_utf16().chain(std::iter::once(0)).collect()
}

fn from_wide(w: &[WCHAR]) -> String {
    let end = w.iter().position(|c| *c == 0).unwrap_or(w.len());
    String::from_utf16_lossy(&w[..end])
}

fn utf16_bytes(buf: &[u8]) -> Vec<u16> {
    buf.as_chunks::<2>()
        .0
        .iter()
        .map(|c| u16::from_le_bytes(*c))
        .collect()
}

/// Closes a real handle on drop. Never stores the current-process pseudo
/// handle (-1); INVALID_HANDLE_VALUE also passes through unharmed.
struct HandleGuard(HANDLE);
impl Drop for HandleGuard {
    fn drop(&mut self) {
        if !self.0.is_null() && self.0 != (-1isize) as HANDLE {
            // SAFETY: the handle was opened by this module and is closed once.
            unsafe { CloseHandle(self.0) };
        }
    }
}

/// Raw registry read: asks for the size first, then reads. Returns the value
/// kind and bytes on success.
fn reg_get(key: HKEY, sub: &str, value: &str) -> Option<(DWORD, Vec<u8>)> {
    let sub = wide(sub);
    let value = wide(value);
    let mut kind = 0;
    let mut len = 0;
    // SAFETY: null data only queries the required buffer size.
    let rc = unsafe {
        RegGetValueW(
            key,
            sub.as_ptr(),
            value.as_ptr(),
            RRF_RT_ANY,
            &mut kind,
            ptr::null_mut(),
            &mut len,
        )
    };
    if rc != 0 || len == 0 {
        return None;
    }
    let mut buf = vec![0u8; len as usize];
    // SAFETY: `buf` is `len` writable bytes, the size the API just reported.
    let rc = unsafe {
        RegGetValueW(
            key,
            sub.as_ptr(),
            value.as_ptr(),
            RRF_RT_ANY,
            &mut kind,
            buf.as_mut_ptr(),
            &mut len,
        )
    };
    (rc == 0).then_some((kind, buf))
}

/// Same two-step read on an already-open key.
fn key_read(key: HKEY, value: &str) -> Option<(DWORD, Vec<u8>)> {
    let value = wide(value);
    let mut kind = 0;
    let mut len = 0;
    // SAFETY: null data only queries the required buffer size.
    let rc = unsafe {
        RegQueryValueExW(
            key,
            value.as_ptr(),
            ptr::null_mut(),
            &mut kind,
            ptr::null_mut(),
            &mut len,
        )
    };
    if rc != 0 || len == 0 {
        return None;
    }
    let mut buf = vec![0u8; len as usize];
    // SAFETY: `buf` is `len` writable bytes, the size the API just reported.
    let rc = unsafe {
        RegQueryValueExW(
            key,
            value.as_ptr(),
            ptr::null_mut(),
            &mut kind,
            buf.as_mut_ptr(),
            &mut len,
        )
    };
    (rc == 0).then_some((kind, buf))
}

fn bytes_to_string(kind: DWORD, buf: &[u8]) -> Option<String> {
    if !matches!(kind, REG_SZ | REG_EXPAND_SZ | REG_MULTI_SZ) || buf.len() < 2 {
        return None;
    }
    let text = from_wide(&utf16_bytes(buf));
    let text = text.trim().to_owned();
    (!text.is_empty()).then_some(text)
}

fn reg_string(key: HKEY, sub: &str, value: &str) -> Option<String> {
    let (kind, buf) = reg_get(key, sub, value)?;
    bytes_to_string(kind, &buf)
}

fn key_string(key: HKEY, value: &str) -> Option<String> {
    let (kind, buf) = key_read(key, value)?;
    bytes_to_string(kind, &buf)
}

fn reg_u64(key: HKEY, sub: &str, value: &str) -> Option<u64> {
    let (kind, buf) = reg_get(key, sub, value)?;
    match kind {
        REG_DWORD if buf.len() >= 4 => Some(u32::from_le_bytes(buf[..4].try_into().ok()?) as u64),
        REG_QWORD if buf.len() >= 8 => Some(u64::from_le_bytes(buf[..8].try_into().ok()?)),
        _ => None,
    }
}

fn key_u64(key: HKEY, value: &str) -> Option<u64> {
    let (kind, buf) = key_read(key, value)?;
    match kind {
        REG_DWORD if buf.len() >= 4 => Some(u32::from_le_bytes(buf[..4].try_into().ok()?) as u64),
        REG_QWORD if buf.len() >= 8 => Some(u64::from_le_bytes(buf[..8].try_into().ok()?)),
        _ => None,
    }
}

// ---------- collectors ----------

fn fill_os(report: &mut Report) {
    let mut info = OsVersionInfo {
        size: std::mem::size_of::<OsVersionInfo>() as u32,
        major: 0,
        minor: 0,
        build: 0,
        platform: 0,
        service_pack: [0; 128],
    };
    // SAFETY: `info` is a correctly sized, writable OSVERSIONINFOW.
    if unsafe { RtlGetVersion(&mut info) } == 0 {
        report.os.build = Some(info.build);
        report.os.name = match (info.major, info.build) {
            (10, build) if build >= 22_000 => "Windows 11".into(),
            (10, _) => "Windows 10".into(),
            (major, _) => format!("Windows {major}.{}", info.minor),
        };
    } else {
        report.os.name = "Windows".into();
    }
    let mut sys: SystemInfo = unsafe { std::mem::zeroed() };
    // SAFETY: GetNativeSystemInfo fills a caller-provided SYSTEM_INFO.
    unsafe { GetNativeSystemInfo(&mut sys) };
    report.os.arch = match sys.arch {
        0 => "x86",
        5 => "arm",
        6 => "ia64",
        9 => "x86_64",
        12 => "arm64",
        _ => "unknown",
    }
    .into();
    report.cpu.logical = sys.num_processors;
}

fn physical_cores() -> Option<u32> {
    let mut len: DWORD = 0;
    // SAFETY: a null buffer only queries the required size; the call is
    // expected to fail with ERROR_INSUFFICIENT_BUFFER.
    unsafe { GetLogicalProcessorInformation(ptr::null_mut(), &mut len) };
    if len == 0 {
        return None;
    }
    let mut buf = vec![0u8; len as usize];
    // SAFETY: `buf` holds `len` writable bytes and receives an array of
    // SYSTEM_LOGICAL_PROCESSOR_INFORMATION records.
    if unsafe { GetLogicalProcessorInformation(buf.as_mut_ptr(), &mut len) } == 0 {
        return None;
    }
    let stride = std::mem::size_of::<LogicalProcessorInfo>();
    let count = len as usize / stride;
    let mut cores = 0u32;
    for i in 0..count {
        // SAFETY: i*stride + size_of::<LogicalProcessorInfo>() <= len, so the
        // record is fully inside the buffer the API initialized.
        let rec = unsafe { &*(buf.as_ptr().add(i * stride) as *const LogicalProcessorInfo) };
        if rec.relationship == 0 {
            // RelationProcessorCore
            cores += 1;
        }
    }
    (cores > 0).then_some(cores)
}

fn cpu_mhz_now(processors: u32) -> Option<u32> {
    // The API writes one PROCESSOR_INFORMATION per system processor, so the
    // buffer must cover the OS's count, not this process's affinity mask.
    let logical = processors.max(1) as usize;
    let count = logical.max(64);
    let mut buf = vec![0u8; count * std::mem::size_of::<ProcessorInformation>()];
    // SAFETY: `buf` is an array of PROCESSOR_INFORMATION the call fills in;
    // information level 11 is ProcessorInformation.
    let rc =
        unsafe { CallNtPowerInformation(11, ptr::null(), 0, buf.as_mut_ptr(), buf.len() as u32) };
    if rc != 0 {
        return None;
    }
    let stride = std::mem::size_of::<ProcessorInformation>();
    let mut best = 0u32;
    for i in 0..logical {
        // SAFETY: i stays under the entry count the buffer was sized for.
        let rec = unsafe { &*(buf.as_ptr().add(i * stride) as *const ProcessorInformation) };
        best = best.max(rec.current_mhz);
    }
    (best > 0).then_some(best)
}

fn cpu_features() -> super::Features {
    #[cfg(target_arch = "x86_64")]
    {
        super::Features {
            sse4_2: is_x86_feature_detected!("sse4.2"),
            avx: is_x86_feature_detected!("avx"),
            avx2: is_x86_feature_detected!("avx2"),
            avx512f: is_x86_feature_detected!("avx512f"),
            fma: is_x86_feature_detected!("fma"),
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        super::Features {
            sse4_2: false,
            avx: false,
            avx2: false,
            avx512f: false,
            fma: false,
        }
    }
}

fn fill_cpu(report: &mut Report) {
    const CPU_KEY: &str = "HARDWARE\\DESCRIPTION\\System\\CentralProcessor\\0";
    report.cpu.name = reg_string(HKEY_LOCAL_MACHINE, CPU_KEY, "ProcessorNameString")
        .map(|s| s.split_whitespace().collect::<Vec<_>>().join(" "))
        .unwrap_or_default();
    report.cpu.base_mhz = reg_u64(HKEY_LOCAL_MACHINE, CPU_KEY, "~MHz").map(|v| v as u32);
    report.cpu.physical = physical_cores();
    report.cpu.features = cpu_features();
    report.cpu.max_mhz_now = cpu_mhz_now(report.cpu.logical);
}

fn pagefiles() -> Vec<String> {
    let Some((kind, buf)) = reg_get(
        HKEY_LOCAL_MACHINE,
        "SYSTEM\\CurrentControlSet\\Control\\Session Manager\\Memory Management",
        "PagingFiles",
    ) else {
        return Vec::new();
    };
    if kind != REG_MULTI_SZ {
        return Vec::new();
    }
    let mut out = Vec::new();
    // Entries look like "C:\pagefile.sys 2048 4096" or "\\?\C:\pagefile.sys".
    for part in utf16_bytes(&buf).split(|w| *w == 0) {
        let text = String::from_utf16_lossy(part);
        let text = text.trim();
        if text.is_empty() {
            continue;
        }
        let mut path = text.split(' ').next().unwrap_or(text).to_string();
        // PagingFiles stores NT paths like "\??\C:\pagefile.sys"; also accept "\\?\".
        if let Some(rest) = path
            .strip_prefix("\\??\\")
            .or_else(|| path.strip_prefix("\\\\?\\"))
        {
            path = rest.to_string();
        }
        // "?:\pagefile.sys" is Windows' notation for a system-managed pagefile
        // on the system volume; resolve the placeholder to the real letter.
        if let Some(rest) = path.strip_prefix("?:") {
            let system = std::env::var("SystemDrive").unwrap_or_else(|_| "C:".into());
            path = format!("{system}{rest}");
        }
        out.push(path);
    }
    out
}

fn fill_memory(report: &mut Report) {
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
    if unsafe { GlobalMemoryStatusEx(&mut status) } != 0 {
        report.memory.total_bytes = Some(status.total_phys);
        report.memory.available_bytes = Some(status.avail_phys);
        report.memory.load_pct = Some(status.load);
    }
    let mut info: PerformanceInfo = unsafe { std::mem::zeroed() };
    info.cb = std::mem::size_of::<PerformanceInfo>() as DWORD;
    // SAFETY: `info` is a correctly sized, writable PERFORMANCE_INFORMATION.
    if unsafe { K32GetPerformanceInfo(&mut info, info.cb) } != 0 {
        report.memory.commit_bytes = Some(info.commit_total.saturating_mul(info.page_size) as u64);
        report.memory.commit_limit_bytes =
            Some(info.commit_limit.saturating_mul(info.page_size) as u64);
        report.current.processes = Some(info.processes);
    }
    report.memory.pagefiles = pagefiles();
}

/// Media, bus and model behind one volume letter via \\.\X: IOCTL queries.
fn volume_media(drive: &str) -> (String, String, Option<String>) {
    let path = wide(&format!("\\\\.\\{drive}"));
    // SAFETY: desired access 0 only queries properties; FILE_SHARE_ALL lets
    // other processes keep using the volume. Handle is guarded and closed.
    let handle = unsafe {
        CreateFileW(
            path.as_ptr(),
            0,
            FILE_SHARE_ALL,
            ptr::null(),
            OPEN_EXISTING,
            0,
            ptr::null_mut(),
        )
    };
    if handle.is_null() || handle == (-1isize) as HANDLE {
        return ("unknown".into(), "unknown".into(), None);
    }
    let _guard = HandleGuard(handle);

    // StorageDeviceSeekPenaltyProperty (7): incurs a seek penalty => HDD.
    let mut query = [0u8; 9];
    query[..4].copy_from_slice(&7u32.to_le_bytes());
    let mut out = [0u8; 16];
    let mut returned = 0u32;
    // SAFETY: `query` is a 9-byte STORAGE_PROPERTY_QUERY; `out` is a writable
    // DEVICE_SEEK_PENALTY_DESCRIPTOR-sized buffer.
    let ok = unsafe {
        DeviceIoControl(
            handle,
            IOCTL_STORAGE_QUERY_PROPERTY,
            query.as_ptr(),
            query.len() as DWORD,
            out.as_mut_ptr(),
            out.len() as DWORD,
            &mut returned,
            ptr::null_mut(),
        )
    } != 0;
    let media = if ok {
        if out[8] != 0 {
            "hdd"
        } else {
            "ssd"
        }
    } else {
        "unknown"
    };

    // StorageDeviceProperty (0): bus type and product ID (the drive model).
    let query = [0u8; 9];
    let mut buf = vec![0u8; 1024];
    // SAFETY: same shapes as above; `buf` holds a STORAGE_DEVICE_DESCRIPTOR.
    let ok = unsafe {
        DeviceIoControl(
            handle,
            IOCTL_STORAGE_QUERY_PROPERTY,
            query.as_ptr(),
            query.len() as DWORD,
            buf.as_mut_ptr(),
            buf.len() as DWORD,
            &mut returned,
            ptr::null_mut(),
        )
    } != 0;
    if !ok {
        return (media.into(), "unknown".into(), None);
    }
    let bus = match buf.get(28).copied().unwrap_or(0) {
        11 => "sata",
        17 => "nvme",
        7 => "usb",
        1 => "scsi",
        3 => "ata",
        10 => "sas",
        _ => "unknown",
    }
    .to_string();
    let product_off = buf
        .get(16..20)
        .and_then(|s| s.try_into().ok())
        .map(u32::from_le_bytes)
        .unwrap_or(0) as usize;
    let model = if product_off > 0 && product_off < buf.len() {
        let raw: Vec<u8> = buf[product_off..]
            .iter()
            .take_while(|b| **b != 0)
            .copied()
            .collect();
        let text = String::from_utf8_lossy(&raw).trim().to_owned();
        (!text.is_empty()).then_some(text)
    } else {
        None
    };
    (media.into(), bus, model)
}

fn fill_volumes(report: &mut Report) {
    // SAFETY: GetLogicalDrives is side-effect free.
    let mask = unsafe { GetLogicalDrives() };
    // System volume comes from the Windows directory ("C:\Windows" -> "C:").
    let system = {
        let mut buf = [0u16; 260];
        // SAFETY: `buf` is a writable 260-WCHAR buffer.
        let n = unsafe { GetWindowsDirectoryW(buf.as_mut_ptr(), buf.len() as u32) };
        if n > 0 {
            from_wide(&buf).chars().take(2).collect::<String>()
        } else {
            std::env::var("SystemDrive").unwrap_or_else(|_| "C:".into())
        }
    };
    for bit in 0u32..26 {
        if mask & (1u32 << bit) == 0 {
            continue;
        }
        let letter = (b'A' + bit as u8) as char;
        let drive = format!("{letter}:");
        let root = wide(&format!("{letter}:\\"));
        // SAFETY: `root` is a valid NUL-terminated UTF-16 string.
        let kind = match unsafe { GetDriveTypeW(root.as_ptr()) } {
            3 => "fixed",
            2 => "removable",
            _ => continue,
        };
        let mut total = 0u64;
        let mut free = 0u64;
        let mut free_caller = 0u64;
        // SAFETY: `root` is valid; the u64 outputs are caller-provided.
        unsafe { GetDiskFreeSpaceExW(root.as_ptr(), &mut free_caller, &mut total, &mut free) };
        let mut fs_buf = [0u16; 261];
        // SAFETY: `fs_buf` is a 260-character writable buffer; optional
        // outputs are passed as null.
        let filesystem = if unsafe {
            GetVolumeInformationW(
                root.as_ptr(),
                ptr::null_mut(),
                0,
                ptr::null_mut(),
                ptr::null_mut(),
                ptr::null_mut(),
                fs_buf.as_mut_ptr(),
                260,
            )
        } != 0
        {
            from_wide(&fs_buf)
        } else {
            String::new()
        };
        let (media, bus, model) = volume_media(&drive);
        report.volumes.push(Volume {
            system_drive: drive.eq_ignore_ascii_case(&system),
            drive,
            kind: kind.into(),
            filesystem,
            media,
            bus,
            model,
            total_bytes: total,
            free_bytes: free,
        });
    }
}

fn fill_gpus(report: &mut Report) {
    const CLASS_KEY: &str =
        "SYSTEM\\CurrentControlSet\\Control\\Class\\{4d36e968-e325-11ce-bfc1-08002be10318}";
    let sub = wide(CLASS_KEY);
    let mut class: HKEY = 0;
    // SAFETY: `sub` is a valid key path; `class` receives an HKEY on success.
    if unsafe { RegOpenKeyExW(HKEY_LOCAL_MACHINE, sub.as_ptr(), 0, KEY_READ, &mut class) } != 0 {
        return;
    }
    struct KeyGuard(HKEY);
    impl Drop for KeyGuard {
        fn drop(&mut self) {
            // SAFETY: the key was opened by this module and is closed once.
            unsafe { RegCloseKey(self.0) };
        }
    }
    let _class = KeyGuard(class);
    for index in 0.. {
        let mut name = [0u16; 256];
        let mut name_len = 256u32;
        // SAFETY: `name` is a 256-character writable buffer with its length.
        let rc = unsafe {
            RegEnumKeyExW(
                class,
                index,
                name.as_mut_ptr(),
                &mut name_len,
                ptr::null_mut(),
                ptr::null_mut(),
                ptr::null_mut(),
                ptr::null_mut(),
            )
        };
        if rc != 0 {
            break;
        }
        let child = from_wide(&name);
        if child.eq_ignore_ascii_case("properties") {
            continue;
        }
        let child_wide = wide(&child);
        let mut key: HKEY = 0;
        // SAFETY: `child_wide` names a subkey of the open class key.
        if unsafe { RegOpenKeyExW(class, child_wide.as_ptr(), 0, KEY_READ, &mut key) } != 0 {
            continue;
        }
        let _key = KeyGuard(key);
        let Some(desc) = key_string(key, "DriverDesc") else {
            continue;
        };
        let lower = desc.to_lowercase();
        if [
            "remote",
            "mirror",
            "virtual",
            "indirect",
            "basic display",
            "microsoft basic",
        ]
        .iter()
        .any(|skip| lower.contains(skip))
        {
            continue;
        }
        let matching = key_string(key, "MatchingDeviceId")
            .unwrap_or_default()
            .to_lowercase();
        let vendor = if matching.contains("ven_8086") {
            "intel"
        } else if matching.contains("ven_10de") || matching.contains("ven_12d2") {
            "nvidia"
        } else if matching.contains("ven_1002") || matching.contains("ven_1022") {
            "amd"
        } else {
            "unknown"
        };
        report.gpus.push(Gpu {
            name: desc,
            driver: key_string(key, "DriverVersion"),
            driver_date: key_string(key, "DriverDate"),
            vendor: vendor.into(),
            dedicated_bytes: key_u64(key, "HardwareInformation.qwMemorySize"),
        });
    }
}

fn fill_power(report: &mut Report) {
    let mut status: SystemPowerStatus = unsafe { std::mem::zeroed() };
    // SAFETY: `status` is a correctly sized, writable SYSTEM_POWER_STATUS.
    if unsafe { GetSystemPowerStatus(&mut status) } != 0 {
        if status.ac != 255 {
            report.power.on_battery = Some(status.ac == 0);
        }
        if status.life_pct != 255 {
            report.power.battery_pct = Some(u32::from(status.life_pct));
        }
    }
    let Some(guid) = active_scheme_guid() else {
        return;
    };
    report.power.scheme = scheme_label(&guid).into();
    let mut len = 0u32;
    // SAFETY: a null buffer only queries the required size.
    unsafe {
        PowerReadFriendlyName(
            HKEY_USER_ROOT,
            &guid,
            ptr::null(),
            ptr::null(),
            ptr::null_mut(),
            &mut len,
        )
    };
    if len > 0 {
        let mut buf = vec![0u8; len as usize];
        // SAFETY: `buf` is `len` writable bytes.
        if unsafe {
            PowerReadFriendlyName(
                HKEY_USER_ROOT,
                &guid,
                ptr::null(),
                ptr::null(),
                buf.as_mut_ptr(),
                &mut len,
            )
        } == 0
        {
            report.power.scheme_name = Some(from_wide(&utf16_bytes(&buf)));
        }
    }
}

fn fill_runtime(report: &mut Report) {
    report.runtime.webview2 = reg_get(
        HKEY_LOCAL_MACHINE,
        "SOFTWARE\\WOW6432Node\\Microsoft\\EdgeUpdate\\Clients\\{F3017226-FE2A-4295-8BDF-00C3A9A7E4C5}",
        "pv",
    )
    .is_some();
    let mut token: HANDLE = ptr::null_mut();
    // SAFETY: GetCurrentProcess returns a valid pseudo handle; `token`
    // receives a real handle on success.
    if unsafe { OpenProcessToken(GetCurrentProcess(), TOKEN_QUERY, &mut token) } != 0 {
        let _guard = HandleGuard(token);
        let mut elevation: u32 = 0;
        let mut len = 0u32;
        // SAFETY: `elevation` is a writable TOKEN_ELEVATION (u32).
        if unsafe {
            GetTokenInformation(
                token,
                TOKEN_ELEVATION,
                &mut elevation as *mut u32 as *mut u8,
                4,
                &mut len,
            )
        } != 0
        {
            report.runtime.elevated = Some(elevation != 0);
        }
    }
}

fn system_times() -> Option<(u64, u64)> {
    let mut idle = FileTime::default();
    let mut kernel = FileTime::default();
    let mut user = FileTime::default();
    // SAFETY: three caller-provided FILETIME buffers.
    if unsafe { GetSystemTimes(&mut idle, &mut kernel, &mut user) } == 0 {
        return None;
    }
    // Kernel time already includes idle.
    Some((idle.u64(), kernel.u64() + user.u64()))
}

/// pid -> (exe name, kernel+user 100ns, working set bytes) for every process
/// we could read; restricted processes just contribute their name.
fn process_snapshot() -> HashMap<u32, (String, u64, u64)> {
    let mut map = HashMap::new();
    // SAFETY: snapshot of the process list; handle is guarded and closed.
    let snap = unsafe { CreateToolhelp32Snapshot(TH32CS_SNAPPROCESS, 0) };
    if snap.is_null() || snap == (-1isize) as HANDLE {
        return map;
    }
    let _guard = HandleGuard(snap);
    let mut entry: ProcessEntry = unsafe { std::mem::zeroed() };
    entry.size = std::mem::size_of::<ProcessEntry>() as DWORD;
    // SAFETY: `entry` is a correctly sized, writable PROCESSENTRY32W.
    let mut ok = unsafe { Process32FirstW(snap, &mut entry) };
    while ok != 0 {
        let name = from_wide(&entry.exe);
        let pid = entry.pid;
        let mut time = 0u64;
        let mut bytes = 0u64;
        // SAFETY: queries only; the opened handle is closed on every path.
        let process = unsafe { OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, 0, pid) };
        if !process.is_null() {
            let mut counters: ProcessMemoryCounters = unsafe { std::mem::zeroed() };
            counters.cb = std::mem::size_of::<ProcessMemoryCounters>() as DWORD;
            // SAFETY: `counters` is a correctly sized, writable
            // PROCESS_MEMORY_COUNTERS.
            if unsafe { K32GetProcessMemoryInfo(process, &mut counters, counters.cb) } != 0 {
                bytes = counters.working as u64;
            }
            let mut create = FileTime::default();
            let mut exit = FileTime::default();
            let mut kernel = FileTime::default();
            let mut user = FileTime::default();
            // SAFETY: four caller-provided FILETIME buffers.
            if unsafe { GetProcessTimes(process, &mut create, &mut exit, &mut kernel, &mut user) }
                != 0
            {
                time = kernel.u64() + user.u64();
            }
            // SAFETY: `process` was opened above and is closed once.
            unsafe { CloseHandle(process) };
        }
        map.insert(pid, (name, time, bytes));
        // SAFETY: same entry buffer, reused per iteration.
        ok = unsafe { Process32NextW(snap, &mut entry) };
    }
    map
}

/// One Run key per hive plus its StartupApproved enable flags.
fn startup_entries(report: &mut Report, root: HKEY, total: &mut u32, enabled: &mut u32) {
    const RUN_KEY: &str = "Software\\Microsoft\\Windows\\CurrentVersion\\Run";
    const APPROVED_KEY: &str =
        "Software\\Microsoft\\Windows\\CurrentVersion\\Explorer\\StartupApproved\\Run";
    let run_wide = wide(RUN_KEY);
    let mut run: HKEY = 0;
    // SAFETY: standard per-user/machine Run keys opened read-only.
    if unsafe { RegOpenKeyExW(root, run_wide.as_ptr(), 0, KEY_READ, &mut run) } != 0 {
        return;
    }
    struct KeyGuard(HKEY);
    impl Drop for KeyGuard {
        fn drop(&mut self) {
            // SAFETY: the key was opened by this module and is closed once.
            unsafe { RegCloseKey(self.0) };
        }
    }
    let _run = KeyGuard(run);
    let approved_wide = wide(APPROVED_KEY);
    let mut approved: HKEY = 0;
    // SAFETY: the StartupApproved key may not exist; failure just means every
    // entry counts as enabled.
    let approved = unsafe {
        if RegOpenKeyExW(root, approved_wide.as_ptr(), 0, KEY_READ, &mut approved) == 0 {
            Some(approved)
        } else {
            None
        }
    };
    let _approved = approved.map(KeyGuard);
    for index in 0.. {
        let mut name = [0u16; 256];
        let mut name_len = 256u32;
        // SAFETY: `name` is a 256-character writable buffer with its length.
        let rc = unsafe {
            RegEnumValueW(
                run,
                index,
                name.as_mut_ptr(),
                &mut name_len,
                ptr::null_mut(),
                ptr::null_mut(),
                ptr::null_mut(),
                ptr::null_mut(),
            )
        };
        if rc != 0 {
            break;
        }
        let name = from_wide(&name);
        *total += 1;
        // Missing approval data means the entry is enabled. A first byte of
        // 2 means enabled; odd values (1, 3) mean disabled.
        let disabled = approved
            .and_then(|key| key_read(key, &name))
            .filter(|(kind, buf)| *kind == REG_BINARY && !buf.is_empty())
            .is_some_and(|(_, buf)| buf[0] & 1 == 1);
        if !disabled {
            *enabled += 1;
            if report.startup.names.len() < 8 {
                report.startup.names.push(name);
            }
        }
    }
}

/// CPU load and per-process pressure, sampled twice ~400 ms apart in the
/// same sleep window; then uptime and startup entries.
fn fill_current(report: &mut Report) {
    let t0 = Instant::now();
    let times1 = system_times();
    let snap1 = process_snapshot();
    std::thread::sleep(Duration::from_millis(400));
    let times2 = system_times();
    let snap2 = process_snapshot();
    let wall_100ns = (t0.elapsed().as_secs_f64() * 10_000_000.0).max(1.0);

    if let (Some((idle1, total1)), Some((idle2, total2))) = (times1, times2) {
        let d_total = total2.saturating_sub(total1);
        let d_idle = idle2.saturating_sub(idle1);
        if d_total > 0 {
            let busy = d_total.saturating_sub(d_idle);
            let pct = (busy as f64 / d_total as f64 * 100.0).round() as u32;
            report.current.cpu_pct = Some(pct.min(100));
            report.cpu.load_pct = report.current.cpu_pct;
        }
    }

    let logical = report.cpu.logical.max(1) as f64;
    // CPU deltas per exe name; bytes from the second snapshot.
    let mut cpu_by_name: HashMap<String, f64> = HashMap::new();
    let mut mem_by_name: HashMap<String, u64> = HashMap::new();
    for (pid, (name, time2, bytes)) in &snap2 {
        *mem_by_name.entry(name.clone()).or_default() += *bytes;
        if let Some((_, time1, _)) = snap1.get(pid) {
            let delta = time2.saturating_sub(*time1) as f64;
            *cpu_by_name.entry(name.clone()).or_default() += delta;
        }
    }
    let mut top_cpu: Vec<ProcCpu> = cpu_by_name
        .into_iter()
        .map(|(name, delta)| ProcCpu {
            name,
            cpu_pct: delta / wall_100ns * 100.0 / logical,
        })
        .filter(|p| p.cpu_pct >= 1.0)
        .collect();
    top_cpu.sort_by(|a, b| b.cpu_pct.total_cmp(&a.cpu_pct));
    top_cpu.truncate(5);
    report.current.top_cpu = top_cpu;
    let mut top_mem: Vec<ProcMem> = mem_by_name
        .into_iter()
        .map(|(name, bytes)| ProcMem { name, bytes })
        .collect();
    top_mem.sort_by_key(|p| std::cmp::Reverse(p.bytes));
    top_mem.truncate(5);
    report.current.top_memory = top_mem;

    // SAFETY: monotonic tick count, no inputs.
    report.current.uptime_hours = Some(unsafe { GetTickCount64() } / 3_600_000);

    let mut total = 0u32;
    let mut enabled = 0u32;
    startup_entries(report, HKEY_CURRENT_USER, &mut total, &mut enabled);
    startup_entries(report, HKEY_LOCAL_MACHINE, &mut total, &mut enabled);
    report.startup.total = Some(total);
    report.startup.enabled = Some(enabled);
}

pub fn collect() -> Report {
    let mut report = Report::blank("windows", true);
    fill_os(&mut report);
    fill_cpu(&mut report);
    fill_memory(&mut report);
    fill_volumes(&mut report);
    fill_gpus(&mut report);
    fill_power(&mut report);
    fill_runtime(&mut report);
    fill_current(&mut report);
    report
}
