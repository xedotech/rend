//! Minimal Win32 Job Object bindings for the experimental physical-memory
//! ceiling probe. Dependency-free FFI; used only by the `tensor-probe` CLI.

#![cfg(windows)]
#![allow(non_snake_case, non_camel_case_types, clippy::upper_case_acronyms)]

use std::ffi::OsStr;
use std::os::windows::ffi::OsStrExt;
use std::ptr;

type BOOL = i32;
type DWORD = u32;
type HANDLE = *mut core::ffi::c_void;
type ULONG_PTR = usize;
type SIZE_T = usize;
type WCHAR = u16;

const CREATE_SUSPENDED: DWORD = 0x0000_0004;
const INFINITE: DWORD = 0xFFFF_FFFF;
const STARTF_USESTDHANDLES: DWORD = 0x0000_0100;
const STD_INPUT_HANDLE: DWORD = -10i32 as DWORD;
const STD_OUTPUT_HANDLE: DWORD = -11i32 as DWORD;
const STD_ERROR_HANDLE: DWORD = -12i32 as DWORD;
const JOB_OBJECT_LIMIT_PROCESS_MEMORY: DWORD = 0x0000_0100;
const JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE: DWORD = 0x0000_2000;
const JOB_OBJECT_EXTENDED_LIMIT_INFORMATION: i32 = 9;

#[repr(C)]
struct IO_COUNTERS {
    ReadOperationCount: u64,
    WriteOperationCount: u64,
    OtherOperationCount: u64,
    ReadTransferCount: u64,
    WriteTransferCount: u64,
    OtherTransferCount: u64,
}

#[repr(C)]
struct JOBOBJECT_BASIC_LIMIT_INFORMATION {
    PerProcessUserTimeLimit: i64,
    PerJobUserTimeLimit: i64,
    LimitFlags: DWORD,
    MinimumWorkingSetSize: SIZE_T,
    MaximumWorkingSetSize: SIZE_T,
    ActiveProcessLimit: DWORD,
    Affinity: ULONG_PTR,
    PriorityClass: DWORD,
    SchedulingClass: DWORD,
}

#[repr(C)]
struct JOBOBJECT_EXTENDED_LIMIT_INFORMATION {
    BasicLimitInformation: JOBOBJECT_BASIC_LIMIT_INFORMATION,
    IoInfo: IO_COUNTERS,
    ProcessMemoryLimit: SIZE_T,
    JobMemoryLimit: SIZE_T,
    PeakProcessMemoryUsed: SIZE_T,
    PeakJobMemoryUsed: SIZE_T,
}

#[repr(C)]
struct STARTUPINFOW {
    cb: DWORD,
    lpReserved: *mut WCHAR,
    lpDesktop: *mut WCHAR,
    lpTitle: *mut WCHAR,
    dwX: DWORD,
    dwY: DWORD,
    dwXSize: DWORD,
    dwYSize: DWORD,
    dwXCountChars: DWORD,
    dwYCountChars: DWORD,
    dwFillAttribute: DWORD,
    dwFlags: DWORD,
    wShowWindow: u16,
    cbReserved2: u16,
    lpReserved2: *mut u8,
    hStdInput: HANDLE,
    hStdOutput: HANDLE,
    hStdError: HANDLE,
}

#[repr(C)]
struct PROCESS_INFORMATION {
    hProcess: HANDLE,
    hThread: HANDLE,
    dwProcessId: DWORD,
    dwThreadId: DWORD,
}

#[link(name = "kernel32")]
extern "system" {
    fn CreateJobObjectW(attrs: *const u8, name: *const WCHAR) -> HANDLE;
    fn SetInformationJobObject(job: HANDLE, info_class: i32, info: *const u8, len: DWORD) -> BOOL;
    fn QueryInformationJobObject(
        job: HANDLE,
        info_class: i32,
        info: *mut u8,
        len: DWORD,
        ret_len: *mut DWORD,
    ) -> BOOL;
    fn AssignProcessToJobObject(job: HANDLE, process: HANDLE) -> BOOL;
    fn CreateProcessW(
        app: *const WCHAR,
        cmd: *mut WCHAR,
        proc_attrs: *const u8,
        thread_attrs: *const u8,
        inherit: BOOL,
        flags: DWORD,
        env: *const u8,
        dir: *const WCHAR,
        si: *const STARTUPINFOW,
        pi: *mut PROCESS_INFORMATION,
    ) -> BOOL;
    fn ResumeThread(thread: HANDLE) -> DWORD;
    fn WaitForSingleObject(handle: HANDLE, ms: DWORD) -> DWORD;
    fn GetExitCodeProcess(process: HANDLE, code: *mut DWORD) -> BOOL;
    fn TerminateProcess(process: HANDLE, code: u32) -> BOOL;
    fn CloseHandle(handle: HANDLE) -> BOOL;
    fn GetLastError() -> DWORD;
    fn GetStdHandle(which: DWORD) -> HANDLE;
}

fn wide(s: &OsStr) -> Vec<WCHAR> {
    s.encode_wide().chain(std::iter::once(0)).collect()
}

/// Quote one argument for a Windows command line (double-quote + backslash
/// rules, as consumed by CommandLineToArgvW).
pub fn quote_arg(arg: &str) -> String {
    if !arg.chars().any(|c| c == ' ' || c == '\t' || c == '"') {
        return arg.to_string();
    }
    let mut out = String::with_capacity(arg.len() + 2);
    out.push('"');
    let mut backslashes = 0usize;
    for c in arg.chars() {
        if c == '\\' {
            backslashes += 1;
        } else {
            if c == '"' {
                out.push_str(&"\\".repeat(backslashes * 2 + 1));
            } else {
                out.push_str(&"\\".repeat(backslashes));
            }
            backslashes = 0;
            out.push(c);
        }
    }
    out.push_str(&"\\".repeat(backslashes * 2));
    out.push('"');
    out
}

pub struct JobRun {
    pub exit_code: u32,
    /// Authoritative peak private bytes charged to the job, from the kernel.
    pub peak_process_memory_used: u64,
    /// Wall-clock seconds measured by the parent.
    pub elapsed_s: f64,
}

/// Spawn `cmd_line` suspended inside a Job Object whose per-process commit
/// cap is `limit_bytes`, then resume and wait.
/// Returns the child exit code and the kernel-reported peak committed bytes.
pub fn run_capped(cmd_line: &str, limit_bytes: u64) -> Result<JobRun, String> {
    unsafe {
        let job = CreateJobObjectW(ptr::null(), ptr::null());
        if job.is_null() {
            return Err(format!("CreateJobObjectW failed: {}", GetLastError()));
        }
        let mut info: JOBOBJECT_EXTENDED_LIMIT_INFORMATION = std::mem::zeroed();
        // KILL_ON_JOB_CLOSE means a killed perf-launch takes the workload
        // with it: closing the job's last handle ends every process in it.
        info.BasicLimitInformation.LimitFlags =
            JOB_OBJECT_LIMIT_PROCESS_MEMORY | JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
        info.ProcessMemoryLimit = limit_bytes as SIZE_T;
        if SetInformationJobObject(
            job,
            JOB_OBJECT_EXTENDED_LIMIT_INFORMATION,
            &info as *const _ as *const u8,
            std::mem::size_of::<JOBOBJECT_EXTENDED_LIMIT_INFORMATION>() as DWORD,
        ) == 0
        {
            let e = GetLastError();
            CloseHandle(job);
            return Err(format!("SetInformationJobObject failed: {e}"));
        }

        let mut si: STARTUPINFOW = std::mem::zeroed();
        si.cb = std::mem::size_of::<STARTUPINFOW>() as DWORD;
        si.dwFlags = STARTF_USESTDHANDLES;
        si.hStdInput = GetStdHandle(STD_INPUT_HANDLE);
        si.hStdOutput = GetStdHandle(STD_OUTPUT_HANDLE);
        si.hStdError = GetStdHandle(STD_ERROR_HANDLE);
        let mut pi: PROCESS_INFORMATION = std::mem::zeroed();
        let mut cmd = wide(OsStr::new(cmd_line));
        let ok = CreateProcessW(
            ptr::null(),
            cmd.as_mut_ptr(),
            ptr::null(),
            ptr::null(),
            1,
            CREATE_SUSPENDED,
            ptr::null(),
            ptr::null(),
            &si,
            &mut pi,
        );
        if ok == 0 {
            let e = GetLastError();
            CloseHandle(job);
            return Err(format!("CreateProcessW failed: {e}"));
        }
        if AssignProcessToJobObject(job, pi.hProcess) == 0 {
            let e = GetLastError();
            // The child is still suspended; close-without-terminate would
            // leak a frozen process that never gets a chance to run.
            TerminateProcess(pi.hProcess, 1);
            CloseHandle(pi.hThread);
            CloseHandle(pi.hProcess);
            CloseHandle(job);
            return Err(format!("AssignProcessToJobObject failed: {e}"));
        }
        ResumeThread(pi.hThread);
        CloseHandle(pi.hThread);

        let t0 = std::time::Instant::now();
        WaitForSingleObject(pi.hProcess, INFINITE);
        let elapsed = t0.elapsed().as_secs_f64();
        let mut code: DWORD = 0;
        if GetExitCodeProcess(pi.hProcess, &mut code) == 0 {
            let e = GetLastError();
            CloseHandle(pi.hProcess);
            CloseHandle(job);
            return Err(format!("GetExitCodeProcess failed: {e}"));
        }
        CloseHandle(pi.hProcess);

        let mut out: JOBOBJECT_EXTENDED_LIMIT_INFORMATION = std::mem::zeroed();
        let mut got: DWORD = 0;
        let qok = QueryInformationJobObject(
            job,
            JOB_OBJECT_EXTENDED_LIMIT_INFORMATION,
            &mut out as *mut _ as *mut u8,
            std::mem::size_of::<JOBOBJECT_EXTENDED_LIMIT_INFORMATION>() as DWORD,
            &mut got,
        );
        CloseHandle(job);
        if qok == 0 {
            return Err(format!(
                "QueryInformationJobObject failed: {}",
                GetLastError()
            ));
        }
        Ok(JobRun {
            exit_code: code,
            peak_process_memory_used: out.PeakProcessMemoryUsed as u64,
            elapsed_s: elapsed,
        })
    }
}
