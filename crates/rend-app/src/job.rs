//! A Windows Job Object around the external llama.cpp engine.
//!
//! Running the engine as a job member does two things:
//! - the kernel records its exact peak committed memory
//!   (`PeakProcessMemoryUsed`), readable after exit — more accurate than
//!   sampling the working set from the outside;
//! - when the user sets a limit, Windows refuses the engine more memory
//!   than that cap (allocations fail; the process is not silently killed).
//!
//! Same guarded, std-only FFI style as `system::child_mem` and
//! rend-core's diagnose/windows.rs: every call can fail, and every failure
//! just degrades to running the engine without a job — the job is an
//! enhancement, never a blocker. Kept separate from rend-cli's winjob.rs,
//! which owns the Proof probe's blocking `run_capped` flow.

#![cfg(windows)]
#![allow(non_snake_case, non_camel_case_types, clippy::upper_case_acronyms)]

use std::os::windows::io::AsRawHandle;
use std::process::{Child, Command};
use std::ptr;

type BOOL = i32;
type DWORD = u32;
type HANDLE = *mut core::ffi::c_void;
type ULONG_PTR = usize;
type SIZE_T = usize;
type WCHAR = u16;

const CREATE_SUSPENDED: DWORD = 0x0000_0004;
const CREATE_NO_WINDOW: DWORD = 0x0800_0000;
const THREAD_SUSPEND_RESUME: DWORD = 0x0000_0002;
/// Coincidentally the same value as CREATE_SUSPENDED: a snapshot of threads.
const TH32CS_SNAPTHREAD: DWORD = 0x0000_0004;
const JOB_OBJECT_LIMIT_PROCESS_MEMORY: DWORD = 0x0000_0100;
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

/// THREADENTRY32 from the tool-help API.
#[repr(C)]
struct ThreadEntry {
    size: DWORD,
    usage: DWORD,
    thread_id: DWORD,
    owner_pid: DWORD,
    base_pri: i32,
    delta_pri: i32,
    flags: DWORD,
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
    fn CreateToolhelp32Snapshot(flags: DWORD, pid: DWORD) -> HANDLE;
    fn Thread32First(snap: HANDLE, entry: *mut ThreadEntry) -> BOOL;
    fn Thread32Next(snap: HANDLE, entry: *mut ThreadEntry) -> BOOL;
    fn OpenThread(access: DWORD, inherit: BOOL, tid: DWORD) -> HANDLE;
    fn ResumeThread(thread: HANDLE) -> DWORD;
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

/// How a freshly spawned (suspended) engine ended up after `attach`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Attach {
    /// In the job and running.
    Jobbed,
    /// Could not join the job; resumed and running outside it.
    Plain,
    /// Never ran: could not be resumed, so it was killed. Spawn again.
    Dead,
}

/// A job object holding the engine process. The handle is what keeps the
/// kernel's accounting alive after the process exits.
pub struct EngineJob {
    handle: HandleGuard,
    /// Per-process commit cap in MiB the job was configured with; 0 when the
    /// job measures only. Reporting reads this so a failed attach can never
    /// be mistaken for an enforced limit.
    limit_mib: u32,
}

// The handle has no thread affinity: it is only assigned to, queried and
// closed, so owning it from the engine's reader thread is safe.
unsafe impl Send for EngineJob {}

impl EngineJob {
    /// An anonymous job object, or None when Windows will not create one.
    /// `limit_mib` of 0 sets no flags — the job exists to measure; above 0
    /// the kernel also fails engine allocations past that many MiB.
    pub fn new(limit_mib: u32) -> Option<Self> {
        // SAFETY: creates an anonymous job with default security.
        let handle = unsafe { CreateJobObjectW(ptr::null(), ptr::null()) };
        if handle.is_null() || handle == (-1isize) as HANDLE {
            return None;
        }
        let job = Self {
            handle: HandleGuard(handle),
            limit_mib,
        };
        if limit_mib > 0 {
            // SAFETY: an all-zero struct is valid here.
            let mut info: JOBOBJECT_EXTENDED_LIMIT_INFORMATION = unsafe { std::mem::zeroed() };
            info.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_PROCESS_MEMORY;
            info.ProcessMemoryLimit =
                usize::try_from(u64::from(limit_mib) * 1024 * 1024).unwrap_or(usize::MAX);
            // SAFETY: `info` is a correctly sized
            // JOBOBJECT_EXTENDED_LIMIT_INFORMATION and `handle` is a live job
            // object this module owns.
            let ok = unsafe {
                SetInformationJobObject(
                    job.handle.0,
                    JOB_OBJECT_EXTENDED_LIMIT_INFORMATION,
                    &info as *const _ as *const u8,
                    std::mem::size_of::<JOBOBJECT_EXTENDED_LIMIT_INFORMATION>() as DWORD,
                )
            };
            if ok == 0 {
                return None; // the guard closes the job
            }
        }
        Some(job)
    }

    /// Joins a suspended `child` to the job and starts it. Failure leaves the
    /// caller a usable process either way: resumed outside the job
    /// (`Plain`), or killed when it cannot even be resumed (`Dead`).
    pub fn attach(&self, child: &mut Child) -> Attach {
        // SAFETY: a std Child's raw handle is the real process handle with
        // full access; assigning it only changes which job accounts for it.
        let ok =
            unsafe { AssignProcessToJobObject(self.handle.0, child.as_raw_handle() as HANDLE) };
        if ok == 0 {
            // Same rule as the jobbed path: a suspended process that cannot
            // be resumed would sit forever, so kill it and let the caller
            // start a normal one.
            if resume_process(child.id()) {
                return Attach::Plain;
            }
            let _ = child.kill();
            return Attach::Dead;
        }
        if resume_process(child.id()) {
            Attach::Jobbed
        } else {
            // A suspended process that cannot be resumed would sit forever;
            // kill it so the caller can start a normal one.
            let _ = child.kill();
            Attach::Dead
        }
    }

    /// The limit this job enforces, in MiB (0 = measures only).
    pub fn limit_mib(&self) -> u32 {
        self.limit_mib
    }

    /// Kernel-tracked peak committed bytes over every process ever in the
    /// job. Readable while the job handle lives, even after the engine has
    /// exited.
    pub fn peak_memory(&self) -> Option<u64> {
        // SAFETY: an all-zero struct is valid here.
        let mut info: JOBOBJECT_EXTENDED_LIMIT_INFORMATION = unsafe { std::mem::zeroed() };
        let mut got: DWORD = 0;
        // SAFETY: `info` is correctly sized and writable for the extended
        // class, and the job handle is ours.
        let ok = unsafe {
            QueryInformationJobObject(
                self.handle.0,
                JOB_OBJECT_EXTENDED_LIMIT_INFORMATION,
                &mut info as *mut _ as *mut u8,
                std::mem::size_of::<JOBOBJECT_EXTENDED_LIMIT_INFORMATION>() as DWORD,
                &mut got,
            )
        };
        (ok != 0 && info.PeakProcessMemoryUsed > 0).then_some(info.PeakProcessMemoryUsed as u64)
    }
}

/// Sets the suspended-start flag for a coming `spawn`, keeping the
/// console-hiding flag `system::hide_console` sets. Creation flags replace
/// rather than accumulate, so both must be set here.
pub fn spawn_suspended(command: &mut Command) {
    use std::os::windows::process::CommandExt;
    command.creation_flags(CREATE_SUSPENDED | CREATE_NO_WINDOW);
}

/// Resumes every thread of `pid`. A process spawned CREATE_SUSPENDED has
/// exactly one thread with a suspend count of 1; resuming all found threads
/// is harmless. True when at least one thread was resumed (or already ran).
fn resume_process(pid: u32) -> bool {
    // SAFETY: a snapshot of all threads; the handle is guarded.
    let snap = unsafe { CreateToolhelp32Snapshot(TH32CS_SNAPTHREAD, 0) };
    if snap.is_null() || snap == (-1isize) as HANDLE {
        return false;
    }
    let snap = HandleGuard(snap);
    // SAFETY: an all-zero struct is valid here.
    let mut entry: ThreadEntry = unsafe { std::mem::zeroed() };
    entry.size = std::mem::size_of::<ThreadEntry>() as DWORD;
    let mut resumed = false;
    // SAFETY: `entry` is a correctly sized THREADENTRY32 with dwSize set.
    let mut ok = unsafe { Thread32First(snap.0, &mut entry) };
    while ok != 0 {
        if entry.owner_pid == pid {
            // SAFETY: asks only for suspend/resume on a thread id the
            // snapshot just reported as belonging to our child.
            let thread = unsafe { OpenThread(THREAD_SUSPEND_RESUME, 0, entry.thread_id) };
            if !thread.is_null() && thread != (-1isize) as HANDLE {
                let thread = HandleGuard(thread);
                // ResumeThread returns the previous suspend count, or
                // (DWORD)-1 on error. The loop covers a suspend count that
                // somehow ran higher than 1; it stops on the first error.
                loop {
                    // SAFETY: `thread` is a live handle with suspend/resume
                    // rights on our child's thread.
                    let prev = unsafe { ResumeThread(thread.0) };
                    if prev == DWORD::MAX {
                        break;
                    }
                    resumed = true;
                    if prev <= 1 {
                        break;
                    }
                }
            }
        }
        // SAFETY: `entry` remains a correctly sized THREADENTRY32.
        ok = unsafe { Thread32Next(snap.0, &mut entry) };
    }
    resumed
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::process::Stdio;

    /// whoami.exe ships with Windows and exits immediately — enough to be
    /// counted by the job.
    fn suspended_whoami() -> Command {
        let mut command = Command::new(r"C:\Windows\System32\whoami.exe");
        command
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null());
        spawn_suspended(&mut command);
        command
    }

    #[test]
    fn a_child_under_the_job_reports_a_real_peak() {
        let job = EngineJob::new(0).expect("a job object");
        assert_eq!(job.limit_mib(), 0);
        let mut child = suspended_whoami().spawn().unwrap();
        assert_eq!(job.attach(&mut child), Attach::Jobbed);
        assert!(child.wait().unwrap().success());
        // The job's accounting outlives the process that produced it.
        assert!(job.peak_memory().unwrap() > 0);
    }

    #[test]
    fn a_limited_child_still_runs_and_reports() {
        // A generous cap changes nothing for a tiny tool but exercises the
        // SetInformationJobObject path end to end.
        let job = EngineJob::new(64).expect("a limited job object");
        assert_eq!(job.limit_mib(), 64);
        let mut child = suspended_whoami().spawn().unwrap();
        assert_eq!(job.attach(&mut child), Attach::Jobbed);
        assert!(child.wait().unwrap().success());
        assert!(job.peak_memory().unwrap() > 0);
    }
}
