//! Keeps Windows from throttling Rend's compute while it works.
//!
//! Windows 11 "power throttling" (EcoQoS, shown as efficiency mode) lowers
//! the clock and scheduling priority of apps it judges to be in the
//! background, which on a laptop includes a GUI window that is not in
//! front. Measured on an i5-7300U: the desktop app answered at ~1.3 of 4
//! logical cores and ~2 s per token while the same engine from a console
//! ran ~25x faster. `SetProcessInformation(ProcessPowerThrottling)` is the
//! documented opt-out for work the user is waiting on; Rend only burns CPU
//! while computing an answer or a test, so the opt-out costs nothing idle.
//!
//! Dependency-free FFI in the same style as `mmap.rs`.

/// Asks Windows not to throttle this process's execution speed. Returns
/// whether the request was accepted; elsewhere (no such mechanism) false.
pub fn run_at_full_speed() -> bool {
    #[cfg(windows)]
    {
        #[repr(C)]
        struct PowerThrottlingState {
            version: u32,
            control_mask: u32,
            state_mask: u32,
        }
        const PROCESS_POWER_THROTTLING: i32 = 4;
        const CURRENT_VERSION: u32 = 1;
        const EXECUTION_SPEED: u32 = 0x1;
        extern "system" {
            fn GetCurrentProcess() -> *mut core::ffi::c_void;
            fn SetProcessInformation(
                process: *mut core::ffi::c_void,
                class: i32,
                info: *const core::ffi::c_void,
                size: u32,
            ) -> i32;
        }
        // Control EXECUTION_SPEED with the state bit clear = never throttle.
        let state = PowerThrottlingState {
            version: CURRENT_VERSION,
            control_mask: EXECUTION_SPEED,
            state_mask: 0,
        };
        // SAFETY: a correctly sized PROCESS_POWER_THROTTLING_STATE for the
        // current process; the call only changes scheduling policy.
        unsafe {
            SetProcessInformation(
                GetCurrentProcess(),
                PROCESS_POWER_THROTTLING,
                &state as *const PowerThrottlingState as *const core::ffi::c_void,
                std::mem::size_of::<PowerThrottlingState>() as u32,
            ) != 0
        }
    }
    #[cfg(not(windows))]
    {
        false
    }
}
