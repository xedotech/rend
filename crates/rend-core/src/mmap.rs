//! Read-only whole-file mapping for the GGUF row-window reader.
//!
//! The mapping exposes existing page-cache pages directly: no per-read
//! syscall and no copy into an owned scratch buffer. File-backed pages are
//! not owned buffers, so the mapping is intentionally outside
//! `BudgetTracker` leases (page cache was never in its scope).
//!
//! Dependency-free FFI in the same style as `crates/rend-cli/src/winjob.rs`.
use std::fs::File;
use std::io;
use std::path::Path;

/// A read-only view of an entire file. `Send + Sync` is sound: the mapping
/// is read-only, file-backed, and never written through this handle.
pub struct MappedFile {
    ptr: *const u8,
    len: usize,
    #[cfg(windows)]
    mapping_handle: *mut core::ffi::c_void,
}

unsafe impl Send for MappedFile {}
unsafe impl Sync for MappedFile {}

impl MappedFile {
    /// Maps `path` read-only. Returns `Err` when the platform map fails;
    /// callers fall back to the read-based window.
    pub fn open(path: &Path) -> io::Result<Self> {
        let file = File::open(path)?;
        let len = file.metadata()?.len();
        if len == 0 || len > isize::MAX as u64 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "file size cannot be mapped",
            ));
        }
        Self::map(&file, len as usize)
    }

    /// The mapped bytes; indexing a resident page never fails or copies.
    #[inline]
    pub fn as_slice(&self) -> &[u8] {
        // SAFETY: `ptr` is a valid read-only mapping of `len` bytes for the
        // lifetime of `self` (established in `map`, released in `Drop`).
        unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
    }

    /// Advisory prefetch of the `len`-byte range at `offset`: asks the
    /// kernel to bring those pages into the working set ahead of access.
    /// Best-effort and ignored on platforms without an equivalent call.
    #[inline]
    pub fn prefetch(&self, offset: u64, len: usize) {
        if offset >= self.len as u64 {
            return;
        }
        let len = len.min(self.len - offset as usize);
        // SAFETY: offset < len, so the pointer stays inside the mapping.
        prefetch_range(unsafe { self.ptr.add(offset as usize) }, len);
    }

    /// Like [`prefetch`](Self::prefetch), but issued from a background
    /// thread so compute never waits on it. Checking resident pages costs
    /// the kernel a page-table walk per call (tens of ms per token when done
    /// inline); off-thread, cold pages still arrive early and warm ones cost
    /// the decoder nothing. Requests are dropped when the queue is full.
    pub fn prefetch_async(&self, offset: u64, len: usize) {
        if offset >= self.len as u64 || len == 0 {
            return;
        }
        let len = len.min(self.len - offset as usize);
        // SAFETY: offset < len, so the start stays inside the mapping. The
        // address travels as an integer; a request outliving its mapping
        // only advises the kernel about memory it then skips or re-reads.
        let start = unsafe { self.ptr.add(offset as usize) } as usize;
        let _ = prefetcher().try_send((start, len));
    }

    /// Prefetch an absolute pointer range belonging to a live mapping.
    /// Kept as a free entry point so workers can call it without holding
    /// the `MappedFile` (the pointer stays valid for the map's lifetime).
    #[inline]
    pub fn prefetch_ptr(ptr: *const u8, len: usize) {
        prefetch_range(ptr, len);
    }

    #[cfg(windows)]
    fn map(file: &File, len: usize) -> io::Result<Self> {
        use std::os::windows::io::AsRawHandle;
        const PAGE_READONLY: u32 = 0x02;
        const FILE_MAP_READ: u32 = 0x0004;
        extern "system" {
            fn CreateFileMappingW(
                file: *mut core::ffi::c_void,
                attrs: *const u8,
                protect: u32,
                max_high: u32,
                max_low: u32,
                name: *const u16,
            ) -> *mut core::ffi::c_void;
            fn MapViewOfFile(
                mapping: *mut core::ffi::c_void,
                access: u32,
                off_high: u32,
                off_low: u32,
                bytes: usize,
            ) -> *mut core::ffi::c_void;
            fn CloseHandle(handle: *mut core::ffi::c_void) -> i32;
        }
        // SAFETY: `file` is a live handle; the returned mapping/view are
        // checked for null before use and released in `Drop`.
        unsafe {
            let mapping = CreateFileMappingW(
                file.as_raw_handle(),
                std::ptr::null(),
                PAGE_READONLY,
                0,
                0,
                std::ptr::null(),
            );
            if mapping.is_null() {
                return Err(io::Error::last_os_error());
            }
            let view = MapViewOfFile(mapping, FILE_MAP_READ, 0, 0, len);
            if view.is_null() {
                let err = io::Error::last_os_error();
                CloseHandle(mapping);
                return Err(err);
            }
            Ok(Self {
                ptr: view as *const u8,
                len,
                mapping_handle: mapping,
            })
        }
    }

    #[cfg(unix)]
    fn map(file: &File, len: usize) -> io::Result<Self> {
        use std::os::unix::io::AsRawFd;
        const PROT_READ: i32 = 1;
        const MAP_PRIVATE: i32 = 2;
        extern "C" {
            fn mmap(
                addr: *mut core::ffi::c_void,
                len: usize,
                prot: i32,
                flags: i32,
                fd: i32,
                offset: i64,
            ) -> *mut core::ffi::c_void;
        }
        // SAFETY: read-only private mapping of a valid fd; result checked
        // against MAP_FAILED ((void*)-1) before use.
        unsafe {
            let ptr = mmap(
                std::ptr::null_mut(),
                len,
                PROT_READ,
                MAP_PRIVATE,
                file.as_raw_fd(),
                0,
            );
            if ptr as isize == -1 {
                return Err(io::Error::last_os_error());
            }
            Ok(Self {
                ptr: ptr as *const u8,
                len,
            })
        }
    }

    #[cfg(not(any(windows, unix)))]
    fn map(_file: &File, _len: usize) -> io::Result<Self> {
        Err(io::Error::new(
            io::ErrorKind::Unsupported,
            "file mapping unsupported on this platform",
        ))
    }
}

/// The one background prefetch thread, started on first use.
fn prefetcher() -> &'static std::sync::mpsc::SyncSender<(usize, usize)> {
    static QUEUE: std::sync::OnceLock<std::sync::mpsc::SyncSender<(usize, usize)>> =
        std::sync::OnceLock::new();
    QUEUE.get_or_init(|| {
        let (tx, rx) = std::sync::mpsc::sync_channel::<(usize, usize)>(64);
        let _ = std::thread::Builder::new()
            .name("rend-prefetch".into())
            .spawn(move || {
                for (start, len) in rx {
                    // Ranges are split so one huge hint can't delay the next.
                    let mut done = 0;
                    while done < len {
                        let step = (len - done).min(8 << 20);
                        prefetch_range((start + done) as *const u8, step);
                        done += step;
                    }
                }
            });
        tx
    })
}

#[cfg(windows)]
#[inline]
fn prefetch_range(ptr: *const u8, len: usize) {
    if len == 0 {
        return;
    }
    #[repr(C)]
    struct Range {
        va: *mut core::ffi::c_void,
        bytes: usize,
    }
    extern "system" {
        fn PrefetchVirtualMemory(
            process: *mut core::ffi::c_void,
            count: usize,
            entries: *const Range,
            flags: u32,
        ) -> i32;
        fn GetCurrentProcess() -> *mut core::ffi::c_void;
    }
    let entry = Range {
        va: ptr as *mut core::ffi::c_void,
        bytes: len,
    };
    // SAFETY: `entry` is a valid range descriptor; the call is advisory and
    // safe for any address (invalid ranges are skipped by the kernel).
    unsafe {
        PrefetchVirtualMemory(GetCurrentProcess(), 1, &entry, 0);
    }
}

#[cfg(unix)]
#[inline]
fn prefetch_range(ptr: *const u8, len: usize) {
    if len == 0 {
        return;
    }
    const MADV_WILLNEED: i32 = 3;
    extern "C" {
        fn madvise(addr: *mut core::ffi::c_void, len: usize, advice: i32) -> i32;
    }
    // SAFETY: advisory hint over a live mapping; errors are ignored.
    unsafe {
        madvise(ptr as *mut core::ffi::c_void, len, MADV_WILLNEED);
    }
}

#[cfg(not(any(windows, unix)))]
#[inline]
fn prefetch_range(_ptr: *const u8, _len: usize) {}

impl Drop for MappedFile {
    fn drop(&mut self) {
        #[cfg(windows)]
        // SAFETY: both handles came from a successful `map`.
        unsafe {
            extern "system" {
                fn UnmapViewOfFile(ptr: *const core::ffi::c_void) -> i32;
                fn CloseHandle(handle: *mut core::ffi::c_void) -> i32;
            }
            UnmapViewOfFile(self.ptr as *const core::ffi::c_void);
            CloseHandle(self.mapping_handle);
        }
        #[cfg(unix)]
        // SAFETY: `ptr`/`len` are the live mapping created in `map`.
        unsafe {
            extern "C" {
                fn munmap(addr: *mut core::ffi::c_void, len: usize) -> i32;
            }
            munmap(self.ptr as *mut core::ffi::c_void, self.len);
        }
        #[cfg(not(any(windows, unix)))]
        {
            let _ = self.ptr;
        }
    }
}
