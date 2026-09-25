#[cfg(target_os = "linux")]
use std::fs::File;
use std::io;
use std::path::Path;

/// Advisory page-cache warming. It cannot accelerate CPU-bound phases.
#[cfg(target_os = "linux")]
pub fn advise(path: &Path) -> io::Result<()> {
    use std::os::fd::AsRawFd;
    use std::os::raw::c_int;
    extern "C" {
        fn posix_fadvise(fd: c_int, offset: i64, len: i64, advice: c_int) -> c_int;
    }
    let file = File::open(path)?;
    if !file.metadata()?.is_file() {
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
    Ok(())
}
#[cfg(not(target_os = "linux"))]
pub fn advise(_path: &Path) -> io::Result<()> {
    Err(io::Error::new(
        io::ErrorKind::Unsupported,
        "advisory prefetch is not implemented on this platform",
    ))
}

pub fn advise_dir(dir: &Path, max_files: usize) -> io::Result<usize> {
    let mut count = 0;
    for entry in std::fs::read_dir(dir)? {
        if count >= max_files {
            break;
        }
        let entry = entry?;
        if entry.file_type()?.is_file() {
            advise(&entry.path())?;
            count += 1;
        }
    }
    Ok(count)
}
