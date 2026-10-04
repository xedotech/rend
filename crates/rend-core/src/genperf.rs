#[cfg(target_os = "linux")]
use std::fs::File;
use std::io;
use std::path::Path;

/// Light advisory hint used by Silent OS Boost. It does not wait for pages
/// to become resident and is not the GenPerf launch path.
#[cfg(target_os = "linux")]
pub fn advise(path: &Path) -> io::Result<()> {
    let file = open_regular(path)?;
    fadvise(&file, 2)?;
    fadvise(&file, 3)?;
    Ok(())
}

/// GenPerf prefetch: `posix_fadvise(SEQUENTIAL|WILLNEED)`, `readahead`, then a
/// single-buffer read so the launch returns after the pages are cached.
/// The buffer is dropped. This does not change a viewport or a CPU encode.
#[cfg(target_os = "linux")]
pub fn prefetch(path: &Path) -> io::Result<()> {
    let mut file = open_regular(path)?;
    let len = file.metadata()?.len();
    fadvise(&file, 2)?;
    fadvise(&file, 3)?;
    if len == 0 {
        return Ok(());
    }
    if len > 1024 * 1024 * 1024 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "GenPerf prefetch refuses a file larger than 1 GiB",
        ));
    }
    readahead_file(&file, len)?;
    let mut buffer = vec![0_u8; 1024 * 1024];
    loop {
        let n = std::io::Read::read(&mut file, &mut buffer)?;
        if n == 0 {
            break;
        }
    }
    Ok(())
}

#[cfg(target_os = "linux")]
fn open_regular(path: &Path) -> io::Result<File> {
    let meta = std::fs::symlink_metadata(path)?;
    if !meta.file_type().is_file() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "expected a regular file",
        ));
    }
    File::open(path)
}

#[cfg(target_os = "linux")]
fn fadvise(file: &File, advice: i32) -> io::Result<()> {
    use std::os::fd::AsRawFd;
    extern "C" {
        fn posix_fadvise(fd: i32, offset: i64, len: i64, advice: i32) -> i32;
    }
    let code = unsafe { posix_fadvise(file.as_raw_fd(), 0, 0, advice) };
    if code == 0 {
        Ok(())
    } else {
        Err(io::Error::from_raw_os_error(code))
    }
}

#[cfg(target_os = "linux")]
fn readahead_file(file: &File, len: u64) -> io::Result<()> {
    use std::os::fd::AsRawFd;
    extern "C" {
        fn readahead(fd: i32, offset: i64, count: usize) -> isize;
    }
    let mut offset = 0_u64;
    while offset < len {
        let count = ((len - offset) as usize).min(1024 * 1024);
        let rc = unsafe { readahead(file.as_raw_fd(), offset as i64, count) };
        if rc < 0 {
            return Err(io::Error::last_os_error());
        }
        offset += count as u64;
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

#[cfg(not(target_os = "linux"))]
pub fn prefetch(_path: &Path) -> io::Result<()> {
    Err(io::Error::new(
        io::ErrorKind::Unsupported,
        "advisory prefetch is not implemented on this platform",
    ))
}

pub fn advise_dir(dir: &Path, max_files: usize) -> io::Result<usize> {
    prefetch_dir(dir, max_files)
}

/// Prefetch regular files under `dir`. Symlinks are skipped. Subdirectories
/// are walked. `max_files` bounds the walk.
pub fn prefetch_dir(dir: &Path, max_files: usize) -> io::Result<usize> {
    let mut count = 0;
    let mut pending = vec![dir.to_path_buf()];
    while let Some(current) = pending.pop() {
        let meta = std::fs::symlink_metadata(&current)?;
        if meta.file_type().is_symlink() {
            continue;
        }
        if meta.is_dir() {
            for entry in std::fs::read_dir(&current)? {
                if count >= max_files {
                    return Ok(count);
                }
                let entry = entry?;
                let kind = std::fs::symlink_metadata(entry.path())?;
                if kind.file_type().is_symlink() {
                    continue;
                }
                if kind.is_dir() {
                    pending.push(entry.path());
                } else if kind.is_file() {
                    prefetch(&entry.path())?;
                    count += 1;
                    if count >= max_files {
                        return Ok(count);
                    }
                }
            }
        } else if meta.is_file() {
            prefetch(&current)?;
            count += 1;
        }
    }
    Ok(count)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_dir(name: &str) -> std::path::PathBuf {
        let path = std::env::temp_dir().join(format!(
            "rend-genperf-{name}-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&path).unwrap();
        path
    }

    #[test]
    fn prefetch_makes_a_regular_file_readable() {
        let dir = temp_dir("file");
        let file = dir.join("part.bin");
        std::fs::write(&file, vec![7_u8; 256 * 1024]).unwrap();
        prefetch(&file).unwrap();
        let mut check = std::fs::File::open(&file).unwrap();
        let mut byte = [0_u8; 1];
        std::io::Read::read_exact(&mut check, &mut byte).unwrap();
        assert_eq!(byte[0], 7);
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn directory_prefetch_skips_symlinks_and_counts_files() {
        let dir = temp_dir("tree");
        std::fs::write(dir.join("a.bin"), vec![1_u8; 1024]).unwrap();
        let nested = dir.join("parts");
        std::fs::create_dir(&nested).unwrap();
        std::fs::write(nested.join("b.bin"), vec![2_u8; 1024]).unwrap();
        #[cfg(unix)]
        {
            std::os::unix::fs::symlink(dir.join("a.bin"), dir.join("link.bin")).unwrap();
        }
        let count = prefetch_dir(&dir, 8).unwrap();
        assert_eq!(count, 2);
        std::fs::remove_dir_all(dir).unwrap();
    }
}
