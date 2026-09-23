use std::fs::File;
use std::io::{self, Read};
use std::path::Path;

/// Checks only the fixed GGUF header, before passing the file to the engine.
/// A matching header does not authenticate the model or validate its tensors.
pub fn check_gguf_header(path: &Path) -> io::Result<u32> {
    let mut file = File::open(path)?;
    if !file.metadata()?.is_file() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "GGUF model must be a regular file",
        ));
    }
    let mut header = [0_u8; 24];
    file.read_exact(&mut header)?;
    if &header[..4] != b"GGUF" {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "not a GGUF header",
        ));
    }
    let version = u32::from_le_bytes(header[4..8].try_into().expect("fixed header"));
    if !(2..=3).contains(&version) {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("unsupported GGUF version {version}"),
        ));
    }
    Ok(version)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_extension_only_and_truncated_gguf() {
        let path =
            std::env::temp_dir().join(format!("rend-model-header-{}.gguf", std::process::id()));
        std::fs::write(&path, b"not really a model file").unwrap();
        assert!(check_gguf_header(&path).is_err());
        let mut header = [0_u8; 24];
        header[..4].copy_from_slice(b"GGUF");
        header[4..8].copy_from_slice(&3_u32.to_le_bytes());
        std::fs::write(&path, header).unwrap();
        assert_eq!(check_gguf_header(&path).unwrap(), 3);
        std::fs::remove_file(path).unwrap();
    }
}
