use std::fs;
use std::io;
use std::path::Path;

/// Import preserves a local file but does not grant access. Signature
/// verification needs a provisioned issuer key before a paid release.
pub fn import_unverified(source: &Path, destination: &Path) -> io::Result<()> {
    let text = fs::read_to_string(source)?;
    if text.len() > 16 * 1024 || !text.starts_with("REND-LICENSE-V1\n") {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "unsupported license envelope",
        ));
    }
    if let Some(parent) = destination.parent() {
        fs::create_dir_all(parent)?;
    }
    fs::write(destination, text)
}
pub fn status(path: &Path) -> &'static str {
    if path.exists() {
        "UNVERIFIED: license file imported, but issuer signature validation is not configured"
    } else {
        "NONE: no local license file"
    }
}
