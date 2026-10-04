//! Offline design-partner license check.
//!
//! The issuer secret never lives in this crate. A 32-byte Ed25519 public key
//! is read from a local trust file. Storing an envelope does not grant access.
use ed25519_dalek::{Signature, Verifier, VerifyingKey};
use std::fs;
use std::io;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

const HEADER: &str = "REND-LICENSE-V1";
const MAX_LICENSE_BYTES: usize = 16 * 1024;
const MAX_REVOCATION_BYTES: usize = 64 * 1024;
const FEATURES: [&str; 4] = ["boost", "genperf", "local-ai", "proof"];

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Entitlement {
    pub licensee: String,
    pub features: Vec<String>,
    pub not_before: u64,
    pub not_after: u64,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Report {
    None,
    Unverified,
    TrustError,
    RevocationError,
    Invalid,
    NotYetValid { not_before: u64 },
    Expired { not_after: u64 },
    Revoked,
    Verified(Entitlement),
}

impl Report {
    pub fn grants_entitlement(&self) -> bool {
        matches!(self, Self::Verified(_))
    }

    pub fn summary(&self) -> String {
        match self {
            Self::None => "NONE: no local license file".into(),
            Self::Unverified => "UNVERIFIED: license file is stored, but no issuer public key is provisioned. Import does not grant entitlement.".into(),
            Self::TrustError => "TRUST_ERROR: issuer public key must be a regular file with a 32-byte Ed25519 key. No entitlement granted.".into(),
            Self::RevocationError => "REVOCATION_ERROR: local revocation list is unreadable or malformed. No entitlement granted.".into(),
            Self::Invalid => "INVALID: license envelope or signature was rejected. No entitlement granted.".into(),
            Self::NotYetValid { not_before } => format!("NOT_YET_VALID: license starts at unix {not_before}. No entitlement granted."),
            Self::Expired { not_after } => format!("EXPIRED: license ended at unix {not_after}. No entitlement granted."),
            Self::Revoked => "REVOKED: license is on the local revocation list. No entitlement granted.".into(),
            Self::Verified(entitlement) => format!(
                "VERIFIED: local signature accepted for {} with features {} until unix {}. This is not payment, terms approval, or a released product gate.",
                entitlement.licensee,
                entitlement.features.join(","),
                entitlement.not_after
            ),
        }
    }
}

pub fn trust_path() -> PathBuf {
    std::env::var_os("REND_LICENSE_TRUST")
        .map(PathBuf::from)
        .unwrap_or_else(|| crate::paths::config_dir().join("issuer.pub"))
}

pub fn revocation_path() -> PathBuf {
    std::env::var_os("REND_LICENSE_REVOCATIONS")
        .map(PathBuf::from)
        .unwrap_or_else(|| crate::paths::config_dir().join("revocations.txt"))
}

pub fn unix_now() -> Option<u64> {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .ok()
        .map(|duration| duration.as_secs())
}

/// Stores a canonical envelope. The write does not consult the trust anchor.
pub fn import_envelope(source: &Path, destination: &Path) -> io::Result<()> {
    let text = read_text_file(source, MAX_LICENSE_BYTES)?;
    parse_envelope(&text).map_err(|error| io::Error::new(io::ErrorKind::InvalidData, error))?;
    if let Some(parent) = destination.parent() {
        fs::create_dir_all(parent)?;
    }
    if destination.exists() {
        let meta = fs::symlink_metadata(destination)?;
        if !meta.file_type().is_file() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "license destination must be a regular file",
            ));
        }
    }
    fs::write(destination, text)
}

pub fn status(license_path: &Path) -> String {
    describe(license_path, &trust_path(), &revocation_path(), unix_now()).summary()
}

pub fn describe(
    license_path: &Path,
    trust_path: &Path,
    revocation_path: &Path,
    now_unix: Option<u64>,
) -> Report {
    if !license_path.exists() {
        return Report::None;
    }
    let text = match read_text_file(license_path, MAX_LICENSE_BYTES) {
        Ok(text) => text,
        Err(_) => return Report::Invalid,
    };
    let parsed = match parse_envelope(&text) {
        Ok(parsed) => parsed,
        Err(_) => return Report::Invalid,
    };
    let trust = match read_trust(trust_path) {
        Ok(trust) => trust,
        Err(TrustRead::Missing) => return Report::Unverified,
        Err(TrustRead::Rejected) => return Report::TrustError,
    };
    if trust
        .verify(parsed.signed.as_bytes(), &parsed.signature)
        .is_err()
    {
        return Report::Invalid;
    }
    match read_revocations(revocation_path) {
        Ok(revocations) => {
            if revocations
                .signatures
                .iter()
                .any(|item| item == &parsed.signature_hex)
                || revocations
                    .licensees
                    .iter()
                    .any(|item| item == &parsed.entitlement.licensee)
            {
                return Report::Revoked;
            }
        }
        Err(RevocationRead::Missing) => {}
        Err(RevocationRead::Rejected) => return Report::RevocationError,
    }
    let Some(now_unix) = now_unix else {
        return Report::Invalid;
    };
    if now_unix < parsed.entitlement.not_before {
        return Report::NotYetValid {
            not_before: parsed.entitlement.not_before,
        };
    }
    if now_unix > parsed.entitlement.not_after {
        return Report::Expired {
            not_after: parsed.entitlement.not_after,
        };
    }
    Report::Verified(parsed.entitlement)
}

struct Parsed {
    entitlement: Entitlement,
    signed: String,
    signature: Signature,
    signature_hex: String,
}

fn parse_envelope(text: &str) -> Result<Parsed, String> {
    if text.len() > MAX_LICENSE_BYTES || text.contains('\r') || !text.is_ascii() {
        return Err("license envelope is not canonical ASCII".into());
    }
    let body = text.strip_suffix('\n').unwrap_or(text);
    let lines: Vec<&str> = body.split('\n').collect();
    if lines.len() != 7 || lines[0] != HEADER {
        return Err("license envelope must be the seven canonical lines".into());
    }
    let product = field(lines[1], "product")?;
    let licensee = field(lines[2], "licensee")?;
    let features = field(lines[3], "features")?;
    let not_before = decimal_field(lines[4], "not_before")?;
    let not_after = decimal_field(lines[5], "not_after")?;
    let signature_hex = field(lines[6], "signature")?;
    if product != "rend" {
        return Err("license product must be rend".into());
    }
    if !licensee_token(&licensee) {
        return Err("licensee must be a short ASCII token".into());
    }
    let features = parse_features(&features)?;
    if not_before > not_after {
        return Err("license window is reversed".into());
    }
    let signature_bytes = decode_hex_64(&signature_hex)?;
    let signature = Signature::from_slice(&signature_bytes)
        .map_err(|_| "license signature is not an Ed25519 signature".to_string())?;
    let signed = format!(
        "{HEADER}\nproduct=rend\nlicensee={licensee}\nfeatures={}\nnot_before={not_before}\nnot_after={not_after}\n",
        features.join(",")
    );
    Ok(Parsed {
        entitlement: Entitlement {
            licensee,
            features,
            not_before,
            not_after,
        },
        signed,
        signature,
        signature_hex,
    })
}

fn field(line: &str, name: &str) -> Result<String, String> {
    let prefix = format!("{name}=");
    line.strip_prefix(&prefix)
        .filter(|value| !value.is_empty() && !value.contains('='))
        .map(str::to_string)
        .ok_or_else(|| format!("missing {name}"))
}

fn decimal_field(line: &str, name: &str) -> Result<u64, String> {
    let text = field(line, name)?;
    if text.chars().any(|ch| !ch.is_ascii_digit()) {
        return Err(format!("{name} must be a decimal unix time"));
    }
    let value: u64 = text
        .parse()
        .map_err(|_| format!("{name} is out of range"))?;
    if text != value.to_string() {
        return Err(format!("{name} must not have leading zeros"));
    }
    Ok(value)
}

fn licensee_token(value: &str) -> bool {
    (1..=128).contains(&value.len())
        && value
            .chars()
            .all(|ch| ch.is_ascii_alphanumeric() || matches!(ch, '.' | '_' | '@' | '+' | '-'))
}

fn parse_features(text: &str) -> Result<Vec<String>, String> {
    let parts: Vec<&str> = text.split(',').collect();
    if parts.is_empty() || parts.len() > FEATURES.len() {
        return Err("license features are missing".into());
    }
    let mut previous = "";
    let mut features = Vec::with_capacity(parts.len());
    for part in parts {
        if !FEATURES.contains(&part) || part <= previous {
            return Err("license features must be a sorted unique known set".into());
        }
        previous = part;
        features.push(part.to_string());
    }
    Ok(features)
}

fn decode_hex_64(text: &str) -> Result<[u8; 64], String> {
    if text.len() != 128
        || !text
            .chars()
            .all(|ch| ch.is_ascii_hexdigit() && !ch.is_ascii_uppercase())
    {
        return Err("signature must be 128 lowercase hex characters".into());
    }
    let mut out = [0_u8; 64];
    for (index, byte) in out.iter_mut().enumerate() {
        *byte = u8::from_str_radix(&text[index * 2..index * 2 + 2], 16)
            .map_err(|_| "signature hex is invalid")?;
    }
    Ok(out)
}

enum TrustRead {
    Missing,
    Rejected,
}

fn read_trust(path: &Path) -> Result<VerifyingKey, TrustRead> {
    if !path.exists() {
        return Err(TrustRead::Missing);
    }
    let bytes = read_byte_file(path, 32).map_err(|_| TrustRead::Rejected)?;
    if bytes.len() != 32 {
        return Err(TrustRead::Rejected);
    }
    let mut key = [0_u8; 32];
    key.copy_from_slice(&bytes);
    VerifyingKey::from_bytes(&key).map_err(|_| TrustRead::Rejected)
}

struct Revocations {
    signatures: Vec<String>,
    licensees: Vec<String>,
}

enum RevocationRead {
    Missing,
    Rejected,
}

fn read_revocations(path: &Path) -> Result<Revocations, RevocationRead> {
    if !path.exists() {
        return Err(RevocationRead::Missing);
    }
    let text = read_text_file(path, MAX_REVOCATION_BYTES).map_err(|_| RevocationRead::Rejected)?;
    let mut revocations = Revocations {
        signatures: Vec::new(),
        licensees: Vec::new(),
    };
    for line in text.lines() {
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        if let Some(signature) = line.strip_prefix("sig:") {
            decode_hex_64(signature).map_err(|_| RevocationRead::Rejected)?;
            revocations.signatures.push(signature.to_string());
        } else if let Some(licensee) = line.strip_prefix("licensee:") {
            if !licensee_token(licensee) {
                return Err(RevocationRead::Rejected);
            }
            revocations.licensees.push(licensee.to_string());
        } else {
            return Err(RevocationRead::Rejected);
        }
    }
    Ok(revocations)
}

fn read_text_file(path: &Path, max_bytes: usize) -> io::Result<String> {
    let bytes = read_byte_file(path, max_bytes)?;
    String::from_utf8(bytes).map_err(|error| io::Error::new(io::ErrorKind::InvalidData, error))
}

fn read_byte_file(path: &Path, max_bytes: usize) -> io::Result<Vec<u8>> {
    let meta = fs::symlink_metadata(path)?;
    if !meta.file_type().is_file() || meta.len() > max_bytes as u64 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "expected a small regular file",
        ));
    }
    let bytes = fs::read(path)?;
    if bytes.len() > max_bytes {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "file exceeds the read limit",
        ));
    }
    Ok(bytes)
}

#[cfg(test)]
mod tests {
    use super::*;
    use ed25519_dalek::{Signer, SigningKey};

    fn temp_dir(name: &str) -> PathBuf {
        let path = std::env::temp_dir().join(format!(
            "rend-license-{name}-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        fs::create_dir_all(&path).unwrap();
        path
    }

    fn issue(
        licensee: &str,
        features: &str,
        not_before: u64,
        not_after: u64,
    ) -> (String, [u8; 32]) {
        let signing = SigningKey::from_bytes(&[
            7, 7, 7, 7, 8, 8, 8, 8, 9, 9, 9, 9, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15,
            16, 17, 18, 19, 20,
        ]);
        let signed = format!(
            "{HEADER}\nproduct=rend\nlicensee={licensee}\nfeatures={features}\nnot_before={not_before}\nnot_after={not_after}\n"
        );
        let signature = signing.sign(signed.as_bytes());
        let signature_hex: String = signature
            .to_bytes()
            .iter()
            .map(|byte| format!("{byte:02x}"))
            .collect();
        let text = format!("{signed}signature={signature_hex}\n");
        (text, signing.verifying_key().to_bytes())
    }

    fn write_trust(dir: &Path, key: &[u8; 32]) -> PathBuf {
        let path = dir.join("issuer.pub");
        fs::write(&path, key).unwrap();
        path
    }

    #[test]
    fn valid_signature_grants_only_inside_the_window() {
        let dir = temp_dir("valid");
        let (text, public) = issue("partner@lab", "local-ai,proof", 100, 200);
        let license = dir.join("entitlement.license");
        fs::write(&license, &text).unwrap();
        let trust = write_trust(&dir, &public);
        let revocations = dir.join("revocations.txt");
        let report = describe(&license, &trust, &revocations, Some(150));
        assert!(report.grants_entitlement(), "{}", report.summary());
        assert!(matches!(report, Report::Verified(_)));
        assert!(describe(&license, &trust, &revocations, Some(100)).grants_entitlement());
        assert!(matches!(
            describe(&license, &trust, &revocations, Some(99)),
            Report::NotYetValid { not_before: 100 }
        ));
        assert!(matches!(
            describe(&license, &trust, &revocations, Some(201)),
            Report::Expired { not_after: 200 }
        ));
        assert!(!describe(&license, &trust, &revocations, None).grants_entitlement());
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn import_without_trust_anchor_does_not_grant() {
        let dir = temp_dir("import");
        let (text, _public) = issue("pilot", "proof", 1, 9);
        let source = dir.join("incoming.license");
        let stored = dir.join("entitlement.license");
        fs::write(&source, text).unwrap();
        import_envelope(&source, &stored).unwrap();
        let report = describe(
            &stored,
            &dir.join("missing.pub"),
            &dir.join("none.txt"),
            Some(5),
        );
        assert_eq!(report, Report::Unverified);
        assert!(!report.grants_entitlement());
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn tamper_wrong_key_and_unknown_feature_are_rejected() {
        let dir = temp_dir("tamper");
        let (mut text, public) = issue("pilot", "boost,genperf", 10, 20);
        let trust = write_trust(&dir, &public);
        let license = dir.join("entitlement.license");
        let revocations = dir.join("revocations.txt");
        text.replace_range(
            text.find("pilot").unwrap()..text.find("pilot").unwrap() + 5,
            "other",
        );
        fs::write(&license, &text).unwrap();
        assert_eq!(
            describe(&license, &trust, &revocations, Some(15)),
            Report::Invalid
        );
        let (text, _public) = issue("pilot", "boost,genperf", 10, 20);
        fs::write(&license, &text).unwrap();
        let other = SigningKey::from_bytes(&[3_u8; 32])
            .verifying_key()
            .to_bytes();
        let wrong = write_trust(&dir, &other);
        assert_eq!(
            describe(&license, &wrong, &revocations, Some(15)),
            Report::Invalid
        );
        fs::write(dir.join("bad.license"), "REND-LICENSE-V1\nproduct=rend\nlicensee=pilot\nfeatures=chat\nnot_before=10\nnot_after=20\nsignature=ab\n").unwrap();
        assert!(import_envelope(&dir.join("bad.license"), &dir.join("out.license")).is_err());
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn revocation_list_blocks_a_valid_signature() {
        let dir = temp_dir("revoke");
        let (text, public) = issue("pilot", "proof", 10, 30);
        let license = dir.join("entitlement.license");
        fs::write(&license, &text).unwrap();
        let trust = write_trust(&dir, &public);
        let parsed = parse_envelope(&text).unwrap();
        let revocations = dir.join("revocations.txt");
        fs::write(
            &revocations,
            format!("# local list\nsig:{}\n", parsed.signature_hex),
        )
        .unwrap();
        assert_eq!(
            describe(&license, &trust, &revocations, Some(15)),
            Report::Revoked
        );
        fs::write(&revocations, "licensee:pilot\n").unwrap();
        assert_eq!(
            describe(&license, &trust, &revocations, Some(15)),
            Report::Revoked
        );
        fs::write(&revocations, "drop-everything\n").unwrap();
        assert_eq!(
            describe(&license, &trust, &revocations, Some(15)),
            Report::RevocationError
        );
        fs::remove_dir_all(dir).unwrap();
    }

    #[cfg(unix)]
    #[test]
    fn symlinked_trust_anchor_is_not_accepted() {
        use std::os::unix::fs::symlink;
        let dir = temp_dir("link");
        let (text, public) = issue("pilot", "proof", 1, 50);
        let license = dir.join("entitlement.license");
        fs::write(&license, text).unwrap();
        let real = write_trust(&dir, &public);
        let linked = dir.join("linked.pub");
        symlink(&real, &linked).unwrap();
        assert_eq!(
            describe(&license, &linked, &dir.join("none.txt"), Some(10)),
            Report::TrustError
        );
        fs::remove_dir_all(dir).unwrap();
    }
}
