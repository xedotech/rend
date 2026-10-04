//! Model files on this PC, what each can run on, and where the external
//! engine is.

use rend_core::gguf_index::{self, MetadataScalar};
use rend_core::models;
use std::fs;
use std::path::{Path, PathBuf};

#[derive(Clone, Debug, PartialEq)]
pub enum ModelKind {
    Model {
        architecture: String,
        quant: Option<String>,
    },
    Invalid(String),
}

impl ModelKind {
    /// Rend's own engine decodes Qwen2- and Qwen3-architecture models only.
    pub fn runs_in_rend(&self) -> bool {
        matches!(self, ModelKind::Model { architecture, .. } if architecture == "qwen2" || architecture == "qwen3")
    }

    pub fn is_model(&self) -> bool {
        matches!(self, ModelKind::Model { .. })
    }

    /// "Qwen2 · Q3_K_M", or the reason the file can't run.
    pub fn describe(&self) -> String {
        match self {
            ModelKind::Model {
                architecture,
                quant,
            } => {
                let mut name = architecture.clone();
                if let Some(first) = name.get(..1) {
                    name = first.to_uppercase() + &name[1..];
                }
                match quant {
                    Some(quant) => format!("{name} · {quant}"),
                    None => name,
                }
            }
            ModelKind::Invalid(reason) => reason.clone(),
        }
    }
}

#[derive(Clone, Debug)]
pub struct ModelEntry {
    pub path: PathBuf,
    pub name: String,
    pub bytes: u64,
    pub kind: ModelKind,
}

/// Reads the fixed header and tensor directory. It does not load weights.
pub fn inspect(path: &Path) -> ModelKind {
    if models::check_gguf_header(path).is_err() {
        return ModelKind::Invalid("Not a model file: its header isn't GGUF".into());
    }
    match gguf_index::read_index(path) {
        Ok(index) => ModelKind::Model {
            quant: index
                .metadata_scalars
                .get("general.file_type")
                .and_then(file_type_name)
                .map(str::to_owned),
            architecture: index.architecture,
        },
        Err(error) => ModelKind::Invalid(format!("Couldn't read the model's index: {error}")),
    }
}

/// llama.cpp's `general.file_type` codes for common quantizations.
fn file_type_name(value: &MetadataScalar) -> Option<&'static str> {
    let code = match value {
        MetadataScalar::Unsigned(v) => *v,
        MetadataScalar::Signed(v) => u64::try_from(*v).ok()?,
        _ => return None,
    };
    Some(match code {
        0 => "F32",
        1 => "F16",
        2 => "Q4_0",
        3 => "Q4_1",
        7 => "Q8_0",
        8 => "Q5_0",
        9 => "Q5_1",
        10 => "Q2_K",
        11 => "Q3_K_S",
        12 => "Q3_K_M",
        13 => "Q3_K_L",
        14 => "Q4_K_S",
        15 => "Q4_K_M",
        16 => "Q5_K_S",
        17 => "Q5_K_M",
        18 => "Q6_K",
        19 => "IQ2_XXS",
        20 => "IQ2_XS",
        21 => "Q2_K_S",
        22 => "IQ3_XS",
        23 => "IQ3_XXS",
        24 => "IQ1_S",
        25 => "IQ4_NL",
        26 => "IQ3_S",
        27 => "IQ3_M",
        28 => "IQ2_S",
        29 => "IQ2_M",
        30 => "IQ4_XS",
        31 => "IQ1_M",
        32 => "BF16",
        _ => return None,
    })
}

/// Every `.gguf` file directly inside `dir`, sorted by name.
pub fn scan(dir: &Path) -> Vec<ModelEntry> {
    let Ok(entries) = fs::read_dir(dir) else {
        return Vec::new();
    };
    let mut found: Vec<ModelEntry> = entries
        .flatten()
        .filter(|entry| entry.file_type().is_ok_and(|t| t.is_file()))
        .filter(|entry| {
            entry
                .path()
                .extension()
                .and_then(|e| e.to_str())
                .is_some_and(|e| e.eq_ignore_ascii_case("gguf"))
        })
        .map(|entry| {
            let path = entry.path();
            ModelEntry {
                name: entry.file_name().to_string_lossy().into_owned(),
                bytes: entry.metadata().map(|m| m.len()).unwrap_or(0),
                kind: inspect(&path),
                path,
            }
        })
        .collect();
    found.sort_by_key(|entry| entry.name.to_lowercase());
    found
}

/// The external llama.cpp engine: a file chosen in Settings, then
/// `REND_LLAMA_CLI`, then (on Windows) the verified download or `sidecar/`.
/// The CLI errors on a missing `REND_LLAMA_CLI` file; here the env path is
/// skipped and the snapshot marks it stale so the UI can say so.
pub fn external_engine(chosen: &str) -> Option<PathBuf> {
    external_engine_source(chosen).map(|(path, _)| path)
}

/// Same lookup as `external_engine`, plus which source the path came
/// from: "chosen", "env", or "bundled".
pub fn external_engine_source(chosen: &str) -> Option<(PathBuf, &'static str)> {
    if !chosen.is_empty() && Path::new(chosen).is_file() {
        return Some((PathBuf::from(chosen), "chosen"));
    }
    if let Some(path) = std::env::var_os("REND_LLAMA_CLI").map(PathBuf::from) {
        if path.is_file() {
            return Some((path, "env"));
        }
    }
    #[cfg(windows)]
    {
        if crate::engine_download::is_installed() {
            return Some((crate::engine_download::installed_exe(), "bundled"));
        }
        let dir = std::env::current_exe().ok()?.parent()?.join("sidecar");
        for name in ["llama-completion.exe", "llama-cli.exe"] {
            if dir.join(name).is_file() {
                return Some((dir.join(name), "bundled"));
            }
        }
    }
    None
}

pub fn open_in_file_manager(path: &Path) -> std::io::Result<()> {
    let program = if cfg!(windows) {
        "explorer"
    } else if cfg!(target_os = "macos") {
        "open"
    } else {
        "xdg-open"
    };
    std::process::Command::new(program)
        .arg(path)
        .spawn()
        .map(|_| ())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn qwen2_and_qwen3_run_in_the_rend_engine() {
        let qwen = ModelKind::Model {
            architecture: "qwen2".into(),
            quant: Some("Q3_K_M".into()),
        };
        let qwen3 = ModelKind::Model {
            architecture: "qwen3".into(),
            quant: Some("Q3_K_M".into()),
        };
        let llama = ModelKind::Model {
            architecture: "llama".into(),
            quant: None,
        };
        assert!(qwen.runs_in_rend());
        assert!(qwen3.runs_in_rend());
        assert!(!llama.runs_in_rend());
        assert!(llama.is_model());
        assert_eq!(qwen.describe(), "Qwen2 · Q3_K_M");
        assert!(!ModelKind::Invalid("x".into()).runs_in_rend());
    }

    #[test]
    fn scanning_lists_gguf_files_and_flags_non_models() {
        let dir = std::env::temp_dir().join(format!("rend-library-{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        fs::write(dir.join("notes-backup.gguf"), b"not a model").unwrap();
        fs::write(dir.join("readme.txt"), b"ignored").unwrap();
        let found = scan(&dir);
        assert_eq!(found.len(), 1);
        assert_eq!(found[0].name, "notes-backup.gguf");
        assert!(
            matches!(found[0].kind, ModelKind::Invalid(ref r) if r.starts_with("Not a model file"))
        );
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn quantization_codes_are_named() {
        assert_eq!(
            file_type_name(&MetadataScalar::Unsigned(12)),
            Some("Q3_K_M")
        );
        assert_eq!(file_type_name(&MetadataScalar::Unsigned(999)), None);
        assert_eq!(file_type_name(&MetadataScalar::Bool(true)), None);
    }
}
