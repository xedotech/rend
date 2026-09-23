use std::env;
use std::path::PathBuf;

fn home() -> Option<PathBuf> {
    env::var_os("HOME").map(PathBuf::from)
}

pub fn data_dir() -> PathBuf {
    if let Some(path) = env::var_os("REND_DATA_DIR") {
        return PathBuf::from(path);
    }
    #[cfg(windows)]
    if let Some(path) = env::var_os("LOCALAPPDATA") {
        return PathBuf::from(path).join("Rend");
    }
    env::var_os("XDG_DATA_HOME")
        .map(PathBuf::from)
        .or_else(|| home().map(|p| p.join(".local/share")))
        .unwrap_or_else(env::temp_dir)
        .join("rend")
}

pub fn config_dir() -> PathBuf {
    #[cfg(windows)]
    if let Some(path) = env::var_os("APPDATA") {
        return PathBuf::from(path).join("Rend");
    }
    env::var_os("XDG_CONFIG_HOME")
        .map(PathBuf::from)
        .or_else(|| home().map(|p| p.join(".config")))
        .unwrap_or_else(env::temp_dir)
        .join("rend")
}

pub fn state_dir() -> PathBuf {
    env::var_os("XDG_RUNTIME_DIR")
        .map(PathBuf::from)
        .or_else(|| home().map(|p| p.join(".local/state")))
        .unwrap_or_else(env::temp_dir)
        .join("rend")
}

pub fn models_dir() -> PathBuf {
    env::var_os("REND_MODELS_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| data_dir().join("models"))
}
