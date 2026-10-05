pub mod budget;
pub mod cool_scheduler;
pub mod diagnose;
pub mod genperf;
pub mod gguf_bpe;
pub mod gguf_index;
pub mod license;
pub mod mmap;
pub mod models;
pub mod paths;
pub mod power;
pub mod proof;
pub mod quant_window;
pub mod qwen_window;
pub mod residency;
pub mod silent_boost;

// A real in-process GGUF decoder is a release prerequisite for this feature.
// Fail closed rather than allowing a lean build to be labeled `-gguf`.
#[cfg(feature = "gguf")]
compile_error!("gguf feature is not implemented: do not label or ship this build as GGUF-enabled");
