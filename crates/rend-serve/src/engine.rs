//! Decode engines a node can serve. The production engine is Rend's own
//! row-window Qwen2 decoder; every job runs under its own hard
//! `BudgetTracker` sized to a calibrated envelope.

use rend_core::budget::{BudgetTracker, MemoryPlane};
use rend_core::gguf_bpe::GgufBpe;
use rend_core::gguf_index::Index;
use rend_core::quant_window::WindowModel;
use rend_core::qwen_window::{self, QwenConfig};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

#[derive(Clone, Debug)]
pub struct Message {
    pub role: String,
    pub content: String,
}

pub struct Generation {
    pub prompt_tokens: usize,
    pub completion_tokens: usize,
    pub finish_reason: &'static str,
    /// Peak of the job's own reservations (not process RSS).
    pub owner_peak: u64,
}

pub trait Engine: Send + Sync {
    fn model_id(&self) -> &str;
    fn model_bytes(&self) -> u64;
    fn context(&self) -> usize;
    fn sampling(&self) -> &'static str;
    fn encode(&self, messages: &[Message]) -> Result<Vec<u32>, String>;
    /// Hard reservation a job needs for `prompt + max_new` positions.
    fn envelope_bytes(&self, prompt_tokens: usize, max_new: usize) -> u64;
    /// Streams text through `on_text`; returning false cancels the job.
    fn generate(
        &self,
        prompt: &[u32],
        max_new: usize,
        budget: &BudgetTracker,
        cancel: &AtomicBool,
        on_text: &mut dyn FnMut(&str) -> bool,
    ) -> Result<Generation, String>;
}

/// Rend's GGUF-native Qwen2 path: shared index and tokenizer, one file
/// handle per job, greedy decoding matched to the pinned reference engine.
pub struct QwenEngine {
    path: PathBuf,
    id: String,
    index: Arc<Index>,
    tokenizer: GgufBpe,
    config: QwenConfig,
    /// Calibrated non-KV working set of one job, with margin.
    base_bytes: u64,
}

impl QwenEngine {
    pub fn load(path: &Path) -> Result<Self, String> {
        let model = WindowModel::open(path)?;
        let index = model.shared_index();
        let config = QwenConfig::from_index(&index)?;
        let tokenizer = GgufBpe::load(&index, path)?;
        let id = path
            .file_stem()
            .map(|s| s.to_string_lossy().into_owned())
            .unwrap_or_else(|| "model".into());
        let mut engine = Self {
            path: path.to_path_buf(),
            id,
            index,
            tokenizer,
            config,
            base_bytes: 0,
        };
        engine.base_bytes = engine.calibrate()?;
        Ok(engine)
    }

    fn kv_bytes_per_position(&self) -> u64 {
        // K and V, f16, every layer.
        (self.config.layers * self.config.kv_width() * 2 * 2) as u64
    }

    /// Runs two real positions under a generous budget and measures the
    /// owner peak, so envelopes come from this model, not a guess.
    fn calibrate(&self) -> Result<u64, String> {
        let probe = BudgetTracker::new(MemoryPlane::Dram, 1 << 30).map_err(|e| format!("{e:?}"))?;
        let mut model = WindowModel::open_shared(&self.path, Arc::clone(&self.index))?;
        model.set_reference_activation_rounding(true);
        let cancel = AtomicBool::new(false);
        qwen_window::generate_greedy(&mut model, &[0], 2, &probe, &cancel)?;
        let base = probe
            .peak()
            .saturating_sub(2 * self.kv_bytes_per_position());
        Ok(base + base / 4 + 256 * 1024)
    }

    pub fn base_bytes(&self) -> u64 {
        self.base_bytes
    }
}

impl Engine for QwenEngine {
    fn model_id(&self) -> &str {
        &self.id
    }
    fn model_bytes(&self) -> u64 {
        self.index.file_bytes
    }
    fn context(&self) -> usize {
        self.config.context
    }
    fn sampling(&self) -> &'static str {
        "greedy"
    }
    fn encode(&self, messages: &[Message]) -> Result<Vec<u32>, String> {
        let mut text = String::new();
        for m in messages {
            let role = match m.role.as_str() {
                "system" | "user" | "assistant" => m.role.as_str(),
                other => return Err(format!("unsupported message role '{other}'")),
            };
            text.push_str(&format!("<|im_start|>{role}\n{}<|im_end|>\n", m.content));
        }
        text.push_str("<|im_start|>assistant\n");
        self.tokenizer.encode(&text)
    }
    fn envelope_bytes(&self, prompt_tokens: usize, max_new: usize) -> u64 {
        self.base_bytes + self.kv_bytes_per_position() * (prompt_tokens + max_new) as u64
    }
    fn generate(
        &self,
        prompt: &[u32],
        max_new: usize,
        budget: &BudgetTracker,
        cancel: &AtomicBool,
        on_text: &mut dyn FnMut(&str) -> bool,
    ) -> Result<Generation, String> {
        let mut model = WindowModel::open_shared(&self.path, Arc::clone(&self.index))?;
        model.set_reference_activation_rounding(true);
        let ids: Vec<usize> = prompt.iter().map(|&id| id as usize).collect();
        let eos = self.config.eos_token_id;
        let mut pending = Vec::new();
        let result =
            qwen_window::generate_greedy_with(&mut model, &ids, max_new, budget, cancel, |id| {
                if Some(id) == eos {
                    return Ok(());
                }
                let id = u32::try_from(id).map_err(|_| "generated token ID too large")?;
                if self.tokenizer.is_padding(id) {
                    return Err(format!("model selected padded token ID {id}"));
                }
                if let Some(chunk) = self.tokenizer.push_token(&mut pending, id)? {
                    if !on_text(&chunk) {
                        cancel.store(true, Ordering::Relaxed);
                    }
                }
                Ok(())
            })?;
        if !pending.is_empty() {
            on_text(&String::from_utf8_lossy(&pending));
        }
        let stopped = result.token_ids.last().copied() == eos && eos.is_some();
        Ok(Generation {
            prompt_tokens: prompt.len(),
            completion_tokens: result.token_ids.len() - usize::from(stopped),
            finish_reason: if stopped { "stop" } else { "length" },
            owner_peak: budget.peak(),
        })
    }
}

/// Deterministic engine for protocol and admission tests only.
#[cfg(test)]
pub struct TestEngine {
    pub per_token: std::time::Duration,
    pub envelope: u64,
}

#[cfg(test)]
impl Engine for TestEngine {
    fn model_id(&self) -> &str {
        "test-echo"
    }
    fn model_bytes(&self) -> u64 {
        1 << 20
    }
    fn context(&self) -> usize {
        4096
    }
    fn sampling(&self) -> &'static str {
        "echo"
    }
    fn encode(&self, messages: &[Message]) -> Result<Vec<u32>, String> {
        let last = messages.last().ok_or("no messages")?;
        Ok(last
            .content
            .split_whitespace()
            .map(|w| w.len() as u32)
            .collect())
    }
    fn envelope_bytes(&self, _prompt: usize, _max: usize) -> u64 {
        self.envelope
    }
    fn generate(
        &self,
        prompt: &[u32],
        max_new: usize,
        budget: &BudgetTracker,
        cancel: &AtomicBool,
        on_text: &mut dyn FnMut(&str) -> bool,
    ) -> Result<Generation, String> {
        let _work = budget
            .try_admit(rend_core::budget::Material::Kv, self.envelope / 2)
            .map_err(|e| format!("{e:?}"))?;
        let mut n = 0;
        while n < max_new.min(prompt.len().max(1)) {
            if cancel.load(Ordering::Relaxed) {
                return Err("cancelled".into());
            }
            std::thread::sleep(self.per_token);
            if !on_text(&format!("t{n} ")) {
                cancel.store(true, Ordering::Relaxed);
            }
            n += 1;
        }
        Ok(Generation {
            prompt_tokens: prompt.len(),
            completion_tokens: n,
            finish_reason: "stop",
            owner_peak: budget.peak(),
        })
    }
}
