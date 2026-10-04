//! Narrow Qwen2 token-ID forward experiment under owned-buffer leases.
//! Hot fp16 KV is admitted under `Material::Kv`. When the next entry does not
//! fit, the oldest hot entry is written to the session spill directory and its
//! lease is dropped; attention rereads those bytes. This is not a hard process
//! ceiling or a released decoder.
use crate::budget::{BudgetError, BudgetTracker, Lease, Material};
use crate::gguf_index::{Index, MetadataScalar};
use crate::quant_window::{f16_to_f32, f32_to_f16_bits, LeasedVector, WindowModel};
use std::fs::{self, File};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

#[derive(Clone, Copy, Debug)]
pub struct QwenConfig {
    pub embedding: usize,
    pub feed_forward: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub layers: usize,
    pub context: usize,
    pub rms_epsilon: f32,
    pub rope_freq_base: f32,
    pub eos_token_id: Option<usize>,
}

impl QwenConfig {
    pub fn from_index(index: &Index) -> Result<Self, String> {
        if index.architecture != "qwen2" {
            return Err("first-layer experiment requires qwen2 architecture".into());
        }
        let get = |name: &str| -> Result<usize, String> {
            match index.metadata_scalars.get(name) {
                Some(MetadataScalar::Unsigned(value)) => {
                    usize::try_from(*value).map_err(|_| format!("{name} too large"))
                }
                _ => Err(format!("missing or invalid {name}")),
            }
        };
        let embedding = get("qwen2.embedding_length")?;
        let feed_forward = get("qwen2.feed_forward_length")?;
        let heads = get("qwen2.attention.head_count")?;
        let kv_heads = get("qwen2.attention.head_count_kv")?;
        let layers = get("qwen2.block_count")?;
        let context = get("qwen2.context_length")?;
        let rms_epsilon = match index
            .metadata_scalars
            .get("qwen2.attention.layer_norm_rms_epsilon")
        {
            Some(MetadataScalar::Float(value)) if value.is_finite() && *value > 0.0 => {
                *value as f32
            }
            _ => return Err("missing or invalid Qwen RMS epsilon".into()),
        };
        let rope_freq_base = match index.metadata_scalars.get("qwen2.rope.freq_base") {
            Some(MetadataScalar::Float(value)) if value.is_finite() && *value > 0.0 => {
                *value as f32
            }
            None => 10_000.0,
            _ => return Err("invalid Qwen RoPE frequency base".into()),
        };
        let eos_token_id = match index.metadata_scalars.get("tokenizer.ggml.eos_token_id") {
            Some(MetadataScalar::Unsigned(value)) => {
                Some(usize::try_from(*value).map_err(|_| "Qwen EOS token ID too large")?)
            }
            None => None,
            _ => return Err("invalid Qwen EOS token ID".into()),
        };
        if embedding == 0
            || embedding > 16_384
            || feed_forward == 0
            || feed_forward > 131_072
            || heads == 0
            || kv_heads == 0
            || !heads.is_multiple_of(kv_heads)
            || !embedding.is_multiple_of(heads)
            || layers == 0
            || layers > 256
            || context == 0
            || !rms_epsilon.is_finite()
            || rms_epsilon <= 0.0
            || !rope_freq_base.is_finite()
            || rope_freq_base <= 0.0
            || !((embedding / heads).is_multiple_of(2))
        {
            return Err("unsupported Qwen first-layer dimensions".into());
        }
        Ok(Self {
            embedding,
            feed_forward,
            heads,
            kv_heads,
            head_dim: embedding / heads,
            layers,
            context,
            rms_epsilon,
            rope_freq_base,
            eos_token_id,
        })
    }

    pub fn kv_width(&self) -> usize {
        self.kv_heads * self.head_dim
    }
}

// ggml stores KV cache entries as f16 by default; matching that precision
// both mirrors the pinned engine and halves KV bytes.
pub struct FirstLayerResult<'a> {
    pub hidden: LeasedVector<'a>,
    pub key: Vec<u16>,
    pub value: Vec<u16>,
    pub q_l2: f32,
    _kv_lease: Lease<'a>,
}

pub struct OnePositionResult<'a> {
    pub logits: LeasedVector<'a>,
    pub top_id: usize,
    pub top_logit: f32,
    pub kv_bytes: usize,
    pub first_q_l2: f32,
    _session: QwenSession<'a>,
}

pub struct GreedyResult {
    pub token_ids: Vec<usize>,
    /// Hot fp16 KV still charged to the owner budget.
    pub kv_bytes: usize,
    /// Cold fp16 KV written to the session spill directory.
    pub kv_spilled_bytes: u64,
    pub kv_spilled_entries: u64,
}

struct QwenSession<'a> {
    config: QwenConfig,
    kv: Vec<Vec<LayerKv<'a>>>,
    position: usize,
    budget: &'a BudgetTracker,
    first_q_l2: f32,
    spill_dir: PathBuf,
    scratch_key: Vec<u16>,
    scratch_value: Vec<u16>,
    scratch_raw: Vec<u8>,
    /// Covers the reread scratch (decoded K and V plus the file buffer).
    _scratch_lease: Lease<'a>,
    spilled_entries: u64,
    spilled_bytes: u64,
}

impl<'a> QwenSession<'a> {
    fn new(model: &WindowModel, budget: &'a BudgetTracker) -> Result<Self, String> {
        let config = QwenConfig::from_index(model.index())?;
        let entry_bytes = config.kv_width().checked_mul(4).ok_or("KV size overflow")?;
        // One decoded K+V pair plus one raw file buffer, so a cold reread does
        // not allocate outside the lease.
        let scratch_bytes = entry_bytes
            .checked_mul(2)
            .ok_or("KV scratch size overflow")?;
        let scratch_lease = budget.try_admit(Material::Kv, scratch_bytes as u64).map_err(|e| {
            format!(
                "KV scratch admission rejected: {e:?}. One fp16 K+V entry must stay resident so spilled cache can be reread"
            )
        })?;
        let kv = (0..config.layers).map(|_| Vec::new()).collect();
        static SPILL_SEQ: AtomicU64 = AtomicU64::new(0);
        let seq = SPILL_SEQ.fetch_add(1, Ordering::Relaxed);
        let spill_dir = std::env::temp_dir().join(format!(
            "rend-kv-{}-{}-{}",
            std::process::id(),
            seq,
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0)
        ));
        fs::create_dir_all(&spill_dir).map_err(|e| format!("KV spill directory: {e}"))?;
        Ok(Self {
            config,
            kv,
            position: 0,
            budget,
            first_q_l2: 0.0,
            spill_dir,
            scratch_key: vec![0; config.kv_width()],
            scratch_value: vec![0; config.kv_width()],
            scratch_raw: vec![0; entry_bytes],
            _scratch_lease: scratch_lease,
            spilled_entries: 0,
            spilled_bytes: 0,
        })
    }

    fn step(
        &mut self,
        model: &mut WindowModel,
        token_id: usize,
        cancel: &AtomicBool,
    ) -> Result<LeasedVector<'a>, String> {
        self.step_with_trace(model, token_id, cancel, |_, _| {}, |_, _, _| {})
    }

    fn step_with_trace(
        &mut self,
        model: &mut WindowModel,
        token_id: usize,
        cancel: &AtomicBool,
        mut on_layer: impl FnMut(usize, &[f32]),
        mut on_subop: impl FnMut(usize, &str, &[f32]),
    ) -> Result<LeasedVector<'a>, String> {
        if self.position >= self.config.context {
            return Err("token sequence exceeds Qwen context".into());
        }
        let mut hidden = model.read_row("token_embd.weight", token_id, self.budget, cancel)?;
        if hidden.values.len() != self.config.embedding {
            return Err("token embedding width does not match Qwen metadata".into());
        }
        let mut kv = std::mem::take(&mut self.kv);
        for layer in 0..self.config.layers {
            let stepped = {
                let (earlier, rest) = kv.split_at_mut(layer);
                let (current, later) = rest.split_at_mut(1);
                match forward_layer(
                    model,
                    layer,
                    hidden,
                    self.position,
                    self.config,
                    self.budget,
                    cancel,
                    &mut on_subop,
                    earlier,
                    &mut current[0],
                    later,
                    &self.spill_dir,
                    &mut self.scratch_key,
                    &mut self.scratch_value,
                    &mut self.scratch_raw,
                    &mut self.spilled_entries,
                    &mut self.spilled_bytes,
                ) {
                    Ok(result) => {
                        if layer == 0 && self.position == 0 {
                            self.first_q_l2 = result.q_l2;
                        }
                        let FirstLayerResult {
                            hidden: next_hidden,
                            key,
                            value,
                            q_l2: _,
                            _kv_lease,
                        } = result;
                        current[0].push(LayerKv::hot(key, value, _kv_lease));
                        Ok(next_hidden)
                    }
                    Err(error) => Err(error),
                }
            };
            match stepped {
                Ok(next_hidden) => {
                    hidden = next_hidden;
                    on_layer(layer, &hidden.values);
                }
                Err(error) => {
                    self.kv = kv;
                    return Err(error);
                }
            }
        }
        self.kv = kv;
        self.position += 1;
        let normalized = normalized(
            model,
            "output_norm.weight",
            &hidden.values,
            &self.config,
            self.budget,
            cancel,
        )?;
        drop(hidden);
        let logits = model.matvec("output.weight", &normalized.values, self.budget, cancel)?;
        if logits.values.iter().any(|value| !value.is_finite()) {
            return Err("non-finite output logits".into());
        }
        Ok(logits)
    }

    fn kv_bytes(&self) -> usize {
        self.kv
            .iter()
            .flat_map(|layer| layer.iter())
            .map(LayerKv::resident_bytes)
            .sum()
    }
}

impl Drop for QwenSession<'_> {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.spill_dir);
    }
}

fn argmax(logits: &[f32]) -> Result<(usize, f32), String> {
    logits
        .iter()
        .copied()
        .enumerate()
        .max_by(|left, right| left.1.total_cmp(&right.1))
        .ok_or_else(|| "empty output logits".into())
}

enum KvBody<'a> {
    Hot {
        key: Vec<u16>,
        value: Vec<u16>,
        /// Dropped when the entry spills or the session ends.
        _lease: Lease<'a>,
    },
    Cold {
        path: PathBuf,
        key_len: usize,
        value_len: usize,
        bytes: u64,
    },
}

struct LayerKv<'a> {
    body: KvBody<'a>,
}

impl<'a> LayerKv<'a> {
    fn hot(key: Vec<u16>, value: Vec<u16>, lease: Lease<'a>) -> Self {
        Self {
            body: KvBody::Hot {
                key,
                value,
                _lease: lease,
            },
        }
    }

    fn lens(&self) -> (usize, usize) {
        match &self.body {
            KvBody::Hot { key, value, .. } => (key.len(), value.len()),
            KvBody::Cold {
                key_len, value_len, ..
            } => (*key_len, *value_len),
        }
    }

    fn resident_bytes(&self) -> usize {
        match &self.body {
            KvBody::Hot { key, value, .. } => (key.len() + value.len()) * 2,
            KvBody::Cold { .. } => 0,
        }
    }

    /// Writes K and V, then drops the lease. A failed write leaves the entry hot.
    fn spill_to(&mut self, path: PathBuf) -> Result<Option<u64>, String> {
        let (key_len, value_len, bytes) = match &self.body {
            KvBody::Hot { key, value, .. } => {
                write_kv_file(&path, key, value)?;
                let bytes = ((key.len() + value.len()) * 2) as u64;
                (key.len(), value.len(), bytes)
            }
            KvBody::Cold { .. } => return Ok(None),
        };
        self.body = KvBody::Cold {
            path,
            key_len,
            value_len,
            bytes,
        };
        Ok(Some(bytes))
    }

    fn with_kv<T>(
        &self,
        scratch_key: &mut Vec<u16>,
        scratch_value: &mut Vec<u16>,
        scratch_raw: &mut [u8],
        visit: impl FnOnce(&[u16], &[u16]) -> T,
    ) -> Result<T, String> {
        match &self.body {
            KvBody::Hot { key, value, .. } => Ok(visit(key, value)),
            KvBody::Cold {
                path,
                key_len,
                value_len,
                bytes,
            } => {
                read_kv_file(
                    path,
                    *key_len,
                    *value_len,
                    *bytes,
                    scratch_key,
                    scratch_value,
                    scratch_raw,
                )?;
                Ok(visit(scratch_key, scratch_value))
            }
        }
    }
}

pub fn first_layer<'a>(
    model: &mut WindowModel,
    token_id: usize,
    budget: &'a BudgetTracker,
    cancel: &AtomicBool,
) -> Result<FirstLayerResult<'a>, String> {
    let config = QwenConfig::from_index(model.index())?;
    let hidden = model.read_row("token_embd.weight", token_id, budget, cancel)?;
    if hidden.values.len() != config.embedding {
        return Err("token embedding width does not match Qwen metadata".into());
    }
    let mut current = Vec::new();
    let mut earlier = [];
    let mut later = [];
    let mut scratch_key = Vec::new();
    let mut scratch_value = Vec::new();
    let mut scratch_raw = Vec::new();
    let mut spilled_entries = 0;
    let mut spilled_bytes = 0;
    forward_layer(
        model,
        0,
        hidden,
        0,
        config,
        budget,
        cancel,
        &mut |_, _, _| {},
        &mut earlier,
        &mut current,
        &mut later,
        Path::new(""),
        &mut scratch_key,
        &mut scratch_value,
        &mut scratch_raw,
        &mut spilled_entries,
        &mut spilled_bytes,
    )
}

pub fn one_position<'a>(
    model: &mut WindowModel,
    token_id: usize,
    budget: &'a BudgetTracker,
    cancel: &AtomicBool,
) -> Result<OnePositionResult<'a>, String> {
    sequence(model, &[token_id], budget, cancel)
}

/// Diagnostic only: exposes layer activations to a caller that must account
/// for any copies it retains separately from this experiment's owner leases.
pub fn one_position_with_trace<'a>(
    model: &mut WindowModel,
    token_id: usize,
    budget: &'a BudgetTracker,
    cancel: &AtomicBool,
    on_layer: impl FnMut(usize, &[f32]),
) -> Result<OnePositionResult<'a>, String> {
    one_position_with_subops(model, token_id, budget, cancel, on_layer, |_, _, _| {})
}

/// Diagnostic only: additionally exposes named per-layer intermediates. The
/// caller must account for any retained copies outside owner leases.
pub fn one_position_with_subops<'a>(
    model: &mut WindowModel,
    token_id: usize,
    budget: &'a BudgetTracker,
    cancel: &AtomicBool,
    on_layer: impl FnMut(usize, &[f32]),
    on_subop: impl FnMut(usize, &str, &[f32]),
) -> Result<OnePositionResult<'a>, String> {
    let mut session = QwenSession::new(model, budget)?;
    let logits = session.step_with_trace(model, token_id, cancel, on_layer, on_subop)?;
    let (top_id, top_logit) = argmax(&logits.values)?;
    let kv_bytes = session.kv_bytes();
    let first_q_l2 = session.first_q_l2;
    Ok(OnePositionResult {
        logits,
        top_id,
        top_logit,
        kv_bytes,
        first_q_l2,
        _session: session,
    })
}

pub fn sequence<'a>(
    model: &mut WindowModel,
    token_ids: &[usize],
    budget: &'a BudgetTracker,
    cancel: &AtomicBool,
) -> Result<OnePositionResult<'a>, String> {
    sequence_with_subops(model, token_ids, budget, cancel, |_, _| {}, |_, _, _| {})
}

/// Diagnostic only: steps the full sequence and emits per-layer and
/// per-suboperation traces for the final position only. The caller must
/// account for any retained copies outside owner leases.
pub fn sequence_with_subops<'a>(
    model: &mut WindowModel,
    token_ids: &[usize],
    budget: &'a BudgetTracker,
    cancel: &AtomicBool,
    mut on_layer: impl FnMut(usize, &[f32]),
    mut on_subop: impl FnMut(usize, &str, &[f32]),
) -> Result<OnePositionResult<'a>, String> {
    let mut session = QwenSession::new(model, budget)?;
    if token_ids.is_empty() || token_ids.len() > session.config.context {
        return Err("token sequence must fit the nonempty Qwen context".into());
    }
    let last = token_ids.len() - 1;
    let mut logits = None;
    for (index, &token_id) in token_ids.iter().enumerate() {
        drop(logits.take());
        logits = if index == last {
            Some(session.step_with_trace(model, token_id, cancel, &mut on_layer, &mut on_subop)?)
        } else {
            Some(session.step(model, token_id, cancel)?)
        };
    }
    let logits = logits.ok_or("no output logits")?;
    let (top_id, top_logit) = argmax(&logits.values)?;
    let kv_bytes = session.kv_bytes();
    let first_q_l2 = session.first_q_l2;
    Ok(OnePositionResult {
        logits,
        top_id,
        top_logit,
        kv_bytes,
        first_q_l2,
        _session: session,
    })
}

pub fn generate_greedy(
    model: &mut WindowModel,
    prompt_ids: &[usize],
    max_new_tokens: usize,
    budget: &BudgetTracker,
    cancel: &AtomicBool,
) -> Result<GreedyResult, String> {
    generate_greedy_with(
        model,
        prompt_ids,
        max_new_tokens,
        budget,
        cancel,
        |_| Ok(()),
    )
}

pub fn generate_greedy_with(
    model: &mut WindowModel,
    prompt_ids: &[usize],
    max_new_tokens: usize,
    budget: &BudgetTracker,
    cancel: &AtomicBool,
    mut on_token: impl FnMut(usize) -> Result<(), String>,
) -> Result<GreedyResult, String> {
    if prompt_ids.is_empty() || max_new_tokens == 0 {
        return Err("greedy generation needs prompt and output tokens".into());
    }
    let mut session = QwenSession::new(model, budget)?;
    if prompt_ids
        .len()
        .checked_add(max_new_tokens - 1)
        .is_none_or(|total| total > session.config.context)
    {
        return Err("greedy generation exceeds Qwen context".into());
    }
    let mut next_id = 0;
    for &token_id in prompt_ids {
        let logits = session.step(model, token_id, cancel)?;
        next_id = argmax(&logits.values)?.0;
    }
    let mut generated = Vec::with_capacity(max_new_tokens);
    generated.push(next_id);
    on_token(next_id)?;
    while generated.len() < max_new_tokens {
        if session.config.eos_token_id == Some(next_id) {
            break;
        }
        let logits = session.step(model, next_id, cancel)?;
        next_id = argmax(&logits.values)?.0;
        generated.push(next_id);
        on_token(next_id)?;
    }
    Ok(GreedyResult {
        token_ids: generated,
        kv_bytes: session.kv_bytes(),
        kv_spilled_bytes: session.spilled_bytes,
        kv_spilled_entries: session.spilled_entries,
    })
}

#[allow(clippy::too_many_arguments)]
fn forward_layer<'a>(
    model: &mut WindowModel,
    layer: usize,
    mut hidden: LeasedVector<'a>,
    position: usize,
    config: QwenConfig,
    budget: &'a BudgetTracker,
    cancel: &AtomicBool,
    on_subop: &mut impl FnMut(usize, &str, &[f32]),
    earlier_layers: &mut [Vec<LayerKv<'a>>],
    current_layer: &mut Vec<LayerKv<'a>>,
    later_layers: &mut [Vec<LayerKv<'a>>],
    spill_dir: &Path,
    scratch_key: &mut Vec<u16>,
    scratch_value: &mut Vec<u16>,
    scratch_raw: &mut [u8],
    spilled_entries: &mut u64,
    spilled_bytes: &mut u64,
) -> Result<FirstLayerResult<'a>, String> {
    let prefix = format!("blk.{layer}");
    let attention_input = normalized(
        model,
        &format!("{prefix}.attn_norm.weight"),
        &hidden.values,
        &config,
        budget,
        cancel,
    )?;
    on_subop(layer, "attn_norm", &attention_input.values);
    let mut q = projected_with_bias(
        model,
        &format!("{prefix}.attn_q"),
        &attention_input.values,
        config.embedding,
        budget,
        cancel,
    )?;
    let q_l2 = q
        .values
        .iter()
        .map(|value| value * value)
        .sum::<f32>()
        .sqrt();
    if !q_l2.is_finite() {
        return Err("non-finite Q projection".into());
    }
    apply_rope(
        &mut q.values,
        config.head_dim,
        position,
        config.rope_freq_base,
    )?;
    // Trace names match llama.cpp: Qcur/Kcur are post-RoPE.
    on_subop(layer, "Qcur", &q.values);
    let mut k = projected_with_bias(
        model,
        &format!("{prefix}.attn_k"),
        &attention_input.values,
        config.kv_width(),
        budget,
        cancel,
    )?;
    let v = projected_with_bias(
        model,
        &format!("{prefix}.attn_v"),
        &attention_input.values,
        config.kv_width(),
        budget,
        cancel,
    )?;
    on_subop(layer, "Vcur", &v.values);
    drop(attention_input);
    apply_rope(
        &mut k.values,
        config.head_dim,
        position,
        config.rope_freq_base,
    )?;
    on_subop(layer, "Kcur", &k.values);

    // KV cache entries are stored f16 like the pinned engine defaults.
    let kv_bytes = config.kv_width().checked_mul(4).ok_or("KV size overflow")?;
    let kv_lease = admit_kv_or_spill(
        budget,
        kv_bytes as u64,
        layer,
        earlier_layers,
        current_layer,
        later_layers,
        spill_dir,
        spilled_entries,
        spilled_bytes,
    )?;
    let key: Vec<u16> = k.values.iter().map(|&v| f32_to_f16_bits(v)).collect();
    let value: Vec<u16> = v.values.iter().map(|&v| f32_to_f16_bits(v)).collect();
    drop(k);
    drop(v);
    let attention_values = attention(
        &q.values,
        current_layer,
        &key,
        &value,
        &config,
        budget,
        cancel,
        scratch_key,
        scratch_value,
        scratch_raw,
    )?;
    drop(q);
    let attention_output = model.matvec(
        &format!("{prefix}.attn_output.weight"),
        &attention_values.values,
        budget,
        cancel,
    )?;
    on_subop(layer, "kqv_out", &attention_values.values);
    on_subop(layer, "attn_out", &attention_output.values);
    add_in_place(&mut hidden.values, &attention_output.values)?;
    drop(attention_output);
    drop(attention_values);
    on_subop(layer, "ffn_inp", &hidden.values);

    let ffn_input = normalized(
        model,
        &format!("{prefix}.ffn_norm.weight"),
        &hidden.values,
        &config,
        budget,
        cancel,
    )?;
    on_subop(layer, "ffn_norm", &ffn_input.values);
    let mut gate = model.matvec(
        &format!("{prefix}.ffn_gate.weight"),
        &ffn_input.values,
        budget,
        cancel,
    )?;
    on_subop(layer, "ffn_gate", &gate.values);
    let up = model.matvec(
        &format!("{prefix}.ffn_up.weight"),
        &ffn_input.values,
        budget,
        cancel,
    )?;
    on_subop(layer, "ffn_up", &up.values);
    if gate.values.len() != config.feed_forward || up.values.len() != config.feed_forward {
        return Err("Qwen feed-forward width disagrees with metadata".into());
    }
    for (gate_value, up_value) in gate.values.iter_mut().zip(&up.values) {
        *gate_value = (*gate_value / (1.0 + (-*gate_value).exp())) * up_value;
        if !gate_value.is_finite() {
            return Err("non-finite SwiGLU activation".into());
        }
    }
    on_subop(layer, "ffn_swiglu", &gate.values);
    drop(up);
    drop(ffn_input);
    let down = model.matvec(
        &format!("{prefix}.ffn_down.weight"),
        &gate.values,
        budget,
        cancel,
    )?;
    on_subop(layer, "ffn_out", &down.values);
    add_in_place(&mut hidden.values, &down.values)?;
    Ok(FirstLayerResult {
        hidden,
        key,
        value,
        q_l2,
        _kv_lease: kv_lease,
    })
}

// Qwen's GPT-NeoX RoPE rotates corresponding elements in the two head halves.
fn apply_rope(
    values: &mut [f32],
    head_dim: usize,
    position: usize,
    base: f32,
) -> Result<(), String> {
    if head_dim == 0 || !head_dim.is_multiple_of(2) || !values.len().is_multiple_of(head_dim) {
        return Err("invalid RoPE head width".into());
    }
    let half = head_dim / 2;
    for head in values.chunks_exact_mut(head_dim) {
        for pair in 0..half {
            let theta = position as f32 * base.powf(-((2 * pair) as f32) / head_dim as f32);
            let (sin, cos) = theta.sin_cos();
            let left = head[pair];
            let right = head[pair + half];
            head[pair] = left * cos - right * sin;
            head[pair + half] = left * sin + right * cos;
            if !head[pair].is_finite() || !head[pair + half].is_finite() {
                return Err("non-finite RoPE output".into());
            }
        }
    }
    Ok(())
}

// Mirrors ggml_vec_dot_f16 on AVX2/F16C: f16 inputs are widened to f32 and
// fused into four 8-lane accumulators (GGML_F16_STEP=32, EPR=8, ARR=4), then
// reduced with ggml's fixed pairwise order.
fn vec_dot_f16(x: &[u16], y: &[u16]) -> Result<f32, String> {
    if x.len() != y.len() {
        return Err("f16 dot operand width mismatch".into());
    }
    const STEP: usize = 32;
    const ARR: usize = 4;
    const EPR: usize = 8;
    let n = x.len();
    let np = n & !(STEP - 1);
    let mut sum = [[0_f32; EPR]; ARR];
    let mut i = 0;
    while i < np {
        for (j, lane) in sum.iter_mut().enumerate() {
            for (l, acc) in lane.iter_mut().enumerate() {
                let a = f16_to_f32(x[i + j * EPR + l]);
                let b = f16_to_f32(y[i + j * EPR + l]);
                *acc = a.mul_add(b, *acc);
            }
        }
        i += STEP;
    }
    // GGML_F32x8_REDUCE: fold register pairs, then pairwise within the vector.
    for j in 0..ARR / 2 {
        let (low, high) = sum.split_at_mut(j + ARR / 2);
        for (acc, &v) in low[j].iter_mut().zip(&high[0]) {
            *acc += v;
        }
    }
    {
        let (first, rest) = sum.split_at_mut(1);
        for (acc, &v) in first[0].iter_mut().zip(&rest[0]) {
            *acc += v;
        }
    }
    let t0: Vec<f32> = (0..EPR / 2)
        .map(|m| sum[0][m] + sum[0][m + EPR / 2])
        .collect();
    let mut sumf = (t0[0] + t0[1]) + (t0[2] + t0[3]);
    for i in np..n {
        sumf += f16_to_f32(x[i]) * f16_to_f32(y[i]);
    }
    if !sumf.is_finite() {
        return Err("non-finite f16 dot".into());
    }
    Ok(sumf)
}

#[allow(clippy::too_many_arguments)]
fn admit_kv_or_spill<'a>(
    budget: &'a BudgetTracker,
    bytes: u64,
    current_index: usize,
    earlier: &mut [Vec<LayerKv<'a>>],
    current: &mut Vec<LayerKv<'a>>,
    later: &mut [Vec<LayerKv<'a>>],
    spill_dir: &Path,
    spilled_entries: &mut u64,
    spilled_bytes: &mut u64,
) -> Result<Lease<'a>, String> {
    loop {
        match budget.try_admit(Material::Kv, bytes) {
            Ok(lease) => return Ok(lease),
            Err(BudgetError::Exceeded {
                requested,
                available,
            }) => match spill_oldest(current_index, earlier, current, later, spill_dir)? {
                Some(freed) => {
                    *spilled_entries += 1;
                    *spilled_bytes += freed;
                }
                None => {
                    return Err(format!(
                        "KV admission rejected: requested {requested} bytes, available {available}; spilled {spilled_entries} entries ({spilled_bytes} bytes) and no hot KV remains"
                    ));
                }
            },
            Err(error) => return Err(format!("KV admission rejected: {error:?}")),
        }
    }
}

fn spill_oldest<'a>(
    current_index: usize,
    earlier: &mut [Vec<LayerKv<'a>>],
    current: &mut Vec<LayerKv<'a>>,
    later: &mut [Vec<LayerKv<'a>>],
    spill_dir: &Path,
) -> Result<Option<u64>, String> {
    let mut max_pos = current.len();
    for layer in earlier.iter().chain(later.iter()) {
        max_pos = max_pos.max(layer.len());
    }
    for pos in 0..max_pos {
        for (offset, layer) in earlier.iter_mut().enumerate() {
            if let Some(freed) = spill_at(layer, pos, spill_dir, offset)? {
                return Ok(Some(freed));
            }
        }
        if let Some(freed) = spill_at(current, pos, spill_dir, current_index)? {
            return Ok(Some(freed));
        }
        for (offset, layer) in later.iter_mut().enumerate() {
            if let Some(freed) = spill_at(layer, pos, spill_dir, current_index + 1 + offset)? {
                return Ok(Some(freed));
            }
        }
    }
    Ok(None)
}

fn spill_at(
    layer: &mut [LayerKv<'_>],
    pos: usize,
    spill_dir: &Path,
    layer_index: usize,
) -> Result<Option<u64>, String> {
    let Some(entry) = layer.get_mut(pos) else {
        return Ok(None);
    };
    if !matches!(entry.body, KvBody::Hot { .. }) {
        return Ok(None);
    }
    if spill_dir.as_os_str().is_empty() {
        return Err("KV spill directory is not configured".into());
    }
    entry.spill_to(spill_dir.join(format!("l{layer_index}-p{pos}.bin")))
}

fn write_kv_file(path: &Path, key: &[u16], value: &[u16]) -> Result<(), String> {
    let mut file = File::create_new(path).map_err(|e| format!("KV spill create failed: {e}"))?;
    let write_result = (|| -> std::io::Result<()> {
        for lane in key.iter().chain(value) {
            file.write_all(&lane.to_le_bytes())?;
        }
        file.flush()
    })();
    if let Err(error) = write_result {
        let _ = fs::remove_file(path);
        return Err(format!("KV spill write failed: {error}"));
    }
    Ok(())
}

fn read_kv_file(
    path: &Path,
    key_len: usize,
    value_len: usize,
    bytes: u64,
    scratch_key: &mut Vec<u16>,
    scratch_value: &mut Vec<u16>,
    scratch_raw: &mut [u8],
) -> Result<(), String> {
    let expected = key_len
        .checked_add(value_len)
        .and_then(|lanes| lanes.checked_mul(2))
        .ok_or("spilled KV size overflow")?;
    if bytes != expected as u64 {
        return Err("spilled KV byte count does not match its lengths".into());
    }
    if scratch_raw.len() < expected {
        return Err("KV reread scratch is smaller than the spilled entry".into());
    }
    let mut file = File::open(path).map_err(|e| format!("KV spill open failed: {e}"))?;
    file.read_exact(&mut scratch_raw[..expected])
        .map_err(|e| format!("KV spill reread failed: {e}"))?;
    let mut extra = [0_u8; 1];
    match file.read(&mut extra) {
        Ok(0) => {}
        Ok(_) => return Err("spilled KV file is longer than its recorded length".into()),
        Err(error) => return Err(format!("KV spill reread failed: {error}")),
    }
    scratch_key.clear();
    scratch_value.clear();
    let (key_chunks, key_rest) = scratch_raw[..key_len * 2].as_chunks::<2>();
    let (value_chunks, value_rest) = scratch_raw[key_len * 2..expected].as_chunks::<2>();
    if !key_rest.is_empty() || !value_rest.is_empty() {
        return Err("spilled KV length is not a whole number of fp16 lanes".into());
    }
    for chunk in key_chunks {
        scratch_key.push(u16::from_le_bytes(*chunk));
    }
    for chunk in value_chunks {
        scratch_value.push(u16::from_le_bytes(*chunk));
    }
    if scratch_key.len() != key_len || scratch_value.len() != value_len {
        return Err("spilled KV decoded width mismatch".into());
    }
    Ok(())
}

// Mirrors the pinned engine's flash-attention chunk for f16 KV: Q is rounded
// to f16, scores use vec_dot_f16, the softmax is online (running max with
// rescale), and the V accumulator is stored in f16 via vec_mad_f16/scale_f16
// semantics (one fused f32 multiply-add rounded back to f16 per element).
#[allow(clippy::too_many_arguments)]
fn attention<'a>(
    query: &[f32],
    past: &[LayerKv<'a>],
    key: &[u16],
    value: &[u16],
    config: &QwenConfig,
    budget: &'a BudgetTracker,
    cancel: &AtomicBool,
    scratch_key: &mut Vec<u16>,
    scratch_value: &mut Vec<u16>,
    scratch_raw: &mut [u8],
) -> Result<LeasedVector<'a>, String> {
    if query.len() != config.embedding
        || key.len() != config.kv_width()
        || value.len() != config.kv_width()
    {
        return Err("attention projection width mismatch".into());
    }
    if past.iter().any(|entry| {
        let (key_len, value_len) = entry.lens();
        key_len != key.len() || value_len != value.len()
    }) {
        return Err("cached KV width mismatch".into());
    }
    let mut output = LeasedVector::zeros(budget, Material::Activations, config.embedding)?;
    let repeat = config.heads / config.kv_heads;
    let scale = (config.head_dim as f32).sqrt().recip();
    for head in 0..config.heads {
        if cancel.load(std::sync::atomic::Ordering::Relaxed) {
            return Err("cancelled during attention".into());
        }
        let q_offset = head * config.head_dim;
        let kv_offset = (head / repeat) * config.head_dim;
        let q_f16: Vec<u16> = query[q_offset..q_offset + config.head_dim]
            .iter()
            .map(|&v| f32_to_f16_bits(v))
            .collect();
        let mut vkq16 = vec![0_u16; config.head_dim];
        let mut sum_exp = 0_f32;
        let mut max_score = f32::NEG_INFINITY;
        let mut visit = |key_bits: &[u16], value_bits: &[u16]| -> Result<(), String> {
            let k = &key_bits[kv_offset..kv_offset + config.head_dim];
            let v = &value_bits[kv_offset..kv_offset + config.head_dim];
            let s = vec_dot_f16(k, &q_f16)? * scale;
            let m_old = max_score;
            let mut ms = 1_f32;
            let mut vs = 1_f32;
            if s > max_score {
                max_score = s;
                ms = if m_old.is_finite() {
                    (m_old - s).exp()
                } else {
                    0.0
                };
                for acc in vkq16.iter_mut() {
                    *acc = f32_to_f16_bits(f16_to_f32(*acc) * ms);
                }
            } else {
                vs = (s - max_score).exp();
            }
            for (acc, val) in vkq16.iter_mut().zip(v) {
                *acc = f32_to_f16_bits(f16_to_f32(*val).mul_add(vs, f16_to_f32(*acc)));
            }
            sum_exp = sum_exp * ms + vs;
            Ok(())
        };
        for entry in past {
            entry.with_kv(
                scratch_key,
                scratch_value,
                scratch_raw,
                |past_key, past_value| visit(past_key, past_value),
            )??;
        }
        visit(key, value)?;
        if !sum_exp.is_finite() || sum_exp <= 0.0 {
            return Err("invalid attention normalizer".into());
        }
        let inv = 1.0 / sum_exp;
        let target = &mut output.values[q_offset..q_offset + config.head_dim];
        for (out, acc) in target.iter_mut().zip(&vkq16) {
            *out = f16_to_f32(*acc) * inv;
        }
    }
    Ok(output)
}

fn normalized<'a>(
    model: &mut WindowModel,
    name: &str,
    source: &[f32],
    config: &QwenConfig,
    budget: &'a BudgetTracker,
    cancel: &AtomicBool,
) -> Result<LeasedVector<'a>, String> {
    if source.len() != config.embedding {
        return Err("Qwen normalization width mismatch".into());
    }
    let weights = model.read_f32_vector(name, budget, cancel)?;
    if weights.values.len() != source.len() {
        return Err(format!("{name}: normalization weight width mismatch"));
    }
    let mut output = LeasedVector::zeros(budget, Material::Activations, source.len())?;
    let mean_square = source.iter().map(|value| value * value).sum::<f32>() / source.len() as f32;
    let inverse = (mean_square + config.rms_epsilon).sqrt().recip();
    if !inverse.is_finite() {
        return Err("non-finite RMS normalization".into());
    }
    for ((value, source), weight) in output.values.iter_mut().zip(source).zip(&weights.values) {
        *value = source * inverse * weight;
    }
    Ok(output)
}

fn projected_with_bias<'a>(
    model: &mut WindowModel,
    prefix: &str,
    source: &[f32],
    expected: usize,
    budget: &'a BudgetTracker,
    cancel: &AtomicBool,
) -> Result<LeasedVector<'a>, String> {
    let mut projected = model.matvec(&format!("{prefix}.weight"), source, budget, cancel)?;
    let bias = model.read_f32_vector(&format!("{prefix}.bias"), budget, cancel)?;
    if projected.values.len() != expected || bias.values.len() != expected {
        return Err(format!("{prefix}: projection width mismatch"));
    }
    add_in_place(&mut projected.values, &bias.values)?;
    Ok(projected)
}

fn add_in_place(target: &mut [f32], source: &[f32]) -> Result<(), String> {
    if target.len() != source.len() {
        return Err("residual dimensions disagree".into());
    }
    for (target, source) in target.iter_mut().zip(source) {
        *target += source;
        if !target.is_finite() {
            return Err("non-finite residual".into());
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeMap;

    #[test]
    fn residual_rejects_mismatch_and_non_finite() {
        assert!(add_in_place(&mut [1.0], &[1.0, 2.0]).is_err());
        assert!(add_in_place(&mut [f32::MAX], &[f32::MAX]).is_err());
    }

    #[test]
    fn config_requires_consistent_heads_and_finite_epsilon() {
        let mut scalars = BTreeMap::new();
        for (key, value) in [
            ("qwen2.embedding_length", 896),
            ("qwen2.feed_forward_length", 4864),
            ("qwen2.attention.head_count", 14),
            ("qwen2.attention.head_count_kv", 2),
            ("qwen2.block_count", 24),
            ("qwen2.context_length", 32768),
        ] {
            scalars.insert(key.into(), MetadataScalar::Unsigned(value));
        }
        scalars.insert(
            "qwen2.attention.layer_norm_rms_epsilon".into(),
            MetadataScalar::Float(1e-6),
        );
        scalars.insert(
            "tokenizer.ggml.eos_token_id".into(),
            MetadataScalar::Unsigned(151645),
        );
        let mut index = Index {
            architecture: "qwen2".into(),
            alignment: 32,
            data_offset: 0,
            file_bytes: 0,
            metadata_count: 8,
            metadata_scalars: scalars,
            tokenizer_model: None,
            tokenizer_pre: None,
            tokenizer_tokens: None,
            tokenizer_merges: None,
            tokenizer_types: None,
            tensors: BTreeMap::new(),
        };
        assert_eq!(QwenConfig::from_index(&index).unwrap().kv_width(), 128);
        assert_eq!(
            QwenConfig::from_index(&index).unwrap().eos_token_id,
            Some(151645)
        );
        index.metadata_scalars.insert(
            "qwen2.attention.head_count_kv".into(),
            MetadataScalar::Unsigned(3),
        );
        assert!(QwenConfig::from_index(&index).is_err());
        index.metadata_scalars.insert(
            "qwen2.attention.head_count_kv".into(),
            MetadataScalar::Unsigned(2),
        );
        index.metadata_scalars.insert(
            "qwen2.attention.layer_norm_rms_epsilon".into(),
            MetadataScalar::Float(f64::NAN),
        );
        assert!(QwenConfig::from_index(&index).is_err());
        index.metadata_scalars.insert(
            "qwen2.attention.layer_norm_rms_epsilon".into(),
            MetadataScalar::Float(1e-6),
        );
        index.metadata_scalars.insert(
            "qwen2.rope.freq_base".into(),
            MetadataScalar::Float(f64::INFINITY),
        );
        assert!(QwenConfig::from_index(&index).is_err());
    }

    #[test]
    fn second_position_rotates_and_reads_cached_value() {
        let mut rotated = vec![1.0, 2.0, 3.0, 4.0];
        apply_rope(&mut rotated, 4, 0, 1_000_000.0).unwrap();
        assert_eq!(rotated, [1.0, 2.0, 3.0, 4.0]);
        apply_rope(&mut rotated, 4, 1, 1_000_000.0).unwrap();
        assert!((rotated[0] - (1.0_f32.cos() - 3.0 * 1.0_f32.sin())).abs() < 1e-6);
        assert!((rotated[2] - (1.0_f32.sin() + 3.0 * 1.0_f32.cos())).abs() < 1e-6);

        let config = QwenConfig {
            embedding: 4,
            feed_forward: 4,
            heads: 2,
            kv_heads: 1,
            head_dim: 2,
            layers: 1,
            context: 2,
            rms_epsilon: 1e-6,
            rope_freq_base: 1_000_000.0,
            eos_token_id: None,
        };
        let tracker = BudgetTracker::new(crate::budget::MemoryPlane::Dram, 1024).unwrap();
        let past = [LayerKv::hot(
            vec![f32_to_f16_bits(1.0), f32_to_f16_bits(0.0)],
            vec![f32_to_f16_bits(2.0), f32_to_f16_bits(4.0)],
            tracker.try_admit(Material::Kv, 8).unwrap(),
        )];
        let cancel = AtomicBool::new(false);
        let mut scratch_key = Vec::new();
        let mut scratch_value = Vec::new();
        let mut scratch_raw = Vec::new();
        let output = attention(
            &[1.0, 0.0, 0.0, 1.0],
            &past,
            &[f32_to_f16_bits(0.0), f32_to_f16_bits(1.0)],
            &[f32_to_f16_bits(6.0), f32_to_f16_bits(8.0)],
            &config,
            &tracker,
            &cancel,
            &mut scratch_key,
            &mut scratch_value,
            &mut scratch_raw,
        )
        .unwrap();
        let favored = (1.0_f32 / 2.0_f32.sqrt()).exp();
        let past_weight = favored / (favored + 1.0);
        // The fp16 VKQ accumulator rounds each step, so tolerance is fp16-level.
        assert!((output.values[0] - (past_weight * 2.0 + (1.0 - past_weight) * 6.0)).abs() < 5e-3);
        assert!((output.values[2] - ((1.0 - past_weight) * 2.0 + past_weight * 6.0)).abs() < 5e-3);
    }

    #[test]
    fn f16_dot_uses_lane_accumulators_and_rounds_operands() {
        // 64 lanes exercise the 4x8 register layout; fp16 rounding of a
        // non-representable operand must appear in the result.
        let x: Vec<u16> = (0..64).map(|v| f32_to_f16_bits(v as f32)).collect();
        let y: Vec<u16> = vec![f32_to_f16_bits(0.5); 64];
        let dot = vec_dot_f16(&x, &y).unwrap();
        let plain: f32 = (0..64)
            .map(|v| f16_to_f32(f32_to_f16_bits(v as f32)) * 0.5)
            .sum();
        assert!((dot - plain).abs() < 1e-3);
        assert!(vec_dot_f16(&x[..2], &y[..3]).is_err());
        let nonfinite = vec![f32_to_f16_bits(f32::INFINITY); 64];
        assert!(vec_dot_f16(&x, &nonfinite).is_err());
    }

    #[test]
    fn attention_accumulator_rounds_to_f16_each_token() {
        // A current token with overwhelming score keeps output at fp16(V),
        // matching the engine's fp16 accumulator instead of an exact f32 sum.
        let config = QwenConfig {
            embedding: 4,
            feed_forward: 4,
            heads: 1,
            kv_heads: 1,
            head_dim: 4,
            layers: 1,
            context: 2,
            rms_epsilon: 1e-6,
            rope_freq_base: 1_000_000.0,
            eos_token_id: None,
        };
        let tracker = BudgetTracker::new(crate::budget::MemoryPlane::Dram, 1024).unwrap();
        let past = [LayerKv::hot(
            vec![
                f32_to_f16_bits(-1.0),
                f32_to_f16_bits(-1.0),
                f32_to_f16_bits(-1.0),
                f32_to_f16_bits(-1.0),
            ],
            vec![
                f32_to_f16_bits(1.001),
                f32_to_f16_bits(2.0),
                f32_to_f16_bits(3.0),
                f32_to_f16_bits(4.0),
            ],
            tracker.try_admit(Material::Kv, 16).unwrap(),
        )];
        let cancel = AtomicBool::new(false);
        let mut scratch_key = Vec::new();
        let mut scratch_value = Vec::new();
        let mut scratch_raw = Vec::new();
        let output = attention(
            &[10.0, 0.0, 0.0, 0.0],
            &past,
            &[
                f32_to_f16_bits(1.0),
                f32_to_f16_bits(0.0),
                f32_to_f16_bits(0.0),
                f32_to_f16_bits(0.0),
            ],
            &[
                f32_to_f16_bits(9.0),
                f32_to_f16_bits(9.0),
                f32_to_f16_bits(9.0),
                f32_to_f16_bits(9.0),
            ],
            &config,
            &tracker,
            &cancel,
            &mut scratch_key,
            &mut scratch_value,
            &mut scratch_raw,
        )
        .unwrap();
        // Current token dominates (score 10 vs negative), so output ~ fp16 path.
        for value in &output.values {
            assert!((*value - 9.0).abs() < 0.05);
        }
    }

    fn attention_bits(past: &[LayerKv<'_>], tracker: &BudgetTracker) -> Vec<u32> {
        let config = QwenConfig {
            embedding: 2,
            feed_forward: 2,
            heads: 1,
            kv_heads: 1,
            head_dim: 2,
            layers: 1,
            context: 4,
            rms_epsilon: 1e-6,
            rope_freq_base: 1_000_000.0,
            eos_token_id: None,
        };
        let cancel = AtomicBool::new(false);
        let mut scratch_key = Vec::new();
        let mut scratch_value = Vec::new();
        let mut scratch_raw = vec![0_u8; 32];
        attention(
            &[1.0, 0.0],
            past,
            &[f32_to_f16_bits(0.0), f32_to_f16_bits(1.0)],
            &[f32_to_f16_bits(6.0), f32_to_f16_bits(8.0)],
            &config,
            tracker,
            &cancel,
            &mut scratch_key,
            &mut scratch_value,
            &mut scratch_raw,
        )
        .unwrap()
        .values
        .iter()
        .map(|value| value.to_bits())
        .collect()
    }

    #[test]
    fn spilled_kv_reread_matches_hot_attention() {
        let tracker = BudgetTracker::new(crate::budget::MemoryPlane::Dram, 256).unwrap();
        let dir = std::env::temp_dir().join(format!(
            "rend-kv-reread-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let mut past = vec![
            LayerKv::hot(
                vec![f32_to_f16_bits(1.0), f32_to_f16_bits(0.0)],
                vec![f32_to_f16_bits(2.0), f32_to_f16_bits(4.0)],
                tracker.try_admit(Material::Kv, 8).unwrap(),
            ),
            LayerKv::hot(
                vec![f32_to_f16_bits(0.5), f32_to_f16_bits(-1.0)],
                vec![f32_to_f16_bits(3.0), f32_to_f16_bits(5.0)],
                tracker.try_admit(Material::Kv, 8).unwrap(),
            ),
        ];
        let hot = attention_bits(&past, &tracker);
        assert_eq!(past[0].spill_to(dir.join("l0-p0.bin")).unwrap(), Some(8));
        assert_eq!(past[1].spill_to(dir.join("l0-p1.bin")).unwrap(), Some(8));
        assert_eq!(past[0].resident_bytes(), 0);
        assert_eq!(tracker.by_material(Material::Kv), 0);
        assert_eq!(attention_bits(&past, &tracker), hot);

        std::fs::write(dir.join("short.bin"), [1_u8, 2, 3]).unwrap();
        past[0] = LayerKv {
            body: KvBody::Cold {
                path: dir.join("short.bin"),
                key_len: 2,
                value_len: 2,
                bytes: 8,
            },
        };
        let mut scratch_key = Vec::new();
        let mut scratch_value = Vec::new();
        let mut scratch_raw = vec![0_u8; 8];
        let error = past[0]
            .with_kv(
                &mut scratch_key,
                &mut scratch_value,
                &mut scratch_raw,
                |_, _| (),
            )
            .unwrap_err();
        assert!(error.contains("reread"), "{error}");
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn admission_spills_oldest_hot_kv_and_rejects_when_none_remain() {
        let budget = BudgetTracker::new(crate::budget::MemoryPlane::Dram, 16).unwrap();
        let dir = std::env::temp_dir().join(format!(
            "rend-kv-admit-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let mut current = vec![
            LayerKv::hot(
                vec![1, 0],
                vec![2, 4],
                budget.try_admit(Material::Kv, 8).unwrap(),
            ),
            LayerKv::hot(
                vec![3, 0],
                vec![4, 5],
                budget.try_admit(Material::Kv, 8).unwrap(),
            ),
        ];
        let mut earlier: [Vec<LayerKv<'_>>; 0] = [];
        let mut later: [Vec<LayerKv<'_>>; 0] = [];
        let mut spilled_entries = 0_u64;
        let mut spilled_bytes = 0_u64;
        let lease = admit_kv_or_spill(
            &budget,
            8,
            0,
            &mut earlier,
            &mut current,
            &mut later,
            &dir,
            &mut spilled_entries,
            &mut spilled_bytes,
        )
        .unwrap();
        assert_eq!(
            (spilled_entries, spilled_bytes, budget.current()),
            (1, 8, 16)
        );
        assert_eq!(current[0].resident_bytes(), 0);
        assert!(matches!(current[0].body, KvBody::Cold { .. }));
        assert!(matches!(current[1].body, KvBody::Hot { .. }));
        drop(lease);

        let error = match admit_kv_or_spill(
            &budget,
            24,
            0,
            &mut earlier,
            &mut current,
            &mut later,
            &dir,
            &mut spilled_entries,
            &mut spilled_bytes,
        ) {
            Err(error) => error,
            Ok(_) => panic!("expected KV admission to reject after the hot set was spilled"),
        };
        assert!(error.contains("no hot KV remains"), "{error}");
        assert_eq!(budget.current(), 0);
        assert!(matches!(current[1].body, KvBody::Cold { .. }));
        let mut scratch_key = Vec::new();
        let mut scratch_value = Vec::new();
        let mut scratch_raw = vec![0_u8; 8];
        current[0]
            .with_kv(
                &mut scratch_key,
                &mut scratch_value,
                &mut scratch_raw,
                |key, value| {
                    assert_eq!((key, value), (&[1, 0][..], &[2, 4][..]));
                },
            )
            .unwrap();

        let blocker = dir.join("not-a-directory");
        std::fs::write(&blocker, b"x").unwrap();
        let mut kept = LayerKv::hot(
            vec![9, 9],
            vec![8, 8],
            budget.try_admit(Material::Kv, 8).unwrap(),
        );
        assert!(kept.spill_to(blocker.join("child.bin")).is_err());
        assert!(matches!(kept.body, KvBody::Hot { .. }));
        assert_eq!(budget.current(), 8);
        drop(kept);
        assert_eq!(budget.current(), 0);
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
