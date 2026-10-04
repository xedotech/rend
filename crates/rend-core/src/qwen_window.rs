//! Narrow Qwen2 token-ID forward experiment under owned-buffer leases.
//! It is not a tokenizer, hard process ceiling, or released decoder.
use crate::budget::{BudgetTracker, Lease, Material};
use crate::gguf_index::{Index, MetadataScalar};
use crate::quant_window::{f16_to_f32, f32_to_f16_bits, LeasedVector, WindowModel};
use std::sync::atomic::AtomicBool;

#[derive(Debug)]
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
    /// Per-head RMSNorm on Q and K projections (Qwen3;
    /// `blk.N.attn_{q,k}_norm.weight`).
    pub qk_norm: bool,
    /// `blk.N.attn_{q,k,v}.bias` exists (Qwen2 yes, Qwen3 no).
    pub has_attn_bias: bool,
    /// Logits projection: `output.weight`, or `token_embd.weight` when
    /// output is tied to the embedding table.
    pub output_tensor: &'static str,
}

impl QwenConfig {
    /// Reads either the `qwen2` or the `qwen3` metadata family; the arch
    /// string is the key prefix, and the differences are detected from
    /// the tensor directory, not assumed.
    pub fn from_index(index: &Index) -> Result<Self, String> {
        if index.architecture != "qwen2" && index.architecture != "qwen3" {
            return Err(format!(
                "Rend decodes Qwen2/Qwen3 architectures, not {}",
                index.architecture
            ));
        }
        let arch = &index.architecture;
        let get = |name: &str| -> Result<usize, String> {
            let key = format!("{arch}.{name}");
            match index.metadata_scalars.get(&key) {
                Some(MetadataScalar::Unsigned(value)) => {
                    usize::try_from(*value).map_err(|_| format!("{key} too large"))
                }
                _ => Err(format!("missing or invalid {key}")),
            }
        };
        let embedding = get("embedding_length")?;
        let feed_forward = get("feed_forward_length")?;
        let heads = get("attention.head_count")?;
        let kv_heads = get("attention.head_count_kv")?;
        let layers = get("block_count")?;
        let context = get("context_length")?;
        let rms_epsilon = match index
            .metadata_scalars
            .get(&format!("{arch}.attention.layer_norm_rms_epsilon"))
        {
            Some(MetadataScalar::Float(value)) if value.is_finite() && *value > 0.0 => {
                *value as f32
            }
            _ => return Err("missing or invalid Qwen RMS epsilon".into()),
        };
        let rope_freq_base = match index
            .metadata_scalars
            .get(&format!("{arch}.rope.freq_base"))
        {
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
        // Qwen3 declares head width explicitly (it can differ from
        // embedding/heads, e.g. Qwen3-4B); Qwen2 implies it.
        let head_dim = match index
            .metadata_scalars
            .get(&format!("{arch}.attention.key_length"))
        {
            Some(MetadataScalar::Unsigned(value)) => {
                usize::try_from(*value).map_err(|_| "head key length too large")?
            }
            _ => {
                if !embedding.is_multiple_of(heads) {
                    return Err("Qwen head width is not divisible".into());
                }
                embedding / heads
            }
        };
        let qk_norm = index.tensors.contains_key("blk.0.attn_q_norm.weight")
            && index.tensors.contains_key("blk.0.attn_k_norm.weight");
        let has_attn_bias = index.tensors.contains_key("blk.0.attn_q.bias");
        let output_tensor = if index.tensors.contains_key("output.weight") {
            "output.weight"
        } else {
            "token_embd.weight"
        };
        if embedding == 0
            || embedding > 16_384
            || feed_forward == 0
            || feed_forward > 131_072
            || heads == 0
            || kv_heads == 0
            || !heads.is_multiple_of(kv_heads)
            || head_dim == 0
            || !(head_dim).is_multiple_of(2)
            || layers == 0
            || layers > 256
            || context == 0
            || !rms_epsilon.is_finite()
            || rms_epsilon <= 0.0
            || !rope_freq_base.is_finite()
            || rope_freq_base <= 0.0
        {
            return Err("unsupported Qwen first-layer dimensions".into());
        }
        Ok(Self {
            embedding,
            feed_forward,
            heads,
            kv_heads,
            head_dim,
            layers,
            context,
            rms_epsilon,
            rope_freq_base,
            eos_token_id,
            qk_norm,
            has_attn_bias,
            output_tensor,
        })
    }

    pub fn kv_width(&self) -> usize {
        self.kv_heads * self.head_dim
    }

    /// Q projection and attention-output width: heads * head_dim, which
    /// differs from the hidden width on models where the declared head
    /// width is not embedding/heads.
    pub fn q_width(&self) -> usize {
        self.heads * self.head_dim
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
    pub kv_bytes: usize,
}

struct QwenSession<'a> {
    config: QwenConfig,
    kv: Vec<Vec<LayerKv<'a>>>,
    position: usize,
    budget: &'a BudgetTracker,
    first_q_l2: f32,
}

impl<'a> QwenSession<'a> {
    fn new(model: &WindowModel, budget: &'a BudgetTracker) -> Result<Self, String> {
        let config = QwenConfig::from_index(model.index())?;
        let kv = (0..config.layers).map(|_| Vec::new()).collect();
        Ok(Self {
            config,
            kv,
            position: 0,
            budget,
            first_q_l2: 0.0,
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

    /// Steps the transformer layers and KV cache without the output
    /// projection. Prompt positions before the last never need logits —
    /// the `output.weight` matvec (the largest tensor) is pure waste there.
    /// Layer math, order and rounding are untouched, so downstream logits
    /// are bit-identical.
    fn step_prefill(
        &mut self,
        model: &mut WindowModel,
        token_id: usize,
        cancel: &AtomicBool,
    ) -> Result<(), String> {
        if self.position >= self.config.context {
            return Err("token sequence exceeds Qwen context".into());
        }
        let mut hidden = model.read_row("token_embd.weight", token_id, self.budget, cancel)?;
        if hidden.values.len() != self.config.embedding {
            return Err("token embedding width does not match Qwen metadata".into());
        }
        for (layer, layer_kv) in self.kv.iter_mut().enumerate() {
            let result = forward_layer(
                model,
                layer,
                hidden,
                AttentionContext {
                    past: layer_kv,
                    position: self.position,
                },
                &self.config,
                self.budget,
                cancel,
                &mut |_, _, _| {},
            )?;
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
            layer_kv.push(LayerKv {
                _key: key,
                _value: value,
                _lease: _kv_lease,
            });
            hidden = next_hidden;
        }
        self.position += 1;
        Ok(())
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
        for (layer, layer_kv) in self.kv.iter_mut().enumerate() {
            let result = forward_layer(
                model,
                layer,
                hidden,
                AttentionContext {
                    past: layer_kv,
                    position: self.position,
                },
                &self.config,
                self.budget,
                cancel,
                &mut on_subop,
            )?;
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
            layer_kv.push(LayerKv {
                _key: key,
                _value: value,
                _lease: _kv_lease,
            });
            hidden = next_hidden;
            on_layer(layer, &hidden.values);
        }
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
        let logits = model.matvec(
            self.config.output_tensor,
            &normalized.values,
            self.budget,
            cancel,
        )?;
        if logits.values.iter().any(|value| !value.is_finite()) {
            return Err("non-finite output logits".into());
        }
        Ok(logits)
    }

    fn kv_bytes(&self) -> usize {
        self.kv
            .iter()
            .flat_map(|layer| layer.iter())
            .map(|entry| (entry._key.len() + entry._value.len()) * 2)
            .sum()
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

struct LayerKv<'a> {
    _key: Vec<u16>,
    _value: Vec<u16>,
    _lease: Lease<'a>,
}

struct AttentionContext<'a, 'b> {
    past: &'b [LayerKv<'a>],
    position: usize,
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
    forward_layer(
        model,
        0,
        hidden,
        AttentionContext {
            past: &[],
            position: 0,
        },
        &config,
        budget,
        cancel,
        &mut |_, _, _| {},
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
            // Intermediate positions only feed KV state; skip the output
            // projection (bit-identical downstream logits).
            session.step_prefill(model, token_id, cancel)?;
            None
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
    on_token: impl FnMut(usize) -> Result<(), String>,
) -> Result<GreedyResult, String> {
    generate_greedy_observed(
        model,
        prompt_ids,
        max_new_tokens,
        budget,
        cancel,
        |_| {},
        on_token,
    )
}

/// Like [`generate_greedy_with`], also reporting how many prompt tokens have
/// been read. Prompt reading is slow on the scalar path, so a UI needs it.
pub fn generate_greedy_observed(
    model: &mut WindowModel,
    prompt_ids: &[usize],
    max_new_tokens: usize,
    budget: &BudgetTracker,
    cancel: &AtomicBool,
    mut on_prompt: impl FnMut(usize),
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
    for (read, &token_id) in prompt_ids.iter().enumerate() {
        if read + 1 == prompt_ids.len() {
            let logits = session.step(model, token_id, cancel)?;
            next_id = argmax(&logits.values)?.0;
        } else {
            // KV-only step: identical state, no output.weight matvec.
            session.step_prefill(model, token_id, cancel)?;
        }
        on_prompt(read + 1);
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
    })
}

#[allow(clippy::too_many_arguments)]
fn forward_layer<'a>(
    model: &mut WindowModel,
    layer: usize,
    mut hidden: LeasedVector<'a>,
    attention_context: AttentionContext<'a, '_>,
    config: &QwenConfig,
    budget: &'a BudgetTracker,
    cancel: &AtomicBool,
    on_subop: &mut impl FnMut(usize, &str, &[f32]),
) -> Result<FirstLayerResult<'a>, String> {
    let prefix = format!("blk.{layer}");
    let attention_input = normalized(
        model,
        &format!("{prefix}.attn_norm.weight"),
        &hidden.values,
        config,
        budget,
        cancel,
    )?;
    on_subop(layer, "attn_norm", &attention_input.values);
    // Q/K/V share the same input activation: one grouped matvec quantizes
    // it once and keeps the small K/V rows in parallel with Q's.
    let mut qkv = model
        .matvec_multi(
            &[
                &format!("{prefix}.attn_q.weight"),
                &format!("{prefix}.attn_k.weight"),
                &format!("{prefix}.attn_v.weight"),
            ],
            &attention_input.values,
            budget,
            cancel,
        )?
        .into_iter();
    let mut q = qkv.next().ok_or("missing Q projection")?;
    let mut k = qkv.next().ok_or("missing K projection")?;
    let mut v = qkv.next().ok_or("missing V projection")?;
    if config.has_attn_bias {
        apply_bias(
            model,
            &format!("{prefix}.attn_q.bias"),
            &mut q.values,
            config.q_width(),
            budget,
            cancel,
        )?;
        apply_bias(
            model,
            &format!("{prefix}.attn_k.bias"),
            &mut k.values,
            config.kv_width(),
            budget,
            cancel,
        )?;
        apply_bias(
            model,
            &format!("{prefix}.attn_v.bias"),
            &mut v.values,
            config.kv_width(),
            budget,
            cancel,
        )?;
    }
    // Qwen3's per-head RMSNorm: applied to each head_dim slice before
    // RoPE, same mean-square formula as the full-width norms.
    if config.qk_norm {
        apply_head_norm(
            model,
            &format!("{prefix}.attn_q_norm.weight"),
            &mut q.values,
            config,
            budget,
            cancel,
        )?;
        apply_head_norm(
            model,
            &format!("{prefix}.attn_k_norm.weight"),
            &mut k.values,
            config,
            budget,
            cancel,
        )?;
    }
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
        attention_context.position,
        config.rope_freq_base,
    )?;
    // Trace names match llama.cpp: Qcur/Kcur are post-RoPE.
    on_subop(layer, "Qcur", &q.values);
    on_subop(layer, "Vcur", &v.values);
    drop(attention_input);
    apply_rope(
        &mut k.values,
        config.head_dim,
        attention_context.position,
        config.rope_freq_base,
    )?;
    on_subop(layer, "Kcur", &k.values);

    // KV cache entries are stored f16 like the pinned engine defaults.
    let kv_bytes = config.kv_width().checked_mul(4).ok_or("KV size overflow")?;
    let kv_lease = budget
        .try_admit(Material::Kv, kv_bytes as u64)
        .map_err(|e| format!("KV admission rejected: {e:?}"))?;
    let key: Vec<u16> = k.values.iter().map(|&v| f32_to_f16_bits(v)).collect();
    let value: Vec<u16> = v.values.iter().map(|&v| f32_to_f16_bits(v)).collect();
    drop(k);
    drop(v);
    let attention_values = attention(
        &q.values,
        attention_context.past,
        &key,
        &value,
        config,
        budget,
        cancel,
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
        config,
        budget,
        cancel,
    )?;
    on_subop(layer, "ffn_norm", &ffn_input.values);
    // gate/up share the same FFN input activation for the same reason.
    let mut gate_up = model
        .matvec_multi(
            &[
                &format!("{prefix}.ffn_gate.weight"),
                &format!("{prefix}.ffn_up.weight"),
            ],
            &ffn_input.values,
            budget,
            cancel,
        )?
        .into_iter();
    let mut gate = gate_up.next().ok_or("missing FFN gate projection")?;
    let up = gate_up.next().ok_or("missing FFN up projection")?;
    on_subop(layer, "ffn_gate", &gate.values);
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

// Mirrors the pinned engine's flash-attention chunk for f16 KV: Q is rounded
// to f16, scores use vec_dot_f16, the softmax is online (running max with
// rescale), and the V accumulator is stored in f16 via vec_mad_f16/scale_f16
// semantics (one fused f32 multiply-add rounded back to f16 per element).
fn attention<'a>(
    query: &[f32],
    past: &[LayerKv<'a>],
    key: &[u16],
    value: &[u16],
    config: &QwenConfig,
    budget: &'a BudgetTracker,
    cancel: &AtomicBool,
) -> Result<LeasedVector<'a>, String> {
    if query.len() != config.q_width()
        || key.len() != config.kv_width()
        || value.len() != config.kv_width()
    {
        return Err("attention projection width mismatch".into());
    }
    if past
        .iter()
        .any(|entry| entry._key.len() != key.len() || entry._value.len() != value.len())
    {
        return Err("cached KV width mismatch".into());
    }
    let mut output = LeasedVector::zeros(budget, Material::Activations, config.q_width())?;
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
            visit(&entry._key, &entry._value)?;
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

/// Qwen3 per-head RMSNorm: each `head_dim` slice of `values` is
/// normalized by its own mean square and scaled by the shared
/// `[head_dim]` weight, matching `ggml_rms_norm` on the reshaped Q/K.
fn apply_head_norm(
    model: &mut WindowModel,
    name: &str,
    values: &mut [f32],
    config: &QwenConfig,
    budget: &BudgetTracker,
    cancel: &AtomicBool,
) -> Result<(), String> {
    if !values.len().is_multiple_of(config.head_dim) {
        return Err(format!("{name}: Q/K width is not a whole number of heads"));
    }
    let weights = model.read_f32_vector(name, budget, cancel)?;
    if weights.values.len() != config.head_dim {
        return Err(format!("{name}: head-norm weight width mismatch"));
    }
    for head in values.chunks_exact_mut(config.head_dim) {
        let mean_square =
            head.iter().map(|value| value * value).sum::<f32>() / config.head_dim as f32;
        let inverse = (mean_square + config.rms_epsilon).sqrt().recip();
        if !inverse.is_finite() {
            return Err("non-finite head RMS normalization".into());
        }
        for (value, weight) in head.iter_mut().zip(&weights.values) {
            *value = *value * inverse * weight;
        }
    }
    Ok(())
}

fn apply_bias(
    model: &mut WindowModel,
    name: &str,
    values: &mut [f32],
    expected: usize,
    budget: &BudgetTracker,
    cancel: &AtomicBool,
) -> Result<(), String> {
    let bias = model.read_f32_vector(name, budget, cancel)?;
    if values.len() != expected || bias.values.len() != expected {
        return Err(format!("{name}: projection width mismatch"));
    }
    add_in_place(values, &bias.values)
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
            qk_norm: false,
            has_attn_bias: true,
            output_tensor: "output.weight",
        };
        let tracker = BudgetTracker::new(crate::budget::MemoryPlane::Dram, 1024).unwrap();
        let past = [LayerKv {
            _key: vec![f32_to_f16_bits(1.0), f32_to_f16_bits(0.0)],
            _value: vec![f32_to_f16_bits(2.0), f32_to_f16_bits(4.0)],
            _lease: tracker.try_admit(Material::Kv, 8).unwrap(),
        }];
        let cancel = AtomicBool::new(false);
        let output = attention(
            &[1.0, 0.0, 0.0, 1.0],
            &past,
            &[f32_to_f16_bits(0.0), f32_to_f16_bits(1.0)],
            &[f32_to_f16_bits(6.0), f32_to_f16_bits(8.0)],
            &config,
            &tracker,
            &cancel,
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
            qk_norm: false,
            has_attn_bias: true,
            output_tensor: "output.weight",
        };
        let tracker = BudgetTracker::new(crate::budget::MemoryPlane::Dram, 1024).unwrap();
        let past = [LayerKv {
            _key: vec![
                f32_to_f16_bits(-1.0),
                f32_to_f16_bits(-1.0),
                f32_to_f16_bits(-1.0),
                f32_to_f16_bits(-1.0),
            ],
            _value: vec![
                f32_to_f16_bits(1.001),
                f32_to_f16_bits(2.0),
                f32_to_f16_bits(3.0),
                f32_to_f16_bits(4.0),
            ],
            _lease: tracker.try_admit(Material::Kv, 16).unwrap(),
        }];
        let cancel = AtomicBool::new(false);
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
        )
        .unwrap();
        // Current token dominates (score 10 vs negative), so output ~ fp16 path.
        for value in &output.values {
            assert!((*value - 9.0).abs() < 0.05);
        }
    }
}
