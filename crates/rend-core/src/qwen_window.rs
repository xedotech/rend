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

    /// Positions worth of per-position transient bytes a batched layer can
    /// touch at once (hidden/normed/QKV/attention/FFN buffers), plus a 25%
    /// margin — used to shrink the tile under tight budgets toward the
    /// serial path's footprint.
    fn batch_position_bytes(&self) -> u64 {
        let c = &self.config;
        let per_pos =
            (3 * c.embedding + 2 * c.q_width() + 2 * c.kv_width() + 3 * c.feed_forward) as u64 * 4
                + c.kv_width() as u64 * 4;
        per_pos + per_pos / 4
    }

    /// Largest tile that still fits under the remaining budget, clamped to
    /// the configured cap (`REND_PREFILL_TILE`, default `PREFILL_TILE`; the
    /// env override exists for honest serial-vs-batched A/B measurement).
    /// A tight budget degrades gracefully to size-1 tiles — the same
    /// footprint as the serial path.
    fn batch_tile(&self) -> usize {
        let avail = self
            .budget
            .limit_bytes()
            .saturating_sub(self.budget.current());
        let fit = avail / self.batch_position_bytes().max(1);
        (fit as usize).clamp(1, prefill_tile_cap())
    }

    /// Batched prefill: runs `token_ids` through all layers with one
    /// grouped matvec per tensor set instead of one per position. The
    /// per-position math is unchanged, so KV contents and downstream
    /// logits are bit-identical to serial [`step_prefill`]. Returns the
    /// final hidden state of every position (callers that only need the
    /// last one drop the rest, releasing their leases).
    fn prefill_positions(
        &mut self,
        model: &mut WindowModel,
        token_ids: &[usize],
        cancel: &AtomicBool,
    ) -> Result<Vec<LeasedVector<'a>>, String> {
        if token_ids.is_empty() {
            return Err("batched prefill needs at least one token".into());
        }
        if self
            .position
            .checked_add(token_ids.len())
            .is_none_or(|end| end > self.config.context)
        {
            return Err("token sequence exceeds Qwen context".into());
        }
        let mut hidden = Vec::with_capacity(token_ids.len());
        for &token_id in token_ids {
            let h = model.read_row("token_embd.weight", token_id, self.budget, cancel)?;
            if h.values.len() != self.config.embedding {
                return Err("token embedding width does not match Qwen metadata".into());
            }
            hidden.push(h);
        }
        let position_base = self.position;
        for (layer, layer_kv) in self.kv.iter_mut().enumerate() {
            let (next_hidden, entries, q_l2_first) = forward_layer_batch(
                model,
                layer,
                hidden,
                layer_kv,
                position_base,
                &self.config,
                self.budget,
                cancel,
            )?;
            if layer == 0 && position_base == 0 {
                self.first_q_l2 = q_l2_first;
            }
            layer_kv.extend(entries);
            hidden = next_hidden;
        }
        self.position += token_ids.len();
        Ok(hidden)
    }

    /// Drops the newest KV entries down to `keep` per layer — speculative
    /// verify rolls back rejected draft positions this way. Leases release
    /// on drop, so the owner accounting unwinds honestly. `position` is
    /// resynced to the real consumed count, not the requested keep (the
    /// draft session may hold fewer entries than `keep` asks to retain).
    fn truncate_kv(&mut self, keep: usize) {
        for layer_kv in &mut self.kv {
            layer_kv.truncate(keep);
        }
        self.position = self.kv_len();
    }

    fn kv_len(&self) -> usize {
        self.kv.first().map(Vec::len).unwrap_or(0)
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
        final_logits(model, &hidden.values, &self.config, self.budget, cancel)
    }

    fn kv_bytes(&self) -> usize {
        self.kv
            .iter()
            .flat_map(|layer| layer.iter())
            .map(|entry| (entry._key.len() + entry._value.len()) * 2)
            .sum()
    }
}

/// Output-projection tail shared by `step` and the batched prefill:
/// RMSNorm against `output_norm.weight`, then the `output.weight` (or tied
/// `token_embd.weight`) matvec. Identical math either way.
fn final_logits<'a>(
    model: &mut WindowModel,
    hidden: &[f32],
    config: &QwenConfig,
    budget: &'a BudgetTracker,
    cancel: &AtomicBool,
) -> Result<LeasedVector<'a>, String> {
    let normalized = normalized(model, "output_norm.weight", hidden, config, budget, cancel)?;
    let logits = model.matvec(config.output_tensor, &normalized.values, budget, cancel)?;
    if logits.values.iter().any(|value| !value.is_finite()) {
        return Err("non-finite output logits".into());
    }
    Ok(logits)
}

/// Batched variant of the output projection for speculative verify:
/// logits for every position in `hidden` (`position * vocab` layout).
fn final_logits_batch<'a>(
    model: &mut WindowModel,
    hidden: &[&[f32]],
    config: &QwenConfig,
    budget: &'a BudgetTracker,
    cancel: &AtomicBool,
) -> Result<LeasedVector<'a>, String> {
    let norm_w = model.read_f32_vector("output_norm.weight", budget, cancel)?;
    let mut normed = Vec::with_capacity(hidden.len());
    for h in hidden {
        normed.push(normalized_with(
            &norm_w.values,
            h,
            config,
            budget,
            "output_norm.weight",
        )?);
    }
    let inputs: Vec<&[f32]> = normed.iter().map(|v| v.values.as_slice()).collect();
    let logits = model
        .matvec_multi_batch(&[config.output_tensor], &inputs, budget, cancel)?
        .into_iter()
        .next()
        .ok_or("missing output projection")?;
    if logits.values.iter().any(|value| !value.is_finite()) {
        return Err("non-finite output logits".into());
    }
    Ok(logits)
}

fn argmax(logits: &[f32]) -> Result<(usize, f32), String> {
    logits
        .iter()
        .copied()
        .enumerate()
        .max_by(|left, right| left.1.total_cmp(&right.1))
        .ok_or_else(|| "empty output logits".into())
}

/// Prompt positions per prefill tile: bounds the temporary hidden/projection
/// buffers while still amortizing weight IO across the tile. llama.cpp's
/// default batch size is 512, but this decoder's win is a single weight
/// read per tile — 32 already removes most of the repeated IO.
const PREFILL_TILE: usize = 32;

/// `REND_PREFILL_TILE` caps the prompt tile — `1` degenerates to the serial
/// per-position schedule so before/after timings come from the same binary.
fn prefill_tile_cap() -> usize {
    std::env::var("REND_PREFILL_TILE")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .map(|v| v.clamp(1, 256))
        .unwrap_or(PREFILL_TILE)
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
    // Batched prefill: prompt positions run in tiles, one grouped matvec
    // per tensor per tile instead of one full forward per token. The
    // math is bit-identical to the serial path (same kernels, same
    // per-position activations, same causal attention order) — only the
    // weight IO amortizes.
    let mut last_hidden = None;
    let mut read = 0;
    while read < prompt_ids.len() {
        // The tile shrinks under tight budgets toward the serial footprint.
        let tile = session.batch_tile().min(prompt_ids.len() - read);
        let hiddens = session.prefill_positions(model, &prompt_ids[read..read + tile], cancel)?;
        last_hidden = hiddens.into_iter().last();
        read += tile;
        on_prompt(read);
    }
    let last_hidden = last_hidden.ok_or("greedy generation needs prompt tokens")?;
    // The 607 KB logits lease must release before decode — scoping it keeps
    // tight-budget runs from holding two vocab-sized buffers at once.
    let mut next_id = {
        let logits = final_logits(model, &last_hidden.values, &session.config, budget, cancel)?;
        argmax(&logits.values)?.0
    };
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

/// Acceptance bookkeeping for speculative decoding: proposals offered,
/// proposals accepted, and verify rounds — the mean accepted per round is
/// `accepted / rounds`.
pub struct SpecStats {
    pub drafted: usize,
    pub accepted: usize,
    pub rounds: usize,
}

/// Greedy speculative decoding: `draft` proposes up to `draft_k` tokens,
/// `target` verifies them in ONE batched pass (reusing `prefill_positions`),
/// and the longest matching greedy prefix is emitted. Emitted tokens are
/// bit-identical to `generate_greedy_observed` on the target alone — every
/// emitted token is either a draft proposal the target's own argmax matched
/// or the target's argmax directly. Both sessions admit all owner bytes
/// (weights scratch, activations, KV) against the same `budget`.
///
/// Round mechanics (positions are absolute sequence indices):
///   1. Draft catches up: any emitted token the draft has not consumed is
///      fed through `draft.step`; the last step's argmax is proposal 1.
///   2. Draft proposes `K` tokens via serial steps (each consumes the
///      previous proposal).
///   3. Target verify batch = [not-yet-consumed emitted tail] + proposals,
///      run through `prefill_positions`. A hidden state for the token at
///      position `j` yields the argmax distribution for `j+1`.
///   4. Proposals are checked in order; the first mismatch emits the
///      target's own choice as the correction and the round ends. All-K
///      matches emit the target's bonus argmax too — so every round emits
///      `accepted + 1` tokens (K+1 on a perfect round).
///   5. Rejected positions are unwound with `truncate_kv` on both sessions.
#[allow(clippy::too_many_arguments)]
pub fn generate_greedy_speculative(
    target: &mut WindowModel,
    draft: &mut WindowModel,
    prompt_ids: &[usize],
    max_new_tokens: usize,
    draft_k: usize,
    budget: &BudgetTracker,
    cancel: &AtomicBool,
    mut on_prompt: impl FnMut(usize),
    mut on_token: impl FnMut(usize) -> Result<(), String>,
) -> Result<(GreedyResult, SpecStats), String> {
    if prompt_ids.is_empty() || max_new_tokens == 0 {
        return Err("greedy generation needs prompt and output tokens".into());
    }
    if draft_k == 0 {
        return Err("speculative decoding needs --draft-k >= 1".into());
    }
    let mut target_session = QwenSession::new(target, budget)?;
    let mut draft_session = QwenSession::new(draft, budget)?;
    let plen = prompt_ids.len();
    let ctx = target_session
        .config
        .context
        .min(draft_session.config.context);
    if plen
        .checked_add(max_new_tokens - 1)
        .is_none_or(|total| total > ctx)
    {
        return Err("greedy generation exceeds Qwen context".into());
    }
    let eos = target_session.config.eos_token_id;
    let draft_eos = draft_session.config.eos_token_id;

    // Prefill both sessions. Draft first so the target's tiled prefill still
    // drives the prompt-progress callback the same way serial decode does.
    let mut draft_last = None;
    let mut read = 0;
    while read < plen {
        let tile = draft_session.batch_tile().min(plen - read);
        let hiddens =
            draft_session.prefill_positions(draft, &prompt_ids[read..read + tile], cancel)?;
        draft_last = hiddens.into_iter().last();
        read += tile;
    }
    let mut target_last = None;
    read = 0;
    while read < plen {
        let tile = target_session.batch_tile().min(plen - read);
        let hiddens =
            target_session.prefill_positions(target, &prompt_ids[read..read + tile], cancel)?;
        target_last = hiddens.into_iter().last();
        read += tile;
        on_prompt(read);
    }
    // Target's argmax for the first generated position — acts as the
    // round-0 prediction the draft's first proposal is checked against.
    // `None` afterwards: later rounds always carry an unconsumed tail
    // token, so `pos == base` can only occur on round 0.
    let mut first_choice = Some({
        let logits = final_logits(
            target,
            &target_last
                .ok_or("greedy generation needs prompt tokens")?
                .values,
            &target_session.config,
            budget,
            cancel,
        )?;
        argmax(&logits.values)?.0
    });
    let mut draft_choice = {
        let logits = final_logits(
            draft,
            &draft_last
                .ok_or("greedy generation needs prompt tokens")?
                .values,
            &draft_session.config,
            budget,
            cancel,
        )?;
        argmax(&logits.values)?.0
    };

    let mut out: Vec<usize> = Vec::with_capacity(max_new_tokens);
    let mut stats = SpecStats {
        drafted: 0,
        accepted: 0,
        rounds: 0,
    };
    while out.len() < max_new_tokens {
        let q_fill = plen + out.len(); // next sequence position to emit
        if q_fill >= ctx {
            break;
        }
        // (1) Draft catches up on emitted tokens it has not consumed; the
        //     last step's logits predict `q_fill` — the first proposal.
        while draft_session.position < q_fill {
            let tok = out[draft_session.position - plen];
            let logits = draft_session.step(draft, tok, cancel)?;
            draft_choice = argmax(&logits.values)?.0;
        }
        // (2) Draft proposes K tokens for positions q_fill..q_fill+K-1.
        let mut proposals = vec![draft_choice];
        stats.drafted += 1;
        let k = draft_k.min(ctx - q_fill);
        while proposals.len() < k {
            let logits = draft_session.step(draft, *proposals.last().unwrap(), cancel)?;
            let choice = argmax(&logits.values)?.0;
            proposals.push(choice);
            stats.drafted += 1;
            // Proposals beyond a draft EOS can never emit: if the target
            // agrees on EOS the run ends there, otherwise this proposal is
            // rejected and nothing after it is consulted.
            if Some(choice) == draft_eos || Some(choice) == eos {
                break;
            }
        }
        // (3) Verify batch: the target has not consumed the round's tail
        //     token yet — it goes first so its hidden state predicts
        //     `q_fill`; each proposal then predicts the next position.
        let mut inputs = Vec::with_capacity(proposals.len() + 1);
        for pos in target_session.position..q_fill {
            inputs.push(out[pos - plen]);
        }
        inputs.extend_from_slice(&proposals);
        let base = target_session.position; // absolute position of inputs[0]
        let hiddens = target_session.prefill_positions(target, &inputs, cancel)?;
        // logits[i] (from hiddens[i]) predicts position base+i+1. With the
        // tail this covers q_fill..=q_fill+k; on round 0 it covers
        // q_fill+1..=q_fill+k and `first_choice` covers q_fill itself.
        // One batched output projection reads the vocab tensor once for the
        // whole round — per-position logits would re-read it K+1 times.
        let hidden_refs: Vec<&[f32]> = hiddens.iter().map(|h| h.values.as_slice()).collect();
        let logits_all =
            final_logits_batch(target, &hidden_refs, &target_session.config, budget, cancel)?;
        let vocab = logits_all.values.len() / hiddens.len();
        // Target argmax for absolute position `pos`: `base` uses the saved
        // round-0 prediction; anything else comes from the batch logits.
        let choice_at = |pos: usize| -> Result<usize, String> {
            if pos == base {
                first_choice.ok_or("internal: missing prefill prediction".to_string())
            } else {
                let idx = pos - base - 1;
                argmax(&logits_all.values[idx * vocab..(idx + 1) * vocab]).map(|a| a.0)
            }
        };
        let (n, emitted) = spec_accept(&proposals, choice_at, q_fill)?;
        drop(logits_all);
        drop(hiddens);
        stats.accepted += n;
        stats.rounds += 1;
        // (4) Roll back consumed-but-unemitted positions on both sessions.
        target_session.truncate_kv(q_fill + n);
        draft_session.truncate_kv(q_fill + n);
        // (5) Emit: respect the token cap; a target EOS ends the run — and
        //     every emitted token came from the target's own argmax, so the
        //     stream is identical to sequential decoding.
        let mut stop = false;
        for tok in emitted {
            if out.len() >= max_new_tokens {
                break;
            }
            out.push(tok);
            on_token(tok)?;
            if Some(tok) == eos {
                stop = true;
                break;
            }
        }
        if stop {
            break;
        }
        first_choice = None; // consumed: later rounds always carry a tail
    }
    Ok((
        GreedyResult {
            token_ids: out,
            kv_bytes: target_session.kv_bytes() + draft_session.kv_bytes(),
        },
        stats,
    ))
}

/// Speculative acceptance: `proposals[i]` claims position `q_fill+i`.
/// `target_choice(pos)` is the target's own argmax for `pos`. Returns
/// `(accepted, emitted)` — the accepted prefix plus one target-token tail
/// (the correction on first mismatch, or the bonus argmax when every
/// proposal matched). Pure function of the target's argmaxes, so emitted
/// tokens are identical to sequential greedy decoding by construction.
fn spec_accept(
    proposals: &[usize],
    target_choice: impl Fn(usize) -> Result<usize, String>,
    q_fill: usize,
) -> Result<(usize, Vec<usize>), String> {
    let mut n = 0usize;
    let mut correction = None;
    for (i, &proposal) in proposals.iter().enumerate() {
        let choice = target_choice(q_fill + i)?;
        if choice == proposal {
            n += 1;
        } else {
            correction = Some(choice);
            break;
        }
    }
    let mut emitted: Vec<usize> = proposals[..n].to_vec();
    if n == proposals.len() {
        // Perfect round: the position after the last proposal is free.
        emitted.push(target_choice(q_fill + proposals.len())?);
    } else {
        emitted.push(correction.expect("rejection always sets a correction"));
    }
    Ok((n, emitted))
}

/// Decode phase timing for profiling (`REND_PROFILE=1`); zero cost when off.
pub mod phases {
    use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
    use std::sync::OnceLock;
    pub const NAMES: [&str; 8] = [
        "norms",
        "qkv matvec",
        "qkv post (bias/norm/rope/kv)",
        "attention",
        "attn_out matvec",
        "gate_up matvec",
        "swiglu",
        "down matvec",
    ];
    static NANOS: [AtomicU64; 8] = [const { AtomicU64::new(0) }; 8];
    static ON: OnceLock<AtomicBool> = OnceLock::new();
    pub fn enabled() -> bool {
        ON.get_or_init(|| AtomicBool::new(std::env::var_os("REND_PROFILE").is_some()))
            .load(Ordering::Relaxed)
    }
    pub fn add(phase: usize, since: Option<std::time::Instant>) {
        if let Some(t) = since {
            NANOS[phase].fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
        }
    }
    pub fn start() -> Option<std::time::Instant> {
        enabled().then(std::time::Instant::now)
    }
    pub fn take() -> Vec<(&'static str, u64)> {
        NAMES
            .iter()
            .zip(&NANOS)
            .map(|(n, v)| (*n, v.swap(0, Ordering::Relaxed)))
            .collect()
    }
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
    let t = phases::start();
    let attention_input = normalized(
        model,
        &format!("{prefix}.attn_norm.weight"),
        &hidden.values,
        config,
        budget,
        cancel,
    )?;
    on_subop(layer, "attn_norm", &attention_input.values);
    phases::add(0, t);
    let t = phases::start();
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
    phases::add(1, t);
    let t = phases::start();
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
    phases::add(2, t);
    let t = phases::start();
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
    phases::add(3, t);
    let t = phases::start();
    let attention_output = model.matvec(
        &format!("{prefix}.attn_output.weight"),
        &attention_values.values,
        budget,
        cancel,
    )?;
    phases::add(4, t);
    on_subop(layer, "kqv_out", &attention_values.values);
    on_subop(layer, "attn_out", &attention_output.values);
    add_in_place(&mut hidden.values, &attention_output.values)?;
    drop(attention_output);
    drop(attention_values);
    on_subop(layer, "ffn_inp", &hidden.values);

    let t = phases::start();
    let ffn_input = normalized(
        model,
        &format!("{prefix}.ffn_norm.weight"),
        &hidden.values,
        config,
        budget,
        cancel,
    )?;
    on_subop(layer, "ffn_norm", &ffn_input.values);
    phases::add(0, t);
    let t = phases::start();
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
    phases::add(5, t);
    let t = phases::start();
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
    phases::add(6, t);
    let t = phases::start();
    let down = model.matvec(
        &format!("{prefix}.ffn_down.weight"),
        &gate.values,
        budget,
        cancel,
    )?;
    phases::add(7, t);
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

/// Batched layer forward for prompt prefill and speculative verify: each
/// quantized tensor is read once per layer for all `hidden` positions
/// (weight IO amortizes across the batch), while every per-position vector
/// step — RMSNorm, optional biases/QK head norm, RoPE, causal attention,
/// SwiGLU, residual adds — runs the identical math as [`forward_layer`].
/// Returns the next hidden state per position plus this layer's KV entries
/// in position order (leases identical to the serial path).
#[allow(clippy::too_many_arguments)]
fn forward_layer_batch<'a>(
    model: &mut WindowModel,
    layer: usize,
    mut hidden: Vec<LeasedVector<'a>>,
    past: &[LayerKv<'a>],
    position_base: usize,
    config: &QwenConfig,
    budget: &'a BudgetTracker,
    cancel: &AtomicBool,
) -> Result<(Vec<LeasedVector<'a>>, Vec<LayerKv<'a>>, f32), String> {
    let positions = hidden.len();
    let prefix = format!("blk.{layer}");
    // Per-layer weight vectors are read once for the whole batch — values
    // are the same bytes a serial pass would re-read per position.
    let attn_norm_w =
        model.read_f32_vector(&format!("{prefix}.attn_norm.weight"), budget, cancel)?;
    let (q_norm_w, k_norm_w) = if config.qk_norm {
        (
            Some(model.read_f32_vector(&format!("{prefix}.attn_q_norm.weight"), budget, cancel)?),
            Some(model.read_f32_vector(&format!("{prefix}.attn_k_norm.weight"), budget, cancel)?),
        )
    } else {
        (None, None)
    };
    let (q_bias, k_bias, v_bias) = if config.has_attn_bias {
        (
            Some(model.read_f32_vector(&format!("{prefix}.attn_q.bias"), budget, cancel)?),
            Some(model.read_f32_vector(&format!("{prefix}.attn_k.bias"), budget, cancel)?),
            Some(model.read_f32_vector(&format!("{prefix}.attn_v.bias"), budget, cancel)?),
        )
    } else {
        (None, None, None)
    };
    let mut normed = Vec::with_capacity(positions);
    for h in &hidden {
        normed.push(normalized_with(
            &attn_norm_w.values,
            &h.values,
            config,
            budget,
            &format!("{prefix}.attn_norm.weight"),
        )?);
    }
    let inputs: Vec<&[f32]> = normed.iter().map(|v| v.values.as_slice()).collect();
    let mut qkv = model
        .matvec_multi_batch(
            &[
                &format!("{prefix}.attn_q.weight"),
                &format!("{prefix}.attn_k.weight"),
                &format!("{prefix}.attn_v.weight"),
            ],
            &inputs,
            budget,
            cancel,
        )?
        .into_iter();
    let mut q_all = qkv.next().ok_or("missing Q projection")?;
    let mut k_all = qkv.next().ok_or("missing K projection")?;
    let mut v_all = qkv.next().ok_or("missing V projection")?;
    drop(qkv);
    drop(normed);
    let (q_width, kv_width) = (config.q_width(), config.kv_width());
    if q_all.values.len() != q_width * positions
        || k_all.values.len() != kv_width * positions
        || v_all.values.len() != kv_width * positions
    {
        return Err("Qwen projection width disagrees with metadata".into());
    }
    let mut keys: Vec<Vec<u16>> = Vec::with_capacity(positions);
    let mut values: Vec<Vec<u16>> = Vec::with_capacity(positions);
    let mut leases: Vec<Lease<'a>> = Vec::with_capacity(positions);
    let mut q_l2_first = 0_f32;
    for p in 0..positions {
        // Order identical to the serial path: bias, QK head norm, RoPE,
        // then f16 rounding into the KV cache.
        if let Some(vb) = &v_bias {
            apply_bias_with(
                &vb.values,
                &mut v_all.values[p * kv_width..(p + 1) * kv_width],
                kv_width,
                &format!("{prefix}.attn_v.bias"),
            )?;
        }
        let q = &mut q_all.values[p * q_width..(p + 1) * q_width];
        let k = &mut k_all.values[p * kv_width..(p + 1) * kv_width];
        if let (Some(qb), Some(kb)) = (&q_bias, &k_bias) {
            apply_bias_with(&qb.values, q, q_width, &format!("{prefix}.attn_q.bias"))?;
            apply_bias_with(&kb.values, k, kv_width, &format!("{prefix}.attn_k.bias"))?;
        }
        if let (Some(qn), Some(kn)) = (&q_norm_w, &k_norm_w) {
            apply_head_norm_with(&qn.values, q, config)?;
            apply_head_norm_with(&kn.values, k, config)?;
        }
        let q_l2 = q.iter().map(|value| value * value).sum::<f32>().sqrt();
        if !q_l2.is_finite() {
            return Err("non-finite Q projection".into());
        }
        if p == 0 {
            q_l2_first = q_l2;
        }
        apply_rope(q, config.head_dim, position_base + p, config.rope_freq_base)?;
        apply_rope(k, config.head_dim, position_base + p, config.rope_freq_base)?;
        // KV cache entries are stored f16 like the pinned engine defaults;
        // the lease is identical to the serial path's (one per position).
        let kv_bytes = kv_width.checked_mul(4).ok_or("KV size overflow")?;
        leases.push(
            budget
                .try_admit(Material::Kv, kv_bytes as u64)
                .map_err(|e| format!("KV admission rejected: {e:?}"))?,
        );
        keys.push(k.iter().map(|&v| f32_to_f16_bits(v)).collect());
        values.push(
            v_all.values[p * kv_width..(p + 1) * kv_width]
                .iter()
                .map(|&v| f32_to_f16_bits(v))
                .collect(),
        );
    }
    drop(k_all);
    drop(v_all);
    // Causal attention per position: past entries first, then this batch's
    // own K/V prefix — the same visit order the serial path uses.
    let mut attn_inputs = Vec::with_capacity(positions);
    let mut attn_values: Vec<LeasedVector> = Vec::with_capacity(positions);
    for p in 0..positions {
        let mut chain: Vec<(&[u16], &[u16])> = Vec::with_capacity(past.len() + p + 1);
        for entry in past {
            chain.push((&entry._key, &entry._value));
        }
        for i in 0..=p {
            chain.push((&keys[i], &values[i]));
        }
        attn_values.push(attention_chain(
            &q_all.values[p * q_width..(p + 1) * q_width],
            &chain,
            config,
            budget,
            cancel,
        )?);
    }
    drop(q_all);
    for v in &attn_values {
        attn_inputs.push(v.values.as_slice());
    }
    let mut attn_out = model
        .matvec_multi_batch(
            &[&format!("{prefix}.attn_output.weight")],
            &attn_inputs,
            budget,
            cancel,
        )?
        .into_iter()
        .next()
        .ok_or("missing attention output projection")?;
    drop(attn_values);
    let embd = config.embedding;
    for (h, out) in hidden
        .iter_mut()
        .zip(attn_out.values.chunks_exact_mut(embd))
    {
        add_in_place(&mut h.values, out)?;
    }
    drop(attn_out);
    // FFN: norm once per position, gate/up batched, SwiGLU, down batched.
    let ffn_norm_w = model.read_f32_vector(&format!("{prefix}.ffn_norm.weight"), budget, cancel)?;
    let mut ffn_normed = Vec::with_capacity(positions);
    for h in &hidden {
        ffn_normed.push(normalized_with(
            &ffn_norm_w.values,
            &h.values,
            config,
            budget,
            &format!("{prefix}.ffn_norm.weight"),
        )?);
    }
    let ffn_inputs: Vec<&[f32]> = ffn_normed.iter().map(|v| v.values.as_slice()).collect();
    let mut gate_up = model
        .matvec_multi_batch(
            &[
                &format!("{prefix}.ffn_gate.weight"),
                &format!("{prefix}.ffn_up.weight"),
            ],
            &ffn_inputs,
            budget,
            cancel,
        )?
        .into_iter();
    let mut gate_all = gate_up.next().ok_or("missing FFN gate projection")?;
    let up_all = gate_up.next().ok_or("missing FFN up projection")?;
    drop(gate_up);
    drop(ffn_normed);
    let ff = config.feed_forward;
    if gate_all.values.len() != ff * positions || up_all.values.len() != ff * positions {
        return Err("Qwen feed-forward width disagrees with metadata".into());
    }
    for p in 0..positions {
        let gate = &mut gate_all.values[p * ff..(p + 1) * ff];
        let up = &up_all.values[p * ff..(p + 1) * ff];
        for (gate_value, up_value) in gate.iter_mut().zip(up) {
            *gate_value = (*gate_value / (1.0 + (-*gate_value).exp())) * up_value;
            if !gate_value.is_finite() {
                return Err("non-finite SwiGLU activation".into());
            }
        }
    }
    drop(up_all);
    let down_inputs: Vec<&[f32]> = gate_all
        .values
        .chunks_exact(ff)
        .map(|slice| slice as &[f32])
        .collect();
    let mut down_all = model
        .matvec_multi_batch(
            &[&format!("{prefix}.ffn_down.weight")],
            &down_inputs,
            budget,
            cancel,
        )?
        .into_iter()
        .next()
        .ok_or("missing FFN down projection")?;
    drop(gate_all);
    for (h, out) in hidden
        .iter_mut()
        .zip(down_all.values.chunks_exact_mut(embd))
    {
        add_in_place(&mut h.values, out)?;
    }
    drop(down_all);
    let entries = keys
        .into_iter()
        .zip(values)
        .zip(leases)
        .map(|((key, value), lease)| LayerKv {
            _key: key,
            _value: value,
            _lease: lease,
        })
        .collect();
    Ok((hidden, entries, q_l2_first))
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
    // The same angles serve every head: compute each once per call (the
    // identical expressions, so results do not change).
    let angles: Vec<(f32, f32)> = (0..half)
        .map(|pair| (position as f32 * base.powf(-((2 * pair) as f32) / head_dim as f32)).sin_cos())
        .collect();
    for head in values.chunks_exact_mut(head_dim) {
        for (pair, &(sin, cos)) in angles.iter().enumerate() {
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
    #[cfg(target_arch = "x86_64")]
    if f16x::available() {
        // SAFETY: features checked; equal lengths checked above.
        let sumf = unsafe { f16x::dot(x, y) };
        return if sumf.is_finite() {
            Ok(sumf)
        } else {
            Err("non-finite f16 dot".into())
        };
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

/// F16C/AVX2 forms of the attention f16 arithmetic. Hardware f16<->f32
/// conversion is exact one way and round-half-to-even the other, exactly
/// like `f16_to_f32`/`f32_to_f16_bits`, and every multiply-add keeps the
/// scalar lane order, so results are bit-identical to the scalar code.
#[cfg(target_arch = "x86_64")]
mod f16x {
    use std::arch::x86_64::*;

    pub fn available() -> bool {
        is_x86_feature_detected!("avx2")
            && is_x86_feature_detected!("fma")
            && is_x86_feature_detected!("f16c")
    }

    #[target_feature(enable = "avx2", enable = "fma", enable = "f16c")]
    #[inline]
    unsafe fn load8(p: *const u16) -> __m256 {
        _mm256_cvtph_ps(_mm_loadu_si128(p as *const __m128i))
    }

    #[target_feature(enable = "avx2", enable = "fma", enable = "f16c")]
    #[inline]
    unsafe fn store8(p: *mut u16, v: __m256) {
        _mm_storeu_si128(
            p as *mut __m128i,
            _mm256_cvtps_ph::<_MM_FROUND_TO_NEAREST_INT>(v),
        );
    }

    /// `vec_dot_f16`: four 8-lane accumulators over 32-wide steps, ggml's
    /// reduction order, scalar tail.
    ///
    /// SAFETY: features from [`available`]; `x.len() == y.len()`.
    #[target_feature(enable = "avx2", enable = "fma", enable = "f16c")]
    pub unsafe fn dot(x: &[u16], y: &[u16]) -> f32 {
        let n = x.len();
        let np = n & !31;
        let mut s = [_mm256_setzero_ps(); 4];
        let mut i = 0;
        while i < np {
            for (j, acc) in s.iter_mut().enumerate() {
                let a = load8(x.as_ptr().add(i + j * 8));
                let b = load8(y.as_ptr().add(i + j * 8));
                *acc = _mm256_fmadd_ps(a, b, *acc);
            }
            i += 32;
        }
        let s0 = _mm256_add_ps(s[0], s[2]);
        let s1 = _mm256_add_ps(s[1], s[3]);
        let s0 = _mm256_add_ps(s0, s1);
        let mut lanes = [0_f32; 8];
        _mm256_storeu_ps(lanes.as_mut_ptr(), s0);
        let t0 = [
            lanes[0] + lanes[4],
            lanes[1] + lanes[5],
            lanes[2] + lanes[6],
            lanes[3] + lanes[7],
        ];
        let mut sumf = (t0[0] + t0[1]) + (t0[2] + t0[3]);
        for k in np..n {
            sumf += super::f16_to_f32(x[k]) * super::f16_to_f32(y[k]);
        }
        sumf
    }

    /// `acc[k] = f16(f32(val[k]).mul_add(vs, f32(acc[k])))`.
    ///
    /// SAFETY: features from [`available`]; equal lengths.
    #[target_feature(enable = "avx2", enable = "fma", enable = "f16c")]
    pub unsafe fn mad(acc: &mut [u16], val: &[u16], vs: f32) {
        let n = acc.len() & !7;
        let s = _mm256_set1_ps(vs);
        let mut k = 0;
        while k < n {
            let v = _mm256_fmadd_ps(load8(val.as_ptr().add(k)), s, load8(acc.as_ptr().add(k)));
            store8(acc.as_mut_ptr().add(k), v);
            k += 8;
        }
        for k in n..acc.len() {
            acc[k] = super::f32_to_f16_bits(
                super::f16_to_f32(val[k]).mul_add(vs, super::f16_to_f32(acc[k])),
            );
        }
    }

    /// `acc[k] = f16(f32(acc[k]) * ms)`.
    ///
    /// SAFETY: features from [`available`].
    #[target_feature(enable = "avx2", enable = "fma", enable = "f16c")]
    pub unsafe fn scale(acc: &mut [u16], ms: f32) {
        let n = acc.len() & !7;
        let s = _mm256_set1_ps(ms);
        let mut k = 0;
        while k < n {
            store8(
                acc.as_mut_ptr().add(k),
                _mm256_mul_ps(load8(acc.as_ptr().add(k)), s),
            );
            k += 8;
        }
        for v in &mut acc[n..] {
            *v = super::f32_to_f16_bits(super::f16_to_f32(*v) * ms);
        }
    }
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
    let mut chain: Vec<(&[u16], &[u16])> = Vec::with_capacity(past.len() + 1);
    for entry in past {
        chain.push((&entry._key, &entry._value));
    }
    chain.push((key, value));
    attention_chain(query, &chain, config, budget, cancel)
}

/// Causal attention over an ordered (key, value) chain — every entry is
/// visited oldest-first, which is exactly the serial path's visit order.
/// The batched layer forward passes the already-cached prefix followed by
/// this batch's own prefix, so each position attends causally with
/// bit-identical online-softmax arithmetic.
fn attention_chain<'a>(
    query: &[f32],
    entries: &[(&[u16], &[u16])],
    config: &QwenConfig,
    budget: &'a BudgetTracker,
    cancel: &AtomicBool,
) -> Result<LeasedVector<'a>, String> {
    if query.len() != config.q_width() || entries.is_empty() {
        return Err("attention projection width mismatch".into());
    }
    if entries
        .iter()
        .any(|(k, v)| k.len() != config.kv_width() || v.len() != config.kv_width())
    {
        return Err("cached KV width mismatch".into());
    }
    let mut output = LeasedVector::zeros(budget, Material::Activations, config.q_width())?;
    let repeat = config.heads / config.kv_heads;
    let scale = (config.head_dim as f32).sqrt().recip();
    #[cfg(target_arch = "x86_64")]
    let fast = f16x::available();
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
                #[cfg(target_arch = "x86_64")]
                if fast {
                    // SAFETY: features checked once per call.
                    unsafe { f16x::scale(&mut vkq16, ms) };
                } else {
                    for acc in vkq16.iter_mut() {
                        *acc = f32_to_f16_bits(f16_to_f32(*acc) * ms);
                    }
                }
                #[cfg(not(target_arch = "x86_64"))]
                for acc in vkq16.iter_mut() {
                    *acc = f32_to_f16_bits(f16_to_f32(*acc) * ms);
                }
            } else {
                vs = (s - max_score).exp();
            }
            #[cfg(target_arch = "x86_64")]
            if fast {
                // SAFETY: features checked; `v` and `vkq16` are head_dim wide.
                unsafe { f16x::mad(&mut vkq16, v, vs) };
            } else {
                for (acc, val) in vkq16.iter_mut().zip(v) {
                    *acc = f32_to_f16_bits(f16_to_f32(*val).mul_add(vs, f16_to_f32(*acc)));
                }
            }
            #[cfg(not(target_arch = "x86_64"))]
            for (acc, val) in vkq16.iter_mut().zip(v) {
                *acc = f32_to_f16_bits(f16_to_f32(*val).mul_add(vs, f16_to_f32(*acc)));
            }
            sum_exp = sum_exp * ms + vs;
            Ok(())
        };
        for &(key_bits, value_bits) in entries {
            visit(key_bits, value_bits)?;
        }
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
    let weights = model.read_f32_vector(name, budget, cancel)?;
    normalized_with(&weights.values, source, config, budget, name)
}

/// RMSNorm against already-read weights — the batched path loads the row
/// once for every position instead of once per position. Identical math.
fn normalized_with<'a>(
    weights: &[f32],
    source: &[f32],
    config: &QwenConfig,
    budget: &'a BudgetTracker,
    name: &str,
) -> Result<LeasedVector<'a>, String> {
    if source.len() != config.embedding {
        return Err("Qwen normalization width mismatch".into());
    }
    if weights.len() != source.len() {
        return Err(format!("{name}: normalization weight width mismatch"));
    }
    let mut output = LeasedVector::zeros(budget, Material::Activations, source.len())?;
    let mean_square = source.iter().map(|value| value * value).sum::<f32>() / source.len() as f32;
    let inverse = (mean_square + config.rms_epsilon).sqrt().recip();
    if !inverse.is_finite() {
        return Err("non-finite RMS normalization".into());
    }
    for ((value, source), weight) in output.values.iter_mut().zip(source).zip(weights) {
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
    apply_head_norm_with(&weights.values, values, config)
}

/// Per-head RMSNorm against already-read weights — the batched path loads
/// the `[head_dim]` row once for every position. Identical math.
fn apply_head_norm_with(
    weights: &[f32],
    values: &mut [f32],
    config: &QwenConfig,
) -> Result<(), String> {
    for head in values.chunks_exact_mut(config.head_dim) {
        let mean_square =
            head.iter().map(|value| value * value).sum::<f32>() / config.head_dim as f32;
        let inverse = (mean_square + config.rms_epsilon).sqrt().recip();
        if !inverse.is_finite() {
            return Err("non-finite head RMS normalization".into());
        }
        for (value, weight) in head.iter_mut().zip(weights) {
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

/// Batched-path variant: bias row read once for all positions.
fn apply_bias_with(
    bias: &[f32],
    values: &mut [f32],
    expected: usize,
    name: &str,
) -> Result<(), String> {
    if values.len() != expected || bias.len() != expected {
        return Err(format!("{name}: projection width mismatch"));
    }
    add_in_place(values, bias)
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
    fn simd_f16_attention_math_is_bit_identical() {
        #[cfg(target_arch = "x86_64")]
        {
            if !f16x::available() {
                return;
            }
            let mut state = 0x2545_f491_4f6c_dd1d_u64;
            let mut next = move || {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                state
            };
            // Mixed magnitudes, including subnormal and near-overflow halves.
            let mut half = || -> u16 {
                let bits = (next() & 0xffff) as u16;
                if bits & 0x7c00 == 0x7c00 {
                    bits & 0xbfff
                } else {
                    bits
                }
            };
            for width in [64_usize, 128, 40] {
                for _ in 0..2_000 {
                    let x: Vec<u16> = (0..width).map(|_| half()).collect();
                    let y: Vec<u16> = (0..width).map(|_| half()).collect();
                    // Scalar reference: the pre-SIMD loop.
                    let mut sum = [[0_f32; 8]; 4];
                    let np = width & !31;
                    let mut i = 0;
                    while i < np {
                        for (j, lane) in sum.iter_mut().enumerate() {
                            for (l, acc) in lane.iter_mut().enumerate() {
                                *acc = f16_to_f32(x[i + j * 8 + l])
                                    .mul_add(f16_to_f32(y[i + j * 8 + l]), *acc);
                            }
                        }
                        i += 32;
                    }
                    let [mut s0, mut s1, s2, s3] = sum;
                    for (a, (b, (c, d))) in s0.iter_mut().zip(s1.iter_mut().zip(s2.iter().zip(&s3)))
                    {
                        *a += c;
                        *b += d;
                        *a += *b;
                    }
                    let sum = [s0];
                    let t0: Vec<f32> = (0..4).map(|m| sum[0][m] + sum[0][m + 4]).collect();
                    let mut want = (t0[0] + t0[1]) + (t0[2] + t0[3]);
                    for k in np..width {
                        want += f16_to_f32(x[k]) * f16_to_f32(y[k]);
                    }
                    // SAFETY: features checked; equal widths.
                    let got = unsafe { f16x::dot(&x, &y) };
                    assert_eq!(want.to_bits(), got.to_bits(), "dot width {width}");

                    let vs = f16_to_f32(half()).clamp(-2.0, 2.0);
                    let mut acc_simd = x.clone();
                    let want_mad: Vec<u16> = x
                        .iter()
                        .zip(&y)
                        .map(|(a, v)| f32_to_f16_bits(f16_to_f32(*v).mul_add(vs, f16_to_f32(*a))))
                        .collect();
                    // SAFETY: features checked; equal widths.
                    unsafe { f16x::mad(&mut acc_simd, &y, vs) };
                    assert_eq!(want_mad, acc_simd, "mad width {width}");

                    let want_scale: Vec<u16> = x
                        .iter()
                        .map(|a| f32_to_f16_bits(f16_to_f32(*a) * vs))
                        .collect();
                    let mut scaled = x.clone();
                    // SAFETY: features checked.
                    unsafe { f16x::scale(&mut scaled, vs) };
                    assert_eq!(want_scale, scaled, "scale width {width}");
                }
            }
        }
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
    fn spec_accept_emits_exactly_target_argmax_sequence() {
        // Target argmax oracle: fixed table position -> token.
        let table = |pos: usize| -> Result<usize, String> {
            Ok(match pos {
                10 => 41,
                11 => 42,
                12 => 43,
                13 => 99,
                _ => 7,
            })
        };
        // All three proposals match: bonus token is target's own choice at 13.
        let (n, emitted) = spec_accept(&[41, 42, 43], table, 10).unwrap();
        assert_eq!(n, 3);
        assert_eq!(emitted, vec![41, 42, 43, 99]);
        // First proposal wrong: only the target's correction emits.
        let (n, emitted) = spec_accept(&[55, 42, 43], table, 10).unwrap();
        assert_eq!(n, 0);
        assert_eq!(emitted, vec![41]);
        // Mid-round miss: accepted prefix + target correction, nothing after.
        let (n, emitted) = spec_accept(&[41, 77, 43], table, 10).unwrap();
        assert_eq!(n, 1);
        assert_eq!(emitted, vec![41, 42]);
        // A single proposal always yields exactly one target token.
        let (n, emitted) = spec_accept(&[41], table, 10).unwrap();
        assert_eq!(n, 1);
        assert_eq!(emitted, vec![41, 42]);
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
