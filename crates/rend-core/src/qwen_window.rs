//! Narrow Qwen2 token-ID forward experiment under owned-buffer leases.
//! It is not a tokenizer, hard process ceiling, or released decoder.
use crate::budget::{BudgetTracker, Lease, Material};
use crate::gguf_index::{Index, MetadataScalar};
use crate::quant_window::{LeasedVector, WindowModel};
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

pub struct FirstLayerResult<'a> {
    pub hidden: LeasedVector<'a>,
    pub key: Vec<f32>,
    pub value: Vec<f32>,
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
        self.step_with_trace(model, token_id, cancel, |_, _| {})
    }

    fn step_with_trace(
        &mut self,
        model: &mut WindowModel,
        token_id: usize,
        cancel: &AtomicBool,
        mut on_layer: impl FnMut(usize, &[f32]),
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
            .map(|entry| (entry._key.len() + entry._value.len()) * 4)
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
    _key: Vec<f32>,
    _value: Vec<f32>,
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
    let mut session = QwenSession::new(model, budget)?;
    let logits = session.step_with_trace(model, token_id, cancel, on_layer)?;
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
    let mut session = QwenSession::new(model, budget)?;
    if token_ids.is_empty() || token_ids.len() > session.config.context {
        return Err("token sequence must fit the nonempty Qwen context".into());
    }
    let mut logits = None;
    for &token_id in token_ids {
        drop(logits.take());
        logits = Some(session.step(model, token_id, cancel)?);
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
    })
}

fn forward_layer<'a>(
    model: &mut WindowModel,
    layer: usize,
    mut hidden: LeasedVector<'a>,
    attention_context: AttentionContext<'a, '_>,
    config: &QwenConfig,
    budget: &'a BudgetTracker,
    cancel: &AtomicBool,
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
        attention_context.position,
        config.rope_freq_base,
    )?;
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
    drop(attention_input);
    apply_rope(
        &mut k.values,
        config.head_dim,
        attention_context.position,
        config.rope_freq_base,
    )?;

    let kv_bytes = config.kv_width().checked_mul(8).ok_or("KV size overflow")?;
    let kv_lease = budget
        .try_admit(Material::Kv, kv_bytes as u64)
        .map_err(|e| format!("KV admission rejected: {e:?}"))?;
    let key = k.values.clone();
    let value = v.values.clone();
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
    add_in_place(&mut hidden.values, &attention_output.values)?;
    drop(attention_output);
    drop(attention_values);

    let ffn_input = normalized(
        model,
        &format!("{prefix}.ffn_norm.weight"),
        &hidden.values,
        config,
        budget,
        cancel,
    )?;
    let mut gate = model.matvec(
        &format!("{prefix}.ffn_gate.weight"),
        &ffn_input.values,
        budget,
        cancel,
    )?;
    let up = model.matvec(
        &format!("{prefix}.ffn_up.weight"),
        &ffn_input.values,
        budget,
        cancel,
    )?;
    if gate.values.len() != config.feed_forward || up.values.len() != config.feed_forward {
        return Err("Qwen feed-forward width disagrees with metadata".into());
    }
    for (gate_value, up_value) in gate.values.iter_mut().zip(&up.values) {
        *gate_value = (*gate_value / (1.0 + (-*gate_value).exp())) * up_value;
        if !gate_value.is_finite() {
            return Err("non-finite SwiGLU activation".into());
        }
    }
    drop(up);
    drop(ffn_input);
    let down = model.matvec(
        &format!("{prefix}.ffn_down.weight"),
        &gate.values,
        budget,
        cancel,
    )?;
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

fn attention<'a>(
    query: &[f32],
    past: &[LayerKv<'a>],
    key: &[f32],
    value: &[f32],
    config: &QwenConfig,
    budget: &'a BudgetTracker,
    cancel: &AtomicBool,
) -> Result<LeasedVector<'a>, String> {
    if query.len() != config.embedding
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
    let mut output = LeasedVector::zeros(budget, Material::Activations, config.embedding)?;
    let repeat = config.heads / config.kv_heads;
    let scale = (config.head_dim as f32).sqrt().recip();
    for head in 0..config.heads {
        if cancel.load(std::sync::atomic::Ordering::Relaxed) {
            return Err("cancelled during attention".into());
        }
        let q_offset = head * config.head_dim;
        let kv_offset = (head / repeat) * config.head_dim;
        let q = &query[q_offset..q_offset + config.head_dim];
        let score = |candidate: &[f32]| -> Result<f32, String> {
            let k = &candidate[kv_offset..kv_offset + config.head_dim];
            let dot = q.iter().zip(k).map(|(a, b)| a * b).sum::<f32>() * scale;
            if !dot.is_finite() {
                return Err("non-finite attention score".into());
            }
            Ok(dot)
        };
        let mut max_score = score(key)?;
        for entry in past {
            max_score = max_score.max(score(&entry._key)?);
        }
        let target = &mut output.values[q_offset..q_offset + config.head_dim];
        let mut normalizer = 0_f32;
        for entry in past {
            let weight = (score(&entry._key)? - max_score).exp();
            normalizer += weight;
            for (out, val) in target
                .iter_mut()
                .zip(&entry._value[kv_offset..kv_offset + config.head_dim])
            {
                *out += weight * val;
            }
        }
        let weight = (score(key)? - max_score).exp();
        normalizer += weight;
        for (out, val) in target
            .iter_mut()
            .zip(&value[kv_offset..kv_offset + config.head_dim])
        {
            *out += weight * val;
        }
        if !normalizer.is_finite() || normalizer <= 0.0 {
            return Err("invalid attention normalizer".into());
        }
        for out in target {
            *out /= normalizer;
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
            tokenizer_tokens: None,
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
        let past = [LayerKv {
            _key: vec![1.0, 0.0],
            _value: vec![2.0, 4.0],
            _lease: tracker.try_admit(Material::Kv, 16).unwrap(),
        }];
        let cancel = AtomicBool::new(false);
        let output = attention(
            &[1.0, 0.0, 0.0, 1.0],
            &past,
            &[0.0, 1.0],
            &[6.0, 8.0],
            &config,
            &tracker,
            &cancel,
        )
        .unwrap();
        let favored = (1.0_f32 / 2.0_f32.sqrt()).exp();
        let past_weight = favored / (favored + 1.0);
        assert!((output.values[0] - (past_weight * 2.0 + (1.0 - past_weight) * 6.0)).abs() < 1e-5);
        assert!((output.values[2] - ((1.0 - past_weight) * 2.0 + past_weight * 6.0)).abs() < 1e-5);
    }
}
