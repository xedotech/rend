//! Experimental single-tensor compute probe. This is not a complete decoder or live CM proof.
use crate::tokenizer_probe;
use candle_core::quantized::{gguf_file, QMatMul};
use candle_core::{DType, Device, Module, Tensor};
use rend_core::budget::{BudgetTracker, Material, MemoryPlane};
use rend_core::models;
use rend_core::{gguf_bpe::GgufBpe, quant_window, qwen_window};
use std::fs::File;
use std::io::Write;
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

fn option<'a>(args: &'a [String], key: &str) -> Option<&'a str> {
    args.windows(2)
        .find(|pair| pair[0] == key)
        .map(|pair| pair[1].as_str())
}

/// Spawn this binary's args inside a Windows Job Object with a hard
/// commit cap. Experimental physical-enforcement probe; the
/// kernel-reported peak committed bytes are the evidence, not a product claim.
fn enforce_probe(args: &[String]) -> Result<(), String> {
    let limit_mib: f64 = option(args, "--limit-mib")
        .ok_or("provide --limit-mib N")?
        .parse()
        .map_err(|_| "invalid --limit-mib")?;
    if !limit_mib.is_finite() || limit_mib <= 0.0 || limit_mib > 65_536.0 {
        return Err("limit must be positive, finite and at most 65536 MiB".into());
    }
    let sep = args
        .iter()
        .position(|a| a == "--")
        .ok_or("usage: rend probe enforce --limit-mib N -- <child rend args...>")?;
    let child_args = &args[sep + 1..];
    if child_args.is_empty() {
        return Err("no child command after --".into());
    }
    #[cfg(not(windows))]
    {
        let _ = child_args;
        return Err("Job Object enforcement is Windows-only in this probe".into());
    }
    #[cfg(windows)]
    {
        let exe = std::env::current_exe().map_err(|e| format!("current_exe: {e}"))?;
        let mut cmd = crate::winjob::quote_arg(&exe.to_string_lossy());
        for a in child_args {
            cmd.push(' ');
            cmd.push_str(&crate::winjob::quote_arg(a));
        }
        let limit_bytes = (limit_mib * 1024.0 * 1024.0) as u64;
        eprintln!("rend enforce: child `{cmd}` under {limit_bytes}-byte Job Object commit cap");
        let run = crate::winjob::run_capped(&cmd, limit_bytes)?;
        println!(
            "Job-enforced run: exit {} ; kernel peak committed {} bytes ; elapsed {:.3}s ; cap {} bytes. Physical ceiling enforced by Windows Job Object (LIMIT_PROCESS_MEMORY commit cap); nonzero exit means the child exceeded the cap or failed.",
            run.exit_code, run.peak_process_memory_used, run.elapsed_s, limit_bytes
        );
        Ok(())
    }
}

pub fn command(args: &[String]) -> Result<(), String> {
    let kind = args.first().map(String::as_str);
    if kind == Some("enforce") {
        return enforce_probe(&args[1..]);
    }
    if !matches!(
        kind,
        Some(
            "tensor"
                | "window"
                | "row"
                | "row-values"
                | "logits"
                | "layer-trace"
                | "sub-trace"
                | "first-layer"
                | "one-position"
                | "sequence"
                | "generate"
                | "text"
                | "gguf-text"
        )
    ) {
        return Err(
            "usage: rend probe enforce --limit-mib N -- <child rend args...> | rend probe tensor|window|row|row-values|logits|layer-trace|sub-trace|first-layer|one-position|sequence|generate|text --model FILE.gguf [--tokenizer FILE.json --prompt TEXT] [--name TENSOR] --budget-mib N [--row N --column N] [--token-id N | --token-ids N,N,...] [--inspect-ids N,N,...] [--max-new-tokens N]".into(),
        );
    }
    let model = option(args, "--model").ok_or("provide --model FILE.gguf")?;
    let name = option(args, "--name").unwrap_or("blk.0.attn_q.weight");
    let budget_mib: f64 = option(args, "--budget-mib")
        .unwrap_or("64")
        .parse()
        .map_err(|_| "invalid --budget-mib")?;
    if !budget_mib.is_finite() || budget_mib <= 0.0 || budget_mib > 65_536.0 {
        return Err("budget must be positive, finite and at most 65536 MiB".into());
    }
    let limit = (budget_mib * 1024.0 * 1024.0) as u64;
    if limit == 0 {
        return Err("budget rounds to zero bytes".into());
    }
    let cancel = AtomicBool::new(false);
    let reference_rounding = args
        .iter()
        .any(|argument| argument == "--reference-activation-rounding");
    if reference_rounding
        && !matches!(
            kind,
            Some("logits" | "layer-trace" | "sub-trace" | "row" | "sequence" | "generate")
        )
    {
        return Err(
            "--reference-activation-rounding is only for logits, layer-trace, sub-trace, row, sequence or generate diagnostics"
                .into(),
        );
    }
    if kind == Some("layer-trace") {
        let token_ids = trace_token_ids(args)?;
        let tracker = BudgetTracker::new(MemoryPlane::Dram, limit).map_err(|e| format!("{e:?}"))?;
        let mut model = quant_window::WindowModel::open(Path::new(model))?;
        model.set_reference_activation_rounding(reference_rounding);
        let mut layers = Vec::new();
        let result = qwen_window::sequence_with_subops(
            &mut model,
            &token_ids,
            &tracker,
            &cancel,
            |_, values| layers.push(values.to_vec()),
            |_, _, _| {},
        )?;
        println!(
            "{{\"token_ids\":{token_ids:?},\"layers\":{layers:?},\"top_id\":{},\"top_logit\":{},\"owner_reservation_peak_bytes\":{},\"trace_copies_unbudgeted\":true}}",
            result.top_id,
            result.top_logit,
            tracker.peak()
        );
        return Ok(());
    }
    if kind == Some("sub-trace") {
        let token_ids = trace_token_ids(args)?;
        let tracker = BudgetTracker::new(MemoryPlane::Dram, limit).map_err(|e| format!("{e:?}"))?;
        let mut model = quant_window::WindowModel::open(Path::new(model))?;
        model.set_reference_activation_rounding(reference_rounding);
        let mut subops = Vec::new();
        let result = qwen_window::sequence_with_subops(
            &mut model,
            &token_ids,
            &tracker,
            &cancel,
            |_, _| {},
            |layer, name, values| {
                subops.push((format!("{name}-{layer}"), values.to_vec()));
            },
        )?;
        let mut entries = String::new();
        for (name, values) in &subops {
            entries.push_str(&format!("{name:?}:{values:?},"));
        }
        entries.pop();
        println!(
            "{{\"token_ids\":{token_ids:?},\"top_id\":{},\"subops\":{{{entries}}},\"owner_reservation_peak_bytes\":{},\"trace_copies_unbudgeted\":true}}",
            result.top_id,
            tracker.peak()
        );
        return Ok(());
    }
    if kind == Some("logits") {
        let token_id: usize = option(args, "--token-id")
            .ok_or("provide --token-id N")?
            .parse()
            .map_err(|_| "invalid --token-id")?;
        let inspected_ids =
            parse_token_ids(option(args, "--inspect-ids").ok_or("provide --inspect-ids N,N,...")?)?;
        let start = Instant::now();
        let tracker = BudgetTracker::new(MemoryPlane::Dram, limit).map_err(|e| format!("{e:?}"))?;
        let mut model = quant_window::WindowModel::open(Path::new(model))?;
        model.set_reference_activation_rounding(reference_rounding);
        let result = qwen_window::one_position(&mut model, token_id, &tracker, &cancel)?;
        let mut top = Vec::with_capacity(10);
        for (id, &logit) in result.logits.values.iter().enumerate() {
            let position = top
                .iter()
                .position(|&(_, value)| logit > value)
                .unwrap_or(top.len());
            if position < 10 {
                top.insert(position, (id, logit));
                top.truncate(10);
            }
        }
        let inspected = inspected_ids
            .iter()
            .map(|&id| {
                result
                    .logits
                    .values
                    .get(id)
                    .copied()
                    .map(|logit| (id, logit))
                    .ok_or_else(|| format!("inspected token ID {id} outside logits"))
            })
            .collect::<Result<Vec<_>, _>>()?;
        println!(
            "Qwen logits probe: token ID {token_id}; top10 {top:?}; inspected {inspected:?}; owner reservation peak {} / {} bytes, elapsed {:.3}s; diagnostic only, no reference parity, process ceiling or live CM claim",
            tracker.peak(),
            limit,
            start.elapsed().as_secs_f64()
        );
        return Ok(());
    }
    if kind == Some("text") {
        let tokenizer = option(args, "--tokenizer").ok_or("provide --tokenizer FILE.json")?;
        let prompt = option(args, "--prompt").ok_or("provide --prompt TEXT")?;
        let count: usize = option(args, "--max-new-tokens")
            .unwrap_or("16")
            .parse()
            .map_err(|_| "invalid --max-new-tokens")?;
        if !(1..=512).contains(&count) {
            return Err("--max-new-tokens must be 1..512".into());
        }
        let result = tokenizer_probe::text_probe(
            Path::new(model),
            Path::new(tokenizer),
            prompt,
            count,
            limit,
            &cancel,
            |chunk| {
                print!("{chunk}");
                std::io::stdout()
                    .flush()
                    .map_err(|e| format!("text output failed: {e}"))
            },
        )?;
        eprintln!(
            "\nRend raw-text probe: prompt IDs {:?}, generated IDs {:?}, {} decoded bytes, KV {} bytes, owner reservation peak {} / {} bytes, elapsed {:.3}s; tokenizer file-size floor only, no hard process ceiling, live CM or release chat claim",
            result.prompt_ids,
            result.generated_ids,
            result.text.len(),
            result.kv_bytes,
            result.reserved_peak_bytes,
            limit,
            result.elapsed_seconds
        );
        return Ok(());
    }
    if kind == Some("gguf-text") {
        let prompt = option(args, "--prompt").ok_or("provide --prompt TEXT")?;
        let count: usize = option(args, "--max-new-tokens")
            .unwrap_or("16")
            .parse()
            .map_err(|_| "invalid --max-new-tokens")?;
        if !(1..=512).contains(&count) {
            return Err("--max-new-tokens must be 1..512".into());
        }
        let result = gguf_text_probe(Path::new(model), prompt, count, limit, &cancel)?;
        print!("{}", result.text);
        eprintln!(
            "\nRend GGUF-native text probe: prompt IDs {:?}, generated IDs {:?}, {} decoded bytes, KV {} bytes, owner reservation peak {} / {} bytes, elapsed {:.3}s; GGUF-embedded BPE tokenizer (no external file), no hard process ceiling, live CM or release chat claim",
            result.prompt_ids,
            result.generated_ids,
            result.text.len(),
            result.kv_bytes,
            result.reserved_peak_bytes,
            limit,
            result.elapsed_seconds
        );
        return Ok(());
    }
    if matches!(kind, Some("sequence" | "generate")) {
        let ids =
            parse_token_ids(option(args, "--token-ids").ok_or("provide --token-ids N,N,...")?)?;
        if kind == Some("generate") {
            let count: usize = option(args, "--max-new-tokens")
                .unwrap_or("2")
                .parse()
                .map_err(|_| "invalid --max-new-tokens")?;
            if !(1..=512).contains(&count) {
                return Err("--max-new-tokens must be 1..512".into());
            }
            let result = greedy_probe(
                Path::new(model),
                &ids,
                count,
                limit,
                &cancel,
                reference_rounding,
            )?;
            println!(
                "Qwen greedy token-ID probe: prompt ids {:?}; generated ids {:?}; KV {} bytes; reserved peak {} bytes / budget {} bytes; elapsed {:.3}s; no tokenizer, hard process ceiling, live CM or release decode claim",
                ids, result.generated_ids, result.kv_bytes, result.reserved_peak_bytes, limit, result.elapsed_seconds
            );
            return Ok(());
        }
        let result = sequence_probe(Path::new(model), &ids, limit, &cancel, reference_rounding)?;
        println!(
            "Qwen token-ID sequence probe: input ids {:?}; argmax token id {}, logit {:.6}; KV {} bytes; reserved peak {} bytes / budget {} bytes; elapsed {:.3}s; no tokenizer, hard process ceiling, live CM or release decode claim",
            ids, result.top_id, result.top_logit, result.kv_bytes, result.reserved_peak_bytes, limit, result.elapsed_seconds
        );
        return Ok(());
    }
    if matches!(kind, Some("first-layer" | "one-position")) {
        let token_id: usize = option(args, "--token-id")
            .ok_or("provide --token-id N")?
            .parse()
            .map_err(|_| "invalid --token-id")?;
        if kind == Some("one-position") {
            let result = one_position_probe(Path::new(model), token_id, limit, &cancel)?;
            println!(
                "Qwen one-position probe: token id {token_id}; argmax token id {}, logit {:.6}; KV {} bytes; reserved peak {} bytes / budget {} bytes; elapsed {:.3}s; no tokenizer, multi-token decode, hard process ceiling, or live CM claim",
                result.top_id,
                result.top_logit,
                result.kv_bytes,
                result.reserved_peak_bytes,
                limit,
                result.elapsed_seconds
            );
            return Ok(());
        }
        let result = first_layer_probe(Path::new(model), token_id, limit, &cancel)?;
        println!(
            "Qwen first-layer probe: token id {token_id}; hidden mean {:.6}, Q norm {:.6}, KV {} bytes; reserved peak {} bytes / budget {} bytes; elapsed {:.3}s; one position-zero layer only, no generated token, live CM, or full-model fit claim",
            result.hidden_mean,
            result.q_l2,
            result.kv_bytes,
            result.reserved_peak_bytes,
            limit,
            result.elapsed_seconds
        );
        return Ok(());
    }
    if kind == Some("row-values") {
        let row: usize = option(args, "--row")
            .unwrap_or("0")
            .parse()
            .map_err(|_| "invalid --row")?;
        let tracker = BudgetTracker::new(MemoryPlane::Dram, limit).map_err(|e| format!("{e:?}"))?;
        let mut model = quant_window::WindowModel::open(Path::new(model))?;
        let values = model.read_row(name, row, &tracker, &cancel)?;
        println!("{:?}", values.values);
        return Ok(());
    }
    if kind == Some("row") {
        let row: usize = option(args, "--row")
            .unwrap_or("0")
            .parse()
            .map_err(|_| "invalid --row")?;
        let column: Option<usize> = option(args, "--column")
            .map(|value| value.parse().map_err(|_| "invalid --column"))
            .transpose()?;
        let ramp = args.iter().any(|argument| argument == "--ramp");
        if ramp && column.is_some() {
            return Err("--ramp and --column are mutually exclusive".into());
        }
        let result = window_probe_at(
            Path::new(model),
            name,
            limit,
            &cancel,
            Some(row),
            column,
            reference_rounding,
            ramp,
        )?;
        let input = if ramp {
            "ramp".to_string()
        } else {
            column.map_or("ones".to_string(), |column| {
                format!("basis column {column}")
            })
        };
        println!(
            "row-window sample: {name}, row {row}; dot of {input} {:.6}; reserved peak {} bytes / budget {} bytes; elapsed {:.3}s; one row only, no live CM or full-model fit claim",
            result.output_mean,
            result.reserved_peak_bytes,
            limit,
            result.elapsed_seconds
        );
        return Ok(());
    }
    if kind == Some("window") {
        let result = window_probe(Path::new(model), name, limit, &cancel)?;
        println!(
            "row-window probe: {name}; output mean {:.6}, first {:.6}; reserved peak {} bytes / budget {} bytes; elapsed {:.3}s; one tensor only, no live CM or full-model fit claim",
            result.output_mean,
            result.output_first.unwrap_or(f32::NAN),
            result.reserved_peak_bytes,
            limit,
            result.elapsed_seconds
        );
        return Ok(());
    }
    let result = probe(Path::new(model), name, limit, &cancel)?;
    println!(
        "tensor probe: {name}; value {:.6}; reserved peak {} bytes / budget {} bytes; elapsed {:.3}s; no live CM or full-model fit claim",
        result.output_mean,
        result.reserved_peak_bytes,
        limit,
        result.elapsed_seconds
    );
    Ok(())
}

fn parse_token_ids(text: &str) -> Result<Vec<usize>, String> {
    if text.is_empty() {
        return Err("token ID sequence is empty".into());
    }
    text.split(',')
        .map(|part| part.parse().map_err(|_| "invalid token ID sequence".into()))
        .collect()
}

fn trace_token_ids(args: &[String]) -> Result<Vec<usize>, String> {
    if let Some(list) = option(args, "--token-ids") {
        return parse_token_ids(list);
    }
    let token_id: usize = option(args, "--token-id")
        .ok_or("provide --token-id N or --token-ids N,N,...")?
        .parse()
        .map_err(|_| "invalid --token-id")?;
    Ok(vec![token_id])
}

pub fn window_probe(
    path: &Path,
    name: &str,
    limit_bytes: u64,
    cancel: &AtomicBool,
) -> Result<TensorProbe, String> {
    window_probe_at(path, name, limit_bytes, cancel, None, None, false, false)
}

#[allow(clippy::too_many_arguments)]
fn window_probe_at(
    path: &Path,
    name: &str,
    limit_bytes: u64,
    cancel: &AtomicBool,
    row: Option<usize>,
    column: Option<usize>,
    reference_rounding: bool,
    ramp: bool,
) -> Result<TensorProbe, String> {
    if cancel.load(Ordering::Relaxed) {
        return Err("cancelled before tensor load".into());
    }
    let start = Instant::now();
    let mut model = quant_window::WindowModel::open(path)?;
    model.set_reference_activation_rounding(reference_rounding);
    let info = model
        .index()
        .tensors
        .get(name)
        .ok_or_else(|| format!("tensor {name} not found"))?;
    let columns = *info.dimensions.first().ok_or("tensor has no dimensions")?;
    let input_bytes = columns.checked_mul(4).ok_or("input size overflow")?;
    let columns = usize::try_from(columns).map_err(|_| "input too large")?;
    let tracker =
        BudgetTracker::new(MemoryPlane::Dram, limit_bytes).map_err(|e| format!("{e:?}"))?;
    let _input_lease = tracker
        .try_admit(Material::Heap, input_bytes)
        .map_err(|e| format!("input admission rejected: {e:?}"))?;
    let mut input = vec![if column.is_some() { 0_f32 } else { 1_f32 }; columns];
    if ramp {
        for (index, value) in input.iter_mut().enumerate() {
            *value = ((index % 97) as f32 - 48.0) / 16.0;
        }
    }
    if let Some(column) = column {
        let selected = input
            .get_mut(column)
            .ok_or("basis column outside tensor width")?;
        *selected = 1.0;
    }
    let (output_mean, output_first) = if let Some(row) = row {
        let value = model.row_dot(name, row, &input, &tracker, cancel)?;
        (value, Some(value))
    } else {
        let output = model.matvec(name, &input, &tracker, cancel)?;
        (
            output.values.iter().sum::<f32>() / output.values.len() as f32,
            output.values.first().copied(),
        )
    };
    if !output_mean.is_finite() {
        return Err("non-finite tensor output mean".into());
    }
    Ok(TensorProbe {
        output_mean,
        output_first,
        reserved_peak_bytes: tracker.peak(),
        elapsed_seconds: start.elapsed().as_secs_f64(),
    })
}

#[derive(Debug)]
pub struct TensorProbe {
    pub output_mean: f32,
    pub output_first: Option<f32>,
    pub reserved_peak_bytes: u64,
    pub elapsed_seconds: f64,
}

pub struct FirstLayerProbe {
    pub hidden_mean: f32,
    pub q_l2: f32,
    pub kv_bytes: usize,
    pub reserved_peak_bytes: u64,
    pub elapsed_seconds: f64,
}

pub struct OnePositionProbe {
    pub top_id: usize,
    pub top_logit: f32,
    pub kv_bytes: usize,
    pub reserved_peak_bytes: u64,
    pub elapsed_seconds: f64,
}

pub struct GreedyProbe {
    pub generated_ids: Vec<usize>,
    pub kv_bytes: usize,
    pub reserved_peak_bytes: u64,
    pub elapsed_seconds: f64,
}

pub fn greedy_probe(
    path: &Path,
    prompt_ids: &[usize],
    max_new_tokens: usize,
    limit_bytes: u64,
    cancel: &AtomicBool,
    reference_rounding: bool,
) -> Result<GreedyProbe, String> {
    if cancel.load(Ordering::Relaxed) {
        return Err("cancelled before model forward".into());
    }
    let start = Instant::now();
    let tracker =
        BudgetTracker::new(MemoryPlane::Dram, limit_bytes).map_err(|e| format!("{e:?}"))?;
    let mut model = quant_window::WindowModel::open(path)?;
    model.set_reference_activation_rounding(reference_rounding);
    let result =
        qwen_window::generate_greedy(&mut model, prompt_ids, max_new_tokens, &tracker, cancel)?;
    Ok(GreedyProbe {
        generated_ids: result.token_ids,
        kv_bytes: result.kv_bytes,
        reserved_peak_bytes: tracker.peak(),
        elapsed_seconds: start.elapsed().as_secs_f64(),
    })
}

/// Raw-text probe using the GGUF-embedded byte-level BPE tokenizer instead of
/// the external HF tokenizer JSON. Same measurement surface as `text_probe`.
pub fn gguf_text_probe(
    model_path: &Path,
    prompt: &str,
    max_new_tokens: usize,
    limit_bytes: u64,
    cancel: &AtomicBool,
) -> Result<tokenizer_probe::TextProbe, String> {
    if cancel.load(Ordering::Relaxed) {
        return Err("cancelled before tokenizer load".into());
    }
    if prompt.is_empty() {
        return Err("prompt must not be empty".into());
    }
    let start = Instant::now();
    let tracker =
        BudgetTracker::new(MemoryPlane::Dram, limit_bytes).map_err(|e| format!("{e:?}"))?;
    let mut model = quant_window::WindowModel::open(model_path)?;
    model.set_reference_activation_rounding(true);
    let tokenizer = GgufBpe::load(model.index(), model_path)?;
    let prompt_ids = tokenizer.encode(prompt)?;
    if prompt_ids.is_empty() {
        return Err("prompt encoded to no tokens".into());
    }
    let ids: Vec<usize> = prompt_ids.iter().map(|id| *id as usize).collect();
    let mut pending = Vec::new();
    let mut streamed = String::new();
    let result = qwen_window::generate_greedy_with(
        &mut model,
        &ids,
        max_new_tokens,
        &tracker,
        cancel,
        |id| {
            let id = u32::try_from(id).map_err(|_| "generated token ID too large")?;
            if tokenizer.is_padding(id) {
                return Err(format!("model selected padded token ID {id}"));
            }
            if let Some(chunk) = tokenizer.push_token(&mut pending, id)? {
                streamed.push_str(&chunk);
            }
            Ok(())
        },
    )?;
    if !pending.is_empty() {
        streamed.push_str(&String::from_utf8_lossy(&pending));
    }
    let generated_u32 = result
        .token_ids
        .iter()
        .map(|id| u32::try_from(*id).map_err(|_| "generated token ID too large".to_string()))
        .collect::<Result<Vec<_>, _>>()?;
    let text = tokenizer.decode(&generated_u32)?;
    if !text.starts_with(&streamed) {
        return Err("streamed GGUF-BPE text disagrees with full decode".into());
    }
    Ok(tokenizer_probe::TextProbe {
        prompt_ids,
        generated_ids: result.token_ids,
        text,
        kv_bytes: result.kv_bytes,
        reserved_peak_bytes: tracker.peak(),
        elapsed_seconds: start.elapsed().as_secs_f64(),
    })
}

pub fn one_position_probe(
    path: &Path,
    token_id: usize,
    limit_bytes: u64,
    cancel: &AtomicBool,
) -> Result<OnePositionProbe, String> {
    sequence_probe(path, &[token_id], limit_bytes, cancel, false)
}

pub fn sequence_probe(
    path: &Path,
    token_ids: &[usize],
    limit_bytes: u64,
    cancel: &AtomicBool,
    reference_rounding: bool,
) -> Result<OnePositionProbe, String> {
    if cancel.load(Ordering::Relaxed) {
        return Err("cancelled before model forward".into());
    }
    let start = Instant::now();
    let tracker =
        BudgetTracker::new(MemoryPlane::Dram, limit_bytes).map_err(|e| format!("{e:?}"))?;
    let mut model = quant_window::WindowModel::open(path)?;
    model.set_reference_activation_rounding(reference_rounding);
    let result = qwen_window::sequence(&mut model, token_ids, &tracker, cancel)?;
    Ok(OnePositionProbe {
        top_id: result.top_id,
        top_logit: result.top_logit,
        kv_bytes: result.kv_bytes,
        reserved_peak_bytes: tracker.peak(),
        elapsed_seconds: start.elapsed().as_secs_f64(),
    })
}

pub fn first_layer_probe(
    path: &Path,
    token_id: usize,
    limit_bytes: u64,
    cancel: &AtomicBool,
) -> Result<FirstLayerProbe, String> {
    if cancel.load(Ordering::Relaxed) {
        return Err("cancelled before first layer".into());
    }
    let start = Instant::now();
    let tracker =
        BudgetTracker::new(MemoryPlane::Dram, limit_bytes).map_err(|e| format!("{e:?}"))?;
    let mut model = quant_window::WindowModel::open(path)?;
    let result = qwen_window::first_layer(&mut model, token_id, &tracker, cancel)?;
    let hidden_mean = result.hidden.values.iter().sum::<f32>() / result.hidden.values.len() as f32;
    if !hidden_mean.is_finite() {
        return Err("non-finite first-layer hidden mean".into());
    }
    let kv_bytes = (result.key.len() + result.value.len()) * 2;
    Ok(FirstLayerProbe {
        hidden_mean,
        q_l2: result.q_l2,
        kv_bytes,
        reserved_peak_bytes: tracker.peak(),
        elapsed_seconds: start.elapsed().as_secs_f64(),
    })
}

pub fn probe(
    path: &Path,
    name: &str,
    limit_bytes: u64,
    cancel: &AtomicBool,
) -> Result<TensorProbe, String> {
    if cancel.load(Ordering::Relaxed) {
        return Err("cancelled before tensor load".into());
    }
    models::check_gguf_header(path).map_err(|e| format!("invalid model header: {e}"))?;
    let start = Instant::now();
    let mut file = File::open(path).map_err(|e| e.to_string())?;
    let index = gguf_file::Content::read(&mut file).map_err(|e| e.to_string())?;
    let info = index
        .tensor_infos
        .get(name)
        .ok_or_else(|| format!("tensor {name} not found"))?;
    let (rows, columns) = info.shape.dims2().map_err(|e| e.to_string())?;
    let elements = info.shape.elem_count();
    let block_size = info.ggml_dtype.block_size();
    if !elements.is_multiple_of(block_size) {
        return Err("invalid quantized tensor shape".into());
    }
    let file_bytes = elements
        .checked_div(block_size)
        .and_then(|blocks| blocks.checked_mul(info.ggml_dtype.type_size()))
        .ok_or("tensor size overflow")? as u64;
    // Candle's GGUF path holds both a temporary raw buffer and its QTensor during load.
    // These are reservations, not measured physical RSS or an allocator hard limit.
    let weight_reservation = file_bytes
        .checked_mul(2)
        .ok_or("weight reservation overflow")?;
    let input_bytes = (columns as u64)
        .checked_mul(4)
        .ok_or("input size overflow")?;
    let output_bytes = (rows as u64).checked_mul(4).ok_or("output size overflow")?;
    let tracker =
        BudgetTracker::new(MemoryPlane::Dram, limit_bytes).map_err(|e| format!("{e:?}"))?;
    let _weight_lease = tracker
        .try_admit(Material::Weights, weight_reservation)
        .map_err(|e| format!("weight admission rejected: {e:?}"))?;
    let _input_lease = tracker
        .try_admit(Material::Heap, input_bytes)
        .map_err(|e| format!("input admission rejected: {e:?}"))?;
    let _output_lease = tracker
        .try_admit(Material::Activations, output_bytes)
        .map_err(|e| format!("output admission rejected: {e:?}"))?;
    if cancel.load(Ordering::Relaxed) {
        return Err("cancelled before tensor computation".into());
    }
    let device = Device::Cpu;
    let weight = index
        .tensor(&mut file, name, &device)
        .map_err(|e| format!("GGUF tensor load failed: {e}"))?;
    let matmul = QMatMul::from_qtensor(weight).map_err(|e| e.to_string())?;
    let input = Tensor::ones((1, columns), DType::F32, &device).map_err(|e| e.to_string())?;
    let output = matmul.forward(&input).map_err(|e| e.to_string())?;
    let output_mean = output
        .mean_all()
        .and_then(|value| value.to_scalar::<f32>())
        .map_err(|e| e.to_string())?;
    if !output_mean.is_finite() {
        return Err("non-finite tensor output".into());
    }
    Ok(TensorProbe {
        output_mean,
        output_first: None,
        reserved_peak_bytes: tracker.peak(),
        elapsed_seconds: start.elapsed().as_secs_f64(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn token_id_list_requires_unambiguous_numbers() {
        assert_eq!(parse_token_ids("0,9535").unwrap(), [0, 9535]);
        for input in ["", "0,", ",1", " 1", "1,-2", "1;2"] {
            assert!(parse_token_ids(input).is_err(), "accepted {input:?}");
        }
    }

    #[test]
    fn cancelled_probe_does_not_touch_model() {
        let cancelled = AtomicBool::new(true);
        assert!(probe(Path::new("missing.gguf"), "any", 1, &cancelled)
            .unwrap_err()
            .contains("cancelled"));
    }

    #[test]
    fn cancelled_one_position_does_not_touch_model() {
        let cancelled = AtomicBool::new(true);
        assert!(
            one_position_probe(Path::new("missing.gguf"), 0, 1, &cancelled)
                .err()
                .expect("cancelled probe must fail")
                .contains("cancelled")
        );
    }

    /// Encode parity between the GGUF-embedded BPE tokenizer and the pinned HF
    /// tokenizer across a corpus of tricky inputs. Skips when the pinned model
    /// or tokenizer assets are absent (e.g. CI without the curated model).
    #[test]
    fn gguf_bpe_matches_hf_on_corpus() {
        let model = Path::new("../../models/qwen2.5-0.5b-instruct-q3_k_m.gguf");
        let tok_json = Path::new("../../models/qwen2.5-0.5b-instruct-tokenizer.json");
        if !model.exists() || !tok_json.exists() {
            eprintln!("skipping: pinned model/tokenizer not present");
            return;
        }
        let index = rend_core::gguf_index::read_index(model).unwrap();
        let gguf = rend_core::gguf_bpe::GgufBpe::load(&index, model).unwrap();
        let hf = tokenizers::Tokenizer::from_file(tok_json).unwrap();
        let corpus = [
            "Hello",
            "!",
            "1+1=",
            "The sky is",
            "The capital of France is",
            "it's",
            "IT'LL",
            "we're",
            "don't STOP",
            "a  b",
            "a   b",
            "a\nb",
            "line1\n\nline2",
            "hello  ",
            "  padded",
            "12345",
            "version 3.14159",
            "foo_bar-baz",
            "say \"hi\"",
            "email@test.com",
            "https://example.com/x?y=1",
            "日本語のテキスト",
            "你好世界",
            "emoji 🚀 test",
            "\ttab\tseparated",
            "mixed CASE Words 99",
            "The quick brown fox jumps over the lazy dog",
            "def foo(x):\n    return x * 2",
            "<|im_start|>user",
            "special <|endoftext|> inside",
        ];
        let mut diffs = Vec::new();
        for text in corpus {
            let want: Vec<u32> = hf.encode(text, false).unwrap().get_ids().to_vec();
            let got = gguf.encode(text).unwrap();
            if want != got {
                diffs.push((text, want, got));
            }
        }
        assert!(diffs.is_empty(), "encode divergence: {diffs:?}");
    }

    /// Decode parity: tokens decoded through GGUF-BPE match the HF decode for
    /// the parity prompts' outputs.
    #[test]
    fn gguf_bpe_decode_matches_hf() {
        let model = Path::new("../../models/qwen2.5-0.5b-instruct-q3_k_m.gguf");
        let tok_json = Path::new("../../models/qwen2.5-0.5b-instruct-tokenizer.json");
        if !model.exists() || !tok_json.exists() {
            eprintln!("skipping: pinned model/tokenizer not present");
            return;
        }
        let index = rend_core::gguf_index::read_index(model).unwrap();
        let gguf = rend_core::gguf_bpe::GgufBpe::load(&index, model).unwrap();
        let hf = tokenizers::Tokenizer::from_file(tok_json).unwrap();
        let cases: &[&[u32]] = &[
            &[79608, 50, 11, 358],
            &[9535, 198],
            &[17, 3837, 43288, 66394],
            &[23983, 448, 264, 3281],
            &[12095, 13, 1084, 374],
        ];
        for ids in cases {
            let want = hf.decode(ids, false).unwrap();
            let got = gguf.decode(ids).unwrap();
            assert_eq!(want, got, "decode divergence for {ids:?}");
        }
    }
}
