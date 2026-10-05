use rend_core::budget::{BudgetTracker, Material, MemoryPlane};
use rend_core::{
    cool_scheduler::CoolScheduler, diagnose, genperf, gguf_bpe::GgufBpe, gguf_index, license,
    models, paths, proof, quant_window, qwen_window, silent_boost,
};
use std::env;
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, ExitCode, Stdio};
use std::sync::atomic::AtomicBool;
use std::time::Instant;

#[cfg(feature = "tensor-probe")]
mod tensor_probe;
#[cfg(feature = "tensor-probe")]
mod tokenizer_probe;
#[cfg(windows)]
mod winjob;

fn main() -> ExitCode {
    rend_core::power::run_at_full_speed();
    let args = env::args().skip(1).collect::<Vec<_>>();
    match run(&args) {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("rend: {error}");
            ExitCode::FAILURE
        }
    }
}
/// Reads `--key VALUE`. A repeated key or a key left in the last position
/// with no value is an error — both used to be silently ignored.
fn opt<'a>(args: &'a [String], key: &str) -> Result<Option<&'a str>, String> {
    let mut found = None;
    let mut i = 0;
    while i < args.len() {
        if args[i] == key {
            if found.is_some() {
                return Err(format!("{key} given twice"));
            }
            found = Some(
                args.get(i + 1)
                    .ok_or_else(|| format!("{key} needs a value"))?
                    .as_str(),
            );
            i += 2;
        } else {
            i += 1;
        }
    }
    Ok(found)
}
fn has(args: &[String], key: &str) -> bool {
    args.iter().any(|v| v == key)
}
fn parse_budget(args: &[String]) -> Result<u64, String> {
    if opt(args, "--budget-gib")?.is_some() && opt(args, "--budget-mib")?.is_some() {
        return Err("use --budget-gib or --budget-mib, not both".into());
    }
    if let Some(mib) = opt(args, "--budget-mib")? {
        let mib: f64 = mib.parse().map_err(|_| "invalid --budget-mib")?;
        if !mib.is_finite() || mib <= 0.0 || mib > 262_144.0 {
            return Err("budget must be between 0 and 256 GiB".into());
        }
        return Ok((mib * 1_048_576.0) as u64);
    }
    let gib: f64 = opt(args, "--budget-gib")?
        .unwrap_or("0.0625")
        .parse()
        .map_err(|_| "invalid --budget-gib")?;
    if !gib.is_finite() || gib <= 0.0 || gib > 256.0 {
        return Err("budget must be between 0 and 256 GiB".into());
    }
    Ok((gib * 1_073_741_824.0) as u64)
}
fn run(args: &[String]) -> Result<(), String> {
    match args.first().map(String::as_str) {
        Some("diagnose") => diagnose_cmd(&args[1..]),
        Some("proof") => proof_cmd(&args[1..]),
        Some("ai") => ai(&args[1..]),
        Some("models") => models(&args[1..]),
        Some("perf-launch") => perf_launch(&args[1..]),
        Some("silent-boost") => boost(&args[1..]),
        Some("license") => license_cmd(&args[1..]),
        Some("product-smoke") => {
            println!("Run scripts/product-smoke.sh to exercise the test suite and CLI gates.");
            Ok(())
        }
        #[cfg(feature = "tensor-probe")]
        Some("probe") => tensor_probe::command(&args[1..]),
        Some("help") | Some("--help") | None => {
            help();
            Ok(())
        }
        _ => Err("unknown command; run rend help".into()),
    }
}
/// Read-only scan of this PC. Findings are not failures: exit 0 either way.
fn diagnose_cmd(args: &[String]) -> Result<(), String> {
    let report = diagnose::scan();
    if has(args, "--json") {
        println!("{}", report.to_json());
    } else {
        println!("{}", report.to_text());
    }
    Ok(())
}
fn proof_cmd(args: &[String]) -> Result<(), String> {
    if args.first().map(String::as_str) != Some("capacity") {
        return Err("usage: rend proof capacity [--plane dram|vram|both] --input FILE [--budget-gib N|--budget-mib N] [--json]".into());
    }
    let plane = opt(args, "--plane")?.unwrap_or("dram");
    if !["dram", "vram", "both"].contains(&plane) {
        return Err("plane must be dram, vram, or both".into());
    }
    let budget = parse_budget(args)?;
    let json = has(args, "--json");
    let emit = |p: proof::Proof| {
        if json {
            println!("{}", p.json());
        } else {
            println!("{}", p.markdown());
        }
    };
    if plane != "vram" {
        if let Some(path) = opt(args, "--input")? {
            emit(proof::dram_file(Path::new(path), budget).map_err(|e| e.to_string())?);
        } else {
            emit(proof::Proof {
                plane: MemoryPlane::Dram,
                status: proof::Status::Unsupported,
                cm: None,
                wai: None,
                peak_resident_bytes: 0,
                limit_bytes: budget,
                effective_addressable_bytes: 0,
                method: "no workload",
                note: "Provide --input FILE; no synthetic gain is assumed.".into(),
            });
        }
    }
    if plane != "dram" {
        emit(proof::vram_skip());
    }
    if let Some(dir) = opt(args, "--experts-dir")? {
        let mode = if opt(args, "--moe")? == Some("dense") {
            proof::ExpertMode::Dense
        } else {
            proof::ExpertMode::Default
        };
        let p = proof::experts(Path::new(dir), budget, mode).map_err(|e| e.to_string())?;
        eprintln!(
            "structural expert mode {:?}: loaded {}, max hot {} (no live decode)",
            p.mode, p.loaded, p.hot_peak
        );
        emit(p.capacity);
    }
    Ok(())
}

fn ai(args: &[String]) -> Result<(), String> {
    if has(args, "--compare") {
        return Err(
            "A/B naive vs Rend decode is not implemented; no comparison can be claimed".into(),
        );
    }
    if opt(args, "--budget-mib")?.is_some()
        && opt(args, "--engine")?.unwrap_or("external") != "rend"
    {
        return Err("--budget-mib only applies to --engine rend".into());
    }
    let model = opt(args, "--model")?.ok_or("provide --model PATH.gguf")?;
    let path = Path::new(model);
    if !path.is_file()
        || path
            .extension()
            .and_then(|s| s.to_str())
            .is_none_or(|s| !s.eq_ignore_ascii_case("gguf"))
    {
        return Err("model must be an existing .gguf file".into());
    }
    models::check_gguf_header(path).map_err(|e| format!("invalid GGUF header: {e}"))?;
    let profile = match opt(args, "--profile")?.unwrap_or("laptop-8g") {
        "laptop-8g" => (512, 32),
        "double-capacity" => (1024, 64),
        _ => return Err("unknown profile".into()),
    };
    let prompt = opt(args, "--prompt")?.unwrap_or("Hello");
    let max_tokens: u32 = opt(args, "--max-tokens")?
        .unwrap_or("128")
        .parse()
        .map_err(|_| "invalid --max-tokens")?;
    if !(1..=512).contains(&max_tokens) {
        return Err("--max-tokens must be between 1 and 512".into());
    }
    let temperature: f32 = opt(args, "--temp")?
        .unwrap_or("0.7")
        .parse()
        .map_err(|_| "invalid --temp")?;
    if !temperature.is_finite() || !(0.0..=1.5).contains(&temperature) {
        return Err("--temp must be between 0 and 1.5".into());
    }
    match opt(args, "--engine")?.unwrap_or("external") {
        "external" => {
            if opt(args, "--draft-model")?.is_some() {
                return Err("--draft-model only works with --engine rend".into());
            }
        }
        "rend" => {
            let budget_mib: u64 = opt(args, "--budget-mib")?
                .unwrap_or("64")
                .parse()
                .map_err(|_| "invalid --budget-mib")?;
            if !(1..=65_536).contains(&budget_mib) {
                return Err("--budget-mib must be between 1 and 65536".into());
            }
            let draft_k: usize = opt(args, "--draft-k")?
                .unwrap_or("4")
                .parse()
                .map_err(|_| "invalid --draft-k")?;
            if !(1..=16).contains(&draft_k) {
                return Err("--draft-k must be between 1 and 16".into());
            }
            return ai_rend(
                path,
                prompt,
                max_tokens,
                temperature,
                has(args, "--raw"),
                budget_mib * 1024 * 1024,
                opt(args, "--draft-model")?.map(PathBuf::from),
                draft_k,
            );
        }
        other => {
            return Err(format!(
                "unknown --engine '{other}' (expected external|rend)"
            ))
        }
    }
    let engine = engine()?;
    let pace = CoolScheduler::laptop().sample();
    let batch = profile.1.min(pace.batch);
    eprintln!("Rend profile: ctx {}, batch {}, pacing {}. Engine is external; no model capacity gain is claimed.", profile.0, batch, pace.reason);
    let status = Command::new(engine)
        .args([
            "-m",
            model,
            "-p",
            prompt,
            "-c",
            &profile.0.to_string(),
            "-b",
            &batch.to_string(),
            "-n",
            &max_tokens.to_string(),
            "--temp",
            &temperature.to_string(),
            "--single-turn",
            "--no-display-prompt",
        ])
        .stdin(Stdio::null())
        .stdout(Stdio::inherit())
        .stderr(Stdio::inherit())
        .status()
        .map_err(|e| format!("engine failed: {e}"))?;
    if !status.success() {
        return Err(format!("engine exit: {status}"));
    }
    Ok(())
}

/// Incremental detokenizer + stdout writer shared by the sequential and
/// speculative decode loops — emitted tokens render identically either way.
struct TokenSink<'a> {
    eos: Option<usize>,
    tokenizer: &'a GgufBpe,
    pending: Vec<u8>,
    out: &'a mut dyn Write,
}

impl TokenSink<'_> {
    fn emit(&mut self, id: usize) -> Result<(), String> {
        if Some(id) == self.eos {
            return Ok(());
        }
        let id = u32::try_from(id).map_err(|_| "generated token ID too large")?;
        if self.tokenizer.is_padding(id) {
            return Err(format!("model selected padded token ID {id}"));
        }
        if let Some(chunk) = self.tokenizer.push_token(&mut self.pending, id)? {
            self.out
                .write_all(chunk.as_bytes())
                .and_then(|()| self.out.flush())
                .map_err(|e| format!("stdout: {e}"))?;
        }
        Ok(())
    }
}

/// Budget denials are the only speculative failures allowed to fall back —
/// real bugs must surface, not hide behind a sequential retry.
fn is_budget_denial(error: &str) -> bool {
    error.contains("Exceeded") || error.contains("admission rejected")
}

/// Experimental Rend-owned decode path: GGUF-native tokenizer + row-window
/// quantized decoder, greedy only. No external engine process is spawned.
/// Slow scalar kernels (seconds/token) — the value is the bounded footprint.
#[allow(clippy::too_many_arguments)]
fn ai_rend(
    path: &Path,
    prompt: &str,
    max_tokens: u32,
    temperature: f32,
    raw: bool,
    budget_bytes: u64,
    draft_model: Option<PathBuf>,
    draft_k: usize,
) -> Result<(), String> {
    if temperature > 0.0 {
        eprintln!("note: experimental Rend engine is greedy-only; ignoring --temp");
    }
    let text = if raw {
        prompt.to_string()
    } else {
        format!("<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n")
    };
    let tracker =
        BudgetTracker::new(MemoryPlane::Dram, budget_bytes).map_err(|e| format!("{e:?}"))?;
    let opening = Instant::now();
    let mut model = quant_window::WindowModel::open(path)?;
    model.set_reference_activation_rounding(true);
    let opened = opening.elapsed();
    let tokenizer = GgufBpe::load(model.index(), path)?;
    eprintln!(
        "rend-startup open_ms={} tokenizer_ms={}",
        opened.as_millis(),
        (opening.elapsed() - opened).as_millis()
    );
    // Optional speculative-decoding draft: must share the target's
    // vocabulary byte-for-byte or its token IDs mean different text.
    let mut draft = match &draft_model {
        Some(draft_path) => {
            let mut draft = quant_window::WindowModel::open(draft_path)
                .map_err(|e| format!("draft model: {e}"))?;
            draft.set_reference_activation_rounding(true);
            let draft_tokenizer = GgufBpe::load(draft.index(), draft_path)
                .map_err(|e| format!("draft tokenizer: {e}"))?;
            let (t_fp, d_fp) = (
                tokenizer.vocab_fingerprint(),
                draft_tokenizer.vocab_fingerprint(),
            );
            if t_fp != d_fp {
                return Err(format!(
                    "--draft-model vocabulary differs from the target (fingerprint {d_fp:016x} vs {t_fp:016x}); speculative decoding requires identical token bytes"
                ));
            }
            eprintln!(
                "speculation: draft={} k={draft_k} vocab fingerprint {t_fp:016x} (match)",
                draft_path.display()
            );
            Some(draft)
        }
        None => None,
    };
    let prompt_ids = tokenizer.encode(&text)?;
    let ids: Vec<usize> = prompt_ids.iter().map(|id| *id as usize).collect();
    let eos = qwen_window::QwenConfig::from_index(model.index())
        .ok()
        .and_then(|c| c.eos_token_id);
    let cancel = AtomicBool::new(false);
    let start = Instant::now();
    let stdout = std::io::stdout();
    let mut out = stdout.lock();
    let prompt_count = ids.len();
    let mut prompt_done = start;
    let mut sink = TokenSink {
        eos,
        tokenizer: &tokenizer,
        pending: Vec::new(),
        out: &mut out,
    };
    let (result, spec) = match draft.as_mut() {
        Some(draft) => {
            match qwen_window::generate_greedy_speculative(
                &mut model,
                draft,
                &ids,
                max_tokens as usize,
                draft_k,
                &tracker,
                &cancel,
                |read| {
                    if read == prompt_count {
                        prompt_done = Instant::now();
                    }
                },
                |id| sink.emit(id),
            ) {
                Ok((result, stats)) => (result, Some(stats)),
                // A budget rejection is a configuration fact, not a bug:
                // warn loudly and decode sequentially — never silently
                // bypass the shared ceiling.
                Err(e) if is_budget_denial(&e) => {
                    eprintln!(
                        "speculation disabled (shared budget cannot hold both models): {e}; decoding sequentially"
                    );
                    (
                        qwen_window::generate_greedy_observed(
                            &mut model,
                            &ids,
                            max_tokens as usize,
                            &tracker,
                            &cancel,
                            |read| {
                                if read == prompt_count {
                                    prompt_done = Instant::now();
                                }
                            },
                            |id| sink.emit(id),
                        )?,
                        None,
                    )
                }
                Err(e) => return Err(e),
            }
        }
        None => (
            qwen_window::generate_greedy_observed(
                &mut model,
                &ids,
                max_tokens as usize,
                &tracker,
                &cancel,
                |read| {
                    if read == prompt_count {
                        prompt_done = Instant::now();
                    }
                },
                |id| sink.emit(id),
            )?,
            None,
        ),
    };
    if !sink.pending.is_empty() {
        let tail = String::from_utf8_lossy(&sink.pending);
        out.write_all(tail.as_bytes())
            .map_err(|e| format!("stdout: {e}"))?;
    }
    out.write_all(b"\n").map_err(|e| format!("stdout: {e}"))?;
    let seconds = start.elapsed().as_secs_f64();
    let prompt_seconds = prompt_done.duration_since(start).as_secs_f64();
    let decode_seconds = (seconds - prompt_seconds).max(0.0);
    let decode_tokens = result.token_ids.len().saturating_sub(1);
    let tokens = result.token_ids.len();
    if env::var("REND_DEBUG_TOKEN_IDS").is_ok() {
        eprintln!("rend-token-ids {:?}", result.token_ids);
        let (nanos, calls) = quant_window::matvec_stats();
        eprintln!(
            "rend-matvec-stats calls={} total_ms={:.1}",
            calls,
            nanos as f64 / 1e6
        );
    }
    eprintln!(
        "Rend engine (experimental): {} tokens in {:.1}s ({:.2} tok/s), prompt {} tokens in {:.1}s ({:.2} tok/s), \
         decode {} tokens in {:.1}s ({:.2} tok/s), KV {} bytes, owner peak {} bytes. \
         AVX2/mmap row-parallel decode (scalar fallback); enforcement composes via `perf-launch --cap-mib`.",
        tokens,
        seconds,
        tokens as f64 / seconds,
        prompt_count,
        prompt_seconds,
        prompt_count as f64 / prompt_seconds.max(1e-9),
        decode_tokens,
        decode_seconds,
        decode_tokens as f64 / decode_seconds.max(1e-9),
        result.kv_bytes,
        tracker.peak()
    );
    let ram = model.ram_plan();
    let mib = |b: u64| b >> 20;
    let free = ram
        .available_at_open
        .map_or("unknown".to_string(), |b| format!("{} MiB", mib(b)));
    if ram.resident() {
        eprintln!(
            "weights: held in RAM ({} of {} MiB read in{}; {free} free at open)",
            mib(ram.warmed_bytes()),
            mib(ram.file_bytes),
            if ram.locked() { ", locked" } else { "" }
        );
    } else if ram.held_bytes > 0 {
        eprintln!(
            "weights: first {} of {} MiB pinned in RAM{} ({} read in), rest streamed from disk; {free} free at open",
            mib(ram.held_bytes),
            mib(ram.file_bytes),
            if ram.locked() { "" } else { " (lock refused)" },
            mib(ram.warmed_bytes())
        );
    } else {
        eprintln!(
            "weights: streamed from disk ({} MiB model; {free} free at open)",
            mib(ram.file_bytes)
        );
    }
    if let Some(stats) = &spec {
        eprintln!(
            "speculation: k={} rounds={} drafted={} accepted={} mean_accepted={:.2}/round",
            draft_k,
            stats.rounds,
            stats.drafted,
            stats.accepted,
            stats.accepted as f64 / stats.rounds.max(1) as f64,
        );
    }
    // One machine-readable line for the desktop app's live Proof.
    eprintln!(
        "rend-stats tokens={} seconds={:.3} prompt_s={:.3} decode_s={:.3} decode_toks={:.2} owner_peak={} limit={} weights={} kv={} activations={}",
        tokens,
        seconds,
        prompt_seconds,
        decode_seconds,
        decode_tokens as f64 / decode_seconds.max(1e-9),
        tracker.peak(),
        tracker.limit_bytes(),
        tracker.peak_by_material(Material::Weights),
        tracker.peak_by_material(Material::Kv),
        tracker.peak_by_material(Material::Activations),
    );
    if let Some(stats) = &spec {
        eprintln!(
            "rend-spec k={} rounds={} drafted={} accepted={}",
            draft_k, stats.rounds, stats.drafted, stats.accepted
        );
    }
    Ok(())
}
fn engine() -> Result<PathBuf, String> {
    if let Ok(path) = env::var("REND_LLAMA_CLI") {
        if Path::new(&path).is_file() {
            return Ok(path.into());
        }
        return Err("REND_LLAMA_CLI points to no file".into());
    }
    #[cfg(windows)]
    {
        let installed = paths::data_dir().join("engine/b11160/llama-completion.exe");
        let marker = paths::data_dir().join("engine/b11160/verified.sha256");
        if installed.is_file()
            && fs::read_to_string(marker).is_ok_and(|digest| {
                digest == "b144d125972c57eb30062524269b31bf981dfb81d36fad6a1494e18814a06acc"
            })
        {
            return Ok(installed);
        }
        let parent = env::current_exe()
            .map_err(|e| e.to_string())?
            .parent()
            .ok_or("no executable parent")?
            .to_path_buf();
        for name in ["llama-completion.exe", "llama-cli.exe"] {
            let path = parent.join("sidecar").join(name);
            if path.is_file() {
                return Ok(path);
            }
        }
    }
    let setup = if cfg!(windows) {
        "open Rend.exe → Settings → Get local engine, or set REND_LLAMA_CLI to a compatible local engine"
    } else {
        "set REND_LLAMA_CLI to a compatible local engine"
    };
    Err(format!(
        "GGUF backend missing: {setup}. The `gguf` in-process feature is not released."
    ))
}
fn models(args: &[String]) -> Result<(), String> {
    let cmd = args.first().map(String::as_str);
    if cmd == Some("inspect") {
        let path = opt(args, "--model")?.ok_or("provide --model FILE.gguf")?;
        let index = gguf_index::read_index(Path::new(path))?;
        println!(
            "GGUF v3 directory: architecture {}, {} tensors, {} metadata entries, alignment {}, data offset {}, file {} bytes; index bounds only, no decode or model-fit claim",
            index.architecture,
            index.tensors.len(),
            index.metadata_count,
            index.alignment,
            index.data_offset,
            index.file_bytes
        );
        if let Some(name) = opt(args, "--name")? {
            let tensor = index
                .tensors
                .get(name)
                .ok_or_else(|| format!("tensor {name} not found"))?;
            println!(
                "tensor {name}: GGML type {}, dimensions {:?}, absolute offset {}, encoded {} bytes",
                tensor.ggml_type, tensor.dimensions, tensor.offset, tensor.encoded_bytes
            );
        }
        if has(args, "--types") {
            let mut counts = std::collections::BTreeMap::<u32, usize>::new();
            for tensor in index.tensors.values() {
                *counts.entry(tensor.ggml_type).or_default() += 1;
            }
            for (ggml_type, count) in counts {
                println!("GGML type {ggml_type}: {count} tensors");
            }
        }
        if has(args, "--metadata") {
            for (key, value) in &index.metadata_scalars {
                println!("{key}: {value}");
            }
        }
        if let Some(token_id) = opt(args, "--token-id")? {
            let token_id: u64 = token_id.parse().map_err(|_| "invalid --token-id")?;
            let file = fs::File::open(path).map_err(|e| format!("GGUF token open failed: {e}"))?;
            let token = gguf_index::read_token(file, &index, token_id)?;
            println!("token {token_id}: {token:?}");
        }
        if let Some(prefix) = opt(args, "--prefix")? {
            for (name, tensor) in index
                .tensors
                .iter()
                .filter(|(name, _)| name.starts_with(prefix))
            {
                println!(
                    "{name}: type {}, dimensions {:?}, encoded {} bytes",
                    tensor.ggml_type, tensor.dimensions, tensor.encoded_bytes
                );
            }
        }
        return Ok(());
    }
    if cmd != Some("scan") && cmd != Some("list") {
        return Err(
            "usage: rend models scan|list [--dir DIR] or inspect --model FILE.gguf [--name TENSOR] [--types] [--metadata] [--token-id N] [--prefix PREFIX]"
                .into(),
        );
    }
    let dir = opt(args, "--dir")?
        .map(PathBuf::from)
        .unwrap_or_else(model_dir);
    if cmd == Some("scan") {
        fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
    }
    for entry in fs::read_dir(&dir).map_err(|e| format!("{}: {e}", dir.display()))? {
        let entry = entry.map_err(|e| e.to_string())?;
        if entry
            .path()
            .extension()
            .and_then(|s| s.to_str())
            .is_some_and(|s| s.eq_ignore_ascii_case("gguf"))
        {
            println!("{}", entry.path().display());
        }
    }
    Ok(())
}
fn model_dir() -> PathBuf {
    paths::models_dir()
}
fn perf_launch(args: &[String]) -> Result<(), String> {
    let split = args.iter().position(|s| s == "--");
    let command = split
        .and_then(|n| args.get(n + 1).map(String::as_str))
        .or(opt(args, "--cmd")?)
        .ok_or("use -- PROGRAM [ARGS...] or --cmd PROGRAM (no shell interpolation)")?;
    let pre = split.map(|n| &args[..n]).unwrap_or(args);
    if let Some(path) = opt(pre, "--prefetch")? {
        let done = genperf::advise(Path::new(path)).map_err(|e| e.to_string())?;
        if done.read_through {
            let mib = done.bytes as f64 / 1_048_576.0;
            eprintln!(
                "read ahead {:.1} MiB in {:.3} s ({:.0} MiB/s)",
                mib,
                done.seconds,
                mib / done.seconds.max(1e-9)
            );
        } else {
            eprintln!("advised {} bytes (OS hint)", done.bytes);
        }
    }
    if let Some(dir) = opt(pre, "--prefetch-dir")? {
        let done = genperf::advise_dir(Path::new(dir), 512).map_err(|e| e.to_string())?;
        eprintln!(
            "advised {} files, {:.1} MiB in {:.3} s",
            done.files,
            done.bytes as f64 / 1_048_576.0,
            done.seconds
        );
    }
    let rest: &[String] = split.map(|n| &args[n + 2..]).unwrap_or(&[]);
    if has(pre, "--priority") && !cfg!(windows) {
        return Err("--priority is implemented on Windows only".into());
    }
    if let Some(cap) = opt(pre, "--cap-mib")? {
        let cap_mib: f64 = cap.parse().map_err(|_| "invalid --cap-mib")?;
        if !cap_mib.is_finite() || cap_mib <= 0.0 || cap_mib > 1_048_576.0 {
            return Err("--cap-mib must be positive, finite and at most 1 TiB".into());
        }
        let limit_bytes = (cap_mib * 1024.0 * 1024.0) as u64;
        #[cfg(windows)]
        {
            let mut cmd = winjob::quote_arg(command);
            for a in rest {
                cmd.push(' ');
                cmd.push_str(&winjob::quote_arg(a));
            }
            let run = winjob::run_capped(&cmd, limit_bytes)?;
            eprintln!(
                "rend perf-launch: kernel peak committed {} bytes under {}-byte Job Object commit cap; elapsed {:.3}s",
                run.peak_process_memory_used, limit_bytes, run.elapsed_s
            );
            if run.exit_code == 0 {
                return Ok(());
            }
            return Err(format!(
                "workload exited {} under the memory cap",
                run.exit_code
            ));
        }
        #[cfg(not(windows))]
        {
            let _ = limit_bytes;
            return Err("--cap-mib enforcement is implemented on Windows Job Objects only; cgroup enforcement is a separate gate".into());
        }
    }
    let mut child = Command::new(command)
        .args(rest)
        .spawn()
        .map_err(|e| e.to_string())?;
    #[cfg(windows)]
    if has(pre, "--priority") {
        genperf::raise_priority(&child).map_err(|e| format!("priority: {e}"))?;
        eprintln!("priority: above normal set on the launched process");
    }
    let status = child.wait().map_err(|e| e.to_string())?;
    if status.success() {
        Ok(())
    } else {
        Err(format!("workload exited {status}"))
    }
}
fn state_path() -> PathBuf {
    paths::state_dir().join("boost.pid")
}
#[cfg(not(windows))]
fn boost_active(state: &Path) -> bool {
    fs::read_to_string(state)
        .ok()
        .and_then(|s| s.trim().parse::<u32>().ok())
        .is_some_and(|pid| Path::new(&format!("/proc/{pid}")).exists())
}
fn boost(args: &[String]) -> Result<(), String> {
    let state = state_path();
    match args.first().map(String::as_str) {
        Some("status") => {
            // Windows Silent Boost is the power-plan assist, not the Linux
            // read-ahead daemon — different mechanism, same command, both
            // report exactly what they changed.
            #[cfg(windows)]
            {
                let info = genperf::boost_status(&state.with_extension("winplan"));
                let state_text = if info.boost_active {
                    "ON: Rend switched the power plan (restore point saved)"
                } else {
                    "OFF: Rend has not switched the power plan"
                };
                println!("{state_text}; active plan: {}", info.scheme);
                Ok(())
            }
            #[cfg(not(windows))]
            {
                let active = boost_active(&state);
                if active {
                    let stats =
                        fs::read_to_string(state.with_extension("stats")).unwrap_or_else(|_| {
                            "advised_total=unknown\nwatched_file_advised=unknown".into()
                        });
                    let advised = stats
                        .lines()
                        .find_map(|line| line.strip_prefix("advised_total="))
                        .unwrap_or("unknown");
                    let watched = stats
                        .lines()
                        .find_map(|line| line.strip_prefix("watched_file_advised="))
                        .unwrap_or("unknown");
                    println!("ON: opt-in daemon PID is present; advisory calls: {advised}; watched file advised: {watched}");
                } else {
                    println!("OFF: no active daemon observed");
                }
                Ok(())
            }
        }
        Some("start") => {
            #[cfg(windows)]
            return genperf::boost_begin(&state.with_extension("winplan"))
                .map(|msg| println!("Silent Boost {msg}"));
            #[cfg(not(windows))]
            {
                if !cfg!(target_os = "linux") {
                    return Err(
                        "Silent Boost daemon is currently implemented for Linux only".into(),
                    );
                }
                if boost_active(&state) {
                    return Err("boost already running".into());
                }
                if state.exists() {
                    fs::remove_file(&state).map_err(|e| e.to_string())?;
                }
                let exe = env::current_exe().map_err(|e| e.to_string())?;
                let mut command = Command::new(exe);
                command.args(["silent-boost", "_run"]);
                if let Some(dir) = opt(args, "--watch-dir")? {
                    command.args(["--watch-dir", dir]);
                }
                if let Some(file) = opt(args, "--watch-file")? {
                    command.args(["--watch-file", file]);
                }
                command
                    .stdin(Stdio::null())
                    .stdout(Stdio::null())
                    .stderr(Stdio::null())
                    .spawn()
                    .map_err(|e| e.to_string())?;
                println!("Silent Boost requested (opt-in). Check `rend silent-boost status`.");
                Ok(())
            }
        }
        Some("stop") => {
            #[cfg(windows)]
            return genperf::boost_end(&state.with_extension("winplan"))
                .map(|msg| println!("Silent Boost {msg}"));
            #[cfg(not(windows))]
            {
                if state.exists() {
                    fs::remove_file(state).map_err(|e| e.to_string())?;
                }
                println!("Silent Boost stop requested.");
                Ok(())
            }
        }
        Some("_run") => {
            let watch = [opt(args, "--watch-file")?, opt(args, "--watch-dir")?]
                .into_iter()
                .flatten()
                .map(PathBuf::from)
                .collect::<Vec<_>>();
            silent_boost::run(&watch, &state, false).map_err(|e| e.to_string())
        }
        Some("bench") => {
            #[cfg(windows)]
            {
                // OFF/ON around the real switch: a fixed single-threaded CPU
                // probe timed under the current plan, then under High
                // performance, then the plan is restored — whatever the
                // numbers say is printed, including "no reliable gain".
                let winstate = state.with_extension("winplan");
                const PROBE_ITERS: u32 = 60_000_000;
                let before = genperf::boost_status(&winstate).scheme;
                let off = genperf::cpu_probe_seconds(PROBE_ITERS);
                if let Err(e) = genperf::boost_begin(&winstate) {
                    return Err(format!(
                        "probe OFF ({before}): {off:.3}s; could not switch plan to measure ON: {e}"
                    ));
                }
                let on = genperf::cpu_probe_seconds(PROBE_ITERS);
                let restore = genperf::boost_end(&winstate);
                let after = genperf::boost_status(&winstate).scheme;
                let ratio = off / on.max(1e-9);
                println!(
                    "Silent Boost bench (one pass, wall seconds): OFF ({before}) {off:.3}s → ON (high_performance) {on:.3}s → {ratio:.3}×"
                );
                if let Err(e) = restore {
                    return Err(format!(
                        "probe ran, but the power plan could not be restored: {e}"
                    ));
                }
                if (0.95..=1.05).contains(&ratio) {
                    println!("verdict: no reliable gain on this PC — probe spread exceeds the difference");
                } else if ratio > 1.05 {
                    println!(
                        "verdict: {ratio:.3}× faster under high_performance on this single probe"
                    );
                } else {
                    println!("verdict: probe was {ratio:.3}× — slower under high_performance; recorded as measured");
                }
                println!("plan restored to: {after}");
                Ok(())
            }
            #[cfg(not(windows))]
            {
                let file = opt(args, "--file")?.ok_or(
                    "bench needs --file PATH (photo/IDE multi-file presets need target fixtures)",
                )?;
                let script =
                    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../scripts/silent-boost-ab.sh");
                if !script.exists() {
                    return Err("benchmark script was not packaged".into());
                }
                let status = Command::new("sh")
                    .arg(script)
                    .arg(file)
                    .status()
                    .map_err(|e| e.to_string())?;
                if status.success() {
                    Ok(())
                } else {
                    Err(format!("bench exited {status}"))
                }
            }
        }
        _ => Err("usage: rend silent-boost start|stop|status|bench [--watch-dir DIR]".into()),
    }
}
fn license_path() -> PathBuf {
    env::var_os("REND_LICENSE_FILE")
        .map(PathBuf::from)
        .unwrap_or_else(|| paths::config_dir().join("entitlement.license"))
}
fn license_cmd(args: &[String]) -> Result<(), String> {
    match args.first().map(String::as_str) {
        Some("status") => {
            println!("{}", license::status(&license_path()));
            Ok(())
        }
        Some("import") => {
            let file = args.get(1).ok_or("provide license file path")?;
            license::import_unverified(Path::new(file), &license_path())
                .map_err(|e| e.to_string())?;
            println!("Imported. UNVERIFIED: issuer key and signature validation required before paid use.");
            Ok(())
        }
        _ => Err("usage: rend license status|import PATH".into()),
    }
}
fn help() {
    println!("Rend 0.1 greenfield preview\n proof capacity --plane dram|vram|both --input FILE [--budget-gib N|--budget-mib N] [--experts-dir DIR --moe default|dense] [--json]\n ai --model PATH.gguf [--profile laptop-8g|double-capacity] [--prompt TEXT] [--max-tokens 1..512] [--temp 0..1.5] [--engine external|rend [--budget-mib N]] [--raw]\n models scan|list [--dir DIR]\n models inspect --model FILE.gguf [--name TENSOR] [--types] [--metadata] [--token-id N] [--prefix PREFIX] (index bounds only)\n perf-launch [--prefetch FILE] [--prefetch-dir DIR] [--priority] [--cap-mib N] -- PROGRAM [ARGS...]\n diagnose [--json]  (read-only This PC scan)\n silent-boost start|stop|status|bench [--watch-dir DIR]\n license status|import PATH\n product-smoke");
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn invalid_comparison_is_rejected_before_engine_launch() {
        assert!(ai(&["--compare".into()])
            .unwrap_err()
            .contains("not implemented"));
    }
    #[test]
    fn vram_skip_exits_successfully() {
        assert!(proof_cmd(&["capacity".into(), "--plane".into(), "vram".into()]).is_ok());
    }
    #[test]
    fn a_flag_left_without_a_value_is_an_error() {
        assert!(opt(&["--engine".into()], "--engine")
            .unwrap_err()
            .contains("value"));
        let args = ["--model".into(), "m.gguf".into(), "--max-tokens".into()];
        assert!(opt(&args, "--max-tokens").unwrap_err().contains("value"));
        assert_eq!(opt(&args, "--model").unwrap(), Some("m.gguf"));
    }
    #[test]
    fn a_repeated_flag_is_an_error() {
        let args = [
            "--engine".into(),
            "rend".into(),
            "--engine".into(),
            "external".into(),
        ];
        assert!(opt(&args, "--engine").unwrap_err().contains("twice"));
    }
    #[test]
    fn budget_mib_only_applies_to_the_rend_engine() {
        let args = [
            "--model".into(),
            "m.gguf".into(),
            "--budget-mib".into(),
            "64".into(),
        ];
        assert!(ai(&args).unwrap_err().contains("--engine rend"));
        let mut rend = args.to_vec();
        rend.extend(["--engine".into(), "rend".into()]);
        // The budget gate passes; the nonexistent model is the next error.
        assert!(ai(&rend).unwrap_err().contains("model must be"));
    }
    #[test]
    fn proof_capacity_takes_mib_but_not_both_budget_units() {
        assert_eq!(
            parse_budget(&["--budget-mib".into(), "64".into()]).unwrap(),
            64 * 1024 * 1024
        );
        let both = parse_budget(&[
            "--budget-mib".into(),
            "64".into(),
            "--budget-gib".into(),
            "1".into(),
        ]);
        assert!(both.unwrap_err().contains("not both"));
    }
}
