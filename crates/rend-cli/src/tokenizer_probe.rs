//! Pinned Qwen tokenizer bridge for the optional Rend-owned decoder experiment.
//! Tokenizer storage is not a hard physical-memory allocation limit.
use rend_core::budget::{BudgetTracker, Material, MemoryPlane};
use rend_core::{gguf_index, quant_window, qwen_window};
use sha2::{Digest, Sha256};
use std::fs::File;
use std::io::Read;
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;
use tokenizers::Tokenizer;

pub const TOKENIZER_BYTES: u64 = 7_031_645;
pub const TOKENIZER_SHA256: &str =
    "c0382117ea329cdf097041132f6d735924b697924d6f6fc3945713e96ce87539";

pub struct TextProbe {
    pub prompt_ids: Vec<u32>,
    pub generated_ids: Vec<usize>,
    pub text: String,
    pub kv_bytes: usize,
    pub reserved_peak_bytes: u64,
    pub elapsed_seconds: f64,
}

fn verify_tokenizer(path: &Path, tracker: &BudgetTracker) -> Result<(), String> {
    let mut file = File::open(path).map_err(|e| format!("tokenizer open failed: {e}"))?;
    let bytes = file.metadata().map_err(|e| e.to_string())?.len();
    if bytes != TOKENIZER_BYTES {
        return Err(format!("tokenizer size mismatch: {bytes} bytes"));
    }
    let _lease = tracker
        .try_admit(Material::Heap, 1024 * 1024)
        .map_err(|e| format!("tokenizer hash buffer admission rejected: {e:?}"))?;
    let mut buffer = vec![0_u8; 1024 * 1024];
    let mut hasher = Sha256::new();
    loop {
        let read = file.read(&mut buffer).map_err(|e| e.to_string())?;
        if read == 0 {
            break;
        }
        hasher.update(&buffer[..read]);
    }
    let actual = format!("{:x}", hasher.finalize());
    if actual != TOKENIZER_SHA256 {
        return Err(format!("tokenizer SHA-256 mismatch: {actual}"));
    }
    Ok(())
}

pub fn text_probe(
    model_path: &Path,
    tokenizer_path: &Path,
    prompt: &str,
    max_new_tokens: usize,
    limit_bytes: u64,
    cancel: &AtomicBool,
    mut on_text: impl FnMut(&str) -> Result<(), String>,
) -> Result<TextProbe, String> {
    if cancel.load(Ordering::Relaxed) {
        return Err("cancelled before tokenizer load".into());
    }
    if prompt.is_empty() {
        return Err("prompt must not be empty".into());
    }
    let start = Instant::now();
    let tracker =
        BudgetTracker::new(MemoryPlane::Dram, limit_bytes).map_err(|e| format!("{e:?}"))?;
    verify_tokenizer(tokenizer_path, &tracker)?;
    // This is only a file-size floor for the tokenizer. Its deserialized maps,
    // allocator overhead and process working set need separate measurements.
    let _tokenizer_floor = tracker
        .try_admit(Material::Heap, TOKENIZER_BYTES)
        .map_err(|e| format!("tokenizer file-size floor admission rejected: {e:?}"))?;
    let tokenizer =
        Tokenizer::from_file(tokenizer_path).map_err(|e| format!("tokenizer parse failed: {e}"))?;
    let mut model = quant_window::WindowModel::open(model_path)?;
    // The pinned ggml CPU backend rounds activations into Q8 blocks before
    // quantized matmuls. Retain the direct-F32 path only for diagnostics.
    model.set_reference_activation_rounding(true);
    let gguf_tokens = model
        .index()
        .tokenizer_tokens
        .as_ref()
        .ok_or("GGUF tokenizer tokens missing")?
        .count;
    let tokenizer_tokens = tokenizer.get_vocab_size(true) as u64;
    if tokenizer_tokens > gguf_tokens {
        return Err(format!(
            "pinned tokenizer has {tokenizer_tokens} entries but GGUF has only {gguf_tokens}"
        ));
    }
    gguf_index::visit_tokens(
        File::open(model_path).map_err(|e| e.to_string())?,
        model.index(),
        |id, token| {
            if u64::from(id) < tokenizer_tokens {
                if tokenizer.id_to_token(id).as_deref() != Some(token) {
                    return Err(format!(
                        "pinned tokenizer disagrees with GGUF at token ID {id}"
                    ));
                }
            } else if token != format!("[PAD{id}]") {
                return Err(format!(
                    "GGUF token ID {id} is not the expected padded vocabulary entry"
                ));
            }
            Ok(())
        },
    )?;
    let prompt_ids = tokenizer
        .encode(prompt, false)
        .map_err(|e| format!("prompt tokenization failed: {e}"))?
        .get_ids()
        .to_vec();
    if prompt_ids.is_empty() {
        return Err("prompt encoded to no tokens".into());
    }
    let ids = prompt_ids.iter().map(|id| *id as usize).collect::<Vec<_>>();
    let mut stream = tokenizer.decode_stream(true);
    let mut streamed = String::new();
    let result = qwen_window::generate_greedy_with(
        &mut model,
        &ids,
        max_new_tokens,
        &tracker,
        cancel,
        |id| {
            let id = u32::try_from(id).map_err(|_| "generated token ID too large")?;
            if u64::from(id) >= tokenizer_tokens {
                return Err(format!("model selected padded token ID {id}"));
            }
            if let Some(chunk) = stream
                .step(id)
                .map_err(|e| format!("token decode failed: {e}"))?
            {
                on_text(&chunk)?;
                streamed.push_str(&chunk);
            }
            Ok(())
        },
    )?;
    let generated_u32 = result
        .token_ids
        .iter()
        .map(|id| u32::try_from(*id).map_err(|_| "generated token ID too large".to_string()))
        .collect::<Result<Vec<_>, _>>()?;
    let text = tokenizer
        .decode(&generated_u32, true)
        .map_err(|e| format!("full token decode failed: {e}"))?;
    let remainder = text
        .strip_prefix(&streamed)
        .ok_or("streamed text disagrees with full decode")?;
    if !remainder.is_empty() {
        on_text(remainder)?;
    }
    Ok(TextProbe {
        prompt_ids,
        generated_ids: result.token_ids,
        text,
        kv_bytes: result.kv_bytes,
        reserved_peak_bytes: tracker.peak(),
        elapsed_seconds: start.elapsed().as_secs_f64(),
    })
}
