// Where does a decoded token's time go? Times every tensor's matvec once
// (as decode would call it) and reports each one's share and effective
// memory bandwidth, then compares the matvec sum to a real decode.
// Usage: REND_MODEL=path.gguf cargo run --release --example profile_decode
use rend_core::budget::{BudgetTracker, MemoryPlane};
use rend_core::quant_window::{self, WindowModel};
use rend_core::qwen_window;
use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::atomic::AtomicBool;
use std::time::Instant;

fn main() {
    let path = PathBuf::from(std::env::var("REND_MODEL").expect("set REND_MODEL"));
    let cancel = AtomicBool::new(false);
    let budget = BudgetTracker::new(MemoryPlane::Dram, 1 << 30).unwrap();
    let mut model = WindowModel::open(&path).unwrap();
    model.set_reference_activation_rounding(true);

    // Every 2-D weight a decode step multiplies by, in file order.
    let mut names: Vec<(String, usize, u64, u32)> = model
        .index()
        .tensors
        .iter()
        .filter(|(n, t)| {
            n.ends_with(".weight") && t.dimensions.len() == 2 && !n.contains("token_embd")
        })
        .map(|(n, t)| {
            (
                n.clone(),
                t.dimensions[0] as usize,
                t.encoded_bytes,
                t.ggml_type,
            )
        })
        .collect();
    // Tied embeddings: the output projection reads token_embd.
    if !names.iter().any(|(n, ..)| n == "output.weight") {
        if let Some(t) = model.index().tensors.get("token_embd.weight") {
            names.push((
                "token_embd.weight".into(),
                t.dimensions[0] as usize,
                t.encoded_bytes,
                t.ggml_type,
            ));
        }
    }
    let mut by_kind: BTreeMap<String, (f64, u64)> = BTreeMap::new();
    let mut total = 0.0;
    let mut total_bytes = 0u64;
    for _warm in 0..2 {
        by_kind.clear();
        total = 0.0;
        total_bytes = 0;
        for (name, cols, bytes, ty) in &names {
            let input = vec![0.01_f32; *cols];
            let t0 = Instant::now();
            let _ = model.matvec(name, &input, &budget, &cancel).unwrap();
            let s = t0.elapsed().as_secs_f64();
            let kind = name.rsplit('.').nth(1).unwrap_or(name).to_string();
            let e = by_kind.entry(format!("{kind} (type {ty})")).or_default();
            e.0 += s;
            e.1 += bytes;
            total += s;
            total_bytes += bytes;
        }
    }
    println!(
        "per-token matvec sum: {:.1} ms over {:.1} MB of weights ({:.2} GB/s)",
        total * 1e3,
        total_bytes as f64 / 1e6,
        total_bytes as f64 / total / 1e9
    );
    let mut rows: Vec<_> = by_kind.into_iter().collect();
    rows.sort_by(|a, b| b.1 .0.partial_cmp(&a.1 .0).unwrap());
    for (kind, (s, b)) in rows {
        println!(
            "  {kind:<28} {:>7.1} ms  {:>5.1}%  {:>6.1} MB  {:>5.2} GB/s",
            s * 1e3,
            s / total * 100.0,
            b as f64 / 1e6,
            b as f64 / s / 1e9
        );
    }

    // A real decode, for comparison with the matvec sum.
    let prompt = [9707usize, 11, 1879, 374, 264];
    quant_window::reset_matvec_stats();
    let t0 = Instant::now();
    let result = qwen_window::generate_greedy(&mut model, &prompt, 17, &budget, &cancel).unwrap();
    let wall = t0.elapsed().as_secs_f64();
    let (mv_ns, calls) = quant_window::matvec_stats();
    println!(
        "real run: {} tokens in {:.2} s; inside matvec {:.2} s ({:.0}%), {} matvec calls",
        result.token_ids.len(),
        wall,
        mv_ns as f64 / 1e9,
        mv_ns as f64 / 1e9 / wall * 100.0,
        calls
    );
}
