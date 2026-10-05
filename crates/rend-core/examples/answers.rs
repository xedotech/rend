// What a chat user waits for: several answers in a row, either reopening
// the model for each one (the app before cf0fa24) or keeping it open.
// Usage: REND_MODEL=path.gguf cargo run --release --example answers -- [reopen|keep] [answers] [tokens]
use rend_core::budget::{BudgetTracker, MemoryPlane};
use rend_core::gguf_bpe::GgufBpe;
use rend_core::quant_window::WindowModel;
use rend_core::qwen_window;
use std::path::PathBuf;
use std::sync::atomic::AtomicBool;
use std::time::Instant;

const QUESTIONS: [&str; 3] = [
    "What is the capital of France?",
    "Name three planets in our solar system.",
    "Why is the sky blue? Answer in one sentence.",
];

fn main() {
    let path = PathBuf::from(std::env::var("REND_MODEL").expect("set REND_MODEL"));
    let args: Vec<String> = std::env::args().skip(1).collect();
    let keep = args.first().map_or(true, |m| m == "keep");
    let answers: usize = args.get(1).and_then(|v| v.parse().ok()).unwrap_or(3);
    let tokens: usize = args.get(2).and_then(|v| v.parse().ok()).unwrap_or(16);
    let budget = BudgetTracker::new(MemoryPlane::Dram, 4 << 30).unwrap();
    let cancel = AtomicBool::new(false);
    let mut kept: Option<(WindowModel, GgufBpe)> = None;
    for n in 0..answers {
        let started = Instant::now();
        let (mut model, tokenizer) = match kept.take() {
            Some(pair) => pair,
            None => {
                let mut model = WindowModel::open(&path).unwrap();
                model.set_reference_activation_rounding(true);
                let tokenizer = GgufBpe::load(model.index(), &path).unwrap();
                (model, tokenizer)
            }
        };
        let ready = started.elapsed();
        let question = QUESTIONS[n % QUESTIONS.len()];
        let prompt = format!(
            "<|im_start|>user\n{question}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
        );
        let ids: Vec<usize> = tokenizer
            .encode(&prompt)
            .unwrap()
            .into_iter()
            .map(|id| id as usize)
            .collect();
        let mut first = None;
        qwen_window::generate_greedy_observed(
            &mut model,
            &ids,
            tokens,
            &budget,
            &cancel,
            |_| {},
            |_| {
                first.get_or_insert(started.elapsed());
                Ok(())
            },
        )
        .unwrap();
        let total = started.elapsed();
        let plan = model.ram_plan();
        println!(
            "answer {}: ready {:.2}s, first token {:.2}s, {} tokens in {:.2}s ({})",
            n + 1,
            ready.as_secs_f64(),
            first.unwrap_or_default().as_secs_f64(),
            tokens,
            total.as_secs_f64(),
            if plan.resident() {
                "held in RAM"
            } else {
                "streamed"
            }
        );
        if keep {
            kept = Some((model, tokenizer));
        }
    }
}
