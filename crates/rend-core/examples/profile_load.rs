// Where does start-up time go before the first token? Times opening the
// model (GGUF index + mapping) and loading the tokenizer from it.
// Usage: REND_MODEL=path.gguf cargo run --release --example profile_load
use rend_core::gguf_bpe::GgufBpe;
use rend_core::quant_window::WindowModel;
use std::path::PathBuf;
use std::time::Instant;

fn main() {
    let path = PathBuf::from(std::env::var("REND_MODEL").expect("set REND_MODEL"));
    for round in 1..=2 {
        let t = Instant::now();
        let model = WindowModel::open(&path).unwrap();
        let open = t.elapsed();
        let t = Instant::now();
        let tokenizer = GgufBpe::load(model.index(), &path).unwrap();
        let load = t.elapsed();
        let t = Instant::now();
        let ids = tokenizer
            .encode("Name three planets in our solar system.")
            .unwrap();
        let encode = t.elapsed();
        let t = Instant::now();
        drop(tokenizer);
        drop(model);
        let teardown = t.elapsed();
        println!(
            "round {round}: open model {open:?}, load tokenizer {load:?}, encode {encode:?} ({} ids), drop {teardown:?}",
            ids.len()
        );
    }
}
