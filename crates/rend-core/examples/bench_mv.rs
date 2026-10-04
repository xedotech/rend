// Temporary micro-benchmark for the row-window matvec hot path.
// Usage: REND_MODEL=path.gguf cargo run --release --example bench_mv
use rend_core::budget::{BudgetTracker, MemoryPlane};
use rend_core::quant_window::WindowModel;
use std::io::{Read, Seek, SeekFrom};
use std::path::PathBuf;
use std::sync::atomic::AtomicBool;
use std::time::Instant;

fn main() {
    let path = PathBuf::from(std::env::var("REND_MODEL").expect("set REND_MODEL"));
    let cancel = AtomicBool::new(false);
    let budget = BudgetTracker::new(MemoryPlane::Dram, 1 << 30).unwrap();
    let mut model = WindowModel::open(&path).unwrap();
    model.set_reference_activation_rounding(true);

    for name in [
        "output.weight",
        "blk.0.ffn_gate.weight",
        "blk.0.ffn_down.weight",
        "blk.0.attn_q.weight",
    ] {
        let (cols, dims) = {
            let t = model.index().tensors.get(name).unwrap();
            (t.dimensions[0] as usize, t.dimensions.clone())
        };
        let input = vec![0.5_f32; cols];
        // warmup
        let _ = model.matvec(name, &input, &budget, &cancel).unwrap();
        let t0 = Instant::now();
        let _ = model.matvec(name, &input, &budget, &cancel).unwrap();
        let dt = t0.elapsed();
        println!("{name}: dims {dims:?} -> {dt:?}");
    }

    // File::open + thread spawn cost
    let t0 = Instant::now();
    for _ in 0..100 {
        let f = std::fs::File::open(&path).unwrap();
        drop(f);
    }
    println!("100x File::open: {:?}", t0.elapsed());
    let t0 = Instant::now();
    for _ in 0..50 {
        std::thread::scope(|s| {
            for _ in 0..4 {
                s.spawn(|| {});
            }
        });
    }
    println!("50x scope(4 spawn): {:?}", t0.elapsed());

    // Raw page-touch throughput over the mapped file: two sequential
    // sweeps (first may fault, second measures resident speed).
    let map = rend_core::mmap::MappedFile::open(&path).unwrap();
    let bytes = map.as_slice();
    for round in 0..2 {
        let t0 = Instant::now();
        let mut acc = 0u64;
        for chunk in bytes.chunks(4096) {
            acc = acc.wrapping_add(chunk[0] as u64);
        }
        let dt = t0.elapsed();
        println!(
            "mapped touch round {round}: {:?} ({:.0} MB/s) acc={acc}",
            dt,
            bytes.len() as f64 / dt.as_secs_f64() / 1e6
        );
    }
    // Same but word-wise (closer to kernel access density).
    let t0 = Instant::now();
    let mut acc = 0u64;
    for chunk in bytes.as_chunks::<64>().0 {
        acc = acc.wrapping_add(u64::from_le_bytes(*chunk.first_chunk().unwrap()));
    }
    println!("mapped u64-touch: {:?} acc={acc}", t0.elapsed());

    // sequential raw read throughput at several chunk sizes
    for chunk in [64usize << 10, 256 << 10, 1 << 20, 4 << 20] {
        let mut f = std::fs::File::open(&path).unwrap();
        let mut buf = vec![0u8; chunk];
        let mut off = 0u64;
        let t0 = Instant::now();
        let mut total = 0u64;
        while total < 432_041_824 {
            f.seek(SeekFrom::Start(off)).unwrap();
            let n = f.read(&mut buf).unwrap();
            total += n as u64;
            off += n as u64;
            if n == 0 {
                break;
            }
        }
        println!(
            "{chunk}-byte-chunk sequential read 432MB: {:?} ({:.0} MB/s)",
            t0.elapsed(),
            total as f64 / t0.elapsed().as_secs_f64() / 1e6
        );
    }
}
