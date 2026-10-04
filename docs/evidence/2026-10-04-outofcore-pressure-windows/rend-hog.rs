// Holds N MiB of INCOMPRESSIBLE memory, touched in a hot loop so Windows
// cannot page it out cheaply — creates real physical pressure that evicts
// clean page cache (e.g. a mmap'd model file). Prints held_mib markers.
use std::env;
use std::io::Write;
use std::thread::sleep;
use std::time::{Duration, Instant};

fn main() {
    let target_mib: usize = env::args()
        .nth(1)
        .and_then(|s| s.parse().ok())
        .unwrap_or(4096);
    let marker = env::args().nth(2).unwrap_or_else(|| "hog-state.txt".into());
    let chunk_mib = 256usize;
    let mut chunks: Vec<Vec<u8>> = Vec::new();
    let mut x: u64 = 0x9E37_79B9_7F4A_7C15;
    let mut held = 0usize;
    while held < target_mib {
        let mut c = vec![0u8; chunk_mib * 1024 * 1024];
        // splitmix64 stream: incompressible -> defeats memory compression
        for b in c.iter_mut() {
            x ^= x >> 12;
            x ^= x << 25;
            x ^= x >> 27;
            *b = (x.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 56) as u8;
        }
        chunks.push(c);
        held += chunk_mib;
        let mut f = std::fs::File::create(&marker).expect("marker");
        writeln!(f, "held_mib={held}").ok();
        println!("held_mib={held}");
        std::io::stdout().flush().ok();
    }
    // Maintenance: rewrite one byte per page per sweep, forever. Pages being
    // actively written stay in the working set; the memory manager must go
    // after clean cache instead.
    let t0 = Instant::now();
    loop {
        for c in chunks.iter_mut() {
            for b in c.chunks_mut(4096) {
                b[0] = b[0].wrapping_add(1);
            }
        }
        // brief yield so the sweep keeps pressure without starving the test
        sleep(Duration::from_millis(20));
        if t0.elapsed() > Duration::from_secs(3600) {
            return;
        }
    }
}
