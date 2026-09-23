use crate::budget::{BudgetTracker, MemoryPlane};
use crate::residency::{scan_weight_file, ExpertCache};
use std::fs;
use std::io;
use std::path::Path;
use std::time::Duration;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Status {
    Green,
    Yellow,
    Red,
    Unsupported,
}
impl Status {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Green => "GREEN",
            Self::Yellow => "YELLOW",
            Self::Red => "RED",
            Self::Unsupported => "UNSUPPORTED",
        }
    }
}

pub struct WorkSample {
    pub completed_units: u64,
    pub elapsed: Duration,
    pub mean_active_jobs: f64,
}
/// Useful units/s times mean concurrent jobs, divided by peak resident GiB.
/// Units must be declared by the caller; no watt or FLOPS claim is inferred.
pub fn wai(sample: &WorkSample, peak_resident_bytes: u64) -> Option<f64> {
    let secs = sample.elapsed.as_secs_f64();
    if secs <= 0.0 || peak_resident_bytes == 0 || sample.mean_active_jobs <= 0.0 {
        return None;
    }
    Some(
        (sample.completed_units as f64 / secs) * sample.mean_active_jobs
            / (peak_resident_bytes as f64 / 1_073_741_824.0),
    )
}

pub struct Proof {
    pub plane: MemoryPlane,
    pub status: Status,
    pub cm: Option<f64>,
    pub wai: Option<f64>,
    pub peak_resident_bytes: u64,
    pub limit_bytes: u64,
    pub effective_addressable_bytes: u64,
    pub method: &'static str,
    pub note: String,
}
impl Proof {
    pub fn json(&self) -> String {
        let plane = if self.plane == MemoryPlane::Dram {
            "dram"
        } else {
            "vram"
        };
        let number = |value: Option<f64>| {
            value
                .map(|v| format!("{v:.4}"))
                .unwrap_or_else(|| "null".into())
        };
        format!("{{\"plane\":\"{plane}\",\"status\":\"{}\",\"cm\":{},\"wai\":{},\"peak_resident_bytes\":{},\"limit_bytes\":{},\"effective_addressable_bytes\":{},\"method\":\"{}\",\"note\":\"{}\"}}",
            self.status.as_str(), number(self.cm), number(self.wai), self.peak_resident_bytes, self.limit_bytes, self.effective_addressable_bytes, self.method, escape_json(&self.note))
    }
    pub fn markdown(&self) -> String {
        format!(
            "Rend {} {} — CM {}; WAI {}; peak {} / limit {} bytes. Method: {}. {}",
            if self.plane == MemoryPlane::Dram {
                "DRAM"
            } else {
                "VRAM"
            },
            self.status.as_str(),
            self.cm.map(|n| format!("{n:.2}x")).unwrap_or("N/A".into()),
            self.wai.map(|n| format!("{n:.2}")).unwrap_or("N/A".into()),
            self.peak_resident_bytes,
            self.limit_bytes,
            self.method,
            self.note
        )
    }
}
fn escape_json(s: &str) -> String {
    s.chars()
        .flat_map(|c| match c {
            '"' => "\\\"".chars().collect::<Vec<_>>(),
            '\\' => "\\\\".chars().collect(),
            '\n' => "\\n".chars().collect(),
            '\r' => "\\r".chars().collect(),
            '\t' => "\\t".chars().collect(),
            c if c.is_control() => format!("\\u{:04x}", c as u32).chars().collect(),
            c => vec![c],
        })
        .collect()
}

pub fn dram_file(path: &Path, limit_bytes: u64) -> io::Result<Proof> {
    let tracker = BudgetTracker::new(MemoryPlane::Dram, limit_bytes)
        .map_err(|e| io::Error::other(format!("{e:?}")))?;
    let window = limit_bytes.min(1024 * 1024).min(usize::MAX as u64) as usize;
    let scan = scan_weight_file(path, &tracker, window)?;
    let file_len = fs::metadata(path)?.len();
    let complete = scan.bytes == file_len && file_len > 0;
    let cm = if complete {
        tracker.cm(scan.bytes)
    } else {
        None
    };
    let status = if !complete {
        Status::Red
    } else if cm.is_some_and(|v| v >= 2.0) {
        Status::Green
    } else {
        Status::Yellow
    };
    Ok(Proof { plane: MemoryPlane::Dram, status, cm, wai: None,
        peak_resident_bytes: tracker.peak(), limit_bytes, effective_addressable_bytes: if complete { scan.bytes } else { 0 },
        method: "file-window structural scan",
        note: format!("Scanned {} bytes; checksum {}. Peak is Rend-owned window only. No process RSS, page cache, decode throughput, or general compute scale measured.", scan.bytes, scan.checksum) })
}

pub fn vram_skip() -> Proof {
    Proof {
        plane: MemoryPlane::Vram,
        status: Status::Unsupported,
        cm: None,
        wai: None,
        peak_resident_bytes: 0,
        limit_bytes: 0,
        effective_addressable_bytes: 0,
        method: "no live GPU residency backend",
        note: "VRAM proof skipped. Device discovery alone would not establish capacity.".into(),
    }
}

#[derive(Clone, Copy, Debug)]
pub enum ExpertMode {
    Default,
    Dense,
}
pub struct ExpertProof {
    pub mode: ExpertMode,
    pub loaded: usize,
    pub hot_peak: usize,
    pub capacity: Proof,
}
pub fn experts(directory: &Path, limit_bytes: u64, mode: ExpertMode) -> io::Result<ExpertProof> {
    let tracker = BudgetTracker::new(MemoryPlane::Dram, limit_bytes)
        .map_err(|e| io::Error::other(format!("{e:?}")))?;
    let max_hot = match mode {
        ExpertMode::Default => 2,
        ExpertMode::Dense => 3,
    };
    let mut cache = ExpertCache::new(&tracker, directory.to_path_buf(), max_hot);
    let mut names = fs::read_dir(directory)?
        .filter_map(Result::ok)
        .filter(|entry| entry.file_type().is_ok_and(|kind| kind.is_file()))
        .filter_map(|entry| entry.file_name().into_string().ok())
        .collect::<Vec<_>>();
    names.sort();
    let mut addressable = 0_u64;
    let mut loaded = 0;
    let mut hot_peak = 0;
    for name in &names {
        let source_len = fs::metadata(directory.join(name))?.len();
        cache.load(name)?;
        addressable = addressable
            .checked_add(source_len)
            .ok_or_else(|| io::Error::other("expert address space overflow"))?;
        loaded += 1;
        hot_peak = hot_peak.max(cache.hot_count());
    }
    let cm = tracker.cm(addressable);
    let status = if names.is_empty() {
        Status::Unsupported
    } else if cm.is_some_and(|v| v >= 2.0) {
        Status::Green
    } else {
        Status::Yellow
    };
    Ok(ExpertProof { mode, loaded, hot_peak, capacity: Proof {
        plane: MemoryPlane::Dram, status, cm, wai: None, peak_resident_bytes: tracker.peak(), limit_bytes,
        effective_addressable_bytes: addressable, method: "expert hot-set structural scan",
        note: "Real local expert files loaded with eviction. Hot count is structural, not simultaneous model jobs or live MoE decode.".into() } })
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn wai_needs_actual_work_and_time() {
        let work = WorkSample {
            completed_units: 100,
            elapsed: Duration::from_secs(10),
            mean_active_jobs: 2.0,
        };
        assert_eq!(wai(&work, 1_073_741_824), Some(20.0));
        assert_eq!(wai(&work, 0), None);
    }
    #[test]
    fn absent_gpu_never_turns_green() {
        assert_eq!(vram_skip().status, Status::Unsupported);
        assert_eq!(vram_skip().cm, None);
    }
}
