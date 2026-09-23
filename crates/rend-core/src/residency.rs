use crate::budget::{BudgetError, BudgetTracker, Lease, Material};
use std::collections::{BTreeMap, VecDeque};
use std::fs::{self, File};
use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Action { Window, HotSet, PinOrSpill, RecomputeOrStore, Future, Count }
pub fn policy(material: Material) -> Action {
    match material {
        Material::Weights => Action::Window,
        Material::Experts => Action::HotSet,
        Material::Kv => Action::PinOrSpill,
        Material::Activations => Action::RecomputeOrStore,
        Material::Optimizer => Action::Future,
        Material::Heap => Action::Count,
    }
}

fn io_budget(err: BudgetError) -> io::Error { io::Error::other(format!("budget admission failed: {err:?}")) }

pub struct Scan { pub bytes: u64, pub checksum: u64, pub peak_owned_bytes: u64 }

/// True out-of-core file scan: only one owned window is materialized at once.
/// Model inference requires a separate tensor-aware engine; this is its
/// bounded loader foundation, not a GGUF decoder.
pub fn scan_weight_file(path: &Path, budget: &BudgetTracker, window_bytes: usize) -> io::Result<Scan> {
    if window_bytes == 0 { return Err(io::Error::new(io::ErrorKind::InvalidInput, "zero window")); }
    let mut file = File::open(path)?;
    let len = file.metadata()?.len();
    if !file.metadata()?.is_file() { return Err(io::Error::new(io::ErrorKind::InvalidInput, "expected regular file")); }
    let size = window_bytes.min(usize::try_from(len).unwrap_or(usize::MAX));
    if size == 0 { return Ok(Scan { bytes: 0, checksum: 0, peak_owned_bytes: 0 }); }
    let lease = budget.try_admit(Material::Weights, size as u64).map_err(io_budget)?;
    let mut buffer = Vec::new();
    buffer.try_reserve_exact(size).map_err(|e| io::Error::other(e.to_string()))?;
    buffer.resize(size, 0);
    let mut bytes = 0_u64;
    let mut checksum = 0_u64;
    loop {
        let n = file.read(&mut buffer)?;
        if n == 0 { break; }
        bytes += n as u64;
        for byte in &buffer[..n] { checksum = checksum.rotate_left(3) ^ u64::from(*byte); }
    }
    let peak_owned_bytes = budget.peak();
    drop(buffer);
    drop(lease);
    Ok(Scan { bytes, checksum, peak_owned_bytes })
}

struct HotExpert<'a> { name: String, bytes: Vec<u8>, _lease: Lease<'a> }
pub struct ExpertCache<'a> {
    budget: &'a BudgetTracker,
    directory: PathBuf,
    hot: VecDeque<HotExpert<'a>>,
    max_hot: usize,
}
impl<'a> ExpertCache<'a> {
    pub fn new(budget: &'a BudgetTracker, directory: PathBuf, max_hot: usize) -> Self {
        Self { budget, directory, hot: VecDeque::new(), max_hot }
    }
    pub fn hot_count(&self) -> usize { self.hot.len() }
    pub fn load(&mut self, name: &str) -> io::Result<&[u8]> {
        if name.is_empty() || Path::new(name).file_name().and_then(|v| v.to_str()) != Some(name) || name == "." || name == ".." {
            return Err(io::Error::new(io::ErrorKind::InvalidInput, "expert name must be a filename"));
        }
        if let Some(index) = self.hot.iter().position(|item| item.name == name) {
            let item = self.hot.remove(index).expect("found item");
            self.hot.push_back(item);
            return Ok(&self.hot.back().expect("moved item").bytes);
        }
        if self.max_hot == 0 { return Err(io::Error::new(io::ErrorKind::InvalidInput, "zero expert capacity")); }
        let mut file = File::open(self.directory.join(name))?;
        let len = file.metadata()?.len();
        if !file.metadata()?.is_file() || len > usize::MAX as u64 { return Err(io::Error::new(io::ErrorKind::InvalidInput, "expert is not a supported regular file")); }
        if len > self.budget.limit_bytes() { return Err(io::Error::new(io::ErrorKind::InvalidInput, "expert exceeds the hard budget")); }
        while self.hot.len() >= self.max_hot || self.budget.current().saturating_add(len) > self.budget.limit_bytes() {
            if self.hot.pop_front().is_none() { break; }
        }
        let lease = self.budget.try_admit(Material::Experts, len).map_err(io_budget)?;
        let mut bytes = Vec::new();
        bytes.try_reserve_exact(len as usize).map_err(|e| io::Error::other(e.to_string()))?;
        file.read_to_end(&mut bytes)?;
        if bytes.len() as u64 != len { return Err(io::Error::other("expert changed while loading")); }
        self.hot.push_back(HotExpert { name: name.to_string(), bytes, _lease: lease });
        Ok(&self.hot.back().expect("inserted item").bytes)
    }
}

pub enum Activation<'a> { Stored { bytes: Vec<u8>, _lease: Lease<'a> }, Recompute }
pub fn activation<'a>(budget: &'a BudgetTracker, data: &[u8]) -> Activation<'a> {
    let Ok(lease) = budget.try_admit(Material::Activations, data.len() as u64) else { return Activation::Recompute; };
    Activation::Stored { bytes: data.to_vec(), _lease: lease }
}

pub struct KvStore<'a> { budget: &'a BudgetTracker, spill_dir: PathBuf, hot: BTreeMap<u64, (Vec<u8>, Lease<'a>)> }
impl<'a> KvStore<'a> {
    pub fn new(budget: &'a BudgetTracker, spill_dir: PathBuf) -> io::Result<Self> {
        fs::create_dir_all(&spill_dir)?;
        Ok(Self { budget, spill_dir, hot: BTreeMap::new() })
    }
    pub fn store(&mut self, key: u64, data: &[u8]) -> io::Result<bool> {
        if self.hot.contains_key(&key) || self.spill_dir.join(format!("kv-{key}.bin")).exists() {
            return Err(io::Error::new(io::ErrorKind::AlreadyExists, "KV key already exists"));
        }
        match self.budget.try_admit(Material::Kv, data.len() as u64) {
            Ok(lease) => { self.hot.insert(key, (data.to_vec(), lease)); Ok(true) }
            Err(_) => {
                let mut file = File::create_new(self.spill_dir.join(format!("kv-{key}.bin")))?;
                file.write_all(data)?;
                Ok(false)
            }
        }
    }
    pub fn get(&self, key: u64) -> io::Result<Vec<u8>> {
        if let Some((bytes, _)) = self.hot.get(&key) { return Ok(bytes.clone()); }
        fs::read(self.spill_dir.join(format!("kv-{key}.bin")))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::budget::MemoryPlane;
    #[test]
    fn different_materials_make_different_decisions() {
        let budget = BudgetTracker::new(MemoryPlane::Dram, 3).unwrap();
        assert!(matches!(activation(&budget, b"long"), Activation::Recompute));
        assert_eq!(policy(Material::Experts), Action::HotSet);
        assert_eq!(policy(Material::Kv), Action::PinOrSpill);
    }
    #[test]
    fn real_file_window_stays_under_budget() {
        let path = std::env::temp_dir().join(format!("rend-weight-test-{}.bin", std::process::id()));
        fs::write(&path, vec![42_u8; 8192]).unwrap();
        let budget = BudgetTracker::new(MemoryPlane::Dram, 1024).unwrap();
        let scan = scan_weight_file(&path, &budget, 1024).unwrap();
        fs::remove_file(path).unwrap();
        assert_eq!((scan.bytes, scan.peak_owned_bytes, budget.current()), (8192, 1024, 0));
        assert_eq!(budget.cm(scan.bytes), Some(8.0));
    }
}
