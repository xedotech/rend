use std::array;
use std::sync::atomic::{AtomicU64, Ordering};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MemoryPlane {
    Dram,
    Vram,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(usize)]
pub enum Material {
    Weights,
    Experts,
    Kv,
    Activations,
    Optimizer,
    Heap,
}

#[derive(Debug, PartialEq, Eq)]
pub enum BudgetError {
    InvalidLimit,
    Overflow,
    Exceeded { requested: u64, available: u64 },
}

/// Tracks only residency owned by this worker. It cannot infer page cache,
/// process RSS, VRAM usage by other processes, or physical RAM pressure.
pub struct BudgetTracker {
    plane: MemoryPlane,
    limit_bytes: u64,
    current: AtomicU64,
    peak_resident: AtomicU64,
    materials: [AtomicU64; 6],
    /// Per-material bytes captured when the overall peak was last raised.
    /// Informative under concurrency, like `materials`.
    peak_materials: [AtomicU64; 6],
}

impl BudgetTracker {
    pub fn new(plane: MemoryPlane, limit_bytes: u64) -> Result<Self, BudgetError> {
        if limit_bytes == 0 {
            return Err(BudgetError::InvalidLimit);
        }
        Ok(Self {
            plane,
            limit_bytes,
            current: AtomicU64::new(0),
            peak_resident: AtomicU64::new(0),
            materials: array::from_fn(|_| AtomicU64::new(0)),
            peak_materials: array::from_fn(|_| AtomicU64::new(0)),
        })
    }
    pub fn plane(&self) -> MemoryPlane {
        self.plane
    }
    pub fn limit_bytes(&self) -> u64 {
        self.limit_bytes
    }
    pub fn current(&self) -> u64 {
        self.current.load(Ordering::Acquire)
    }
    pub fn peak(&self) -> u64 {
        self.peak_resident.load(Ordering::Acquire)
    }
    pub fn by_material(&self, material: Material) -> u64 {
        self.materials[material as usize].load(Ordering::Acquire)
    }
    /// Bytes this material held when the overall peak was reached.
    pub fn peak_by_material(&self, material: Material) -> u64 {
        self.peak_materials[material as usize].load(Ordering::Acquire)
    }

    pub fn try_admit(&self, material: Material, bytes: u64) -> Result<Lease<'_>, BudgetError> {
        loop {
            let old = self.current.load(Ordering::Acquire);
            let next = old.checked_add(bytes).ok_or(BudgetError::Overflow)?;
            if next > self.limit_bytes {
                return Err(BudgetError::Exceeded {
                    requested: bytes,
                    available: self.limit_bytes - old,
                });
            }
            if self
                .current
                .compare_exchange_weak(old, next, Ordering::AcqRel, Ordering::Acquire)
                .is_ok()
            {
                self.materials[material as usize].fetch_add(bytes, Ordering::AcqRel);
                if self.peak_resident.fetch_max(next, Ordering::AcqRel) < next {
                    for (peak, held) in self.peak_materials.iter().zip(&self.materials) {
                        peak.store(held.load(Ordering::Acquire), Ordering::Release);
                    }
                }
                return Ok(Lease {
                    tracker: self,
                    material,
                    bytes,
                });
            }
        }
    }
    /// Returns None if no bytes were resident; never uses a fake denominator.
    pub fn cm(&self, effective_addressable: u64) -> Option<f64> {
        let peak = self.peak();
        (peak > 0).then_some(effective_addressable as f64 / peak as f64)
    }
}

/// A successful reservation is released when its data owner drops this lease.
pub struct Lease<'a> {
    tracker: &'a BudgetTracker,
    material: Material,
    bytes: u64,
}
impl Lease<'_> {
    pub fn bytes(&self) -> u64 {
        self.bytes
    }
}
impl Drop for Lease<'_> {
    fn drop(&mut self) {
        self.tracker.materials[self.material as usize].fetch_sub(self.bytes, Ordering::AcqRel);
        self.tracker.current.fetch_sub(self.bytes, Ordering::AcqRel);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn rejects_over_limit_and_releases_on_drop() {
        let budget = BudgetTracker::new(MemoryPlane::Dram, 100).unwrap();
        let weights = budget.try_admit(Material::Weights, 80).unwrap();
        assert!(matches!(
            budget.try_admit(Material::Kv, 21),
            Err(BudgetError::Exceeded { available: 20, .. })
        ));
        assert_eq!(
            (
                budget.current(),
                budget.peak(),
                budget.by_material(Material::Kv)
            ),
            (80, 80, 0)
        );
        drop(weights);
        let _kv = budget.try_admit(Material::Kv, 20).unwrap();
        assert_eq!(
            (budget.current(), budget.peak(), budget.cm(200)),
            (20, 80, Some(2.5))
        );
    }
    #[test]
    fn peak_breakdown_is_captured_at_the_peak() {
        let budget = BudgetTracker::new(MemoryPlane::Dram, 100).unwrap();
        let weights = budget.try_admit(Material::Weights, 60).unwrap();
        let kv = budget.try_admit(Material::Kv, 20).unwrap();
        drop(kv);
        let _activations = budget.try_admit(Material::Activations, 10).unwrap();
        assert_eq!(budget.peak(), 80);
        assert_eq!(budget.peak_by_material(Material::Weights), 60);
        assert_eq!(budget.peak_by_material(Material::Kv), 20);
        assert_eq!(budget.peak_by_material(Material::Activations), 0);
        drop(weights);
    }
    #[test]
    fn independent_planes_and_zero_denominator() {
        let dram = BudgetTracker::new(MemoryPlane::Dram, 100).unwrap();
        let vram = BudgetTracker::new(MemoryPlane::Vram, 30).unwrap();
        assert_eq!(dram.cm(100), None);
        let _a = dram.try_admit(Material::Heap, 40).unwrap();
        assert_eq!((dram.peak(), vram.peak()), (40, 0));
    }
    #[test]
    fn concurrent_admission_never_exceeds_ceiling() {
        let budget = BudgetTracker::new(MemoryPlane::Dram, 100).unwrap();
        std::thread::scope(|scope| {
            let jobs: Vec<_> = (0..16)
                .map(|_| {
                    scope.spawn(|| {
                        if let Ok(lease) = budget.try_admit(Material::Experts, 30) {
                            assert!(budget.current() <= 100);
                            std::thread::yield_now();
                            drop(lease);
                        }
                    })
                })
                .collect();
            for job in jobs {
                job.join().unwrap();
            }
        });
        assert_eq!(budget.current(), 0);
        assert!(budget.peak() <= 100);
    }
}
