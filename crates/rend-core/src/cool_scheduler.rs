use std::fs;

pub struct CoolScheduler {
    pub max_batch: u32,
    pub hot_celsius: f32,
    pub load_per_core: f32,
}
pub struct Pace {
    pub batch: u32,
    pub prefetch: bool,
    pub reason: &'static str,
}
impl CoolScheduler {
    pub fn laptop() -> Self {
        Self {
            max_batch: 32,
            hot_celsius: 80.0,
            load_per_core: 1.5,
        }
    }
    pub fn decide(&self, temp: Option<f32>, load: Option<f32>, cores: usize) -> Pace {
        let thermal = temp.is_some_and(|v| v >= self.hot_celsius);
        let busy = load.is_some_and(|v| v >= self.load_per_core * cores.max(1) as f32);
        if thermal {
            Pace {
                batch: 1,
                prefetch: false,
                reason: "thermal pressure",
            }
        } else if busy {
            Pace {
                batch: (self.max_batch / 4).max(1),
                prefetch: false,
                reason: "system load",
            }
        } else {
            Pace {
                batch: self.max_batch.max(1),
                prefetch: true,
                reason: "nominal",
            }
        }
    }
    pub fn sample(&self) -> Pace {
        let temp = fs::read_to_string("/sys/class/thermal/thermal_zone0/temp")
            .ok()
            .and_then(|s| s.trim().parse::<f32>().ok())
            .map(|v| v / 1000.0);
        let load = fs::read_to_string("/proc/loadavg")
            .ok()
            .and_then(|s| s.split_whitespace().next().and_then(|v| v.parse().ok()));
        let cores = std::thread::available_parallelism()
            .map(|v| v.get())
            .unwrap_or(1);
        self.decide(temp, load, cores)
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn thermal_pressure_stops_prefetch() {
        let s = CoolScheduler::laptop();
        assert!(!s.decide(Some(95.0), None, 4).prefetch);
        assert_eq!(s.decide(Some(95.0), None, 4).batch, 1);
        assert!(s.decide(Some(45.0), Some(0.1), 4).prefetch);
    }
}
