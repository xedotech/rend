//! A read-only "This PC" scan: machine facts plus a short, honest list of
//! likely bottlenecks. This is the first slice of the Observe level in
//! `docs/REND_RUNTIME_BLUEPRINT.md`. The scan collects facts and changes
//! nothing; nothing here is a gain, speed-up or capacity claim.

use std::time::{Instant, SystemTime, UNIX_EPOCH};

#[cfg(not(windows))]
mod other;
#[cfg(windows)]
pub(crate) mod windows;

const GIB: u64 = 1 << 30;

/// How strongly a finding weighs on what this PC can do.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Severity {
    /// A hardware limit no setting can fix.
    Limit,
    /// Something a person could look at and maybe change.
    Check,
    /// Context worth knowing, not a problem.
    Note,
}

impl Severity {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Limit => "limit",
            Self::Check => "check",
            Self::Note => "note",
        }
    }
    /// Plain-language label for the UI and text report.
    pub fn label(self) -> &'static str {
        match self {
            Self::Limit => "Hardware limit",
            Self::Check => "Worth a look",
            Self::Note => "Note",
        }
    }
    fn rank(self) -> u8 {
        match self {
            Self::Limit => 0,
            Self::Check => 1,
            Self::Note => 2,
        }
    }
}

pub struct Finding {
    pub id: &'static str,
    pub severity: Severity,
    pub title: String,
    pub detail: String,
    /// What a person could do next; empty when there is nothing to do.
    pub next: String,
}

pub struct Os {
    pub name: String,
    pub build: Option<u32>,
    pub arch: String,
}

pub struct Features {
    pub sse4_2: bool,
    pub avx: bool,
    pub avx2: bool,
    pub avx512f: bool,
    pub fma: bool,
}

pub struct Cpu {
    pub name: String,
    pub logical: u32,
    pub physical: Option<u32>,
    pub features: Features,
    pub base_mhz: Option<u32>,
    /// Highest current clock reported by the OS at scan time.
    pub max_mhz_now: Option<u32>,
    pub load_pct: Option<u32>,
}

pub struct Memory {
    pub total_bytes: Option<u64>,
    pub available_bytes: Option<u64>,
    pub load_pct: Option<u32>,
    pub commit_bytes: Option<u64>,
    pub commit_limit_bytes: Option<u64>,
    pub pagefiles: Vec<String>,
}

pub struct Volume {
    pub drive: String,
    /// fixed | removable | unknown
    pub kind: String,
    pub filesystem: String,
    /// ssd | hdd | unknown
    pub media: String,
    /// nvme | sata | ata | scsi | sas | usb | unknown
    pub bus: String,
    pub model: Option<String>,
    pub total_bytes: u64,
    pub free_bytes: u64,
    pub system_drive: bool,
}

pub struct Gpu {
    pub name: String,
    pub driver: Option<String>,
    /// As stored in the registry, "M/D/YYYY" on Windows.
    pub driver_date: Option<String>,
    /// intel | nvidia | amd | unknown
    pub vendor: String,
    pub dedicated_bytes: Option<u64>,
}

pub struct Power {
    pub on_battery: Option<bool>,
    pub battery_pct: Option<u32>,
    /// balanced | high_performance | power_saver | ultimate | other | unknown
    pub scheme: String,
    pub scheme_name: Option<String>,
}

pub struct Runtime {
    pub webview2: bool,
    pub elevated: Option<bool>,
}

pub struct ProcCpu {
    pub name: String,
    /// Share of total CPU capacity across all cores, 0–100.
    pub cpu_pct: f64,
}

pub struct ProcMem {
    pub name: String,
    pub bytes: u64,
}

pub struct Startup {
    pub total: Option<u32>,
    pub enabled: Option<u32>,
    /// Up to eight enabled startup entry names.
    pub names: Vec<String>,
}

/// What's happening right now, sampled over a short window.
pub struct Current {
    pub cpu_pct: Option<u32>,
    pub processes: Option<u32>,
    pub top_cpu: Vec<ProcCpu>,
    pub top_memory: Vec<ProcMem>,
    pub uptime_hours: Option<u64>,
}

pub struct Report {
    pub schema: u32,
    pub when_unix: u64,
    pub duration_ms: u64,
    /// windows | linux | macos | other
    pub platform: String,
    /// False where the full scan isn't implemented (report holds basics only).
    pub supported: bool,
    pub os: Os,
    pub cpu: Cpu,
    pub memory: Memory,
    pub volumes: Vec<Volume>,
    pub gpus: Vec<Gpu>,
    pub power: Power,
    pub runtime: Runtime,
    pub startup: Startup,
    pub current: Current,
    pub findings: Vec<Finding>,
    pub notes: Vec<String>,
}

impl Report {
    pub(crate) fn blank(platform: &str, supported: bool) -> Self {
        Self {
            schema: 1,
            when_unix: 0,
            duration_ms: 0,
            platform: platform.into(),
            supported,
            os: Os {
                name: String::new(),
                build: None,
                arch: String::new(),
            },
            cpu: Cpu {
                name: String::new(),
                logical: 0,
                physical: None,
                features: Features {
                    sse4_2: false,
                    avx: false,
                    avx2: false,
                    avx512f: false,
                    fma: false,
                },
                base_mhz: None,
                max_mhz_now: None,
                load_pct: None,
            },
            memory: Memory {
                total_bytes: None,
                available_bytes: None,
                load_pct: None,
                commit_bytes: None,
                commit_limit_bytes: None,
                pagefiles: Vec::new(),
            },
            volumes: Vec::new(),
            gpus: Vec::new(),
            power: Power {
                on_battery: None,
                battery_pct: None,
                scheme: "unknown".into(),
                scheme_name: None,
            },
            runtime: Runtime {
                webview2: false,
                elevated: None,
            },
            startup: Startup {
                total: None,
                enabled: None,
                names: Vec::new(),
            },
            current: Current {
                cpu_pct: None,
                processes: None,
                top_cpu: Vec::new(),
                top_memory: Vec::new(),
                uptime_hours: None,
            },
            findings: Vec::new(),
            notes: Vec::new(),
        }
    }
}

/// Collects facts and applies the finding rules. Read-only and quick
/// (about half a second); failures leave fields empty rather than failing.
pub fn scan() -> Report {
    let started = Instant::now();
    let when_unix = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    // Last-resort guard: a bug in one collector must never take the scan down.
    let mut report = std::panic::catch_unwind(collect)
        .unwrap_or_else(|_| Report::blank(platform_name(), cfg!(windows)));
    report.when_unix = when_unix;
    report.duration_ms = started.elapsed().as_millis() as u64;
    if report.supported {
        report.apply_findings();
        report.notes.push(
            "Temperatures are not readable without admin or vendor tools on Windows; \
             the CPU speed reading is the only throttle signal."
                .into(),
        );
        if report.runtime.elevated == Some(false) {
            report
                .notes
                .push("Rend is not running as administrator — some sensors stay hidden.".into());
        }
    } else {
        report.findings.push(Finding {
            id: "diagnostics_preview_is_windows_only",
            severity: Severity::Note,
            title: "Full diagnosis is Windows-only in this preview".into(),
            detail: "This report shows basics only.".into(),
            next:
                "On a Windows PC the same scan also reads disks, drivers, power and startup apps."
                    .into(),
        });
    }
    report
}

#[cfg(not(windows))]
use other::collect;
#[cfg(windows)]
use windows::collect;

fn platform_name() -> &'static str {
    if cfg!(windows) {
        "windows"
    } else if cfg!(target_os = "linux") {
        "linux"
    } else if cfg!(target_os = "macos") {
        "macos"
    } else {
        std::env::consts::OS
    }
}

// ---------- finding rules ----------

impl Report {
    /// Applies the rules in order, each at most once, skipping any rule whose
    /// input wasn't collected. Results come back sorted limit < check < note,
    /// stable within each class.
    fn apply_findings(&mut self) {
        let mut out: Vec<Finding> = Vec::new();
        let push =
            |out: &mut Vec<Finding>, id, severity, title: String, detail: String, next: &str| {
                out.push(Finding {
                    id,
                    severity,
                    title,
                    detail,
                    next: next.into(),
                })
            };

        // 1. The system drive is a spinning disk.
        if let Some(v) = self.volumes.iter().find(|v| v.system_drive) {
            if v.media == "hdd" {
                let model = v.model.clone().unwrap_or_else(|| "unknown drive".into());
                push(
                    &mut out,
                    "system_drive_is_hdd",
                    Severity::Limit,
                    "The main disk is a spinning hard drive".into(),
                    format!("{} · {} · {}", v.drive, model, v.bus),
                    "No setting fixes this; a SATA SSD is the single biggest upgrade for this PC.",
                );
            }
        }

        // 2. Total memory, where it becomes a hard limit or just tight.
        if let Some(total) = self.memory.total_bytes {
            let gib = total as f64 / GIB as f64;
            if gib < 6.0 {
                push(
                    &mut out,
                    "ram_small",
                    Severity::Limit,
                    format!("{gib:.0} GB of memory is very tight"),
                    "Windows alone wants most of it; every app fights for the rest.".into(),
                    "Close programs you're not using. If this PC allows it, adding memory helps everything at once.",
                );
            } else if gib < 9.5 {
                push(
                    &mut out,
                    "ram_8gb_class",
                    Severity::Check,
                    format!("{gib:.0} GB leaves little room once a browser and an app are open"),
                    "Several heavy programs at once will push memory to the disk.".into(),
                    "Close programs you're not using. If this PC allows it, adding memory helps everything at once.",
                );
            }
        }

        // 3. Memory is nearly full right now.
        if self.memory.load_pct.is_some_and(|p| p >= 85) {
            let detail = match self.current.top_memory.first() {
                Some(p) => format!("Largest right now: {} at {}.", p.name, gib_text(p.bytes)),
                None => "No single program stands out.".into(),
            };
            push(
                &mut out,
                "memory_pressure_now",
                Severity::Check,
                "Almost all memory is in use right now".into(),
                detail,
                "Closing a few programs relieves this immediately.",
            );
        }

        // 4. Committed memory near the limit Windows enforces.
        if let (Some(commit), Some(limit)) =
            (self.memory.commit_bytes, self.memory.commit_limit_bytes)
        {
            if limit > 0 && commit * 100 >= limit * 85 {
                push(
                    &mut out,
                    "commit_near_limit",
                    Severity::Check,
                    "Committed memory is near Windows' limit".into(),
                    format!(
                        "{} committed of {} allowed.",
                        gib_text(commit),
                        gib_text(limit)
                    ),
                    "Windows may start refusing new programs; closing apps relieves it.",
                );
            }
        }

        // 5. No page file on a machine that might need one.
        if self.memory.pagefiles.is_empty() && self.memory.total_bytes.is_some_and(|t| t < 16 * GIB)
        {
            push(
                &mut out,
                "pagefile_missing",
                Severity::Check,
                "No page file — one memory spike can crash apps".into(),
                "Windows has no overflow file on disk.".into(),
                "Let Windows manage a page file (System → About → Advanced system settings).",
            );
        }

        // 6. No AVX2 (only meaningful on x86 CPUs, where features were detected).
        if (self.os.arch == "x86_64" || self.os.arch == "x86") && !self.cpu.features.avx2 {
            push(
                &mut out,
                "cpu_no_avx2",
                Severity::Check,
                "This CPU predates AVX2 — Rend's experimental AI engine stays slow on this PC"
                    .into(),
                "The processor misses instructions modern AI and media apps use.".into(),
                "Most everyday apps still run; AI here is limited to small models, slowly.",
            );
        }

        // 7. The CPU is running far below its base clock.
        match (self.cpu.base_mhz, self.cpu.max_mhz_now) {
            (Some(base), Some(now)) if base > 0 && u64::from(now) * 100 <= u64::from(base) * 60 => {
                push(
                    &mut out,
                    "cpu_speed_capped",
                    Severity::Check,
                    format!("The processor is running near {now} MHz of {base} MHz — heat or power saving"),
                    "The measured top speed is far under the rated base clock.".into(),
                    "If it stays low while plugged in and cool, check the power mode.",
                );
            }
            (None, Some(now)) if now <= 1200 => {
                push(
                    &mut out,
                    "cpu_speed_capped",
                    Severity::Note,
                    format!("The processor is running near {now} MHz"),
                    "That's slow for a modern CPU; heat or power saving may be the cause.".into(),
                    "If it stays low while plugged in and cool, check the power mode.",
                );
            }
            _ => {}
        }

        // 8. The CPU is almost fully busy right now.
        if self.current.cpu_pct.is_some_and(|p| p >= 80) {
            let detail = match self.current.top_cpu.first() {
                Some(p) => format!(
                    "Busiest: {} using about {:.0}% of all cores.",
                    p.name, p.cpu_pct
                ),
                None => "No single program stands out.".into(),
            };
            push(
                &mut out,
                "cpu_busy_now",
                Severity::Check,
                "The processor is almost fully busy right now".into(),
                detail,
                "This may be a momentary spike; scan again in a minute.",
            );
        }

        // 9. Windows is deliberately capping performance.
        if self.power.scheme == "power_saver" {
            push(
                &mut out,
                "power_saver_scheme",
                Severity::Check,
                "Windows is in Power saver — performance is deliberately capped".into(),
                "The active power plan trades speed for battery.".into(),
                "Switch to Balanced in Settings → System → Power & battery when you need full speed.",
            );
        }

        // 10. On battery and running low.
        if self.power.on_battery == Some(true) && self.power.battery_pct.is_some_and(|p| p < 40) {
            push(
                &mut out,
                "on_battery",
                Severity::Note,
                format!(
                    "Running on battery with {}% left",
                    self.power.battery_pct.unwrap_or(0)
                ),
                "Many laptops slow down on battery.".into(),
                "Plug in for full speed.",
            );
        }

        // 11. A fixed drive is nearly full; the system drive is checked first.
        let mut fixed: Vec<&Volume> = self
            .volumes
            .iter()
            .filter(|v| v.kind == "fixed" && v.system_drive)
            .collect();
        fixed.extend(
            self.volumes
                .iter()
                .filter(|v| v.kind == "fixed" && !v.system_drive),
        );
        if let Some(v) = fixed.iter().find(|v| {
            v.total_bytes > 0
                && (v.free_bytes * 100 < v.total_bytes * 10 || v.free_bytes < 25 * GIB)
        }) {
            push(
                &mut out,
                "disk_space_low",
                Severity::Check,
                format!("Drive {} is nearly full", v.drive),
                format!(
                    "{:.0} GB free of {:.0} GB.",
                    v.free_bytes as f64 / 1e9,
                    v.total_bytes as f64 / 1e9
                ),
                "Windows and apps need spare room; freeing space prevents stalls.",
            );
        }

        // 12. A graphics driver old enough to miss years of fixes.
        if let Some((gpu, year)) = self.gpus.iter().find_map(|g| {
            let year: u32 = g.driver_date.as_deref()?.rsplit('/').next()?.parse().ok()?;
            (year <= 2022).then_some((g, year))
        }) {
            let mut detail = gpu.name.clone();
            if let Some(driver) = &gpu.driver {
                detail.push_str(&format!(" · driver {driver}"));
            }
            push(
                &mut out,
                "gpu_driver_old",
                Severity::Note,
                format!("Graphics driver from {year}"),
                detail,
                "A driver update from the PC maker or the chip vendor can fix glitches.",
            );
        }

        // 13. No dedicated graphics memory at all.
        if !self.gpus.is_empty()
            && self
                .gpus
                .iter()
                .all(|g| g.dedicated_bytes.is_none_or(|b| b < GIB))
        {
            push(
                &mut out,
                "gpu_no_dedicated",
                Severity::Note,
                "No dedicated GPU memory — games and Rend's AI run on the CPU/integrated graphics"
                    .into(),
                "Graphics shares ordinary memory with everything else.".into(),
                "Normal for thin laptops; it limits heavy 3D and AI work.",
            );
        }

        // 14. Two weeks or more without a restart.
        if self.current.uptime_hours.is_some_and(|h| h >= 336) {
            push(
                &mut out,
                "uptime_long",
                Severity::Note,
                format!(
                    "This PC has been on for {} days",
                    self.current.uptime_hours.unwrap_or(0) / 24
                ),
                "Pending updates and leftover processes accumulate.".into(),
                "A restart often clears odd slowness.",
            );
        }

        // 15. A crowd of apps launching at sign-in.
        if self.startup.enabled.is_some_and(|n| n >= 12) {
            let names = self.startup.names.join(", ");
            push(
                &mut out,
                "startup_crowded",
                Severity::Check,
                format!(
                    "{} apps start with Windows",
                    self.startup.enabled.unwrap_or(0)
                ),
                if names.is_empty() {
                    "Each one adds sign-in time and background work.".into()
                } else {
                    format!("Including {names}.")
                },
                "Turning off the ones you don't need shortens start-up (Settings → Apps → Startup).",
            );
        }

        // 16. Nothing fired — say so honestly.
        if out.is_empty() {
            push(
                &mut out,
                "no_obvious_bottleneck",
                Severity::Note,
                "Nothing stands out".into(),
                "This PC looks reasonably set up.".into(),
                "Measure a specific task before changing anything.",
            );
        }

        out.sort_by_key(|f| f.severity.rank());
        self.findings = out;
    }
}

// ---------- output ----------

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
fn qs(s: &str) -> String {
    format!("\"{}\"", escape_json(s))
}
fn opt_str(v: &Option<String>) -> String {
    v.as_deref().map(qs).unwrap_or_else(|| "null".into())
}
fn num64(v: Option<u64>) -> String {
    v.map(|n| n.to_string()).unwrap_or_else(|| "null".into())
}
fn num32(v: Option<u32>) -> String {
    v.map(|n| n.to_string()).unwrap_or_else(|| "null".into())
}
fn opt_bool(v: Option<bool>) -> String {
    v.map(|b| b.to_string()).unwrap_or_else(|| "null".into())
}
fn string_list(items: &[String]) -> String {
    let inner: Vec<String> = items.iter().map(|s| qs(s)).collect();
    format!("[{}]", inner.join(","))
}
fn gib_text(bytes: u64) -> String {
    format!("{:.1} GiB", bytes as f64 / GIB as f64)
}

impl Report {
    /// Machine-readable report, exactly the shape the UI and CLI consume.
    pub fn to_json(&self) -> String {
        let mut s = String::with_capacity(2048);
        s.push('{');
        s.push_str(&format!(
            "\"schema\":{},\"when_unix\":{},\"duration_ms\":{},\"platform\":{},\"supported\":{},",
            self.schema,
            self.when_unix,
            self.duration_ms,
            qs(&self.platform),
            self.supported
        ));
        s.push_str(&format!(
            "\"os\":{{\"name\":{},\"build\":{},\"arch\":{}}},",
            qs(&self.os.name),
            num32(self.os.build),
            qs(&self.os.arch)
        ));
        let f = &self.cpu.features;
        s.push_str(&format!(
            "\"cpu\":{{\"name\":{},\"logical\":{},\"physical\":{},\"features\":{{\"sse4_2\":{},\"avx\":{},\"avx2\":{},\"avx512f\":{},\"fma\":{}}},\"base_mhz\":{},\"max_mhz_now\":{},\"load_pct\":{}}},",
            qs(&self.cpu.name), self.cpu.logical, num32(self.cpu.physical),
            f.sse4_2, f.avx, f.avx2, f.avx512f, f.fma,
            num32(self.cpu.base_mhz), num32(self.cpu.max_mhz_now), num32(self.cpu.load_pct)
        ));
        s.push_str(&format!(
            "\"memory\":{{\"total_bytes\":{},\"available_bytes\":{},\"load_pct\":{},\"commit_bytes\":{},\"commit_limit_bytes\":{},\"pagefiles\":{}}},",
            num64(self.memory.total_bytes), num64(self.memory.available_bytes), num32(self.memory.load_pct),
            num64(self.memory.commit_bytes), num64(self.memory.commit_limit_bytes), string_list(&self.memory.pagefiles)
        ));
        s.push_str("\"volumes\":[");
        for (i, v) in self.volumes.iter().enumerate() {
            if i > 0 {
                s.push(',');
            }
            s.push_str(&format!(
                "{{\"drive\":{},\"kind\":{},\"filesystem\":{},\"media\":{},\"bus\":{},\"model\":{},\"total_bytes\":{},\"free_bytes\":{},\"system_drive\":{}}}",
                qs(&v.drive), qs(&v.kind), qs(&v.filesystem), qs(&v.media), qs(&v.bus),
                opt_str(&v.model), v.total_bytes, v.free_bytes, v.system_drive
            ));
        }
        s.push_str("],");
        s.push_str("\"gpus\":[");
        for (i, g) in self.gpus.iter().enumerate() {
            if i > 0 {
                s.push(',');
            }
            s.push_str(&format!(
                "{{\"name\":{},\"driver\":{},\"driver_date\":{},\"vendor\":{},\"dedicated_bytes\":{}}}",
                qs(&g.name), opt_str(&g.driver), opt_str(&g.driver_date), qs(&g.vendor), num64(g.dedicated_bytes)
            ));
        }
        s.push_str("],");
        s.push_str(&format!(
            "\"power\":{{\"on_battery\":{},\"battery_pct\":{},\"scheme\":{},\"scheme_name\":{}}},",
            opt_bool(self.power.on_battery),
            num32(self.power.battery_pct),
            qs(&self.power.scheme),
            opt_str(&self.power.scheme_name)
        ));
        s.push_str(&format!(
            "\"runtime\":{{\"webview2\":{},\"elevated\":{}}},",
            self.runtime.webview2,
            opt_bool(self.runtime.elevated)
        ));
        s.push_str(&format!(
            "\"startup\":{{\"total\":{},\"enabled\":{},\"names\":{}}},",
            num32(self.startup.total),
            num32(self.startup.enabled),
            string_list(&self.startup.names)
        ));
        s.push_str(&format!(
            "\"current\":{{\"cpu_pct\":{},\"processes\":{},\"top_cpu\":[",
            num32(self.current.cpu_pct),
            num32(self.current.processes)
        ));
        for (i, p) in self.current.top_cpu.iter().enumerate() {
            if i > 0 {
                s.push(',');
            }
            s.push_str(&format!(
                "{{\"name\":{},\"cpu_pct\":{:.1}}}",
                qs(&p.name),
                p.cpu_pct
            ));
        }
        s.push_str("],\"top_memory\":[");
        for (i, p) in self.current.top_memory.iter().enumerate() {
            if i > 0 {
                s.push(',');
            }
            s.push_str(&format!(
                "{{\"name\":{},\"bytes\":{}}}",
                qs(&p.name),
                p.bytes
            ));
        }
        s.push_str(&format!(
            "],\"uptime_hours\":{}}},",
            num64(self.current.uptime_hours)
        ));
        s.push_str("\"findings\":[");
        for (i, f) in self.findings.iter().enumerate() {
            if i > 0 {
                s.push(',');
            }
            s.push_str(&format!(
                "{{\"id\":{},\"severity\":{},\"title\":{},\"detail\":{},\"next\":{}}}",
                qs(f.id),
                qs(f.severity.as_str()),
                qs(&f.title),
                qs(&f.detail),
                qs(&f.next)
            ));
        }
        s.push_str("],");
        s.push_str(&format!("\"notes\":{}", string_list(&self.notes)));
        s.push('}');
        s
    }

    /// The same report for a terminal: findings first, then facts.
    pub fn to_text(&self) -> String {
        let mut s = String::with_capacity(1024);
        let build = self
            .os
            .build
            .map(|b| format!(" (build {b})"))
            .unwrap_or_default();
        s.push_str(&format!(
            "Rend · This PC · {}{} · {} · scanned in {:.1} s\n",
            self.os.name,
            build,
            self.os.arch,
            self.duration_ms as f64 / 1000.0
        ));
        s.push_str("Nothing was changed. This is a read-only scan.\n");

        s.push_str("\nFindings\n");
        for f in &self.findings {
            s.push_str(&format!("  [{:<14}] {}\n", f.severity.label(), f.title));
            if !f.detail.is_empty() {
                s.push_str(&format!("    {}\n", f.detail));
            }
            if !f.next.is_empty() {
                s.push_str(&format!("    Next: {}\n", f.next));
            }
        }

        s.push_str("\nFacts\n");
        let row = |s: &mut String, label: &str, value: String| {
            s.push_str(&format!("  {:<11}{value}\n", label));
        };
        let mut cpu = if self.cpu.name.is_empty() {
            "Unknown processor".to_string()
        } else {
            self.cpu.name.clone()
        };
        if self.cpu.logical > 0 {
            cpu.push_str(&format!(" · {} logical", self.cpu.logical));
            if let Some(p) = self.cpu.physical {
                cpu.push_str(&format!(" ({p} physical)"));
            }
        }
        if let Some(base) = self.cpu.base_mhz {
            cpu.push_str(&format!(" · {base} MHz base"));
        }
        if let Some(now) = self.cpu.max_mhz_now {
            cpu.push_str(&format!(" · {now} MHz now"));
        }
        let feats = [
            (self.cpu.features.sse4_2, "SSE4.2"),
            (self.cpu.features.avx, "AVX"),
            (self.cpu.features.avx2, "AVX2"),
            (self.cpu.features.avx512f, "AVX-512F"),
            (self.cpu.features.fma, "FMA"),
        ]
        .into_iter()
        .filter_map(|(on, name)| on.then_some(name))
        .collect::<Vec<_>>();
        if !feats.is_empty() {
            cpu.push_str(&format!(" · {}", feats.join(" ")));
        }
        row(&mut s, "Processor", cpu);

        if self.memory.total_bytes.is_some() {
            let mut mem = format!(
                "{} total · {} free",
                gib_text(self.memory.total_bytes.unwrap_or(0)),
                gib_text(self.memory.available_bytes.unwrap_or(0))
            );
            if let Some(load) = self.memory.load_pct {
                mem.push_str(&format!(" · {load}% in use"));
            }
            if let Some(first) = self.memory.pagefiles.first() {
                mem.push_str(&format!(" · page file {first}"));
            } else if self.supported {
                mem.push_str(" · no page file");
            }
            row(&mut s, "Memory", mem);
        }

        for v in &self.volumes {
            let mut line = format!("{} {}", v.kind, v.filesystem);
            if v.media != "unknown" || v.bus != "unknown" {
                line.push_str(&format!(" · {} {}", v.media, v.bus));
            }
            if let Some(model) = &v.model {
                line.push_str(&format!(" · {model}"));
            }
            line.push_str(&format!(
                " · {} free of {}",
                gib_text(v.free_bytes),
                gib_text(v.total_bytes)
            ));
            if v.system_drive {
                line.push_str(" · system");
            }
            row(&mut s, &v.drive, line);
        }

        for g in &self.gpus {
            let mut line = g.name.clone();
            if let Some(driver) = &g.driver {
                line.push_str(&format!(" · driver {driver}"));
            }
            if let Some(date) = &g.driver_date {
                line.push_str(&format!(" · {date}"));
            }
            if let Some(bytes) = g.dedicated_bytes {
                line.push_str(&format!(" · {} dedicated", gib_text(bytes)));
            }
            row(&mut s, "Graphics", line);
        }

        let mut power = String::new();
        if let Some(name) = &self.power.scheme_name {
            power.push_str(name);
        } else if self.power.scheme != "unknown" {
            power.push_str(&self.power.scheme.replace('_', " "));
        }
        match self.power.on_battery {
            Some(true) => {
                power.push_str(" · on battery");
                if let Some(pct) = self.power.battery_pct {
                    power.push_str(&format!(", {pct}%"));
                }
            }
            Some(false) => power.push_str(" · plugged in"),
            None => {}
        }
        if !power.is_empty() {
            row(&mut s, "Power", power);
        }

        if self.supported {
            let mut now_line = String::new();
            if let Some(pct) = self.current.cpu_pct {
                now_line.push_str(&format!("CPU {pct}%"));
            }
            if let Some(p) = self.current.processes {
                if !now_line.is_empty() {
                    now_line.push_str(" · ");
                }
                now_line.push_str(&format!("{p} processes"));
            }
            if let Some(n) = self.startup.enabled {
                if !now_line.is_empty() {
                    now_line.push_str(" · ");
                }
                now_line.push_str(&format!("{n} startup apps enabled"));
            }
            if let Some(h) = self.current.uptime_hours {
                if !now_line.is_empty() {
                    now_line.push_str(" · ");
                }
                now_line.push_str(&format!("up {} days", h / 24));
            }
            if let Some(p) = self.current.top_cpu.first() {
                now_line.push_str(&format!("\n    busiest: {} ({:.0}%)", p.name, p.cpu_pct));
            }
            if let Some(p) = self.current.top_memory.first() {
                now_line.push_str(&format!(" · largest: {} ({})", p.name, gib_text(p.bytes)));
            }
            if now_line.is_empty() {
                now_line.push_str("not measured");
            }
            row(&mut s, "Right now", now_line);

            let mut runtime = format!(
                "WebView2 {}",
                if self.runtime.webview2 {
                    "present"
                } else {
                    "not found"
                }
            );
            if let Some(elevated) = self.runtime.elevated {
                runtime.push_str(if elevated {
                    " · administrator"
                } else {
                    " · not administrator"
                });
            }
            row(&mut s, "Runtime", runtime);
        }

        if !self.notes.is_empty() {
            s.push_str("\nNotes\n");
            for note in &self.notes {
                s.push_str(&format!("  {note}\n"));
            }
        }
        s
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A healthy x86 Windows PC; individual tests poke one field at a time.
    fn healthy() -> Report {
        let mut r = Report::blank("windows", true);
        r.os.name = "Windows 11".into();
        r.os.arch = "x86_64".into();
        r.os.build = Some(22631);
        r.cpu.name = "Test CPU".into();
        r.cpu.logical = 8;
        r.cpu.physical = Some(4);
        r.cpu.features.avx2 = true;
        r.cpu.base_mhz = Some(2400);
        r.cpu.max_mhz_now = Some(2400);
        r.memory.total_bytes = Some(16 * GIB);
        r.memory.available_bytes = Some(10 * GIB);
        r.memory.load_pct = Some(40);
        r.memory.commit_bytes = Some(5 * GIB);
        r.memory.commit_limit_bytes = Some(20 * GIB);
        r.memory.pagefiles = vec!["C:\\pagefile.sys".into()];
        r.volumes.push(Volume {
            drive: "C:".into(),
            kind: "fixed".into(),
            filesystem: "NTFS".into(),
            media: "ssd".into(),
            bus: "nvme".into(),
            model: Some("FastDrive".into()),
            total_bytes: 500 * GIB,
            free_bytes: 250 * GIB,
            system_drive: true,
        });
        r.gpus.push(Gpu {
            name: "Test GPU".into(),
            driver: Some("31.0".into()),
            driver_date: Some("1/15/2024".into()),
            vendor: "nvidia".into(),
            dedicated_bytes: Some(8 * GIB),
        });
        r.power.scheme = "balanced".into();
        r.power.on_battery = Some(false);
        r.runtime.elevated = Some(false);
        r.current.cpu_pct = Some(20);
        r.current.uptime_hours = Some(24);
        r.startup.enabled = Some(4);
        r.startup.total = Some(6);
        r
    }

    fn findings_of(mut r: Report) -> Vec<Finding> {
        r.apply_findings();
        r.findings
    }

    #[test]
    fn hdd_system_drive_is_a_limit() {
        let mut r = healthy();
        r.volumes[0].media = "hdd".into();
        let findings = findings_of(r);
        assert_eq!(findings[0].id, "system_drive_is_hdd");
        assert_eq!(findings[0].severity, Severity::Limit);
    }

    #[test]
    fn ram_4gib_is_a_limit_8gib_a_check() {
        let mut r = healthy();
        r.memory.total_bytes = Some(4 * GIB);
        let findings = findings_of(r);
        let f = findings.iter().find(|f| f.id == "ram_small").unwrap();
        assert_eq!(f.severity, Severity::Limit);

        let mut r = healthy();
        r.memory.total_bytes = Some(8 * GIB);
        let findings = findings_of(r);
        let f = findings.iter().find(|f| f.id == "ram_8gb_class").unwrap();
        assert_eq!(f.severity, Severity::Check);

        // 10 GiB and above is out of the "8 GB class" range.
        let mut r = healthy();
        r.memory.total_bytes = Some(10 * GIB);
        let findings = findings_of(r);
        assert!(!findings.iter().any(|f| f.id == "ram_8gb_class"));
        assert!(!findings.iter().any(|f| f.id == "ram_small"));
    }

    #[test]
    fn cpu_without_avx2_is_flagged() {
        let mut r = healthy();
        r.cpu.features.avx2 = false;
        let findings = findings_of(r);
        assert!(findings.iter().any(|f| f.id == "cpu_no_avx2"));
    }

    #[test]
    fn capped_clock_is_flagged() {
        let mut r = healthy();
        r.cpu.max_mhz_now = Some(600);
        let findings = findings_of(r);
        assert!(findings.iter().any(|f| f.id == "cpu_speed_capped"));
    }

    #[test]
    fn healthy_pc_reports_no_bottleneck() {
        let findings = findings_of(healthy());
        assert_eq!(findings.len(), 1);
        assert_eq!(findings[0].id, "no_obvious_bottleneck");
        assert_eq!(findings[0].severity, Severity::Note);
    }

    #[test]
    fn json_escapes_special_characters() {
        let mut r = healthy();
        r.gpus[0].name = "GPU \"quoted\" \\ path\nnewline".into();
        let json = r.to_json();
        assert!(json.contains("GPU \\\"quoted\\\" \\\\ path\\nnewline"));
        assert!(json.contains("\"schema\":1"));
    }

    #[cfg(windows)]
    #[test]
    fn scan_collects_real_facts() {
        let report = scan();
        assert!(report.memory.total_bytes.unwrap_or(0) > 0);
        assert!(report.cpu.logical > 0);
        assert!(!report.volumes.is_empty());
        assert!(!report.findings.is_empty());
    }
}
