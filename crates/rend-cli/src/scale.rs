//! `rend serve`, `rend fleet` and `rend doctor`: from one PC to a rack.

use crate::{has, opt};
use rend_core::{ceiling, paths, sysmem};
use rend_serve::engine::QwenEngine;
use rend_serve::fleet::{Fleet, FleetOptions};
use rend_serve::http::Endpoint;
use rend_serve::node::{Node, NodeOptions};
use std::path::Path;
use std::sync::Arc;
use std::time::Duration;

const MIB: u64 = 1024 * 1024;
const CAPPED_CHILD: &str = "--_capped-child";

fn all<'a>(args: &'a [String], key: &str) -> Vec<&'a str> {
    args.windows(2)
        .filter(|p| p[0] == key)
        .map(|p| p[1].as_str())
        .collect()
}

fn mib(args: &[String], key: &str) -> Result<Option<u64>, String> {
    opt(args, key)
        .map(|v| {
            let n: f64 = v.parse().map_err(|_| format!("invalid {key}"))?;
            if !n.is_finite() || n < 1.0 || n > 64.0 * 1024.0 * 1024.0 {
                return Err(format!("{key} must be between 1 MiB and 64 TiB"));
            }
            Ok((n * MIB as f64) as u64)
        })
        .transpose()
}

fn count(args: &[String], key: &str, default: usize, max: usize) -> Result<usize, String> {
    match opt(args, key) {
        None => Ok(default),
        Some(v) => {
            let n: usize = v.parse().map_err(|_| format!("invalid {key}"))?;
            if n > max {
                return Err(format!("{key} must be at most {max}"));
            }
            Ok(n)
        }
    }
}

fn hostname() -> String {
    std::env::var("HOSTNAME")
        .or_else(|_| std::env::var("COMPUTERNAME"))
        .ok()
        .or_else(|| std::fs::read_to_string("/etc/hostname").ok())
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "node".into())
}

fn token(args: &[String], key: &str, env: &str) -> Option<String> {
    opt(args, key)
        .map(str::to_string)
        .or_else(|| std::env::var(env).ok())
        .filter(|t| !t.is_empty())
}

fn park() -> ! {
    loop {
        std::thread::park();
    }
}

pub fn serve(args: &[String]) -> Result<(), String> {
    let model = opt(args, "--model").ok_or("provide --model PATH.gguf")?;
    let cap = mib(args, "--cap-mib")?;
    // A kernel cap wraps the whole node process: re-launch self inside it.
    if let (Some(cap), false) = (cap, has(args, CAPPED_CHILD)) {
        let exe = std::env::current_exe().map_err(|e| e.to_string())?;
        let mut child_args: Vec<std::ffi::OsString> = vec!["serve".into()];
        child_args.extend(args.iter().map(Into::into));
        child_args.push(CAPPED_CHILD.into());
        eprintln!(
            "rend serve: launching node under a {} MiB kernel ceiling ({})",
            cap / MIB,
            ceiling::available().as_str()
        );
        let run = ceiling::run_capped(
            &exe.into_os_string(),
            &child_args,
            cap,
            has(args, "--allow-unenforced"),
        )?;
        eprintln!("rend serve: node exited; {}", run.summary());
        return if run.success() {
            Ok(())
        } else {
            Err("node stopped under its memory ceiling".into())
        };
    }
    let host_total = sysmem::host_total_bytes().unwrap_or(8 << 30);
    let tier = sysmem::Tier::from_bytes(host_total);
    let limit = match (mib(args, "--limit-mib")?, cap) {
        (Some(limit), _) => limit,
        // Leave a quarter of the kernel cap for the process baseline and page cache.
        (None, Some(cap)) => cap / 4 * 3,
        (None, None) => tier.default_ceiling(host_total),
    };
    let cpus = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1);
    let max_jobs = count(args, "--max-jobs", (cpus / 4).max(1), 4096)?.max(1);
    let bind = opt(args, "--bind").unwrap_or("127.0.0.1:8710").to_string();
    let join = match opt(args, "--join") {
        None => None,
        Some(url) => {
            let advertise = opt(args, "--advertise")
                .ok_or("--join needs --advertise http://THIS-HOST:PORT that the fleet can reach")?;
            Endpoint::parse(advertise)?;
            Some((
                Endpoint::parse(url)?,
                advertise.to_string(),
                token(args, "--join-token", "REND_FLEET_TOKEN"),
            ))
        }
    };
    let opts = NodeOptions {
        bind,
        node_id: opt(args, "--node-id")
            .map(str::to_string)
            .unwrap_or_else(hostname),
        limit_bytes: limit,
        max_jobs,
        max_queue: count(args, "--max-queue", 16, 65_536)?,
        queue_timeout: Duration::from_secs(count(args, "--queue-timeout-s", 30, 3600)? as u64),
        max_tokens_cap: count(args, "--max-tokens", 512, 32_768)?.max(1),
        token: token(args, "--token", "REND_TOKEN"),
        join,
    };
    eprintln!("rend serve: loading {model} and calibrating the per-job envelope…");
    let engine = QwenEngine::load(Path::new(model))?;
    eprintln!(
        "rend serve: calibrated base working set {} bytes; envelope for 128+128 tokens {} bytes",
        engine.base_bytes(),
        rend_serve::engine::Engine::envelope_bytes(&engine, 128, 128)
    );
    let node = Node::new(opts, Arc::new(engine))?;
    let addr = node.start()?;
    let kernel = ceiling::self_charge()
        .map(|c| {
            format!(
                "{} MiB kernel ceiling ({})",
                c.limit / MIB,
                c.mechanism.as_str()
            )
        })
        .unwrap_or_else(|| "no kernel ceiling (use --cap-mib to enforce one)".into());
    println!(
        "Rend node '{}' on http://{addr} · {} tier · admission ceiling {} MiB · {max_jobs} job slot(s) · {kernel}",
        node.opts.node_id,
        tier.as_str(),
        limit / MIB
    );
    println!("  console  http://{addr}/\n  API      POST http://{addr}/v1/chat/completions (OpenAI-compatible)\n  metrics  http://{addr}/metrics");
    park()
}

pub fn fleet(args: &[String]) -> Result<(), String> {
    let mut nodes = Vec::new();
    for url in all(args, "--node") {
        nodes.push(Endpoint::parse(url)?);
    }
    if let Some(file) = opt(args, "--nodes-file") {
        let text = std::fs::read_to_string(file).map_err(|e| format!("{file}: {e}"))?;
        for line in text
            .lines()
            .map(str::trim)
            .filter(|l| !l.is_empty() && !l.starts_with('#'))
        {
            nodes.push(Endpoint::parse(line)?);
        }
    }
    let poll = count(args, "--poll-ms", 2000, 600_000)?.max(100);
    let fleet = Fleet::new(FleetOptions {
        bind: opt(args, "--bind").unwrap_or("127.0.0.1:8700").to_string(),
        token: token(args, "--token", "REND_FLEET_TOKEN"),
        node_token: token(args, "--node-token", "REND_TOKEN"),
        nodes,
        poll: Duration::from_millis(poll as u64),
    });
    let addr = fleet.start()?;
    println!(
        "Rend fleet on http://{addr} · {} pinned node(s); nodes may also join with `rend serve --join http://{addr} --advertise http://HOST:PORT`",
        fleet.status()["nodes_total"]
    );
    println!("  console  http://{addr}/\n  API      POST http://{addr}/v1/chat/completions\n  metrics  http://{addr}/metrics");
    park()
}

pub fn doctor(args: &[String]) -> Result<(), String> {
    let total = sysmem::host_total_bytes();
    let tier = total.map(sysmem::Tier::from_bytes);
    let mechanism = ceiling::available();
    let cpus = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1);
    let charge = ceiling::self_charge();
    let doc = serde_json::json!({
        "os": std::env::consts::OS,
        "arch": std::env::consts::ARCH,
        "cpus": cpus,
        "ram_bytes": total,
        "available_bytes": sysmem::host_available_bytes(),
        "tier": tier.map(|t| t.as_str()),
        "default_node_ceiling_bytes": tier.zip(total).map(|(t, b)| t.default_ceiling(b)),
        "ceiling_mechanism": mechanism.as_str(),
        "ceiling_enforced": mechanism.enforced(),
        "ceiling_limits": mechanism.limits(),
        "running_under_ceiling": charge.map(|c| serde_json::json!({"mechanism": c.mechanism.as_str(), "limit_bytes": c.limit, "current_bytes": c.current})),
        "gpu_plane": "unsupported (no live VRAM backend)",
        "models_dir": paths::models_dir(),
        "version": env!("CARGO_PKG_VERSION"),
    });
    if has(args, "--json") {
        println!("{doc}");
        return Ok(());
    }
    let gib = |b: Option<u64>| {
        b.map(|b| format!("{:.1} GiB", b as f64 / (1u64 << 30) as f64))
            .unwrap_or_else(|| "unknown".into())
    };
    println!("Rend doctor");
    println!(
        "  system        {} · {} · {cpus} CPU threads",
        std::env::consts::OS,
        std::env::consts::ARCH
    );
    println!(
        "  memory        {} installed · {} available",
        gib(total),
        gib(sysmem::host_available_bytes())
    );
    println!(
        "  tier          {} (Rend runs from laptops to rack servers; tier only sets defaults)",
        tier.map(|t| t.as_str()).unwrap_or("unknown")
    );
    println!(
        "  hard ceiling  {} — limits {}",
        mechanism.as_str(),
        mechanism.limits()
    );
    if !mechanism.enforced() {
        println!("                this OS has no per-process hard memory limit Rend can apply; runs are measure-only");
    }
    println!("  graphics      VRAM plane unsupported: no live GPU residency backend");
    println!("  models        {}", paths::models_dir().display());
    Ok(())
}
