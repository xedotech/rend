//! A Rend node: one host (PC, workstation or rack server) serving decode
//! jobs under a hard memory ceiling.
//!
//! Admission is semantic: each request reserves a calibrated envelope (base
//! working set + exact KV bytes for its positions) from the node's
//! `BudgetTracker`, then decodes under its own per-job tracker of that size.
//! A request that cannot fit waits in a bounded queue, then is rejected with
//! an explicit reason — never silently overcommitted. When the node itself
//! runs under a kernel ceiling (`--cap-mib`), physical peaks come from the
//! kernel and live Proof may turn GREEN; otherwise it stays YELLOW.

use crate::engine::{Engine, Message};
use crate::http::{self, Endpoint, Request};
use crate::{console, metrics};
use rend_core::budget::{BudgetTracker, Lease, Material, MemoryPlane};
use rend_core::{ceiling, sysmem};
use serde_json::{json, Value};
use std::collections::VecDeque;
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

pub struct NodeOptions {
    pub bind: String,
    pub node_id: String,
    pub limit_bytes: u64,
    pub max_jobs: usize,
    pub max_queue: usize,
    pub queue_timeout: Duration,
    pub max_tokens_cap: usize,
    pub token: Option<String>,
    /// Fleet to join, and the URL this node advertises to it.
    pub join: Option<(Endpoint, String, Option<String>)>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Outcome {
    Completed,
    Failed,
    Cancelled,
    RejectedTooLarge,
    RejectedQueueFull,
    RejectedTimeout,
}

impl Outcome {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Completed => "completed",
            Self::Failed => "failed",
            Self::Cancelled => "cancelled",
            Self::RejectedTooLarge => "rejected_too_large",
            Self::RejectedQueueFull => "rejected_queue_full",
            Self::RejectedTimeout => "rejected_timeout",
        }
    }
    pub const ALL: [Self; 6] = [
        Self::Completed,
        Self::Failed,
        Self::Cancelled,
        Self::RejectedTooLarge,
        Self::RejectedQueueFull,
        Self::RejectedTimeout,
    ];
}

#[derive(Clone)]
pub struct JobRecord {
    pub id: u64,
    pub finished_unix: u64,
    pub outcome: Outcome,
    pub prompt_tokens: usize,
    pub completion_tokens: usize,
    pub envelope_bytes: u64,
    pub owner_peak_bytes: u64,
    pub queue_ms: u64,
    pub decode_s: f64,
}

#[derive(Default)]
struct Slots {
    active: usize,
    queued: usize,
}

struct Stats {
    outcomes: [u64; 6],
    prompt_tokens: u64,
    completion_tokens: u64,
    decode_seconds: f64,
    /// ∫ active_jobs dt, for mean useful concurrency.
    active_integral: f64,
    busy_seconds: f64,
    last_change: Instant,
    last_active: usize,
    recent: VecDeque<JobRecord>,
}

pub struct Node {
    pub opts: NodeOptions,
    engine: Arc<dyn Engine>,
    budget: BudgetTracker,
    slots: Mutex<Slots>,
    freed: Condvar,
    stats: Mutex<Stats>,
    started: Instant,
    next_id: AtomicU64,
    connections: AtomicUsize,
}

pub struct Admission<'a> {
    node: &'a Node,
    _lease: Lease<'a>,
    pub envelope: u64,
    pub queue_ms: u64,
}

impl Drop for Admission<'_> {
    fn drop(&mut self) {
        let mut slots = self.node.slots.lock().unwrap();
        slots.active -= 1;
        self.node.note_active(slots.active);
        drop(slots);
        self.node.freed.notify_all();
    }
}

fn unix_now() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

impl Node {
    pub fn new(opts: NodeOptions, engine: Arc<dyn Engine>) -> Result<Arc<Self>, String> {
        if opts.max_jobs == 0 {
            return Err("max jobs must be at least 1".into());
        }
        let budget = BudgetTracker::new(MemoryPlane::Dram, opts.limit_bytes)
            .map_err(|e| format!("invalid node ceiling: {e:?}"))?;
        Ok(Arc::new(Self {
            opts,
            engine,
            budget,
            slots: Mutex::new(Slots::default()),
            freed: Condvar::new(),
            stats: Mutex::new(Stats {
                outcomes: [0; 6],
                prompt_tokens: 0,
                completion_tokens: 0,
                decode_seconds: 0.0,
                active_integral: 0.0,
                busy_seconds: 0.0,
                last_change: Instant::now(),
                last_active: 0,
                recent: VecDeque::new(),
            }),
            started: Instant::now(),
            next_id: AtomicU64::new(1),
            connections: AtomicUsize::new(0),
        }))
    }

    fn note_active(&self, active: usize) {
        let mut s = self.stats.lock().unwrap();
        let now = Instant::now();
        let dt = now.duration_since(s.last_change).as_secs_f64();
        s.active_integral += s.last_active as f64 * dt;
        if s.last_active > 0 {
            s.busy_seconds += dt;
        }
        s.last_change = now;
        s.last_active = active;
    }

    fn record(&self, job: JobRecord) {
        let mut s = self.stats.lock().unwrap();
        s.outcomes[Outcome::ALL.iter().position(|o| *o == job.outcome).unwrap()] += 1;
        s.prompt_tokens += job.prompt_tokens as u64;
        s.completion_tokens += job.completion_tokens as u64;
        s.decode_seconds += job.decode_s;
        s.recent.push_back(job);
        while s.recent.len() > 50 {
            s.recent.pop_front();
        }
    }

    /// Reserves `envelope` bytes and a job slot, waiting in the bounded
    /// queue up to the configured timeout.
    pub fn admit(&self, envelope: u64) -> Result<Admission<'_>, Outcome> {
        if envelope > self.opts.limit_bytes {
            return Err(Outcome::RejectedTooLarge);
        }
        let begin = Instant::now();
        let mut slots = self.slots.lock().unwrap();
        let mut queued = false;
        loop {
            if slots.active < self.opts.max_jobs {
                if let Ok(lease) = self.budget.try_admit(Material::Kv, envelope) {
                    if queued {
                        slots.queued -= 1;
                    }
                    slots.active += 1;
                    self.note_active(slots.active);
                    return Ok(Admission {
                        node: self,
                        _lease: lease,
                        envelope,
                        queue_ms: begin.elapsed().as_millis() as u64,
                    });
                }
            }
            if !queued {
                if slots.queued >= self.opts.max_queue {
                    return Err(Outcome::RejectedQueueFull);
                }
                slots.queued += 1;
                queued = true;
            }
            let left = self.opts.queue_timeout.saturating_sub(begin.elapsed());
            if left.is_zero() {
                slots.queued -= 1;
                return Err(Outcome::RejectedTimeout);
            }
            slots = self.freed.wait_timeout(slots, left).unwrap().0;
        }
    }

    /// Physical peak used for live Proof: the kernel charge when this node
    /// runs under a kernel ceiling, else the process peak RSS.
    fn physical_peak(&self) -> (Option<u64>, &'static str) {
        if let Some(charge) = ceiling::self_charge() {
            if let Some(peak) = charge.peak {
                return (Some(peak), "kernel cgroup peak (includes page cache)");
            }
        }
        (
            sysmem::self_rss().1,
            "process peak RSS (excludes page cache)",
        )
    }

    pub fn status(&self) -> Value {
        let (active, queued) = {
            let s = self.slots.lock().unwrap();
            (s.active, s.queued)
        };
        self.note_active(active);
        let s = self.stats.lock().unwrap();
        let uptime = self.started.elapsed().as_secs_f64();
        let mean_active = if uptime > 0.0 {
            s.active_integral / uptime
        } else {
            0.0
        };
        let completed = s.outcomes[0];
        let rejected: u64 = s.outcomes[3..].iter().sum();
        let tokens_per_s = if s.busy_seconds > 0.0 {
            s.completion_tokens as f64 / s.busy_seconds
        } else {
            0.0
        };
        let (rss, peak_rss) = sysmem::self_rss();
        let charge = ceiling::self_charge();
        let (physical_peak, peak_basis) = self.physical_peak();
        let kernel_enforced = charge.is_some();
        let model_bytes = self.engine.model_bytes();
        let cm = physical_peak
            .filter(|p| *p > 0 && completed > 0)
            .map(|p| model_bytes as f64 / p as f64);
        let wai = physical_peak.filter(|_| completed > 0).and_then(|peak| {
            rend_core::proof::wai(
                &rend_core::proof::WorkSample {
                    completed_units: s.completion_tokens,
                    elapsed: self.started.elapsed(),
                    mean_active_jobs: mean_active,
                },
                peak,
            )
        });
        let status = match cm {
            None => "UNSUPPORTED",
            Some(v) if v >= 2.0 && kernel_enforced => "GREEN",
            Some(_) => "YELLOW",
        };
        let host_total = sysmem::host_total_bytes();
        let recent: Vec<Value> = s
            .recent
            .iter()
            .rev()
            .take(20)
            .map(|j| {
                json!({"id": j.id, "finished_unix": j.finished_unix, "outcome": j.outcome.as_str(),
                "prompt_tokens": j.prompt_tokens, "completion_tokens": j.completion_tokens,
                "envelope_bytes": j.envelope_bytes, "owner_peak_bytes": j.owner_peak_bytes,
                "queue_ms": j.queue_ms, "decode_s": j.decode_s})
            })
            .collect();
        let outcomes: serde_json::Map<String, Value> = Outcome::ALL
            .iter()
            .zip(s.outcomes)
            .map(|(o, n)| (o.as_str().to_string(), json!(n)))
            .collect();
        json!({
            "role": "node",
            "node": self.opts.node_id,
            "version": env!("CARGO_PKG_VERSION"),
            "uptime_s": uptime,
            "model": {"id": self.engine.model_id(), "bytes": model_bytes,
                      "context": self.engine.context(), "sampling": self.engine.sampling()},
            "host": {"os": std::env::consts::OS, "arch": std::env::consts::ARCH,
                     "cpus": thread::available_parallelism().map(|n| n.get()).unwrap_or(1),
                     "total_bytes": host_total, "available_bytes": sysmem::host_available_bytes(),
                     "tier": host_total.map(|t| sysmem::Tier::from_bytes(t).as_str())},
            "ceiling": {
                "limit_bytes": self.opts.limit_bytes,
                "reserved_bytes": self.budget.current(),
                "reserved_peak_bytes": self.budget.peak(),
                "free_bytes": self.opts.limit_bytes - self.budget.current(),
                "admission": "calibrated per-job envelope (base + KV per position)",
                "kernel": charge.map(|c| json!({"mechanism": c.mechanism.as_str(),
                    "limits": c.mechanism.limits(), "limit_bytes": c.limit,
                    "current_bytes": c.current, "peak_bytes": c.peak})),
            },
            "process": {"rss_bytes": rss, "peak_rss_bytes": peak_rss},
            "jobs": {"active": active, "queued": queued, "max_jobs": self.opts.max_jobs,
                     "max_queue": self.opts.max_queue},
            "totals": {"requests": s.outcomes.iter().sum::<u64>(), "completed": completed,
                       "rejected": rejected, "failed": s.outcomes[1], "cancelled": s.outcomes[2],
                       "outcomes": outcomes,
                       "prompt_tokens": s.prompt_tokens, "completion_tokens": s.completion_tokens},
            "throughput": {"completion_tokens_per_busy_s": tokens_per_s,
                           "mean_active_jobs": mean_active, "busy_s": s.busy_seconds},
            "proof": {
                "plane": "dram", "method": "live decode", "status": status,
                "cm": cm, "effective_addressable_bytes": model_bytes,
                "peak_resident_bytes": physical_peak, "peak_basis": peak_basis,
                "kernel_enforced": kernel_enforced,
                "wai": wai, "wai_unit": "completion tokens/s × mean active jobs / peak GiB",
                "note": "CM = model bytes addressed by every decoded token / physical peak on this plane. \
        GREEN needs completed work under a kernel ceiling. Not FLOPS, not a speed claim; VRAM plane unsupported.",
            },
            "recent": recent,
        })
    }

    fn chat(&self, stream: &mut TcpStream, request: &Request) -> std::io::Result<()> {
        let id = self.next_id.fetch_add(1, Ordering::Relaxed);
        let body: Value = match serde_json::from_slice(&request.body) {
            Ok(v) => v,
            Err(e) => {
                return http::error(
                    stream,
                    400,
                    "invalid_request_error",
                    &format!("invalid JSON: {e}"),
                )
            }
        };
        let messages: Vec<Message> = match body["messages"].as_array() {
            Some(list) if !list.is_empty() => {
                let mut out = Vec::new();
                for m in list {
                    let (Some(role), Some(content)) = (m["role"].as_str(), m["content"].as_str())
                    else {
                        return http::error(
                            stream,
                            400,
                            "invalid_request_error",
                            "each message needs string role and content",
                        );
                    };
                    out.push(Message {
                        role: role.into(),
                        content: content.into(),
                    });
                }
                out
            }
            _ => {
                return http::error(
                    stream,
                    400,
                    "invalid_request_error",
                    "messages must be a non-empty array",
                )
            }
        };
        if let Some(model) = body["model"].as_str() {
            if !model.is_empty() && model != "auto" && model != self.engine.model_id() {
                return http::error(
                    stream,
                    404,
                    "model_not_found",
                    &format!("this node serves '{}'", self.engine.model_id()),
                );
            }
        }
        let max_new = body["max_tokens"]
            .as_u64()
            .or(body["max_completion_tokens"].as_u64())
            .unwrap_or(128)
            .clamp(1, self.opts.max_tokens_cap as u64) as usize;
        let streaming = body["stream"].as_bool().unwrap_or(false);
        let prompt = match self.engine.encode(&messages) {
            Ok(ids) => ids,
            Err(e) => return http::error(stream, 400, "invalid_request_error", &e),
        };
        if prompt.len() + max_new > self.engine.context() {
            return http::error(
                stream,
                400,
                "context_length_exceeded",
                "prompt plus max_tokens exceeds the model context",
            );
        }
        let envelope = self.engine.envelope_bytes(prompt.len(), max_new);
        let reject = |outcome: Outcome| JobRecord {
            id,
            finished_unix: unix_now(),
            outcome,
            prompt_tokens: 0,
            completion_tokens: 0,
            envelope_bytes: envelope,
            owner_peak_bytes: 0,
            queue_ms: 0,
            decode_s: 0.0,
        };
        let admission = match self.admit(envelope) {
            Ok(a) => a,
            Err(outcome) => {
                self.record(reject(outcome));
                let (status, msg) = match outcome {
                    Outcome::RejectedTooLarge => (
                        400,
                        format!(
                            "request needs a {envelope}-byte envelope; node ceiling is {} bytes",
                            self.opts.limit_bytes
                        ),
                    ),
                    Outcome::RejectedQueueFull => (429, "node queue is full".to_string()),
                    _ => (
                        503,
                        "no memory envelope became free before the queue timeout".to_string(),
                    ),
                };
                return http::respond(
                    stream,
                    status,
                    "application/json",
                    &[
                        ("Retry-After", "2".into()),
                        ("X-Rend-Node", self.opts.node_id.clone()),
                    ],
                    json!({"error": {"type": outcome.as_str(), "message": msg}})
                        .to_string()
                        .as_bytes(),
                );
            }
        };
        let job_budget = match BudgetTracker::new(MemoryPlane::Dram, envelope) {
            Ok(b) => b,
            Err(e) => return http::error(stream, 500, "server_error", &format!("{e:?}")),
        };
        let chat_id = format!("chatcmpl-{}-{id}", self.opts.node_id);
        let created = unix_now();
        let model = self.engine.model_id().to_string();
        let cancel = AtomicBool::new(false);
        let begin = Instant::now();
        let node_header = [("X-Rend-Node", self.opts.node_id.clone())];
        let mut text = String::new();
        let mut client_gone = false;
        let result = if streaming {
            http::start_events(stream, &node_header)?;
            let first = json!({"id": chat_id, "object": "chat.completion.chunk", "created": created,
                "model": model, "choices": [{"index": 0, "delta": {"role": "assistant"}, "finish_reason": null}]});
            client_gone |= http::event(stream, &first.to_string()).is_err();
            let mut on_text = |chunk: &str| {
                let event = json!({"id": chat_id, "object": "chat.completion.chunk", "created": created,
                    "model": model, "choices": [{"index": 0, "delta": {"content": chunk}, "finish_reason": null}]});
                client_gone |= http::event(stream, &event.to_string()).is_err();
                !client_gone
            };
            self.engine
                .generate(&prompt, max_new, &job_budget, &cancel, &mut on_text)
        } else {
            let mut on_text = |chunk: &str| {
                text.push_str(chunk);
                true
            };
            self.engine
                .generate(&prompt, max_new, &job_budget, &cancel, &mut on_text)
        };
        let decode_s = begin.elapsed().as_secs_f64();
        let queue_ms = admission.queue_ms;
        drop(admission);
        let rend = |g: Option<&crate::engine::Generation>| {
            json!({
                "node": self.opts.node_id, "envelope_bytes": envelope,
                "owner_peak_bytes": job_budget.peak(), "queue_ms": queue_ms, "decode_s": decode_s,
                "sampling": self.engine.sampling(),
                "completion_tokens_per_s": g.map(|g| g.completion_tokens as f64 / decode_s.max(1e-9)),
            })
        };
        match result {
            Ok(g) => {
                self.record(JobRecord {
                    id,
                    finished_unix: unix_now(),
                    outcome: Outcome::Completed,
                    prompt_tokens: g.prompt_tokens,
                    completion_tokens: g.completion_tokens,
                    envelope_bytes: envelope,
                    owner_peak_bytes: job_budget.peak(),
                    queue_ms,
                    decode_s,
                });
                let usage = json!({"prompt_tokens": g.prompt_tokens, "completion_tokens": g.completion_tokens,
                    "total_tokens": g.prompt_tokens + g.completion_tokens});
                if streaming {
                    let last = json!({"id": chat_id, "object": "chat.completion.chunk", "created": created,
                        "model": model, "choices": [{"index": 0, "delta": {}, "finish_reason": g.finish_reason}],
                        "usage": usage, "rend": rend(Some(&g))});
                    let _ = http::event(stream, &last.to_string());
                    let _ = http::event(stream, "[DONE]");
                    Ok(())
                } else {
                    http::respond(stream, 200, "application/json", &node_header, json!({
                        "id": chat_id, "object": "chat.completion", "created": created, "model": model,
                        "choices": [{"index": 0, "message": {"role": "assistant", "content": text},
                                     "finish_reason": g.finish_reason}],
                        "usage": usage, "rend": rend(Some(&g)),
                    }).to_string().as_bytes())
                }
            }
            Err(e) => {
                let outcome = if client_gone || cancel.load(Ordering::Relaxed) {
                    Outcome::Cancelled
                } else {
                    Outcome::Failed
                };
                self.record(JobRecord {
                    id,
                    finished_unix: unix_now(),
                    outcome,
                    prompt_tokens: prompt.len(),
                    completion_tokens: 0,
                    envelope_bytes: envelope,
                    owner_peak_bytes: job_budget.peak(),
                    queue_ms,
                    decode_s,
                });
                if streaming {
                    let _ = http::event(
                        stream,
                        &json!({"error": {"type": "decode_failed", "message": e}}).to_string(),
                    );
                    Ok(())
                } else {
                    http::error(stream, 500, "decode_failed", &e)
                }
            }
        }
    }

    fn authorized(&self, request: &Request) -> bool {
        match &self.opts.token {
            None => true,
            Some(t) => http::token_matches(request.bearer(), t),
        }
    }

    pub fn handle(&self, mut stream: TcpStream) {
        let request = match http::read_request(&mut stream) {
            Ok(r) => r,
            Err(_) => {
                let _ = http::error(
                    &mut stream,
                    400,
                    "invalid_request_error",
                    "malformed or oversized request",
                );
                return;
            }
        };
        let open = matches!(request.path.as_str(), "/" | "/v1/health" | "/favicon.ico");
        if !open && !self.authorized(&request) {
            let _ = http::error(
                &mut stream,
                401,
                "unauthorized",
                "missing or invalid bearer token",
            );
            return;
        }
        let _ = match (request.method.as_str(), request.path.as_str()) {
            ("GET", "/") => http::respond(
                &mut stream,
                200,
                "text/html; charset=utf-8",
                &[("Content-Security-Policy", console::CSP.into())],
                console::HTML.as_bytes(),
            ),
            ("GET", "/v1/health") => http::json(
                &mut stream,
                200,
                &json!({"ok": true, "node": self.opts.node_id}),
            ),
            ("GET", "/v1/status") => http::json(&mut stream, 200, &self.status()),
            ("GET", "/v1/models") => http::json(
                &mut stream,
                200,
                &json!({"object": "list", "data": [
                {"id": self.engine.model_id(), "object": "model", "owned_by": "local", "created": 0}]}),
            ),
            ("GET", "/metrics") => http::respond(
                &mut stream,
                200,
                "text/plain; version=0.0.4",
                &[],
                metrics::node(&self.status()).as_bytes(),
            ),
            ("POST", "/v1/chat/completions") => self.chat(&mut stream, &request),
            (_, "/v1/chat/completions") | (_, "/v1/status") => {
                http::error(&mut stream, 405, "method_not_allowed", "wrong method")
            }
            _ => http::error(&mut stream, 404, "not_found", "no such endpoint"),
        };
    }

    /// Binds and serves forever on background threads; returns the address.
    pub fn start(self: &Arc<Self>) -> Result<SocketAddr, String> {
        let listener = TcpListener::bind(&self.opts.bind)
            .map_err(|e| format!("bind {} failed: {e}", self.opts.bind))?;
        let addr = listener.local_addr().map_err(|e| e.to_string())?;
        if !addr.ip().is_loopback() && self.opts.token.is_none() {
            return Err("refusing to listen beyond loopback without --token".into());
        }
        let max_connections = self.opts.max_jobs + self.opts.max_queue + 64;
        let node = Arc::clone(self);
        thread::spawn(move || {
            for stream in listener.incoming().flatten() {
                if node.connections.load(Ordering::Relaxed) >= max_connections {
                    let mut stream = stream;
                    let _ =
                        http::error(&mut stream, 503, "overloaded", "too many open connections");
                    continue;
                }
                node.connections.fetch_add(1, Ordering::Relaxed);
                let node = Arc::clone(&node);
                thread::spawn(move || {
                    node.handle(stream);
                    node.connections.fetch_sub(1, Ordering::Relaxed);
                });
            }
        });
        if let Some((fleet, advertise, token)) = &self.opts.join {
            let (fleet, advertise, token) = (fleet.clone(), advertise.clone(), token.clone());
            let node_id = self.opts.node_id.clone();
            thread::spawn(move || loop {
                let body = json!({"url": advertise, "node": node_id}).to_string();
                let _ = http::fetch(
                    &fleet,
                    "POST",
                    "/v1/fleet/register",
                    token.as_deref(),
                    body.as_bytes(),
                    Duration::from_secs(3),
                );
                thread::sleep(Duration::from_secs(10));
            });
        }
        Ok(addr)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::TestEngine;

    fn node(limit: u64, envelope: u64, max_jobs: usize, max_queue: usize) -> Arc<Node> {
        Node::new(
            NodeOptions {
                bind: "127.0.0.1:0".into(),
                node_id: "t".into(),
                limit_bytes: limit,
                max_jobs,
                max_queue,
                queue_timeout: Duration::from_millis(200),
                max_tokens_cap: 64,
                token: None,
                join: None,
            },
            Arc::new(TestEngine {
                per_token: Duration::from_millis(5),
                envelope,
            }),
        )
        .unwrap()
    }

    #[test]
    fn admission_respects_the_memory_ceiling_and_queue() {
        let n = node(1000, 400, 8, 0);
        let a = n.admit(400).unwrap();
        let b = n.admit(400).unwrap();
        // A third envelope would exceed 1000 bytes; queue is zero.
        assert_eq!(n.admit(400).err(), Some(Outcome::RejectedQueueFull));
        assert_eq!(n.admit(2000).err(), Some(Outcome::RejectedTooLarge));
        drop(a);
        let _c = n.admit(400).unwrap();
        drop(b);
        assert!(n.budget.peak() <= 1000);
    }

    #[test]
    fn queued_job_times_out_when_nothing_frees() {
        let n = node(500, 400, 8, 4);
        let _a = n.admit(400).unwrap();
        assert_eq!(n.admit(400).err(), Some(Outcome::RejectedTimeout));
        assert_eq!(n.slots.lock().unwrap().queued, 0);
    }

    #[test]
    fn queued_job_starts_when_an_envelope_frees() {
        let n = node(500, 400, 8, 4);
        let a = n.admit(400).unwrap();
        let n2 = Arc::clone(&n);
        let waiter = thread::spawn(move || n2.admit(400).map(|adm| adm.queue_ms).is_ok());
        thread::sleep(Duration::from_millis(50));
        drop(a);
        assert!(waiter.join().unwrap());
    }

    #[test]
    fn job_slots_cap_concurrency_even_with_free_memory() {
        let n = node(10_000, 10, 1, 0);
        let _a = n.admit(10).unwrap();
        assert_eq!(n.admit(10).err(), Some(Outcome::RejectedQueueFull));
    }

    #[test]
    fn status_without_work_is_not_green() {
        let n = node(1000, 100, 2, 2);
        let s = n.status();
        assert_eq!(s["proof"]["status"], "UNSUPPORTED");
        assert!(s["proof"]["cm"].is_null());
        assert_eq!(s["ceiling"]["limit_bytes"], 1000);
    }

    #[test]
    fn non_loopback_bind_requires_a_token() {
        let n = Node::new(
            NodeOptions {
                bind: "0.0.0.0:0".into(),
                node_id: "t".into(),
                limit_bytes: 1000,
                max_jobs: 1,
                max_queue: 0,
                queue_timeout: Duration::from_millis(10),
                max_tokens_cap: 8,
                token: None,
                join: None,
            },
            Arc::new(TestEngine {
                per_token: Duration::from_millis(1),
                envelope: 10,
            }),
        )
        .unwrap();
        assert!(n.start().unwrap_err().contains("--token"));
    }
}
