//! Fleet coordinator for racks and data centers: aggregates node status and
//! routes each request to the node with the most free memory headroom,
//! failing over when a node's admission control rejects it.
//!
//! The coordinator holds no model and decodes nothing; every node keeps its
//! own hard ceiling. A fleet is only as large as the nodes that joined it —
//! capacity figures are sums of what nodes report, never extrapolated.

use crate::http::{self, Endpoint, Request};
use crate::{console, metrics};
use serde_json::{json, Value};
use std::io::{Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

pub struct FleetOptions {
    pub bind: String,
    /// Required from clients and joining nodes when set.
    pub token: Option<String>,
    /// Sent to nodes when they require a token.
    pub node_token: Option<String>,
    pub nodes: Vec<Endpoint>,
    pub poll: Duration,
}

struct Member {
    endpoint: Endpoint,
    name: String,
    pinned: bool,
    healthy: bool,
    last_seen: Option<Instant>,
    status: Option<Value>,
    routed: u64,
    rejected: u64,
    errors: u64,
    inflight: usize,
}

pub struct Fleet {
    opts: FleetOptions,
    members: Mutex<Vec<Member>>,
    started: Instant,
    routed: AtomicU64,
    unplaced: AtomicU64,
}

/// Registered nodes that stop heartbeating are dropped after this.
const EXPIRY: Duration = Duration::from_secs(45);

impl Fleet {
    pub fn new(opts: FleetOptions) -> Arc<Self> {
        let members = opts
            .nodes
            .iter()
            .map(|e| Member {
                endpoint: e.clone(),
                name: e.url(),
                pinned: true,
                healthy: false,
                last_seen: None,
                status: None,
                routed: 0,
                rejected: 0,
                errors: 0,
                inflight: 0,
            })
            .collect();
        Arc::new(Self {
            opts,
            members: Mutex::new(members),
            started: Instant::now(),
            routed: AtomicU64::new(0),
            unplaced: AtomicU64::new(0),
        })
    }

    fn register(&self, url: &str, name: Option<&str>) -> Result<(), String> {
        let endpoint = Endpoint::parse(url)?;
        let mut members = self.members.lock().unwrap();
        if let Some(m) = members.iter_mut().find(|m| m.endpoint == endpoint) {
            m.last_seen = Some(Instant::now());
            if let Some(n) = name {
                m.name = n.to_string();
            }
            return Ok(());
        }
        if members.len() >= 4096 {
            return Err("fleet member limit reached".into());
        }
        members.push(Member {
            name: name.map(str::to_string).unwrap_or_else(|| endpoint.url()),
            endpoint,
            pinned: false,
            healthy: false,
            last_seen: Some(Instant::now()),
            status: None,
            routed: 0,
            rejected: 0,
            errors: 0,
            inflight: 0,
        });
        Ok(())
    }

    /// Polls every member's status in parallel, once.
    pub fn poll_once(&self) {
        let targets: Vec<Endpoint> = {
            let mut members = self.members.lock().unwrap();
            members.retain(|m| m.pinned || m.last_seen.is_some_and(|t| t.elapsed() < EXPIRY));
            members.iter().map(|m| m.endpoint.clone()).collect()
        };
        let token = self.opts.node_token.clone();
        let results: Vec<(Endpoint, Option<Value>)> = thread::scope(|s| {
            let handles: Vec<_> = targets
                .into_iter()
                .map(|e| {
                    let token = token.clone();
                    s.spawn(move || {
                        let status = http::fetch(
                            &e,
                            "GET",
                            "/v1/status",
                            token.as_deref(),
                            b"",
                            Duration::from_secs(3),
                        )
                        .ok()
                        .filter(|(code, _)| *code == 200)
                        .and_then(|(_, body)| serde_json::from_slice::<Value>(&body).ok());
                        (e, status)
                    })
                })
                .collect();
            handles.into_iter().filter_map(|h| h.join().ok()).collect()
        });
        let mut members = self.members.lock().unwrap();
        for (endpoint, status) in results {
            if let Some(m) = members.iter_mut().find(|m| m.endpoint == endpoint) {
                m.healthy = status.is_some();
                if let Some(s) = status {
                    if let Some(n) = s["node"].as_str() {
                        m.name = n.to_string();
                    }
                    m.last_seen = Some(Instant::now());
                    m.status = Some(s);
                }
            }
        }
    }

    /// Candidate nodes, best first: free job slots, then free envelope
    /// bytes, then fewest active jobs.
    fn candidates(&self, model: Option<&str>) -> Vec<Endpoint> {
        let members = self.members.lock().unwrap();
        let mut ranked: Vec<(bool, u64, u64, Endpoint)> = members
            .iter()
            .filter(|m| m.healthy)
            .filter_map(|m| {
                let s = m.status.as_ref()?;
                if let Some(want) = model.filter(|w| !w.is_empty() && *w != "auto") {
                    if s["model"]["id"].as_str() != Some(want) {
                        return None;
                    }
                }
                let active = s["jobs"]["active"].as_u64().unwrap_or(0) + m.inflight as u64;
                let max = s["jobs"]["max_jobs"].as_u64().unwrap_or(1);
                let free = s["ceiling"]["free_bytes"].as_u64().unwrap_or(0);
                Some((active < max, free, active, m.endpoint.clone()))
            })
            .collect();
        ranked.sort_by(|a, b| b.0.cmp(&a.0).then(b.1.cmp(&a.1)).then(a.2.cmp(&b.2)));
        ranked.into_iter().map(|r| r.3).collect()
    }

    fn adjust(&self, endpoint: &Endpoint, f: impl FnOnce(&mut Member)) {
        if let Some(m) = self
            .members
            .lock()
            .unwrap()
            .iter_mut()
            .find(|m| &m.endpoint == endpoint)
        {
            f(m);
        }
    }

    fn route(&self, client: &mut TcpStream, request: &Request) -> std::io::Result<()> {
        let body: Value = serde_json::from_slice(&request.body).unwrap_or(Value::Null);
        let model = body["model"].as_str();
        let candidates = self.candidates(model);
        if candidates.is_empty() {
            self.unplaced.fetch_add(1, Ordering::Relaxed);
            return http::error(
                client,
                503,
                "no_capacity",
                "no healthy node serves this model",
            );
        }
        for endpoint in candidates {
            self.adjust(&endpoint, |m| m.inflight += 1);
            let sent = http::send(
                &endpoint,
                "POST",
                "/v1/chat/completions",
                self.opts.node_token.as_deref(),
                &request.body,
                Duration::from_secs(600),
            );
            let (status, headers, mut reader) = match sent {
                Ok(r) => r,
                Err(_) => {
                    self.adjust(&endpoint, |m| {
                        m.inflight -= 1;
                        m.errors += 1;
                        m.healthy = false;
                    });
                    continue;
                }
            };
            if status == 429 || status == 503 {
                // Admission control said no: try the next node.
                self.adjust(&endpoint, |m| {
                    m.inflight -= 1;
                    m.rejected += 1;
                });
                continue;
            }
            let content_type = headers
                .iter()
                .find(|(k, _)| k.eq_ignore_ascii_case("content-type"))
                .map(|(_, v)| v.clone())
                .unwrap_or_else(|| "application/json".into());
            let node = headers
                .iter()
                .find(|(k, _)| k.eq_ignore_ascii_case("x-rend-node"))
                .map(|(_, v)| v.clone())
                .unwrap_or_default();
            let head = format!(
                "HTTP/1.1 {status} {}\r\nContent-Type: {content_type}\r\nConnection: close\r\nCache-Control: no-store\r\nX-Rend-Node: {node}\r\nX-Rend-Routed-By: fleet\r\n\r\n",
                http::reason(status)
            );
            let relayed = (|| -> std::io::Result<()> {
                client.write_all(head.as_bytes())?;
                let mut buf = [0u8; 8192];
                loop {
                    let n = reader.read(&mut buf)?;
                    if n == 0 {
                        break;
                    }
                    client.write_all(&buf[..n])?;
                    client.flush()?;
                }
                Ok(())
            })();
            self.routed.fetch_add(1, Ordering::Relaxed);
            self.adjust(&endpoint, |m| {
                m.inflight -= 1;
                m.routed += 1;
            });
            return relayed;
        }
        self.unplaced.fetch_add(1, Ordering::Relaxed);
        http::respond(client, 503, "application/json", &[("Retry-After", "2".into())],
            json!({"error": {"type": "no_capacity",
                "message": "every node's admission control rejected the request (memory ceiling or queue full)"}})
                .to_string().as_bytes())
    }

    pub fn status(&self) -> Value {
        let members = self.members.lock().unwrap();
        let mut total = json!({"limit_bytes": 0u64, "reserved_bytes": 0u64, "free_bytes": 0u64,
            "active": 0u64, "queued": 0u64, "max_jobs": 0u64, "completed": 0u64, "rejected": 0u64,
            "completion_tokens": 0u64, "host_bytes": 0u64, "peak_bytes": 0u64});
        let mut tokens_per_s = 0.0;
        let mut up = 0;
        let mut nodes = Vec::new();
        for m in members.iter() {
            let s = m.status.clone().unwrap_or(Value::Null);
            if m.healthy {
                up += 1;
                let add = |t: &mut Value, key: &str, v: &Value| {
                    let cur = t[key].as_u64().unwrap_or(0);
                    t[key] = json!(cur + v.as_u64().unwrap_or(0));
                };
                add(&mut total, "limit_bytes", &s["ceiling"]["limit_bytes"]);
                add(
                    &mut total,
                    "reserved_bytes",
                    &s["ceiling"]["reserved_bytes"],
                );
                add(&mut total, "free_bytes", &s["ceiling"]["free_bytes"]);
                add(&mut total, "active", &s["jobs"]["active"]);
                add(&mut total, "queued", &s["jobs"]["queued"]);
                add(&mut total, "max_jobs", &s["jobs"]["max_jobs"]);
                add(&mut total, "completed", &s["totals"]["completed"]);
                add(&mut total, "rejected", &s["totals"]["rejected"]);
                add(
                    &mut total,
                    "completion_tokens",
                    &s["totals"]["completion_tokens"],
                );
                add(&mut total, "host_bytes", &s["host"]["total_bytes"]);
                add(&mut total, "peak_bytes", &s["proof"]["peak_resident_bytes"]);
                tokens_per_s += s["throughput"]["completion_tokens_per_busy_s"]
                    .as_f64()
                    .unwrap_or(0.0);
            }
            nodes.push(json!({
                "name": m.name, "url": m.endpoint.url(), "pinned": m.pinned, "healthy": m.healthy,
                "seen_s_ago": m.last_seen.map(|t| t.elapsed().as_secs_f64()),
                "routed": m.routed, "rejected_by_node": m.rejected, "errors": m.errors, "inflight": m.inflight,
                "status": s,
            }));
        }
        json!({
            "role": "fleet",
            "node": "fleet",
            "version": env!("CARGO_PKG_VERSION"),
            "uptime_s": self.started.elapsed().as_secs_f64(),
            "nodes_up": up,
            "nodes_total": members.len(),
            "routed": self.routed.load(Ordering::Relaxed),
            "unplaced": self.unplaced.load(Ordering::Relaxed),
            "totals": total,
            "throughput": {"completion_tokens_per_busy_s_sum": tokens_per_s},
            "note": "Fleet figures are sums of what live nodes report; each node enforces its own ceiling.",
            "nodes": nodes,
        })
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
        let open = matches!(request.path.as_str(), "/" | "/v1/health");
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
            ("GET", "/v1/health") => {
                http::json(&mut stream, 200, &json!({"ok": true, "role": "fleet"}))
            }
            ("GET", "/v1/status") => http::json(&mut stream, 200, &self.status()),
            ("GET", "/v1/models") => {
                let members = self.members.lock().unwrap();
                let mut ids: Vec<String> = members
                    .iter()
                    .filter(|m| m.healthy)
                    .filter_map(|m| {
                        m.status.as_ref()?["model"]["id"]
                            .as_str()
                            .map(str::to_string)
                    })
                    .collect();
                ids.sort();
                ids.dedup();
                http::json(
                    &mut stream,
                    200,
                    &json!({"object": "list", "data": ids.iter()
                    .map(|id| json!({"id": id, "object": "model", "owned_by": "fleet", "created": 0})).collect::<Vec<_>>()}),
                )
            }
            ("GET", "/metrics") => http::respond(
                &mut stream,
                200,
                "text/plain; version=0.0.4",
                &[],
                metrics::fleet(&self.status()).as_bytes(),
            ),
            ("POST", "/v1/fleet/register") => {
                let body: Value = serde_json::from_slice(&request.body).unwrap_or(Value::Null);
                match body["url"]
                    .as_str()
                    .ok_or("url required".to_string())
                    .and_then(|u| self.register(u, body["node"].as_str()))
                {
                    Ok(()) => http::json(&mut stream, 200, &json!({"ok": true})),
                    Err(e) => http::error(&mut stream, 400, "invalid_request_error", &e),
                }
            }
            ("POST", "/v1/chat/completions") => self.route(&mut stream, &request),
            _ => http::error(&mut stream, 404, "not_found", "no such endpoint"),
        };
    }

    pub fn start(self: &Arc<Self>) -> Result<SocketAddr, String> {
        let listener = TcpListener::bind(&self.opts.bind)
            .map_err(|e| format!("bind {} failed: {e}", self.opts.bind))?;
        let addr = listener.local_addr().map_err(|e| e.to_string())?;
        if !addr.ip().is_loopback() && self.opts.token.is_none() {
            return Err("refusing to listen beyond loopback without --token".into());
        }
        let fleet = Arc::clone(self);
        thread::spawn(move || loop {
            fleet.poll_once();
            thread::sleep(fleet.opts.poll);
        });
        let fleet = Arc::clone(self);
        thread::spawn(move || {
            for stream in listener.incoming().flatten() {
                let fleet = Arc::clone(&fleet);
                thread::spawn(move || fleet.handle(stream));
            }
        });
        Ok(addr)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::TestEngine;
    use crate::node::{Node, NodeOptions};

    fn test_node(name: &str, limit: u64, max_jobs: usize) -> (Arc<Node>, Endpoint) {
        let node = Node::new(
            NodeOptions {
                bind: "127.0.0.1:0".into(),
                node_id: name.into(),
                limit_bytes: limit,
                max_jobs,
                max_queue: 0,
                queue_timeout: Duration::from_millis(50),
                max_tokens_cap: 32,
                token: None,
                join: None,
            },
            Arc::new(TestEngine {
                per_token: Duration::from_millis(40),
                envelope: 1000,
            }),
        )
        .unwrap();
        let addr = node.start().unwrap();
        (
            node,
            Endpoint {
                host: "127.0.0.1".into(),
                port: addr.port(),
            },
        )
    }

    fn chat(fleet: &Endpoint, words: &str) -> (u16, Value) {
        let body =
            json!({"messages": [{"role": "user", "content": words}], "max_tokens": 4}).to_string();
        let (status, bytes) = http::fetch(
            fleet,
            "POST",
            "/v1/chat/completions",
            None,
            body.as_bytes(),
            Duration::from_secs(10),
        )
        .unwrap();
        (
            status,
            serde_json::from_slice(&bytes).unwrap_or(Value::Null),
        )
    }

    #[test]
    fn fleet_routes_to_headroom_and_fails_over_on_rejection() {
        // Node A fits one envelope; node B fits three.
        let (_a, ea) = test_node("a", 1500, 4);
        let (_b, eb) = test_node("b", 3500, 4);
        let fleet = Fleet::new(FleetOptions {
            bind: "127.0.0.1:0".into(),
            token: None,
            node_token: None,
            nodes: vec![ea, eb],
            poll: Duration::from_millis(50),
        });
        let addr = fleet.start().unwrap();
        let fe = Endpoint {
            host: "127.0.0.1".into(),
            port: addr.port(),
        };
        thread::sleep(Duration::from_millis(300));
        let status = fleet.status();
        assert_eq!(status["nodes_up"], 2);
        assert_eq!(status["totals"]["limit_bytes"], 5000);

        // Four concurrent jobs of 1000 bytes: capacity is exactly 1 + 3.
        let handles: Vec<_> = (0..4)
            .map(|_| {
                let fe = fe.clone();
                thread::spawn(move || chat(&fe, "one two three four"))
            })
            .collect();
        let results: Vec<(u16, Value)> = handles.into_iter().map(|h| h.join().unwrap()).collect();
        let ok: Vec<&Value> = results
            .iter()
            .filter(|(s, _)| *s == 200)
            .map(|(_, v)| v)
            .collect();
        assert_eq!(ok.len(), 4, "{results:?}");
        let on_a = ok.iter().filter(|v| v["rend"]["node"] == "a").count();
        let on_b = ok.iter().filter(|v| v["rend"]["node"] == "b").count();
        assert_eq!((on_a, on_b), (1, 3));

        // A fifth concurrent job beyond fleet capacity is rejected, not overcommitted.
        let handles: Vec<_> = (0..5)
            .map(|_| {
                let fe = fe.clone();
                thread::spawn(move || chat(&fe, "one two three four"))
            })
            .collect();
        let codes: Vec<u16> = handles.into_iter().map(|h| h.join().unwrap().0).collect();
        assert_eq!(codes.iter().filter(|c| **c == 200).count(), 4, "{codes:?}");
        assert_eq!(codes.iter().filter(|c| **c == 503).count(), 1, "{codes:?}");
    }

    #[test]
    fn nodes_can_join_and_expire() {
        let fleet = Fleet::new(FleetOptions {
            bind: "127.0.0.1:0".into(),
            token: Some("s3cret".into()),
            node_token: None,
            nodes: vec![],
            poll: Duration::from_secs(60),
        });
        fleet
            .register("http://127.0.0.1:9", Some("rack1-n1"))
            .unwrap();
        assert!(fleet.register("ftp://x:1", None).is_err());
        assert_eq!(fleet.status()["nodes_total"], 1);
        fleet.members.lock().unwrap()[0].last_seen = Some(Instant::now() - EXPIRY * 2);
        fleet.poll_once();
        assert_eq!(fleet.status()["nodes_total"], 0);
    }
}
