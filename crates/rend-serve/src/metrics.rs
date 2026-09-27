//! Prometheus text exposition for nodes and fleets.

use serde_json::Value;
use std::fmt::Write;

fn gauge(out: &mut String, name: &str, help: &str, kind: &str, samples: &[(String, f64)]) {
    let _ = writeln!(out, "# HELP {name} {help}");
    let _ = writeln!(out, "# TYPE {name} {kind}");
    for (labels, value) in samples {
        if labels.is_empty() {
            let _ = writeln!(out, "{name} {value}");
        } else {
            let _ = writeln!(out, "{name}{{{labels}}} {value}");
        }
    }
}

fn num(v: &Value) -> f64 {
    v.as_f64().unwrap_or(0.0)
}

fn label(v: &str) -> String {
    v.replace('\\', "\\\\")
        .replace('"', "\\\"")
        .replace('\n', " ")
}

fn node_samples(out: &mut String, s: &Value, labels: &str) {
    let l = |extra: &str| match (labels.is_empty(), extra.is_empty()) {
        (true, _) => extra.to_string(),
        (false, true) => labels.to_string(),
        (false, false) => format!("{labels},{extra}"),
    };
    let c = &s["ceiling"];
    gauge(
        out,
        "rend_ceiling_limit_bytes",
        "Node DRAM admission ceiling.",
        "gauge",
        &[(l(""), num(&c["limit_bytes"]))],
    );
    gauge(
        out,
        "rend_ceiling_reserved_bytes",
        "Bytes reserved by admitted job envelopes.",
        "gauge",
        &[(l(""), num(&c["reserved_bytes"]))],
    );
    gauge(
        out,
        "rend_ceiling_reserved_peak_bytes",
        "Peak reserved envelope bytes.",
        "gauge",
        &[(l(""), num(&c["reserved_peak_bytes"]))],
    );
    if !c["kernel"].is_null() {
        gauge(
            out,
            "rend_kernel_charged_bytes",
            "Kernel-charged memory of the node's ceiling (incl. page cache).",
            "gauge",
            &[(l(""), num(&c["kernel"]["current_bytes"]))],
        );
        gauge(
            out,
            "rend_kernel_limit_bytes",
            "Kernel-enforced memory limit.",
            "gauge",
            &[(l(""), num(&c["kernel"]["limit_bytes"]))],
        );
    }
    gauge(
        out,
        "rend_process_rss_bytes",
        "Process resident set.",
        "gauge",
        &[(l(""), num(&s["process"]["rss_bytes"]))],
    );
    gauge(
        out,
        "rend_process_peak_rss_bytes",
        "Process peak resident set.",
        "gauge",
        &[(l(""), num(&s["process"]["peak_rss_bytes"]))],
    );
    gauge(
        out,
        "rend_jobs_active",
        "Decode jobs running.",
        "gauge",
        &[(l(""), num(&s["jobs"]["active"]))],
    );
    gauge(
        out,
        "rend_jobs_queued",
        "Jobs waiting for an envelope.",
        "gauge",
        &[(l(""), num(&s["jobs"]["queued"]))],
    );
    let outcomes: Vec<(String, f64)> = s["totals"]["outcomes"]
        .as_object()
        .map(|m| {
            m.iter()
                .map(|(k, v)| (l(&format!("outcome=\"{}\"", label(k))), num(v)))
                .collect()
        })
        .unwrap_or_default();
    gauge(
        out,
        "rend_requests_total",
        "Requests by outcome.",
        "counter",
        &outcomes,
    );
    gauge(
        out,
        "rend_tokens_total",
        "Tokens processed.",
        "counter",
        &[
            (l("kind=\"prompt\""), num(&s["totals"]["prompt_tokens"])),
            (
                l("kind=\"completion\""),
                num(&s["totals"]["completion_tokens"]),
            ),
        ],
    );
    gauge(
        out,
        "rend_completion_tokens_per_busy_second",
        "Completion tokens per busy second.",
        "gauge",
        &[(l(""), num(&s["throughput"]["completion_tokens_per_busy_s"]))],
    );
    if let Some(cm) = s["proof"]["cm"].as_f64() {
        gauge(
            out,
            "rend_proof_cm",
            "Live CM: model bytes / physical peak (see proof.peak_basis).",
            "gauge",
            &[(l(""), cm)],
        );
    }
    if let Some(wai) = s["proof"]["wai"].as_f64() {
        gauge(
            out,
            "rend_proof_wai",
            "WAI: completion tokens/s x mean active jobs / peak GiB.",
            "gauge",
            &[(l(""), wai)],
        );
    }
}

pub fn node(status: &Value) -> String {
    let mut out = String::new();
    let labels = format!("node=\"{}\"", label(status["node"].as_str().unwrap_or("")));
    node_samples(&mut out, status, &labels);
    out
}

pub fn fleet(status: &Value) -> String {
    let mut out = String::new();
    gauge(
        &mut out,
        "rend_fleet_nodes",
        "Fleet members by health.",
        "gauge",
        &[
            ("state=\"up\"".into(), num(&status["nodes_up"])),
            (
                "state=\"down\"".into(),
                num(&status["nodes_total"]) - num(&status["nodes_up"]),
            ),
        ],
    );
    gauge(
        &mut out,
        "rend_fleet_routed_total",
        "Requests placed on a node.",
        "counter",
        &[(String::new(), num(&status["routed"]))],
    );
    gauge(
        &mut out,
        "rend_fleet_unplaced_total",
        "Requests no node could admit.",
        "counter",
        &[(String::new(), num(&status["unplaced"]))],
    );
    gauge(
        &mut out,
        "rend_fleet_limit_bytes",
        "Sum of node ceilings (healthy nodes).",
        "gauge",
        &[(String::new(), num(&status["totals"]["limit_bytes"]))],
    );
    gauge(
        &mut out,
        "rend_fleet_free_bytes",
        "Sum of free envelope bytes (healthy nodes).",
        "gauge",
        &[(String::new(), num(&status["totals"]["free_bytes"]))],
    );
    for n in status["nodes"].as_array().into_iter().flatten() {
        if n["healthy"].as_bool() == Some(true) {
            let labels = format!("node=\"{}\"", label(n["name"].as_str().unwrap_or("")));
            node_samples(&mut out, &n["status"], &labels);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn node_metrics_are_prometheus_text() {
        let s = json!({"node": "n\"1", "ceiling": {"limit_bytes": 10, "reserved_bytes": 2, "reserved_peak_bytes": 5, "kernel": null},
            "process": {"rss_bytes": 7, "peak_rss_bytes": 9}, "jobs": {"active": 1, "queued": 0},
            "totals": {"outcomes": {"completed": 3}, "prompt_tokens": 4, "completion_tokens": 6},
            "throughput": {"completion_tokens_per_busy_s": 1.5}, "proof": {"cm": null, "wai": null}});
        let text = node(&s);
        assert!(text.contains("rend_ceiling_limit_bytes{node=\"n\\\"1\"} 10"));
        assert!(text.contains("rend_requests_total{node=\"n\\\"1\",outcome=\"completed\"} 3"));
        assert!(!text.contains("rend_proof_cm"));
    }
}
