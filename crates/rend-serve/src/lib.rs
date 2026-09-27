//! Scale-out for Rend: `node` serves decode jobs under one host's hard
//! memory ceiling; `fleet` routes across many nodes (rack or data center).
//! Both expose an OpenAI-compatible chat API, JSON status with live Proof,
//! Prometheus metrics and a web console.

pub mod engine;
pub mod fleet;
pub mod http;
pub mod metrics;
pub mod node;

pub mod console {
    pub const HTML: &str = include_str!("console.html");
    /// Inline script/style only; the console talks to its own origin.
    pub const CSP: &str = "default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; connect-src 'self'; img-src 'self' data:; base-uri 'none'; form-action 'none'; frame-ancestors 'none'";
}
