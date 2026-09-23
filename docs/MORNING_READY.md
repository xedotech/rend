# Current handoff

Repo is new and local. The workspace has no Rust/Cargo, the package registry was unreachable, and no GPU/Windows build host was available. Static TOML/shell/Python checks and source inspection are possible; no executable validation or performance evidence is claimed. Next operator should install Rust 1.95+, run `cargo fmt --all`, `cargo test --workspace`, fix build diagnostics, then run the smoke and GUI on Linux. After integration QA, use the release checklist. Do not treat a GREEN structural file scan as model-fit proof.
