# Windows GGUF

The Windows package script builds `Rend.exe` for GUI and renames the CLI build to `rend-cli.exe`. Separate Cargo target directories avoid a case-fold collision *during compilation* on Windows as well as in the final zip. It refuses a package containing a sibling `rend.exe`. `sidecar/` is intentionally empty until a trusted llama-cli build is fetched and verified. Users can point `REND_LLAMA_CLI` to a local engine. The package has not been built on Windows; clean-host execution and engine provenance remain release gates.
