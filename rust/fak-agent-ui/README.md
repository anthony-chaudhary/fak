# fak-agent-ui (Pure-Rust v0.2.0)

Zero-dependency pure-Rust UI/UX for the `fak` native agent.

## Capabilities

- **Swarm-default Super-Agent:** Opens in Swarm mode (`fak.ultracode.swarm.v1` compatible) and scales fan-out adaptively (1 `scout` for Q&A, 2 for audits/checks, 3 for builds).
- **Minimal light-theme Web UI:** Single status/report card at top, `Ask anything...` + `Send` below, relaxing indeterminate-to-determinate loader, `Stop` / `Esc` cancel, and `More` (`New` reset, agents, messages) collapsed by default.
- **OpenAI-compatible router & eval:** `--backend router` (with `reasoning_content` fallback + URL pre-fetch) and `--eval` UX contract suite.

## Usage

```bash
cargo run --manifest-path rust/fak-agent-ui/Cargo.toml -- --demo
cargo run --manifest-path rust/fak-agent-ui/Cargo.toml -- --web --backend router --addr 127.0.0.1:7788
cargo run --manifest-path rust/fak-agent-ui/Cargo.toml -- --eval
cargo test --manifest-path rust/fak-agent-ui/Cargo.toml
```
