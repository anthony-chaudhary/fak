# fak-agent-ui (Pure-Rust v0.2.0)

Zero-dependency pure-Rust UI/UX for the `fak` native agent.

## Capabilities

- **Swarm-always-on & Goal-by-default Super-Agent:** Always runs in Swarm mode (`fak.ultracode.swarm.v1` compatible) with every human interaction framed, pinned, and persisted as a Goal (`goals.json`, `fak.agent.goals.v1`), scaling fan-out adaptively (1 `scout` for Q&A, 2 for audits/checks, 3 for builds).
- **Minimal light-theme Web UI:** Pinned Goal header + single status/report card at top, `Set a goal...` + `Set Goal` below, relaxing indeterminate-to-determinate loader, `Stop` / `Esc` cancel (restoring input), 1-click `Retry` on errors, collapsed `Why?` provenance drill-down, and `More` (`New` reset, goals, agents, messages, RSI status) collapsed by default.
- **OpenAI-compatible router, 14-check eval & witnessed RSI:** `--backend router` (with `reasoning_content` fallback + URL pre-fetch), `--eval` (14 checks across `real_world`, `ui_ux_when`, `hygiene`), and `--rsi [--budget N] [--apply]` (holdout-gated policy self-improvement with `rsi-ledger.json` failure memory).

## Usage

```bash
cargo run --manifest-path rust/fak-agent-ui/Cargo.toml -- --demo
cargo run --manifest-path rust/fak-agent-ui/Cargo.toml -- --web --backend router --addr 127.0.0.1:7788
cargo run --manifest-path rust/fak-agent-ui/Cargo.toml -- --eval --backend local --json
cargo run --manifest-path rust/fak-agent-ui/Cargo.toml -- --rsi --backend local --json
cargo test --manifest-path rust/fak-agent-ui/Cargo.toml
```
