# fak-agent-ui (Pure-Rust v1)

Zero-dependency pure-Rust UI/UX for the `fak` native agent.

## Design

- **Swarm-default:** Opens directly in Swarm mode (`fak.ultracode.swarm.v1` compatible `swarm-state.json`).
- **Super-agent coordinator:** Never executes leaf work itself; decomposes goals into `scout` (`inherit`), `builder` (`share`), and `verifier` (`inherit`) workers.
- **Opinionated 3-thing rollup:** Surfaces `1. Verdict`, `2. Findings` (max 3), and `3. Next Move` while hiding raw shared-board posts until drilled into (`:board` / `--board` / Web UI toggle).

## Usage

```bash
cargo run --manifest-path rust/fak-agent-ui/Cargo.toml -- --demo
cargo run --manifest-path rust/fak-agent-ui/Cargo.toml -- --goal "Audit cache hit rate"
cargo run --manifest-path rust/fak-agent-ui/Cargo.toml -- --web --addr 127.0.0.1:7788
cargo test --manifest-path rust/fak-agent-ui/Cargo.toml
```

Use `--backend fak` to delegate worker briefs to `fak agent --native --task ... --output-style caveman:medium`.
