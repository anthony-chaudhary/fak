# Session Longevity Benchmark (`bare claude` vs `fak guard -- claude`)

Reproducible paired benchmark specification and Go analyzer for [`solo-max × session-longevity`](../../docs/benchmarks/lightgap/README.md#long-session-head-to-head-solo-max--session-longevity) (tracking issue `#14599`).

## What it compares

Both arms execute the **exact same long-horizon coding task** under identical conditions:
- Byte-identical initial prompt (`prompt.txt`, verified by `prompt_sha256`).
- Identical repository commit SHA and clean starting worktree.
- Identical `claude` binary version, model, tool set, and account tier.

| Arm | Command | Context management |
|---|---|---|
| `bare` | `claude -p "$(cat prompt.txt)" --output-format stream-json --verbose` | Claude Code's own native auto-compaction |
| `fak` | `fak guard --compact-history-budget 48000 -- claude -p "$(cat prompt.txt)" --output-format stream-json --verbose` | `fak` prefix-preserving compaction (`--compact-anchor-head=true` by default) + decision journal |

## Quick start

1. Print the paired commands:
   ```bash
   go run ./examples/session-longevity-bench
   ```
2. Run both arms against your chosen long-horizon prompt (`prompt.txt`) on a clean checkout and save the JSONL transcripts as `bare.jsonl` and `fak.jsonl`.
3. Compare turns-to-exhaustion and `cache_read_input_tokens`:
   ```bash
   go run ./examples/session-longevity-bench --compare --bare bare.jsonl --fak fak.jsonl
   go run ./examples/session-longevity-bench --compare --json --bare bare.jsonl --fak fak.jsonl
   ```
4. Cross-check token and cache buckets with `fak`'s built-in trajectory auditor:
   ```bash
   fak trajectory audit
   ```

## Files

- [`spec.json`](spec.json) — machine-readable `fak-lightgap-session-longevity-spec/1` contract (parity invariants, arm commands, required metrics).
- [`main.go`](main.go) — Go CLI runner/analyzer (`--compare`, `--json`) computing `completed_turns` (one per stream-json `message.id`; the final `result` totals line is not a turn), `turns_to_exhaustion`, `cache_read_input_tokens`, `cache_read_ratio`, `unparsed_lines`, and `transcript_sha256`.
- [`main_test.go`](main_test.go) — offline unit tests for transcript parsing and comparison output.

## Honest fence

This directory provides the **benchmark harness and parity contract**. It does not fabricate or ship synthetic `solo-max/session-longevity` numbers; the lightgap cell remains `UNCOVERED` (`NEEDS_KEY`) until real paired `bare` vs `fak` transcripts are recorded and committed.
