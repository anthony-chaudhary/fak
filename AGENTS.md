# AGENTS.md: orientation for coding agents

> Automated-contributor instructions. Humans: [`README.md`](README.md), [`CONTRIBUTING.md`](CONTRIBUTING.md); reference tables & walkthroughs: [`docs/agent-reference.md`](docs/agent-reference.md); doc map: [`llms.txt`](llms.txt); OS/GPU doctrine: [`docs/multi-platform-doctrine.md`](docs/multi-platform-doctrine.md).

## What this project is & priorities

**fak** is an *agent kernel* (single Go binary): first a **performance gate** and, on the same checkpoint, a **security gate** using `default_open` (`fail_closed` is an explicit operator lever; [`POLICY.md`](POLICY.md)).

Default broad requests to **FAK work in `fak`**; touch sibling repos only when named or required by `pkg/*` or companion contracts (`fak-dev gate|provenance|audit-leak|ticket`). Core engine (`cmd/fak/serve.go`, `internal/engine`, `internal/ctxmmu`, `internal/compute/`, `internal/model/`, `pkg/abi`, `pkg/fakclient`, `pkg/scorecard`) stays in public `fak`; commercial/factory tooling stays in `fak-private`.

Prioritize work in four tiers:
1. **fak all in one** (`fak up`) · 2. **fak serving only** (`fak serve`) · 3. **fak harness only** (`fak guard`) · 4. **other** ([routing policy](docs/notes/AGENT-DELEGATION-AND-ROUTING-2026-11-11.md)).

## Build, test, and compute boundary

Go 1.26+ (`GOTOOLCHAIN=auto`; install: `go install github.com/anthony-chaudhary/fak/cmd/fak@latest`). Layout: `cmd/fak/`, `internal/` (`adjudicator`, `policy`, `vdso`, `engine`, `gateway`, `ctxmmu`, `model`), `examples/`, `docs/`. On this Windows host, run `./test.ps1` under WSL and follow [`AVOID-TESTING-ON-THIS-MACHINE`](docs/notes/AVOID-TESTING-ON-THIS-MACHINE-2026-06-25.md).

Use isolated verbs on the peer-dirty checkout: `fak-dev ci-preflight` (trunk builds + gofmt), `fak validate --mine <path>... [--smoke]`, `fak-dev buildcheck [--vet] [--mine <file>]` (`--isolate=false` for literal tree), `fak hooks pre-push`.

The workstation is the control point, not the compute boundary: dispatch GPU/accelerator/heavy-CPU work to a sanctioned fleet node ([`docs/fleet-compute-nodes.md`](docs/fleet-compute-nodes.md)) or hand the operator the commands (`fak hwgate-lint`, `fak guard --hardware-gate enforce`).

## Delegation & scoping

**Delegate real work; keep the coordinator context clean.** Use guarded headless agents or an equivalent isolated worker for every substantive unit. Depth-0 decomposes into tree-disjoint lanes, arbitrates leases (`dos arbitrate`), retains compact evidence, and independently witness worker results. Depth-1 leaf workers stay within 1–3 files and package-scoped tests. Reserve `gpt-6-astra` for formal-math leaves.

Scope smaller models to atomic S0/S1 leaves (1–3 files, one witness). On hard subsystems (concurrency lock invariants, `internal/abi`, SIMD/CUDA, security gates), emit structured `ABSTAIN` with the boundary while landing safe sub-components. Tag cost-shaped tests: `// fak-test:runtime <class> est=<duration> [lane=<lane>]`.

## Native inference & Qwen3.8 default

Read [`docs/local-agent-milestone.md`](docs/local-agent-milestone.md) before native perf/caching/UX work. Keep native inference **fak-native**: `llama.cpp` only when explicitly selected (benchmarks/parity/interop/borrowing); omit silent fallbacks ([`docs/native-inference-goal.md`](docs/native-inference-goal.md)).

Prefer **Qwen3.8** for new native-perf work; **Qwen3.6** requires an explicit exception (preserve historical Qwen3.6 artifacts as Qwen3.6 evidence). For tuning: tag candidates by source/config/workload, prefer 1-variable comparisons, and get independent validity/budget review before expensive runs.

## Tracking, proof & spine-first workflow

Use a GitHub issue as the durable tracker for every substantive unit of work whenever
reasonably possible. Before editing code or docs, changing configuration, or launching an
implementation worker, search open and closed issues for duplicates and claim the matching
issue or create one. Scoping, reproduction, and read-only triage may precede the issue. Skip advance ticketing only when it would be unreasonable, and create or reconcile the issue as soon as the constraint clears. Do not use plans, TODOs, commit messages, or chat as substitutes. Qualify cross-repo issues: bare `#<num>` = `fak`; private = `fak-private#<num>`. Normalize deps: `Start blocked by: #N`, `Coordinates with: #N`, `Promotion requires: #N`.

Match proof to failure class ([`docs/agent-reference.md`](docs/agent-reference.md#proof-by-default-matrix)); keep proof artifacts <5 MiB (`TestRootModuleZipBudget`). For new work, check P1-P4 ([`docs/problems-we-solve.md`](docs/problems-we-solve.md)), state **For / Problem / Today / Better because / Witness**, ship the smallest spine first, and fan out via `fak-dev issue fanout --title T --leaf L --spine <sha|cmd|doc> --json`. Reap scratch with `fak tree-doctor`.

There is no blocked state: name the next action (spawn/queue/route around/wait/hand off; `fak headless-lint --next-action`). File real leftovers as open issues at run end.
Ordinary operator replies use at most three lines. Link requested artifacts, transcripts, or correctness-critical detail. Cite `module@rev` (`fak version modules`).

## Hard rules & kernel recovery

1. **Trunk & worktrees**: Stay on `main` (`OFF_TRUNK`). Use `fak worktree worker prepare|land|reap|list` ([`docs/managed-worker-worktrees.md`](docs/managed-worker-worktrees.md)); reap stale trees with `tools/worktree_doctor.py`.
2. **Sync, commit & push unprompted**: `fak sync check|apply|reconcile` (check `.git/MERGE_HEAD`; with `fak-private`, `go work sync`, `fak-dev audit-leak --staged`). Commit 1 issue/commit via `fak commit --path <p> -m "<subject> (fak <leaf>)"` or `fak sweep --apply` (DCO `-s`, Conventional Commits). Avoid `git add -A`/force-push. Push via `fak sync push` or `fak commit --push`.
3. **Shared-tree buildability**: Fence incomplete `.go` WIP with `//go:build wip_<feature>`; update CI/schema consumers atomically; verify with `fak-dev ci-preflight`.
4. **Native Go tooling only**: Extend via `fak new-leaf` and native Go; avoid `.py`/`.ps1`/`.sh`/`.bat`/`.cmd` scripts and `python -c` (`FILE_ADMISSION`).
5. **Claims, ABI & boundaries**: Tag `CLAIMS.md` rows (`[SHIPPED]`, etc.), keep `internal/abi` frozen unless scoped, respect `OUT_OF_TREE_WRITE` ([`docs/repo-guard.md`](docs/repo-guard.md)), keep private hosts/creds in `fak-private`, avoid broad `find` on `/`/`~`/`/mnt`/`/proc`, and check active sessions before restarting an inference server.

**Kernel refusal recovery**: Run `dos man wedge <TOKEN> --explain` and `fak recover <TOKEN>` (`--execute` to apply; `--list` for all). Details & transient locks (`MERGE_IN_PROGRESS`, `COLLISION_RISK`, `LOCK_BUSY`, `FILE_ADMISSION`, `POLICY_BLOCK`, `SELF_MODIFY`): [`docs/agent-reference.md`](docs/agent-reference.md#kernel-refusal-recovery-details).

## Releasing & epistemic integrity

Use `/release` (rollback: [`docs/ROLLBACK.md`](docs/ROLLBACK.md)); keep plans accurate (`fak-dev plan-audit`) in the same commit. Enforce 5-layer [epistemic integrity](docs/standards/epistemic-integrity.md) (`fak score epistemic`): require quality-parity + anti-caching checks beside ML speedups, and surface opt-in/modeled/caveat bounds inline. License: [Apache-2.0](LICENSE).
