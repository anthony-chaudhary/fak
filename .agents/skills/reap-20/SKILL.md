---
name: reap-20
description: Run fak reap-census --json, enforce shift-left bloat/orphan birth gates, and execute witness-backed R0/R1/R2 codebase reaping. Use when auditing or retiring dead code, duplicate docs, or orphaned packages.
disable-model-invocation: false
user-invocable: true
allowed-tools: Read, Bash, Write, Edit, Grep, Glob
argument-hint: "[--json] [--mission-id ID] [--tier R0|R1|R2]  (no args = census + bounded S0/S1 reap)"
metadata:
  generated-by: fak project-assets sync
  canonical: ../../../.claude/skills/reap-20/SKILL.md
---

# /reap-20 — witness-backed codebase reaping & birth prevention

> Operationalizes [`STANDARD-REAP-WORKFLOW.md`](../../../docs/STANDARD-REAP-WORKFLOW.md)
> and [`CODEBASE-REAPING-DOCTRINE.md`](../../../docs/CODEBASE-REAPING-DOCTRINE.md).
> Sibling of **[slop-score](../slop-score/SKILL.md)** and **[scorecard](../scorecard/SKILL.md)**:
> where `slop-score` retires intra-file clones, dead unexported symbols, and vacuous tests,
> `/reap-20` retires dead packages, duplicate blobs/docs, retired tombstones, and wrapper
> proliferation — while keeping shift-left birth-prevention gates green.

The shape: **run `fak reap-census --json` → classify R0/R1/R2 & run Anti-Trap checklist →
emit wave-ordered `mission_id` tickets → execute in isolated worktrees with 4-part
Value-Preservation Witness → `judge != author` skeptic verification → land on `main`.**

---

## Standardized Cadence

1. **Birth-time pre-commit prevention:** [`gate_bloatprevent.go`](../../../internal/hooks/gate_bloatprevent.go) and [`gate_orphanbirth.go`](../../../internal/hooks/gate_orphanbirth.go) reject new bloat, doc dupes, vacuous tests, standalone `*score*.go` wrappers, stranded `internal/*` packages, un-deleted Python port sources, and retired tombstone paths at commit time.
2. **Weekly `gardenbundle` census:** `reap_census` runs `fak reap-census --json` inside [`gardenbundle`](../../../internal/gardenbundle/gardenbundle.go) and emits `ActReapEmit` ([`tick.go`](../../../internal/gardenbundle/tick.go)) when actionable R0/R1 candidates appear.
3. **Bounded S0/S1 auto-reap:** `/reap-20` retires verified R0 and bounded R1 tranches in isolated worker worktrees.
4. **Quarterly R2 consolidation:** Scheduled R2 waves fold wrapper proliferation into canonical tables (`cmd/fak/score.go` `standardScorecardSpecs`), deduplicate cross-package helpers, and compact fragmented tests.

---

## Step 1 — Run the deterministic census

From the repo root:

```bash
fak reap-census --json
fak reap census --json
```

For targeted anti-trap checks, planning, deletion with rollback/witness, archiving, or sunset registration:

```bash
fak reap check [--json] <target>...
fak reap plan [--json] <target>...
fak reap apply [--dry-run] [--cleanup-architest] [--verify] [--witness-out <path>] [--tombstone --reason "<why>" --summary "<what>" --reusable-value "<val>"] [--json] <target>...
fak reap archive --reason "<why>" [--leave-tombstone] [--json] <target>...
fak reap restore [--overwrite] [--json] <archive-id>
fak reap sunset --target <path> --owner <owner> --until <YYYY-MM-DD> [--stamp] [--json]
fak reap tombstone --target <path> --summary "<what>" --reason "<why>" [--reusable-value "<val>"] [--ref <path>] [--list --query <term>] [--json]
```

Classify every candidate by risk tier:

| Tier | Scope | Execution mode |
|---|---|---|
| **R0** | Exact SHA-256 doc/blob dupes, superseded corpus blobs, tombstone-named files, 0-importer `internal/*` packages (excluding allowlisted CI/boundary suites), orphaned `testdata/`, 0-ref `tools/*.py` & `experiments/` | Bounded S0/S1 auto-reap |
| **R1** | Legacy transport fallbacks, superseded v1 aliases, dead unexported symbols, localized clones | Compatibility audit + targeted tests + `judge != author` |
| **R2** | Cross-package helper extraction, `cmd/fak/*score*.go` wrapper folding, test-file compaction | Quarterly consolidation wave |

---

## Step 2 — Anti-Trap checklist (mandatory before any deletion)

Never mark a target dead until all six traps are cleared:

1. **`//go:build`:** Check OS/arch/CUDA/feature build tags (`windows`, `linux`, `darwin`, `cuda`, `wip_*`) that hide callers on the current host.
2. **`reflect`:** Check struct tags, `reflect.ValueOf` / `MethodByName`, and dynamic registries.
3. **`//go:embed`:** Check `//go:embed` patterns that embed non-Go assets at compile time.
4. **MCP / CLI / Skills:** Check MCP tool schemas, `cmd/fak/verbs_gen.go`, `Makefile`, `.github/workflows/`, and `.claude/skills/` / `.agents/skills/`.
5. **`pkg/*`:** Never reap exported `pkg/*` surfaces without checking `fak-private` and external SDK consumers.
6. **`internal/abi`:** Frozen ABI — never edit or delete without explicit scoped authorization.

---

## Step 3 — Emit wave-ordered tickets (`mission_id`)

Group disjoint file/package lanes under a shared `mission_id` and execute in strict wave order:

- **Wave 1 (R0):** Doc/JSON dupes, tombstones, dead `internal/*` leaves, orphaned `testdata/`, dead `experiments/` & `tools/*.py`.
- **Wave 2 (R1):** Legacy aliases, fallbacks, and dead/duplicated symbols.
- **Wave 3 (R2):** Structural consolidation.
- **Wave 4 (Shift-Left):** Pre-commit birth-prevention gates and `gardenbundle` wiring.

Run each ticket in an isolated worktree (`fak worktree worker prepare`) with pairwise tree-disjoint globs. Update `internal/architest/architest_test.go` tier maps and `.github/*-package-weights.json` atomically when removing `internal/*` packages.

---

## Step 4 — Attach the 4-part Value-Preservation Witness

Every reap commit must record:

1. **Zero-Reference / Reachability Proof:** `fak reap-census --json` + `rg` across `fak` and `fak-private` (or canonical replacement parity).
2. **Build & Vet Proof:** `go build ./cmd/fak/... ./internal/...` and `go vet ./...` exit `0`.
3. **Runtime & Architest Witness:** WSL `go test ./<changed-pkg>/... -count=1`, `go test ./internal/architest -run "TestEveryPackageDeclaresTier|TestNoUpwardImports" -count=1`, and `fak-dev ci-preflight` (plus `python tools/code_slop_scorecard.py --json`).
4. **Link & Doc Integrity Proof:** Zero broken relative links or dangling `INDEX.md` / `README.md` references.
5. **Durable Tombstone Ledger:** Record every reaped package, binary, or non-trivial doc cluster via `fak reap tombstone` (or `fak reap apply --tombstone`) in `docs/reap-tombstones.json` and `docs/REAP-TOMBSTONES.md` with summary, rationale, surviving refs, reusable value / resurrection trigger, and restore command (`REAP_TOMBSTONE` / `GATE_REAP_TOMBSTONE`).

---

## Step 5 — Skeptic verification (`judge != author`) & shift-left check

- Require an independent verifier (`judge != author`) to audit the 4-part Value-Preservation Witness, Anti-Trap checklist, and `dos commit-audit HEAD` (`[diff-witnessed]`) before landing.
- Verify new code obeys the shift-left birth-prevention gates in [`gate_bloatprevent.go`](../../../internal/hooks/gate_bloatprevent.go) and [`gate_orphanbirth.go`](../../../internal/hooks/gate_orphanbirth.go) (`<= 512 KiB` blobs, no doc dupes, real test assertions, no standalone `*score*.go` wrappers, no stranded `internal/*` packages without a `<= 30d` wiring ticket, port-and-delete atomicity, and no tombstone paths).
