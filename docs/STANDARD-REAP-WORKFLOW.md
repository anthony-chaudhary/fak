# Standard Reap Workflow

> Canonical operational workflow for preventing, measuring, and retiring codebase bloat in `fak` and `fak-private`. Companion to [`CODEBASE-REAPING-DOCTRINE.md`](CODEBASE-REAPING-DOCTRINE.md) and [`/reap-20`](../.claude/skills/reap-20/SKILL.md).

---

## 1. Standardized Cadence

| Cadence | Mechanism | Scope | Outcome |
|---|---|---|---|
| **Birth-time (pre-commit)** | [`gate_bloatprevent.go`](../internal/hooks/gate_bloatprevent.go) & [`gate_orphanbirth.go`](../internal/hooks/gate_orphanbirth.go) | Staged diffs | Blocks blobs `> 512 KiB`, doc SHA-256 dupes, vacuous tests, standalone `*score*.go` wrappers, stranded `internal/*` packages, un-deleted Python port sources, and tombstone paths |
| **Weekly** | [`gardenbundle`](../internal/gardenbundle/gardenbundle.go) `reap_census` ([`tick.go`](../internal/gardenbundle/tick.go) `ActReapEmit`) | Full repo census | Runs `fak reap-census --json` as an advisory fold and emits `reap_emit` when actionable R0/R1 candidates cross threshold |
| **Bounded S0/S1 Auto-Reap** | [`/reap-20`](../.claude/skills/reap-20/SKILL.md) | R0 & bounded R1 | Emits wave-ordered, tree-disjoint tickets (`mission_id`) in isolated worktrees with 4-part Value-Preservation Witness and `judge != author` verification |
| **Quarterly** | Scheduled R2 consolidation wave | R2 structural debt | Folds wrapper proliferations into canonical tables (e.g. `cmd/fak/score.go` `standardScorecardSpecs`), deduplicates cross-package helpers, and compacts fragmented tests |

---

## 2. Census & Risk Tiers

Run the deterministic census from the repo root:

```bash
fak reap-census --json
fak reap census --json
```

Other `fak reap` lifecycle subcommands (all support `--json`):
- `fak reap check <target>...` — run the 6-check Anti-Trap oracle on explicit paths
- `fak reap plan <target>...` — preview deletion plan, SHA-256 hashes, and companion sites
- `fak reap apply [--dry-run] [--cleanup-architest] [--verify] [--witness-out <path>] [--tombstone --reason "<why>" --summary "<what>" --reusable-value "<val>" --ref <path>] <target>...` — delete verified targets with snapshot rollback, 4-part witness, and optional durable tombstone entry
- `fak reap archive --reason "<why>" [--leave-tombstone] <target>...` — move targets into `.archive` with `MANIFEST.json` (`--list` to inspect; `--leave-tombstone` also records a ledger entry)
- `fak reap restore [--overwrite] <archive-id>` — restore an archived bundle with SHA-256 verification
- `fak reap sunset --target <path> --owner <owner> --until <YYYY-MM-DD> [--stamp]` — register or list (`--list`) sunsetting targets
- `fak reap tombstone --target <path> --summary "<what>" --reason "<why>" [--replacement <repl>] [--reusable-value "<val>"] [--ref <path>]` — record or search (`--list --query <term>`) durable tombstones in `docs/reap-tombstones.json` and `docs/REAP-TOMBSTONES.md`

Classify every candidate into one of three risk tiers before emitting tickets:

- **R0 — Zero-Blast / Safe Auto-Reap:** Exact SHA-256 duplicate files in `docs/`, superseded corpus blobs, retired tombstone-named artifacts, zero-in-degree `internal/*` packages with zero importers across `fak` and `fak-private` (excluding allowlisted CI/boundary suites), orphaned `testdata/` directories, and zero-reference `tools/*.py` or `experiments/` subdirectories. Eligible for bounded S0/S1 auto-reap.
- **R1 — Low/Medium Blast / Behavioral Equivalence:** Legacy transport fallbacks, superseded v1 CLI/API aliases, dead unexported symbols, vacuous tests, or localized copy-paste clones. Requires compatibility check, targeted regression tests, and `judge != author` skeptic verification.
- **R2 — Structural Consolidation (Quarterly):** Cross-file consolidation (folding `cmd/fak/*score*.go` wrappers into `standardScorecardSpecs`), extracting shared multi-package helpers, or compacting fragmented `*_test.go` files into table-driven contracts.

---

## 3. Anti-Trap Checklist

Before marking **any** file, symbol, or package as dead, verify all six traps:

1. **`//go:build` tags:** Check platform, architecture, CUDA, or feature build tags (`windows`, `linux`, `darwin`, `cuda`, `wip_*`) that hide callers on the current host OS.
2. **`reflect` & dynamic dispatch:** Check struct tags, `reflect.ValueOf` / `MethodByName`, and registry maps where symbols are invoked without a static call edge.
3. **`//go:embed` directives:** Check `//go:embed` patterns in Go sources; non-Go assets (`.json`, `.md`, `.tmpl`, `.sql`) may be embedded at compile time despite zero `.go` import edges.
4. **MCP / CLI / Skills surfaces:** Check MCP tool definitions, `cmd/fak/verbs_gen.go`, `Makefile`, `.github/workflows/`, and `.claude/skills/` / `.agents/skills/` before deleting CLI verbs or `tools/*.py` scripts.
5. **`pkg/*` public contracts:** Never reap exported symbols in `pkg/*` without checking `fak-private` and external SDK consumers.
6. **`internal/abi` frozen boundary:** Never edit, consolidate, or delete `internal/abi` without explicit scoped authorization.

---

## 4. 4-Part Value-Preservation Witness

Every reap or consolidation PR/commit must attach all four witness parts:

1. **Zero-Reference / Reachability Proof:** Output from `fak reap-census --json`, `rg` across both `fak` and `fak-private`, or parity proof against the canonical replacement.
2. **Build & Vet Proof:** `go build ./cmd/fak/... ./internal/...` and `go vet ./...` exit `0`.
3. **Runtime & Architest Witness:** Package-scoped `go test` under WSL (`go test ./<pkg>/... -count=1`), `go test ./internal/architest -run "TestEveryPackageDeclaresTier|TestNoUpwardImports" -count=1`, and `fak-dev ci-preflight` pass (plus `python tools/code_slop_scorecard.py --json` confirming non-increasing slop-debt).
4. **Link & Doc Integrity Proof:** No broken relative links, no dangling `INDEX.md` / `README.md` references, and atomic cleanup of `.github/*-package-weights.json` and `internal/architest/architest_test.go` tier-map entries when removing packages.
5. **Durable Tombstone Ledger:** Every reaped package, binary, or non-trivial doc cluster must record a tombstone entry in `docs/reap-tombstones.json` and `docs/REAP-TOMBSTONES.md` (`fak reap tombstone` or `fak reap apply --tombstone`) capturing what it did (`summary`), why it was reaped (`reason`), canonical replacement or surviving references (`replacement`, `references`), reusable value or resurrection trigger (`reusable_value`), and exact `git checkout <parent> -- <target>` restore command.

---

## 5. Wave-Ordered Ticket Emission & Skeptic Verification

1. **Group by `mission_id`:** Assign a shared `mission_id` (e.g. `20261203-reap20-<nn>-<lane>`) and partition candidates into pairwise tree-disjoint globs so parallel workers never touch the same files.
2. **Enforce wave order:**
   - **Wave 1:** R0 docs/JSON duplicates, tombstones, dead `internal/*` packages, orphaned `testdata/`, and dead `experiments/` / `tools/*.py`.
   - **Wave 2:** R1 legacy aliases, transport fallbacks, and dead/duplicated symbols.
   - **Wave 3:** R2 structural consolidation.
   - **Wave 4:** Shift-left birth-prevention gates and `gardenbundle` cadence wiring.
3. **Isolate & verify (`judge != author`):** Execute each ticket in an isolated worker worktree (`fak worktree worker prepare`). An independent skeptic/verifier (`judge != author`) must audit the 4-part Value-Preservation Witness, Anti-Trap checklist, and `dos commit-audit HEAD` (`[diff-witnessed]`) before landing on `main`.

---

## 6. Shift-Left Birth-Prevention Checklist

Prevent re-accumulation at commit time using the pre-commit gates defined in [`CODEBASE-REAPING-DOCTRINE.md`](CODEBASE-REAPING-DOCTRINE.md):

- [ ] **Blob & Dupe Check ([`gate_bloatprevent.go`](../internal/hooks/gate_bloatprevent.go)):** No newly added `> 512 KiB` `.json`/`.jsonl`/`.mp4`/`.m4a`/`.gz` blobs under `docs/` or `experiments/` (unless explicitly allowlisted), and no exact SHA-256 duplicates of existing `docs/` files.
- [ ] **Test & Wrapper Check ([`gate_bloatprevent.go`](../internal/hooks/gate_bloatprevent.go)):** Every new `*_test.go` contains real assertion primitives (`t.Error`, `t.Fatal`, `t.Fail`, `assert.`, `require.`, `cmp.Diff`, `reflect.DeepEqual`); no new standalone `cmd/fak/*score*.go` wrappers (register in `cmd/fak/score.go` `standardScorecardSpecs`).
- [ ] **No Stranded Packages ([`gate_orphanbirth.go`](../internal/hooks/gate_orphanbirth.go)):** Any brand-new `internal/<pkg>/` has at least one non-test importer in `cmd/` or `internal/` in the same diff, or a `// fak:wiring-ticket <id> expires=<YYYY-MM-DD>` header with `<= 30d` TTL.
- [ ] **Port-and-Delete & Tombstones ([`gate_orphanbirth.go`](../internal/hooks/gate_orphanbirth.go)):** Any Go file declaring `Go port of tools/<name>.py` deletes `tools/<name>.py` in the same diff (or carries an explicit sunset entry); no new paths match retired tombstones (`strix[1-3]`, `owned-rtx5090-raider`, `boostrun`, `qwen2.?5`).
- [ ] **Reaped Package Tombstones ([`gate_reaptombstone.go`](../internal/hooks/gate_reaptombstone.go)):** Every reaped `cmd/`, `internal/`, `pkg/`, or `platform/` Go package records a durable tombstone entry (`summary` + `reason`) in `docs/reap-tombstones.json` and `docs/REAP-TOMBSTONES.md`.
