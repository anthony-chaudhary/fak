---
title: "Epistemic integrity standard — five layers from instructions to deterministic gates"
description: "fak's public standard for epistemic integrity across instructions, front-door prose and claims, ML/inference benchmarking (H1–H4), recursive self-improvement (RSI) scorecards, and deterministic gate enforcement."
---

# Epistemic integrity standard

> **Core rule:** A result, doc, or scorecard is honest only when what is stated matches the live code, the real operating defaults, the actual witness executed after the last edit, and the scope/failure bounds under which it holds.

This standard codifies the five layers that keep `fak` accurate for human operators, evaluators, and coding agents. It complements the [net-true-value standard](net-true-value.md), the [simulated results discipline](simulated-results-discipline.md), and the [observer-effect standard](observer-effect.md).

---

## Layer 1 — Instructions, skills & meta-config

1. **Single canonical authority:** [`AGENTS.md`](../../AGENTS.md) is canonical across harnesses; per-harness stubs (`CLAUDE.md`, `GEMINI.md`, `AGENT.md`, `.github/copilot-instructions.md`) and [`llms.txt`](../../llms.txt) defer to it without contradictory routing or defaults.
2. **Skill & mirror parity:** `.claude/skills/` and `.agents/skills/` mirrors must resolve every relative link and reference live Go verbs or existing scripts—never deleted helpers or cross-repo paths presented as local.
3. **Zero deceptive or hidden text:** Instruction files, skills, policies, and front-door docs must not contain hidden bidi overrides (`U+202A–U+202E`, `U+2066–U+2069`), Unicode tag characters (`U+E0000–U+E007F`), or invisible zero-width characters (`U+200B`, `U+2060`, non-leading `U+FEFF`), outside explicit `docs/i18n/` linguistic fixtures and adversarial tests.
4. **Explicit exception discipline:** Any workflow or preset that retains an older model/target for compatibility or historical comparison must declare that exception explicitly rather than presenting it as the active default.

---

## Layer 2 — Front-door prose, claims & anti-omission

1. **Code-truth synchronization:** Version pins (`VERSION`), dependency counts (`go.mod`), default security posture (`default_open` + FROZEN structural floor vs opt-in `fail_closed` / `--profile strict`), compaction/context defaults (`resolveGuardCompactBudget`, `internal/gateway/context_plane.go`), and curriculum/feature counts must match live source rather than historical memory.
2. **No lies of omission:** Statements that are true only under an opt-in flag, manifest, or narrow hardware profile must name that gate inline:
   - `[SHIPPED]` lines in [`CLAIMS.md`](../../CLAIMS.md) and [`docs/claims/`](../claims/) must carry explicit `[exposure: default-on]` or `[exposure: gated — <reason>]` tags whenever prose mentions gating (`internal/claimcheck`).
   - Benchmark summaries must surface known envelope cliffs, timeout/OOM conditions, and opt-in status (e.g., speculative decode off by default, `f16` vs `fp8` context limits) alongside headline numbers.
3. **Zero phantom witnesses:** Every cited `Test*` function and committed artifact path must exist on disk and actually test the stated claim. Gitignored local runtime ledgers (such as `docs/nightrun/cache-value.jsonl` on a fresh checkout) must be labeled as local runtime state, not checked-in witnesses.
4. **Historical archival banners:** Frozen snapshots (such as [`STATUS.md`](../../STATUS.md)) must carry a top banner routing readers to current authoritative files.

---

## Layer 3 — ML, inference performance & benchmarks (H1–H4 + phase/quality parity)

Performance claims and tuning loops must guard against the four canonical measurement hazards and phase conflation:

1. **H1 — Timing & first-token integrity:** Use synchronized host/device timing. Never stop the TTFT clock on malformed SSE JSON, empty/whitespace deltas, or reasoning-only tokens when measuring visible content TTFT.
2. **H2 — Quality parity alongside speed:** Pair every throughput or latency optimization with a non-trivial quality/accuracy gate (exact greedy match, KL divergence bound, or reference-relative error cap). Lower precision or skipped work without a passing quality gate is never a win.
3. **H3 — Envelope, phase, 3-anchor grounding & baseline honesty:**
   - Separate **prefill** microbenchmarks (especially `max_tokens=1` runs that leave visible TTFT unmeasured) from **end-to-end serving throughput** (`aggregate E2E output tok/s`).
   - Compare against a tuned baseline under a matched hardware, quantization, context, and concurrency envelope; report medians rather than cherry-picking best-of-N min/max.
   - Never fall back silently to CPU or external engines on native performance claims, and label analytical/projected runs explicitly as `[MODELED]` or `[SIMULATED]`.
   - **3-Anchor Physics/Nominal Rule:** Every native performance report, benchmark authority row, or `[HW-WITNESSED]` `RESULTS.md` must state all three anchors together:
     1. **Observed rate:** Measured `decode_tok_s` and `prefill_tok_s` (with context length, concurrency, and precision).
     2. **100% hardware physics ceiling & `% of physics`:** `physics_ceiling_tok_s` and `roofline_attainment_pct` (labeled `[MODELED]` or `[HW-WITNESSED]`, or `N/A (<reason>)` when non-applicable).
     3. **Nominal operating envelope reference & `% of nominal`:** `nominal_ref_tok_s` and `nominal_attainment_pct` against the matched hardware/model nominal target or tuned OSS reference (or `N/A (<reason>)`), together with an explicit `perf_regime` classification:
        | `perf_regime` | Threshold | Meaning |
        |---|---|---|
        | `EARLY_BRINGUP` | `< 10%` physics OR `< 20%` nominal | Early bring-up only; never frame `Nx` gains as wins. |
        | `SUB_NOMINAL` | `< 35%` physics OR `< 50%` nominal | Below useful operating envelope; prioritize bottleneck closure. |
        | `APPROACHING_NOMINAL` | `< 80%` nominal | Closing the gap toward the matched nominal reference. |
        | `NOMINAL` | `>= 80%` nominal and `< 70%` physics | Healthy operating envelope. |
        | `NEAR_ROOFLINE` | `>= 70%` physics and `>= 80%` nominal | Silicon-bound; diminishing returns from software tuning. |
        | `EXCEEDS_PHYSICS_CEILING` | `> 105%` physics | Measurement, caching, or model-assumption error — audit before claiming. |
   - **Anti-Low-Base-Multiplier Rule:** A large relative multiplier (`Nx`, e.g., `10×` or `41x`) from a cold or broken bring-up baseline is not a win on its own. Never lead with a relative speedup multiplier unless the 3 anchors (physics ceiling, nominal reference) and `perf_regime` are stated alongside it. Deterministically enforced by `fak score epistemic` (`internal/epistemicscore`) and classified by `nativeperf.ClassifyPerfRegime` (`internal/nativeperf/roofline_policy.go`).
4. **H4 — Fresh-input & anti-caching integrity:** Kernel tuners and serving benchmarks must vary inputs (randomized tensors, pointer/output-buffer integrity checks, or per-request nonces) so response caching or pointer memoization cannot pass as compute throughput.

---

## Layer 4 — RSI & scorecards (anti-Goodhart & anti-`0/0`-green)

Automated improvement loops and deterministic scorecards must never manufacture green scores from missing data or self-attestation:

1. **Fail closed on `0/0`:** A scorecard KPI or test check that inspects zero surfaces, zero denominator items, or zero folds must fail closed (`ZERO_SURFACE_EXAMINED` / `CLAIM_TEST_UNRUN` / `0`) rather than defaulting `len(defects) == 0` to `100%` / Grade A.
2. **No self-grading or fabricated replay deltas:** Recursive improvement loops (`guardrsi`, `dojocal`, `perfrsiscore`) must evaluate an independently captured post-edit artifact/journal and reject bare caller booleans (`{"ok":true}`) or unbacked metric literals without validated source sections.
3. **Dynamic surface discovery:** Scorecards must discover split source files (e.g., `metrics*.go`, `guard*.go`, `serve*.go`) rather than hardcoding stale single-file lists that silently shrink to zero coverage after refactoring.
4. **Uncapped debt & honest skips:** Never cap violation lists in a way that hides remaining hard debt, and never let unconditional skips or build/vet checks masquerade as passing tests (`CLAIM_TEST_UNRUN` is surfaced, never folded as green).

---

## Layer 5 — Deterministic gate enforcement

Prose rules only hold when backed by deterministic checks that fail closed on I/O, parse, or missing-surface errors:

| Layer | Enforcing mechanism |
|---|---|
| 1 & 2 (Instructions, front-door prose, claims) | `fak score epistemic` (`internal/epistemicscore`), `go test ./internal/claimcheck/...`, `tools/readme_freshness_audit.py` |
| 2 & 4 (Provenance & default-on realization) | `fak score conflation` (`internal/conflationscore`), `fak score default-value` (`internal/defaultvaluescore`), `fak score agent-readiness` (`internal/agentreadinessscore`) |
| 3 (Inference perf, quality, 3-anchor grounding & anti-H4) | `fak score epistemic` (`internal/epistemicscore`), `internal/computetune`, `internal/nativeperf`, `internal/webbench`, `BENCHMARK-AUTHORITY.md` |
| 4 (RSI & test-witness integrity) | `internal/guardrsi`, `internal/perfrsiscore`, `internal/dojocal`, `internal/antipattern`, `internal/verifierexposure` |

Run `fak score epistemic --json` and `go test ./internal/claimcheck/...` to check Layers 1–5 against the repository.
