# Wiring audit — internal/quantmatrix (ABSENT-with-reason)

**Verdict:** No production call path invokes this package; the debt-lanes lane is capped at maturity 5.0 on `disconnected_wiring`.

## Method

The debt-lanes reader marks a lane `integrated` when it sits on the running binary's transitive import graph (text-scan of `cmd/**` plus BFS closure over the internal→internal edge map, `internal/debtlane/scan.go`). The re-runnable guard `TestWiringAuditAbsentWithReason` (`wiring_audit_test.go`) pins the stronger, topology-independent fact: zero non-test `.go` importers across `cmd/`, `internal/`, `pkg/`, `platform/`.

## Finding (2026-11-02, re-verified 2026-11-03)

Zero Go importers (test or non-test) of `github.com/anthony-chaudhary/fak/internal/quantmatrix`. The only references to the path outside the package are the `dos.toml` lane-tree entry (`quantmatrix = ["internal/quantmatrix/**"]`), the `internal/maturity/runtime-proofs.json` `fak version modules` dogfood row, and prose/witness mentions in `docs/quantization-support.md` — none is a Go import. Hence `integrated=false` / `disconnected_wiring`.

## Disposition

ABSENT-with-reason, not forced. This ticket's hard boundary forbids editing sibling packages, so the one-line production connection it would require is not landed here.

## Next checkable step

Land a genuine `quantmatrix.Adjudicate` call in the GGUF artifact-admission path — `internal/ggufload.ClassifyArtifactQuant` / `ClassifyTensorQuant` (`internal/ggufload/artifact_quant.go`), reachable from the serve/model-load commands — via a follow-up without the sibling restriction; then remove this note and the guard.

## Metric impact

Maturity stays 5.0 and total_debt stays 6.48 under the `integrated=false` clamp; this landing adds the forward-looking guard, not a metric bump.
