---
name: claim-repro-score
description: Run the claim-repro scorecard and retire unfalsifiable witness debt worst-first. Use when auditing claim repro.
metadata:
  generated-by: fak project-assets sync
  canonical: ../../../.claude/skills/claim-repro-score/SKILL.md
---

One repeatable RSI pass over claim reproducibility — the truth-maintenance sister to conflation-score (who owns this number?) and appeal-score (prose voice). Runs the claim-repro scorecard (tools/claim_repro_scorecard.py) over CLAIMS.md and BENCHMARK-AUTHORITY.md, reads the claim-repro-debt work-list (un-falsifiable witnesses: missing artifacts, non-existent test patterns, deleted cmd dirs), retires debt worst-first by ADDING the real witness (write the missing artifact, add the missing test, correct the package path), re-measures to PROVE the debt dropped, and commits only the claim-repro lane by explicit path. The claim-falsifiability sister of refresh-readme (freshness) and slop-score (code waste). Use after adding a claim or benchmark, when a witness is deleted or renamed, or on a /loop cadence to keep every claim genuinely falsifiable from a clean clone.
