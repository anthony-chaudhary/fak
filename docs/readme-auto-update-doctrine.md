---
title: "README automatic update doctrine: tiered, witness-gated front-door freshness"
description: "Canonical automatic-update doctrine for fak's public front door (README.md) and discovery feeds (llms.txt, llms-full.txt, llms-terms.txt, benchmarks index): continuous read-only auditing, mechanical vs structured staged updates (fak readme), size-law retirement, and human-owned positioning."
---

# README automatic update doctrine: tiered, witness-gated front-door freshness

Audience: maintainers, contributors, release engineers, and automated agents
updating `fak`'s public front door.

Authority: this is the canonical automatic-update doctrine for the public `fak`
front door and discovery feeds. It complements
[the multi-platform doctrine](multi-platform-doctrine.md) (OS and GPU scope),
[`BENCHMARK-AUTHORITY.md`](../BENCHMARK-AUTHORITY.md) (measured claims), and the
[`/refresh-readme` runbook](../.claude/skills/refresh-readme/SKILL.md) (step-by-step pass).

> **TL;DR:** Detect drift automatically and continuously, but mutate the public
> front door (`README.md`) by **tier**: deterministic mechanical refreshes run
> automatically, substantive claims stage through `fak readme`
> (`internal/readmenext`) with non-forgeable witness provenance, and product
> positioning stays human-owned.

## The six invariants, in plain language

<!-- readme-auto-update-doctrine:detect-mutate-tiers -->
**Detect automatically, mutate by tier:** Read-only auditors run continuously on CI and cadence (`tools/readme_freshness_audit.py --json`, `tools/docs_scorecard.py`, `fak score seo`, `fak-dev readme-visual-audit`), while writes follow a strict three-tier ladder from mechanical refresh to human-owned editorial judgment.

<!-- readme-auto-update-doctrine:mechanical-tier -->
**Tier 1 — Mechanical auto-updates (deterministic, zero-editorial):** Version-pin bumps matching `VERSION`, `readme-verified` freshness stamps after a green audit, generated discovery feeds (`tools/gen_llms_full.py`, `tools/gen_structured_data.py`, `fak marketing aeo`), and beaten-record hero sweep sync via `fak readme record` may be applied automatically when their inputs change.

<!-- readme-auto-update-doctrine:staged-tier -->
**Tier 2 — Structured staged updates (`fak readme` / `internal/readmenext`):** Substantive front-page updates (hardware rows, hero headlines, capability highlights) stage as `fak-readme-candidate/1` fragments via `fak readme init-fragment` -> `lint-staged` -> `preview-next` -> `publish`, requiring non-forgeable `Witness` provenance (`BENCHMARK-AUTHORITY.md`, a receipt path, or `docs/benchmarks/hardware-latest.json`), a `RetireTarget`, and a `LawsChecklist`.

<!-- readme-auto-update-doctrine:human-owned-tier -->
**Tier 3 — Human-owned editorial & positioning:** Product identity, category framing, the single lead thesis (`docs/adoption/pitch-ladder.md` rung 1), and `FRONT_PAGE_SECTION_BUDGET` increases are never silently rewritten by background automation.

<!-- readme-auto-update-doctrine:retire-before-add -->
**Retire before you add (Size Law):** Detail flows OUT to topic docs or `docs/README-legacy.md`; automation must never grow `README.md` past its line or section budget or restate the lead.

<!-- readme-auto-update-doctrine:one-source-honest-scope -->
**One source of truth & honest platform scope:** Every front-page number traces to `BENCHMARK-AUTHORITY.md` and `docs/benchmarks/hardware-latest.json`, leads with SOTA-vs-us rather than naive baselines, and scopes every claim to its witnessed OS, GPU, and model cell.

## Update tiers & surface matrix

| Surface | Update tier | Owning tool / mechanism | Freshness & gate |
|---|---|---|---|
| [`README.md`](../README.md) (pins & `readme-verified` stamp) | Tier 1 (Mechanical) | `/refresh-readme` + `tools/readme_freshness_audit.py` | `python tools/readme_freshness_audit.py --json` exit `0` |
| [`README.md`](../README.md) (hero sweep & beaten records) | Tier 1 (Mechanical) | `fak readme record` + [`tools/hero_sweep.data.json`](../tools/hero_sweep.data.json) | `hero_sweep_sync` check |
| [`README.md`](../README.md) (hardware rows, headlines, sections) | Tier 2 (Staged) | `fak readme init-fragment` / `lint-staged` / `preview-next` / `publish` | `fak-readme-candidate/1` schema + `Witness` + `RetireTarget` |
| [`README.md`](../README.md) (category, lead pitch, section budget) | Tier 3 (Human-owned) | Maintainer review against [`docs/adoption/pitch-ladder.md`](adoption/pitch-ladder.md) | `single_lead` + `front_page_focus` |
| [`docs/benchmarks/README.md`](benchmarks/README.md) & [`hardware-latest.json`](benchmarks/hardware-latest.json) | Tier 1 / Tier 2 | `fak readme record` / `fak readme publish` | `hardware_front_page` check |
| [`llms-full.txt`](../llms-full.txt) & JSON-LD structured data | Tier 1 (Mechanical) | `tools/gen_llms_full.py` · `tools/gen_structured_data.py` | `fak score seo --scope core` |
| [`llms-terms.txt`](../llms-terms.txt) | Tier 1 (Mechanical) | `fak marketing aeo` | `AEODisambiguationTerms` source of record |
| [`llms.txt`](../llms.txt) | Curated map (same-commit) | Maintainer / agent adding or moving a canonical authority | `links` check |
| [`docs/README-legacy.md`](README-legacy.md) | Overflow sink (Tier 2 append) | `fak readme publish` (`append_to_legacy`) / `/refresh-readme` | `RetireTarget` |

## Commit & freshness contract

1. Re-run `python tools/readme_freshness_audit.py --json` after every front-door edit; it must exit `0` with zero `FAIL` checks.
2. Update the `<!-- readme-verified: YYYY-MM-DD vs VERSION X.Y.Z ... -->` stamp near the top of `README.md` only after the audit passes.
3. Commit **only** the owned README/docs lane by explicit path (`fak commit --path README.md ... -m "docs(readme): ... (fak docs)"`), never via `git add -A`.

## Deterministic Docs Guard

Verify the six invariant anchors and required inbound links from the repository root:

```powershell
$canonical = 'docs/readme-auto-update-doctrine.md'
$requiredAnchors = @(
  'readme-auto-update-doctrine:detect-mutate-tiers'
  'readme-auto-update-doctrine:mechanical-tier'
  'readme-auto-update-doctrine:staged-tier'
  'readme-auto-update-doctrine:human-owned-tier'
  'readme-auto-update-doctrine:retire-before-add'
  'readme-auto-update-doctrine:one-source-honest-scope'
)
$content = Get-Content $canonical -Raw
foreach ($a in $requiredAnchors) {
  if ($content -notmatch [regex]::Escape($a)) { throw "missing anchor: $a" }
}
foreach ($ref in @('llms.txt', '.claude/skills/refresh-readme/SKILL.md')) {
  if ((Get-Content $ref -Raw) -notmatch [regex]::Escape('readme-auto-update-doctrine.md')) {
    throw "missing inbound link in $ref"
  }
}
'readme-auto-update-doctrine guard: OK'
```
