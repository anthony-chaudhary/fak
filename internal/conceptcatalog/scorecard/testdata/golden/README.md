---
title: "fak concept-disambiguation scorecard - is every similar-sounding concept crystal-clear"
description: "Inward naming scorecard: each confusable fak concept positioned on the grounded / defined / disambiguated / anchored axes, with one clarity verdict per concept. Two driven numbers: coverage (of the confusable concept space discovered in the tree) and disambiguation-debt."
---

# Concept-disambiguation scorecard - crystal clarity across similar-sounding names

<!-- concept-disambiguation-scorecard: fixture - process: tools/concept_disambiguation_scorecard.py - data: tools/concept_disambiguation_scorecard.data/ -->

The sibling scorecards grade fak's code, docs, and competitive standing. This one asks the question that bites a reader as the system grows: **of the massive, growing set of similar-sounding names (cache, vCache, KV cache, cachemeta, the provider prompt-cache), is each distinct concept crystal-clear - one canonical name, a written definition, and an explicit line drawn against the siblings it is confused with?** Every verdict below is derived from the catalog and cross-checked against the real tree (the grounding token must appear in the production corpus; the glossary anchor must exist; a `distinct_from` reference must resolve). No verdict is hand-typed.

> Regenerate: `fak concept generate` (the canonical writer preserves classifications while refreshing every generated page).

## Headline

Whole-tree totals - disambiguation-debt, coverage, undrawn twin-pairs, ambiguous lookup names, and the legacy bounded score - are deliberately NOT committed here. They are derived from a walk of the whole working tree, so they move with every commit that touches the Go sources and would make this page stale on each one. The live numbers belong in the generator's report, never in a committed file. What is committed is the catalog-derived provenance and the per-concept verdicts below.

| Field | Value |
|---|---|
| As of | 2026-11-24 (fak 0.0.0-fixture) |

## The clarity ladder

| Verdict | Means |
|---|---|
| * crystal | defined + a line drawn against siblings + that line anchored in a doc that exists |
| o defined | defined + a distinction line, but the line is not written in a discoverable doc |
| ~ drifting | defined, but no line drawn against its siblings (you know what it is, not what it is NOT) |
| = entangled | defined and draws SOME line, but not against the twin its own NAME is confusable with - per-row clean, pairwise still fog |
| x colliding | shares a canonical name with another concept - a true ambiguity, fixable only by a rename |
| . undocumented | the catalog gives no definition |

## Separation - is each concept disambiguated FROM THE OTHERS?

Per-concept clarity is not the same question as pairwise separation. A concept in a 250-member family satisfies `disambiguated` by naming **any one** sibling - while the twin its name is genuinely mistakable for goes undrawn. So the scorecard discovers, from the catalog's own names, the pairs a reader cannot keep apart - **permuted** (`witnessPath` / `PathWitness`: the same words in a different order) and **near** (`SessionRef` / `SessionRow`: a couple of edits apart) - and asks whether the line is drawn between *those two specifically*. Boundaries are directed, so for a confusable pair the line must be drawn from **both** sides: `A.distinct_from = [B]` does nothing for a reader who arrived at B. A concept that does not separate from its own twin is `entangled` - clean per row, still fog pairwise.

## Indexing - can a reader who meets a NAME find the concept?

The catalog is organised by concept; a reader arrives with a **spelling**. [`INDEX.md`](INDEX.md) turns it around: every surface a name can arrive as - the canonical, every alias, the raw grounding token - is a lookup key pointing at the concept it denotes, carrying that concept's contrast set so *which one is this?* and *how is it not the other one?* are answered together. A key that lands on two concepts is an **index** defect the canonical names cannot show: both canonicals may be unique while one row quietly claims the other's name as an alias.

## The concepts (best verdict first)

| | Verdict | Kind | Family | Canonical - definition |
|---|---|---|---|---|
| * | crystal | symbol | cache | **KVCache (engine)** - Engine-side paged attention state, keyed by <layer> & position. |
| * | crystal | concept | cache | **PromptCache** - The provider-side prompt cache. |
| * | crystal | symbol | gate | **Decision (kernel)** - The kernel's allow/deny decision. |
| * | crystal | cli-verb | gate | **Decision (scheduler)** - The scheduler's placement decision. |
| * | crystal | cli-verb | gate | **AdmissionGate** - Admits a request. |
| o | defined | config | cache | **CacheTTL5m** - Five-minute cache lifetime. |
| o | defined | config | cache | **CacheTTL1h** - One-hour cache lifetime. |
| o | defined | symbol | cache | **MetaCache** - Metadata about cached pages. |
| o | defined | symbol | cache | **KV Cache Duplicate** - Duplicate id row. |
| o | defined | metric | gate | **RunGate** - Counts run admissions. |
| o | defined | symbol | gate | **GatePolicy** - Policy one. |
| o | defined | concept | loop | **CycleA** - First of a cycle. |
| o | defined | concept | loop | **CycleB** - Second of a cycle. |
| o | defined | concept | loop | **SelfParent** - Points at itself. |
| o | defined | symbol | session | **SessionRef** - A reference to a session. |
| o | defined | symbol | session | **SessionRow** - A stored session row. |
| o | defined | doc-term | session | **SessionÉtat 🙂** - État d'une session — with 'single' and "double" quotes. |
| o | defined | concept | session | **Session'Q (a)** - Apostrophe one | piped. |
| o | defined | concept | session | **Session'Q (b)** - Apostrophe two. |
| o | defined | concept | session | **Q"uo'te (one)** - Both quotes. |
| o | defined | concept | session | **Q"uo'te (two)** - Both quotes again. |
| ~ | drifting | concept | loop | **BadParent** - Dangling parent. |
| = | entangled | symbol | session | **SessionKey** - One session key. |
| = | entangled | symbol | session | **SessionKeys** - Many session keys. |
| x | colliding | symbol | gate | **gate_policy** - Policy two. |
| . | undocumented | subsystem | cache | **Cache Meta (store)** -  |
|   | bogus | weird | nofamily | **Orphan Thing** - None |

