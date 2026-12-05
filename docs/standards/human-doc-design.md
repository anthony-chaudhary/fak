---
title: "Human-facing document design standard"
description: "Practical design rules for readable, scannable fak documentation across frontdoor, guide, and reference archetypes."
---

# Human-facing document design

This standard is the design guide for human-facing `fak` documentation.

> **TL;DR:** Lead with what `fak` does, break prose with headings and tables, keep sentences under 26 words, and verify every edit with `python tools/doc_appeal_scorecard.py --strict`.

## Document archetypes

Every reader-facing document belongs to one of three profiles. Choose the profile that matches your reader's intent before writing or scoring.

| Profile | Reader intent | Examples | Lead and action budget |
|---|---|---|---|
| `frontdoor` | Evaluate in 30 seconds | `README.md`, `START-HERE.md` | Action by line 18, lead <= 180 words |
| `guide` | Complete a setup or workflow | `GETTING-STARTED.md`, `tutorial.md` | Action by line 30, lead <= 220 words |
| `reference` | Look up rules or architecture | `ARCHITECTURE.md`, `POLICY.md`, `docs/standards/*` | Lead <= 240 words, soft action timing |

Use `frontdoor` for unknown paths so landing pages never drift into essays. Use `reference` for standards and design specs where readers jump straight to a section.

## Visual and text hierarchy

Readers scan headings, lists, and code blocks before reading paragraphs. Structure every page so an outline alone explains the topic.

- Single title: Use one H1 at the top of the page.
- Clean nesting: Never skip heading levels (such as jumping from H2 to H4).
- Heading cadence: Place roughly one heading every 40 content lines.
- Visual breaks: Break up prose every 220 to 280 words with a heading, list, table, or code fence.
- Balanced sections: Keep H2 sections proportional so one section does not swallow more than 45% of the body.
- Typographic restraint: Keep bold emphasis at or below 1 span per 100 words, and avoid bolding entire sentences.

## Signal-to-noise ratio

High-signal prose puts the conclusion first and removes filler.

- Lead with the point: Use bottom-line-up-front (BLUF) order. State what a feature or rule does before explaining edge cases or history.
- Cut machine scaffolding: Never open with throat-clearing phrases (such as `at its core`, `here's the thing`, or `it's important to note`).
- Skip marketing clichés: Replace buzzwords (like `seamless`, `robust`, `leverage`, and `best-in-class`) with plain verbs and nouns.
- Minimize hedging: Cut filler qualifiers (like `essentially` and `basically`) unless precision requires them.
- Avoid inline-code soup: Keep fewer than 6 inline code spans in a single sentence. Move long flag lists or command sequences into a table or fenced block.
- Separate prose from lookup data: Explain concepts in short paragraphs, and move option matrices or thresholds into tables.

## Cognitive load and dense numbers

A cold reader can hold only a few facts in working memory at once. Exceeding that limit forces re-reading.

- Cap metrics per sentence: Keep at most 3 to 4 numeric or metric tokens in one prose sentence. Move 5 or more metrics into a bulleted list or comparison table.
- Chunk long lists: Group flat lists of 12 or more items under H3 subheadings or into a categorized table.
- Disclose progressively: Give the default path and one working example first. Link to deeper standards or advanced flags instead of inlining every detail.

## Context continuity

Abrupt shifts in abstraction or naming break reader trust.

- Smooth transitions: When you switch from high-level behavior to low-level flags or a different persona, add a one-line signpost explaining why.
- Define acronyms on first use: Spell out non-obvious acronyms when they first appear, and never stack 4 or more uncommon uppercase acronyms in one sentence.
- Consistent entity naming: Write `fak` in lowercase everywhere in prose unless a literal CLI flag or environment variable requires uppercase.

## Information calibration

Sections should be neither bloated essays nor empty placeholders.

- Split monolith sections: Any H2 section exceeding 900 prose words must be subdivided with H3 headings.
- Eliminate stub sections: Every H2 section needs at least 12 prose words or a structured block (a list, table, code fence, or link).
- Add clear signposts: Each major section should tell your reader what the topic is, why it matters, and what to run next.

## Verification

Run the v3 scorecard from the repository root to verify any document against this standard:

```bash
python tools/doc_appeal_scorecard.py --target docs/standards/human-doc-design.md --profile reference --strict
python tools/doc_appeal_scorecard.py --corpus
```

The `--strict` flag exits non-zero if any HARD defect remains. Aim for Grade A (90 or higher) and zero appeal-debt on every reader-facing page, while weighing SOFT signals with human judgment.
