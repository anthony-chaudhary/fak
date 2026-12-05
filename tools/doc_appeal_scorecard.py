#!/usr/bin/env python3
"""Doc-appeal scorecard — the measuring stick for *prose that lands*.

The repo already has two checking layers for its front door, and both watch the
*mechanical* health of a doc: ``readme_freshness_audit.py`` (dead links, stale
version pins, naive-led headlines) and ``docs_scorecard.py`` (the same, fanned
out across the core doc set, folded into a ``doc-debt`` integer). They answer
"is this doc *correct and current*?"

They do **not** answer the question an early adopter actually asks in their first
thirty seconds: "do I *get* it, do I *trust* it, and can I *try* it — fast?"
That is a question about the *writing*: is the lead crisp or buried, do the
sentences breathe or run on, does it sound like a person or like a machine, can a
skimmer (human or LLM) find the one thing they came for. None of that is a dead
link, so none of it was measured — "make the README more appealing" was an
unfalsifiable vibe.

This is that missing number. It scores one doc (``README.md`` by default) on five
prose axes, each 0-100, deterministic, content-only — no model, no network:

  clarity        sentences are short enough to parse in one breath; few run-ons
  priority       the lead defines the thing fast; a skimmer's path to value is short
  voice          reads human, not machine — few clichés, no em-dash flood, no tic
  scannability   a skimmer (or an answer engine) can lift the answer without reading
  organization   one title, clean heading hierarchy, balanced sections, a real arc

The axes fold into a weighted **appeal score** (0-100, A-F) AND — the lever that
makes "10x better" a checkable target instead of a vibe — an **appeal-debt**
integer: the count of concrete, re-derivable prose defects (an overlong sentence,
a run-on, a cliché, an em-dash past budget, a buried lead, a wall-of-text
paragraph, a skipped heading level). Appeal-debt is an integer you can drive down,
so an improvement program can promise "cut appeal-debt 10x, from N to N/10" and
then *prove* it by re-running.

The **early-adopter lens** (this project's chosen audience) shows up in the
weights and in two priority checks specifically: time-to-understanding (how many
words before the doc says what the thing *is*, in one crisp line) and
time-to-first-action (how deep before a paste-able command or a "try it" link).
Early adopters reward fast understanding, a low-friction first step, and honest
scope; they punish a wall of marketing prose. The weights lean that way:
priority and voice weigh most, organization least.

HARD defects (each one unit of appeal-debt, the work-list) are unambiguous and
worth fixing: an overlong sentence, a run-on, a cliché phrase, an em-dash past a
generous budget, the rhetorical "not X, it's Y" frame past a small budget, a
bold-emphasis flood past budget, a buried lead, a missing one-line summary, a
dense lead (an essay of prose before the first section break), a wall-of-text
paragraph, an unanchored lead (no H2 a skimmer can jump to), a skipped heading
level, more than one H1. SOFT signals (passive voice, hedging, low
sentence-length variety, a dominant section, inconsistent name-casing) lower the
score but never count as debt — they are writing judgment, not mechanical fact,
the same split the sibling scorecards draw between FAIL and ADVISORY.

Read-only by construction: it reads the target doc (and ``VERSION`` only to label
its output); it edits nothing. Run from the repo ROOT::

    python tools/doc_appeal_scorecard.py                       # human scorecard for README.md
    python tools/doc_appeal_scorecard.py --target docs/FAQ.md  # any other doc
    python tools/doc_appeal_scorecard.py --json                # machine payload (control-pane)
    python tools/doc_appeal_scorecard.py --markdown            # the committed snapshot body

The companion process is the appeal-10x program: each defect is one unit to
retire; re-running proves the number moved.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
from statistics import pstdev
from typing import Any

SCHEMA = "fleet-doc-appeal-scorecard/1"
CORPUS_SCHEMA = "fleet-doc-appeal-corpus/1"

DEFAULT_TARGET_REL = "README.md"
VERSION_REL = "VERSION"

PROFILES: dict[str, dict[str, Any]] = {
    "frontdoor": {
        "first_action_max_line": 18,
        "lead_dense_hard": 180,
        "anchor_max_content": 12,
        "first_action_missing_hard": False,
        "first_action_deep_hard": True,
        "tldr_missing_hard": True,
    },
    "guide": {
        "first_action_max_line": 30,
        "lead_dense_hard": 220,
        "anchor_max_content": 16,
        "first_action_missing_hard": False,
        "first_action_deep_hard": True,
        "tldr_missing_hard": True,
    },
    "reference": {
        "first_action_max_line": 30,
        "lead_dense_hard": 240,
        "anchor_max_content": 18,
        "first_action_missing_hard": False,
        "first_action_deep_hard": False,
        "tldr_missing_hard": False,
    },
}

_GUIDE_BASENAMES = {
    "getting-started.md",
    "tutorial.md",
    "onboarding.md",
    "adopter-playbook.md",
}
_REFERENCE_BASENAMES = {
    "architecture.md",
    "policy.md",
    "extending.md",
    "faq.md",
    "contributing.md",
    "security.md",
    "intent.md",
    "human-attention.md",
}

CORPUS_EXCLUDE = {
    "CLAIMS.md",
    "BENCHMARK-AUTHORITY.md",
    "STATUS.md",
    "INDEX.md",
    "CHANGELOG.md",
}

_FALLBACK_CORE_DOCS: list[str] = [
    "README.md",
    "START-HERE.md",
    "INSTALL.md",
    "docs/index.md",
    "GETTING-STARTED.md",
    "docs/fak/tutorial.md",
    "cmd/simpledemo/README.md",
    "docs/repro-packet.md",
    "docs/integrations/adopter-playbook.md",
    "docs/concepts-and-story.md",
    "docs/explainers/policy-in-the-kernel.md",
    "docs/explainers/addressable-kv-cache.md",
    "docs/explainers/sota-optimizations.md",
    "docs/notes/EXPLAINER-trust-floor-two-lenses-2026-06-17.md",
    "docs/notes/SCALING-LAWS-OF-AGENTS-2026-06-19.md",
    "ARCHITECTURE.md",
    "POLICY.md",
    "EXTENDING.md",
    "docs/FAQ.md",
    "CONTRIBUTING.md",
    "SECURITY.md",
]


def detect_profile(target_rel: str) -> str:
    """Auto-detect doc profile (frontdoor, guide, reference) from target path."""
    norm = target_rel.replace("\\", "/").lstrip("./").lower()
    base = Path(norm).name
    if base in ("readme.md", "start-here.md"):
        return "frontdoor"
    if base in _GUIDE_BASENAMES:
        return "guide"
    if (base in _REFERENCE_BASENAMES
            or norm.startswith(("docs/standards/", "docs/explainers/"))
            or "/docs/standards/" in norm
            or "/docs/explainers/" in norm):
        return "reference"
    return "frontdoor"

# Per-axis weights for the composite appeal score. The early-adopter lens leans
# the weights toward "do I get it fast" (priority) and "does it read human"
# (voice); organization is real but the least load-bearing for a cold reader who
# has not yet decided to care.
AXIS_WEIGHTS: dict[str, float] = {
    "clarity": 0.22,
    "priority": 0.24,
    "voice": 0.22,
    "scannability": 0.18,
    "organization": 0.14,
}

# ---------------------------------------------------------------------------
# Calibration constants (v2). Each is a deliberate threshold, not a magic
# number; the comment says why.
#
# v1 was tuned so a polished-but-dense front page showed real headroom rather
# than 100 or 0. The front door then got *polished against it* — split into
# /appeal-score and /refresh-readme loops — until it saturated v1 (95/100 A, the
# only debt four borderline-long sentences). A measuring stick that reads ~95 for
# a doc with an 83-span bold flood and a 388-word unbroken lead has lost its
# discriminating power exactly where the writing can still improve: priority,
# voice, organization. v2 raises the bar to restore it. The honest standard for a
# *front door* (not a body doc) is stricter than v1 assumed:
#   - sentences/paragraphs carry tighter budgets (a cold reader skims, not reads);
#   - the bold-emphasis flood is promoted SOFT -> HARD (it was the loudest machine
#     tell left, hiding in the soft column);
#   - a dense or structurally-unanchored lead is promoted SOFT -> HARD (front-load
#     the value; don't make a skimmer wade an essay to reach the path to value).
# Calibrated so the current front page lands in the low 50s — real, fixable
# headroom again — and an improvement pass can prove it climbed back toward the
# 90s, worst-axis-first. Organization stays high by design: the front page IS
# well structured (one H1, a clean hierarchy, balanced sections), so the honest
# headroom is in priority/voice/clarity/scannability, not manufactured org debt.
# ---------------------------------------------------------------------------

# Sentence length. A reader skims a ~18-word sentence in one breath; past ~26 it
# starts to strain; past 32 it is a hard defect on a front door (split it). v1
# used 30/40; a front page that an early adopter *skims* warrants the tighter cut.
SENT_LONG = 26          # soft: counts toward the "% long" score penalty
SENT_OVERLONG = 32      # HARD: one appeal-debt unit each, listed in the work-list
SENT_RUNON_COMMAS = 4   # HARD: a sentence with >= this many commas reads as a run-on

# Paragraph length. A prose block past ~80 words (≈5 lines) is a wall a front-door
# skimmer bounces off — HARD. v1's 110 tolerated paragraphs no one skims.
PARA_WALL_WORDS = 80

# Voice budgets. A little of each device is fine — a flood is the machine-tell.
EMDASH_PER_100W_BUDGET = 0.35  # em-dashes allowed per 100 prose words before debt
EMDASH_DEFECT_CAP = 20         # cap em-dash debt so one axis can't be everything
NOT_X_BUT_Y_BUDGET = 1         # the "not X, it's Y" frame allowed before debt (one is punchy)
# Bold-emphasis flood, promoted from SOFT to HARD in v2. Bolding a phrase in
# nearly every sentence stops guiding the eye and reads machine-generated; it was
# the single loudest tell left on the front page and v1 only nudged the score.
BOLD_PER_100W_BUDGET = 1.0     # bold spans allowed per 100 prose words before debt
BOLD_DEFECT_CAP = 24           # cap bold debt so one device can't dominate the axis

# Early-adopter timing thresholds, measured in *content lines* (blanks, comments,
# and code/badge scaffolding excluded — what a reader's eye actually lands on).
LEAD_WINDOW_LINES = 12         # "above the fold": where the crisp one-liner must live
DEF_MAX_WORDS = 20             # a one-line definition must be at most this many words
FIRST_ACTION_MAX_LINE = 18     # a paste-able command / "try it" link should arrive by here

# Lead density: prose words after the H1 before the first section break. A front
# door that makes a skimmer wade this far before a heading or an action has buried
# its path to value — HARD past the floor, one more unit per step over (capped).
LEAD_DENSE_HARD = 180          # words before the first break that is a HARD dense opener
LEAD_DENSE_STEP = 100          # each additional this-many words over adds one debt unit
LEAD_DENSE_CAP = 3             # cap dense-lead debt units
# Structural anchor: content lines before the first H2. A long unanchored opener
# (the reader's outline shows nothing until deep in) is an organization defect.
ANCHOR_MAX_CONTENT = 12

# Flesch reading-ease floor for a technical front door. Below this it reads like a
# spec, not an invitation. (Plain English ~60-70; dense technical prose ~30-45.)
FLESCH_FLOOR = 40.0

# Marketing / AI-tell phrases an early adopter's eye snags on. Each occurrence in
# PROSE (not code, not a heading) is one appeal-debt unit. Kept to genuine tells —
# words that signal "a machine or a brochure wrote this", not ordinary technical
# vocabulary. Matched case-insensitively on word boundaries.
CLICHE_PHRASES: list[str] = [
    "delve", "leverage", "seamless", "seamlessly", "robust", "game-changer",
    "game changer", "cutting-edge", "cutting edge", "state-of-the-art solution",
    "unlock the power", "harness the power", "in today's", "fast-paced",
    "ever-evolving", "ever-changing", "landscape of", "in the realm of",
    "tapestry", "testament to", "at the end of the day", "needless to say",
    "it's worth noting", "it is worth noting", "boasts", "plethora", "myriad",
    "dive into", "deep dive", "supercharge", "effortless", "effortlessly",
    "elevate your", "best-in-class", "world-class", "revolutionary", "paradigm shift",
    "synergy", "synergies", "holistic", "bespoke", "turnkey", "first-class citizen",
    "look no further", "rest assured", "without further ado",
]

# Formulaic LLM scaffolding — low-information framing an answer model reaches for
# to sound authoritative. Distinct from the marketing clichés above: these are the
# connective tissue of machine prose, not brochure words. Each occurrence in PROSE
# is one appeal-debt unit. Kept deliberately tight so a genuine Feynman move
# ("think of it as …", "imagine …", a concrete example) is never punished — the
# repo's own voice law *encourages* those; only the empty throat-clearing is a tell.
LLM_SCAFFOLD_PHRASES: list[str] = [
    "here's the thing", "here's the kicker", "the key insight", "the key takeaway",
    "the takeaway is", "at its core", "at the heart of", "make no mistake",
    "let's be clear", "let's be honest", "the beauty of", "the magic of",
    "in a nutshell", "the bottom line", "when it comes to", "the reality is",
    "the truth is", "it's important to note", "it is important to note",
]

# Internal harness jargon and AI-slop phrasing that must not leak into public
# reader-facing prose, image alt-text, or linked SVG graphics.
INTERNAL_JARGON_PHRASES: list[str] = [
    "honest fence", "honest fences", "honest reference", "honest answer",
    "honest test", "shown honestly", "single-stream fence", "evidence fence",
    "sota-relative fence", "hardware-witnessed", "witness-gated",
    "witnessed receipt", "witnessed claim",
]

# Hedging / filler words. SOFT only (density nudge) — one "essentially" is fine,
# a cluster reads unsure. Never appeal-debt.
HEDGE_WORDS: list[str] = [
    "arguably", "essentially", "fundamentally", "basically", "simply put",
    "in essence", "of course", "obviously", "clearly", "needless to say",
    "in order to", "due to the fact", "it should be noted",
]

# ---------------------------------------------------------------------------
# Regexes
# ---------------------------------------------------------------------------
_HEADING_RE = re.compile(r"^(#{1,6})\s+(.*\S)\s*$")
_LINK_RE = re.compile(r"\[(?P<text>[^\]]+)\]\((?P<target>[^)]+)\)")
_IMAGE_RE = re.compile(r"!\[([^\]]*)\]\(([^)]+)\)")
# A passive-voice approximation: a be/get auxiliary followed by a past participle.
# Crude (over-fires a little), so it is SOFT only — it nudges the score, never debt.
_PASSIVE_RE = re.compile(
    r"\b(is|are|was|were|be|been|being|get|gets|got)\s+(\w+(?:ed|en|wn|ne|de|t))\b",
    re.IGNORECASE,
)
# The "not X, it's Y" / "not X but Y" / "not X — Y" rhetorical frame (forward form).
_NOT_X_Y_RE = re.compile(
    r"\bnot\s+(?:just\s+|merely\s+|only\s+|simply\s+)?[^,.;:—]{2,45}?[,—]\s*"
    r"(?:it'?s|its|but|rather|instead)\b",
    re.IGNORECASE,
)
# The REVERSED contrast frame "X, not Y" / "X — not Y" (e.g. "the lock, not the
# screener"; "because a verdict said so, not because memory got tight"). This is
# the form an LLM over-leans on; the forward regex above misses it entirely. One
# or two are punchy; a doc that leans on it every other paragraph reads formulaic,
# so both forms share one budget. The lead-in "[,—] not" plus a word keeps it to a
# deliberate contrast (not "is not"/"do not", which lack the comma/dash hinge).
_X_NOT_Y_RE = re.compile(
    r"[,—]\s+not\s+(?:just\s+|merely\s+|only\s+|simply\s+|a\s+|the\s+|because\s+)?"
    r"[A-Za-z][^,.;:—]{1,40}",
    re.IGNORECASE,
)
# A bold-emphasis span (**x** or __x__) — counted for the emphasis-flood signal.
_BOLD_RE = re.compile(r"\*\*[^*\n]+\*\*|(?<!_)__[^_\n]+__(?!_)")
# v3 human-design thresholds & patterns.
DENSE_NUMBER_THRESHOLD = 5
INLINE_CODE_SOUP_THRESHOLD = 6
ACRONYM_BURST_THRESHOLD = 4
VISUAL_BREAK_DROUGHT_WORDS = 280
GIANT_LIST_ITEMS = 12
MONOLITH_SECTION_WORDS = 900
STUB_SECTION_WORDS = 12
WIDE_TABLE_COLS = 6
DENSE_TABLE_CELL_WORDS = 40

COMMON_ACRONYMS: set[str] = {
    "API", "CLI", "CPU", "GPU", "URL", "HTTP", "HTTPS", "JSON", "YAML",
    "HTML", "CSS", "SQL", "UTF", "FAQ", "TLDR", "LLM", "LLMS", "OS",
    "SDK", "MCP", "ROI", "SLA", "SSE", "PDF", "CSV", "PNG", "SVG",
}
_INLINE_CODE_RE = re.compile(r"`[^`\n]+`")
_ACRONYM_RE = re.compile(r"\b[A-Z]{3,}\b")
_DATE_RE = re.compile(r"\b\d{4}-\d{2}-\d{2}\b")
_SECTION_REF_RE = re.compile(r"§\s*\d+(?:\.\d+)*")
_BARE_YEAR_RE = re.compile(r"\b(?:19|20)\d{2}\b(?!\s*(?:ms|us|µs|ns|s|%|×|x|GB|MB|KB|TB|tok/s))")
_MODEL_NUM_RE = re.compile(r"\b(?:RTX|GTX|PRO|RX|M[1-9]|Qwen|SmolLM)\s+(?:PRO\s+)?\d+\b", re.IGNORECASE)
_METRIC_NUM_RE = re.compile(
    r"(?<![A-Za-z0-9_.-])\d+(?:[.,/]\d+)?(?:[%×x]|\s*(?:ms|us|µs|ns|s|sec|min|hr|tok/s|tokens/s|req/s|GB|MB|KB|TB|GiB|MiB|KiB|B|k|K|M))?\b"
)
# A paste-able shell command inside a fenced block (cheap heuristic: a known verb
# at a line start within code).
_CMD_RE = re.compile(r"^\s*(?:\$\s*)?(go|fak|curl|make|python|pip|brew|docker|git|sh|npm|cargo)\b")
# A "try it / run it / demo" call-to-action link or phrase.
_TRY_RE = re.compile(r"\b(try (it|the)|run (it|the|your)|live demo|demos?|quickstart|colab|notebook)\b",
                     re.IGNORECASE)


# ---------------------------------------------------------------------------
# Parsing: one classifier pass turns raw markdown into the views the axes need.
# This is the testable seam — every axis takes a `Doc`, tests build one from a
# fixture string with `parse()`.
# ---------------------------------------------------------------------------

class Doc:
    """A parsed markdown doc: classified lines plus the derived prose views."""

    def __init__(self, text: str) -> None:
        self.text = text
        self.lines: list[tuple[int, str, str]] = _classify_lines(text)
        # Headings: (level, text, lineno).
        self.headings: list[tuple[int, str, int]] = []
        # Content lines = everything a reader's eye lands on (prose, list, quote,
        # heading, table) — excludes blanks, code, comments, badges. Used for the
        # early-adopter "how deep" timing checks.
        self.content: list[tuple[int, str, str]] = []
        # Prose blocks: consecutive prose/list/quote lines joined, inline markup
        # stripped — the unit for sentence + paragraph analysis.
        self.prose_blocks: list[tuple[int, str]] = []
        # Raw prose blocks (inline markup preserved) for inline-code density checks.
        self.raw_prose_blocks: list[tuple[int, str]] = []
        # Block-start linenos of blocks that are genuine multi-item lists (>= 2
        # bullets). A list is the *remedy* for a wall of text, not a wall itself —
        # the scannability axis exempts these from the wall-of-text check. A lone
        # giant bullet is NOT exempt (it's a paragraph wearing a dash).
        self.list_blocks: set[int] = set()
        # Markdown image references: (alt_text, src_path) on non-code/non-comment lines.
        self.images: list[tuple[str, str]] = []

        block_start = 0
        block_buf: list[str] = []
        raw_buf: list[str] = []
        block_list_items = 0
        for lineno, raw, kind in self.lines:
            if kind not in ("code", "comment", "frontmatter", "script"):
                for m in _IMAGE_RE.finditer(raw):
                    src = m.group(2).strip().split()[0].strip("<>")
                    self.images.append((m.group(1), src))
            if kind == "heading":
                m = _HEADING_RE.match(raw.strip())
                if m:
                    self.headings.append((len(m.group(1)), m.group(2).strip(), lineno))
            if kind in ("prose", "list", "quote", "heading", "table"):
                self.content.append((lineno, raw, kind))
            if kind in ("prose", "list", "quote"):
                if not block_buf:
                    block_start = lineno
                    block_list_items = 0
                block_buf.append(_strip_inline(raw))
                raw_buf.append(re.sub(r"^\s*(?:>+\s*|[-*+]\s+|\d+\.\s+)", "", raw).strip())
                if kind == "list":
                    block_list_items += 1
            else:
                if block_buf:
                    self.prose_blocks.append((block_start, " ".join(block_buf).strip()))
                    self.raw_prose_blocks.append((block_start, " ".join(raw_buf).strip()))
                    if block_list_items >= 2:
                        self.list_blocks.add(block_start)
                    block_buf = []
                    raw_buf = []
        if block_buf:
            self.prose_blocks.append((block_start, " ".join(block_buf).strip()))
            self.raw_prose_blocks.append((block_start, " ".join(raw_buf).strip()))
            if block_list_items >= 2:
                self.list_blocks.add(block_start)

        self.prose_text = " ".join(b for _, b in self.prose_blocks)
        # Split sentences PER BLOCK, not over the joined corpus. A block that ends
        # without terminal punctuation (a colon lead-in to a table, a "→ link"
        # pointer line) must not glue itself to the next block's opening sentence
        # and masquerade as one giant overlong run-on — that is a measurement
        # artifact, not a prose defect.
        self.sentences = [s for _, b in self.prose_blocks for s in _split_sentences(b)]
        # Track prose-only blocks (excluding multi-item lists) for dense-number checks,
        # since moving dense metrics into bulleted lists is the intended remedy.
        self.prose_only_sentences: list[str] = [
            s for ln, b in self.prose_blocks if ln not in self.list_blocks for s in _split_sentences(b)
        ]
        self.prose_words = _wordcount(self.prose_text)


def parse(text: str) -> Doc:
    return Doc(text)


def _classify_lines(text: str) -> list[tuple[int, str, str]]:
    out: list[tuple[int, str, str]] = []
    in_fence = False
    in_comment = False
    in_script = False
    lines = text.split("\n")
    # A leading YAML front-matter block (--- … ---) is page metadata (title,
    # description), not reader prose. Mark it so no axis scores it — otherwise a
    # long `description:` reads as a giant run-on and a Jekyll/SKILL.md page is
    # graded on metadata it never shows a reader. Mirrors seo_aeo_scorecard.
    fm_last = 0
    if lines and lines[0].strip() == "---":
        for j in range(1, len(lines)):
            if lines[j].strip() == "---":
                fm_last = j + 1  # 1-based line number of the closing fence
                break
    for i, raw in enumerate(lines, 1):
        if i <= fm_last:
            out.append((i, raw, "frontmatter"))
            continue
        s = raw.strip()
        if in_comment:
            if "-->" in s:
                in_comment = False
            out.append((i, raw, "comment"))
            continue
        if s.startswith("<!--"):
            if "-->" not in s:
                in_comment = True
            out.append((i, raw, "comment"))
            continue
        # A <script> / <style> block is machine content (e.g. generated JSON-LD
        # structured data), not reader prose — skip it like a code fence, or its
        # generated answer text gets scored as run-on prose.
        low = s.lower()
        if in_script:
            if "</script>" in low or "</style>" in low:
                in_script = False
            out.append((i, raw, "script"))
            continue
        if low.startswith(("<script", "<style")):
            if "</script>" not in low and "</style>" not in low:
                in_script = True
            out.append((i, raw, "script"))
            continue
        if s.startswith("```") or s.startswith("~~~"):
            in_fence = not in_fence
            out.append((i, raw, "code"))
            continue
        if in_fence:
            out.append((i, raw, "code"))
            continue
        if not s:
            out.append((i, raw, "blank"))
            continue
        if _HEADING_RE.match(s):
            out.append((i, raw, "heading"))
            continue
        # A horizontal rule (---, ***, ___) is a section separator, not prose; if
        # left as prose it has no terminal period and merges the sections it sits
        # between into one phantom sentence.
        if re.fullmatch(r"(?:-{3,}|\*{3,}|_{3,})", s):
            out.append((i, raw, "hr"))
            continue
        if s.startswith("|"):
            out.append((i, raw, "table"))
            continue
        if s.startswith(">"):
            out.append((i, raw, "quote"))
            continue
        # An image/badge/raw-HTML-only line carries no prose.
        if re.match(r"^\[?!\[", s) or s.startswith(("<sub>", "<img", "<picture", "<div", "<a ", "</")):
            out.append((i, raw, "badge"))
            continue
        if s.startswith(("- ", "* ", "+ ")) or re.match(r"^\d+\.\s", s):
            out.append((i, raw, "list"))
            continue
        out.append((i, raw, "prose"))
    return out


def _strip_inline(s: str) -> str:
    """Drop markdown decoration so sentence analysis sees plain words."""
    s = re.sub(r"!\[[^\]]*\]\([^)]*\)", "", s)        # images
    s = re.sub(r"\[([^\]]+)\]\([^)]*\)", r"\1", s)     # links -> link text
    s = re.sub(r"`[^`]*`", "", s)                       # inline code
    s = re.sub(r"[*_]{1,3}", "", s)                     # emphasis markers
    s = re.sub(r"^\s*>+\s*", "", s)                     # blockquote markers
    s = re.sub(r"^\s*(?:[-*+]\s+|\d+\.\s+)", "", s)     # list markers
    return s.strip()


def _split_sentences(text: str) -> list[str]:
    """Split on .!? boundaries that are followed by space + a capital/quote/digit.
    A decimal like ``9.7×`` has no following space, so it is not a boundary;
    ``e.g.`` is usually followed by a lowercase word, so it is not either.

    Also break at the house ``→`` "see also" pointer and the ``·`` inline-list
    separator: those join clauses with no terminal period, so without an explicit
    break a "→ link" pointer or a ``a · b · c`` link row reads as one run-on.
    """
    if not text.strip():
        return []
    # The product name ``fak`` is lower-case and frequently opens a sentence; allow
    # it as a sentence-start token so "… differs). `fak` can do this …" splits in
    # two instead of reading as one phantom run-on.
    parts = re.split(r'(?<=[.!?])\s+(?=[A-Z0-9"“(]|fak\b)|\s*[→·]\s*', text)
    return [p.strip() for p in parts if p.strip()]


def _wordcount(text: str) -> int:
    return len(re.findall(r"[A-Za-z0-9][A-Za-z0-9'×%/-]*", text))


def _syllables(word: str) -> int:
    w = re.sub(r"[^a-z]", "", word.lower())
    if not w:
        return 0
    groups = re.findall(r"[aeiouy]+", w)
    n = len(groups)
    if w.endswith("e") and n > 1:
        n -= 1
    return max(1, n)


def _flesch(text: str) -> float:
    sents = _split_sentences(text)
    words = re.findall(r"[A-Za-z]+", text)
    if not sents or not words:
        return 100.0
    syll = sum(_syllables(w) for w in words)
    wps = len(words) / len(sents)
    spw = syll / len(words)
    return 206.835 - 1.015 * wps - 84.6 * spw


def _clamp(score: float) -> int:
    return int(max(0, min(100, round(score))))


def _snip(s: str, n: int = 56) -> str:
    s = s.strip()
    return s if len(s) <= n else s[: n - 1].rstrip() + "…"


# ---------------------------------------------------------------------------
# The five axes. Each returns
#   {axis, score (0-100 int), detail, defects: [str], soft: [str]}
# defects = HARD units of appeal-debt; soft = score-only judgment nudges.
# ---------------------------------------------------------------------------

def _extract_metric_tokens(sent: str) -> set[str]:
    cleaned = _DATE_RE.sub(" ", sent)
    cleaned = _SECTION_REF_RE.sub(" ", cleaned)
    cleaned = _MODEL_NUM_RE.sub(" ", cleaned)
    cleaned = _BARE_YEAR_RE.sub(" ", cleaned)
    return {m.group(0).strip() for m in _METRIC_NUM_RE.finditer(cleaned)}


def axis_clarity(doc: Doc) -> dict[str, Any]:
    defects: list[str] = []
    soft: list[str] = []
    overlong = runon = longish = dense_nums = acronym_bursts = 0
    prose_only_set = set(doc.prose_only_sentences)
    for sent in doc.sentences:
        w = _wordcount(sent)
        if w == 0:
            continue
        if w >= SENT_OVERLONG:
            overlong += 1
            defects.append(f"overlong sentence ({w} words): “{_snip(sent)}”")
        elif w >= SENT_LONG:
            longish += 1
        if sent.count(",") >= SENT_RUNON_COMMAS:
            runon += 1
            defects.append(f"run-on ({sent.count(',')} commas): “{_snip(sent)}”")
        if sent in prose_only_set:
            metrics = _extract_metric_tokens(sent)
            if len(metrics) >= DENSE_NUMBER_THRESHOLD:
                dense_nums += 1
                defects.append(f"dense number cluster ({len(metrics)} metrics in one sentence): “{_snip(sent)}”")
        acronyms = {a for a in _ACRONYM_RE.findall(sent) if a not in COMMON_ACRONYMS}
        if len(acronyms) >= ACRONYM_BURST_THRESHOLD:
            acronym_bursts += 1
            defects.append(
                f"acronym burst ({len(acronyms)} acronyms: {', '.join(sorted(acronyms)[:5])}): “{_snip(sent)}”"
            )
    n = max(1, len(doc.sentences))
    pct_long = 100 * (overlong + longish) / n
    passives = len(_PASSIVE_RE.findall(doc.prose_text))
    passive_density = passives / n
    flesch = _flesch(doc.prose_text)

    score = 100.0
    score -= min(44, 4 * overlong)
    score -= min(18, 2.5 * runon)
    score -= min(18, 3 * dense_nums)
    score -= min(16, 3 * acronym_bursts)
    if pct_long > 18:
        score -= min(20, (pct_long - 18) * 0.6)
    if flesch < FLESCH_FLOOR:
        score -= min(18, (FLESCH_FLOOR - flesch) * 0.6)
        soft.append(f"reading-ease {flesch:.0f} below {FLESCH_FLOOR:.0f} (dense for a cold read)")
    if passive_density > 0.25:
        score -= min(12, (passive_density - 0.25) * 100 * 0.4)
        soft.append(f"passive-voice density {passive_density:.0%} of sentences")

    detail = (f"{len(doc.sentences)} sentences · {overlong} overlong · {runon} run-on · "
              f"{dense_nums} dense-num · {acronym_bursts} acronym-burst · "
              f"{pct_long:.0f}% long · Flesch {flesch:.0f}")
    return {"axis": "clarity", "score": _clamp(score), "detail": detail,
            "defects": defects, "soft": soft}


def axis_priority(doc: Doc, *, profile: str = "frontdoor") -> dict[str, Any]:
    """Early-adopter lens: a crisp definition fast, a short path to value."""
    cfg = PROFILES.get(profile, PROFILES["frontdoor"])
    first_action_max = cfg["first_action_max_line"]
    lead_dense_hard = cfg["lead_dense_hard"]
    tldr_missing_hard = cfg["tldr_missing_hard"]
    first_action_deep_hard = cfg["first_action_deep_hard"]

    defects: list[str] = []
    soft: list[str] = []
    score = 100.0

    # 1. Time-to-understanding: a <= DEF_MAX_WORDS sentence in the lead window
    # that says what the thing IS or DOES (a copula / "lets you" / "puts …").
    lead = [(ln, _strip_inline(raw)) for ln, raw, kind in doc.content[:LEAD_WINDOW_LINES]
            if kind in ("prose", "list", "quote")]
    def_re = re.compile(r"\b(is|are)\s+(a|an|the|not)\b|\b(lets you|puts |sits between|"
                        r"turns |gives you|treats )", re.IGNORECASE)
    crisp_def = None
    for ln, txt in lead:
        for sent in _split_sentences(txt):
            if def_re.search(sent) and _wordcount(sent) <= DEF_MAX_WORDS:
                crisp_def = (ln, sent)
                break
        if crisp_def:
            break
    if crisp_def is None:
        defects.append(f"buried lead: no crisp one-line definition (<= {DEF_MAX_WORDS} words) "
                       f"in the first {LEAD_WINDOW_LINES} content lines")
        score -= 22

    # 2. A TL;DR / one-line summary block above the fold (a blockquote or an
    # explicit "TL;DR"/"In short"/"In one line" cue). Agents and skimmers lift it.
    head_raw = "\n".join(raw for _, raw, _ in doc.lines[:40])
    has_tldr = bool(re.search(r"\bTL;?DR\b|\bin short\b|\bin one line\b|\bone-liner\b",
                              head_raw, re.IGNORECASE)) or _early_blockquote(doc)
    if not has_tldr:
        msg = "no TL;DR / one-line summary block above the fold (a skimmer's lift)"
        if tldr_missing_hard:
            defects.append(msg)
            score -= 12
        else:
            soft.append(msg)
            score -= 4

    # 3. Time-to-first-action: how deep before a paste-able command or a "try it"
    # link. Measured in content-line index (scaffolding excluded).
    first_action = _first_action_content_index(doc)
    if first_action is None:
        soft.append("no paste-able command or 'try it' link found")
        score -= 8 if first_action_deep_hard else 3
    elif first_action > first_action_max:
        msg = (f"first paste-able action is deep (content line {first_action} "
               f"> {first_action_max}) — early adopters want to *do* something sooner")
        if first_action_deep_hard:
            defects.append(msg)
            score -= 16
        else:
            soft.append(msg)
            score -= 5

    # 4. Lead density: a giant opening block of prose before the first section
    # break makes an early adopter wade an essay to reach the path to value. HARD
    # past the floor, one more unit per step over (capped) — front-load the value
    # and push the framing down.
    fold_words = _words_before_first_break(doc)
    if fold_words > lead_dense_hard:
        over = fold_words - lead_dense_hard
        units = 1 + min(LEAD_DENSE_CAP - 1, over // LEAD_DENSE_STEP)
        for _ in range(units):
            defects.append(f"dense lead: {fold_words} prose words before the first section break "
                           f"(> {lead_dense_hard}) — front-load the value, push the framing down")
        score -= min(40, 16 + 9 * (units - 1))
    elif fold_words > 120:
        soft.append(f"{fold_words}-word lead before the first section break (dense opener)")
        score -= 6

    detail = (f"crisp-def {'at line ' + str(crisp_def[0]) if crisp_def else 'MISSING'} · "
              f"tldr {'yes' if has_tldr else 'no'} · "
              f"first-action {first_action if first_action else 'none'} · lead {fold_words}w")
    return {"axis": "priority", "score": _clamp(score), "detail": detail,
            "defects": defects, "soft": soft}


def _extract_svg_text(svg_path: Path) -> str:
    """Extract visible text from SVG <title>, <desc>, and <text> elements."""
    try:
        raw = svg_path.read_text(encoding="utf-8", errors="ignore")
        root = ET.fromstring(raw)
    except (OSError, ET.ParseError):
        return ""
    parts: list[str] = []
    for elem in root.iter():
        tag = elem.tag.rsplit("}", 1)[-1].lower()
        if tag in ("title", "desc", "text"):
            txt = " ".join("".join(elem.itertext()).split())
            if txt:
                parts.append(txt)
    return " ".join(parts)


def _resolve_svg_for_image(src_path: str, workspace: Path, target_rel: str) -> Path | None:
    """Resolve a local markdown image path to an SVG file (direct or PNG sibling)."""
    low = src_path.lower()
    if low.startswith(("http://", "https://", "data:")):
        return None
    clean = src_path.split("#", 1)[0].split("?", 1)[0].strip()
    if not clean:
        return None
    doc_dir = (workspace / target_rel).parent if target_rel else workspace
    cand = (doc_dir / clean).resolve()
    if not cand.exists():
        cand = (workspace / clean).resolve()
    if cand.suffix.lower() == ".svg" and cand.is_file():
        return cand
    if cand.suffix.lower() == ".png":
        sib = cand.with_suffix(".svg")
        if sib.is_file():
            return sib
    return None


def _scan_phrase_groups(text: str) -> list[tuple[str, str]]:
    """Return (kind, phrase) hits across cliché, scaffolding, and internal jargon."""
    low = text.lower()
    hits: list[tuple[str, str]] = []
    for phrase in CLICHE_PHRASES:
        pat = re.compile(r"\b" + re.escape(phrase) + r"\b", re.IGNORECASE)
        for _ in pat.finditer(low):
            hits.append(("cliché", phrase))
    for phrase in LLM_SCAFFOLD_PHRASES:
        pat = re.compile(re.escape(phrase).replace("'", "['’]"), re.IGNORECASE)
        for _ in pat.finditer(low):
            hits.append(("scaffolding", phrase))
    for phrase in INTERNAL_JARGON_PHRASES:
        pat = re.compile(r"\b" + re.escape(phrase) + r"\b", re.IGNORECASE)
        for _ in pat.finditer(low):
            hits.append(("internal/AI-slop", phrase))
    return hits


def axis_voice(doc: Doc, *, workspace: Path | None = None, target_rel: str = "") -> dict[str, Any]:
    """Human, not machine: few clichés, no em-dash flood, no over-leaned tic."""
    defects: list[str] = []
    soft: list[str] = []
    low = doc.prose_text.lower()

    cliche_hits: list[str] = []
    for phrase in CLICHE_PHRASES:
        pat = re.compile(r"\b" + re.escape(phrase) + r"\b", re.IGNORECASE)
        for _ in pat.finditer(low):
            cliche_hits.append(phrase)
    for ph in cliche_hits:
        defects.append(f"cliché / AI-tell phrase: “{ph}”")

    # Formulaic LLM scaffolding — empty framing a machine reaches for. HARD.
    scaffold_hits: list[str] = []
    for phrase in LLM_SCAFFOLD_PHRASES:
        # Apostrophe-tolerant: match both "here's" and a curly-quote "here’s".
        pat = re.compile(re.escape(phrase).replace("'", "['’]"), re.IGNORECASE)
        for _ in pat.finditer(low):
            scaffold_hits.append(phrase)
    for ph in scaffold_hits:
        defects.append(f"LLM scaffolding phrase: “{ph}” (empty framing — cut or say it plainly)")

    # Internal harness jargon / AI-slop phrasing in prose. HARD.
    jargon_hits: list[str] = []
    for phrase in INTERNAL_JARGON_PHRASES:
        pat = re.compile(r"\b" + re.escape(phrase) + r"\b", re.IGNORECASE)
        for _ in pat.finditer(low):
            jargon_hits.append(phrase)
    for ph in jargon_hits:
        defects.append(f"internal/AI-slop phrase: “{ph}”")

    # Image alt-text and linked SVG graphics. HARD.
    alt_hits = 0
    graphic_hits = 0
    seen_svgs: set[Path] = set()
    for alt_text, src_path in doc.images:
        for kind, ph in _scan_phrase_groups(alt_text):
            alt_hits += 1
            defects.append(f"image alt: {kind} “{ph}”")
        if workspace is not None:
            svg_path = _resolve_svg_for_image(src_path, workspace, target_rel)
            if svg_path is not None and svg_path not in seen_svgs:
                seen_svgs.add(svg_path)
                svg_text = _extract_svg_text(svg_path)
                if svg_text:
                    try:
                        rel_svg = svg_path.relative_to(workspace.resolve()).as_posix()
                    except ValueError:
                        rel_svg = str(svg_path)
                    for kind, ph in _scan_phrase_groups(svg_text):
                        graphic_hits += 1
                        defects.append(f"graphic ({rel_svg}): {kind} “{ph}”")

    # Em-dash flood. A generous budget scaled to length; each dash past it is one
    # debt unit, capped so this single device can't dominate the whole score.
    n_dash = doc.prose_text.count("—")
    budget = max(2, int(doc.prose_words * EMDASH_PER_100W_BUDGET / 100))
    over = max(0, n_dash - budget)
    capped = min(EMDASH_DEFECT_CAP, over)
    for _ in range(capped):
        defects.append("em-dash past budget (reads machine-generated — vary the punctuation)")
    if over > capped:
        soft.append(f"{over - capped} further em-dashes past budget (capped at {EMDASH_DEFECT_CAP})")

    # The contrast frame, both forward ("not X, it's Y") and reversed ("X, not Y").
    # A couple is good rhetoric; a habit is a tic. Both forms share one budget.
    notxy = len(_NOT_X_Y_RE.findall(doc.prose_text)) + len(_X_NOT_Y_RE.findall(doc.prose_text))
    for _ in range(max(0, notxy - NOT_X_BUT_Y_BUDGET)):
        defects.append("over-leaned 'not X / X, not Y' contrast frame (vary the sentence shape)")

    # HARD (v2): bold-emphasis flood. A little bold guides a skimmer's eye; bolding
    # a phrase in nearly every sentence is a machine tic that stops guiding anything
    # and reads generated. Each span past a generous budget is one debt unit, capped
    # so this single device can't dominate the axis (mirrors the em-dash cap).
    bold_spans = len(_BOLD_RE.findall(doc.text))
    bold_budget = max(6, int(doc.prose_words * BOLD_PER_100W_BUDGET / 100))
    bold_over = max(0, bold_spans - bold_budget)
    bold_debt = min(BOLD_DEFECT_CAP, bold_over)
    for _ in range(bold_debt):
        defects.append(f"bold-emphasis past budget ({bold_spans} spans, budget {bold_budget}) — "
                       f"a phrase bolded in nearly every line reads machine-generated; cut to the "
                       f"few that truly guide the eye")
    if bold_over > bold_debt:
        soft.append(f"{bold_over - bold_debt} further bold spans past budget (capped at {BOLD_DEFECT_CAP})")

    # v3 HARD: inline code / backtick soup (>= 6 inline code spans in a prose sentence).
    code_soup = 0
    for _ln, raw_block in doc.raw_prose_blocks:
        for raw_sent in _split_sentences(raw_block):
            n_code = len(_INLINE_CODE_RE.findall(raw_sent))
            if n_code >= INLINE_CODE_SOUP_THRESHOLD:
                code_soup += 1
                defects.append(
                    f"inline-code soup ({n_code} code spans in one sentence): “{_snip(_strip_inline(raw_sent))}”"
                )

    # SOFT: hedging density.
    hedges = sum(len(re.findall(r"\b" + re.escape(h) + r"\b", low)) for h in HEDGE_WORDS)
    if hedges > max(2, doc.prose_words // 400):
        soft.append(f"{hedges} hedging/filler phrases (trim for a confident voice)")

    # SOFT: sentence-length monotony — too little variety reads robotic.
    lens = [_wordcount(s) for s in doc.sentences if _wordcount(s) > 0]
    if len(lens) >= 6 and pstdev(lens) < 5:
        soft.append(f"low sentence-length variety (σ={pstdev(lens):.1f}) — monotone rhythm")

    # SOFT: does it address the reader at all? Early adopters like "you".
    if doc.prose_words > 200 and not re.search(r"\byou(r|'ll|'re|'ve)?\b", low):
        soft.append("never addresses the reader directly ('you') in a 200+ word doc")

    score = 100.0
    score -= 2 * len(cliche_hits)
    score -= 2 * len(scaffold_hits)
    score -= 2 * len(jargon_hits)
    score -= 2 * alt_hits
    score -= 2 * graphic_hits
    score -= 1.5 * capped
    score -= 4 * max(0, notxy - NOT_X_BUT_Y_BUDGET)
    score -= 1.7 * bold_debt
    score -= min(16, 3 * code_soup)
    score -= 3 * len(soft)
    detail = (f"{len(cliche_hits)} cliché · {len(scaffold_hits)} scaffold · "
              f"{n_dash} em-dashes (budget {budget}) · {notxy} contrast-frame · "
              f"{bold_spans} bold (budget {bold_budget}) · {code_soup} code-soup · {hedges} hedges")
    if jargon_hits or alt_hits or graphic_hits:
        detail += f" · {len(jargon_hits)} jargon · {alt_hits} alt · {graphic_hits} graphic"
    return {"axis": "voice", "score": _clamp(score), "detail": detail,
            "defects": defects, "soft": soft}


def axis_scannability(doc: Doc) -> dict[str, Any]:
    """A skimmer — human or answer-engine — can lift the answer without reading."""
    defects: list[str] = []
    soft: list[str] = []
    score = 100.0

    # Wall-of-text paragraphs: a skimmer bounces off these. Each is HARD. A genuine
    # multi-item list is exempt — its bullets ARE the skim structure.
    walls = 0
    for ln, block in doc.prose_blocks:
        if ln in doc.list_blocks:
            continue
        w = _wordcount(block)
        if w > PARA_WALL_WORDS:
            walls += 1
            defects.append(f"wall-of-text paragraph (line {ln}, {w} words) — break it up")
    score -= min(54, 8 * walls)

    # v3 HARD: visual-break drought (>= 220 consecutive prose words across adjacent
    # paragraphs without heading, list, table, blockquote, hr, or code block).
    droughts = 0
    run_words = 0
    run_start = 0
    for ln, raw, kind in doc.lines:
        if kind == "prose":
            if run_words == 0:
                run_start = ln
            run_words += _wordcount(_strip_inline(raw))
        elif kind in ("blank", "comment", "frontmatter", "script"):
            continue
        else:
            if run_words >= VISUAL_BREAK_DROUGHT_WORDS:
                droughts += 1
                defects.append(
                    f"visual-break drought (line {run_start}, {run_words} consecutive prose words "
                    f"without heading/list/table/code/quote)"
                )
            run_words = 0
    if run_words >= VISUAL_BREAK_DROUGHT_WORDS:
        droughts += 1
        defects.append(
            f"visual-break drought (line {run_start}, {run_words} consecutive prose words "
            f"without heading/list/table/code/quote)"
        )
    score -= min(24, 8 * droughts)

    # v3 HARD: ungrouped giant list (>= 12 consecutive flat list items without
    # heading, paragraph break, or sub-grouping).
    giant_lists = 0
    flat_items = 0
    list_start = 0
    for ln, raw, kind in doc.lines:
        if kind == "list":
            indent = len(raw) - len(raw.lstrip())
            if indent >= 2:
                flat_items = 0
                continue
            if flat_items == 0:
                list_start = ln
            flat_items += 1
        elif kind in ("blank", "comment", "frontmatter", "script"):
            continue
        else:
            if flat_items >= GIANT_LIST_ITEMS:
                giant_lists += 1
                defects.append(
                    f"ungrouped giant list (line {list_start}, {flat_items} flat items >= {GIANT_LIST_ITEMS} "
                    f"— group under H3s or a table)"
                )
            flat_items = 0
    if flat_items >= GIANT_LIST_ITEMS:
        giant_lists += 1
        defects.append(
            f"ungrouped giant list (line {list_start}, {flat_items} flat items >= {GIANT_LIST_ITEMS} "
            f"— group under H3s or a table)"
        )
    score -= min(20, 6 * giant_lists)

    # v3 SOFT: wide or dense markdown table (> 6 columns or any cell > 40 words).
    tbl_start = 0
    tbl_max_cols = 0
    tbl_max_cell = 0
    for ln, raw, kind in doc.lines:
        if kind == "table":
            if tbl_start == 0:
                tbl_start = ln
                tbl_max_cols = 0
                tbl_max_cell = 0
            cells = [c.strip() for c in raw.strip().strip("|").split("|")]
            if cells and all(re.fullmatch(r":?-{2,}:?", c) for c in cells if c):
                continue
            tbl_max_cols = max(tbl_max_cols, len(cells))
            for c in cells:
                tbl_max_cell = max(tbl_max_cell, _wordcount(_strip_inline(c)))
        else:
            if tbl_start:
                if tbl_max_cols > WIDE_TABLE_COLS or tbl_max_cell > DENSE_TABLE_CELL_WORDS:
                    soft.append(
                        f"wide/dense table (line {tbl_start}: {tbl_max_cols} cols, "
                        f"max {tbl_max_cell} words/cell)"
                    )
                    score -= 5
                tbl_start = 0
    if tbl_start and (tbl_max_cols > WIDE_TABLE_COLS or tbl_max_cell > DENSE_TABLE_CELL_WORDS):
        soft.append(
            f"wide/dense table (line {tbl_start}: {tbl_max_cols} cols, "
            f"max {tbl_max_cell} words/cell)"
        )
        score -= 5

    # Heading cadence: a long doc needs section anchors a skimmer can jump between.
    n_content = len(doc.content)
    n_head = len(doc.headings)
    if n_content > 40 and n_head < max(3, n_content // 40):
        soft.append(f"sparse headings ({n_head} for {n_content} content lines) — hard to skim")
        score -= 10

    # Structured affordances: tables and lists let a skimmer (and an LLM) lift
    # structure. Their total absence in a long doc is a soft nudge.
    has_table = any(k == "table" for _, _, k in doc.lines)
    has_list = any(k == "list" for _, _, k in doc.lines)
    if n_content > 40 and not (has_table or has_list):
        soft.append("no tables or lists — nothing for a skimmer to lift")
        score -= 8

    # Name-casing consistency: an answer engine keys off a consistent entity name.
    name_variants = set(re.findall(r"\b(fak|Fak|FAK)\b", doc.prose_text))
    if len(name_variants) > 1:
        soft.append(f"inconsistent product-name casing in prose: {sorted(name_variants)}")
        score -= 6

    detail = (f"{walls} wall(s) · {droughts} drought(s) · {giant_lists} giant-list(s) · "
              f"{n_head} headings / {n_content} content lines · tables={has_table} lists={has_list}")
    return {"axis": "scannability", "score": _clamp(score), "detail": detail,
            "defects": defects, "soft": soft}


def axis_organization(doc: Doc, *, profile: str = "frontdoor") -> dict[str, Any]:
    """One title, a clean heading hierarchy, balanced sections, a sensible arc."""
    cfg = PROFILES.get(profile, PROFILES["frontdoor"])
    anchor_max = cfg["anchor_max_content"]

    defects: list[str] = []
    soft: list[str] = []
    score = 100.0

    h1s = [h for h in doc.headings if h[0] == 1]
    if len(h1s) == 0:
        defects.append("no H1 title (a '# Title' line)")
        score -= 25
    elif len(h1s) > 1:
        defects.append(f"{len(h1s)} H1 titles (expected exactly one)")
        score -= 12

    # Heading-level skips (e.g. an H2 jumping straight to an H4). Each is HARD —
    # it breaks a generated table of contents and a skimmer's mental outline.
    skips = 0
    prev = 0
    for level, txt, ln in doc.headings:
        if prev and level > prev + 1:
            skips += 1
            defects.append(f"skipped heading level (H{prev}→H{level}) at line {ln}: “{_snip(txt, 40)}”")
        prev = level
    score -= min(24, 12 * skips)

    # Unanchored lead (v2): content lines before the first H2 section anchor. A
    # long opener with no heading to jump to leaves a skimmer's outline blank until
    # deep in the page — a real organization defect, distinct from the prose-density
    # one the priority axis catches. HARD past the budget.
    h2_lines = [ln for lvl, _t, ln in doc.headings if lvl == 2]
    if h2_lines:
        before_first_h2 = sum(1 for ln, _r, _k in doc.content if ln < min(h2_lines))
        if before_first_h2 > anchor_max:
            defects.append(f"unanchored lead: {before_first_h2} content lines before the first H2 "
                           f"section anchor (> {anchor_max}) — a skimmer's outline is blank "
                           f"until deep in; add an early anchor or lift a section up")
            score -= 16

    # v3 HARD: monolith H2 sections (> 900 prose words and 0 H3 subdivisions)
    # and stub H2 sections (< 12 prose words and no list/table/code/link).
    monoliths = stubs = 0
    h2_headings = [(txt, ln) for lvl, txt, ln in doc.headings if lvl == 2]
    max_line = (doc.lines[-1][0] + 1) if doc.lines else 1
    for idx, (h2_title, h2_ln) in enumerate(h2_headings):
        next_bound = max_line
        for lvl, _t, h_ln in doc.headings:
            if h_ln > h2_ln and lvl <= 2:
                next_bound = h_ln
                break
        has_h3 = any(lvl == 3 and h2_ln < h_ln < next_bound for lvl, _t, h_ln in doc.headings)
        sec_words = sum(
            _wordcount(block)
            for bln, block in doc.prose_blocks
            if h2_ln < bln < next_bound
        )
        if not has_h3 and sec_words > MONOLITH_SECTION_WORDS:
            monoliths += 1
            defects.append(
                f"monolith H2 section (line {h2_ln}, “{_snip(h2_title, 40)}”, "
                f"{sec_words} prose words with 0 H3 subdivisions)"
            )
        has_struct_or_link = any(
            (kind in ("list", "table", "code") or (kind not in ("comment", "frontmatter", "script") and _LINK_RE.search(raw)))
            for ln, raw, kind in doc.lines
            if h2_ln < ln < next_bound
        )
        if sec_words < STUB_SECTION_WORDS and not has_struct_or_link:
            stubs += 1
            defects.append(
                f"stub H2 section (line {h2_ln}, “{_snip(h2_title, 40)}”, "
                f"{sec_words} prose words and no list/table/code/link)"
            )
    score -= min(24, 8 * monoliths)
    score -= min(20, 6 * stubs)

    # Duplicate heading text — confuses navigation and anchors. SOFT.
    titles = [t.lower() for _, t, _ in doc.headings]
    dups = sorted({t for t in titles if titles.count(t) > 1})
    if dups:
        soft.append(f"duplicate heading text: {dups[:3]}")
        score -= 5

    # Section balance: one H2 section dwarfing the rest reads lopsided. SOFT.
    dominance = _section_dominance(doc)
    if dominance > 0.45:
        soft.append(f"one section holds {dominance:.0%} of the body (lopsided)")
        score -= 6

    detail = (f"{len(h1s)} H1 · {len(doc.headings)} headings · {skips} level-skip(s) · "
              f"{monoliths} monolith(s) · {stubs} stub(s) · max-section {dominance:.0%}")
    return {"axis": "organization", "score": _clamp(score), "detail": detail,
            "defects": defects, "soft": soft}


# ---------------------------------------------------------------------------
# Small structural helpers
# ---------------------------------------------------------------------------

def _early_blockquote(doc: Doc) -> bool:
    """A blockquote summary in the first ~12 content lines (the llms.txt pattern)."""
    for ln, _raw, kind in doc.content[:12]:
        if kind == "quote":
            return True
    return False


def _first_action_content_index(doc: Doc) -> int | None:
    """Content-line index (1-based over content lines) of the first paste-able
    command or 'try it' link — whichever comes first. None if neither exists."""
    cmd_lines = {ln for ln, raw, kind in doc.lines if kind == "code" and _CMD_RE.match(raw)}
    for idx, (ln, raw, _kind) in enumerate(doc.content, 1):
        if _TRY_RE.search(raw) and _LINK_RE.search(raw):
            return idx
    # No try-link: fall back to the first command's *position* relative to content.
    if cmd_lines:
        first_cmd = min(cmd_lines)
        before = sum(1 for ln, _r, _k in doc.content if ln < first_cmd)
        return before + 1
    return None


def _words_before_first_break(doc: Doc) -> int:
    """Prose words before the first heading after the H1 (the opening 'fold')."""
    seen_h1 = False
    total = 0
    for lineno, raw, kind in doc.lines:
        if kind == "heading":
            level = len(raw.strip().split(" ", 1)[0])
            if level == 1 and not seen_h1:
                seen_h1 = True
                continue
            if seen_h1:
                break
        if seen_h1 and kind in ("prose", "list", "quote"):
            total += _wordcount(_strip_inline(raw))
    return total


def _section_dominance(doc: Doc) -> float:
    """Fraction of body prose-words held by the single largest H2 section."""
    if not doc.headings:
        return 0.0
    # Map each prose block to the most recent H2-or-deeper heading line.
    h_lines = sorted(ln for lvl, _t, ln in doc.headings if lvl >= 2)
    if not h_lines:
        return 0.0
    sizes: dict[int, int] = {ln: 0 for ln in h_lines}
    for bln, block in doc.prose_blocks:
        owner = max((ln for ln in h_lines if ln < bln), default=None)
        if owner is not None:
            sizes[owner] += _wordcount(block)
    total = sum(sizes.values())
    return (max(sizes.values()) / total) if total else 0.0


# ---------------------------------------------------------------------------
# Fold: axes -> composite score, grade, appeal-debt, control-pane payload
# ---------------------------------------------------------------------------

def grade_letter(score: float) -> str:
    if score >= 90:
        return "A"
    if score >= 80:
        return "B"
    if score >= 70:
        return "C"
    if score >= 60:
        return "D"
    return "F"


def score_doc(text: str, target_rel: str, *, workspace: Path | None = None,
              profile: str | None = None) -> dict[str, Any]:
    doc = parse(text)
    resolved_profile = profile or detect_profile(target_rel)
    axes = [
        axis_clarity(doc),
        axis_priority(doc, profile=resolved_profile),
        axis_voice(doc, workspace=workspace, target_rel=target_rel),
        axis_scannability(doc),
        axis_organization(doc, profile=resolved_profile),
    ]
    by_name = {a["axis"]: a for a in axes}
    composite = sum(AXIS_WEIGHTS[name] * by_name[name]["score"] for name in AXIS_WEIGHTS)
    defects = [f"{a['axis']}: {d}" for a in axes for d in a["defects"]]
    soft = [f"{a['axis']}: {s}" for a in axes for s in a["soft"]]
    return {
        "path": target_rel,
        "profile": resolved_profile,
        "appeal_score": round(composite, 1),
        "grade": grade_letter(composite),
        "appeal_debt": len(defects),
        "axes": {a["axis"]: a["score"] for a in axes},
        "axis_detail": {a["axis"]: a["detail"] for a in axes},
        "axis_debt": {a["axis"]: len(a["defects"]) for a in axes},
        "defects": defects,
        "soft": soft,
        "stats": {
            "sentences": len(doc.sentences),
            "prose_words": doc.prose_words,
            "headings": len(doc.headings),
            "prose_blocks": len(doc.prose_blocks),
        },
    }


def build_payload(*, workspace: str, target_rel: str, doc: dict[str, Any] | None,
                  error: str | None = None) -> dict[str, Any]:
    if error or doc is None:
        return {
            "schema": SCHEMA, "ok": False, "verdict": "AUDIT_ERROR",
            "finding": "tooling_error", "reason": error or "no document scored",
            "next_action": "fix the target read (run from repo ROOT), then re-run",
            "workspace": workspace, "target": target_rel, "doc": doc,
        }
    debt = doc["appeal_debt"]
    score = doc["appeal_score"]
    grade = doc["grade"]
    if debt == 0:
        ok, verdict, finding = True, "OK", "appeal_clean"
        reason = f"{target_rel}: {score}/100 ({grade}), zero appeal-debt — prose lands"
        next_action = "no required edit; re-run after the next front-page change"
    else:
        ok, verdict, finding = False, "ACTION", "appeal_debt"
        worst_axis = min(doc["axes"], key=lambda a: doc["axes"][a])
        reason = (f"{target_rel}: {score}/100 ({grade}), {debt} unit(s) of appeal-debt; "
                  f"weakest axis: {worst_axis} ({doc['axes'][worst_axis]}/100)")
        next_action = ("retire appeal-debt worst-axis-first (see doc.defects): split overlong "
                       "sentences, cut clichés/em-dashes, add a crisp one-liner + TL;DR, break "
                       "walls of text; re-run to prove the drop")
    return {
        "schema": SCHEMA, "ok": ok, "verdict": verdict, "finding": finding,
        "reason": reason, "next_action": next_action,
        "workspace": workspace, "target": target_rel, "doc": doc,
    }


# ---------------------------------------------------------------------------
# Wiring + CLI
# ---------------------------------------------------------------------------

def repo_root(start: Path | None = None) -> Path:
    here = (start or Path(__file__)).resolve()
    return here.parent.parent


def collect(workspace: Path, target_rel: str = DEFAULT_TARGET_REL,
            *, profile: str | None = None) -> dict[str, Any]:
    root = workspace.resolve()
    target = root / target_rel
    try:
        text = target.read_text(encoding="utf-8")
    except OSError as exc:
        return build_payload(workspace=str(root), target_rel=target_rel, doc=None,
                             error=f"cannot read {target_rel}: {exc}")
    return build_payload(workspace=str(root), target_rel=target_rel,
                         doc=score_doc(text, target_rel, workspace=root, profile=profile))


def _corpus_doc_list() -> list[str]:
    try:
        from docs_scorecard import CORE_DOCS as manifest  # type: ignore[import-not-found]
    except ImportError:
        manifest = _FALLBACK_CORE_DOCS
    return [d for d in manifest if d not in CORPUS_EXCLUDE]


def collect_corpus(workspace: Path, *, profile: str | None = None) -> dict[str, Any]:
    root = workspace.resolve()
    docs: list[dict[str, Any]] = []
    for rel in _corpus_doc_list():
        target = root / rel
        if not target.is_file():
            continue
        try:
            text = target.read_text(encoding="utf-8")
        except OSError:
            continue
        docs.append(score_doc(text, rel, workspace=root, profile=profile))
    total_debt = sum(d["appeal_debt"] for d in docs)
    corpus_score = round(sum(d["appeal_score"] for d in docs) / len(docs), 1) if docs else 0.0
    return {
        "schema": CORPUS_SCHEMA,
        "ok": total_debt == 0,
        "corpus_score": corpus_score,
        "total_debt": total_debt,
        "n_docs": len(docs),
        "workspace": str(root),
        "docs": docs,
    }


def render_corpus(payload: dict[str, Any]) -> str:
    docs = payload.get("docs", [])
    lines = [
        f"doc-appeal corpus: {payload.get('n_docs', 0)} docs · "
        f"CORPUS {payload.get('corpus_score', 0.0)}/100 ({grade_letter(payload.get('corpus_score', 0.0))}) · "
        f"TOTAL-DEBT {payload.get('total_debt', 0)}",
        "",
        f"  {'doc':<48} {'profile':<10} {'score':>5}  {'gr':<2} {'debt':>4}  weakest",
    ]
    for d in sorted(docs, key=lambda x: (-x["appeal_debt"], x["appeal_score"])):
        weakest = min(d["axes"], key=lambda a: d["axes"][a]) if d.get("axes") else "-"
        lines.append(
            f"  {d['path']:<48} {d.get('profile', 'frontdoor'):<10} "
            f"{d['appeal_score']:>5}  {d['grade']:<2} {d['appeal_debt']:>4}  "
            f"{weakest} ({d['axes'].get(weakest, 0)})"
        )
    return "\n".join(lines)


def render(payload: dict[str, Any]) -> str:
    doc = payload.get("doc")
    if not doc:
        return f"doc-appeal: {payload.get('verdict')} — {payload.get('reason')}"
    lines = [
        f"doc-appeal scorecard: {payload.get('verdict')} ({payload.get('finding')})",
        f"  {payload.get('reason')}",
        "",
        (f"target: {doc['path']} · APPEAL {doc['appeal_score']}/100 ({doc['grade']}) "
         f"· APPEAL-DEBT {doc['appeal_debt']}"),
        "",
        "per-axis:",
        f"  {'score':>5} {'debt':>4}  axis           detail",
    ]
    for axis in AXIS_WEIGHTS:
        lines.append(f"  {doc['axes'][axis]:>5} {doc['axis_debt'][axis]:>4}  "
                     f"{axis:<14} {doc['axis_detail'][axis]}")
    lines.append("")
    lines.append(f"next: {payload.get('next_action')}")
    if doc["defects"]:
        lines.append("")
        lines.append("appeal-debt work-list:")
        for d in doc["defects"]:
            lines.append(f"  - {d}")
    if doc["soft"]:
        lines.append("")
        lines.append("soft signals (score only, not debt):")
        for s in doc["soft"]:
            lines.append(f"  · {s}")
    return "\n".join(lines)


def render_markdown(payload: dict[str, Any], *, stamp: str | None = None) -> str:
    doc = payload.get("doc") or {}
    out: list[str] = ["# Doc-appeal scorecard", ""]
    if stamp:
        out.append(f"<!-- doc-appeal-scorecard: {stamp} · target={doc.get('path')} "
                   f"· process: tools/doc_appeal_scorecard.py -->")
        out.append("")
    out.append("> The measuring stick for *prose that lands* — does an early adopter **get** it, "
               "**trust** it, and can they **try** it, fast? Five deterministic prose axes "
               "(clarity · priority · voice · scannability · organization), folded into an "
               "**appeal score** (0–100) and an **appeal-debt** integer (the count of concrete, "
               "re-derivable prose defects). Every number below is re-derived from disk by "
               "`tools/doc_appeal_scorecard.py` — no hand-entry. Drive appeal-debt toward zero to "
               "make \"more appealing\" provable.")
    out.append("")
    out.append("## Headline")
    out.append("")
    out.append("| Metric | Value |")
    out.append("|---|---|")
    out.append(f"| Target | `{doc.get('path')}` |")
    out.append(f"| **Appeal score** | **{doc.get('appeal_score')}/100 ({doc.get('grade')})** |")
    out.append(f"| **Appeal-debt (defects)** | **{doc.get('appeal_debt')}** |")
    st = doc.get("stats", {})
    out.append(f"| Prose | {st.get('sentences')} sentences · {st.get('prose_words')} words "
               f"· {st.get('headings')} headings |")
    out.append("")
    out.append("## Per-axis")
    out.append("")
    out.append("| Axis | Score | Debt | Detail |")
    out.append("|---|---:|---:|---|")
    for axis in AXIS_WEIGHTS:
        out.append(f"| {axis} | {doc.get('axes', {}).get(axis)} | "
                   f"{doc.get('axis_debt', {}).get(axis)} | {doc.get('axis_detail', {}).get(axis)} |")
    out.append("")
    out.append("## Appeal-debt work-list")
    out.append("")
    if doc.get("defects"):
        for d in doc["defects"]:
            out.append(f"- {d}")
    else:
        out.append("No appeal-debt: the prose lands. 🎉")
    out.append("")
    if doc.get("soft"):
        out.append("## Soft signals (score only, not debt)")
        out.append("")
        for s in doc["soft"]:
            out.append(f"- {s}")
        out.append("")
    return "\n".join(out)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Doc-appeal scorecard (read-only, advisory by default).")
    ap.add_argument("--workspace", default="", help="workspace root (default: repo root)")
    ap.add_argument("--target", default=DEFAULT_TARGET_REL,
                    help=f"doc to score, repo-relative (default: {DEFAULT_TARGET_REL})")
    ap.add_argument("--profile", choices=sorted(PROFILES), default=None,
                    help="scoring profile (default: auto-detected from target path)")
    ap.add_argument("--corpus", action="store_true",
                    help="score all human-facing prose docs in CORE_DOCS")
    ap.add_argument("--json", action="store_true", help="emit machine-readable JSON")
    ap.add_argument("--markdown", action="store_true", help="emit the snapshot markdown body")
    ap.add_argument("--stamp", default="", help="date stamp for the markdown header")
    ap.add_argument("--strict", action="store_true",
                    help="exit non-zero when appeal_debt > 0 (default: advisory exit 0)")
    args = ap.parse_args(argv)

    # Docs carry Unicode (×, —, ·); force UTF-8 stdout so a Windows cp1252 console
    # cannot crash the scorer on an em-dash.
    try:
        sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]
    except Exception:  # noqa: BLE001
        pass

    workspace = Path(args.workspace).resolve() if args.workspace else repo_root()
    if args.corpus:
        corpus_payload = collect_corpus(workspace, profile=args.profile)
        if args.json:
            print(json.dumps(corpus_payload, indent=2))
        else:
            print(render_corpus(corpus_payload))
        if args.strict:
            return 0 if corpus_payload.get("ok") else 1
        return 0

    payload = collect(workspace, target_rel=args.target, profile=args.profile)

    if args.json:
        print(json.dumps(payload, indent=2))
    elif args.markdown:
        print(render_markdown(payload, stamp=args.stamp or None))
    else:
        print(render(payload))

    if payload.get("verdict") == "AUDIT_ERROR":
        return 1
    if args.strict:
        return 0 if payload.get("ok") else 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
