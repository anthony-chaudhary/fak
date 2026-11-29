#!/usr/bin/env python3
"""Font-discovery and text-measurement tests for the social preview renderer."""

import tempfile
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

import gen_social_preview as preview


def test_find_uses_candidate_order_within_font_directories():
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        (root / "second.ttf").write_bytes(b"font-placeholder")
        saved = preview.FONT_DIRS
        preview.FONT_DIRS = [td]
        try:
            assert preview._find(["first.ttf", "second.ttf"]) == str(root / "second.ttf")
            assert preview._find(["missing.ttf"]) is None
        finally:
            preview.FONT_DIRS = saved


def test_text_width_reports_real_layout_extent():
    image = Image.new("RGB", (200, 50))
    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default()
    assert preview.text_w(draw, "fak", font) > 0
    assert preview.text_w(draw, "fak fak", font) > preview.text_w(draw, "fak", font)



RETIRED_PHRASES = (
    "agent kernel",
    "default-deny",
    "bit-exact KV cache",
    "agent fleets",
    "v0.30",
    "tuned llama.cpp",
    "16K",
)


def test_gate_claim_is_marked_opt_in():
    # default posture is default_open; fail_closed is opt-in (README.md).
    text = " ".join(preview.card_lines())
    assert "writes blocked" not in text or "opt-in" in text


def test_card_copy_drops_retired_positioning():
    text = " ".join(preview.card_lines()).lower()
    for phrase in RETIRED_PHRASES:
        assert phrase.lower() not in text, phrase


def test_card_lines_fit_inside_padding():
    image = Image.new("RGB", (preview.W, preview.H))
    draw = ImageDraw.Draw(image)
    limit = preview.W - 2 * preview.PAD
    sizes = {preview.KICKER: (preview.MONO_CANDIDATES, preview.SIZE_KICKER)}
    for line in preview.SUBTITLE:
        sizes[line] = (preview.REG_CANDIDATES, preview.SIZE_SUB)
    for line in preview.FOOTER:
        sizes[line] = (preview.REG_CANDIDATES, preview.SIZE_FOOT)
    for line, (cands, size) in sizes.items():
        assert preview.text_w(draw, line, preview.font(cands, size)) <= limit, line
    pill_font = preview.font(preview.REG_CANDIDATES, preview.SIZE_PILL)
    row = sum(preview.text_w(draw, label, pill_font) + 56 for label, _ in preview.PILLS)
    row += 24 * (len(preview.PILLS) - 1)
    assert row <= limit
