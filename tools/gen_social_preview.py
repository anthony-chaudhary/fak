#!/usr/bin/env python3
"""Generate the repository social-preview / Open Graph card (1280x640 PNG).

This is the image GitHub shows when the repo link is shared on Twitter/X,
LinkedIn, Slack, Discord, etc. (Settings -> General -> Social preview), and the
`og:image` for the docs site. GitHub's recommended size is 1280x640 (2:1).

Run:  python tools/gen_social_preview.py
Out:  visuals/social-preview.png

Pure-Pillow (no SVG toolchain needed). Fonts: tries a few common families and
falls back to Pillow's bundled default so the script never hard-fails.
"""
from __future__ import annotations

import os
import sys

try:
    from PIL import Image, ImageDraw, ImageFont
except ImportError:  # pragma: no cover
    sys.exit("Pillow is required: pip install pillow")

W, H = 1280, 640
BG = (13, 17, 23)          # GitHub dark canvas
PANEL = (22, 27, 34)       # subtle inner panel
ACCENT = (88, 166, 255)    # GitHub blue
ACCENT2 = (63, 185, 80)    # GitHub green
FG = (230, 237, 243)       # near-white
MUTED = (139, 148, 158)    # gray

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.environ.get("SOCIAL_PREVIEW_OUT") or os.path.join(ROOT, "visuals", "social-preview.png")

FONT_DIRS = [
    r"C:\Windows\Fonts",
    "/usr/share/fonts",
    "/Library/Fonts",
    "/System/Library/Fonts",
]
BOLD_CANDIDATES = ["segoeuib.ttf", "arialbd.ttf", "DejaVuSans-Bold.ttf", "Arial Bold.ttf"]
REG_CANDIDATES = ["segoeui.ttf", "arial.ttf", "DejaVuSans.ttf", "Arial.ttf"]
MONO_CANDIDATES = ["consola.ttf", "DejaVuSansMono.ttf", "cour.ttf", "Menlo.ttc"]


def _find(cands):
    for d in FONT_DIRS:
        for c in cands:
            p = os.path.join(d, c)
            if os.path.exists(p):
                return p
    return None


def font(cands, size):
    p = _find(cands)
    try:
        return ImageFont.truetype(p, size) if p else ImageFont.load_default()
    except Exception:
        return ImageFont.load_default()


def text_w(draw, s, f):
    return draw.textbbox((0, 0), s, font=f)[2]


# Card copy. Every claim here must trace to README.md or a published benchmark
# receipt; tools/gen_social_preview_test.py guards retired phrasing and overflow.
KICKER = "a local coding runtime"
TITLE = "fak"
SUBTITLE = (
    "Run a coding model on your own computer,",
    "and route your agent through an opt-in read-only gate.",
)
PILLS = (
    ("fak up  ·  one-command local model", ACCENT),
    ("opt-in fail_closed  ·  writes blocked", ACCENT2),
)
FOOTER = (
    "1.84× lower median TTFT vs realugbun llama.cpp (RTX 5080, 4 concurrent, 2K prompt)",
    "Metal  ·  CUDA  ·  Vulkan  ·  CPU  ·  Go  ·  Apache-2.0",
    "github.com/anthony-chaudhary/fak",
)
PAD = 80
# Font sizes shared by main() and the fit test so they cannot drift.
SIZE_KICKER, SIZE_TITLE, SIZE_SUB, SIZE_PILL, SIZE_FOOT = 28, 96, 36, 30, 26


def card_lines():
    """Every text run drawn on the card, for tests and audits."""
    return [KICKER, TITLE, *SUBTITLE, *(label for label, _ in PILLS), *FOOTER]


def main():
    img = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(img)

    # Accent bar down the left edge.
    d.rectangle([0, 0, 12, H], fill=ACCENT)

    f_kicker = font(MONO_CANDIDATES, SIZE_KICKER)
    f_title = font(BOLD_CANDIDATES, SIZE_TITLE)
    f_sub = font(REG_CANDIDATES, SIZE_SUB)
    f_pill = font(REG_CANDIDATES, SIZE_PILL)
    f_foot = font(REG_CANDIDATES, SIZE_FOOT)

    pad = PAD
    y = 60

    d.text((pad, y), KICKER, font=f_kicker, fill=ACCENT)
    y += 52

    d.text((pad, y), TITLE, font=f_title, fill=FG)
    y += 118

    for line in SUBTITLE:
        d.text((pad, y), line, font=f_sub, fill=FG)
        y += 46
    y += 34

    px = pad
    for label, color in PILLS:
        tw = text_w(d, label, f_pill)
        box_w = tw + 56
        d.rounded_rectangle([px, y, px + box_w, y + 56], radius=28,
                            outline=color, width=2, fill=PANEL)
        d.text((px + 28, y + 11), label, font=f_pill, fill=color)
        px += box_w + 24
    y += 100

    d.text((pad, y), FOOTER[0], font=f_foot, fill=FG)
    y += 40
    for line in FOOTER[1:]:
        d.text((pad, y), line, font=f_foot, fill=MUTED)
        y += 36

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    img.save(OUT, "PNG")
    print(f"wrote {OUT} ({W}x{H})")


if __name__ == "__main__":
    main()
