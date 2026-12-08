#!/usr/bin/env python3
"""Tests for the fak benchmark-sweep grid generator.

Doubles as a CI drift + honesty guard. Invariants: eight panels, Inkling-2-Mini
inference first, then model-independent kernel axes, then a fence; every figure present and
commit-traced; every inference panel names a non-fak engine to beat (except the
opt-in spec panel, which is fak against its own default); and the fence panel
inverts the accent to the engine that leads.

Run:  python -m pytest tools/hero_sweep_gen_test.py
"""
from __future__ import annotations

import json
import os
import sys
import xml.dom.minidom as minidom

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)

import hero_sweep_gen as gen  # noqa: E402

DATA = json.load(open(os.path.join(HERE, "hero_sweep.data.json"), encoding="utf-8"))


def _svg():
    return gen.svg_sweep(DATA)


def test_well_formed_xml():
    minidom.parseString(_svg())


def test_eight_panels_inference_first_then_kernel_then_a_fence():
    assert len(DATA["panels"]) == 8
    pillars = [p["pillar"] for p in DATA["panels"]]
    assert pillars[0] == "INFERENCE" and pillars[-1] == "FENCE"
    assert {"INFERENCE", "SERVING", "FENCE"} <= set(pillars)
    assert all(p in gen.PILLAR for p in pillars)


def test_every_panel_and_headline_figure_renders():
    svg = _svg()
    for p in DATA["panels"]:
        assert p["name"] in svg
        for b in p["bars"]:
            assert b["label"] in svg, f"missing bar label {b['label']!r}"
    for fig in ["withdrawn · no committed raw", "5,861 tok/s", "3,012", "2,145",
                "2.02 s", "3.72 s", "4.68 s", "2,017.61 vs 3,718.34 ms",
                "944.5*", "555.1*", "545.1*",
                "136.4 tok/s", "116.2", "116.1", "no committed raw",
                "59.3 tok/s", "48.3", "34.4", "FP8 KV, no ratio",
                "4.61 tok/s", "30.0 tok/s"]:
        assert fig in svg, f"missing headline figure {fig!r}"


def test_desc_names_the_figures_shown():
    svg = _svg()
    assert DATA["desc"].split(".")[0] in svg
    for fig in ["withdrawn", "5,861", "3,012", "2.02 s", "3.72 s", "944.5", "555.1", "136.4", "116.2", "59.3", "48.3", "4.61", "30.0"]:
        assert fig in DATA["desc"]


def test_inference_panels_compare_against_another_engine():
    for p in DATA["panels"]:
        if p["pillar"] != "INFERENCE":
            continue
        if p.get("withdrawn"):
            # struck claim (no committed raw): the panel carries no bars and says so
            assert p["bars"] == [] and "withdrawn" in p["callout"], p["name"]
            continue
        refs = [b for b in p["bars"] if not b.get("subject")]
        assert refs, p["name"]
        assert all(not b["who"].startswith("fak") for b in refs), p["name"]
        subj = [b for b in p["bars"] if b.get("subject")][0]
        assert subj["who"] == "fak"


def test_fence_panel_inverts_accent_to_the_leader():
    fence = [p for p in DATA["panels"] if p.get("fence")]
    assert len(fence) == 1
    bars = fence[0]["bars"]
    fak = [b for b in bars if b["who"] == "fak"][0]
    leader = [b for b in bars if b.get("subject")][0]
    assert leader["who"] != "fak" and not fak.get("subject")
    assert leader["v"] > fak["v"]


def test_every_panel_carries_a_commit():
    svg = _svg()
    for p in DATA["panels"]:
        assert p.get("commit") and p["commit"] in svg


def test_greedy_spec_decode_panel_present():
    svg = _svg()
    assert "136.4 tok/s" in svg


def test_check_is_idempotent():
    assert gen.main(["--check"]) == 0


def test_png_text_chunk_roundtrip():
    import struct
    import zlib

    def chunk(ctype: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(ctype + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + ctype + data + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", 1, 1, 8, 2, 0, 0, 0)
    idat = zlib.compress(b"\x00\x00\x00\x00")
    minimal_png = gen.PNG_SIGNATURE + chunk(b"IHDR", ihdr) + chunk(b"IDAT", idat) + chunk(b"IEND", b"")
    stamped = gen.inject_png_text_chunk(minimal_png, gen.PNG_SVG_HASH_KEY, "deadbeef")
    assert gen.read_png_text_chunk(stamped, gen.PNG_SVG_HASH_KEY) == "deadbeef"
    restamped = gen.inject_png_text_chunk(stamped, gen.PNG_SVG_HASH_KEY, "cafebabe")
    assert gen.read_png_text_chunk(restamped, gen.PNG_SVG_HASH_KEY) == "cafebabe"


def test_check_fails_when_png_is_stale_or_unstamped(tmp_path, monkeypatch):
    import struct
    import zlib

    def chunk(ctype: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(ctype + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + ctype + data + struct.pack(">I", crc)

    data_copy = dict(DATA)
    data_copy["meta"] = dict(DATA["meta"], out_svg=str(tmp_path / "out.svg"))
    data_file = tmp_path / "data.json"
    data_file.write_text(json.dumps(data_copy), encoding="utf-8")

    svg_text = gen.svg_sweep(data_copy)
    (tmp_path / "out.svg").write_text(svg_text, encoding="utf-8", newline="\n")

    ihdr = struct.pack(">IIBBBBB", 1, 1, 8, 2, 0, 0, 0)
    idat = zlib.compress(b"\x00\x00\x00\x00")
    unstamped_png = gen.PNG_SIGNATURE + chunk(b"IHDR", ihdr) + chunk(b"IDAT", idat) + chunk(b"IEND", b"")
    (tmp_path / "out.png").write_bytes(unstamped_png)

    monkeypatch.setattr(gen, "ROOT", str(tmp_path))
    assert gen.main(["--data", str(data_file), "--check"]) == 1

    stamped_png = gen.inject_png_text_chunk(unstamped_png, gen.PNG_SVG_HASH_KEY, gen.svg_sha256(svg_text))
    (tmp_path / "out.png").write_bytes(stamped_png)
    assert gen.main(["--data", str(data_file), "--check"]) == 0
