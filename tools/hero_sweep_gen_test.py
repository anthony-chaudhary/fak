#!/usr/bin/env python3
"""Tests for the fak benchmark-sweep grid generator.

Doubles as a CI drift + honesty guard. Invariants: eight panels, Inkling-2-Mini
inference first, then serving and kernel axes, then a fence; every figure present
and commit-traced; every inference panel names a reference, and any fak-vs-fak bar
is a disclosed feature A/B ("best available comparison: ..."); a panel is barless
only when its data marks no record (``no_record``); callouts, titles and the SVG
carry no stamp strings; and the fence panel inverts the accent to the engine that
leads.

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

# Provenance stamps that must never sit in a callout, title, foot, or the SVG.
# Evidence and comparison disclosure is said in plain words instead (see
# BENCHMARK-GOVERNANCE.md, Evidence tiers and best available comparisons).
STAMP_STRINGS = ["no committed raw", "withdrawn", "struck", "not like-for-like", "(corrected", "corrected 2026"]
COMPARISON_LABEL = "best available comparison:"


def _svg():
    return gen.svg_sweep(DATA)


def _refs(p):
    return [b for b in p["bars"] if not b.get("subject")]


def test_well_formed_xml():
    minidom.parseString(_svg())


def test_eight_panels_inference_first_then_kernel_then_a_fence():
    assert len(DATA["panels"]) == 8
    pillars = [p["pillar"] for p in DATA["panels"]]
    assert pillars[0] == "INFERENCE" and pillars[-1] == "FENCE"
    assert {"INFERENCE", "SERVING", "FENCE"} <= set(pillars)
    assert all(p in gen.PILLAR for p in pillars)


def test_every_panel_and_bar_figure_renders():
    svg = _svg()
    for p in DATA["panels"]:
        assert p["name"] in svg
        for b in p["bars"]:
            assert b["label"] in svg, f"missing bar label {b['label']!r}"


def test_headline_figures_render():
    svg = _svg()
    for fig in ["1,190 tok/s", "283", "4.21× vs FP16 KV",
                "5,861 tok/s", "3,012", "2,145", "1.95× fork",
                "2.02 s", "3.72 s", "4.68 s", "2,017.61 vs 3,718.34 ms",
                "6,038 tok/s", "3,337", "1,966", "absolute tok/s, no ratio",
                "558.2", "555.1", "545.1", "tie, within 1%",
                "136.2 tok/s", "115.6", "1.18× spec on vs off",
                "59.3 tok/s", "48.3", "34.4", "FP8 KV, no ratio",
                "4.61 tok/s", "30.0 tok/s"]:
        assert fig in svg, f"missing headline figure {fig!r}"


def test_no_stamp_strings_in_callouts_titles_or_svg():
    svg = _svg()
    for p in DATA["panels"]:
        for field in ("name", "callout", "foot", "commit"):
            text = str(p.get(field, ""))
            for stamp in STAMP_STRINGS:
                assert stamp not in text, f"stamp {stamp!r} in {p['name']!r} {field}"
    for stamp in STAMP_STRINGS:
        assert stamp not in svg, f"stamp {stamp!r} rendered in the SVG"
    for stamp in STAMP_STRINGS:
        assert stamp not in DATA["title"] and stamp not in DATA["subtitle"]


def test_barless_panel_only_when_data_marks_no_record_or_mixed_result():
    for p in DATA["panels"]:
        if not p["bars"]:
            assert p.get("no_record") is True or p.get("mixed_result") is True, (
                f"{p['name']!r} has no bars but neither no_record nor mixed_result is set"
            )


def test_mixed_result_panel_is_not_accented_as_a_win():
    mixed = [p for p in DATA["panels"] if p.get("mixed_result")]
    assert len(mixed) == 1
    p = mixed[0]
    assert not any(b.get("subject") for b in p["bars"]), "a mixed result must not accent fak as the winner"
    assert "mixed" in p["callout"].lower()
    assert "1,505" in p["foot"] and "1,756" in p["foot"] and "6,038" in p["foot"]


def test_desc_names_the_figures_shown():
    svg = _svg()
    assert DATA["desc"].split(".")[0] in svg
    for fig in ["1,190", "283", "5,861", "3,012", "2.02 s", "3.72 s", "6,038", "3,337",
                "558.2", "555.1", "545.1", "136.2", "115.6", "59.3", "48.3", "4.61", "30.0"]:
        assert fig in DATA["desc"], f"desc does not name {fig!r}"
    for stamp in STAMP_STRINGS:
        assert stamp not in DATA["desc"]


def test_inference_panels_compare_against_another_engine_or_disclose_a_feature_ab():
    for p in DATA["panels"]:
        if p["pillar"] != "INFERENCE":
            continue
        refs = _refs(p)
        assert refs, p["name"]
        subj = [b for b in p["bars"] if b.get("subject")]
        assert len(subj) == 1 and subj[0]["who"].startswith("fak"), p["name"]
        for b in refs:
            if b["who"].startswith("fak"):
                # fak against fak is only honest as a disclosed feature A/B
                assert COMPARISON_LABEL in p["foot"], f"{p['name']!r}: fak-vs-fak bar without disclosure"


def test_panel_feet_fit_the_layout():
    for p in DATA["panels"]:
        lines = gen.wrap(str(p.get("foot", "")), gen.FOOT_WRAP)
        assert len(lines) <= gen.FOOT_MAX_LINES, f"{p['name']!r} foot wraps to {len(lines)} lines"
    assert len(gen.wrap(DATA["footer"], 168)) <= 3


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


def test_greedy_spec_decode_is_on_vs_off_without_fork_bars():
    spec = [p for p in DATA["panels"] if "spec" in p["name"].lower()]
    assert len(spec) == 1
    p = spec[0]
    assert "headline_id" not in p, "a readme sync-headlines run would overwrite this receipted value"
    assert not any("fork" in b["who"] for b in p["bars"])
    assert COMPARISON_LABEL in p["foot"] and "feature" in p["foot"]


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


def test_restored_panels_keep_their_disclosures():
    panels = {p["name"]: p for p in DATA["panels"]}
    w4a4 = panels["NVFP4 W4A4 prefill"]["foot"]
    assert "3,880" in w4a4 and "3,092" in w4a4 and "1.25×" in w4a4 and "one window" in w4a4
    http = panels["Concurrent HTTP prefill"]["foot"]
    assert "1,505" in http and "1,756" in http and "NOT_PASS" in http
    c16 = panels["C=16 batch decode"]["foot"]
    assert "f16" not in c16 and "19c562aa68" in c16
    assert COMPARISON_LABEL in panels["Greedy spec decode"]["foot"]
    assert COMPARISON_LABEL in panels["512k deep-KV decode"]["foot"]
