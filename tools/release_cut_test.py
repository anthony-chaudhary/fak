#!/usr/bin/env python3
"""Tests for tools/release_cut.py."""
from __future__ import annotations

import importlib.util
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SCRIPT = ROOT / "tools" / "release_cut.py"


def load():
    spec = importlib.util.spec_from_file_location("release_cut", SCRIPT)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class ReleaseCutTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="release_cut_"))
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        self.old_env = {k: os.environ.get(k) for k in (
            "GIT_CONFIG_GLOBAL", "GIT_CONFIG_SYSTEM", "GIT_CONFIG_NOSYSTEM",
            "GIT_AUTHOR_NAME", "GIT_AUTHOR_EMAIL", "GIT_COMMITTER_NAME", "GIT_COMMITTER_EMAIL",
        )}
        os.environ.update({
            "GIT_CONFIG_GLOBAL": os.devnull,
            "GIT_CONFIG_SYSTEM": os.devnull,
            "GIT_CONFIG_NOSYSTEM": "1",
            "GIT_AUTHOR_NAME": "t",
            "GIT_AUTHOR_EMAIL": "t@example.com",
            "GIT_COMMITTER_NAME": "t",
            "GIT_COMMITTER_EMAIL": "t@example.com",
        })
        self.addCleanup(self._restore_env)

    def _restore_env(self) -> None:
        for key, value in self.old_env.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value

    def _git(self, root: Path, *args: str) -> str:
        proc = subprocess.run(["git", *args], cwd=root, check=True, capture_output=True, text=True)
        return proc.stdout.strip()

    def _write(self, path: Path, text: str) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")

    def _clone_with_upstream(self) -> tuple[Path, Path]:
        origin = self.tmp / "origin"
        origin.mkdir()
        self._git(origin, "init", "-b", "master")
        self._write(origin / "VERSION", "0.1.0\n")
        self._git(origin, "add", "VERSION")
        self._git(origin, "commit", "-m", "seed")
        clone = self.tmp / "clone"
        self._git(self.tmp, "clone", str(origin), str(clone))
        return origin, clone

    def test_paths_from_bump_report(self) -> None:
        rc = load()
        report = {
            "targets": {
                "version": {"path": "VERSION", "ok": True, "changed": True},
                "skip": {"path": "SKIP", "skipped": True},
            }
        }
        self.assertEqual(rc.paths_from_bump_report(report), ["VERSION"])

    def test_render_notes_groups_commit_subjects(self) -> None:
        rc = load()
        text = rc.render_notes(
            "0.23.0", date="2026-06-18", level="minor", themes=["tools"],
            headline="Useful release", commits=[
                {"subject": "feat(tools): add release cut (fak tools)"},
                {"subject": "fix(agent): repair adapter #42 (fak agent)"},
                {"subject": "docs(readme): explain releases (fak docs)"},
            ])
        self.assertIn("# fak v0.23.0: Useful release", text)
        self.assertIn("## What changed", text)
        self.assertIn("Add release cut.", text)
        self.assertIn("## Reliability and correctness", text)
        self.assertIn("Repair adapter.", text)
        self.assertIn("## Engineering quality and evidence", text)
        self.assertIn("Explain releases.", text)
        self.assertIn("## Upgrade", text)
        self.assertIn("## Release facts", text)
        self.assertNotIn("(fak tools)", text)
        self.assertNotIn("themes:", text)

    def test_render_notes_normalizes_unicode_subjects(self) -> None:
        rc = load()
        text = rc.render_notes(
            "0.23.0", date="2026-06-18", level="minor", themes=["tools"],
            headline="Minor release", commits=[{"subject": "feat(tools): worktree doctor — safe prune"}])
        self.assertIn("Worktree doctor - safe prune.", text)
        text.encode("ascii")

    def test_render_notes_preserves_generation_metadata(self) -> None:
        rc = load()
        text = rc.render_notes(
            "0.23.0", date="2026-06-18", level="minor", themes=["tools"],
            headline="Minor release", commits=[
                {"subject": "feat(tools): add generation preview", "generation": "gen/now"},
                {"subject": "fix(agent): preserve horizon", "body": "Generation: next"},
            ])
        self.assertIn("Add generation preview [gen/now].", text)
        self.assertIn("Preserve horizon [gen/next].", text)

    def test_render_notes_consolidates_repeated_cleaned_subjects(self) -> None:
        rc = load()
        commits = [
            {"subject": "fix(foo): add contract benchmarks (fak foo)"},
            {"subject": "fix(bar): add contract benchmarks (fak bar)"},
            {"subject": "fix(single): unique single item (fak single)"},
            {"subject": "fix: repeated no scope"},
            {"subject": "fix: repeated no scope"},
            {"subject": "merge: sync trunk with origin/main"},
            {"subject": "Merge remote-tracking branch 'origin/main'"},
        ] + [
            {"subject": f"fix(pkg{i}): wide coverage change (fak pkg{i})"}
            for i in range(8)
        ]
        text = rc.render_notes(
            "0.23.0", date="2026-06-18", level="minor", themes=["tools"],
            headline="Consolidated release", commits=commits)
        self.assertIn("- Add contract benchmarks (foo, bar).", text)
        self.assertEqual(text.count("- Add contract benchmarks (foo, bar)."), 1)
        self.assertNotIn("- Add contract benchmarks.\n", text)
        self.assertIn("- Unique single item.", text)
        self.assertIn("- Repeated no scope (2 occurrences).", text)
        self.assertIn("- Wide coverage change across 8 packages (pkg0, pkg1, pkg2, pkg3, pkg4, pkg5, ...).", text)
        self.assertNotIn("sync trunk with origin/main", text.lower())
        self.assertNotIn("remote-tracking", text.lower())

    def test_notes_quality_gate_rejects_public_leaks(self) -> None:
        rc = load()
        errors = rc.notes_quality_errors(
            "---\nthemes:\n- cmd\nAutomatic patch release cut from 3 commit(s).\n(fak cmd)", "0.31.0")
        self.assertTrue(any("H1" in error for error in errors))
        self.assertTrue(any("YAML" in error for error in errors))
        self.assertTrue(any("boilerplate" in error for error in errors))
        self.assertTrue(any("trailers" in error for error in errors))

    def test_render_notes_strips_private_provenance_trailers(self) -> None:
        rc = load()
        text = rc.render_notes(
            "0.64.0", date="2026-12-08", level="minor", themes=[],
            headline="Release", commits=[
                {"subject": "fix(audit): reap TTL-less leases (fak-private cifast-C13)"},
                {"subject": "chore(gates): retire python gates (cifast C1)"},
                {"subject": "feat(tools): add release preview (fak tools)"},
            ])
        self.assertNotIn("fak-private", text)
        self.assertNotIn("cifast", text.lower())
        self.assertNotIn("(fak tools)", text)
        self.assertIn("Reap TTL-less leases.", text)
        self.assertIn("Retire python gates.", text)
        self.assertEqual(rc.notes_quality_errors(text, "0.64.0"), [])

    def test_render_notes_reports_true_commit_count_not_sample_size(self) -> None:
        rc = load()
        sample = [{"subject": f"feat(pkg{i}): add item {i}"} for i in range(3)]
        text = rc.render_notes(
            "0.64.0", date="2026-12-08", level="minor", themes=[],
            headline=None, commits=sample, commit_count=416)
        self.assertIn("- Commit count: 416 (3 curated entries in the change list)", text)
        self.assertNotIn("- Commit count: 3\n", text)

    def test_render_notes_commit_count_defaults_to_sample_length(self) -> None:
        rc = load()
        sample = [{"subject": "feat(tools): add one"}, {"subject": "fix(tools): fix two"}]
        text = rc.render_notes(
            "0.64.0", date="2026-12-08", level="minor", themes=[],
            headline=None, commits=sample)
        self.assertIn("- Commit count: 2 (2 curated entries in the change list)", text)

    def test_notes_quality_gate_rejects_fak_private_and_cifast_trailers(self) -> None:
        rc = load()
        base = "# fak v0.64.0\n\n## Upgrade\n\n`0.64.0`\n"
        for leak in ("- Done thing (fak-private cifast-C13).", "- Done thing (cifast C1)."):
            errors = rc.notes_quality_errors(base + leak + "\n", "0.64.0")
            self.assertTrue(any("trailers" in error for error in errors), leak)

    def test_append_promotion_notes_records_source_range(self) -> None:
        rc = load()
        witness = rc.promotion_witness_from_env({
            "FAK_RELEASE_SOURCE_BRANCH": "dev",
            "FAK_RELEASE_SOURCE_SHA": "dev-source-sha",
            "FAK_RELEASE_TARGET_BRANCH": "main",
            "FAK_RELEASE_TARGET_SHA": "main-target-sha",
            "FAK_RELEASE_SOURCE_RANGE": "main-target-sha..dev-source-sha",
            "FAK_RELEASE_SOURCE_CI": "success",
        })
        text = rc.append_promotion_notes("base notes\n", witness)

        self.assertIn("## Promotion source", text)
        self.assertIn("- Source: dev dev-source-sha", text)
        self.assertIn("- Target before promotion: main main-target-sha", text)
        self.assertIn("- Promoted source range: main-target-sha..dev-source-sha", text)
        self.assertIn("- Source CI: success", text)

    def test_upstream_state_refuses_behind_branch_for_release_cut(self) -> None:
        rc = load()
        origin, clone = self._clone_with_upstream()
        self._write(origin / "remote.txt", "remote\n")
        self._git(origin, "add", "remote.txt")
        self._git(origin, "commit", "-m", "remote")
        self._git(clone, "fetch", "origin")

        state = rc.upstream_state(clone)
        self.assertEqual(state["state"], "behind")
        self.assertFalse(state["ok_for_release_cut"])
        self.assertEqual(state["behind"], 1)

    def test_upstream_state_allows_ahead_branch(self) -> None:
        rc = load()
        _origin, clone = self._clone_with_upstream()
        self._write(clone / "local.txt", "local\n")
        self._git(clone, "add", "local.txt")
        self._git(clone, "commit", "-m", "local")

        state = rc.upstream_state(clone)
        self.assertEqual(state["state"], "ahead")
        self.assertTrue(state["ok_for_release_cut"])
        self.assertEqual(state["ahead"], 1)

    def test_allow_hold_turns_decider_hold_into_noop_plan(self) -> None:
        rc = load()
        root = self.tmp / "holdrepo"
        root.mkdir()
        self._git(root, "init", "-b", "master")
        self._write(root / "VERSION", "0.1.0\n")
        tools = root / "tools"
        tools.mkdir()
        self._write(tools / "release_context.py", "import json; print(json.dumps({'commits_since_tag': []}))\n")
        self._write(tools / "release_decide.py", (
            "import json, sys\n"
            "print(json.dumps({'decision':'hold','reason':'nothing to ship','blockers':['NOTHING_TO_SHIP']}))\n"
            "sys.exit(2)\n"
        ))
        plan = rc.build_plan(
            root,
            version=None,
            level=None,
            themes=[],
            headline=None,
            date="2026-06-18",
            includes=[],
            force=False,
            allow_hold=True,
            limit_commits=20,
        )
        self.assertTrue(plan["ok"])
        self.assertTrue(plan["held"])
        self.assertEqual(plan["reason"], "nothing to ship")

    def test_require_ci_green_is_passed_to_decider(self) -> None:
        rc = load()
        root = self.tmp / "strictci"
        root.mkdir()
        self._git(root, "init", "-b", "master")
        self._write(root / "VERSION", "0.1.0\n")
        tools = root / "tools"
        tools.mkdir()
        self._write(tools / "release_context.py", (
            "import json\n"
            "print(json.dumps({'last_tag':'v0.1.0','latest_any_tag':'v0.1.0',"
            "'commits_since_tag':[{'subject':'feat(x): y'}]}))\n"
        ))
        self._write(tools / "release_decide.py", (
            "import json, pathlib, sys\n"
            "pathlib.Path('decider-argv.json').write_text(json.dumps(sys.argv), encoding='utf-8')\n"
            "print(json.dumps({'decision':'release','next_version':'0.2.0','level':'minor','themes':['x']}))\n"
        ))
        self._write(tools / "release_bump.py", (
            "import json, sys\n"
            "print(json.dumps({'targets': {'version': {'path': 'VERSION'}}}))\n"
        ))

        plan = rc.build_plan(
            root,
            version=None,
            level=None,
            themes=[],
            headline=None,
            date="2026-06-18",
            includes=[],
            force=False,
            allow_hold=False,
            limit_commits=20,
            require_ci_green=True,
        )

        self.assertTrue(plan["ok"])
        argv = json.loads((root / "decider-argv.json").read_text(encoding="utf-8"))
        self.assertIn("--require-ci-green", argv)

    def test_plan_and_cut_keep_curated_notes_and_reset_next_draft(self) -> None:
        rc = load()
        root = self.tmp / "dateprop"
        root.mkdir()
        self._git(root, "init", "-b", "master")
        self._write(root / "VERSION", "0.1.0\n")
        highlight = "Fak tries another server if the first one is busy."
        next_path = root / "docs/releases/NEXT.md"
        self._write(next_path, f"## Release highlights\n\n- {highlight}\n")
        tools = root / "tools"
        tools.mkdir()
        self._write(tools / "release_context.py", (
            "import json\n"
            "print(json.dumps({'last_tag':'v0.1.0','latest_any_tag':'v0.1.0',"
            "'commits_since_tag':[{'subject':'feat(x): y'}]}))\n"
        ))
        self._write(tools / "release_decide.py", (
            "import json\n"
            "print(json.dumps({'decision':'release','next_version':'0.2.0','level':'minor','themes':['x']}))\n"
        ))
        self._write(tools / "release_bump.py", (
            "import json, pathlib, sys\n"
            "log = pathlib.Path('../bump-argv.jsonl')\n"
            "old = log.read_text(encoding='utf-8') if log.exists() else ''\n"
            "log.write_text(old + json.dumps(sys.argv[1:]) + '\\n', encoding='utf-8')\n"
            "if '--dry-run' not in sys.argv:\n"
            "    pathlib.Path('VERSION').write_text(sys.argv[1] + '\\n', encoding='utf-8')\n"
            "print(json.dumps({'targets': {'version': {'path': 'VERSION', 'ok': True}}}))\n"
        ))
        self._write(tools / "release_lock.py", (
            "import json\n"
            "print(json.dumps({'ok': True}))\n"
        ))
        self._git(root, "add", "VERSION", "tools", "docs/releases/NEXT.md")
        self._git(root, "commit", "-m", "seed release helpers")

        plan = rc.build_plan(
            root,
            version=None,
            level=None,
            themes=[],
            headline=None,
            date="2026-09-08",
            includes=[],
            force=False,
            allow_hold=False,
            limit_commits=20,
        )
        self.assertTrue(plan["ok"], plan)
        self.assertIn(highlight, plan["notes_preview"])
        self.assertTrue(plan["notes_preview"].startswith("# fak v0.2.0\n"))

        result = rc.execute_plan(
            root,
            plan,
            includes=[],
            overwrite_notes=False,
            skip_dry_run=True,
            ttl=1800,
            allow_stale_upstream=False,
            lock_already_held=True,
        )
        self.assertTrue(result["ok"], result)
        published_draft = self._git(root, "show", "HEAD:docs/releases/v0.2.0.md")
        self.assertEqual(published_draft, plan["notes_preview"].strip())
        reset_draft = self._git(root, "show", "HEAD:docs/releases/NEXT.md")
        self.assertIn("## Release highlights", reset_draft)
        self.assertIn("`v0.2.0`", reset_draft)
        self.assertNotIn(highlight, reset_draft)
        bump_argv = [
            json.loads(line)
            for line in (self.tmp / "bump-argv.jsonl").read_text(encoding="utf-8").splitlines()
        ]
        self.assertEqual(bump_argv, [
            ["0.2.0", "--dry-run", "--date", "2026-09-08"],
            ["0.2.0", "--date", "2026-09-08"],
        ])


    def test_from_manifest_adds_structured_include_paths(self) -> None:
        rc = load()
        root = self.tmp / "manifestrepo"
        root.mkdir()
        self._git(root, "init", "-b", "master")
        self._write(root / "VERSION", "0.1.0\n")
        tools = root / "tools"
        tools.mkdir()
        self._write(tools / "release_context.py", (
            "import json\n"
            "print(json.dumps({'last_tag':'v0.1.0','latest_any_tag':'v0.1.0',"
            "'commits_since_tag':[{'subject':'feat(x): y'}]}))\n"
        ))
        self._write(tools / "release_decide.py", (
            "import json\n"
            "print(json.dumps({'decision':'release','next_version':'0.2.0','level':'minor','themes':['x']}))\n"
        ))
        self._write(tools / "release_bump.py", (
            "import json\n"
            "print(json.dumps({'targets': {'version': {'path': 'VERSION'}}}))\n"
        ))
        self._write(tools / "release_manifest.py", (
            "import json, sys\n"
            "print(json.dumps({'ok': True, 'staged_paths': ['feature.txt'],"
            "'auto_deferred_paths': ['screenshots/shot.png'],"
            "'producer': {'skill': 'dispatch', 'run_id': 'RID-1', 'packet_path': 'packet.md'},"
            "'commits_section_lines': ['- (P P1) abcdef0 feat: x']}))\n"
        ))
        manifest = root / "release-manifest.json"
        self._write(manifest, "{}\n")

        plan = rc.build_plan(
            root,
            version=None,
            level=None,
            themes=[],
            headline=None,
            date="2026-06-18",
            includes=[],
            from_manifest=str(manifest),
            force=False,
            allow_hold=False,
            limit_commits=20,
        )

        self.assertTrue(plan["ok"])
        self.assertIn("feature.txt", plan["include_paths"])
        self.assertIn("feature.txt", plan["paths"])
        self.assertIn("Release manifest", plan["notes_preview"])
        self.assertIn("RID-1", plan["notes_preview"])

    def test_execute_unwinds_own_release_commit_when_dry_run_fails(self) -> None:
        rc = load()
        root = self.tmp / "faildry"
        root.mkdir()
        self._git(root, "init", "-b", "master")
        self._write(root / "VERSION", "0.1.0\n")
        self._git(root, "add", "VERSION")
        self._git(root, "commit", "-m", "seed")
        tools = root / "tools"
        tools.mkdir()
        self._write(tools / "release_bump.py", (
            "import json, pathlib, sys\n"
            "pathlib.Path('VERSION').write_text(sys.argv[1] + '\\n', encoding='utf-8')\n"
            "print(json.dumps({'targets': {'version': {'path': 'VERSION', 'ok': True}}}))\n"
        ))
        self._write(tools / "release_lock.py", (
            "import json\n"
            "print(json.dumps({'ok': True, 'lock': {'owner': 'test'}}))\n"
        ))
        self._write(tools / "release_dry_run.py", (
            "import json, sys\n"
            "print(json.dumps({'ok': False, 'trailer': 'release-dry-run: FAIL'}))\n"
            "sys.exit(1)\n"
        ))
        self._git(root, "add", "tools")
        self._git(root, "commit", "-m", "test release helpers")
        seed = self._git(root, "rev-parse", "HEAD")
        plan = {
            "ok": True,
            "version": "0.2.0",
            "tag": "v0.2.0",
            "date": "2026-09-08",
            "headline": "failed dry run",
            "paths": ["VERSION", "docs/releases/v0.2.0.md"],
            "notes_file": "docs/releases/v0.2.0.md",
            "notes_preview": "release notes\n",
        }

        result = rc.execute_plan(
            root,
            plan,
            includes=[],
            overwrite_notes=False,
            skip_dry_run=False,
            ttl=1800,
            allow_stale_upstream=False,
        )

        self.assertFalse(result["ok"])
        self.assertEqual(result["aborted"], "release_dry_run failed on release commit")
        self.assertTrue(result["release_commit_unwind"]["ok"])
        self.assertIsNone(result["commit_sha"])
        self.assertEqual(self._git(root, "rev-parse", "HEAD"), seed)
        self.assertNotIn("v0.2.0: failed dry run", self._git(root, "log", "--oneline"))
        self.assertEqual((root / "VERSION").read_text(encoding="utf-8"), "0.2.0\n")

    def test_execute_uses_parent_release_lock_without_releasing_it(self) -> None:
        rc = load()
        root = self.tmp / "parentlock"
        root.mkdir()
        self._git(root, "init", "-b", "master")
        self._write(root / "VERSION", "0.1.0\n")
        self._git(root, "add", "VERSION")
        self._git(root, "commit", "-m", "seed")
        tools = root / "tools"
        tools.mkdir()
        self._write(tools / "release_bump.py", (
            "import json, pathlib, sys\n"
            "pathlib.Path('VERSION').write_text(sys.argv[1] + '\\n', encoding='utf-8')\n"
            "print(json.dumps({'targets': {'version': {'path': 'VERSION', 'ok': True}}}))\n"
        ))
        self._write(tools / "release_lock.py", (
            "import json, pathlib, sys\n"
            "cmd = sys.argv[1]\n"
            "p = pathlib.Path('lock.log')\n"
            "old = p.read_text(encoding='utf-8') if p.exists() else ''\n"
            "p.write_text(old + cmd + '\\n', encoding='utf-8')\n"
            "print(json.dumps({'ok': True, 'cmd': cmd}))\n"
        ))
        self._git(root, "add", "tools")
        self._git(root, "commit", "-m", "test release helpers")
        plan = {
            "ok": True,
            "version": "0.2.0",
            "tag": "v0.2.0",
            "date": "2026-09-08",
            "headline": "parent lock release",
            "paths": ["VERSION", "docs/releases/v0.2.0.md"],
            "notes_file": "docs/releases/v0.2.0.md",
            "notes_preview": "release notes\n",
        }

        result = rc.execute_plan(
            root,
            plan,
            includes=[],
            overwrite_notes=False,
            skip_dry_run=True,
            ttl=1800,
            allow_stale_upstream=False,
            lock_already_held=True,
        )

        self.assertTrue(result["ok"], result)
        self.assertTrue(result["release_lock"]["held_by_parent"])
        self.assertEqual(
            (root / "lock.log").read_text(encoding="utf-8").splitlines(),
            ["verify", "guard"],
        )
        self.assertEqual((root / "VERSION").read_text(encoding="utf-8"), "0.2.0\n")

    def test_execute_refuses_when_parent_release_lock_held_by_another_owner(self) -> None:
        # AC #1391: the cadence runs the cut under --lock-already-held (a parent
        # workflow step took the lock). If the lock is actually held by ANOTHER
        # owner — e.g. a human mid-`/release` when the 2h auto-cut tick fires —
        # then `release_lock.py verify` fails (this session is not the holder) and
        # the execute path must REFUSE before any VERSION/tag mutation, deferring
        # to the next tick instead of racing the human.
        rc = load()
        root = self.tmp / "foreignparentlock"
        root.mkdir()
        self._git(root, "init", "-b", "master")
        self._write(root / "VERSION", "0.1.0\n")
        self._git(root, "add", "VERSION")
        self._git(root, "commit", "-m", "seed")
        tools = root / "tools"
        tools.mkdir()
        # A bump stub that WOULD mutate VERSION if the refuse were (wrongly) skipped.
        self._write(tools / "release_bump.py", (
            "import json, pathlib, sys\n"
            "pathlib.Path('VERSION').write_text(sys.argv[1] + '\\n', encoding='utf-8')\n"
            "print(json.dumps({'targets': {'version': {'path': 'VERSION', 'ok': True}}}))\n"
        ))
        # verify exits 3 (release_lock.py's contended/denied code): the live lock
        # is owned by another session, so this bot is NOT the holder.
        self._write(tools / "release_lock.py", (
            "import json, pathlib, sys\n"
            "cmd = sys.argv[1]\n"
            "p = pathlib.Path('lock.log')\n"
            "old = p.read_text(encoding='utf-8') if p.exists() else ''\n"
            "p.write_text(old + cmd + '\\n', encoding='utf-8')\n"
            "print(json.dumps({'ok': False, 'reason': 'held by another session'}))\n"
            "sys.exit(3)\n"
        ))
        self._git(root, "add", "tools")
        self._git(root, "commit", "-m", "test release helpers")
        seed = self._git(root, "rev-parse", "HEAD")
        plan = {
            "ok": True,
            "version": "0.2.0",
            "tag": "v0.2.0",
            "headline": "foreign parent lock",
            "paths": ["VERSION", "docs/releases/v0.2.0.md"],
            "notes_file": "docs/releases/v0.2.0.md",
            "notes_preview": "release notes\n",
        }

        result = rc.execute_plan(
            root,
            plan,
            includes=[],
            overwrite_notes=False,
            skip_dry_run=True,
            ttl=1800,
            allow_stale_upstream=False,
            lock_already_held=True,
        )

        self.assertFalse(result["ok"], result)
        self.assertEqual(result["aborted"], "parent release lock not held")
        # Refused at the verify gate, BEFORE any mutation: no bump, no guard, no commit.
        self.assertEqual(
            (root / "lock.log").read_text(encoding="utf-8").splitlines(),
            ["verify"],
        )
        self.assertNotIn("release_lock", result)
        self.assertEqual((root / "VERSION").read_text(encoding="utf-8"), "0.1.0\n")
        self.assertEqual(self._git(root, "rev-parse", "HEAD"), seed)
        self.assertNotIn("v0.2.0", self._git(root, "log", "--oneline"))

    def test_execute_refuses_when_release_lock_acquire_denied(self) -> None:
        # AC #1391 (symmetric, self-acquired path): when release_cut takes the
        # lock itself (no parent driver), a denial because another owner already
        # holds it must REFUSE before any VERSION/tag mutation — the same defer a
        # concurrent `/release` owes a held cadence lock.
        rc = load()
        root = self.tmp / "acquiredenied"
        root.mkdir()
        self._git(root, "init", "-b", "master")
        self._write(root / "VERSION", "0.1.0\n")
        self._git(root, "add", "VERSION")
        self._git(root, "commit", "-m", "seed")
        tools = root / "tools"
        tools.mkdir()
        self._write(tools / "release_bump.py", (
            "import json, pathlib, sys\n"
            "pathlib.Path('VERSION').write_text(sys.argv[1] + '\\n', encoding='utf-8')\n"
            "print(json.dumps({'targets': {'version': {'path': 'VERSION', 'ok': True}}}))\n"
        ))
        # acquire exits 3 (contended/denied): another owner holds the live lock.
        self._write(tools / "release_lock.py", (
            "import json, pathlib, sys\n"
            "cmd = sys.argv[1]\n"
            "p = pathlib.Path('lock.log')\n"
            "old = p.read_text(encoding='utf-8') if p.exists() else ''\n"
            "p.write_text(old + cmd + '\\n', encoding='utf-8')\n"
            "print(json.dumps({'ok': False, 'reason': 'held by another session'}))\n"
            "sys.exit(3)\n"
        ))
        self._git(root, "add", "tools")
        self._git(root, "commit", "-m", "test release helpers")
        seed = self._git(root, "rev-parse", "HEAD")
        plan = {
            "ok": True,
            "version": "0.2.0",
            "tag": "v0.2.0",
            "headline": "acquire denied",
            "paths": ["VERSION", "docs/releases/v0.2.0.md"],
            "notes_file": "docs/releases/v0.2.0.md",
            "notes_preview": "release notes\n",
        }

        result = rc.execute_plan(
            root,
            plan,
            includes=[],
            overwrite_notes=False,
            skip_dry_run=True,
            ttl=1800,
            allow_stale_upstream=False,
        )

        self.assertFalse(result["ok"], result)
        self.assertEqual(result["aborted"], "could not acquire release lock")
        # Only the acquire ran — no guard, no commit; the lock it never got is not released.
        self.assertEqual(
            (root / "lock.log").read_text(encoding="utf-8").splitlines(),
            ["acquire"],
        )
        self.assertEqual((root / "VERSION").read_text(encoding="utf-8"), "0.1.0\n")
        self.assertEqual(self._git(root, "rev-parse", "HEAD"), seed)
        self.assertNotIn("v0.2.0", self._git(root, "log", "--oneline"))

    def test_execute_propagates_lock_owner_to_spawned_child_without_session_env(self) -> None:
        rc = load()
        root = self.tmp / "childlock"
        root.mkdir()
        self._git(root, "init", "-b", "master")
        self._write(root / "VERSION", "0.1.0\n")
        self._git(root, "add", "VERSION")
        self._git(root, "commit", "-m", "seed")
        tools = root / "tools"
        tools.mkdir()
        shutil.copy2(ROOT / "tools" / "release_lock.py", tools / "release_lock.py")
        shutil.copy2(ROOT / "tools" / "dispatch_worker.py", tools / "dispatch_worker.py")
        self._write(tools / "release_bump.py", (
            "import json, pathlib, sys\n"
            "import release_lock\n"
            "owner = release_lock.default_owner()\n"
            "held, why = release_lock.held_by(pathlib.Path.cwd(), owner)\n"
            "if not held:\n"
            "    print(json.dumps({'ok': False, 'reason': f'release lock not held ({why})', 'owner': owner}))\n"
            "    sys.exit(4)\n"
            "pathlib.Path('VERSION').write_text(sys.argv[1] + '\\n', encoding='utf-8')\n"
            "print(json.dumps({'targets': {'version': {'path': 'VERSION', 'ok': True}}}))\n"
        ))
        self._git(root, "add", "tools")
        self._git(root, "commit", "-m", "real release_lock with child bump")
        saved = {k: os.environ.pop(k, None) for k in (
            "FAK_RELEASE_LOCK_ROOT", "FAK_RELEASE_LOCK_OWNER", "FAK_RELEASE_OWNER", "CLAUDE_CODE_SESSION_ID",
        )}
        self.addCleanup(lambda: [os.environ.__setitem__(k, v) if v is not None else os.environ.pop(k, None) for k, v in saved.items()])
        plan = {
            "ok": True,
            "version": "0.2.0",
            "tag": "v0.2.0",
            "date": "2026-09-08",
            "headline": "propagated lock owner",
            "paths": ["VERSION", "docs/releases/v0.2.0.md"],
            "notes_file": "docs/releases/v0.2.0.md",
            "notes_preview": "release notes\n",
        }

        result = rc.execute_plan(
            root,
            plan,
            includes=[],
            overwrite_notes=False,
            skip_dry_run=True,
            ttl=1800,
            allow_stale_upstream=False,
        )

        self.assertTrue(result["ok"], result)
        self.assertEqual((root / "VERSION").read_text(encoding="utf-8"), "0.2.0\n")
        self.assertFalse((root / ".release.lock").exists())

    def test_unwind_failed_release_commit_refuses_when_head_changed(self) -> None:
        rc = load()
        root = self.tmp / "headmoved"
        root.mkdir()
        self._git(root, "init", "-b", "master")
        self._write(root / "VERSION", "0.1.0\n")
        self._git(root, "add", "VERSION")
        self._git(root, "commit", "-m", "seed")
        self._write(root / "VERSION", "0.2.0\n")
        self._git(root, "commit", "-am", "v0.2.0: release")
        release_sha = self._git(root, "rev-parse", "HEAD")
        self._write(root / "peer.txt", "peer\n")
        self._git(root, "add", "peer.txt")
        self._git(root, "commit", "-m", "peer commit")
        peer_sha = self._git(root, "rev-parse", "HEAD")

        result = rc.unwind_failed_release_commit(root, release_sha)

        self.assertFalse(result["ok"])
        self.assertTrue(result["skipped"])
        self.assertIn("HEAD changed", result["reason"])
        self.assertEqual(self._git(root, "rev-parse", "HEAD"), peer_sha)

    def test_render_notes_incorporates_next_draft_upgrade_notes(self) -> None:
        rc = load()
        next_md = (
            "# fak vNext: Work in Progress\n\n"
            "## Release highlights\n\n"
            "- Fak tries another server if the first one is busy.\n\n"
            "## Upgrade and breaking changes\n\n"
            "- Migration required: run `fak upgrade --migrate-db`\n"
        )
        commits = [{"subject": "feat(core): new capability (fak core)"}]
        notes = rc.render_notes("0.47.0", date="2026-09-04", level="minor", themes=["core"],
                                headline="minor update", commits=commits, next_content=next_md)
        self.assertIn("Migration required: run `fak upgrade --migrate-db`", notes)
        self.assertIn("## Release facts", notes)
        self.assertLess(notes.index("Fak tries another server"), notes.index("## Upgrade"))
        self.assertLess(notes.index("## Upgrade"), notes.index("<details>"))
        self.assertLess(notes.index("<details>"), notes.index("New capability."))

    def test_render_notes_keeps_raw_change_titles_out_of_unwritten_summary(self) -> None:
        rc = load()
        notes = rc.render_notes(
            "0.60.0", date="2026-11-26", level="minor", themes=["ctxmmu"], headline=None,
            commits=[{"subject": "fix(ctxmmu): repair KV slot GC"}],
            next_content="## Release highlights\n\n<!-- Add short bullets here. -->\n",
        )
        summary, details = notes.split("<details>", 1)
        self.assertTrue(summary.startswith("# fak v0.60.0\n"))
        self.assertIn("This release includes bug fixes.", summary)
        self.assertIn("Check the change list below", summary)
        self.assertNotIn("No manual migration is required", summary)
        self.assertNotIn("KV slot GC", summary)
        self.assertIn("Repair KV slot GC.", details)

    def test_live_cli_dry_run_no_mutation(self) -> None:
        proc = subprocess.run(
            [sys.executable, str(SCRIPT), "--json", "--limit-commits", "20"],
            cwd=ROOT,
            text=True,
            encoding="utf-8",
            capture_output=True,
        )
        self.assertIn(proc.returncode, (0, 1), proc.stderr)
        payload = json.loads(proc.stdout)
        self.assertIn("ok", payload)
        if payload["ok"]:
            self.assertTrue(payload["dry_run"])
            self.assertIn("VERSION", payload["paths"])
            self.assertRegex(payload["version"], r"^\d+\.\d+\.\d+$")

    def test_live_cli_allow_hold_contract(self) -> None:
        proc = subprocess.run(
            [sys.executable, str(SCRIPT), "--json", "--allow-hold", "--limit-commits", "20"],
            cwd=ROOT,
            text=True,
            encoding="utf-8",
            capture_output=True,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        payload = json.loads(proc.stdout)
        self.assertTrue(payload["ok"])
        self.assertTrue(payload.get("dry_run"))

    def test_render_notes_orders_by_importance_and_groups_by_domain(self) -> None:
        rc = load()
        commits = [
            {"subject": "feat(tools): minor formatting helper (fak tools)"},
            {"subject": "feat(guard)!: strict capability boundary check (#11500) (fak guard)"},
            {"subject": "feat(agent): subagent coordination and goal anchor (#11400) (fak agent)"},
            {"subject": "feat(model): NUMA replica allocation and speculative verification (#11300) (fak model)"},
            {"subject": "feat(guard): secondary audit rule (fak guard)"},
        ]
        text = rc.render_notes(
            "0.52.0", date="2026-09-05", level="minor", themes=["guard", "agent"],
            headline="Prioritized release", commits=commits)
        self.assertIn("### Security & Governance", text)
        self.assertIn("### Autonomous Agent & Multi-Model Harness", text)
        self.assertIn("### Serving Engine, Gateway & Kernel Acceleration", text)
        self.assertIn("### Developer Platform, Tooling & Evidence", text)

        # Confirm Security & Governance appears before Developer Platform
        sec_idx = text.index("### Security & Governance")
        agent_idx = text.index("### Autonomous Agent & Multi-Model Harness")
        dev_idx = text.index("### Developer Platform, Tooling & Evidence")
        self.assertLess(sec_idx, agent_idx)
        self.assertLess(agent_idx, dev_idx)

        # Within Security & Governance, breaking change with issue ref is ordered above secondary rule
        strict_idx = text.index("Strict capability boundary check")
        audit_idx = text.index("Secondary audit rule")
        self.assertLess(strict_idx, audit_idx)


class PublishRetryDecisionTest(unittest.TestCase):
    """Bounded re-cut after a trunk race: only 'diverged' retries, at most MAX_RECUTS."""

    def setUp(self) -> None:
        self.mod = load()

    def test_ok_publish_is_published_without_recut(self) -> None:
        d = self.mod.publish_retry_decision({"ok": True, "state": "ahead"}, recuts_used=0)
        self.assertEqual(d["action"], "published")

    def test_diverged_publish_recuts_until_the_bound(self) -> None:
        diverged = {"ok": False, "state": "diverged"}
        self.assertEqual(self.mod.MAX_RECUTS, 2)
        first = self.mod.publish_retry_decision(diverged, recuts_used=0)
        self.assertEqual((first["action"], first["recuts_used"]), ("recut", 1))
        second = self.mod.publish_retry_decision(diverged, recuts_used=1)
        self.assertEqual((second["action"], second["recuts_used"]), ("recut", 2))
        third = self.mod.publish_retry_decision(diverged, recuts_used=2)
        self.assertEqual(third["action"], "fail")
        self.assertIn("gave up after 2 re-cut(s)", third["reason"])

    def test_non_race_refusal_fails_without_recut(self) -> None:
        for state in ("behind", "no-remote-ref", "ahead"):
            d = self.mod.publish_retry_decision({"ok": False, "state": state}, recuts_used=0)
            self.assertEqual(d["action"], "fail", state)
            self.assertEqual(d["recuts_used"], 0, state)

    def test_custom_bound_is_honored(self) -> None:
        d = self.mod.publish_retry_decision({"ok": False, "state": "diverged"}, recuts_used=1, max_recuts=1)
        self.assertEqual(d["action"], "fail")

    def test_cli_prints_decision_and_exit_code(self) -> None:
        tmp = Path(tempfile.mkdtemp(prefix="publish_decision_"))
        self.addCleanup(shutil.rmtree, tmp, ignore_errors=True)
        publish = tmp / "publish.json"
        publish.write_text(json.dumps({"ok": False, "state": "diverged"}), encoding="utf-8")
        recut = subprocess.run(
            [sys.executable, "-X", "utf8", str(SCRIPT), "--publish-decision", str(publish), "--recuts-used", "0"],
            capture_output=True, text=True, check=False,
        )
        self.assertEqual(recut.returncode, 0, recut.stderr)
        self.assertEqual(json.loads(recut.stdout)["action"], "recut")
        exhausted = subprocess.run(
            [sys.executable, "-X", "utf8", str(SCRIPT), "--publish-decision", str(publish), "--recuts-used", "2"],
            capture_output=True, text=True, check=False,
        )
        self.assertEqual(exhausted.returncode, 1, exhausted.stderr)
        self.assertEqual(json.loads(exhausted.stdout)["action"], "fail")


if __name__ == "__main__":
    unittest.main(verbosity=2)
