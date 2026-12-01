#!/usr/bin/env python3
"""Hermetic tests for tools/release_publish.py."""
from __future__ import annotations

import importlib.util
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest import mock
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SCRIPT = ROOT / "tools" / "release_publish.py"


def load():
    spec = importlib.util.spec_from_file_location("release_publish", SCRIPT)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def git(root: Path, *args: str) -> str:
    proc = subprocess.run(["git", *args], cwd=root, check=True, capture_output=True, text=True)
    return proc.stdout.strip()


def write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


class ReleasePublishTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="release_publish_"))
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
        self.repo_index = 0
        self.addCleanup(self._restore_env)

    def _restore_env(self) -> None:
        for key, value in self.old_env.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value

    def _repo(self, *, tag: bool = True, note: bool = True) -> Path:
        self.repo_index += 1
        root = self.tmp / f"repo-{self.repo_index}"
        root.mkdir()
        git(root, "init", "-b", "master")
        write(root / "VERSION", "0.1.0\n")
        if note:
            write(root / "docs" / "releases" / "v0.1.0.md", "# fak v0.1.0: Useful changes\n\nRelease notes.\n\n## Upgrade\n\nNo migration.\n\n## Release facts\n\n- Version: `0.1.0`\n")
            git(root, "add", "VERSION", "docs/releases/v0.1.0.md")
        else:
            git(root, "add", "VERSION")
        git(root, "commit", "-m", "v0.1.0: seed")
        if tag:
            git(root, "tag", "-a", "v0.1.0", "-m", "v0.1.0")
        return root

    def test_context_requires_local_tag_and_release_note_at_tag(self) -> None:
        rp = load()
        no_tag = self._repo(tag=False)
        missing_tag = rp.build_context(no_tag, version="0.1.0", skip_gh=True)
        self.assertFalse(missing_tag["ok"])
        self.assertIn("missing_local_tag", missing_tag["errors"])

        no_note = self._repo(tag=True, note=False)
        missing_note = rp.build_context(no_note, version="0.1.0", skip_gh=True)
        self.assertFalse(missing_note["ok"])
        self.assertIn("missing_release_note_at_tag:docs/releases/v0.1.0.md", missing_note["errors"])

    def test_dry_run_plans_create_when_release_is_missing(self) -> None:
        rp = load()
        root = self._repo()

        def runner(cmd: list[str]) -> tuple[int, str]:
            self.assertEqual(cmd[:3], ["gh", "release", "view"])
            return 1, "release not found"

        context = rp.build_context(root, version="0.1.0", runner=runner)

        self.assertTrue(context["ok"], context["errors"])
        self.assertTrue(context["planned_create"])
        self.assertEqual(context["github_release"]["status"], "missing")

    def test_execute_creates_release_from_committed_note(self) -> None:
        rp = load()
        root = self._repo()
        calls: list[list[str]] = []

        def runner(cmd: list[str]) -> tuple[int, str]:
            calls.append(cmd)
            if cmd[:3] == ["gh", "release", "view"]:
                return 1, "release not found"
            if cmd[:3] == ["gh", "release", "create"]:
                self.assertIn("--notes-file", cmd)
                notes_path = Path(cmd[cmd.index("--notes-file") + 1])
                self.assertTrue(notes_path.exists())
                self.assertIn("Release notes.", notes_path.read_text(encoding="utf-8"))
                return 0, "https://example.test/release/v0.1.0"
            raise AssertionError(cmd)

        context = rp.build_context(root, version="0.1.0", runner=runner)
        result = rp.publish_release(root, context, execute=True, runner=runner,
                                    tag_visible=lambda: True, sleep=lambda _s: None)

        self.assertTrue(result["ok"], result["errors"])
        self.assertTrue(result["release_created"])
        create = [cmd for cmd in calls if cmd[:3] == ["gh", "release", "create"]][0]
        self.assertIn("--verify-tag", create)
        self.assertIn("--notes-file", create)
        self.assertNotIn("--notes", create)
        # The page starts pending; the artifact verifier alone promotes it.
        self.assertIn("--prerelease", create)
        self.assertIn("--latest=false", create)
        self.assertNotIn("--latest", create)

    def test_existing_release_is_idempotent(self) -> None:
        rp = load()
        root = self._repo()
        calls: list[list[str]] = []

        def runner(cmd: list[str]) -> tuple[int, str]:
            calls.append(cmd)
            if cmd[:3] == ["gh", "release", "view"]:
                return 0, json.dumps({"tagName": "v0.1.0", "url": "https://example.test/release/v0.1.0"})
            raise AssertionError(cmd)

        context = rp.build_context(root, version="0.1.0", runner=runner)
        result = rp.publish_release(root, context, execute=True, runner=runner)

        self.assertTrue(result["ok"], result["errors"])
        self.assertFalse(result["release_created"])
        self.assertIn("release_create_skipped_existing", result["idempotent_skips"])
        self.assertFalse(any(cmd[:3] == ["gh", "release", "create"] for cmd in calls))

    def test_execute_refuses_machine_oriented_public_notes(self) -> None:
        rp = load()
        root = self._repo()
        context = {
            "ok": True,
            "version": "1.2.3",
            "tag": "v1.2.3",
            "planned_create": True,
            "github_release": {"status": "missing"},
            "checks": {"release_note_at_tag": {"path": "docs/releases/v1.2.3.md"}},
        }
        bad = "---\nthemes:\n  - cmd\n---\nAutomatic patch release cut from 3 commit(s).\n(fak cmd)\n"
        with mock.patch.object(rp, "show_text", return_value=(True, bad)):
            result = rp.publish_release(root, context, execute=True, runner=lambda _cmd: (0, ""))
        self.assertFalse(result["ok"])
        self.assertEqual(result["reason"], "release notes failed public quality gate")
        self.assertTrue(any("H1" in error for error in result["errors"]))
        self.assertTrue(any("YAML" in error for error in result["errors"]))

    def test_run_timeout_decodes_partial_output_without_type_error(self) -> None:
        rp = load()
        for partial in (b"partial \xff output", None, "text output"):
            exc = subprocess.TimeoutExpired(cmd=["gh"], timeout=5, output=partial)
            with mock.patch.object(rp.subprocess, "run", side_effect=exc):
                code, out = rp.run(["gh", "release", "view"], timeout=5)
            self.assertEqual(code, 124)
            self.assertIn("(timed out after 5s)", out)

    def test_view_retries_transient_failure_then_succeeds(self) -> None:
        rp = load()
        responses = [
            (1, "HTTP 503: service unavailable"),
            (1, "HTTP 502: bad gateway"),
            (0, json.dumps({"tagName": "v0.1.0"})),
        ]
        sleeps: list[float] = []
        view = rp.github_release_view(
            self.tmp, "v0.1.0", runner=lambda _cmd: responses.pop(0), sleep=sleeps.append,
        )
        self.assertEqual(view["status"], "present")
        self.assertEqual(sleeps, [5.0, 10.0])

    def test_create_retries_transient_failure_then_succeeds(self) -> None:
        rp = load()
        root = self._repo()
        creates = [(1, "HTTP 500: internal error"), (0, "https://example.test/release/v0.1.0")]
        sleeps: list[float] = []

        def runner(cmd: list[str]) -> tuple[int, str]:
            if cmd[:3] == ["gh", "release", "view"]:
                return 1, "release not found"
            if cmd[:3] == ["gh", "release", "create"]:
                return creates.pop(0)
            raise AssertionError(cmd)

        context = rp.build_context(root, version="0.1.0", runner=runner)
        result = rp.publish_release(root, context, execute=True, runner=runner,
                                    tag_visible=lambda: True, sleep=sleeps.append)
        self.assertTrue(result["ok"], result["errors"])
        self.assertTrue(result["release_created"])
        self.assertEqual(result["github_release_create"]["attempts"], 2)
        self.assertEqual(sleeps, [5.0])

    def test_failed_create_but_present_is_success(self) -> None:
        rp = load()
        root = self._repo()
        views = [(1, "release not found"), (0, json.dumps({"tagName": "v0.1.0"}))]

        def runner(cmd: list[str]) -> tuple[int, str]:
            if cmd[:3] == ["gh", "release", "view"]:
                return views.pop(0)
            if cmd[:3] == ["gh", "release", "create"]:
                return 1, "HTTP 422: Release.tag_name already exists"
            raise AssertionError(cmd)

        context = rp.build_context(root, version="0.1.0", runner=runner)
        result = rp.publish_release(root, context, execute=True, runner=runner,
                                    tag_visible=lambda: True, sleep=lambda _s: None)
        self.assertTrue(result["ok"], result["errors"])
        self.assertFalse(result["release_created"])
        self.assertIn("release_present_after_create_failure", result["idempotent_skips"])
        self.assertNotIn("refusal", result)

    def test_create_exhaustion_returns_typed_refusal_with_recovery(self) -> None:
        rp = load()
        root = self._repo()

        def runner(cmd: list[str]) -> tuple[int, str]:
            if cmd[:3] == ["gh", "release", "view"]:
                return 1, "release not found"
            if cmd[:3] == ["gh", "release", "create"]:
                return 1, "HTTP 500: boom"
            raise AssertionError(cmd)

        context = rp.build_context(root, version="0.1.0", runner=runner)
        result = rp.publish_release(root, context, execute=True, runner=runner,
                                    tag_visible=lambda: True, sleep=lambda _s: None,
                                    create_attempts=2)
        self.assertFalse(result["ok"])
        self.assertEqual(result["refusal"]["code"], "github_release_create_failed")
        self.assertEqual(result["refusal"]["recovery"],
                         "python tools/release_publish.py --version 0.1.0 --execute")

    def test_tag_wait_polls_until_visible_then_creates(self) -> None:
        rp = load()
        root = self._repo()
        seen = iter([False, False, True])
        sleeps: list[float] = []
        calls: list[list[str]] = []

        def runner(cmd: list[str]) -> tuple[int, str]:
            calls.append(cmd)
            if cmd[:3] == ["gh", "release", "view"]:
                return 1, "release not found"
            return 0, "https://example.test/release/v0.1.0"

        context = rp.build_context(root, version="0.1.0", runner=runner)
        result = rp.publish_release(root, context, execute=True, runner=runner,
                                    tag_visible=lambda: next(seen), sleep=sleeps.append)
        self.assertTrue(result["ok"], result["errors"])
        self.assertEqual(sleeps, [rp.TAG_POLL_SECONDS, rp.TAG_POLL_SECONDS])
        self.assertTrue(any(cmd[:3] == ["gh", "release", "create"] for cmd in calls))

    def test_tag_never_visible_refuses_before_create(self) -> None:
        rp = load()
        root = self._repo()
        now = [0.0]
        calls: list[list[str]] = []

        def runner(cmd: list[str]) -> tuple[int, str]:
            calls.append(cmd)
            return 1, "release not found"

        context = rp.build_context(root, version="0.1.0", runner=runner)
        result = rp.publish_release(
            root, context, execute=True, runner=runner, wait_tag_seconds=10,
            tag_visible=lambda: False,
            sleep=lambda s: now.__setitem__(0, now[0] + s), clock=lambda: now[0],
        )
        self.assertFalse(result["ok"])
        self.assertEqual(result["refusal"]["code"], "remote_tag_not_visible")
        self.assertEqual(result["refusal"]["recovery"],
                         "python tools/release_publish.py --version 0.1.0 --execute")
        self.assertFalse(any(cmd[:3] == ["gh", "release", "create"] for cmd in calls))

    def test_remote_tag_visible_reads_a_real_remote(self) -> None:
        rp = load()
        root = self._repo()
        bare = self.tmp / "remote.git"
        git(self.tmp, "init", "--bare", str(bare))
        git(root, "push", str(bare), "v0.1.0")
        self.assertTrue(rp.remote_tag_visible(root, "v0.1.0", remote=str(bare)))
        self.assertFalse(rp.remote_tag_visible(root, "v9.9.9", remote=str(bare)))
        # A prerelease sibling must not satisfy the exact-tag check.
        git(root, "tag", "v0.9.0-rc1")
        git(root, "push", str(bare), "v0.9.0-rc1")
        self.assertFalse(rp.remote_tag_visible(root, "v0.9.0", remote=str(bare)))

    def test_live_cli_dry_run_no_mutation(self) -> None:
        before = subprocess.run(
            ["git", "tag", "-l"],
            cwd=ROOT,
            text=True,
            capture_output=True,
        ).stdout
        tags = subprocess.run(
            ["git", "tag", "-l", "v[0-9]*", "--sort=-v:refname"],
            cwd=ROOT,
            text=True,
            capture_output=True,
            check=True,
        ).stdout.splitlines()
        self.assertTrue(tags, "release_publish live dry-run needs at least one existing version tag")
        version = tags[0].removeprefix("v")
        proc = subprocess.run(
            [
                sys.executable, str(SCRIPT),
                "--version", version,
                "--skip-gh",
                "--json",
            ],
            cwd=ROOT,
            text=True,
            encoding="utf-8",
            capture_output=True,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        payload = json.loads(proc.stdout)
        self.assertTrue(payload["ok"], payload["errors"])
        after = subprocess.run(
            ["git", "tag", "-l"],
            cwd=ROOT,
            text=True,
            capture_output=True,
        ).stdout
        self.assertEqual(after, before)


if __name__ == "__main__":
    unittest.main(verbosity=2)
