#!/usr/bin/env python3
"""Pre-digest git + version state for the /release skill — fleet's lean helper.

Emits the JSON contract documented in `.claude/skills/release/SKILL.md`
§ "Expected JSON shape", so the universal release skill can run without
re-issuing `git log` / `git status` / `git diff` / per-file Reads.

This is a deliberately lean fleet-native rewrite of the 880-line job helper
(`C:\\work\\job\\scripts\\release_context.py`): no dos-pin reconcile, no
dispatch-loop lease join, no fanout buckets, no phantom-YAML guard — fleet is a
research-doc cluster + a Go kernel under `fak/`, with ONE version marker
(`VERSION`) and git tags as the shipped history. Pure stdlib; read-only.

Usage:
  python tools/release_context.py
  python tools/release_context.py --limit-commits 40
  python tools/release_context.py --no-previews

Top-level JSON keys:
  head_sha, current_branch, last_tag, latest_any_tag, unreachable_newer_tags,
  last_tag_age_seconds: whole seconds since the last reachable tag landed, or null
                      (feeds release_decide's auto-cut min-interval debounce, #1389)
  commits_since_tag:  [{sha, subject, files: [{path, additions, deletions}]}, ...]
  files_touched_since_tag: [path, ...]
  clean_tree:         true iff `git status --porcelain` is empty
  modified:           tracked modified/staged paths
  untracked:          {scratch, release_drafts, tracked_docs, other}
  version_files:      {version, drift}   (drift=false — fleet has one marker)
  tag_drift:          source/tag topology, including source-ahead recovery and
                      side-branch newer tags
  workflows_parse_ok: workflow YAML parse result when PyYAML is available
  ci_on_head:         latest decisive ci.yml verdict on main, if gh can read it;
                      carries recent_decisive[] (recent completed runs enriched with
                      HEAD-ancestry) for release_decide's green-ancestor tolerance (#2655)
  ci_fast:            same shape for the fast release-critical subset (ci-fast.yml,
                      #1374). release_decide prefers it while it is DECISIVE and falls
                      back to ci_on_head otherwise, so a green fast subset clears the
                      cut without waiting on the slow `-race` tail
  modified_diff_previews:  {path: "~30-line `git diff HEAD -- path` preview"}
  untracked_doc_previews:  {path: "docstring / first ~10 non-blank lines"}
  prior_release_style:     parsed front-matter + headings of the newest release note
"""
from __future__ import annotations

import argparse
import datetime
import json
import os
import re
import subprocess
import time
from dispatch_worker import install_no_window_subprocess_defaults
import sys
from pathlib import Path

install_no_window_subprocess_defaults(subprocess)

SEMVER_RE = re.compile(r"^v?(\d+)\.(\d+)\.(\d+)$")
RELEASE_FILE_RE = re.compile(r"^docs/releases/v(\d+\.\d+\.\d+)\.md$")
VERSION_CUT_DUE_COMMIT_THRESHOLD = 20

# Scratch that must never survive a release. `.dos/` and `*.exe` are already
# gitignored (so they don't appear as untracked); these catch the rest fleet
# tends to drop at the repo root.
SCRATCH_PATTERNS = [
    re.compile(r"\.exe$"),
    re.compile(r"\.zip$"),
    re.compile(r"^.*\.err$"),
    re.compile(r"^_?scratch[-_/].*"),
    re.compile(r"^pp_run\d+/"),
]
# Cluster docs (durable): any markdown, plus the data/tooling subtrees the
# INDEX tracks. Everything that isn't scratch / a release draft falls through
# to `other`, which the release skill also treats as in-scope.
TRACKED_DOC_RE = re.compile(r"\.md$|^experiments/|^visuals/|^tools/")
DEFAULT_BRANCH = "main"
_GH_TIMEOUT_SECONDS = 8
_DECISIVE_CI_CONCLUSIONS = {"success", "failure", "timed_out", "startup_failure"}

# The fast release-critical CI subset (issue #1374). `ci-fast.yml` runs the
# correctness subset (build + vet + `go test ./...`, no `-race`) on every trunk
# commit, so it reaches a decisive conclusion long before the `-race` tail in
# `ci.yml` does. release_decide prefers this signal when it is decisive and falls
# back to the whole `ci.yml` otherwise, so emitting it can only ever speed up a
# cut we would already allow -- never bypass a real red. The name matches
# release_decide's own knob so an operator retargets both with one variable.
FAST_CI_WORKFLOW = (os.environ.get("FAK_RELEASE_FAST_CI_WORKFLOW") or "ci-fast.yml").strip()
GENERATION_LABELS = {"gen/now", "gen/next", "gen/second-next", "gen/future"}


def run(cmd: list[str]) -> str:
    try:
        return subprocess.check_output(cmd, stderr=subprocess.STDOUT, text=True, encoding="utf-8")
    except subprocess.CalledProcessError as exc:
        return exc.output or ""


def run_status(cmd: list[str]) -> int:
    try:
        return subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode
    except OSError:
        return 127


def generation_from_text(text: str) -> str | None:
    for raw in (text or "").splitlines():
        key, sep, value = raw.strip().partition(":")
        if sep != ":" or key.strip().lower() != "generation":
            continue
        label = value.strip().lower()
        if label in GENERATION_LABELS:
            return label
        if label in {"now", "next", "second-next", "future"}:
            return f"gen/{label}"
        return None
    return None


def commit_generation(sha: str) -> str | None:
    if not sha:
        return None
    return generation_from_text(run(["git", "show", "-s", "--format=%B", sha]))


def repo_root() -> Path:
    return Path(__file__).resolve().parent.parent


def semver_tuple(s: str) -> tuple[int, int, int] | None:
    m = SEMVER_RE.match(s)
    return (int(m.group(1)), int(m.group(2)), int(m.group(3))) if m else None


def semver_tags() -> list[str]:
    return [line.strip() for line in run(["git", "tag", "--sort=-v:refname"]).splitlines()
            if SEMVER_RE.match(line.strip())]


def tag_reachable(tag: str, ref: str = "HEAD") -> bool:
    return run_status(["git", "merge-base", "--is-ancestor", f"{tag}^{{commit}}", ref]) == 0


def latest_tag(*, reachable_only: bool = True) -> str | None:
    for tag in semver_tags():
        if not reachable_only or tag_reachable(tag):
            return tag
    return None


def tag_age_seconds(tag: str | None) -> int | None:
    """Whole seconds since `tag` came to exist, or None when it cannot be dated.

    Feeds release_decide's auto-cut debounce (#1389): on the scheduled cadence we
    refuse to mint a fresh tag less than N hours after the previous one. We read
    `%(creatordate:unix)` — the tagger date for an annotated tag, the commit's
    committer date for a lightweight one — i.e. "when the last release tag landed".
    Falls back to the target commit's committer date, then None. None means "no
    debounce evidence", and the debounce fails OPEN (does not block) on None.
    """
    if not tag:
        return None
    created: int | None = None
    raw = run(["git", "for-each-ref", "--format=%(creatordate:unix)", f"refs/tags/{tag}"]).strip()
    for line in raw.splitlines():
        token = line.strip()
        if token.isdigit():
            created = int(token)
            break
    if created is None:
        raw = run(["git", "log", "-1", "--format=%ct", f"{tag}^{{commit}}"]).strip()
        for line in raw.splitlines():
            token = line.strip()
            if token.isdigit():
                created = int(token)
                break
    if created is None:
        return None
    age = int(time.time()) - created
    return age if age >= 0 else 0


def unreachable_newer_tags(reachable_tag: str | None) -> list[str]:
    base = semver_tuple(reachable_tag or "")
    out: list[str] = []
    for tag in semver_tags():
        t = semver_tuple(tag)
        if not t:
            continue
        if base is not None and t <= base:
            continue
        if not tag_reachable(tag):
            out.append(tag)
    return out


def commits_count_since(tag: str | None) -> int | None:
    """Exact number of commits in the release range, independent of any --limit-commits sample."""
    rng = [f"{tag}..HEAD"] if tag else ["HEAD"]
    raw = run(["git", "rev-list", "--count", *rng]).strip()
    return int(raw) if raw.isdigit() else None


def commits_since(tag: str | None, limit: int) -> list[dict]:
    fmt = "COMMIT\x1f%h\x1f%s"
    rng = [f"{tag}..HEAD"] if tag else []
    raw = run(["git", "log", *rng, f"--pretty=format:{fmt}", "--numstat", f"-n{limit}"])
    out: list[dict] = []
    cur: dict | None = None
    for raw_line in raw.splitlines():
        line = raw_line.rstrip("\r")
        if not line:
            continue
        if line.startswith("COMMIT\x1f"):
            parts = line.split("\x1f", 2)
            if len(parts) >= 3:
                if cur is not None:
                    out.append(cur)
                cur = {"sha": parts[1], "subject": parts[2], "files": []}
            continue
        if cur is None:
            continue
        cols = line.split("\t")
        if len(cols) < 3:
            continue
        def _to_int(x: str) -> int | None:
            try:
                return int(x)
            except ValueError:
                return None
        cur["files"].append({"path": "\t".join(cols[2:]), "additions": _to_int(cols[0]), "deletions": _to_int(cols[1])})
    if cur is not None:
        out.append(cur)
    if out:
        raw_gen = run(["git", "log", *rng, "--format=%h\x1f%B\x1e", f"-n{limit}"])
        gen_by_sha = {}
        for block in raw_gen.split("\x1e"):
            block = block.strip()
            if not block:
                continue
            parts = block.split("\x1f", 1)
            if len(parts) == 2:
                gen_by_sha[parts[0]] = generation_from_text(parts[1])
        for commit in out:
            sha = str(commit.get("sha") or "")
            if sha in gen_by_sha:
                if gen_by_sha[sha]:
                    commit["generation"] = gen_by_sha[sha]
            elif sha:
                gen = commit_generation(sha)
                if gen:
                    commit["generation"] = gen
    return out


_DIFF_LINE_CAP, _DIFF_BYTE_CAP = 30, 2048
_DOC_BYTE_CAP, _DOC_LINE_CAP = 500, 10


def diff_preview(path: str) -> str | None:
    raw = run(["git", "diff", "HEAD", "--", path])
    if not raw or raw.startswith("Binary files"):
        return None
    text = "\n".join(raw.splitlines()[:_DIFF_LINE_CAP])
    return text[:_DIFF_BYTE_CAP] + "\n... (truncated)" if len(text) > _DIFF_BYTE_CAP else text


def doc_preview(root: Path, rel_path: str) -> str | None:
    p = root / rel_path
    try:
        if not p.exists() or p.is_dir():
            return None
        text = p.read_text(encoding="utf-8", errors="replace")
    except (OSError, UnicodeDecodeError):
        return None
    if not text.strip():
        return None
    if rel_path.endswith(".py"):
        m = re.search(r'^\s*[ru]?"""(.+?)"""', text, re.DOTALL)
        if m:
            doc = m.group(1).strip()
            return doc[:_DOC_BYTE_CAP] + "..." if len(doc) > _DOC_BYTE_CAP else doc
    non_blank: list[str] = []
    for line in text.splitlines():
        if line.strip():
            non_blank.append(line.rstrip())
        if len(non_blank) >= _DOC_LINE_CAP:
            break
    out = "\n".join(non_blank)
    return (out[:_DOC_BYTE_CAP] + "...") if len(out) > _DOC_BYTE_CAP else (out or None)


def prior_release_style(root: Path) -> dict | None:
    rel_dir = root / "docs" / "releases"
    if not rel_dir.exists():
        return None
    latest: tuple[tuple[int, int, int], Path] | None = None
    for p in rel_dir.glob("v*.md"):
        t = semver_tuple(p.stem)
        if t and (latest is None or t > latest[0]):
            latest = (t, p)
    if latest is None:
        return None
    try:
        text = latest[1].read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None
    out: dict = {"file": latest[1].name}
    if text.startswith("---"):
        end = text.find("\n---", 3)
        if end != -1:
            for raw_line in text[3:end].strip().splitlines():
                line = raw_line.strip()
                for key in ("version", "date", "headline"):
                    if line.startswith(key + ":"):
                        out[key] = line.split(":", 1)[1].strip().strip('"').strip("'")
                if line.startswith("themes:"):
                    rest = line.split(":", 1)[1].strip()
                    if rest.startswith("[") and rest.endswith("]"):
                        out["themes"] = [t.strip().strip('"').strip("'") for t in rest[1:-1].split(",") if t.strip()]
    out["section_headings"] = [line[3:].strip() for line in text.splitlines() if line.startswith("## ")][:8]
    return out


def files_touched(tag: str | None) -> list[str]:
    raw = run(["git", "diff", "--name-only", f"{tag}..HEAD"]) if tag else run(["git", "ls-files"])
    return [line for line in raw.splitlines() if line.strip()]


def porcelain_status() -> list[tuple[str, str]]:
    raw = run(["git", "status", "--porcelain=v1", "-z"])
    if not raw:
        return []
    items = raw.split("\0")
    out: list[tuple[str, str]] = []
    i = 0
    while i < len(items):
        entry = items[i]
        if not entry:
            i += 1
            continue
        code, path = entry[:2], entry[3:]
        i += 2 if code[0] in ("R", "C") else 1
        out.append((code, path))
    return out


def classify_untracked(paths: list[str]) -> dict:
    buckets = {"scratch": [], "release_drafts": [], "tracked_docs": [], "other": []}
    for p in paths:
        pn = p.replace("\\", "/")
        if RELEASE_FILE_RE.match(pn):
            buckets["release_drafts"].append(pn)
        elif any(pat.search(pn) for pat in SCRATCH_PATTERNS):
            buckets["scratch"].append(pn)
        elif TRACKED_DOC_RE.search(pn):
            buckets["tracked_docs"].append(pn)
        else:
            buckets["other"].append(pn)
    return buckets


def read_version_files(root: Path) -> dict:
    p = root / "VERSION"
    version = p.read_text(encoding="utf-8").strip() if p.exists() else None
    # Single load-bearing marker → markers cannot disagree → drift is always false.
    return {"version": version, "drift": False}


def tag_drift(last_reachable_tag: str | None, latest_any: str | None,
              version_files: dict, commits: list[dict]) -> dict:
    source_version = version_files.get("version")
    source_t = semver_tuple(source_version or "")
    reachable_t = semver_tuple(last_reachable_tag or "")
    any_t = semver_tuple(latest_any or "")

    files_ahead = bool(source_t and (any_t is None or source_t > any_t))
    source_behind_latest = bool(source_t and any_t and source_t < any_t)
    source_behind_reachable = bool(source_t and reachable_t and source_t < reachable_t)
    source_matches_reachable = bool(source_t and reachable_t and source_t == reachable_t)
    commit_due = len(commits) >= VERSION_CUT_DUE_COMMIT_THRESHOLD
    cut_due = files_ahead or commit_due

    if files_ahead:
        reason = f"VERSION is {source_version}, ahead of latest tag {latest_any or '(none)'}; recover by tagging v{source_version}"
    elif source_behind_reachable:
        reason = f"VERSION is {source_version}, behind reachable tag {last_reachable_tag}; reconcile before releasing"
    elif commit_due:
        reason = f"{len(commits)} commits since {last_reachable_tag or '(no reachable tag)'}; version cut is due"
    elif source_behind_latest:
        reason = f"newer semver tag {latest_any} exists outside HEAD; next release must choose a non-colliding version"
    else:
        reason = "no cut due"

    return {
        "source_version": source_version,
        "last_reachable_tag": last_reachable_tag,
        "latest_any_tag": latest_any,
        "tag_version": (latest_any or "").lstrip("v") or None,
        "reachable_tag_version": (last_reachable_tag or "").lstrip("v") or None,
        "files_ahead_of_tag": files_ahead,
        "source_behind_latest_tag": source_behind_latest,
        "source_behind_reachable_tag": source_behind_reachable,
        "source_matches_reachable_tag": source_matches_reachable,
        "tag_missing_for_files": f"v{source_version}" if files_ahead else None,
        "cut_due": cut_due,
        "commit_threshold": VERSION_CUT_DUE_COMMIT_THRESHOLD,
        "commits_since_reachable_tag": len(commits),
        "reason": reason,
    }


def workflows_parse_ok(root: Path) -> dict:
    wf_dir = root / ".github" / "workflows"
    paths = sorted([*wf_dir.glob("*.yml"), *wf_dir.glob("*.yaml")])
    if not paths:
        return {"ok": True, "files": {}, "note": "no workflow files"}
    try:
        import yaml  # type: ignore
    except Exception as exc:
        return {
            "ok": None,
            "files": {str(p.relative_to(root)).replace("\\", "/"): None for p in paths},
            "note": f"PyYAML unavailable; parse check skipped ({type(exc).__name__})",
        }
    files: dict[str, str | None] = {}
    ok = True
    for path in paths:
        rel = str(path.relative_to(root)).replace("\\", "/")
        try:
            yaml.safe_load(path.read_text(encoding="utf-8"))
            files[rel] = None
        except Exception as exc:
            files[rel] = " ".join(str(exc).split())[:300] or type(exc).__name__
            ok = False
    return {"ok": ok, "files": files}


def _run_gh_json(args: list[str]) -> object | None:
    try:
        raw = subprocess.check_output(
            ["gh", *args],
            stderr=subprocess.DEVNULL,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=_GH_TIMEOUT_SECONDS,
        )
        return json.loads(raw)
    except Exception:
        return None


DEFAULT_CI_STALENESS_HORIZON_COMMITS = 20


def fold_latest_trunk_ci(latest_trunk: object,
                         workflow: str = "ci.yml",
                         head: str | None = None,
                         *,
                         max_commits_behind: int = DEFAULT_CI_STALENESS_HORIZON_COMMITS) -> tuple[str, dict | None, str | None]:
    if latest_trunk is None:
        return "unknown", None, "gh unavailable/offline - CI state not read"
    if not isinstance(latest_trunk, list):
        return "unknown", None, "gh returned an unexpected CI payload"

    if head is None:
        try:
            head = run(["git", "rev-parse", "HEAD"]).strip()
        except Exception:
            head = None

    indecisive = 0
    stale_failure_ci: dict | None = None
    for row in latest_trunk:
        if not isinstance(row, dict) or row.get("event") != "push":
            continue
        conclusion = str(row.get("conclusion") or "")
        if conclusion not in _DECISIVE_CI_CONCLUSIONS:
            indecisive += 1
            continue

        sha = str(row.get("headSha") or "").strip()
        behind = -1
        if isinstance(row.get("commits_behind_head"), int) and not isinstance(row.get("commits_behind_head"), bool):
            behind = row["commits_behind_head"]
        elif sha and head:
            if run_status(["git", "merge-base", "--is-ancestor", sha, head]) == 0:
                try:
                    behind = int(run(["git", "rev-list", "--count", f"{sha}..{head}"]).strip())
                except (ValueError, Exception):
                    behind = -1

        is_stale = bool(conclusion != "success" and behind > max_commits_behind)
        trunk_ci = {
            "conclusion": conclusion,
            "head_sha": (sha[:7] or None),
            "updated_at": row.get("updatedAt"),
            "attempt": row.get("attempt"),
            "database_id": row.get("databaseId"),
            "url": row.get("url"),
            "indecisive_runs_since": indecisive,
            "commits_behind_head": behind if behind >= 0 else None,
            "stale": is_stale,
        }
        if conclusion == "success":
            return "green", trunk_ci, None

        if is_stale:
            if stale_failure_ci is None:
                stale_failure_ci = trunk_ci
            indecisive += 1
            continue

        return "red", trunk_ci, (
            f"latest decisive main {workflow} run is not green; a release cut on "
            "this base inherits that failure"
        )

    if stale_failure_ci is not None:
        behind_msg = (
            f" ({stale_failure_ci['commits_behind_head']} commits behind HEAD)"
            if stale_failure_ci.get("commits_behind_head") is not None
            else ""
        )
        return "none", stale_failure_ci, (
            f"latest decisive main {workflow} run is stale{behind_msg} and "
            f"past the {max_commits_behind}-commit staleness horizon"
        )
    return "none", None, f"no decisive completed {workflow} run on main in the last 30"


def _run_age_seconds(updated_at: object) -> int | None:
    """Whole seconds since a gh run's ``updatedAt`` timestamp, or None if unparseable.

    Feeds the optional minute-window bound of the green-ancestor tolerance (#2655);
    any parse failure yields None so the predicate simply skips the minute bound
    rather than mis-dating a run.
    """
    s = str(updated_at or "").strip()
    if not s:
        return None
    try:
        iso = s[:-1] + "+00:00" if s.endswith("Z") else s
        when = datetime.datetime.fromisoformat(iso)
        if when.tzinfo is None:
            when = when.replace(tzinfo=datetime.timezone.utc)
        age = (datetime.datetime.now(datetime.timezone.utc) - when).total_seconds()
        return int(age) if age >= 0 else 0
    except (ValueError, TypeError):
        return None


def decisive_runs_with_ancestry(latest_trunk: object, head: str,
                                *, limit: int = 20,
                                max_commits_behind: int = DEFAULT_CI_STALENESS_HORIZON_COMMITS) -> list[dict]:
    """Normalize recent DECISIVE trunk runs into green-ancestor evidence (#2655).

    Each element is ``{result, head_sha, ancestor_of_head, commits_behind_head,
    age_seconds, stale}``. ``result`` folds the gh conclusion to ``"green"``/``"red"``;
    ``commits_behind_head`` is the git distance ``sha..HEAD`` (0 == the run is on
    HEAD), or -1 when ``sha`` is not an ancestor of HEAD or the distance cannot be
    read. Failed runs older than ``max_commits_behind`` are marked ``stale=True``
    (#12169). This is what lets ``release_decide`` accept a green ANCESTOR when the
    exact-HEAD run is unobservable on a churned trunk, while still refusing a cut
    when a red decisive run sits between that green ancestor and HEAD.

    Bounded to ``limit`` decisive runs so a hot trunk cannot make this unboundedly
    chatty with git; the window the decider applies is far smaller than the bound.
    """
    if not isinstance(latest_trunk, list) or not head:
        return []
    out: list[dict] = []
    for row in latest_trunk:
        if not isinstance(row, dict) or row.get("event") != "push":
            continue
        conclusion = str(row.get("conclusion") or "")
        if conclusion not in _DECISIVE_CI_CONCLUSIONS:
            continue
        sha = str(row.get("headSha") or "").strip()
        ancestor = bool(sha) and run_status(
            ["git", "merge-base", "--is-ancestor", sha, head]) == 0
        behind = -1
        if isinstance(row.get("commits_behind_head"), int) and not isinstance(row.get("commits_behind_head"), bool):
            behind = row["commits_behind_head"]
        elif ancestor:
            try:
                behind = int(run(["git", "rev-list", "--count", f"{sha}..{head}"]).strip())
            except ValueError:
                behind = -1
        is_stale = bool(conclusion != "success" and behind > max_commits_behind)
        out.append({
            "result": "green" if conclusion == "success" else "red",
            "head_sha": sha[:7] or None,
            "ancestor_of_head": ancestor,
            "commits_behind_head": behind,
            "age_seconds": _run_age_seconds(row.get("updatedAt")),
            "stale": is_stale,
        })
        if len(out) >= limit:
            break
    return out


def ci_signal_for_workflow(workflow: str, default_branch: str = DEFAULT_BRANCH,
                           *, include_runs_on_head: bool = True) -> dict:
    """Build release_decide's CI signal for one workflow on trunk.

    Shape: ``{workflow, status, runs_on_head, latest_trunk_ci, recent_decisive,
    note}``. ``status`` is ``green``/``red``/``none``/``unknown``; only the first
    two are DECISIVE to release_decide. ``recent_decisive`` carries the
    HEAD-ancestry evidence the green-ancestor tolerance walks (#2655), so a
    churned trunk relaxes on whichever workflow answered the gate -- not just on
    ``ci.yml``.

    ``include_runs_on_head`` is a cost knob, not a semantic one: release_decide
    reads ``runs_on_head`` from no signal and ``latest_trunk_ci.attempt`` only
    from the whole-``ci.yml`` one, so the fast subset skips that extra `gh` call
    on the auto-cut critical path.

    Only push-triggered runs supply release readiness. Manual diagnostics may
    test another SHA or a narrower command, even when their event ref is main.
    Request the event explicitly and reject missing/unknown events at each fold.
    """
    head = run(["git", "rev-parse", "HEAD"]).strip()
    runs_on_head: list[dict] = []
    if head and include_runs_on_head:
        got = _run_gh_json([
            "run", "list", "--workflow", workflow, "--commit", head,
            "--event", "push", "--limit", "10",
            "--json", "workflowName,status,conclusion,attempt,databaseId,url,event",
        ])
        if isinstance(got, list):
            runs_on_head = [
                {
                    "workflow": row.get("workflowName"),
                    "status": row.get("status"),
                    "conclusion": row.get("conclusion") or None,
                    "attempt": row.get("attempt"),
                    "database_id": row.get("databaseId"),
                    "url": row.get("url"),
                }
                for row in got if isinstance(row, dict) and row.get("event") == "push"
            ]

    latest_trunk = _run_gh_json([
        "run", "list", "--workflow", workflow, "--branch", default_branch,
        "--event", "push", "--status", "completed", "--limit", "30",
        "--json", "conclusion,headSha,updatedAt,attempt,databaseId,url,event",
    ])
    status, latest, note = fold_latest_trunk_ci(latest_trunk, workflow, head=head)
    return {
        "workflow": workflow,
        "status": status,
        "runs_on_head": runs_on_head,
        "latest_trunk_ci": latest,
        # Recent decisive trunk runs enriched with HEAD-ancestry, so release_decide
        # can accept a green ancestor on a churned trunk when nothing red landed
        # since (#2655). Empty when gh/git is unavailable -> no relaxation.
        "recent_decisive": decisive_runs_with_ancestry(latest_trunk, head),
        "note": note,
    }


def ci_on_head(default_branch: str = DEFAULT_BRANCH) -> dict:
    """The whole `-race`-inclusive ci.yml signal -- release_decide's fail-safe base."""
    return ci_signal_for_workflow("ci.yml", default_branch)


def ci_fast(default_branch: str = DEFAULT_BRANCH) -> dict:
    """The fast release-critical subset signal release_decide prefers (#1374).

    ci-fast.yml's own contract says release_decide "reads this workflow's latest
    decisive (completed) conclusion on main" -- but nothing emitted the signal, so
    `effective_ci` always fell back to the whole `ci.yml` and the `-race` tail
    stayed on the auto-cut critical path. This is that missing producer.
    """
    return ci_signal_for_workflow(FAST_CI_WORKFLOW, default_branch,
                                  include_runs_on_head=False)


def main() -> int:
    ap = argparse.ArgumentParser(description="Pre-digest git+version state for /release (fleet).")
    ap.add_argument("--limit-commits", type=int, default=50)
    ap.add_argument("--no-diff-stat", action="store_true")
    ap.add_argument("--no-previews", action="store_true")
    args = ap.parse_args()

    root = repo_root()
    head_sha = run(["git", "rev-parse", "--short", "HEAD"]).strip() or None
    branch = run(["git", "rev-parse", "--abbrev-ref", "HEAD"]).strip()
    if branch == "HEAD":
        branch = ""

    tag = latest_tag(reachable_only=True)
    any_tag = latest_tag(reachable_only=False)
    commits = commits_since(tag, args.limit_commits)
    status = porcelain_status()
    modified = [p for code, p in status if code != "??"]
    untracked = classify_untracked([p for code, p in status if code == "??"])
    version_files = read_version_files(root)

    payload: dict = {
        "head_sha": head_sha,
        "current_branch": branch,
        "last_tag": tag,
        "last_tag_age_seconds": tag_age_seconds(tag),
        "latest_any_tag": any_tag,
        "unreachable_newer_tags": unreachable_newer_tags(tag),
        "commits_since_tag": commits,
        "commits_since_tag_count": commits_count_since(tag),
        "files_touched_since_tag": [] if args.no_diff_stat else files_touched(tag),
        "clean_tree": len(status) == 0,
        "modified": modified,
        "untracked": untracked,
        "version_files": version_files,
        "tag_drift": tag_drift(tag, any_tag, version_files, commits),
        "workflows_parse_ok": workflows_parse_ok(root),
        "ci_on_head": ci_on_head(DEFAULT_BRANCH),
        "ci_fast": ci_fast(DEFAULT_BRANCH),
    }

    if not args.no_previews:
        payload["modified_diff_previews"] = {p: dp for p in modified if (dp := diff_preview(p))}
        doc_paths = list(untracked["tracked_docs"]) + [p for p in untracked["other"] if p.endswith(".py")]
        payload["untracked_doc_previews"] = {p: dp for p in doc_paths if (dp := doc_preview(root, p))}
        payload["prior_release_style"] = prior_release_style(root)

    json.dump(payload, sys.stdout, indent=2)
    sys.stdout.write("\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
