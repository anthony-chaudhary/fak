---
title: "Shared live trunk vs. branch / worktree / VM-per-agent — the trade fak takes the other side of"
description: "The field converged on one answer to fleet concurrency: never share a tree. Cursor background agents, Devin, Sculptor, OpenHands, container-use, and GitFarm each give an agent its own branch, worktree, or VM, then gate integration through a human merge. fak takes the contrarian side — a single live trunk with pre-call adjudication and disjoint-lease admission. This note names that trade honestly: what each side buys, what it costs, why the field's choice validates fak's bet while giving it nothing to import for the hard part, and where the three named git-admin gaps stand today."
---

# Shared live trunk vs. branch / worktree / VM-per-agent

Date: 2026-06-25
Epic: [#822](https://github.com/anthony-chaudhary/fak/issues/822) (git-admin) — the
positioning half of the acceptance checklist. Child: [#834](https://github.com/anthony-chaudhary/fak/issues/834).

> **Supersession & Current Architecture (updated 2026-09-05):** The Sections 1–3
> prose below captures the **historical 2026-06-25 position** before
> `internal/workerworktree` was added and is **superseded** where it states that
> `fak` has no per-agent worktree or zero isolation cost, or implies universal
> manual merges for all isolated fleets. Current `fak` separates three axes
> (see [Managed worker worktrees](../managed-worker-worktrees.md)):
> 1. **Integration topology:** single live `main` integration trunk — feature/branch
>    worktrees remain prohibited (`OFF_TRUNK`; no policy expansion).
> 2. **Checkout isolation:** concurrent workers run in **managed detached-HEAD
>    worker worktrees** outside the repository root with private `GOCACHE`, `GOTMPDIR`,
>    and `DISPATCH_WORKSPACE` (`internal/workerworktree/workerworktree.go`), and land
>    via isolated `GIT_INDEX_FILE` staging and compare-and-swap (`git update-ref`)
>    with bounded retries, in-memory 3-way merge tree resolution, and explicit
>    stale-base/reconciliation refusals (`internal/workerworktree/land.go`). Per
>    [`git-worktree`](https://git-scm.com/docs/git-worktree) (reviewed September 5,
>    2026), Git worktrees isolate `HEAD`, the index, and working-tree files while
>    still sharing the common `.git` object store and refs, and setup/private caches
>    incur real disk and creation cost rather than zero overhead.
> 3. **Review and merge automation:** distinct from checkout isolation. Platforms
>    such as GitHub support automated checked integration via
>    [merge queues](https://docs.github.com/repositories/configuring-branches-and-merges-in-your-repository/configuring-pull-request-merges/managing-a-merge-queue)
>    (reviewed September 5, 2026) without requiring a manual human merge click on
>    every branch (without asserting what any specific external agent product uses).
>
> The historical note and its synthetic-evidence caveats below are preserved verbatim.

## 1. The field has converged, and it converged away from us

Ask any production agent fleet how it stops two agents from clobbering each other's
git state and you get one answer: **never share a tree.** The isolation unit varies,
the principle does not.

- **Cursor background agents** — branch per agent.
- **Cognition's Devin** — branch/workspace per agent, merge gated.
- **Anthropic's Sculptor** — isolated workspace per agent.
- **OpenHands** — per-task workspace.
- **Dagger's `container-use`** — a container *and* a git branch per agent. The clearest
  open implementation of the pattern: <https://github.com/dagger/container-use>.
- **Google's GitFarm** — per-agent isolation at fleet scale:
  <https://research.google/pubs/gitfarm/>.

Many workflows then gate integration through a **human merge** (though the historical
generalization here overstated universality: repository platforms such as GitHub
merge queues support automated status-checked integration without requiring a person
to click merge on each branch; see the supersession note above). Where a human merge
gate is used, isolation moves the serialization point to merge review rather than a
shared mutable working tree.

## 2. fak takes the other side (historical 2026-06-25 design; superseded by managed detached worktrees)

At the time of this 2026-06-25 note, fak ran a **single live trunk (`main`)** that
sessions committed to directly in one shared working tree, with no per-agent branch,
no per-agent worktree, and no VM. (Today, `fak` retains the single `main` integration
trunk and branch-worktree ban while giving concurrent workers detached-HEAD checkouts
and optimistic CAS landing; see the supersession banner and
[Managed worker worktrees](../managed-worker-worktrees.md).) Concurrency safety in that
initial shared-checkout design came from two mechanisms that fire *before* a hazardous
action, not from isolating the checkout:

1. **Pre-call adjudication.** The kernel inspects every git command at the tool-call
   boundary and refuses a structurally-decidable hazard (force-push, `commit --amend`,
   `add -A`, `--no-verify`, off-trunk branch) *before* `git` runs. See
   [`internal/gitgate/gitgate.go`](https://github.com/anthony-chaudhary/fak/blob/main/internal/gitgate/gitgate.go)
   and the design note
   [`RESEARCH-git-in-kernel-prefilters-2026-06-22.md`](RESEARCH-git-in-kernel-prefilters-2026-06-22.md).
2. **Disjoint-lease admission.** Two workers may run concurrently only if their declared
   file trees are pairwise disjoint (`dos arbitrate`). The shared index is committed
   by explicit path, never `git add -A`, so a session lands exactly its own files.

The bet: **deterministic, pre-call refusal of structurally-decidable git hazards on a
shared, live trunk, with disjoint-lease admission** makes a shared tree workable without
a per-agent isolation unit — and gives the fleet a single, always-current trunk instead
of N divergent branches awaiting a merge.

## 3. The trade, named

| | Branch / worktree / VM per agent (the field, as framed 2026-06-25) | Single live trunk (`main`), current (`fak` w/ detached worktrees) vs. 2026-06-25 baseline |
|---|---|---|
| Concurrency hazard | Checkout state isolated per unit; shared `.git` refs/repo resources still exist for `git-worktree` | Refused pre-call + admitted by disjoint lease + detached checkout & optimistic CAS landing (bounded retries/refusal on contention) |
| Integration | Human merge or automated merge queue / checked gate | Single `main` integration trunk (`OFF_TRUNK` forbids branch worktrees); verified candidate CAS onto `main` |
| Divergence | Long-lived branches drift from trunk until integrated | No feature branches; detached worker checkouts can still go stale vs. moving `main` and trigger CAS retry/reconciliation |
| Cost of isolation | A branch/worktree/container/VM per agent | 2026-06-25 shared tree: none; current managed worktrees: checkout creation, private Go cache/temp disk, and validation overhead |
| Failure mode | Merge backlog; stale branches; conflict at integration time | Prefilter bypass/stateful hazard, or CAS contention / stale-base refusal requiring worker reconciliation |
| What a person still owns | Merge policy or review gate | Review and escalation on CAS/verification failure (single trunk is shared, not unreviewed) |

Neither side is free. The field pays for isolation with divergence and a merge backlog;
fak pays for a shared trunk with the burden of deciding hazards *before* they run. The
honest framing is not "fak removes the human" — it is that fak moves the human from a
**per-agent merge gate** to **review of a single live trunk**, and bets that pre-call
refusal plus disjoint leases is enough to keep that trunk safe between reviews.

## 4. Why the field gives us nothing to import

This is the load-bearing point. The field's convergence **validates** fak's contrarian
choice — everyone agrees uncoordinated multi-agent git on a shared tree is dangerous —
but because every surveyed system *avoids* the shared-tree problem rather than *solving*
it, **the field offers no importable technique for the hard part fak actually does.**

> No surveyed system adjudicates a git command *before it runs* against a live shared
> trunk and refuses it deterministically. That is fak's actual edge.

So fak's entire leverage lives in three named gaps between the current prefilter and that
edge being airtight. SOTA exists to *borrow from* for each gap, but only with the honesty
caveats below — none of it is a drop-in.

## 5. The three gaps, and where they stand today

1. **Shell-laundering evades the argv prefilter.** A hazard hidden inside `bash -c '…'`,
   a backtick subshell, `eval`, or `$(…)` never reaches the conservative tokenizer.
   *Status:* an unwrap pass now lifts quoted-shell / substitution sources back into the
   same hazard rules before the tokenizer (shipped, [#823](https://github.com/anthony-chaudhary/fak/issues/823)).
   The symlink-escape half — a path that prefix-matches a lease but resolves through a
   symlink to a target outside it — is closed on the executor side
   ([`internal/safecommit`](https://github.com/anthony-chaudhary/fak/blob/main/internal/safecommit/safecommit.go),
   `SYMLINK_ESCAPE`, [#827](https://github.com/anthony-chaudhary/fak/issues/827), CLOSED),
   resolving realpaths where the filesystem is touched and keeping
   `gitgate.treeContains` a pure logical check by design.
2. **Stateful laws a stateless prefilter cannot decide pre-call.** `OFF_TRUNK`, a peer's
   already-staged index, a foreign `MERGE_HEAD` — none are decidable from argv alone.
   *Status:* the safecommit executor now guards the peer-staged index and a foreign
   `MERGE_HEAD` before the pathspec commit
   ([#822](https://github.com/anthony-chaudhary/fak/issues/822)), and a
   `reference-transaction` hook refuses an off-trunk ref update at the git level
   ([`tools/githooks/`](https://github.com/anthony-chaudhary/fak/tree/main/tools/githooks)).
   These remain per-clone; a one-command installer + `core.hooksPath` pin so the floor is
   present on every clone is still open.
3. **Cross-machine atomicity.** Two clones on two machines committing the same trunk have
   no shared admission barrier. *Status:* `refs/fak/locks` ref-namespaced leases give
   cross-machine *visibility* ([#825](https://github.com/anthony-chaudhary/fak/issues/825)).
   Generalizing `CheckCollectiveCommit()` from single-tree to a multi-clone barrier on top
   of it ([#831](https://github.com/anthony-chaudhary/fak/issues/831)) is still open and
   buys distribution, not atomicity (see below).

## 6. Honesty caveats (carried verbatim from the research synthesis)

These travel with the epic and every child that borrows the technique. State them plainly;
do not let a borrowed name imply more than it buys.

- **`mvdan/sh` (shell-AST parse layer).** It parses shell *syntax*; it **cannot** resolve
  `$VAR`, `alias`, or `eval`'d dynamic strings — those stay out of reach and must **fail
  closed, not silently pass.** (fak shipped the unwrap pass on the standard library to
  keep the single static binary; the AST-parser acceptance box is superseded by that
  choice, not unmet.)
- **`grite`-style distributed coordination (the cross-machine barrier).** It provides
  **distribution, not atomicity**, across clones. Its reported **"78%→0%" conflict
  reduction is synthetic**, not a production measurement — treat it as a **design target,
  not evidence.**
- **Signature attestation (`sigstore`/`gitsign`).** A git SHA is **already
  content-addressed**, so a signature adds only the **envelope** — who/what attested — not
  integrity of the tree itself. Scope the claim to **identity, nothing more.**
- **"AgenticFlict"-style analyses.** They **size the concurrency-conflict problem** across
  agent fleets — how bad uncoordinated multi-agent git gets. They do **not** measure fak's
  residual after adjudication. Use them to **size the problem, never to claim fak's
  benefit.**

## 7. Non-goals

- This does **not** make the argv prefilter a full shell. Laundered/dynamic forms
  (`$VAR`, `alias`, `eval`'d strings) stay undecidable and must **fail closed.**
- A signature envelope adds **identity, not tree integrity** — the SHA already
  content-addresses the tree.
- The cross-machine broker buys **distribution/coordination, not transactional atomicity**
  across clones, and not a guarantee against a determined operator with raw `git` and shell
  access.
- None of this replaces the human review the rest of the field relies on at merge time.
  fak's bet is that deterministic pre-call refusal + disjoint leases makes a **shared live
  trunk** workable, not that it makes review unnecessary.

---

Source: the 56-agent research workflow behind epic #822 (parallel SOTA sweeps →
adversarial per-claim verification against primary sources → synthesis grounded in fak's
code). Field-prior-art claims were checked against fetched URLs; gap-status claims against
the tree at HEAD on 2026-06-25.
