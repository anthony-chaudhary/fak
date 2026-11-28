---
name: trajectory-control
description: "Operator on-ramp to `fak trajctl` — declare an objective + plan + budget, read the progress curve (`HEALTHY | STALL | DRIFT | DETOUR_OVERRUN`), and nudge only by regime. Use when steering a live objective."
metadata:
  generated-by: fak project-assets sync
  canonical: ../../../.claude/skills/trajectory-control/SKILL.md
---

# trajectory-control — declare an objective, steer by curve, nudge only by regime

> **What this does.** A long-horizon session drifts: the goal from turn 1 is
> diluted by turn 200, the context fills with operational detail, and the run
> starts optimizing for the most recent error message instead of the objective.
> A sub-agent adopts a nearby, more tractable goal and reports success on the
> wrong thing. An error opens an unbounded repair side-quest. This skill is the
> operator on-ramp to `trajctl`, fak's control plane for exactly this: give the
> thing you want to progress a **named objective with a witnessed score**, read
> its **curve** (not a snapshot), and intervene only when the curve — and the
> regime — say you should. The default action is nothing.

The one primitive carries the whole family: **anything you want to progress gets
a named score**, and every conversation about progress becomes one of two moves —
*improve the score* or *improve the scoring method*. A goal without a score is a
wish; a score without a curve is a snapshot. **Steering reads curves, never
points.** The doctrine, witness rungs, steering ladder, and SOTA anchors live in
`docs/notes/TRAJECTORY-CONTROL-SCORE-ANYTHING-2026-07-03.md` (epic **#2533**);
this skill is the runnable operator path over the shipped spine.

---

## Positioning — reach for the right trajectory skill

Three skills share the word "trajectory"; they do not overlap.

- **trajectory-control (this skill)** steers a **live** objective forward. It
  reads a progress curve against a goal you *declared* and decides whether to
  nudge the running session. Present tense, forward-looking.
- **trajectory-audit** is the *retrospective* token/cost sweep of past Claude
  Code transcripts — machine-wide I:O ratio, cache reuse, heaviest sessions,
  stuck/churn detectors. It scores *cost of past runs*, read-only, and never
  touches a live objective.
- **trajectory-garden** gardens a *recorded corpus* (`fak traj`) — near-duplicate
  queries, cost outliers, refused traces — and proposes prunes. It scores
  *notability of past turns*, not progress of a live goal.

Rule of thumb: **audit** asks "where did the tokens go?", **garden** asks "which
past turns are cruft?", **control** asks "is this run still going where I asked?"

`trajctl` is also **not** the scorecard family ([`scorecard`](../scorecard/SKILL.md) and
[`score-2x`](../score-2x/SKILL.md) fold a repo surface into a `*_debt` integer), **not**
`score-signal` (the CI-regression issue feeder), and **not** `loopdrive`'s binary
GOAL.md witness — it adds the continuous curve *between* 0 and done, importing
GOAL.md's Objective/Plan/Budget as its objective.

---

## Shipped surface vs. not-yet-shipped (be honest about the rung)

What ships today across `internal/trajctl` and `cmd/fak/trajctl.go`:

- **Data-plane leaf (`internal/trajctl`)**: Objective + ScoreRow model, four witness rungs (`W3`/`W2`/`W1`/`W0`), closed status/signal vocabularies, and the append-only JSONL ledger (`fak-trajctl/1`).
- **Shipped `fak trajctl` CLI verbs** (`cmd/fak/trajctl.go`, `cmd/fak/trajctl_score.go`, `cmd/fak/trajctl_backtest.go`, `cmd/fak/trajctl_quote.go`):
  - `declare` (`--id`, `--statement`, `--parent`, `--plan`, `--budget-turns`, `--budget-tokens`, `--from-goal`, optional `--rubric-base-url`)
  - `close` (`--id`, `--status met|abandoned`, `--force`; depth-gated by `internal/depthadmit`)
  - `depth` (`--id`; carried/declared phase count and frontier)
  - `list` (`--status active|paused|met|abandoned|open|all`)
  - `curve` (`--objective`; folds score rows into `HEALTHY | STALL | DRIFT | DETOUR_OVERRUN`)
  - `fleet` (worst-first fleet objectives view)
  - `score` (`--objective`, `--method judge`, `--base-url`, `--max-call-tokens`; appends a W1 row, never runs on the stop-hook path)
  - `scorers` (calibration leaderboard vs W3 ground truth)
  - `backtest` (`--scorer`, `--corpus`, `--incumbent`; offline qualification gate)
  - `quote`, `quote-revise`, `quote-complete`, `quote-backtest` (cost-quote lifecycle)

**Not yet shipped** as standalone CLI verbs: `fak trajctl nudge` / `steer` (the regime-gated nudge helper `trajctlNudgeBus` / `DecideNudge` exists in `cmd/fak/trajctl_nudge.go` and `internal/trajctl`, wired to the internal control bus rather than a top-level `fak trajctl` subcommand), and automatic per-turn stop-hook judge scoring. **Do not invent output for unshipped verbs** — run only the witnessed commands above.

The deterministic, runnable witness of the shipped data plane:

```bash
go test ./internal/trajctl/...     # model + witness rungs + JSONL ledger round-trip, all green
```

---

## The four operator loops

### 1. Declare an objective

Name the thing you want to progress, its plan, and its budget. An objective is
the durable record `{id, parent_id, statement, plan[], scorers[], budget,
status}`; the status vocabulary is closed: `active | paused | met | abandoned`.
Parent/child ids give you the hierarchy — epic > session goal > sub-agent
assignment > detour — so a side-quest is a *child* objective, not lost context.

- Run `fak trajctl declare --id <id> --statement "<text>" --budget-turns <N>` (or
  `--from-goal GOAL.md`) to append the objective row. Add `--plan` phases so
  `fak trajctl close --status met` can verify carried depth.
- Declare the **budget** up front (turns / tokens before escalation). An
  objective with no budget cannot detect a `DETOUR_OVERRUN`.

### 2. Read the curve, not the point

A single score is a snapshot and lies. Steering reads the **time-ordered
ScoreRows per (objective, method)** and folds them into a closed signal
vocabulary:

| signal | what the curve shows | operator read |
|---|---|---|
| `HEALTHY` | rising or plateaued-at-done progress | do nothing — the default |
| `STALL` | flat curve × high activity | the run is busy but not progressing |
| `DRIFT` | declining alignment with the objective | it is optimizing the wrong thing |
| `DETOUR_OVERRUN` | a detour past budget while the parent is paused | the side-quest ate the session |

Every score row carries a **witness rung**, same doctrine as `dos verify`:
**W3** deterministic evidence (witnessed commit, green suite, benchmark) ·
**W2** transcript/session heuristic · **W1** judge/rubric verdict · **W0**
self-report (recorded, never gates alone). Trust the curve to the height of its
rung — a W0 self-report is not a reason to act.

- Run `fak trajctl curve --objective <id>` (or `fak trajctl curve` for all open
  objectives worst-first, or `--json` for the pinned schema). Use
  `fak trajctl depth --id <id>` for carried phase progress and
  `fak trajctl scorers` for scorer calibration.

### 3. When to nudge — the regime gate

**The default action is nothing.** Intervening in a high-scoring session is harm,
not help: mid-trajectory intervention consistently *degrades* performance in
high-success regimes and helps only in low-success ones
([arXiv:2602.03338](https://arxiv.org/abs/2602.03338)). So every rung above
"annotate" sits behind the **regime gate**: *recent curve healthy ⇒ do nothing.*

The steering ladder, weakest sufficient rung wins:

```
observe → annotate (ledger only)
        → nudge   (re-anchor: re-inject objective + curve through the session steer channel)
        → warn    (advisory guard rung / exit summary)
        → suspend (structured refusal reason, e.g. TRAJECTORY_STALL)
        → escalate (operator / Slack)
```

Re-anchor content follows **checkpoint-and-re-read**: serialize objective + curve
+ plan state and read it back fresh, rather than trusting context continuity
(the most robust goal-drift mitigation in the literature —
[2505.02709](https://arxiv.org/abs/2505.02709),
[2603.03258](https://arxiv.org/abs/2603.03258)). A nudge's outcome is itself
ledgered and scored (did the curve recover after the nudge?), so the intervention
policy is calibrated from evidence, not vibes.

- **[NOT YET SHIPPED as a standalone CLI verb]** `fak trajctl nudge` is not a
  top-level subcommand yet; `trajctlNudgeBus` (`cmd/fak/trajctl_nudge.go`) and
  `DecideNudge` (`internal/trajctl`) route degrading curves onto the internal
  control bus. When driving manually, read `fak trajctl curve`, and if it is
  `HEALTHY`, keep your hands off the running session.

### 4. Budget the detour — a side-quest is a child objective

A detour is not noise to suppress — it is a **child objective with its own score
and a budget**, and the point of trajectory control is that the detour
*returns*. An error burst (or a correct-but-unrelated infra fix) opens a child
objective with a turn/token budget; `DETOUR_OVERRUN` fires the return-to-main
nudge; the detour's own score records whether the repair actually landed, and the
parent's paused time stays visible in the curve. Do not kill a recoverable
detour — score the recovery (the [DataPRM](https://arxiv.org/abs/2604.24198)
corollary: scorers that punish recoverable errors prune self-correcting runs).

### The meta loop — improve the score or improve the scorer

Scoring methods are themselves objectives. A scorer's **calibration against
witnessed outcomes** is scored like anything else — same shape as the scorecard
family's intent-vs-literal honesty stick, pointed at the scorers. Anti-gaming
fences are load-bearing: every metric gets an `intent_literal_scorecard` row; any
score that rises with session length by construction is **banned** as a steering
input; every scorer declares its termination condition (an unbounded scoring loop
is a named enemy, not an accepted risk); and scores gate **harness actions only**,
never a model reward loop.

---

## The runnable demo (honest scope)

Run the data-plane witness and the shipped `fak trajctl` CLI lifecycle:

```bash
go test ./internal/trajctl/...  # → ok  github.com/anthony-chaudhary/fak/internal/trajctl
fak trajctl list                # list open objectives in the ledger
fak trajctl curve               # fold open objectives worst-first
fak trajctl depth               # inspect carried phases and frontier
fak trajctl scorers             # scorer calibration leaderboard vs W3
```

See `docs/run-the-demos.md` for the demo entry.

---

## What to report

A short operator note, not a wall:

- the objective (statement + budget) and whether it is `active | paused | met | abandoned`,
- the **curve signal** (`HEALTHY / STALL / DRIFT / DETOUR_OVERRUN`) and the
  **witness rung** of the scores behind it — never quote a bare W0 as a reason,
- the regime-gate verdict: if `HEALTHY`, the recommendation is **do nothing**,
- for any detour, its budget, whether it overran, and whether it returned,
- honestly, which `fak trajctl` / `go test` commands ran vs. which step (e.g.
  automatic stop-hook judging or standalone `nudge` CLI) is **not yet shipped**.

Stop there. A healthy curve is a reason to keep your hands off, not to steer.
