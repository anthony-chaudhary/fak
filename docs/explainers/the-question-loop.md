---
title: "The question loop: how to learn a system by asking it five kinds of question"
description: "The pedagogy behind every ladder in this repo, taught as a subject in its own right: five question kinds ordered from the cheapest cognitive move to the most expensive, why a page that only asks WHY has skipped the reader past the evidence, and how to run the loop on any system you are trying to learn."
slug: the-question-loop
keywords:
  - question based learning
  - how to learn a codebase
  - Feynman technique
  - active recall
  - predict run locate adjust why
  - question loop
  - teaching ladder
  - learning by asking questions
  - self-testing
date: 2026-11-18
---

# The question loop: how to learn a system by asking it five kinds of question

> **What this is.** Every teaching ladder in this repo — the
> [kernel-development ladder](kernel-development/README.md), the
> [inference ladder](inference/README.md), the
> [inference-parallelism ladder](inference-parallelism/README.md), the
> [accelerators ladder](accelerators/README.md), the
> [caching ladder](caching/README.md) — is built on one method. This page teaches
> the method itself, so you can run it on anything: this repo, another repo, or a
> system with no repo at all. It is the *how to learn* page, not a *what fak does*
> page.

**Who this is for.** Anyone who has read a technical page, nodded along, and then been
unable to do anything with it. No fak internals assumed. If you can run a command and
read its output, you can run this loop.

**By the end you will be able to:** take any system, write five questions about it that
are actually answerable, and know which of the five you are avoiding.

## The problem this solves

Reading feels like learning and is not. You can read a page about a cache, follow every
sentence, and still be unable to say what happens when the cache is full. The failure is
not comprehension — it is that reading never *tested* you. You never had to commit to an
answer and be wrong.

The fix is old and has a name: **active recall**. Ask yourself a question, answer it
before checking, then check. The checking is where the learning happens, because that is
the moment your model of the system meets the system.

The hard part is not knowing that you should ask questions. It is knowing *which*
questions are worth asking. Most people ask one kind — "what is X?" — and stop. That
kind is the weakest of the five, because a definition can be memorized without any
understanding of the machine underneath it.

## The five kinds, cheapest first

This is the closed vocabulary. It is ordered deliberately: each kind costs more
cognitive work than the one before it, and each one tests something the previous kinds
cannot.

| # | Kind | The move | What it tests | What it cannot test |
|---|---|---|---|---|
| 1 | **PREDICT** | Commit to an outcome *before* running it | whether you have a working model, not a memorized description | whether the model is right — you have not run anything yet |
| 2 | **RUN** | Execute it and read the real output | whether your model survives contact with the machine | whether you can find the mechanism, or change it |
| 3 | **LOCATE** | Find where the mechanism actually lives | whether you can navigate the system, not just describe it | whether you understand *why* it is built that way |
| 4 | **ADJUST** | Change one input, observe the delta | whether you understand the mechanism or just its happy path | whether the design is justified |
| 5 | **WHY** | Justify the design, not describe it | whether you can defend the choice against an alternative | nothing — this is the top of the ladder |

**Why the order matters.** The order is the order of *evidence*. PREDICT and RUN put you
in contact with the machine. LOCATE and ADJUST put you in contact with the mechanism.
WHY is the only one that asks you to reason about the design — and it is worthless if you
have skipped the four below it, because you would be justifying a system you have never
touched.

This is why the rule in this repo is stated as a *debt*, not a preference: a page that
poses no question, or poses questions but never asks WHY, is **question-debt**. A page
that only asks WHY has skipped the reader past the evidence. A page that only asks
PREDICT never closes the loop.

## A picture: the loop

The five kinds are not a checklist you walk once. They are a loop, and the arrow back
from WHY to PREDICT is the part people skip.

```
                    ┌──────────────────────────────────────────┐
                    │                                          │
                    v                                          │
   ┌───────────┐  ┌───────────┐  ┌───────────┐  ┌───────────┐  ┌───────────┐
   │  PREDICT  │─>│    RUN    │─>│  LOCATE   │─>│  ADJUST   │─>│    WHY    │
   │           │  │           │  │           │  │           │  │           │
   │ commit to │  │ read the  │  │ find the  │  │ change    │  │ justify   │
   │ an answer │  │ real out- │  │ mechanism │  │ one input │  │ the       │
   │ first     │  │ put       │  │ in code   │  │ see delta │  │ design    │
   └───────────┘  └───────────┘  └───────────┘  └───────────┘  └───────────┘
        ^                                                             │
        │                                                             │
        └───────────────── new question, sharper ─────────────────────┘
```

The return arrow is the whole point. A WHY answer that does not generate a new PREDICT
is a dead end — you have explained the system to yourself, but you have not found the
next thing you do not understand. **The loop terminates when a round produces no new
question**, not when you run out of the five kinds.

## Worked example: the loop on a real mechanism

Let us run all five on one small, real thing in this repo: the **verdict fold** — the
code that takes a chain of rung decisions and collapses them to one. (The full treatment
is in [the adjudicator rung](kernel-development/level-5-the-adjudicator-rung.md);
here we only need it as a subject.)

**1 · PREDICT.** Before reading anything: a chain of three rungs returns `ALLOW`, then
`DEFER`, then `ALLOW`. What single answer comes out?

Commit to something. Most people say `ALLOW` — two of three said yes, and the middle one
abstained. Write your answer down. *This is the step that makes the rest work:* you now
have a prediction that can be wrong.

**2 · RUN.** Run it and read the output. This folds the whole registered chain over one
tool call, offline — no server, no model, no network:

```bash
go run ./cmd/fak preflight --policy examples/customer-support-readonly-policy.json \
  --tool refund_payment --args "{}" --explain
```

Read what it actually prints. The chain is not a vote — it is a fold, and the fold keeps
the **most restrictive** answer it saw. `DEFER` means "no opinion" and is skipped
entirely. So a chain of `ALLOW, DEFER, ALLOW` does come out `ALLOW` — but for a
completely different reason than the vote you probably predicted. Your model was wrong in
a way that reading alone would not have revealed, because reading would not have made you
commit.

**3 · LOCATE.** Where is the number that decides *which* answer wins? Not "in the
preflight package" — the actual assignment. Find the function that gives each verdict
kind its restrictiveness rank. (It is a `switch`, and the ranks are not evenly spaced:
the gap between the second-most and most restrictive is large on purpose.)

**4 · ADJUST.** Change one rung in the chain from `DEFER` to `DENY`. What happens to the
rungs *after* it? Predict first, then change it and look. The answer teaches you
something the previous three could not: whether the fold short-circuits or evaluates the
whole chain.

**5 · WHY.** Why does an *empty* chain return `DENY` instead of `ALLOW`? This is the
design question. The answer is not in any single line — it is the principle the whole
mechanism is built on: **the absence of a yes is a no.** Now you can defend the design
against the obvious objection ("but nothing objected, so why refuse?").

**And the loop closes.** The WHY answer generates the next PREDICT: *if absence-of-yes
is a no, what happens when the policy posture is explicitly `default_open`?* That is a
new question, one rung sharper than where you started. You are now learning the system
instead of reading about it.

## The failure modes, and how to spot them

Each failure mode is a way of stopping the loop early. They are worth naming because
they all *feel* like progress.

| Failure | What it looks like | Why it stalls you | The cure |
|---|---|---|---|
| **Definition collecting** | You can define every term and run nothing | Definitions survive without a machine underneath them | Force a RUN. If you cannot run it, you do not understand it yet |
| **Confirmation reading** | You read until you find the sentence that matches what you already thought | You never commit to a prediction, so you are never wrong | Write the PREDICT down *before* reading |
| **Skipping to WHY** | You jump to "why is it designed this way?" on page one | You are justifying a system you have never touched; the answer will be a story | Earn WHY with PREDICT/RUN/LOCATE/ADJUST first |
| **Stopping at RUN** | You can run every command and read every output | You can operate the system but not change it | Add LOCATE and ADJUST |
| **The dead-end WHY** | You answered "why" and stopped | No new question means no new learning | Ask: what does this answer make me *predict* next? |

The third row is the one this repo's rule exists to prevent. It is the most seductive
failure, because a WHY answer *sounds* like the deepest understanding. It is only deep if
you paid for it with the four cheaper questions.

## Running the loop on a system you did not write

The method does not need a teaching ladder. To run it on any system:

1. **Pick one mechanism**, not the whole system. "How does the cache evict?" not "how
   does the cache work?"
2. **Write a PREDICT before you read anything.** One sentence. It will probably be
   wrong, and that is the point.
3. **Find the cheapest way to RUN it.** A command, a test, a REPL, a print statement. If
   there is no way to run it, that is your first finding.
4. **LOCATE the mechanism** by finding the line that *decides*, not the line that
   *describes*. Comments lie; assignments do not.
5. **ADJUST one input** and predict the delta before you look.
6. **Ask WHY**, and then ask what the answer makes you predict next. If nothing, pick a
   different mechanism.

Step 6 is where most people stop and where the loop actually lives.

## Checkpoint

Answer these before moving on. They are ordered by kind, and the last one is the one that
matters.

- **[PREDICT]** You are about to read a page about a queue. What is the first question
  you should write down, and why must it come before you read?
- **[RUN]** Run the `fak preflight --explain` command from the worked example above. How
  many rungs does the printed chain have, and which one wins?
- **[LOCATE]** In the verdict fold, where is the restrictiveness rank assigned to each
  verdict kind? Name the file.
- **[ADJUST]** Change the middle rung of a three-rung chain from `DEFER` to `DENY`. What
  happens to the rungs after it, and what does that tell you about short-circuiting?
- **[WHY]** Why is a page that only asks WHY considered *debt* rather than the deepest
  form of teaching? Answer in terms of evidence, not effort.

If you can answer the WHY without having done the four above it, you have memorized this
page rather than learned it. Go back and run the command.

## Where to go next

- [The verdict fold](kernel-development/level-5-the-adjudicator-rung.md) — the worked example above, in
  full, with all five question kinds posed and answered.
- [The kernel-development ladder](kernel-development/README.md) — six rungs, each
  ending in a lab and a checkpoint you answer yourself.
- [The inference ladder](inference/README.md) — the same method applied to what
  happens between your prompt and the next token.
- [`docs/questions/`](../questions/README.md) — the *other* question loop: a ledger of
  the questions this repo asks about its own design, kept deliberately separate from the
  loop that answers them.
