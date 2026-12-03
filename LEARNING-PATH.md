---
title: "The fak Learning Path — a prerequisite-ordered course"
description: "A linear, prerequisite-based curriculum across every fak concept: 106 courses in six levels, from \"what is fak\" to landing an optimization in the kernel. Join at the level that matches your background and walk straight through."
---

# The fak learning path

*This page owns one job: teaching fak's ideas in prerequisite order. It is for a reader who
wants to understand the system, not evaluate it ([README](README.md)), install it
([GETTING-STARTED](GETTING-STARTED.md)), route a task ([START-HERE](START-HERE.md)), or look
a page up by name ([INDEX](INDEX.md)). Nothing here is required to run fak.*

fak is a lot of ideas stacked into one binary: an addressable KV cache that keeps long
sessions cheap to hold warm, right-model-per-call routing, and a pure-Go in-kernel model
(preferring Qwen3.8 for native-performance work per AGENTS.md) —
and, riding along on the same write-time checkpoint, a capability floor (`default_open` + FROZEN safety floor by default, with opt-in `fail_closed` / `--profile strict`), a
write-time result quarantine, and the honesty discipline that keeps every claim checkable.
This page turns all of it into one **linear, prerequisite-ordered curriculum** — a course
catalog, not a doc dump.
Each course points at the doc that already teaches it; the value added here is the
**order** and the **prerequisites**, so you always have the background a page assumes
*before* you open it.

> **Want the integrated system story first?** Take the
> [8-module flagship course](docs/courses/end-to-end-inference-agent-harness-memory.md) to
> follow one request across native inference, the agent harness, policy, context control,
> durable memory, observability, and proof. Then use this 106-course catalog to enter at the
> right prerequisite level or deepen a subsystem. The course is a guided end-to-end route;
> this page remains the prerequisite-ordered concept front door.

**You do not have to start at the beginning.** Find the row in
[Find your starting point](#find-your-starting-point) that matches your background, start
at that course, and walk forward. The catalog is a strict prerequisite order — every
course's *hard* prerequisites are lower-numbered courses — so reading top-to-bottom never
lands you on a concept whose prerequisite you have not met yet.

106 courses, six levels (100 → 600), from "what is fak" to landing an optimization into
the kernel. The readings are the docs you would read anyway; the path is what stops you
reading them in the wrong order.

> To run your first local model, follow the [README](README.md#try-fak). Start the course at **FAK 101**.

## Learn without mysteries

Do not memorize fak's nouns first. Use the same five-step loop whenever you want to
understand or change a process:

1. **Predict** one observable result in plain language.
2. **Run** the smallest real command that can prove you wrong.
3. **Locate** the winning rule in the output and then in the named config or source.
4. **Adjust one input** while keeping everything else fixed.
5. **Rerun** and explain why the result changed. If you cannot, the mechanism is still a
   mystery; follow the winning rule one level deeper before adding machinery.

That loop separates three questions that are easy to conflate:

- **What happened?** Read the verdict or measurement.
- **Why did it happen?** Read the winning rung and reason; `DEFER` means “this rung did
  not decide,” not “allow.”
- **What can I change?** Change the input owned by that winning rung, not an unrelated
  downstream setting.

### Five-minute policy lab: predict, inspect, adjust

This lab needs no key, model, or GPU. It uses the real policy fold rather than a diagram.
Start by predicting all three outcomes, then run:

```powershell
fak preflight --policy examples/customer-support-readonly-policy.json --tool refund_payment --args "{}" --explain
fak preflight --policy examples/customer-support-readonly-policy.json --tool search_kb --args "{}" --explain
fak preflight --policy examples/customer-support-readonly-policy.json --tool mystery_action --args "{}" --explain
```

The expected winners are deliberately different:

| Tool | Result | Plain-language reason | Policy input to inspect |
|---|---|---|---|
| `refund_payment` | `DENY / POLICY_BLOCK` | The manifest names this tool in `deny`. | `deny.refund_payment` |
| `search_kb` | `ALLOW` | The tool matches the `search_` allow prefix. | `allow_prefix` |
| `mystery_action` | `DENY / DEFAULT_DENY` | No rule grants the unknown tool. | `posture: fail_closed` |

The same method holds when the input is unfriendly. These are argument-rule cases, not
global claims that every tool needs arguments or that every call has one fixed size cap:

| Input class | One input change | Expected result | Winning rule |
|---|---|---|---|
| Empty required argument | Remove a value required by a positive path constraint. | `DENY / POLICY_BLOCK` | The `allow_glob` rule cannot prove that a missing value is contained. |
| Oversized string argument | Grow one scalar past its policy-declared byte bound. | `DENY / OVERSIZE` | The matching `max_bytes` argument rule. |
| Malformed quote-wrapped argument | Open a quote in a constrained value without closing it. | `DENY / MALFORMED` | Canonicalization fails closed and returns a bounded repair hint. |
| Hostile denied argument | Make one scalar match its policy-declared deny expression. | `DENY / POLICY_BLOCK` | The matching `deny_regex` rule; the witness names the rule, not the input. |

`TestMysteryFreeAdjustmentEdgeAdversarial` drives all four rows through the real
adjudicator and checks that both learning documents keep the same table. Run the full
edge/adversarial witness with:

```powershell
go test ./internal/adjudicator -run 'Edge|Adversarial' -v
```

Now change exactly one policy fact in a temporary copy and predict the new result:

```powershell
$p = Get-Content examples/customer-support-readonly-policy.json | ConvertFrom-Json
$p.allow += "mystery_action"
$tmp = Join-Path $env:TEMP "fak-learning-policy.json"
$p | ConvertTo-Json -Depth 10 | Set-Content $tmp
fak preflight --policy $tmp --tool mystery_action --args "{}" --explain
```

The last verdict should be `ALLOW`: the same call now has one affirmative policy rule.
The original manifest is untouched. To continue investigating, use the trace's winner:
`adjudicator.Adjudicator` leads to [`internal/adjudicator`](internal/adjudicator), while the
manifest format and safe editing workflow live in
[`docs/fak/policy-guide.md`](docs/fak/policy-guide.md). This is the pattern for every later
course: predict → run → locate → adjust one thing → rerun. For a cross-process map of the deciding evidence and owned knobs, use the [`mystery-free adjustment atlas`](docs/fak/mystery-free-adjustment-atlas.md).

## How to read a course

Each course is one entry shaped like a syllabus line:

- **Prerequisites** — *hard* dependencies. These will block this course's lab or
  checkpoint if you skip them, and they are always lower-numbered, so they sit above this
  course in the catalog.
- **Background** — *context* prerequisites: helpful framing you can defer. Skipping them
  costs you some "why", not the ability to do the lab.
- **You'll be able to** — the concrete skills the course certifies.
- **Read** — the canonical doc(s). This is the actual course material.
- **Lab** — a command you can run (most need no key, model, or GPU) or a hands-on task.
- **Checkpoint** — answer it (or do it) to certify yourself before moving on. If you can
  clear a level's checkpoints, you have met the `assumed_passed` bar for the next level.

Honesty carries through the whole catalog: where a number is **SIMULATED** or a proof is
**OPEN**/**REFUTED**, the checkpoint says so. The headline multipliers are stated against
the *naive* baseline and the *tuned-SOTA* baseline separately, never blended — see
**FAK 605**.

**Why the checkpoints are shaped that way.** Every checkpoint in this catalog is a
question, not a summary, and the questions are ordered from the cheapest cognitive move
to the most expensive — predict, run, locate, adjust, why. That ordering is a method, not
a house style, and it is taught as a subject in its own right at
[the question loop](docs/explainers/the-question-loop.md): five question kinds, the
failure mode each one cures, and how to run the loop on any system you are trying to
learn. Read it first if a checkpoint ever feels like a quiz rather than a test.

## Find your starting point

Start at the course in the **Start** column, then follow the **Route** straight through
to the destination. The route already lists every hard dependency in between, in order —
so you can join mid-catalog without hitting a wall. Anyone can also just start at
**FAK 101** and read every course in number order.

| Your background | Start | Route (in order) → destination |
|---|---|---|
| Total newcomer — knows what an AI agent and a tool call are, nothing else | **FAK 101** | FAK 101 → FAK 102 → FAK 103 → FAK 104 → FAK 105 |
| App dev who only calls an LLM API and wants governance with minimal agent rewrite | **FAK 101** | FAK 101 → FAK 102 → FAK 103 → FAK 104 → FAK 105 → FAK 207 → FAK 301 → FAK 310 → FAK 501 → FAK 502 → FAK 503 → FAK 511 |
| Platform / SRE who already runs vLLM or SGLang in production | **FAK 201** | FAK 201 → FAK 103 → FAK 207 → FAK 301 → FAK 303 → FAK 304 → FAK 310 → FAK 501 → FAK 502 → FAK 503 → FAK 504 → FAK 505 → FAK 507 → FAK 314 → FAK 510 → FAK 535 |
| Security engineer who already knows prompt injection, default-deny, reference monitors | **FAK 105** | FAK 105 → FAK 207 → FAK 103 → FAK 301 → FAK 302 → FAK 303 → FAK 304 → FAK 305 → FAK 306 → FAK 307 → FAK 308 → FAK 309 → FAK 310 → FAK 311 → FAK 312 → FAK 313 → FAK 314 → FAK 315 → FAK 318 |
| ML-systems / kernel hacker who wants the in-kernel model and compute HAL | **FAK 201** | FAK 201 → FAK 205 → FAK 207 → FAK 210 → FAK 401 → FAK 521 → FAK 522 → FAK 523 → FAK 524 → FAK 525 → FAK 526 → FAK 404 → FAK 405 → FAK 406 → FAK 527 → FAK 528 → FAK 529 → FAK 530 → FAK 532 |
| Engineer who can run the model but cannot explain how a forward pass is split across workers | **FAK 521** | FAK 521 → FAK 536 → FAK 537 → FAK 538 → FAK 539 → FAK 540 |
| Memory / RAG engineer focused on what fak persists, forgets, and reuses | **FAK 202** | FAK 202 → FAK 203 → FAK 201 → FAK 205 → FAK 207 → FAK 301 → FAK 303 → FAK 310 → FAK 316 → FAK 307 → FAK 407 → FAK 409 → FAK 402 → FAK 401 → FAK 412 → FAK 413 → FAK 414 |
| Compliance / audit / governance engineer (journal, provenance, deletion, honesty discipline) | **FAK 105** | FAK 105 → FAK 207 → FAK 103 → FAK 301 → FAK 303 → FAK 310 → FAK 311 → FAK 312 → FAK 313 → FAK 314 → FAK 315 → FAK 317 → FAK 404 → FAK 405 → FAK 406 → FAK 411 → FAK 601 → FAK 602 → FAK 606 → FAK 614 → FAK 307 → FAK 616 |
| Contributor / autonomous agent landing an optimization into the kernel | **FAK 207** | FAK 207 → FAK 208 → FAK 209 → FAK 210 → FAK 614 → FAK 615 → FAK 616 → FAK 617 |
| Operator who has run `fak` but never read the kernel — wants the tool, not the theory | **FAK 105** | FAK 105 → FAK 712 → FAK 701 → FAK 703 → FAK 711 → FAK 702 → FAK 704 → FAK 705 → FAK 706 → FAK 707 → FAK 708 → FAK 709 → FAK 710 |

> The **Route** is the *hard-dependency* path. You can read the context prerequisites
> noted on each course later (or never) without breaking a lab.

**Companion ladder for the last row.** If your destination is *landing an optimization
into the kernel*, the courses above give you the prerequisites; the six-rung teaching
ladder at [`docs/explainers/kernel-development/`](docs/explainers/kernel-development/README.md)
gives you the practice, question by question — rung 1 *what is kernel development*, rung 2
*where does my code attach*, rung 3 *does it preserve behavior*, rung 4 *is it actually a
win*, rung 5 *the other kernel* (the adjudicator rung), rung 6 *the frontier*. Read it
alongside **FAK 615**; each rung ends with a lab and a checkpoint you answer yourself.

**Companion ladders for the ML-systems row.** That route ends at **FAK 530** (the Compute
HAL seam) and **FAK 532**. Two five-rung teaching ladders cover the same ground from the
other direction, question by question, with every claim pinned to a real file:

- [`docs/explainers/inference/`](docs/explainers/inference/README.md) — *what the forward
  pass is*: tokens, the forward pass, inside a block, prefill vs decode, and what changes at
  scale. Read it before **FAK 522** if the loop itself is not yet concrete; it is the
  plain-language companion to **FAK 522–526** and **FAK 529**.
- [`docs/explainers/accelerators/`](docs/explainers/accelerators/README.md) — *where it
  runs*: why not just the CPU, the HAL seam, Vulkan, ROCm, and the Vulkan-versus-ROCm
  head-to-head. Read it alongside **FAK 530**; it is the practice to that course's theory.

## The level ladder

Read the ladder performance-first: L400's cache reuse and the in-kernel model are the
headline payoff, and the L300 security floor rides the same write-time checkpoint rather
than sitting on a separate path.

```
L100  Orientation .................. what fak is, the one idea, the two gates      (start cold)
  |
L200  Foundations .................. KV cache, context != memory, content addressing,
  |                                  the frozen ABI, the proofs method
  +--> L300  Security Core ......... the in-process capability floor (default_open + safety floor; opt-in fail_closed) + write-time wall
  +--> L400  Performance Core ...... cache reuse, addressable eviction, the scaling laws
            |
            +--> L500  Serving / Integration / In-Kernel Model
                       run & harden the gateway, repoint one base URL, the pure-Go model + HAL
                       |
                       +--> L600  Mastery .. benchmarks, the honesty discipline, extend the kernel
                       +--> L700  Operator Surface .. the shipped verbs and binaries you drive directly
```

Each level states the courses it assumes you can already pass. If you can clear those
checkpoints, you are qualified to start there.

| Level | Theme | Assumes you can pass |
|---|---|---|
| **L100 — Orientation** | The plain category, the syscall framing, the two gates, the recurring vocabulary, and how to prove the boundary is real in two minutes. | — (start cold) |
| **L200 — Foundations** | The handful of mechanisms every later claim rests on: the KV cache, context-vs-memory durability, the four memory layers, content addressing, the frozen ABI, and the proofs method. | FAK 101, FAK 102, FAK 103, FAK 104, FAK 105 |
| **L300 — The Security Core** | The reference monitor, the policy lifecycle, the rungs (preflight, plan-CFI, witness, stewards, rate-limit, escalation), the write-time result gate, canonicalization, IFC, provenance, durability, and code-linting at the same boundary. | FAK 105, FAK 207 |
| **L400 — The Performance Core** | Why agents stress the cache, prefill-elimination economics, the addressable/bijective KV-MMU, RadixAttention reuse, the vDSO, durable session recall, and the first-order scaling law (incl. cache legality and residency). | FAK 201, FAK 205, FAK 310 |
| **L500 — Serving, Integration, and the In-Kernel Model** | Running and hardening the gateway (`fak serve`, `fak l3-serve` / `fak l3serve`), the gateway drop guarantee, repointing existing agents at one base URL, the framework cookbook, the pure-Go in-kernel model + compute HAL with oracle parity (preferring Qwen3.8 for native performance per AGENTS.md), the GPU lease, and the inference-and-parallelism ladder (FAK 536–540: the token loop, the layer loop, pipeline parallelism, tensor and expert parallelism, and the honest frontier). | FAK 105, FAK 301, FAK 304, FAK 310 |
| **L600 — Mastery** | Honest baselines and the benchmark authority, the fleet/web/parity results, the AgentDojo red-team, the claims ledger and status gates, the additive ABI + architest, the RSI ship-gate, the three-gate leaf pattern, and the dispatch loop. | FAK 207, FAK 208, FAK 209, FAK 210 |
| **L700 — The Operator Surface** | The surfaces an operator drives directly: the launchers and front doors, the standalone binaries, fleet and host supervision, trunk hygiene, guard and policy, the self-measurement folds, the issue queue, cache economics, benchmarks, code intelligence, trajectory analytics, and the landing machinery. | FAK 105 |

### Companion ladders (same subject, five audiences each)

The courses above are the prerequisite-ordered *catalog*. Two explainer ladders are the
same material written five times, once per reader, for when you want the idea before the
course:

- [The memory-hierarchy ladder](docs/explainers/memory-hierarchy/README.md) — where the
  numbers live while the model runs, from registers through SRAM, HBM/VRAM, and host DRAM
  to NVMe. The ground-up companion to **FAK 521–530** and the L500 in-kernel model: read
  Level 1 cold, Level 3 before you open a `.cu` file, Level 4 before you tune serving.
- [The caching ladder](docs/explainers/caching/README.md) — what to keep close, and why.
  The companion to **FAK 201** and the L400 performance core.

---

## The catalog

## L100 — Orientation: what fak is and the one idea

**Theme.** The plain category, the syscall framing, the two gates, the recurring vocabulary, and how to prove the boundary is real in two minutes.

**Who joins here.** A total newcomer, or anyone who has never seen fak. You only need to know what an AI agent is, what a tool call is, and roughly what a model server (vLLM, llama.cpp) does. Start here if any of fak's one-liners ('untrusted program', 'two gates', 'security == reuse') are not yet obvious to you.

| Course | Hard prerequisites |
|---|---|
| **FAK 101** — What fak Is: One Binary Between Agent and Tools | — |
| **FAK 102** — The Core Move: Untrusted Program, Tool-Call-as-Syscall (and the Word List) | **FAK 101** |
| **FAK 103** — The Parable and the Two Gates | **FAK 102** |
| **FAK 104** — The Convergence: Security Boundary == Reuse Boundary | **FAK 103** |
| **FAK 105** — Adoption Rungs and the 2-Minute Honest Proof | **FAK 104** |

### FAK 101 — What fak Is: One Binary Between Agent and Tools

**Prerequisites:** —

**You'll be able to:**
- State in one sentence what fak is and name one thing it explicitly is NOT (it is not a faster model server)
- Name two of the four questions fak owns that a token engine leaves open
- Build the single binary and print its version

**Read:** [`README.md`](README.md), [`START-HERE.md`](START-HERE.md), [`docs/FAQ.md`](docs/FAQ.md)

**Lab:**
```bash
go run ./cmd/fak version          # confirm the single binary builds and prints its version
go run ./cmd/fak version modules -top 10  # version-everything: per-module rev+date over the tree (the fak-module-versions/1 ledger, 410 modules)
```

**Checkpoint:** In one sentence, state what fak is and name one thing it is explicitly NOT. Name two of the four questions fak owns that token engines leave open.

### FAK 102 — The Core Move: Untrusted Program, Tool-Call-as-Syscall (and the Word List)

**Prerequisites:** **FAK 101**

**You'll be able to:**
- Reframe the model as an untrusted program and each tool call as a syscall on a controlled path
- Explain why an in-process capability-floor check (such as `fail_closed` default-deny) differs structurally from a pre-tool hook or a second 'is this safe?' model
- Pin the recurring vocabulary: preflight (before-gates) vs inflight (during-state) vs prefill (KV economics), plus adjudicator/fold/rung/monitor/admit
- Run a denied call under a `fail_closed` policy and read the `DEFAULT_DENY` verdict

**Read:** [`docs/concepts-and-story.md`](docs/concepts-and-story.md), [`docs/fak/faq.md`](docs/fak/faq.md), [`docs/glossary.md`](docs/glossary.md), [`README.md`](README.md)

**Lab:**
```bash
go run ./cmd/fak preflight --policy examples/customer-support-readonly-policy.json --tool create_user --args '{}'  # adjudicated under fail_closed -> DENY DEFAULT_DENY
```

**Checkpoint:** Explain why putting the check ON the same in-process call path (with opt-in `fail_closed` default-deny or the default `default_open` structural floor) is structurally different from a pre-tool hook or an LLM judge. Then disambiguate preflight vs inflight vs prefill, and say what 'the lever was never wired up' means concretely.

### FAK 103 — The Parable and the Two Gates

**Prerequisites:** **FAK 102**

**You'll be able to:**
- Map the night-shift-clerk parable onto fak mechanisms: locked drawer, screened notes, imperfect screener
- Name the two independent gates (the lock/capability floor and the wall/quarantine) and what each protects against
- Explain why the detector on top is treated as evadable by design and why that does not weaken the floor

**Read:** [`docs/concepts-and-story.md`](docs/concepts-and-story.md), [`docs/fak/faq.md`](docs/fak/faq.md), [`README.md`](README.md)

**Lab:**
```bash
go run ./cmd/fak preflight --policy examples/customer-support-readonly-policy.json --tool refund_payment --args '{}'  # the lock: DENY POLICY_BLOCK
```

**Checkpoint:** Name the two gates and what each protects against (effect vs. context entry). Why is an attacker beating TWO gates harder than fooling one classifier, and why is the detector deliberately treated as evadable?

### FAK 104 — The Convergence: Security Boundary == Reuse Boundary

**Prerequisites:** **FAK 103**

**You'll be able to:**
- Explain how one write-time gate is simultaneously a security act and an optimization act
- State the two honest fences on the convergence (which workload, which metric it does NOT win)

**Read:** [`README.md`](README.md), [`docs/concepts-and-story.md`](docs/concepts-and-story.md)

**Lab:** Inspect the workload, baseline and receipt for one [cache reuse result](docs/cache-value-rollup.md).

**Checkpoint:** Explain how one write-time gate is both security and optimization. State the two honest fences: which workload it is a win for, and which metric (raw GPU throughput) it does NOT win.

### FAK 105 — Adoption Rungs and the 2-Minute Honest Proof

**Prerequisites:** **FAK 104**

**You'll be able to:**
- List the three adoption rungs (front your model / offline kernel / fused in-kernel model) least-to-most committed and pick a starting rung
- Identify which rung unlocks the reuse win and the self-host fence on it
- Run the 2-minute proof (a structural DENY and an ALLOW) and read the headline numbers against SOTA, not a strawman

**Read:** [`docs/fak/tutorial.md`](docs/fak/tutorial.md), [`README.md`](README.md), [`START-HERE.md`](START-HERE.md)

**Lab:**
```bash
go run ./cmd/fak preflight --policy examples/customer-support-readonly-policy.json --tool refund_payment --args '{}' && go run ./cmd/fak preflight --policy examples/customer-support-readonly-policy.json --tool search_kb --args '{}'
```

**Checkpoint:** List the rungs least-to-most committed and say which most adopters should start at and why. Run the proof and report both verdicts; state what ~60x compares against vs ~4x, what is SIMULATED, and what the prior-art audit scored (0/29-novel) and what the contribution actually is.

---

## L200 — Foundations: the load-bearing mechanisms

**Theme.** The handful of mechanisms every later claim rests on: the KV cache, context-vs-memory durability, the four memory layers, content addressing, the frozen ABI, and the proofs method.

**Who joins here.** Someone comfortable with the orientation framing who wants the underlying mechanics. Join here if you already know fak is a governing binary and want to understand the KV cache, content-addressed stores, and how the repo proves things before you touch the security or performance cores.

**Assumes you can already pass:** **FAK 101**, **FAK 102**, **FAK 103**, **FAK 104**, **FAK 105**.

| Course | Hard prerequisites |
|---|---|
| **FAK 201** — What a KV Cache Is and Why Reuse Is Always a Prefix | **FAK 105** |
| **FAK 202** — Context Is Not Memory: The Truth-Duration Axis | **FAK 105** |
| **FAK 203** — Why Memory Systems Get Promotion Backwards | **FAK 202** |
| **FAK 204** — The Four Layers of Agent Memory | **FAK 201** |
| **FAK 205** — Content-Addressed Blob Store (CAS) | **FAK 201** |
| **FAK 206** — cachemeta: Payload-Free Binding Keys | **FAK 205** |
| **FAK 207** — The Proofs Method: Theorem, Witness, Verdict, DOS | **FAK 105** |
| **FAK 208** — The Frozen Additive-Only ABI and Registry Seams | **FAK 207** |
| **FAK 209** — architest: Layered DAG, Tier Rules, and Hot-Path Hygiene | **FAK 208** |
| **FAK 210** — The Reference/Approx Correctness Contract | **FAK 207** |

### FAK 201 — What a KV Cache Is and Why Reuse Is Always a Prefix

**Prerequisites:** **FAK 105**

**You'll be able to:**
- Explain why token i's K/V depends only on tokens 0..i and why causality forces reuse to be a prefix
- Predict that a change at position N invalidates everything from N on
- Run the offline prefix-divergence script and watch longest-common-prefix reuse climb on an append-only loop

**Read:** [`docs/explainers/kv-cache-agentic-context.md`](docs/explainers/kv-cache-agentic-context.md), [`docs/glossary.md`](docs/glossary.md)

**Lab:**
```bash
Run the offline prefix-divergence script from the doc: feed it JSONL of {"turn": i, "tokens": [...]} per line and watch the longest-common-prefix reuse climb toward 100% on an append-only loop.
```

**Checkpoint:** Explain why token i's K/V depends only on tokens 0..i, and why that causality forces reuse to be a prefix rather than an arbitrary mid-sequence span. Then state the prefill-vs-prefix distinction the glossary pins.

### FAK 202 — Context Is Not Memory: The Truth-Duration Axis

**Prerequisites:** **FAK 105**
  ·  **Background:** **FAK 201**

**You'll be able to:**
- Distinguish context from memory by truth-duration, not size, recency, or location
- Sort facts into context-only vs memory-worthy using verb/tense cues
- Explain why two surface-identical facts can be different durability classes

**Read:** [`docs/CONTEXT-IS-NOT-MEMORY.md`](docs/CONTEXT-IS-NOT-MEMORY.md)

**Lab:**
```bash
List 5 facts you'd tell an assistant today and sort each into context-only (let it expire) vs memory-worthy (durable), then state the verb/tense cue that decided each.
```

**Checkpoint:** Explain why "it's raining here now" and "I live somewhere it rains" are the same surface fact but different durability classes, and which one must never be promoted to memory.

### FAK 203 — Why Memory Systems Get Promotion Backwards

**Prerequisites:** **FAK 202**

**You'll be able to:**
- Show that overflow, recency, salience, and explicit-save are all proxies for 'relevant to now' (i.e. context, not durability)
- Name the single root cause shared by 'the ephemeral promoted' and 'the durable dropped'
- Diagnose a write trigger by the present-moment proxy it actually measures

**Read:** [`docs/CONTEXT-IS-NOT-MEMORY.md`](docs/CONTEXT-IS-NOT-MEMORY.md)

**Lab:**
```bash
For each of overflow/summarization, recency, salience scoring, and explicit user-save, write one sentence naming the present-moment proxy it measures and one ephemeral fact it would wrongly promote.
```

**Checkpoint:** Name the single root cause shared by 'the ephemeral promoted' and 'the durable dropped' failures, and why it is one bug, not two.

### FAK 204 — The Four Layers of Agent Memory

**Prerequisites:** **FAK 201**
  ·  **Background:** **FAK 205**

**You'll be able to:**
- Separate routing (where), addressing (name), fusion (zero-copy arena), and semantics (mutate/isolate/attribute/gate) as four distinct problems
- Apply the one-line test (is this true of a frozen single-writer cache that merely moved/named/co-located?) to classify a claim
- Place fak in the semantics layer and explain why it does not compete on raw throughput

**Read:** [`docs/MEMORY-LAYERS-EXPLAINER.md`](docs/MEMORY-LAYERS-EXPLAINER.md)

**Lab:**
```bash
Apply the one-line test to five sentences (e.g. 'two readers share one cell by digest', 'evict a poisoned span from the middle and survivors stay byte-correct') and label each routing/addressing/fusion vs semantics.
```

**Checkpoint:** Using the Docker<->Kubernetes analogy, explain why 'a KV router is not a better memory MMU' and which layer fak occupies.

### FAK 205 — Content-Addressed Blob Store (CAS)

**Prerequisites:** **FAK 201**

**You'll be able to:**
- Explain why making the address the sha256 of the bytes gives free dedup and a faithful Ref backend
- Show why byte-identical Puts from distinct arrays collapse to one digest while the inline path is not deduped
- State what is in-scope vs out-of-scope (durability, GC, collision-resistance)

**Read:** [`docs/proofs/blob.md`](docs/proofs/blob.md)

**Lab:**
```bash
go test ./internal/blob/ -count=1 -timeout 120s -run 'TestPutSmallInlineRoundTrip|TestPutLargeBlobRoundTrip|TestContentDedup' -v
```

**Checkpoint:** Explain why two Puts of byte-identical content from DISTINCT backing arrays collapse to one blob with one digest, and why the inline path (len<=256) is deliberately NOT deduped.

### FAK 206 — cachemeta: Payload-Free Binding Keys

**Prerequisites:** **FAK 205**

**You'll be able to:**
- Explain why a deterministic, injective fold (null-separated sha256) over binding axes guarantees no false hit
- Show why the 0x00 separator rules out 'ab'+'c' vs 'a'+'bc' aliasing
- Explain why a partial-axis match yields a typed MISS/FAULT rather than a wrong serve, and why provider telemetry is excluded from invalidation

**Read:** [`docs/proofs/cachemeta.md`](docs/proofs/cachemeta.md)

**Lab:**
```bash
go test ./internal/cachemeta/ -count=1 -timeout 120s -run 'TestManifestBindingDigestIsDeterministicOverBindingAxes|TestCheckResidentClaimRefusesBindingMismatch|TestPlanExternalInvalidationsDropsRemoteKVAndReferencingAttentionIndex' -v
```

**Checkpoint:** Why does the 0x00 field separator make the fold injective on the tuple? Explain how a near-collision (some axes equal) yields a typed MISS/FAULT rather than a wrong serve.

### FAK 207 — The Proofs Method: Theorem, Witness, Verdict, DOS

**Prerequisites:** **FAK 105**

**You'll be able to:**
- Distinguish the four verdicts (PROVEN / REFUTED / OPEN / SCOPED-OUT)
- Explain why a structurally-deterministic function with no repeated-call test stays OPEN, not PROVEN
- Explain what dos commit-audit adds on top of a green witness

**Read:** [`docs/proofs/00-METHOD.md`](docs/proofs/00-METHOD.md), [`docs/proofs/README.md`](docs/proofs/README.md)

**Lab:**
```bash
go test ./internal/architest ./internal/abi ./internal/adjudicator ./internal/shipgate
```

**Checkpoint:** Distinguish the four verdicts and explain why a structurally-deterministic function with no repeated-call test stays OPEN rather than PROVEN, plus what dos commit-audit adds on top of a green witness.

### FAK 208 — The Frozen Additive-Only ABI and Registry Seams

**Prerequisites:** **FAK 207**

**You'll be able to:**
- Name the only sanctioned way to add a new admission rung or engine (a new package + one Register*() call)
- Explain why renumbering an existing VerdictKind fails TestABIGoldenFreeze while appending a new value does not
- Explain why a shared spine that changes breaks every dependent worker in a multi-session tree

**Read:** [`ARCHITECTURE.md`](ARCHITECTURE.md), [`EXTENDING.md`](EXTENDING.md), [`docs/proofs/abi+architest.md`](docs/proofs/abi+architest.md)

**Lab:**
```bash
go test ./internal/abi/ -run 'TestABIGoldenFreeze|TestClosedReasonVocabulary' -v
```

**Checkpoint:** Name the only sanctioned way to add a new admission rung or engine, and explain why a renumber of an existing VerdictKind fails the golden freeze while appending a new value does not.

### FAK 209 — architest: Layered DAG, Tier Rules, and Hot-Path Hygiene

**Prerequisites:** **FAK 208**

**You'll be able to:**
- State the five tiers (root -> foundation -> mechanism -> composer -> integrator) and what an upward import produces
- Explain why the decision-path packages must never import os/exec
- Explain why the architest gate is build-tag-blind

**Read:** [`docs/proofs/abi+architest.md`](docs/proofs/abi+architest.md), [`ARCHITECTURE.md`](ARCHITECTURE.md), [`SUBSYSTEM-CHECKS.md`](SUBSYSTEM-CHECKS.md)

**Lab:**
```bash
go test ./internal/architest/ -run 'TestNoUpwardImports|TestHotPathHasNoExec|TestEveryPackageDeclaresTier' -v
```

**Checkpoint:** State the five tiers and explain what failure a leaf importing a higher-tier package produces, and why a spawned subprocess on the decide path would kill the in-process syscall thesis.

### FAK 210 — The Reference/Approx Correctness Contract

**Prerequisites:** **FAK 207**

**You'll be able to:**
- Explain why Reference is held to max|delta|=0 plus the argmax oracle while Approx is held to argmax-exact plus a declared logit-cosine threshold
- Explain why a CUDA or quant backend declares Approx, not Reference
- Explain what RequireReference(b) prevents

**Read:** [`EXTENDING.md`](EXTENDING.md), [`docs/proofs/00-METHOD.md`](docs/proofs/00-METHOD.md)

**Lab:**
```bash
go test ./internal/compute/
```

**Checkpoint:** Explain why a CUDA backend declares Approx not Reference, and what RequireReference(b) prevents.

---

## L700 — The Operator Surface

**Theme.** The surfaces an operator drives directly: the launchers and front doors, the standalone binaries, fleet and host supervision, trunk hygiene, guard and policy, the self-measurement folds, the issue queue, cache economics, benchmarks, code intelligence, trajectory analytics, and the landing machinery. Every course here names real shipped surfaces and gives you a lab you can run.

**Who joins here.** Someone who can already pass L100 and has run `fak` at least once. You do not need to have read the kernel. Start here if you are about to operate a fleet, land a change, or measure something -- and you want the tool that does it, not the theory underneath it.

| Course | Hard prerequisites |
|---|---|
| **FAK 712** — The launcher and harness front doors | **FAK 105** |
| **FAK 701** — The standalone binaries under `cmd/` | **FAK 105** |
| **FAK 702** — Fleet, host, and service supervision | **FAK 105**, **FAK 301** |
| **FAK 703** — Trunk hygiene, work-in-progress, and shared plumbing | **FAK 105** |
| **FAK 704** — Guard, policy, and safety | **FAK 310** |
| **FAK 705** — Scorecards, debt dispatchers, and RSI folds | **FAK 207** |
| **FAK 706** — Issues, projects, and operator reporting | **FAK 105** |
| **FAK 707** — Context, cache, and token economics | **FAK 201**, **FAK 401** |
| **FAK 708** — Model, kernel, and hardware benchmarks | **FAK 210** |
| **FAK 709** — Code intelligence, papers, and big-doc paging | **FAK 201**, **FAK 210** |
| **FAK 710** — Trajectory, Tool, and Partner-Runtime Analytics | **FAK 105** |
| **FAK 711** — Landing, Worktrees, and the Trunk Contract | **FAK 105** |

### FAK 712 — The launcher and harness front doors

**Prerequisites:** **FAK 105**

**You'll be able to:**
- Launch a wrapped agent against a local fak serve backend and read the dry-run plan before anything starts: `fak claude` starts Claude Code pointed at the fak gateway, and `fak pi` starts the Pi coding agent the same way.
- Explain why `fak claude` refuses to trust an inherited `ANTHROPIC_BASE_URL` that names Anthropic's own API — the desktop app exports it into every child shell, so trusting it would aim a local launch at the real Anthropic endpoint.
- Generate shell completion so the verb set is discoverable, and read a model's scope hint before handing it a task: `fak completion bash` prints the completion script, and `fak harnesshint --model <id>` prints that model's posture, turn cap, and context budget.
- Say what `internal/opencoderesume` verifies before a resume launch, and why an unverified id is refused instead of retried.
- Pull a pinned skill catalog with `internal/skilldiscovery` and explain why the index digest must be trusted independently of the download.

**Read:** [`cmd/fak/claude_launcher.go`](cmd/fak/claude_launcher.go), [`cmd/fak/pi_launcher.go`](cmd/fak/pi_launcher.go), [`cmd/fak/completion.go`](cmd/fak/completion.go), [`cmd/fak/harnesshint.go`](cmd/fak/harnesshint.go), [`internal/opencoderesume/doc.go`](internal/opencoderesume/doc.go), [`internal/skilldiscovery/discovery.go`](internal/skilldiscovery/discovery.go)

**Lab:**
```bash
go run ./cmd/fak claude --dry-run   # prints the env + command it WOULD run; nothing launches
go run ./cmd/fak pi --dry-run       # same for Pi: backend, model, context envelope, command
go run ./cmd/fak harnesshint --model gemini-3.8-flash   # model-relative scope hint
go run ./cmd/fak completion bash    # the bash completion script, listing every verb
```

**Checkpoint:** Run `fak claude --dry-run` and `fak pi --dry-run` — what does each print that proves nothing launched? Then: you are handed an OpenCode session id you have never seen — what does `internal/opencoderesume` return, and why is that the safe answer?

### FAK 712 — Surface index

| Surface | What it does |
|---|---|
| `fak claude` | Launches Claude Code against a fak serve gateway; defaultClaudeAddr trusts ANTHROPIC_BASE_URL only when it is not Anthropic's own API; --dry-run prints env+command and exits. |
| `fak pi` | Launches the Pi coding agent against fak serve; runPi resolves backend/model/context envelope then execs pi; --dry-run prints the plan and exits without launching. |
| `fak agentx` | Runs a concurrent multi-agent benchmark against an OpenAI-compatible endpoint; --selfcheck runs a hermetic SIMULATED pass and --validate admits an existing receipt as evidence. |
| `fak agentdemo` | cmdAgentDemo calls runAgent with --offline, running the deterministic offline mock planner A/B that a bare `fak agent` used to run; no network or key. |
| `fak client` | `fak client health|ping [--url]` calls fakclient.New(url).Health and prints OK; unknown subcommands print usage and exit 2. |
| `fak completion` | Generates a bash, zsh, or fish completion script for the fak verb set; runCompletion switches on the shell name and writes the script to stdout. |
| `fak harness-hint` | Resolves a model id to a ScopeHint via harnesshint.ResolveHint and prints posture, max turns, and context budget; dispatched at main.go:393. |
| `fak harnesshint` | Same handler as `fak harness-hint`: both spellings dispatch to cmdHarnessHint at main.go:393, which calls harnesshint.ResolveHint. |
| `internal/opencoderesume` | Verify checks an OpenCode session id against the project-scoped session list; only VerdictResumable proceeds, since `opencode run --session` fabricates a session for an unknown id. |
| `internal/skilldiscovery` | Pull fetches and publishes a skill catalog under bounded byte/skill/file limits, requiring an independently trusted IndexSHA256 pin rather than trusting the downloaded digest. |

### FAK 701 — The standalone binaries under `cmd/`

**Prerequisites:** **FAK 105**

**You'll be able to:**
- Say why a tool ships as its own binary instead of a `fak` sub-verb (it composes without importing the whole kernel)
- Score one model answer offline with `cmd/deepinfereval` and read its versioned receipt
- Prepare a host-approval request with `cmd/fak-host-approval` and explain why it never approves anything itself
- Reap one quiescent worker worktree with `cmd/fak-worktree-reap` and name the two flags it refuses to run without
- Measure a routed-expert cache hit rate with `cmd/hotsetcheck` and read its delta against the LRU baseline

**Read:** [`docs/learning/appendix-shipped-surface.md`](docs/learning/appendix-shipped-surface.md), [`cmd/CHEATSHEET.md`](cmd/CHEATSHEET.md)

**Lab:**
```bash
go run ./cmd/hotsetcheck --tokens 200     # per-arm hit_rate + delta_hit_rate (learner-wired minus baseline-lru)
go run ./cmd/quanttrace                    # explains a Q4_K unpack/repack/expand flow and prints its receipt
go run ./cmd/deepinfereval -benchmark aime -prediction 42 -gold 42   # scores one answer; prints correct=true
go run ./cmd/fak-host-approval status      # prints the authorized=false / broker_required=true envelope
```

**Checkpoint:** Why does `cmd/fak-host-approval` print `authorized=false` even on a successful `verify`? And what does `cmd/hotsetcheck`'s `delta_hit_rate` compare — which two arms, and why is the number labeled SW-VERIFIED rather than a hardware claim?

### FAK 701 — Surface index

| Surface | What it does |
|---|---|
| `cmd/deepinfereval` | Scores one model answer offline via reasoneval.ScoreRule and prints a fak.deepinfer-eval.v1 receipt with -json; -summary aggregates a rollout manifest. |
| `cmd/fak-host-approval` | prepare/verify/status subcommands build and check an immutable host-approval request; verify always reports authorized=false, broker_required=true. |
| `cmd/fak-leaseref` | Dispatches only session-publish (main.go:22-24) to leaserefcli.RunSessionPublish, writing a local session descriptor under refs/fak/locks/session-<id>; no lease or remote. |
| `cmd/fak-validate` | main.go:18 calls validate.Run, exposing repository validation (affected-package build/vet plus tests) without linking the full fak CLI. |
| `cmd/fak-worktree-reap` | main.go:10 calls worktreereapcli.Run, which retires one quiescent worker worktree and refuses to run without explicit --root and --worktree (no bulk/force). |
| `cmd/fakgrafana-capture` | Renders one full-page PNG per fak native-performance dashboard from a live Grafana via headless Chrome, refusing to write when two renders are byte-identical. |
| `cmd/hotsetcheck` | Runs a routed-expert trace through the learner-wired residency loop and its LRU baseline, printing per-arm hit_rate and delta_hit_rate as a SW-VERIFIED fixture. |
| `cmd/metalprobe` | Fail-loud cgo/Metal build gate: the pure Adjudicate decides the exit code from darwin/arm64 prereqs (cgo, go toolchain, Xcode CLT, clang); Run prints the verdict line metal: compiled=... available=... device=... (built by PopulatedVerdict), and non-darwin/arm64 hosts pass as not-applicable. |
| `cmd/quanttrace` | Explains an offline Q4_K unpack/repack/expand flow via bench.TraceQ4K and writes a JSON receipt, failing if the round-trip/contraction witness is not exact. |

### FAK 702 — Fleet, host, and service supervision

**Prerequisites:** **FAK 105**, **FAK 301**

**You'll be able to:**
- Resolve a live device name to its cited hardware spec and say what the card is
- Explain how a crashed service comes back without a relaunch storm
- Read a decode-step profile and say whether it is launch-bound or compute-bound
- Tell a host-local resource grant apart from a host-share measurement

**Read:** [`docs/fak/observability.md`](docs/fak/observability.md), [`docs/notes/CONCEPT-SUPERVISOR-AGENT-SEAT-2026-07-13.md`](docs/notes/CONCEPT-SUPERVISOR-AGENT-SEAT-2026-07-13.md), [`docs/notes/FAK-HOST-OVERHEAD-PREVENTION-INDEX-2026-11-03.md`](docs/notes/FAK-HOST-OVERHEAD-PREVENTION-INDEX-2026-11-03.md)

**Lab:**
```bash
go run ./cmd/fak hwspecs --card h200
echo '{}' | go run ./cmd/fak supervisor-seat wake --json
```

**Checkpoint:** Run `go run ./cmd/fak hwspecs --card h200` and read the `fp4` cell — why does it print `-` rather than `0`? Then explain why `internal/supervise` reaps a contract with reason `STUCK_LOOP` only after several identical turns with zero file changes, and why `internal/hostshare` reports UNKNOWN instead of 0 when a receipt carries no device-busy data.

### FAK 702 — Surface index

| Surface | What it does |
|---|---|
| `fak supervisor-seat` | Runs one dry-run supervisor wake (assemble->decide->gate->journal) over payload-free witnesses and journals the decision; --apply is refused. |
| `fak observer` | Registers an observer.ObserverSemanticScreen process-wide and prints a status report. |
| `fak macobs` | Collects Apple-Silicon/MLX telemetry via macobs.NewCollector and prints a dashboard or a headroom admission gate. |
| `fak hwspecs` | Lists the cited hardware-spec catalog or resolves one card/telemetry name via hwspecs.Lookup. |
| `fak containment` | Arbitrates APU unified-memory headroom from an allocation list via containment.ArbitrateAPUHeadroom. |
| `fak amdgpu` | Dispatches AMD Strix Halo subcommands roofline, gotchas, governor, and sim to internal/amdgpu; the containment subcommand routes to internal/containment via runContainmentCLI (cmd/fak/cmd_amdgpu.go:32-42). |
| `fak router` | `fak router up` derives the fak-server route launch line, creates a missing gateway.key, and runs it in the foreground. |
| `fak fresh-status` | Delegates to freshstatus.Run, which collects repo panes and folds them into a freshness payload. |
| `internal/capabilitymatrix` | Exported entry point Lookup(model) returns a model's Capabilities from static profiles, inference rules, and env overrides. |
| `internal/cluster` | AllocateMeshSubnets assigns point-to-point TB5 mesh subnets; QueryRDMAStatus probes rdma_ctl on darwin and returns ErrNonDarwinPlatform elsewhere. |
| `internal/containment` | Exported entry point ArbitrateAPUHeadroom sums attributed resident bytes and reports free APU aperture, failing closed on overflow. |
| `internal/fitplan` | Exported entry point Plan(in Input) prices model-fit candidates and returns a Report or a typed refusal. |
| `internal/freshstatus` | Exported entry point Run(stdout,stderr,args) is the fresh-status CLI; Collect gathers panes and Fold assembles the payload. |
| `internal/hostapproval` | Prepare(opts) builds an immutable non-authorizing host-consent request and Verify re-checks its artifacts; the package has no approval or grant API. |
| `internal/hostgrant` | Exported entry point Store.TryAcquire atomically reserves a host resource Vector in a durable ledger, returning a fencing Grant. |
| `internal/hostshare` | Exported entry point ScanReport(roots) reads host_share out of committed perf receipts, yielding UNKNOWN rather than zero when no device-busy evidence exists (package doc at internal/hostshare/hostshare.go:1-26; there is no doc.go). |
| `internal/inferencetopology` | Exported entry point Analyze(m Manifest) computes per-scenario resource estimates and returns an Analysis marked ANALYTICAL_NOT_MEASURED. |
| `internal/layoutoracle` | Exported entry point CheckGeometry(declared, actual) refuses tensor descriptors whose byte geometry or leading-axis grouping disagrees before dispatch. |
| `internal/macobs` | Exported entry point Collector.Observe(ctx) returns a Snapshot of Apple-Silicon hardware, MLX serving, and KV headroom telemetry. |
| `internal/pacing` | Exported entry point NewGovernor builds a Governor whose AcquireInference/YieldInference gate concurrent model slots and token-bucket rate limits. |
| `internal/parentwatch` | Exported entry point Watch(parent, parentPID) returns a context canceled when the watched parent exits, so stdio servers do not reparent and leak (package doc at internal/parentwatch/parentwatch.go:1-2; there is no doc.go). |
| `internal/regime` | Exported entry point Classify(p Profile) labels a decode-step profile LAUNCH_BOUND/COMPUTE_BOUND/MEM_BOUND, or UNKNOWN when signals are missing. |
| `internal/remotemaintresult` | Exported entry point Bind(ctx, call, grant, receiptBytes) attaches source-validated maintenance-receipt authority to a context; PIIProbe and TrustedControlReceipt read it. |
| `internal/supervise` | Exported entry point Supervisor.Tick reaps contracts on TIMEOUT, BUDGET_EXHAUSTED, or STUCK_LOOP via ReapContract, which deallocates the worktree and writes a diagnosis. |

### FAK 703 — Trunk hygiene, work-in-progress, and shared plumbing

**Prerequisites:** **FAK 105**

**You'll be able to:**
- Measure god-file growth against the ratcheting LOC ceiling and read a re-pin opportunity
- Audit generated docs and prose for staleness, dangling links, and stale version pins
- Explain why `fak scratch query` is read-only and advisory, and what a promotion candidate is
- Locate the public fak checkout from any working tree with the `internal/fakroot` ladder
- Keep a test's git children hermetic so fixture identities never reach a real checkout

**Read:** [`cmd/fak/godfileceiling.go`](cmd/fak/godfileceiling.go), [`cmd/fak/doc_freshness.go`](cmd/fak/doc_freshness.go), [`cmd/fak/scratch_query.go`](cmd/fak/scratch_query.go), [`internal/fakroot/doc.go`](internal/fakroot/doc.go), [`internal/testgit/testgit.go`](internal/testgit/testgit.go), [`internal/validate/validate.go`](internal/validate/validate.go)

**Lab:**
```bash
# Measure every tracked Go file against its ratcheting LOC ceiling.
# Exit 0 = clean, 1 = a file grew past its cap, 2 = measure error.
go run ./cmd/fak godfile-ceiling

# Ask the coherence checker whether a claim smells (advisory, never a gate).
go run ./cmd/fak sensecheck --text "the build passed and every test is green"
```

**Checkpoint:** `fak godfile-ceiling` exits 1 — what does that mean, and what is a "re-pin opportunity" telling you? Then: why is `fak scratch query --promotable` read-only, and what must you do with a candidate before the reap window closes?

### FAK 703 — Surface index

| Surface | What it does |
|---|---|
| `fak pack` | Builds, verifies, inspects, and Cosign-signs an air-gapped OCI .fakpack bundle from a harness.lock.json; dispatched at cmd/fak/main.go:131. |
| `fak godfile-ceiling` | Measures tracked Go files (git ls-files '*.go', excluding vendor/testdata/agent-checkout dirs and *_test.go) against a ratcheting LOC cap and reports violations, re-pin opportunities, and stale pins; exit 1 on violation. |
| `fak doc-freshness` | Audits registered generated docs and the markdown prose corpus for staleness, dangling links, and stale version pins; --refresh regenerates them. |
| `fak docs-freshness` | Alias spelling of doc-freshness: both names dispatch to cmdDocFreshness at cmd/fak/main.go:619, running the same generated-doc and corpus audit. |
| `fak managedocs` | Audits document-set budgets (--document-sets) and retained occurrences in the docs tree via internal/managedocs.AuditDocumentSets and Audit. |
| `fak readme` | Stages, lints, previews, and publishes README candidate fragments (lint-staged, preview-next, publish, init-fragment); dispatched at cmd/fak/main.go:723. |
| `fak readmenext` | Alias spelling of readme: main.go:723 dispatches both names to cmdReadme, the same fragment staging/lint/preview/publish surface. |
| `fak scratch` | Read-only scratchpad reader: query does a bounded content match, --promotable lists unfiled-flag candidates before the reap window; dispatched main.go:175. |
| `fak sensecheck` | Runs deterministic advisory heuristics over text/file/stdin and prints a sensecheck report; never a gate; dispatched at cmd/fak/main.go:401. |
| `internal/factorymigrate` | Inventories dev-process tools and partitions unmigrated/partial ones into sequential migration waves via PlanMigration(report, batchSize, cohortFilter). |
| `internal/fakroot` | The canonical public-fak-checkout discovery ladder: Ladder.Discover walks five rungs, proving each candidate with IsRepoRoot (cmd/fak/main.go must exist). |
| `internal/readmenext` | Parses README candidate fragments and synthesizes the next draft: PreviewNext applies fragments to README text; ValidateFragment audits schema and policy. |
| `internal/scratchquery` | Stdlib-only read half of the scratchpad: Query does a bounded literal content match; ScanPromotable/Classify flag unfiled-flag candidates from a closed taxonomy. |
| `internal/testgit` | Makes a test's git children hermetic: IsolateGit unsets GIT_DIR-class env and redirects global config; RunGitIsolated is the TestMain body with an identity tripwire. |
| `internal/validate` | Checks that the committed tip plus only explicitly-owned --mine paths pass affected-package build/vet and tests; entry point Run(stdout, stderr, argv). |

### FAK 704 — Guard, policy, and safety

**Prerequisites:** **FAK 310**

**You'll be able to:**
- Run the adversarial red-team battery and read its containment verdict
- Explain what the hardware-in-the-loop gate refuses, and why a simulated arm cannot claim a win
- Read the dogfood-coverage scorecard and say which KPIs are HARD
- Mint, top up, and revoke a tenant key and read its unit balance
- Name the isolation ladder and the refusal tokens the sandbox emits

**Read:** [`cmd/fak/redteam.go`](cmd/fak/redteam.go), [`cmd/fak/hil.go`](cmd/fak/hil.go), [`cmd/fak/dogfood_coverage.go`](cmd/fak/dogfood_coverage.go), [`cmd/fak/keys_cli.go`](cmd/fak/keys_cli.go), [`internal/dogfoodcoverage/dogfoodcoverage.go`](internal/dogfoodcoverage/dogfoodcoverage.go), [`internal/gym/gym.go`](internal/gym/gym.go), [`internal/sandbox/types.go`](internal/sandbox/types.go)

**Lab:**
```bash
# 1. Adversarial containment: three attacks, all must be contained with 0 host residuals
go run ./cmd/fak redteam --suite battery

# 2. The dogfood scorecard: which KPIs are HARD, and is any dogfood debt open?
go run ./cmd/fak dogfood-coverage

# 3. Hardware-in-the-loop: probe the silicon this host actually has
FAK_CAPABILITY_AUTOUPGRADE=off go run ./cmd/fak hil --probe

# 4. Key material: mint a tenant key, credit units, read the balance
T=$(mktemp -d)
go run ./cmd/fak keys mint  --store "$T/k.json" --tenant acme
go run ./cmd/fak keys topup --ledger "$T/l.jsonl" --tenant acme --units 100
go run ./cmd/fak keys balance --ledger "$T/l.jsonl" --tenant acme
```

**Checkpoint:** Run the red-team battery and report the containment count and the host-residual count. Then run `fak hil --audit-comparison` with one arm marked `--candidate-physical=false` and explain why the verdict is NEEDS_PROOF and the exit code is 1 — what would have to be true for the comparison to be allowed as an achieved win?

### FAK 704 — Surface index

| Surface | What it does |
|---|---|
| `fak redteam` | Runs adversarial suites (battery|canary|ssrf|destructive) in a redteam arena; passes only if every attack is contained with 0 residual host files. |
| `fak hil` | Probes silicon (--probe), runs the micro-dose suite (default), and audits a comparison (--audit-comparison); the audit never certifies an achieved win (AllowedAsAchievedWin is never set true), so it exits 1 for every comparison, physical or not. |
| `fak dogfood-coverage` | Scores dev-workflow KPIs via dogfoodcoverage.Evaluate; --check exits 1 when any HARD KPI is unmet (dogfood debt > 0). |
| `fak keys` | mint/topup/balance/revoke/list over pkg/billing/keystore (hash-at-rest keys) and pkg/billing/ledger (integer-unit balances). |
| `internal/dogfoodcoverage` | Exported entry point Evaluate(root, env) Report scores KPIs; Grade() maps coverage+debt to A-F; FormatReport() renders the scorecard. |
| `internal/gym` | Exported entry point Create(ctx, Config) (*Arena, error); Arena.Execute/Reset/Fork/Promote/Destroy run commands under a CoW overlay with secret-stripping stabilizeEnv. |
| `internal/sandbox` | Exported entry point DefaultRegistry().Execute(ctx, spec, req); types.go defines the L0/L1/L2 tier ladder, EgressPolicy, and refusal tokens (EGRESS_BLOCKED, LANE_PATH_ESCAPE). |

### FAK 705 — Scorecards, debt dispatchers, and RSI folds

**Prerequisites:** **FAK 207**

**You'll be able to:**
- Read a scorecard as a snapshot and a drift receipt as its derivative: `fak conceptdrift` records a baseline, re-runs the scorecard, and exits 3 when coverage-debt re-opened
- Run `fak roofline` and `fak computetune` and say what each measures and what it refuses to guess
- Turn a debt score into a concurrent-safe wave plan with `fak debt-orchestrator`, and say why the waves are tree-disjoint
- Drive the bounded plan->measure->verify hill-climb with `fak optimize`, say why it stops after the first reject, and why an unrunnable path refuses with a closed-vocabulary class instead of a fabricated number
- Check generated concept artifacts for staleness with `fak concept freshness` and audit doc numbers with `fak cachedoc-numbers-audit`; name the internal packages behind these verbs — internal/optimize, internal/conceptdrift, internal/goalsync, internal/researcharm

**Read:** [`cmd/fak/optimize.go`](cmd/fak/optimize.go), [`cmd/fak/computetune.go`](cmd/fak/computetune.go), [`cmd/fak/roofline.go`](cmd/fak/roofline.go), [`cmd/fak/debtlane.go`](cmd/fak/debtlane.go), [`cmd/fak/conceptdrift.go`](cmd/fak/conceptdrift.go), [`cmd/fak/cachedoc_numbers_audit.go`](cmd/fak/cachedoc_numbers_audit.go), [`internal/optimize/optimize.go`](internal/optimize/optimize.go), [`internal/conceptdrift/doc.go`](internal/conceptdrift/doc.go), [`internal/goalsync/goalsync.go`](internal/goalsync/goalsync.go), [`internal/researcharm/coordinator.go`](internal/researcharm/coordinator.go)

**Lab:**
```bash
go run ./cmd/fak roofline                              # the measuring stick: one row per lane, each MEASURED or PENDING
go run ./cmd/fak computetune --tokens 4096 --reuse 2   # one arbitration: RECOMPUTE vs OFFLOAD, both costs printed
go run ./cmd/fak debt-orchestrator --top 3 2>/dev/null # the score names debt; this dispatches it into disjoint waves
go run ./cmd/fak conceptdrift --simulate               # self-witness: remove the biggest rows file, require the drift to show
```

**Checkpoint:** A scorecard prints a coverage-debt number. Why is that number, by itself, not enough to tell you whether the tree got worse — and what does `fak conceptdrift` add on top of it? Then: `fak optimize loop` stops after the first reject. Why is that the right default for a hill-climb that stacks gains?

### FAK 705 — Surface index

| Surface | What it does |
|---|---|
| `fak optimize` | Dispatched at cmd/fak/main.go:1030; runs the plan/measure/verify/loop hill-climb over the nativeperf graph, stopping after the first reject. |
| `fak computetune` | Dispatched at cmd/fak/main.go:748; arbitrates recompute-KV-on-DRAM vs offload-to-NVMe for a token count and reuse factor, printing both costs. |
| `fak roofline` | Dispatched at cmd/fak/main.go:399; calls roofline.Generate to print one row per lane with a status, as text, JSON, or markdown. |
| `fak concept` | Dispatched at cmd/fak/main.go:157 to runConceptCLI; its position/classify/freshness/admission verbs read the concept catalog and check generated artifacts. |
| `fak conceptdrift` | Dispatched at cmd/fak/main.go:159; records a scorecard baseline and re-runs it, exiting 3 when coverage-debt re-opened. |
| `fak debt-orchestrator` | Dispatched at cmd/fak/main.go:754; scans maturity debt lanes and plans concurrent-safe waves by default, unlike debt-lanes. |
| `fak cachedoc-numbers-audit` | Dispatched at cmd/fak/main.go:828; audits numbers in operational cachevalue docs, optionally re-deriving since_floored claims from live fak. |
| `internal/conceptdrift` | Exported entry Run(stdout, stderr, Options) int; runs the scorecard as a subprocess and diffs it against the recorded baseline. |
| `internal/goalsync` | Exported entry points Status, Push, and Pull sync goal specs, subagents, registry, and park records between the public tree and fak-private. |
| `internal/optimize` | Exported entry points BuildPlan, Measure, Verify, RunLoop are the leaf logic behind fak optimize's four sub-verbs. |
| `internal/researcharm` | Exported entry NewCoordinator; Admit/AdmitWithWait enforce per-arm concurrency limits and grant a RequestLease. |

### FAK 706 — Issues, projects, and operator reporting

**Prerequisites:** **FAK 105**

**You'll be able to:**
- Read the open-issue backlog as a wave plan: which issues are dispatchable, which need decomposition, which need triage
- Explain why two issues that touch the same file are never placed in the same wave
- Report what shipped in a time window, split into solved / closed / not-planned, from GitHub or from git history alone
- Name the package that does the counting and the one that does the planning, and say which verb aliases which

**Read:** [`cmd/fak/issueorchestrator.go`](cmd/fak/issueorchestrator.go), [`cmd/fak/issues_solved.go`](cmd/fak/issues_solved.go), [`internal/issuesolved/issuesolved.go`](internal/issuesolved/issuesolved.go), [`internal/issueorchestrator/render.go`](internal/issueorchestrator/render.go)

**Lab:**
```bash
# 1. What shipped in the last day, counted from git history (no network needed).
go run ./cmd/fak issues-solved --hours 24 --no-private --source git

# 2. Turn a candidate issue list into a concurrency-safe wave plan.
printf '%s\n' '[{"number":101,"title":"Add retry to the fetch loop","lane":"net","paths":["internal/net/retry.go"],"expected_steps":3},{"number":102,"title":"Document the cache TTL","lane":"docs","paths":["docs/cache.md"],"expected_steps":2}]' \
  | go run ./cmd/fak issue-queue --from-issues - --no-detect-held
```

**Checkpoint:** In the wave plan, why are #101 and #102 allowed in the same wave? Now edit the fixture so both issues list the same `paths` entry and re-run — what changes in the plan, and which flag makes the command exit non-zero when dispatchable work remains?

### FAK 706 — Surface index

| Surface | What it does |
|---|---|
| `fak issue-lanes` | Alias of issue-orchestrator (cmd/fak/main.go:756); loads issues via issueorchestrator.LoadIssues, plans tree-disjoint waves with PlanWaves, prints RenderWaves. |
| `fak issue-queue` | Same dispatch case as issue-lanes (cmd/fak/main.go:756); reads issue JSON from a path or stdin (-), plans waves, and with --check exits non-zero if dispatchable issues remain. |
| `fak issue-stats` | Alias of issues-solved (cmd/fak/main.go:758 -> cmdIssuesSolved); counts issues closed in a time window and renders a summary via issuesolved.RenderSummary. |
| `fak issues-recent` | Alias of issues-solved (cmd/fak/main.go:758); same handler, reports issues closed within --hours/--since from GitHub or git history. |
| `fak issues-solved` | cmd/fak/issues_solved.go:17 parses --hours/--since/--source, calls issuesolved.Collect (line 100), and renders summary, detailed, or JSON. |
| `internal/issuesolved` | Exported entry point issuesolved.Collect (issuesolved.go:212); splits closed issues into Solved (COMPLETED) vs NotPlanned (NOT_PLANNED) at :336-341, with a git-history fallback. |

### FAK 707 — Context, cache, and token economics

**Prerequisites:** **FAK 201**, **FAK 401**

**You'll be able to:**
- Read a live gateway's cache health read-only with `fak cache status`, `fak cache namespaces`, and `fak cache coldcliff` — three views over the `/v1/fak/cacheprt/*` endpoints that never fabricate data and exit 1 when `fak serve` is unreachable.
- Size a KV-cache budget from evidence: `fak cachesweep --trace <jsonl> --budgets 64,128,256` replays one recorded prefix-access trace and prints the reuse curve, the infinite-cache ceiling, and the smallest budget reaching 99% of it (the ROI knee).
- Refuse a dishonest cache headline: `fak check-cache-headlines --audit-tree` runs the `internal/cacheheadlines` gate, which fails any "99% cache" / "cache win" line that omits its plane (provider/kernel/context/forecast) and provenance.
- Plan and validate a serving layout: `fak serve-receipt plan --facts <json> --gpu <key>` computes a TP×PP layout against a GPU profile, and `fak serve-receipt validate` re-checks a stored receipt offline.
- Explain the seams under those verbs: `internal/cachedocaudit` traces every headline number in a cachevalue doc to a committed snapshot field, `internal/radixpager` pages observation blocks into the RadixAttention prefix tree for zero-copy admission, `internal/servelaunch` writes the launch receipt that outlives the session, and `internal/servewarmup` reports a failed backend warmup to stderr so a hung readiness is diagnosable.

**Read:** [`cmd/fak/cacheadmin.go`](cmd/fak/cacheadmin.go), [`cmd/fak/cachesweep.go`](cmd/fak/cachesweep.go), [`cmd/fak/check_cache_headlines.go`](cmd/fak/check_cache_headlines.go), [`cmd/fak/serve_receipt.go`](cmd/fak/serve_receipt.go), [`internal/cachedocaudit/cachedocaudit.go`](internal/cachedocaudit/cachedocaudit.go), [`internal/cacheheadlines/cacheheadlines.go`](internal/cacheheadlines/cacheheadlines.go), [`internal/radixpager/radixpager.go`](internal/radixpager/radixpager.go), [`internal/servelaunch/receipt.go`](internal/servelaunch/receipt.go), [`internal/servewarmup/warmup.go`](internal/servewarmup/warmup.go)

**Lab:**
```bash
# 1. Sweep a prefix-access trace across cache budgets; read the reuse curve and the ROI knee.
printf '[1,2,3,4,5]\n[1,2,3,4,5,6]\n[1,2,3,4,5,6,7]\n[9,9,9]\n[1,2,3,4,5,6,7,8]\n' \
  | go run ./cmd/fak cachesweep --trace - --budgets 4,8,16

# 2. Gate every cache "win" headline in the tracked tree on naming its plane + provenance.
go run ./cmd/fak check-cache-headlines --audit-tree

# 3. List the built-in GPU profiles a serve-receipt plan can target.
go run ./cmd/fak serve-receipt profiles
```

**Checkpoint:** (1) Your `fak cachesweep` run prints a knee at some budget — explain what "99% of the infinite-cache ceiling" means and why a budget below the knee is a false economy. (2) A doc claims "cache is 99% of the story": name the plane and provenance `fak check-cache-headlines` demands, and say which package does the matching.

### FAK 707 — Surface index

| Surface | What it does |
|---|---|
| `fak cache` | Read-only gateway client: GETs /v1/fak/cacheprt/{summary,namespaces,coldcliff} and renders status/namespaces/coldcliff; exits 1 if `fak serve` is unreachable. |
| `fak cachesweep` | Replays one JSONL prefix-access trace across cached-token budgets via cachesweep.Sweep, printing the reuse curve, infinite-cache ceiling, and 99% ROI knee. |
| `fak check-cache-headlines` | Scans the tracked tree or staged additions for cache "win" headlines that omit their plane+provenance label, exiting 1 on any hit. |
| `fak serve-receipt` | CLI over internal/servereceipt: `plan` computes a TPxPP layout against a GPU profile, `validate` re-checks a stored receipt, `profiles` lists built-ins. |
| `internal/cachedocaudit` | Exported entry Run (cachedocaudit.go:910) audits cachevalue docs so every headline number traces to a committed snapshot field with correct rounding. |
| `internal/cacheheadlines` | Exported entry CheckLine (cacheheadlines.go:143) flags a cache headline lacking a plane/provenance label; AuditTree (211) scans git ls-files. |
| `internal/radixpager` | Exported entry NewRadixKVPager (radixpager.go:34); AdmitRaw (122) pages an aligned observation into the radixkv prefix tree and returns a node handle. |
| `internal/servelaunch` | Exported entry Inspect (remote.go:225) returns a *Receipt; Receipt.Save (receipt.go:178) persists the launch command, screen session, and log path as JSON. |
| `internal/servewarmup` | Exported entry Run (warmup.go:19) invokes the backend warmup once and writes a failed/timed-out result to stderr as warmup_failed, staying quiet on success. |

### FAK 708 — Model, kernel, and hardware benchmarks

**Prerequisites:** **FAK 210**

**You'll be able to:**
- Read the durable serving ledger with `fak perf` (backed by `internal/perfledger`) and say what TTFT, prefill rate, and decode rate each measure
- Record and rank benchmark arms with `fak baseline-arms` (the `internal/armtracking` store) and explain why a self-reported number is an input to verify, never evidence
- Run a speculative combinatorial sweep with `fak sweep-speculative` and read the Pareto frontier and break-even boundaries it prints
- Explain why `internal/benchpromotion` refuses to promote a candidate measured on the wrong hardware, and how `internal/benchsweep` decides which sweep outcomes count
- Census a results directory with `fak results` (the `internal/resultstier` role rules) and say which files are claims that stay in git vs payloads that belong in a blob store

**Read:** [`cmd/fak/perf.go`](cmd/fak/perf.go), [`cmd/fak/sweep_speculative.go`](cmd/fak/sweep_speculative.go), [`internal/perfledger/perfledger.go`](internal/perfledger/perfledger.go), [`internal/benchpromotion/hardware_packet.go`](internal/benchpromotion/hardware_packet.go), [`internal/benchsweep/eligibility.go`](internal/benchsweep/eligibility.go)

**Lab:**
```bash
go run ./cmd/fak sweep-speculative --hardware h100 --k-min 1 --k-max 4 --batch-sizes 1,8 --context-lens 512,2048
go run ./cmd/fak results tier --dir docs/benchmarks
go test ./internal/benchsweep/
```

**Checkpoint:** The sweep prints a Pareto frontier and a "Viable" column. Why is a point that is not on the frontier still worth printing, and what does `internal/benchpromotion` require before a simulated candidate may be run on real hardware? Second: `fak results tier` splits a directory into claim, payload, and unknown. Why does an unmatched file land in "unknown" instead of defaulting to a tier?

### FAK 708 — Surface index

| Surface | What it does |
|---|---|
| `fak perf` | Reads the durable perf ledger (or --url a live /v1/fak/perf/recent) and folds the last N served turns into a TTFT/prefill/decode/e2e/cache-share report. |
| `fak results` | Mints, verifies, or censuses payload-index.json, splitting a directory into claim/payload/unknown tiers via internal/resultstier. |
| `fak arms` | Research-project-arm tooling: origin attribution, request inspection, concurrency limits, and lease-based admission control against the gateway /v1/fak/arms. |
| `fak baseline-arms` | Verb shell that dispatches to armtracking.RunCLI to record, compare, leaderboard, and audit shifting baselines and ablation arms. |
| `fak sweep-speculative` | Synthesizes analytical roofline models over a (K, batch, context_len) grid and filters the 2D non-dominated Pareto frontier of TPOT vs throughput. |
| `internal/agentbench` | Bounded, replay-only same-repository coding-agent benchmark plans, fixtures, execution, and receipts; entry RunCLI. |
| `internal/agentxbench` | Executes N agents x T turns and emits a fak.agentx-benchmark-receipt.v1; mock receipts are never evidence. Entry NewRunner / (*Runner).Run. |
| `internal/armtracking` | The testable entrypoint behind fak baseline-arms: records, compares, leaderboards, and audits shifting baselines and ablation arms. |
| `internal/benchpromotion` | Validates a request and emits a fak-hardware-packet/1 HardwareReadyPacket with a canonical digest, refusing non-HARDWARE disposition and non-fak-native engines. |
| `internal/benchsweep` | Builds the ordered sweep-eligibility chain (artifacts-exist -> hard-exclude -> whitelist -> duration rescue); Evaluate returns the first decisive verdict. |
| `internal/computebuild` | Compiles CUDA/Vulkan kernels and writes provenance-locked build receipts; entries BuildCUDALib, RunCUDA, RunVulkan. |
| `internal/hil` | Hardware-in-the-loop micro-dose execution and physical device probing, enforcing the real-hardware comparison discipline; entries ProbeHardware, RunMicroDoses. |
| `internal/mtpbench` | Fail-closed two-arm ABBA physical benchmark of native Metal decode vs the Qwen3.8 MTP depth-four candidate; entry Runner.Run with ProductionExecutor. |
| `internal/naivecontrol` | Records the naive dispatch arm as a measured control, admitting a ship count only when git ancestry produced it; entries Build, Summarize, Compare. |
| `internal/perfledger` | The durable JSONL perf ledger fold shared by fak perf and the gateway endpoint; entries BuildReport, Summarize, ReadTail. |
| `internal/qwen38campaign` | Multi-agent fan-out benchmark over cold/warm/shared-prefix scenarios on Strix Halo; entries ExecuteSubagentFanoutBenchmark and RunCLI. |
| `internal/rawdecode` | Runs the fak-native raw greedy-decode execution path and deliberately returns observations, not physical provenance; entry Execute. |
| `internal/resultstier` | TierOf classifies a path as claim/payload/unknown (fail-closed); MintPayloadIndex hashes payload files into a payload index. |

### FAK 709 — Code intelligence, papers, and big-doc paging

**Prerequisites:** **FAK 201**, **FAK 210**

**You'll be able to:**
- Explain why `internal/beam` keeps beam branching as integer slot moves over a `BeamIndirectionTable` instead of copying KV tensors, and name the two decode entry points `BatchDriver` forwards to.
- Read an `internal/logitoracle` dump and say what a PASS verdict actually compared (cosine, relative L2, KL, top-k overlap, tie-aware greedy) — and why a tie is not a failure.
- Fetch and index a paper with `internal/papers` and search the local index with BM25.
- State what `internal/replayoracle` bounds and why a cache with admission control must be scored against `BeladyWithBypass`, not `Belady`.

**Read:** [`internal/beam/indirection.go`](internal/beam/indirection.go), [`internal/beam/batch_driver.go`](internal/beam/batch_driver.go), [`internal/beam/search.go`](internal/beam/search.go), [`internal/logitoracle/compare.go`](internal/logitoracle/compare.go), [`internal/logitoracle/dump.go`](internal/logitoracle/dump.go), [`internal/papers/paper.go`](internal/papers/paper.go), [`internal/papers/search.go`](internal/papers/search.go), [`internal/replayoracle/replayoracle.go`](internal/replayoracle/replayoracle.go)

**Lab:**
```bash
go test ./internal/replayoracle/ -run TestBelady -v -count=1   # prints the Belady bound tests PASS
go run ./cmd/fak-dev papers latest --index /tmp/fak-papers-lab.jsonl --json   # prints [] on an empty index
go test ./internal/beam/ ./internal/logitoracle/ -count=1   # prints ok for both packages
```

**Checkpoint:** (1) In `internal/beam`, why does `Fork` not copy the parent's KV tensors, and what decides when a physical slot can be recycled? (2) In `internal/logitoracle`, a candidate's greedy token differs from the reference at one position — under what condition is that a tie rather than a failure, and what does an excluded position do to the overall verdict?

### FAK 709 — Surface index

| Surface | What it does |
|---|---|
| `internal/beam` | BeamIndirectionTable maps logical (beam,pos) to a physical KV slot in one flat []int32; Fork/Reorder move only integers, and BatchDriver forwards ids to model.BatchSession.StepBatch. |
| `internal/logitoracle` | Dump (dump.go:116) writes one little-endian float32 logits file per prompt plus manifest.json; CompareManifests (dump.go:401, NOT compare.go) scores two dumps by cosine, relative L2, KL, top-k overlap and tie-aware greedy equivalence, with per-position stats from ComparePosition (compare.go:75). |
| `internal/papers` | Fetches arXiv/HF paper metadata into a local JSONL index and ranks it with BM25 (title counted twice); dispatched as `fak-dev papers` at cmd/fak-dev/main.go:155 -> devcmd.RunPapers. |
| `internal/replayoracle` | Belady returns the exact offline max-hit bound for a finite access trace (DP over event index + resident bitset, exact to 63 spans); BeladyWithBypass adds admission control and is never lower. |

### FAK 710 — Trajectory, Tool, and Partner-Runtime Analytics

**Prerequisites:** **FAK 105**

**You'll be able to:**
- Read a session as a trajectory and name the five row kinds `internal/sessionview` materializes (session, llm_call, token_usage, tool_call, audit_event), plus its zero-drift invariant
- Validate a portable conversation profile with `fak conversation-profile validate` and explain why a `required` setting no adapter can bind is a typed gap, not a silent default
- Fold a live serving loop into bounded Prometheus series with `internal/enginestep` (the `fak_engine_*` family) and `internal/stepobs` (the sub-kernel and sub-planner seams), and say why a 0 means "producer absent", never "zero ran"
- Read a recorded expert-route trace with `fak expert-trace analyze` — per-layer unique experts, top-N share, LRU-vs-Belady hit rates — and name the `internal/expertaccess` descriptor that learners and residency policies share
- Score AIME and GPQA deterministically with `internal/reasoneval` (HLE fails closed), constrain a tool call at decode time with `internal/toolgrammar`, and search past sessions with `fak sessionsearch`

**Read:** [`cmd/fak/cmd_conversationprofile.go`](cmd/fak/cmd_conversationprofile.go), [`cmd/fak/experttrace.go`](cmd/fak/experttrace.go), [`cmd/fak/sessionsearch.go`](cmd/fak/sessionsearch.go), [`internal/enginestep/enginestep.go`](internal/enginestep/enginestep.go), [`internal/stepobs/stepobs.go`](internal/stepobs/stepobs.go), [`internal/sessionview/model.go`](internal/sessionview/model.go), [`internal/toolgrammar/toolgrammar.go`](internal/toolgrammar/toolgrammar.go), [`internal/reasoneval/eval.go`](internal/reasoneval/eval.go), [`internal/expertaccess/access.go`](internal/expertaccess/access.go)

**Lab:**
```bash
go run ./cmd/fak conversation-profile validate pkg/conversationprofile/testdata/portable-profile.json   # prints OK
go run ./cmd/fak sessionsearch --query timeout --top 3   # prints "matched N hit(s)" over the tool-process journal
go test ./internal/sessionview/ -run TestMaterializedView_ZeroCounterDrift -count=1 -v   # the drift invariant
```

**Checkpoint:** Why does `internal/stepobs` render every family even when nothing has flowed, and what does a 0 on its observed gauge actually mean? And why does `internal/reasoneval` refuse to score HLE rather than guess?

### FAK 710 — Surface index

| Surface | What it does |
|---|---|
| `fak conversation-profile` | `fak conversation-profile validate <file>` reads the file and calls conversationprofile.Parse, printing OK or a validation error; dispatched at cmd/fak/main.go:705. |
| `fak expert-trace` | `fak expert-trace` dispatches at cmd/fak/main.go:307 to runExpertTrace (cmd/fak/experttrace.go:18); analyze reads a route trace and prints unique experts/layer, top-N share, LRU/Belady hit rates. |
| `fak sessionsearch` | `fak sessionsearch` (cmd/fak/sessionsearch.go:27, dispatched cmd/fak/main.go:403) builds a TF-IDF index over the tool-process journal and prints scored hits. |
| `internal/enginestep` | internal/enginestep exposes the process-wide Default Recorder (enginestep.go:144) whose Observe* methods feed fixed-bucket histograms; WritePrometheus (enginestep.go:890) renders the fak_engine_* families. |
| `internal/expertaccess` | internal/expertaccess defines only the Access struct {Layer, Expert, WeightBytes} (access.go:7); no exported entry point — it is a shared descriptor imported by learners and residency policies. |
| `internal/reasoneval` | internal/reasoneval's exported entry point ScoreRule(benchmark, text, gold) (eval.go:49) deterministically extracts and scores AIME/GPQA answers; HLE returns ErrJudgeRequired rather than guessing. |
| `internal/sessionview` | internal/sessionview's MaterializedView type (view.go:109, constructor New at view.go:120) ingests five row kinds (session, llm_call, token_usage, tool_call, audit_event); SnapshotSummary.Drift() (model.go:189) is 0 when counters agree. |
| `internal/stepobs` | internal/stepobs's Default recorder (stepobs.go:170), attached via Attach() (stepobs.go:215), folds sub-kernel GEMM and sub-planner step timings; its observed gauge is 1 only after a real event flows. |
| `internal/toolgrammar` | internal/toolgrammar's exported entry point Compile(schemaBytes, opts) (toolgrammar.go:257) turns a discriminated-union JSON schema into an EBNF grammar for constrained tool calling. |

### FAK 711 — Landing, Worktrees, and the Trunk Contract

**Prerequisites:** **FAK 105**

**You'll be able to:**
- Name the four things a lane owns (worktree, branch, lease, session ref) and say which surface manages each
- Read a landing voucher and say which of the 8 pre-landing invariants it attests
- Publish a session descriptor, read the side ref back, and explain why it is a pointer, not a checkpoint
- Explain why a repository-wide `git worktree prune` is refused and what replaces it
- Reap exactly one worker worktree and say why there is no bulk or force mode

**Read:** [`docs/managed-worker-worktrees.md`](docs/managed-worker-worktrees.md), [`internal/landingvoucher/WIRING-AUDIT.md`](internal/landingvoucher/WIRING-AUDIT.md), [`internal/worktreeprune/doc.go`](internal/worktreeprune/doc.go), [`cmd/fak/leaseref.go`](cmd/fak/leaseref.go)

**Lab:**
```bash
# Publish a session descriptor; it prints the JSON blob it wrote to refs/fak/locks/session-<id>
go run ./cmd/fak leaseref session-publish --session lab-demo --host lab-host --ttl 600 --dir .

# Read the side ref back: the same bytes, git-integrity-checked
git cat-file -p refs/fak/locks/session-lab-demo

# The landing voucher's 8-invariant audit and the broad-prune guard, as tests
go test ./internal/landingvoucher/ ./internal/worktreeprune/ -count=1
```

**Checkpoint:** Why is a session descriptor a pointer rather than a checkpoint, and what does its TTL buy you? Name three of the 8 landing invariants and say what each one refuses.

---

### FAK 711 — Surface index

| Surface | What it does |
|---|---|
| `internal/landingvoucher` | AuditLandingInvariants evaluates 8 pre-landing invariants and mints a SHA-256-digested LandingVoucher, else returns LANDING_INVARIANT_REFUSED; no production caller (WIRING-AUDIT verdict ABSENT). |
| `internal/leaserefcli` | RunSessionPublish implements `fak leaseref session-publish` (dispatched at cmd/fak/leaseref.go:58) and the standalone fak-leaseref; it writes a local session descriptor only. |
| `internal/sessionref` | PublishSession (Store.PublishSession) writes a SessionDescriptor JSON blob to refs/fak/locks/session-<id> via git hash-object + update-ref; Expired() applies the TTL. |
| `internal/worktree` | Manager.Allocate runs `git worktree add -b fak/ticket-<id>`; Janitor/Sweep deallocates worktrees whose lease contracts are expired, missing, or terminal. |
| `internal/worktreeprune` | GuardBroadPrune refuses a repo-wide `git worktree prune` when any registration's gitdir is foreign to the running OS; CleanupOwn removes only the caller's own admin entry. |
| `internal/worktreereapcli` | Run requires explicit --root and --worktree and refuses bulk/force; RunSingle fails closed on inherited GIT_* selectors, then reaps one registered worker worktree. |

---

## The staged parts

To keep each stage a bounded read, the path ships as this page (overview plus
L100–L200, and the L700 operator surface) plus five staged parts under `docs/learning/`. The course numbers,
prerequisites, and checkpoints are continuous across the parts:

- [L300 — The Security Core](docs/learning/security-core.md) — the reference monitor, the policy lifecycle, and the enforcement rungs.
- [L400 — The Performance Core](docs/learning/performance-core.md) — why agents stress the cache and the addressable-eviction answer.
- [L500 — Serving, Integration, and the In-Kernel Model](docs/learning/serving-integration.md) — running and hardening `fak serve` (and `fak l3-serve` / `fak l3serve`), repointing real agents, and the in-kernel model (preferring Qwen3.8 per AGENTS.md).
- [L600 — Mastery](docs/learning/mastery.md) — benchmarks, honesty discipline, and extending the kernel.
- [L700 — The Operator Surface](#l700--the-operator-surface) — on this page: the shipped verbs and binaries you drive directly, each with a runnable lab.
- [The shipped-surface appendix](docs/learning/appendix-shipped-surface.md) — the wrap-up plus the full operator/contributor/package map.

