---
title: "The Policy Runs Inside the Kernel"
description: "Most agent safety bolts a recognizer outside the loop. fak runs the policy check inside the kernel, on the same code path as the tool call."
slug: policy-in-the-kernel
keywords:
  - reference monitor
  - capability-based security
  - prompt injection
  - in-process adjudication
  - default deny
  - fail closed
  - LSM
  - agent security
  - tool call
date: 2026-06-19
---

# The Policy Runs Inside the Kernel

`fak` is an agent kernel that runs policy checks on the same code path as the tool call.

> **TL;DR:** `fak` puts the "may this tool run?" check in one address space with no outside process to crash open or argue with. The floor ships default-open, yet its provable-refusal rungs hold regardless of posture. The tool call acts as a syscall, and the kernel adjudicates it before anything happens.

In almost every agent stack, the component that decides "may this tool run?" lives *outside* the loop. It might be a pre-tool hook in another process, a sidecar policy service over a socket, or an LLM that grades the request.

All three share two weaknesses. First, the model can argue its way past a recognizer. Second, when the outside service crashes or times out, the call usually runs anyway (fail-open).

## Moving the gate onto the call path

`fak` moves that decision onto the *same* code path as the tool call: one Go address space with no IPC. The check sits directly in the path of the agent's call, the way a `read()` passes through the OS kernel before it touches a disk.

Refusing a provable danger depends on the lever never having been wired up, rather than catching an attack in flight. Six provable-refusal rungs run first and hold regardless of what the model says:

- Named deny map
- Self-modify globs
- Dangerous-gotcha floor
- Credential block
- Egress rules
- Argument rules

That is the core architectural flip. "Policy in the kernel" is a specific, checkable claim about *where the code runs*.

## The thing most systems do: recognize, from outside

Picture the standard shape. The model proposes a tool call. Before it executes, an external component inspects it:

- A **pre-tool hook**: a separate program the harness spawns (`exec` a script or call a gateway).
- A **guardrail / LLM judge**: a second model asked "is this request safe?"
- A **content filter**: a classifier that scores the request or tool result for attack patterns.

Every one of these is a *recognizer* that tries to tell good from bad. Serious prompt-injection research has already reached an uncomfortable conclusion: recognizing attacks is a losing game.

A classifier asks "is this text bad?", and an attacker using paraphrase, encoding, or a foreign language can disguise bad text. Our own audit of `fak`'s built-in detector measured it as **≈100% evadable** by a determined attacker, and we state that in the README. A recognizer is a helpful bonus, never a floor.

There is a second, quieter problem that has nothing to do with how smart the recognizer is: it lives somewhere else. A hook in another process is reached over a pipe, a sidecar over a socket, and a judge over an API.

That boundary creates a failure default. When the hook errors, the socket times out, or the judge is slow, most designs let the call proceed (fail-open) because failing closed would wedge the agent on every transient hiccup. The resulting security property becomes "we check, *unless* checking broke," which fails exactly when you are under load or under attack.

## The flip: the tool call is a syscall

Here is the reframe `fak` is built on. Treat the model as an untrusted program, the way an operating system treats application code in ring 3, and treat the harness as the kernel.

An untrusted program cannot touch the disk, the network, or another process's memory directly. It has to make a syscall, and the kernel adjudicates that syscall against permissions the program did not write before anything happens.

In `fak`, the tool call *is* that syscall. It bypasses external hooks and goes through `Kernel.Syscall`, a single in-process chokepoint. An adjudicator chain decides Allow, Deny, or Defer before dispatch. Everything happens in the same address space and on the same call stack with no process boundary in between.

The witness for this guarantee is an *absence* proof. `TestNoOsExecOnHotPath` asserts the decide path never shells out. There is no other program to be slow, to crash open, or to be argued with.

This buys three things a recognizer-from-outside cannot have:

1. **There is nothing to talk past.** The model never addresses the gate; its call is *subject to* the gate. You cannot sweet-talk a check that has no conversational interface, for the same reason a process cannot `printf` its way into write access to a file it lacks permission for.

2. **The gate fails closed by construction.** The floor ships default-open, so an unlisted tool is admitted and a new tool the model reaches for does not stall the turn. Still, the provable-refusal rungs run first and hold regardless of posture. They include the named deny map, self-modify globs, and the dangerous-gotcha floor. They also enforce the credential block, egress rules, and arg rules.

   There is no "checker unreachable, let it through" branch because there is no remote checker. An operator who wants the stricter blanket-deny floor sets `posture: fail_closed`. Under that setting, anything missing from the allow-list resolves to `DEFAULT_DENY`, and an empty manifest permits nothing.

3. **The decision is structural, not heuristic.** The floor's reviewable rungs decide whether a provable danger runs. Those rungs cover the deny map, self-modify globs, and the dangerous-gotcha floor. They also enforce the credential block, egress, and arg rules. It never relies on whether a model or regex *recognized* a request as dangerous. You can read, diff, and sign a list of structural rules; a recall curve offers no such guarantee.

## Why "in-process" is load-bearing

It is tempting to read "in one address space, ~microseconds instead of milliseconds" as a speed brag. In reality, in-process adjudication latency is a **subsystem regression sentinel** rather than a fleet-speed headline.

The number itself is real: roughly a couple of microseconds in-process versus milliseconds for a spawned-hook baseline on the same box. Quoting it as "fak is thousands of times faster" would compare against a baseline nobody runs, and would miss the real point.

Fusing the gate into the loop is what makes the *provable-refusal rungs* affordable to run on every call. Real systems fail open because a per-call process spawn or socket round-trip is expensive and flaky enough that wedging on it would be worse than the risk.

Remove the process boundary and the round-trip, and "refuse the provable dangers, every time" stops being a liability. A cheap, local, deterministic check lets the full rung chain run on every call instead of being skipped under load. Security and boundary cost are the same design knob here, which is the [co-design thesis](../notes/EXPLAINER-trust-floor-two-lenses-2026-06-17.md) in miniature.

### A worked example: checking everything, every time

Put numbers on it (`report.json`, measured on an M3 Pro). A single in-process adjudication runs in ~2.4 µs, while spawning a `fak hook` process takes ~6.9 ms. That **2,800×** gap is pure boundary tax rather than decision cost.

Suppose you want four independent checks on every tool call: allow-list, argument deny rule, secret scan, and injection screen. Across 1,000 tool calls in a session, that totals 4,000 checks:

| Approach | Per-check latency | 4,000-check total | Practical outcome |
|---|---|---|---|
| Spawn a hook per check | ~6.9 ms | ~28 seconds | Systems fail open or skip checks under load |
| Run each check in-process | ~2.4 µs | ~10 ms | Fail-closed stays pinned at negligible cost |

This is why placement is load-bearing and why the gate belongs on the call path early. As you add checks and tool calls, an out-of-process gate pushes you harder toward failing open. An in-process gate lets you add checks for free.

## The adjudicator is a ranked chain, like an LSM

"The policy" is a ranked chain of small adjudicators, registered the way the Linux Security Modules framework stacks security hooks. A new policy rung is `RegisterAdjudicator(rank, impl)`, one more link in the chain.

The kernel *walks* the registry without importing a specific driver. Each rung returns Allow, Deny, or Defer, and the chain folds to the most restrictive verdict. Adding a stricter rung can only tighten the floor, never loosen it.

Hardening detection therefore means *composing a driver* rather than editing the kernel. For example, a peer's normalized-view rung already fronts the base matcher. The call descends through a ranked, fail-closed permission lattice where every rung runs in-process.

## Honest scope: what this floor bounds

Read this section before citing the design, because the architectural flip is only as strong as your precision about its edges.

- **It bounds the *provable dangers*, structurally.** The six provable-refusal rungs refuse their targets regardless of context or posture. They enforce the named deny map, self-modify globs, and dangerous-gotcha floor. They also enforce the credential block, egress, and arg rules. That guarantee holds whether the model is strong, cheap, or under attack. Unlisted tools outside those rungs are admitted by default unless you set `posture: fail_closed`.

- **It bounds the *obvious* dangerous arguments, structurally, but not all of them.** The dangerous-gotcha floor catches canonical cases by structure. Examples include `Bash{command: "rm -rf /"}`, raw-disk writes, and pipe-to-shell RCE, as well as privilege escalation and infra teardown.

  Coarse tools like `Bash` are still admitted, however. Argument-level deny rules (RE2 patterns that block `rm -rf` while allowing `ls`, locked by `TestDogfoodManifestVerdictMatrix`) are detection-shaped, so a determined attacker can reword commands to slip a regex. Lean on the structural rungs (gotcha floor, credential block, egress), and keep highest-stakes tools behind `posture: fail_closed` or a named deny entry. First-class argument-scoped *capabilities* (path, host, and amount constraints) are the real fix; they are on the roadmap and not yet shipped.

- **The detector feeding the result-side gate is the evadable part.** Both the call-side capability deny and the result-side quarantine *decision* are structural. By contrast, flagging a poisoned result is heuristic. `fak` makes the containment decision durable and re-screenable, though it cannot make the heuristic smart.

- **The deepest rung is proven but not yet wired live.** The same quarantine verdict can evict a poisoned result's K/V span from the kernel-owned attention cache (see [addressable KV cache](addressable-kv-cache.md)). Today that is proven only against a synthetic model. The live `fak agent` path still drives the model over an HTTP seam and quarantines at the byte layer. Do not read "policy in the kernel" as "the live agent evicts attention state" yet.

The conjunctive bar is the honest summary. An attacker has to beat **two independent gates**: slip past the evadable screener *and* find an irreversible lever that was deliberately never wired up. A normal filter is a single gate; if it is fooled, you are compromised. Putting the permission check inside the kernel makes the second gate structural.

## Where to go deeper

- The same mechanism told in two vocabularies (security ↔ optimization), with the Rosetta table: [`EXPLAINER-trust-floor-two-lenses-2026-06-17.md`](../notes/EXPLAINER-trust-floor-two-lenses-2026-06-17.md).
- The deployable policy manifest and its exact honest-scope boundary: [`fak/POLICY.md`](https://github.com/anthony-chaudhary/fak/blob/main/POLICY.md).
- The capability-floor argument-value deny picture: [`SECURITY-capability-floor-2026-06-18.md`](../notes/SECURITY-capability-floor-2026-06-18.md).
- The extension model (how a rung registers without a spine edit): [`fak/ARCHITECTURE.md`](https://github.com/anthony-chaudhary/fak/blob/main/ARCHITECTURE.md).
- Live A/B on real models (injection kept out of context 5/5): `LIVE-RESULTS.md` (private companion).
- The full per-capability honesty ledger: [`fak/CLAIMS.md`](https://github.com/anthony-chaudhary/fak/blob/main/CLAIMS.md).
