# fak architecture: the extension model ("other ideas bake in")

> **Researcher or team optimizing a subsystem?** Start with the task-first golden path in [`EXTENDING.md`](EXTENDING.md) (plug in → prove correct → prove faster → ship). Then return here for the full seam catalog. This document is the reference, and `EXTENDING.md` is the on-ramp.

Wave 0 centers on the frozen ABI in `internal/abi/`. Every worker imports this tree, so it cannot change after freeze without colliding across workers.

The design goal is a stable minimal spine with real extension seams. Any future idea attaches as a new package, one `Register*()` call, and optionally one additive envelope field guarded by a `Capability*`. It never edits the spine, while avoiding the trap of making everything an interface.

## The dependency graph is a layered DAG (enforced by `internal/architest`)

> Correction (2026-06-17): an earlier version of this section called the graph a *star* ("every leaf imports only `abi`"). That was aspirational. `go list` shows a layered DAG (`agent`→7 leaves, `ifc`→`provenance`, `recall`→`ctxmmu`, …). The enforced contract is the five-tier layering in `fak/GROWTH.md` §2, checked by `internal/architest` (no upward imports; every leaf declares a tier). Each leaf is its own directory, which keeps `dos-arbitrate` leases disjoint independent of import edges.

```
                       internal/abi   (FROZEN — no worker may lease it)
                      /   |   |   |   \
   adjudicator vdso preflight ctxmmu model gateway recall ... (30 leaves)
                      \   |   |   |   /
                   internal/registrations  (blank-imports the built-in leaves)
                              |
                           cmd/fak
```

Leaves form a layered DAG. A leaf may import lower-tier leaves (for example, a `composer` imports `mechanism`s and `foundation`), never a higher tier. `internal/architest` fails the build on any upward import.

A new idea is still a new directory plus one blank-import line in `internal/registrations` via `fak new-leaf`. Because each leaf owns its own directory, two fleet workers adding ideas in parallel edit disjoint files and cannot collide. That keeps `dos-arbitrate` file-tree leases disjoint (`dos.toml` declares one lane per leaf) regardless of import edges.

A leaf's lane is the root of a lane namespace rather than the whole of it. `internal/laneadmit` derives sub-lanes (`gateway/server` and `gateway/server.go`) from the tree with no `dos.toml` row. The addressable lane count can therefore follow the repo instead of a hand-typed roster. That is algebra so far: the dispatch and loop admission path (`internal/regionadmit`) has not adopted it, so today's leases remain one-per-leaf. See [region admission](docs/region-admission.md#sub-lanes-the-vocabulary-is-derived-not-enumerated).

## How a new idea bakes in (the only mechanism)

A driver package registers itself from `init()` against `internal/abi`:

| To add… | Call | Result |
|---|---|---|
| a policy/PEP rung | `RegisterAdjudicator(rank, impl)` | a new link in the LSM-style chain |
| a vDSO tier | `RegisterFastPath(tier, impl)` | a new local fast-path answer |
| an operation (async submit, spec commit) | `RegisterOp(impl)` | a new entry in the io_uring-style op table (panics on opcode clash) |
| a verdict kind | `RegisterVerdictKind(k>1023, name, foldRank, fallback)` | open-range kind with a declared lattice position |
| a refusal reason | `RegisterReason(code, name)` | additive label-space entry |
| a KPI / steward / label tap | `RegisterEmitter` / `RegisterSteward` | a new observer |
| an engine (local/remote/multi) | `RegisterEngine(id, impl)` | a new backend behind the selector |
| the Ref backend (zero-copy) | `RegisterRegionBackend(impl)` | a Resolver swap (copy → shared arena) |
| an MMU codec (headroom) | `RegisterPageOutBackend(id, impl)` | a swappable page-out backend |
| a witness type | `RegisterWitnessResolver(id, impl)` | backs the require-witness verdict |

The kernel walks these registries (`abi.Adjudicators()`, `abi.FastPaths()`, `abi.LookupOp()`, …) and never imports a driver. Enabling or disabling an idea is one import line in `internal/registrations`.

## The scaling contract: the hot path stays O(1) as ideas accumulate

The registries are written once at `init()` (one `Register*` per enabled idea) and read on every syscall. Writes may be expensive, while reads must stay O(1) and wait-free no matter how many ideas register. The 1000th idea must cost the 1st syscall zero framework overhead.

Three mechanisms in `internal/abi/registry.go` enforce this:

1. **Reads load an immutable snapshot, never a lock+copy.** Accessors (`Adjudicators`/`FastPaths`/`Emitters`/`FoldRank`/`Engine`/…) index a pre-built slice or map. They do this with a single `atomic.Pointer` load. Each `Register*` call rebuilds one immutable `snapshot` and publishes it, so readers take no mutex and allocate nothing. `TestRegistryReadsZeroAlloc` (0 allocs/op with 256 drivers) and `BenchmarkRegistryReadScaling` (flat ns/op across N=1→1000) guard this invariant.

2. **Event fan-out is indexed by kind.** `emit()` runs several times per syscall in `O(observers subscribed to this kind)` instead of `O(all observers)`. An observer scopes itself with the optional `EventSubscriber{ Subscriptions() }` interface. Observers that omit it remain universal (the v0.1 default) and receive every kind.

3. **Both folds are per-tool.** A driver scopes itself with the optional `CallScope{ Tools() }` interface, backed by one generic primitive (`byToolScopeIndex[T]`):
   - Pre-call adjudicator fold: a call for tool *T* folds only unconditional rungs plus rungs scoped to *T* via `abi.AdjudicatorsFor(c)`.
   - Result-side admitter fold: a result for tool *T* folds only unconditional gates plus gates scoped to *T* via `abi.ResultAdmittersFor(c)`.
   - A driver without `CallScope` is unconditional and always runs (the fail-CLOSED default), so scoping never weakens a security decision.
   - Skipping a contract-honoring scoped driver is verdict-equivalent to running it: an adjudicator self-Defers and an admitter self-Allows for unlisted tools. `TestScopedFoldEquivalentToFullChain` and `TestScopedResultAdmitterRoutesByTool` prove this equivalence.

**Rule for the next feature:** declare `CallScope` or `EventSubscriber` if your rung, gate, or observer only applies to specific tools or events. Then the 100th tool-specific policy costs an unrelated call nothing, and adding features stays O(1) on the hot path.

The same rule applies inside a driver. Per-call work must be O(this call) rather than O(policy size), so index your rules by tool at install time. For example, the rank-100 monitor groups `ArgPredicates` by tool in `internal/adjudicator`, and `BenchmarkAdjudicateArgScaling` confirms it stays flat vs policy size. Only running the rungs that genuinely apply to a call should scale per call.

| Optional scoping interface | Implemented by | Effect |
|---|---|---|
| `CallScope{ Tools() []string }` | an `Adjudicator` or `ResultAdmitter` | folded only into calls for those tools (default: every call) |
| `EventSubscriber{ Subscriptions() []EventKind }` | an `Emitter` | receives only those event kinds (default: every kind) |

## The four seams that MUST be frozen now (a miss = fleet-wide recompile)

These seams cannot be added later without breaking the shared import. They are all in `types.go` today and defaulted so v0.1 ignores them:

1. **Verdict is an additive discriminated union.** `Kind` is a closed trainable enum below `VerdictReservedMax` (1023) with an open registered range above. `Payload` is keyed by `Kind` so a malformed verdict is *unrepresentable*. A registered kind declares a `foldRank` so the frozen fold can order it without a core edit, and an unknown kind resolves via its `FallbackClass` (fail-closed) without panicking.

2. **Payloads are addressable `Ref`s rather than copied bytes.** Bytes only materialize via `Resolver`, and v0.1 backs `Ref` with a content-addressed blob store (a copy). Zero-copy KV co-residence (brainstorm §3.1a) swaps `RegionBackend` behind Capability `"zerocopy"`. `Ref` also carries `Taint` and `Scope` so the cross-agent shared-result pool can express isolation.

3. **Sync `Syscall` is defined OVER async `Submit`/`Reap`.** Adjudication always happens at `Submit`. Adding io_uring-style async (brainstorm §2.7) never splits the single chokepoint. `Completion` and `SubmissionHandle` are *typed* so two async drivers cannot collide on the semantics of a shared cursor.

4. **A provisional lifecycle rides the envelope.** `SpeculationContext`, `TxnID`, `Outcome`, and `ProvisionalSink` keep speculative commit/squash (§2.6) and transactional context / KV checkpoint-rollback (§3.4) as backend concerns instead of ABI changes. Effects under a non-zero epoch or txn stay provisional until `Promote` or `Rollback`. That makes "squash actually retracts the effect" a frozen cross-driver contract rather than a gap discovered at integration.

## Bake-in walkthrough (all `touchesCore = false`; current and hypothetical examples)

- Speculative execution (current, feature-gated): `internal/model` binds live target/drafter sessions, batched verification, and exact `KVCache.Evict` rollback. `internal/polymodel` owns the draft/accept loop (`AcceptGreedy` and `AcceptTree`). Both packages ride the frozen speculative lifecycle, and the former `internal/spec` package is retired.

- Hypothetical extension (async / io_uring): a future `internal/async` package could register `OpSubmit` and `OpReap`, advertise Capability `"async"`, and return `Status=Pending` with typed completions. No such package exists today; old workers would stay synchronous by never negotiating `"async"`.

- Zero-copy fusion: no message-layer change is required because `Args` and `Payload` are already `Ref`s. Ship a `RegionBackend` whose `Resolver` hands out `RefRegion` handles into a shared arena and advertise `"zerocopy"`.

- Syscall-tuned small model: nothing new is needed in the ABI. `ToolCall` is the typed input target, the closed `VerdictKind` and `ReasonCode` set is the trainable output target, and rung transitions already emit typed `LabelRow`s. The model later wires in as one more `Adjudicator`, and the fold bounds it even if it emits an unexpected kind.

- Hypothetical extension (federated cross-fleet trust gate): a future `internal/fedtrust` package could place one `Adjudicator` ahead of dispatch and advertise `"trust.federated"`. It would register a `VerdictKind > 1023` with `FallbackDeny` and carry its score on `Result.Ext`. No such package exists today; the core would not need to learn that federation exists.

## A sibling seam: the in-kernel model's device compute (`internal/compute`)

The registries above live in the frozen `internal/abi`. The model leaf's hardware portability rides a separate registry, `internal/compute` (`compute.Register(Backend)`). It sits outside the shared ABI because device compute is internal to the model rather than a cross-worker contract.

It obeys the same discipline: a new backend is a new file plus one `Register` call, never a forward-loop edit. It now carries real load across `cpu-ref` (Reference) plus `cuda` and `vulkan` (Approx), each witnessed on real silicon (RTX 4070 in `GPU.md`, Radeon RX 7600 in `VULKAN-AMD-RESULTS.md`).

Do not confuse it with `RegisterEngine`, which attaches an *OpenAI-compatible serving* engine. That is a different layer: the model that answers tool calls instead of the kernels the in-kernel model runs on.

## What stays concretely pinned (without vaporware)

The spine pins concrete contracts rather than abstract interfaces:

| Pinned surface | Contract |
|---|---|
| Entrypoints | Exact `Syscall`, `Submit`, and `Reap` signatures |
| Wire types | Five named-field wire structs |
| Verdict space | A six-value closed `VerdictKind` enum below a hard boundary |
| Payload handles | `Ref` as a real struct with a `RefKind` discriminant and a `Digest` |
| Closed vocabularies | `Status`, `Outcome`, `TaintLabel`, and `ShareScope` |

Openness exists only at named seams, each backed by a one-method interface with a real signature. The v0.1 subsystems are *forced* to attach through these exact registries, proving the seams carry load before any future idea uses them. The Adjudicator fold (provable→`Deny`, unprovable→`Defer`) is lifted directly from the shipped `dos-preflake/go/internal/hook/decide.go`.
