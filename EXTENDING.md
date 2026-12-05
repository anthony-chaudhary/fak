# Build your optimization on fak

`EXTENDING.md` is the extension contract for landing fak subsystem optimizations without forking the core.

It covers quantization kernels, GPU/NPU (neural-processing-unit) backends, and cache-eviction policies. It also supports admission rungs and KV (key/value attention cache) layouts.

If you have ever shipped a clever kernel and watched it rot because the upstream you patched moved underneath you, this contract stops that here. You attach through a named registration seam; the kernel *walks* the registry and never imports your code.

Your optimization gains three properties automatically:
1. It survives core refactors.
2. It composes with every other optimization at zero hot-path cost.
3. It is provably correct and provably faster before it ships, backed by a witness the harness checks rather than a claim you make.

This is the researcher-facing companion to [`ARCHITECTURE.md`](ARCHITECTURE.md) (the extension model in full), the layering gates documented inline below, and the repo-wide [`CONTRIBUTING.md`](CONTRIBUTING.md) (how to land a change). Read this one first if your goal is "I want to optimize subsystem X."

---

## TL;DR: the three gates

Every optimization lands the same way. Each gate is mechanical: a tool or a test rather than a review opinion.

| Gate | Question | The mechanism | Run it |
|---|---|---|---|
| **1. Plug in** | Where does my code attach? | a `Register*` seam + `internal/architest` layering gate | `fak new-leaf …` / add a backend file |
| **2. Prove correct** | Does it preserve behavior? | the Reference/Approx correctness class + a deterministic witness test | `.\fak\test.ps1 ./internal/<pkg>/` |
| **3. Prove faster** | Is it actually a win? | the non-forgeable keep-bit (`shipgate.Evaluate` via `cmd/rsicycle`) | `go run ./cmd/rsicycle …` |

You do not get to skip a gate. A contributor cannot land a kernel that is plausible-but-wrong (Gate 2 catches it) or correct-but-slower (Gate 3 catches it). These gates make it safe to accept optimizations from anyone, including autonomous coding agents.

**Want the teaching version first?** This page is the reference. If you prefer a guided tour with diagrams and a runnable lab at each step, read the six-rung ladder in [`docs/explainers/kernel-development/`](docs/explainers/kernel-development/README.md). Each rung ends with a checkpoint you answer yourself:

- Rung 1: *what is kernel development*.
- Rung 2: *where does my code attach*.
- Rung 3: *does it preserve behavior*.
- Rung 4: *is it actually a win*.
- Rung 5: *the other kernel* (the adjudicator).
- Rung 6: *the frontier*.

**Before you start, run the preflight.** One command checks whether your environment and all three gate entry points are wired, then prints this golden path with exact commands (add `--json` for machine-readable output):

```bash
python tools/extend_preflight.py
```

---

## Gate 1: Plug in (don't fork)

fak is a frozen minimal spine (`internal/abi`) plus real extension seams. The spine never changes after freeze. Everything else attaches as a new package plus one `Register*()` call without editing the core. `internal/architest` fails the build on an upward or cross-tier import, so the layering cannot silently erode.

### Pick your seam

There are two registries, depending on where your optimization lives.

**In tree or out of tree?** Every seam below accepts a leaf *inside* this repository. Only some can be reached from your own module, because Go forbids importing `internal/` from outside:

| Where your code lives | Seams you can reach | How |
|---|---|---|
| In this repo (a leaf plus a pull request) | all of them | the rest of this section |
| Your own module | the kernel-ABI seams re-exported by [`pkg/abi`](pkg/abi/abi.go) | import `pkg/abi`; worked driver in [`examples/extdriver`](examples/extdriver) |
| Your own module | the improvement loop: your proposer, metric and search policy, judged by the same keep-bit as Gate 3 | import [`pkg/climb`](pkg/climb/climb.go); a complete outside hill-climb is [`pkg/climb/testdata/climbprobe`](pkg/climb/testdata/climbprobe/main.go) |
| Your own module | device compute, lever, store, sandbox and pane seams | not yet; they are sealed under `internal/` |

The current count is printed by a test. It also builds a probe under a foreign module path and fails if a kernel-ABI seam loses its export:

```bash
go test ./pkg/abi -run TestSeam -v   # seam reachability: N/M ...
```

**A. Device compute / quantization kernels → `internal/compute`** (the hardware abstraction layer, HAL). This is the seam for the most common research optimization: *"make this subsystem's math faster on my hardware."* A backend is a new file in `internal/compute/` that self-registers in `init()`:

```go
//go:build mybackend            // build tag gates which backends COMPILE IN; the
package compute                 // registry picks which one RUNS (FAK_BACKEND / Pick).

func init() { Register(myBackend{}) }   // compute.Register — that's the whole wiring.

type myBackend struct{}
func (myBackend) Name() string             { return "my-q4" }
func (myBackend) Class() compute.CorrectnessClass { return compute.Approx } // see Gate 2
// …implement the small whole-op Backend interface (MatMul, Attention, RoPE, Argmax, …);
//   the forward loop targets the interface and never sees your bytes.
```

The CPU reference (`cpuref.go`) and the `cuda`, `metal`, and `vulkan` backends already ride this seam, so read them as your template. For the CUDA backend specifically, the full edit→build→prove loop is written up in [`docs/cuda-dev.md`](docs/cuda-dev.md) (covering the no-GPU local gate `make cuda-check`, the on-device build, cosine witnesses, and adding a kernel).

The forward loop in `internal/model` calls whole ops (`MatMul`, `Attention`, `Argmax`). A device is free to express its own intra-kernel parallelism, async enqueue (`Caps.Async`), fused attention (`Caps.FusedAttn`), or tiled layout. An older loop that lacks support for your capability falls back to the synchronous core. You never edit the forward loop.

**B. Cross-worker policy / engine / cache / verdict → `internal/abi` `Register*`.** Use this seam for an admission rung, a serving engine, or a fast-path answer. It also hosts zero-copy region backends and page-out codecs. Write a new leaf package that registers against the frozen ABI from `init()`:

| To optimize / add… | Call | What you get |
|---|---|---|
| a smarter policy / admission rung | `RegisterAdjudicator(rank, impl)` | a new link in the LSM-style decision chain |
| a local fast-path (vDSO-style) answer | `RegisterFastPath(tier, impl)` | a cache hit that never enters the slow path |
| a serving backend (local/remote/multi) | `RegisterEngine(id, impl)` | a new engine behind the selector |
| zero-copy KV co-residence | `RegisterRegionBackend(impl)` | a Resolver swap (copy → shared arena) |
| a swappable page-out / compaction codec | `RegisterPageOutBackend(id, impl)` | a new MMU headroom backend |
| a new verdict kind | `RegisterVerdictKind(k>1023, …)` | an open-range kind with a declared fold position |

Scaffold one with the golden-path tool. It stamps a green-by-construction skeleton, declares the tier in `architest`, and (with `--register`) wires the blank-import:

```bash
fak new-leaf myfastcache --tier mechanism --register --summary "prefix-aware fast cache"
```

See the full seam table and the "how a new idea bakes in" walkthrough in [`ARCHITECTURE.md`](ARCHITECTURE.md).

**C. Operator panes / TUI controls → `internal/tuiplugin` `Register`.** If your extension is an operator-facing console pane, do not add another case to `cmd/fak/tui.go`. Register a pane descriptor plus runner instead:

```go
func init() {
    tuiplugin.Register(tuiplugin.Pane{
        ID:      "my-pane",
        Summary: "one-line operator summary",
        Usage:   "fak console my-pane [--json]",
        Schema:  "fak.tui.my-pane.v1",
        BuiltIn: true,
        Controls: []tuiplugin.Control{
            {ID: "json", Label: "JSON", Kind: "toggle", Flag: "--json"},
            {ID: "mode", Label: "Mode", Kind: "flag", Flag: "--mode", Options: []string{"brief", "full"}},
        },
        Run:      runTUIMyPane,
        Overview: tuiOverviewAdapter(buildTUIOverviewMyPaneCard), // optional
    })
}
```

Keep the `Register` call next to the pane implementation when practical. For example, the issues/garden panes register from `cmd/fak/tui_issues_garden.go`, and the loops pane registers from `cmd/fak/tui_loop_render.go`. Follow that shape before growing a central dispatcher table.

`fak console panes` lists the registered panes and their user controls. `fak console panes --json` emits the stable discovery model (`fak.tui.registry.v1`) for an interactive shell, including overview cards and any enumerated `options` a control supports. Like the ABI registries, this seam is in-process and compiled into one binary. Duplicate IDs panic at startup, and the dispatcher and overview walk the registry instead of importing every pane by name.

The persisted user controls live in `~/.fak/console.json` / `$FAK_CONSOLE_FILE`. The first control is overview composition: `fak console overview` walks registered pane IDs that have overview adapters, and operators can choose a subset/order either per-run:

```bash
fak console overview --pane guard --pane loops --guard-json guard.json --ledger .fak/loops.jsonl
```

or in config:

```json
{
  "overview_panes": ["guard", "loops", "issues"]
}
```

The CLI list wins over the config file; with neither, overview includes all registered panes that have an overview adapter and ranks them by attention. The same config file can set per-pane defaults by registered control ID:

```json
{
  "pane_defaults": {
    "issues": {"json": true, "top": 40},
    "guard": {"color": "never", "rows": 20}
  }
}
```

Pane defaults are injected before the pane parser runs, and an explicit CLI flag always wins (`--json=false` beats `"json": true`). Invalid inputs fail loudly instead of being ignored. Errors trigger on unknown panes or controls, dispatcher-only controls, bad value types, and out-of-range `options` values.

Operators do not have to hand-edit that JSON. The `config` pane is itself a registered pane and can save the same controls after validating them against the registry:

```bash
fak console config --set-overview guard,loops,issues
fak console config --set-default issues.json=true --set-default issues.top=40
fak console config --unset-default issues.json --clear-overview
```

Use `--path FILE` or the dispatcher-level `--console-config FILE` when editing a non-default config file. `fak console config --json` renders the stored controls as `fak.tui.config.v1`, so an interactive shell can round-trip user preferences without scraping text.

### The layering gate

Whichever seam you use, `internal/architest` enforces the five-tier layering (`root → foundation → mechanism → composer → integrator`): a leaf may import lower tiers, never higher. Confirm you are green before going further:

```powershell
.\fak\test.ps1 ./internal/architest/
```

A violation comes back as a structured DOS reason (`ARCH_LAYER_VIOLATION`) with the fix instead of a wall of compiler output.

---

## Gate 2: Prove it's correct (a witness rather than a claim)

fak's whole thesis is *verify, don't self-certify*. An optimization that "should be equivalent" is rejected without a witness that the test harness re-checks. Because the correctness contract is typed, it cannot silently rot.

### The Reference / Approx contract

`compute.CorrectnessClass` makes the bit-identity scope mechanical:

- **`Reference`:** held to the exact rungs (`max|Δ| = 0` against the reference reduction order) plus the Hugging-Face argmax oracle. Use this only if your kernel reproduces the reference arithmetic byte-for-byte.
- **`Approx`:** every device backend and every quantized lane. Held to the looser gate: argmax-exact (same token out) plus a logit-cosine threshold you declare per backend. This is the honest class for a faster-but-not-bit-identical kernel.

The harness calls `compute.RequireReference(b)` before any `max|Δ|=0` assertion. It is mechanically impossible to hold a device to bit-identity it cannot meet or to promote a device to reference. Declare your class honestly in `Class()` and the right gate applies itself.

### Write the witness

The pattern is a deterministic, stdlib-only `proofs_witness_test.go` next to your code. `internal/compute/proofs_witness_test.go` is a live example, alongside ~30 more under `internal/*/proofs_witness_test.go`. Each binds to a theorem in [`docs/proofs/`](docs/proofs/) with a verdict (`PROVEN`, `REFUTED`, `OPEN`, or `SCOPED-OUT`).

The witness is deterministic (no wall-clock and no RNG in the gate), so it reproduces bit-for-bit across architectures. A Mac (arm64) and a Windows box (x86_64) agree, which licenses the determinism claim. Run the weight-free metrics with `-live=false` for an instant cross-platform check:

```powershell
.\fak\test.ps1 ./internal/compute/      # your package's witnesses + the model bit-identity rungs
```

Honesty rule (from [`docs/proofs/00-METHOD.md`](docs/proofs/00-METHOD.md)): **prove or refute, never launder.** A `REFUTED` witness that records a real gap (such as a token-3 decode drift) is a first-class, mergeable result that maps the gap instead of hiding it. Tag every claim in your docs with exactly one of `[SHIPPED]` / `[SIMULATED]` / `[STUB]` ([`CLAIMS.md`](CLAIMS.md)).

---

## Gate 3: Prove it's faster (the keep-bit)

A correct optimization still has to earn its keep. fak runs a real propose → measure → keep-or-revert cycle, and the keep decision is non-forgeable. The "improved" bit (`shipgate.Evaluate`, `internal/shipgate/shipgate.go`) is unexported and set only from a measured witness, so you cannot assert your way to a KEEP.

```bash
# one-shot: measure baseline vs your change, decide KEEP / REVERT from the witness
go run ./cmd/rsicycle …
```

The decision is KEEP only on *strict gain ∧ green suite ∧ clean tree*. It is REVERT on a no-op, a regression, or a dirty-truth (a result that cannot be reproduced from committed state). Any optimization with no measurable win lands as REVERT automatically, so it competes against the honest baseline rather than a story about it.

Trace your number to ground truth: every public benchmark figure is reconciled to a committed JSON artifact in [`BENCHMARK-AUTHORITY.md`](BENCHMARK-AUTHORITY.md). When you report "1.4× on this kernel," the artifact and commit are the witness, and the `bench`-family tools (`tools/bench_*.py`) write the run rows. Free the resource you are measuring first (such as VRAM before a GPU bench), because contention rather than architecture is the usual cause of a surprising regression.

---

## The scaling contract you must honor (and the reason to build here)

The registries are written once at `init()` and read on every syscall. Writes may be expensive, while reads must stay O(1) and wait-free no matter how many optimizations register. The 1000th idea must cost the 1st syscall zero framework overhead. Reads load an immutable atomic snapshot (no lock, no alloc), event fan-out is indexed by kind, and policy folds are per-tool.

**This is the payoff in addition to the constraint.** Each optimization is its own package and file-tree attached through a snapshot-read seam, so your kernel composes with everyone else's at zero marginal hot-path cost. Two teams optimizing two subsystems edit disjoint files and never collide, because the DOS arbiter leases one file-tree per leaf.

If your rung or observer only applies to specific tools or events, declare `CallScope{ Tools() }` or `EventSubscriber{ Subscriptions() }`. Then the 100th tool-specific policy costs an unrelated call nothing.

---

## The stable-core ritual: adding a model or a backend

A new optimization is one kernel. A new model family or a new backend is a whole *column* of the support cross-product (`internal/covmatrix`), raising the question of which cells changed and which remain undefined. The matrix is generated from the tree rather than hand-written, so it only stays honest when run as the tree moves. This applies the RSI scorecard loop (`#1021`) to kernel growth instead of doc or code quality.

A new model or backend ships only once all three hold:

1. **Its column of the matrix is generated.** `fak coverage-matrix` derives every new `(family, backend)` cell from the kernel's own structural facts. Those facts include the `resolveSpecFor` family switch, the topology each family lowers to, the `--backend` enum, and the `requirePreNorm` / `requireGLMDsaSession` fences. Regenerate it and commit the snapshot diff, which answers "what did this change touch?"

   ```bash
   go run ./cmd/fak coverage-matrix            # the full grid (human)
   go run ./cmd/fak coverage-matrix --json     # the control-pane payload (corpus.growth_debt)
   ```

2. **Its `SUPPORTED` cells have a CI witness.** A cell the matrix calls `SUPPORTED` by topology without a CI-runnable numeric oracle is *honest-but-incomplete*: it runs, while its correctness is asserted rather than proven. List that residual and retire it with a weight-free conformance row (`#1081`):

   ```bash
   go run ./cmd/fak coverage-matrix --stale    # cells that RUN but have no CI oracle
   ```

   A `PANICS` or `FENCED` cell is honest-and-complete because it refuses. An `UNDEFINED` cell is `growth_debt` (a silently-reachable wrong-result path). Neither appears on `--stale`, yet an `UNDEFINED` cell must be fenced or witnessed before you ship.

3. **`growth_debt` did not rise.** The coverage matrix folds one `growth_debt` integer into the unified scorecard control-pane, and `--check` enforces the ratchet: debt may hold or fall, never silently rise. The gardening bundle runs this on every tick, so a model or backend PR that adds an unfenced, unwitnessed cell reds the gate:

   ```bash
   python tools/scorecard_control_pane.py --check   # the ratchet (folds growth_debt)
   go run ./cmd/fak garden --check                  # the same gate inside the gardening bundle
   ```

In short: generate the column, witness the `SUPPORTED` cells, and hold the line on `growth_debt`. The full epic decomposition is in [`docs/notes/COMBINATORIAL-GROWTH-EPIC-2026-06-27.md`](docs/notes/COMBINATORIAL-GROWTH-EPIC-2026-06-27.md).

---

## Land it

Once all three gates are green, ship it the same way every contributor does. The rules are enforced below the agent layer by git hooks and the DOS kernel, so a human, a Claude Code session, and a Codex/Cursor/Aider run all land work identically:

1. Stay on `master` in the main worktree and never branch (the trunk guard refuses `OFF_TRUNK`). Install the guards once with `python tools/install_trunk_guard.py`.
2. Commit small, by explicit path (`git commit -- <paths>`, never `git add -A`).
3. Stamp the subject with a `(fak <leaf>)` trailer so the DOS verify-referee can bind your "done" to git evidence (for example, `feat(compute): add q4_k Metal backend (fak compute)`). Use `docs(scope): …` for doc-only diffs.
4. Tests run through WSL on Windows hosts (`.\fak\test.ps1`); `go build` and `go vet` work natively. Never commit a red tree.
5. DCO sign-off and CLA apply on an external PR: see [`CONTRIBUTING.md`](CONTRIBUTING.md) and its CLA section (the CLA itself is a draft pending legal review).

Your optimization is now a first-class part of fak. The core cannot break it, the harness proves it stays correct and fast, and it composes with every other team's work at O(1) on the hot path.

---

## Why build *on* fak instead of forking

- A stable spine you can bet on: the ABI is frozen and additive-only, so your seam will not be yanked out from under you.
- You own your file-tree: one package per optimization gives disjoint leases, so your work never collides with another team's even when running concurrently.
- Correctness and speed are mechanically gated rather than trusted: your kernel ships with a witness the harness re-checks, so neither the kernel nor your change can silently regress.
- It composes: an O(1) hot path means the 50th optimization is as cheap to the syscall as the 1st. Forking gives you one win, whereas building here lets every team's wins stack.

Questions, or a seam you need that doesn't exist yet? Open an issue (`agent-tool-boundary-fixture` is a good template for a precise, replayable ask), or propose an additive `Register*` in `internal/abi`. When a seam is missing, the answer is a new named seam rather than a core edit.
