---
title: "Run local models on Mac (Apple Silicon Metal) and interactive chat"
description: "How to run local models (Inkling-2-Mini, Qwen3.8-27B and peers) natively on Apple Silicon with Metal GPU acceleration and chat via interactive REPL or OpenAI-compatible gateway."
---

# Run local models on Mac (Apple Silicon Metal) and interactive chat

**fak** runs open models directly on Apple Silicon unified memory using native Metal compute kernels. No Python, no PyTorch, and no separate runtime daemon required — one native binary runs the model, accelerates KV-cache prefix reuse, and secures tool execution behind a capability floor (`default_open` + structural safety floor by default, or opt-in `fail_closed` via `--posture fail_closed`). On an M3 or later Mac with 24 GB or more, start with [`fak run inkling2-mini`](#inkling-2-mini-the-first-run-default).

> **TL;DR — Two ways to chat locally on macOS (Inkling-2-Mini default on M3+ 24 GB+):**
>
> 1. **Instant Interactive REPL (daemon-less, single command):**
>    ```bash
>    fak run inkling2-mini
>    ```
> 2. **Metal GPU-Accelerated Server + Chat Client (zero extra flags required):**
>    ```bash
>    # Terminal 1: launch Metal GPU server (Metal auto-selected)
>    fak serve --gguf inkling2-mini
>
>    # Terminal 2: chat through the gateway (auto-connects to :8080 and detects model)
>    fak chat
>    ```

---

## Inkling-2-Mini: the first-run default

On an Apple Silicon Mac whose unified memory fits it, Inkling-2-Mini
(UD-Q3_K_XL) is the model `fak` starts when you do not name one. It runs on the
Apple GPU through fak's native Metal target.

```bash
# By alias: downloads the pinned GGUF and its DFlash2 draft on first use
fak run inkling2-mini

# No model named: the same model on a Mac that fits it
fak run

# One-shot
fak run inkling2-mini --max-tokens 256 "What is 2 + 2? Reply with the number only."
```

**Requirements.**

- A `darwin/arm64` build with CGo. The v0.65.0 installer supplies the
  prebuilt Metal archive on Apple Silicon. To build the latest release locally, run
  `go install github.com/anthony-chaudhary/fak/cmd/fak@latest` with CGo
  enabled and the Xcode command line tools installed. A clone of `main` also works:
  `git clone --depth 1 https://github.com/anthony-chaudhary/fak.git`, then
  `cd fak && go build -o fak ./cmd/fak`.
- An M3 or later chip and macOS 26.4 or later for the fast path that uses the
  DFlash2 draft. On an older chip or an older macOS, `fak run inkling2-mini`
  falls back to fak's own Metal forward without the draft, and `fak serve` refuses
  the model with a named reason. The automatic default does not check the chip
  or the macOS version, so on those Macs name a Qwen model instead
  (`fak run qwen38`, `fak up --model 27B`).
- 24 GB of unified memory or more for the automatic default. The planner
  budgets about 15.5 GB resident for the model and draft plus one 8,192-token
  session inside a 20% reserve. On 16 GB and 18 GB Macs, bare `fak run` picks a
  Qwen tier for the host's memory instead.

**What the alias fetches.** `inkling2-mini` is pinned to
`Mainline_Support/Inkling-2-Mini-UD-Q3_K_XL.gguf_file` in
[unsloth/Inkling-2-Mini-GGUF](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF)
(13,631,779,296 bytes, sha256 `e2d03e8c92ac21cff0e3309b95f40dfd27d1825184f0d2bc09db249797273639`).
The pinned fetch in `internal/modelreg` (`FetchVerified`) rejects any copy whose
size or digest differs, both after a download and on a cache hit, and deletes it,
so a swapped or corrupt file fails closed. The search-directory reuse described
below checks size only, not digest.
On Apple Silicon, `fak` also fetches the DFlash2 draft
from [incoai/Inkling-2-Mini-DFlash2](https://huggingface.co/incoai/Inkling-2-Mini-DFlash2)
(989,975,616 bytes, about 990 MB) into an `Inkling-2-Mini-DFlash2/` directory next to the GGUF. If
the draft download fails, `fak` warns and runs the target model alone, which
decodes more slowly. `fak run` and `fak up` reuse a copy of the GGUF you already
downloaded when it sits in a model search directory under its published name
and has the exact pinned size. `fak serve --gguf inkling2-mini` does not: it
downloads into the hub cache, so pass the file path to serve a local copy.

**Token budget.** Inkling-2-Mini reasons before it answers. A small
`--max-tokens` value such as 16 can end before any visible text; use 256 or
more, or pass `--effort none` to `fak run`. `fak run` accepts `--effort` for
this model but refuses `--thinking-budget`.

**Bare `fak run`.** With no model, or when the first argument is prompt text
containing spaces, `fak run` prints
`fak run: no model named; using inkling2-mini (override: fak run <model> [prompt])`
and continues. A single-word first argument is still read as a model name. On
other platforms a bare `fak run` remains a usage error.

**Serving.** `fak serve --gguf inkling2-mini` serves the same checkpoint on
Metal through the OpenAI-compatible endpoints. Today it keeps one resident
model, decodes greedily, and handles one request at a time. It does not use the
DFlash2 draft, so it decodes more slowly than `fak run`. A split GGUF, the
larger Inkling-2-Small checkpoint, and a build without the native Metal target
are refused with a named reason before any weights load.

**`fak up`.** On a Mac that meets the requirements above, `fak up` selects
Inkling-2-Mini instead of a Qwen tier. That session is text-only and serves one
request at a time: a request that carries tool definitions or a thinking budget
is refused, so use a Qwen tier for tool-calling agents. `fak up --model 27B` (or another tier) returns to the Qwen
ladder, which is also what `fak up` uses on smaller Macs, on a build without the
native Metal target, and on every other platform.

Measured throughput on a 36 GB M3 Pro is in the
[M3 Pro Inkling-2-Mini record](../benchmarks/published/m3pro-inkling2-mini-metal/RESULTS.md).

---

## Ternary Bonsai-2 27B (PQ2_0)

The [Prism Bonsai-2 GGUF](https://huggingface.co/prism-ml/Ternary-Bonsai-2-27B-gguf)
uses Qwen3.8's hybrid architecture, signed Hadamard activations, and packed
group-128 ternary matrices. The native `fak` loader retains `PQ2_0` blocks and
runs this checkpoint on the CPU on Apple Silicon. An explicit `--metal` request
refuses until the model's Metal residency and transform path are qualified.

Pull the pinned, tested artifact, then use the local GGUF path printed by the
pull command:

```bash
fak model pull 'hf://prism-ml/Ternary-Bonsai-2-27B-gguf@b072e1d3b35a0a630cece372c2127528e0994386/Ternary-Bonsai-2-27B-PQ2_0.gguf'

MODEL=/absolute/path/to/Ternary-Bonsai-2-27B-PQ2_0.gguf
FAK_STREAM_STALL_TIMEOUT_S=600 fak serve --gguf "$MODEL" \
  --backend cpu --engine inkernel --native-context-tokens 512 \
  --model bonsai2-pq2 --addr 127.0.0.1:18080
```

The longer first-token window accommodates CPU prefill of this 27B checkpoint;
it does not switch to another inference engine. Once `/healthz` reports
`ok: true`, use the ordinary chat endpoint:

```bash
curl -sS http://127.0.0.1:18080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"bonsai2-pq2","messages":[{"role":"user","content":"Reply with ready."}],"max_tokens":8,"temperature":0,"fak":{"native_inference_receipt":true}}'
```

The native receipt should report `engine: "inkernel"`, a CPU backend, and
`fallback_active: false`. The pinned artifact's SHA-256 is
`3907dc1658db1f78a9826bf8d5bcb8dc65db0d466388937af57f2294fae62ec1`.

---

## Build and qualify the native Metal binary

Metal support is compiled into the native `darwin/arm64` build with CGo enabled.
The installer now selects the Metal archive by default on Apple Silicon; CPU
archives require explicit `--variant cpu` and cannot pass Metal qualification.
Release `v0.65.0` ships `darwin_arm64_metal.tar.gz` directly. Missing assets for other versions produce an actionable error.
Vulkan publication remains pending its release and hardware gate. The commands
below build and qualify the native Metal backend from source. MLX remains a
comparison runtime.
Install Xcode Command Line Tools and Go 1.26+, then build from a clean
committed checkout (or a managed worker) to a unique temporary path and inspect the actual
Mac and backend:
A pure-Go binary never fails silently: `fak serve`, `fak run`, and `fak up` stamp a
`backend=cpu (metal-not-compiled)` or `backend=cpu (metal-no-device)` skip-reason line at startup, and
`fak hil --probe --json` reports the physical Metal capability and availability state.

```bash
xcode-select -p
go version
system_profiler SPHardwareDataType
sysctl -n hw.memsize

FAK_BIN="$(mktemp -d)/fak"
CGO_ENABLED=1 GOOS=darwin GOARCH=arm64 \
  go build -trimpath -o "${FAK_BIN}" ./cmd/fak
file "${FAK_BIN}"
"${FAK_BIN}" hil --probe --json
"${FAK_BIN}" hil --json
```

The discovery probe passes when it reports `kind: "metal"`, `architecture: "arm64"`,
`physical_available: true`, `memory_unified: true`, the device name, and a non-zero Metal
working-set size. The second command executes the physical micro-dose suite and must report
`all_passed: true`. `mps_available` may be false; the Q4_K native shader path does not require
MPS.

Then run a fail-loud native server smoke. Use the weight estimate below to plan capacity,
then confirm total process headroom on the intended Mac and workload:

```bash
# Terminal 1
"${FAK_BIN}" serve --gguf qwen38:27b-q4 --metal --addr 127.0.0.1:18080

# Terminal 2
curl -fsS http://127.0.0.1:18080/healthz
curl -fsS http://127.0.0.1:18080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen38:27b-q4","messages":[{"role":"user","content":"Reply with ready."}],"max_tokens":1,"temperature":0,"fak":{"native_inference_receipt":true}}'
```

Acceptance requires a successful health response with `engine: "inkernel"` and a response
receipt under `fak.native_inference_receipt` with `backend: "metal"`, a non-empty
`forward_path`, and `fallback_active: false`.

FAK detects the Metal device and its usable working-set size at runtime rather than matching
an M-series product name. Apple's [Metal feature-set tables](https://developer.apple.com/metal/capabilities/)
map M3 to Apple GPU family 9 and M5 to family 10, so M5 compatibility is expected from the
runtime contract. That is not a performance result. A base M5 cannot be assumed to equal or
beat every M3 Pro or Max: GPU configuration, memory bandwidth and capacity, cooling, and the
workload all affect the result.

For a performance claim, measure both physical Macs with the same source revision and build
flags, model artifact digest and quantization, prompt/context/output-token envelope, sampling,
concurrency, warm-up/repetition policy, and power state. Record the hardware probe and native
receipt for each run. Physical M5 qualification is tracked in
[#12681](https://github.com/anthony-chaudhary/fak/issues/12681); until it lands, retain the M3
figures later in this guide as historical M3 evidence.

---

## 1. Unified memory model sizing

Apple Silicon uses unified memory shared between the CPU, GPU, operating system, and other
applications. The values below are approximate model-weight sizes. They are useful download
and first-pass capacity estimates, but they do not measure total process footprint or prove
that a model will run without swap.

| Model Alias | Quantization | Approximate Model Weights | What This Estimate Covers |
|---|---|---:|---|
| `inkling2-mini` | UD-Q3_K_XL | 13.6 GB, plus about 990 MB for the DFlash2 draft | File sizes only; the planner budgets about 15.5 GB resident before session memory |
| `smollm2` | Q4_K_M | ~1.0 GB | Model weights only (compact fallback tier) |
| `qwen38` (`qwen38:27b-q2k`) | UD-Q2_K_XL | 9.4 GB | Model weights only |
| `qwen38:27b-q4` | Q4_K_M | ~17.1 GB (15.93 GiB) | Pinned artifact weights only; context length and concurrency add runtime memory |

Allow additional memory for the KV cache, Metal buffers, command and scratch allocations,
the Go heap, model loading, macOS, and other applications. Confirm the ready-state and peak
process footprint on the intended model, context length, concurrency, and hardware before
treating an estimate as an operating envelope.

A 2026-09-09 native-v2 diagnostic candidate illustrates the gap. On a physical M3 Pro with
36 GiB, Qwen3.8-27B Q4_K_M at 4K context reached a ready-state process footprint of
29,821,769,400 bytes (27.77 GiB), above its 24 GiB candidate review limit, before any chat
request. This was not a clean-trunk result: binary digest prefix `504d37fb` came from base
`7a62f603d` plus an uncommitted managed candidate bundle. It does not establish M5 memory or
performance. Runtime memory investigation is tracked in
[#12684](https://github.com/anthony-chaudhary/fak/issues/12684), and physical M5 qualification
remains [#12681](https://github.com/anthony-chaudhary/fak/issues/12681).

---

## 2. Inspect and pull models

Check available model aliases, local cache state, and download progress with `fak`'s built-in discovery tools:

```bash
# List all known model aliases and whether they are cached locally
fak ls

# Inspect the canonical default model identity
fak model-default

# Pull weights into local cache on demand (resumable)
fak pull inkling2-mini   # Inkling-2-Mini UD-Q3_K_XL (~13.6 GB + ~990 MB DFlash2 draft)
fak pull qwen38          # Qwen3.8-27B UD-Q2_K_XL (~9.4 GB, tool-calling tier)
fak pull qwen38:27b-q4   # Qwen3.8-27B Q4_K_M (~17.1 GB)
```

Downloads are stored in `~/.cache/fak-models/hub/` or `~/Library/Caches/fak-models/hub/`.

---

## 3. Option A: Instant interactive REPL (`fak run`)

`fak run <model>` provides an Ollama-style chat REPL without launching a background server or network listener. On a Mac with 24 GB or more, start with [`fak run inkling2-mini`](#inkling-2-mini-the-first-run-default).

The Qwen3.8 aliases work on any Apple Silicon Mac that fits them:

```bash
# Interactive multi-turn chat (Ctrl-D or Ctrl-C to exit)
fak run inkling2-mini

# Or with Qwen3.8-27B (for smaller Macs or tool-calling workloads)
fak run qwen38

# One-shot command-line query
fak run inkling2-mini --max-tokens 256 "Explain RadixAttention prefix caching in one sentence"
```

### Witnessed prefix cache reuse
On every turn, `fak run` prints the kernel's **witnessed KV-prefix reuse** to `stderr` (keeping `stdout` pipe-clean):
```text
  cache: reused 128/160 prompt tok (80% frozen, by=vdso) — computed 32
```
Subsequent conversation turns automatically reuse the prior conversation context from cache.

---

## 4. Option B: Metal GPU server + chat (`fak serve` + `fak chat`)

To serve through native Metal on Apple Silicon, launch the Metal GPU server. This enables:
- Native Metal GPU prefill and decode kernels (`metalgemm`).
- In-kernel RadixAttention prefix caching for repeated prefixes.
- OpenAI-compatible `/v1/chat/completions` and Anthropic-compatible `/v1/messages` endpoints.

### Step 1: Start the server

Metal GPU acceleration and resident Q4_K tensor decoding are auto-selected on Apple Silicon, and `--gguf` accepts model aliases directly without manual pulls or environment variables:

```bash
fak serve --gguf inkling2-mini
```

Verify the server is ready:
```bash
curl -s http://127.0.0.1:8080/healthz
# Expected acceptance shape: {"engine":"inkernel","model":"inkling2-mini","ok":true}
```

### Step 2: Chat with the server

Use `fak chat` as an interactive client. When run locally, it auto-connects to the server on `:8080` and auto-detects the loaded model:

```bash
fak chat
```

Or connect explicitly if using custom ports, remote hosts, or model routing:
```bash
fak chat --base-url http://127.0.0.1:8080/v1 --model inkling2-mini
```

Or query with standard `curl`:
```bash
curl -s http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "inkling2-mini",
    "messages": [{"role": "user", "content": "Write a Go function to reverse a slice."}]
  }'
```

### Step 3: Run Pi coding agent directly against the Metal server

Connect the [Pi](https://github.com/earendil-works/pi) terminal coding agent to `fak serve` ("raw" without guard):

```bash
# Terminal 1: start server and write ~/.pi/agent/models.json
fak serve --gguf inkling2-mini --pi

# Terminal 2: launch Pi connected directly to the backend
fak pi
# or run pi CLI directly: pi --provider fak --model inkling2-mini
```

---

## 5. Option C: Turnkey Apple Silicon Auto-Provisioner (`fak up`)

`fak up` probes your Mac's unified memory using `macfit`, estimates a model tier and
reservation headroom, and starts the server with an interactive REPL. The plan is an
estimate; it does not prove runtime peak memory or guarantee that macOS will not swap. Confirm
the loaded model's process footprint and memory pressure under the intended context and
concurrency before relying on the estimated headroom:

```bash
fak up
```

On a Mac with 24 GB or more and a native Metal build, the default tier is
[Inkling-2-Mini](#inkling-2-mini-the-first-run-default). Otherwise it is a Qwen tier.

Flags:
- `fak up --dry-run`: profile unified memory and print the allocation plan without loading weights.
- `fak up --headless`: run the background server without opening the terminal REPL.
- `fak up --model 27B`: override auto-selected model tier.
- `fak up --max-rss auto`: arm the memory guard at the measured idle footprint plus one session's KV plus 15% (`--max-rss-headroom`). It also accepts bytes or a size like `30GiB`, and unset or `0` leaves the guard off. A hardcoded ceiling at or below the footprint is raised to that derived value with a loud warning, so a stale plist cannot crash-loop the service. Pass `--max-rss-strict` to refuse to start (exit 78) instead.
- `fak up status` / `fak up off [--for 30m]` / `fak up on`: control the default-on native service, the `com.fak.up` LaunchAgent. `off` writes a dev-off marker and runs `launchctl bootout`, so the service stays off for dev work (a bench run, a real-model test). A plain `off` also runs `launchctl disable`, which keeps the service off across logins until `on`. `off --for <dur>` skips the disable and starts a waker that runs `on` when the window lapses. A reboot during the window restores the service early, since it is default-on. `on` re-enables the job, re-bootstraps it from the plist, and waits for `/healthz` to report ready. launchd ignores plist edits until the next bootstrap, and `status` reports that drift as `STALE_DEFINITION` (#13535).

---

## 6. Option D: Protect coding agents with local Qwen3.8 (`fak manage`)

Wrap existing coding agents (Claude Code, Codex, OpenCode) with your local Qwen3.8 model (`fak guard` is a compatibility alias for `fak manage`). The kernel provides in-memory model execution while enforcing a capability floor (`default_open` + structural safety floor by default; pass `--posture fail_closed` for strict default-deny):

```bash
# Manage Claude Code using local Qwen3.8 GGUF
fak manage --gguf qwen38:27b -- claude

# Manage Codex using local Qwen3.8 GGUF
fak manage --gguf qwen38:27b -- codex
```

Every tool call proposed by the agent is adjudicated locally before execution, blocking path escapes and destructive operations.

---

## 7. Option E: Direct Claude Code harness on local Mac backend (`fak claude` — raw, without guard)

If you prefer running Claude Code directly against `fak serve` without the local guard wrapper:

```bash
# Terminal 1: run Metal GPU server with Claude configuration
fak serve --gguf qwen38:27b-q4 --claude

# Terminal 2: launch raw Claude Code connected to fak serve
fak claude
```

Use `fak claude --dry-run` to preview the injected Anthropic environment, or `fak claude config --write` to update `.claude/settings.json`.

---

## 8. Option F: Direct Codex harness on local Mac backend (`fak codex --raw` — raw, without guard)

If you prefer running OpenAI Codex directly against `fak serve` without the local guard wrapper:

```bash
# Terminal 1: run Metal GPU server with Codex configuration
fak serve --gguf qwen38:27b-q4 --codex

# Terminal 2: launch raw Codex connected to fak serve
fak codex --raw
```

Or connect existing Codex CLI installations manually or via config generation:
```bash
# Write or update ~/.codex/config.toml with fak serve backend provider
fak codex config --write

# Or preview the config.toml snippet
fak codex config

# Run single headless probe turn with raw Codex
fak codex --raw --probe "Explain prefix caching in one sentence"

# Dry-run to inspect exact CLI invocation and -c overrides
fak codex --raw --dry-run
```

---

## 9. Performance verification on Mac

To verify Apple Silicon Metal performance on your Mac against committed baseline contracts:

```bash
make mac-perf
```

This runs on-device Metal GEMV/GEMM microbenchmarks and validates the 3-way Mac comparison packet (fak-native vs llama.cpp vs MLX). Packet validation checks internal consistency; it does not establish physical three-way engine execution. For the separate evidence classes and methodology, see:
- [Simulated three-way Mac fixture (M3 Pro; physical comparison pending)](../notes/MAC-THREEWAY-BENCH-2026-09-03.md)
- [Mac many-agent shared-prefix cache-value study](../notes/MAC-MANYAGENT-CACHE-VALUE-2026-09-03.md)
- [Qwen3.8-27B latest benchmark details](../benchmarks/QWEN38-27B-LATEST.md)
