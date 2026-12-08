<p align="center">
  <picture><source media="(prefers-color-scheme: dark)" srcset="visuals/brand/fak-logo.svg"><img src="visuals/brand/fak-logo-ink.svg" alt="fak logo" width="320"></picture>
</p>


# fak

**Run an AI model on your own hardware, with no Python stack to install.**

> **TL;DR:** fak is a zero-Python Go+CUDA runtime for AI models on your own hardware. It adds a parity-gated live-dev loop for coding agents and locked policy floors.

Before you download anything, check what fak would do on your machine. Then read where it loses, before you read where it wins.

```sh
fak up --dry-run   # prints the plan: which model tier fits your memory, no weights downloaded
fak up             # fetches that model, opens a local chat, and serves an API on 127.0.0.1:8080
```

New here? [Install fak for your platform](INSTALL.md#local-model-setup) first.

## Where fak loses (read this first)

These losses are published next to the wins:

- Serving one request at a time (`C1_p512_d128`), the realugbun llama.cpp fork decodes faster after the first token (HTTP decode 118.63 vs 102.45 tok/s; corrected 2026-12-07: the earlier 119.50 vs 115.16 figures had no raw artifact).
- On a 16 GB desktop GPU, f16 KV hits an HTTP 500 cache limit above 19,456 positions. Runs over 16K need fp8 KV, which fak auto-selects.
- A 14-task 32K fp8 eval scored pass@1 = 4/14, and all 14 tasks hit the 30-minute cap.
- Multi-GPU serving (tensor and pipeline parallel) is still pending.

## What it does, in plain words

- **Long context on one 16 GB GPU.** On a 16 GB desktop GPU, a 128K-token context stays fully on the card, with nothing spilled to system memory (opt-in NVFP4 KV cache).
- **Parity-gated hot reload.** You or an agent can edit the engine while it runs. Edits that break output parity are rejected, and regressions roll back automatically. On a 16 GB desktop GPU, a broken single-op CUDA kernel edit rolled back and output still matched 64 of 64 tokens. CUDA-Graph multi-op swaps are separate scope.
- **Human-owned policy floors.** You pin floors such as zero network egress or tenant isolation. An attempt to weaken one fails closed with HTTP 403 `policy_violation`.

Each feature bullet in the detail section carries an evidence tag, such as `[HW-WITNESSED]`, and the sections below link their receipts.

## Try fak

[Install fak for your platform](INSTALL.md#local-model-setup), then open a terminal.

On macOS, Linux, and Windows, `fak up` probes system memory and picks a fitting model tier. It auto-selects the available accelerator (Metal on Apple Silicon, CUDA or Vulkan on Linux and Windows, or CPU) and serves an OpenAI-compatible API on `127.0.0.1:8080`.

```sh
fak up   # -> opens a local chat prompt
```

To try a small model in one command (downloaded on first run):

```sh
fak run smollm2 "What input breaks def first(xs): return xs[0]? Write a test that catches it."
```

On a recent Mac with 24 GB+ unified memory, `fak` can also run Inkling-2-Mini by name. It needs 24 GB+ unified memory and macOS 26.4+. The download is about 14.6 GB; see the [Mac guide](docs/fak/mac-local-models.md#inkling-2-mini-the-first-run-default):

```sh
go install github.com/anthony-chaudhary/fak/cmd/fak@latest
fak run inkling2-mini
```

Or build from `main` (Go 1.26+): `git clone --depth 1 https://github.com/anthony-chaudhary/fak.git`, then `go build -o fak ./cmd/fak`.

For single-node CUDA serving or `128K` all-resident context on a `16 GB` Blackwell (`sm_120`) GPU using opt-in NVFP4 KV cache:

```sh
FAK_INKLING2_CTX=131072 FAK_INKLING2_KV=nvfp4 \
  fak serve --engine inkernel --backend cuda \
  --gguf <Inkling-2-Mini-UD-Q3_K_XL.gguf> \
  --addr 127.0.0.1:8080
```

Set `FAK_INKLING2_SERVE_BATCH=0` to disable concurrent prefill batching (Inkling-2 CUDA defaults to 25 ms batch gap / 75 ms batch wait; generic `cohortbatch` defaults to 4 ms / 25 ms). Reproduce the fixed 640-token benchmark context with [examples/inkling2-cuda-prefill.env.example](examples/inkling2-cuda-prefill.env.example).

## What you get, in detail

fak is a zero-Python Go+CUDA inference runtime and Live-Dev Inference Engine Framework. AI agents are the primary developers and operators. Human engineers set fail-closed policy floors and consume verified outcomes.

- **Bundled Go+CUDA runtime (`fak up` / `fak serve`) `[HW-WITNESSED]`:** Fits `128K` context on a `16 GB` desktop GPU with opt-in NVFP4 KV and `0 GiB` spill. It reports `59.28 tok/s` at `512K` FP8 decode on a 96 GB workstation GPU (corrected 2026-12-07: the receipt has no raw artifact in tree for this figure; see `docs/benchmarks/published/rtx6000-inkling2-512k-20261128/RESULTS.md`). The earlier `944.53 tok/s` (`ctx=512`, `f16` KV, `C=16`) figure is superseded (corrected 2026-12-07: measured on an earlier base, no current raw artifact in tree). (Corrected 2026-12-07: a prior sentence on a 50-subagent datacenter-GPU fanout at `970–1,049` cluster `tok/s` is removed; it had no tracked raw artifact.) Single-stream short-context losses and pending multi-GPU TP/PP are published below.
- **Agent-operable live-dev control plane (`fak engine dev` / `pkg/enginekit`) `[SW-VERIFIED]` + `[HW-WITNESSED]` single-op GPU swap:** Agents get a SHA-256 content-hashed watcher and a parity-gated hot reload. Regressions roll back automatically (`reload.applied` / `reload.rolled_back`). The surface also includes SSE diagnostics (`/v1/engine/events?stream=1`), a self-describing schema (`/v1/engine/schema`), and a 9-tool MCP surface (`/v1/engine/mcp`). On 16 GB desktop GPU (`fak@51d4c3b6c4`), a live in-process `argmax_f32` CUDA PTX hot-swap matched `64/64` greedy tokens. The swap ran with `63` launches, `0 GiB` weight re-upload, and `14/14` probes at `426.54 -> 429.41 tok/s`. A broken PTX edit `rolled_back` with a `64/64` post-rollback match. This is a single-op uncaptured decode swap; CUDA-Graph multi-op swaps remain separate scope.
- **Human-owned policy floors (`LockedFloors` & optional `fak guard`) `[SHIPPED]`:** These are fail-closed security invariants. Examples are `quarantine`, `zero_egress`, `tenant_isolation`, and `signed_receipts`. Drift is rejected with HTTP `403` `policy_violation` or MCP `isError: true`. Clamped `ControlGuardrails` and pinned `engine.lock.json` contracts back the floors. An optional structural tool-call floor (`default_open` with opt-in `fail_closed`) with `0/38` local model-free AgentDojo ASR. (Corrected 2026-12-07: the laptop allow-path latency figure is removed; the live measurement is still PENDING, see `docs/benchmarks/GUARD-HOP-OVERHEAD-PENDING.md`.)

## Live-Dev Engine Framework (`fak engine dev`)

When static YAML flags hit a wall, `pkg/enginekit` (`v1alpha1`) lets developers and agents scaffold an 8-plane Go engine, lock security floors, and hot-reload changes without restarting the server (`fak@4933f17edf`):

```sh
fak engine init --dir ./my-engine --module example.com/my-engine --preset airgapped-cyber-enclave
cd ./my-engine && go run ./cmd/engine --serve --addr 127.0.0.1:8080
fak engine dev --url http://127.0.0.1:8080 --component decode-kernel --source ./my-engine/engine/kernel.go --json
```

1. Discover: agents read `GET /v1/engine/schema` and `POST /v1/engine/mcp` (`tools/list`) for all 8 planes and 9 typed MCP tools.
2. Floor holds: attempting to weaken `LockedFloors` fails closed with HTTP `403` `policy_violation` on `POST /v1/engine/rsi/policy` (and `isError: true` on MCP `engine_policy_apply`).
3. Auto-rollback and apply: parity-breaking edits emit `rejected`; latency regressions emit `rolled_back` (`auto_rolled_back: true`); verified improvements emit `applied` and increment generation with zero process restarts.

See the [Engine Kit & live-dev guide](docs/engine-init.md) and the [16 GB desktop GPU live CUDA PTX hot-swap receipt](docs/benchmarks/published/rtx5080-enginekit-live-cuda-hotswap-20261205/RESULTS.md).

## Benchmarks

![fak benchmark sweep: Inkling-2-Mini on Blackwell and AMD Vulkan gap, sorted from largest leads to where fak trails](visuals/61-hero-benchmark-sweep.png)

On one 16 GB desktop GPU, `fak`’s CUDA engine decodes Inkling-2-Mini at 122.34 tok/s in-process (`kv=f16`, auto context 29,184). Over HTTP at 16K context (`C4_p2048_d256`), `fak` reaches 2,017.61 ms median TTFT. It also reaches 130.44 tok/s aggregate E2E output. That leads the `realugbun/llama.cpp` fork (3,718.34 ms / 122.47 tok/s) and stock `llama.cpp` (4,683.83 ms / 115.69 tok/s) (`-np 4 -c 16384 -fa on`; llama KV dtype and run window not recorded; the receipt is from an earlier fak build; corrected 2026-12-07).

Single-stream served decode at `C1_p512_d128` trails `realugbun` (HTTP decode 102.45 vs 118.63 tok/s). `realugbun` also leads on TTFT (267.81 vs 274.35 ms) and aggregate E2E (95.62 vs 84.54 tok/s) (the published v0.60 page and its `perf-receipt-v2.json` sit in one directory; corrected 2026-12-07: the C4_p2048 TTFT and E2E figures above are in that receipt, and its C1_p512 cell shows fak trailing realugbun).

On `sm_120f`, NVFP4 W4A4 prefill reads a 512-token HTTP prompt at 5,861 tok/s, and the realugbun fork at 3,012 tok/s. Neither figure has a committed raw, so no ratio is claimed (`docs/benchmarks/published/aegis-inkling2-prefill-nvfp4-w4a4/RESULTS.md`). At 512K context on a 96 GB workstation GPU (`sm_120`; no raw artifact in tree, and the same-window pairing is unverified), `fak` decodes FP8 KV at `59.28 tok/s` and f16 KV at `45.12 tok/s`, against `48.26 tok/s` for `realugbun` (f16) and `34.39 tok/s` for stock `llama.cpp` (f16) (corrected 2026-12-07: the earlier ratios paired fak FP8 KV against f16 baselines; at matched f16 KV fak trails the fork). The earlier `944.53 tok/s` at `C=16` (`ctx=512`, `f16` KV) is superseded (corrected 2026-12-07: measured on an earlier base, no current raw artifact in tree).

Published caveats follow. On a 16 GB desktop GPU, `f16` KV hits an `HTTP 500` cache limit above 19,456 positions, so `>16K` coding runs need `fp8` KV auto-selection. A 14-task 32K `fp8` eval scored `pass@1 = 4/14`, and `14/14` hit the 30m cap. Speculative decode stays opt-in and off by default (`f32` oracle 294–326 tok/s). Multi-GPU TP/PP and pure `internal/metalgemm` resident Metal receipts remain pending. See the [benchmark index](docs/benchmarks/README.md), [512K Blackwell results](docs/benchmarks/published/rtx6000-inkling2-512k-20261128/RESULTS.md), and [16 GB desktop GPU results](docs/benchmarks/published/rtx5080-inkling2-v060/RESULTS.md).

Corrected 2026-12-07: the concurrent-prefill table (2/4/8 requests, 6,037.586 / 6,038.160 / 6,033.886 fak prompt tok/s) and its chart were removed. No tracked raw run backs those rates or their ratios, so they are struck until a raw run is committed.

Corrected 2026-12-07: the 128K NVFP4 prefill figures (`283 -> 1,190 tok/s`, `4.21×`, wall time `451s -> 110s`), the 24/24 expert-residency claim, and the `+21.7%` decode gain are removed. No tracked raw run covers them, and the prefill comparison is NVFP4 KV against FP16 KV on the same engine, so it is confounded.

The `nvfp4` and `fp8` KV modes stay opt-in while needle-KL gating finishes.

## Reference and guides

[CLI reference](docs/CLI.md) · [Local model setup guide](GETTING-STARTED.md#local-model-setup) · [Engine Kit & live-dev guide](docs/engine-init.md) · [Connect your coding agent](docs/integrations/README.md) · [Hardware benchmarks](docs/benchmarks/README.md) · [Reproduce locally](docs/repro-packet.md#inkling-2-mini-reproducer-cli-only) · [How fak compares with llama.cpp](docs/native-inference-goal.md) · [Documentation](docs/index.md) · [CHANGELOG.md](CHANGELOG.md) · [Apache-2.0 license](LICENSE)

<!-- readme-verified: 2026-12-07 vs VERSION 0.64.0 + BENCHMARK-AUTHORITY · appeal-verified: 2026-12-06 · process: tools/readme_freshness_audit.py + tools/doc_appeal_scorecard.py + /refresh-readme -->
