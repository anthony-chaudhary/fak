<p align="center">
  <picture><source media="(prefers-color-scheme: dark)" srcset="visuals/brand/fak-logo.svg"><img src="visuals/brand/fak-logo-ink.svg" alt="fak logo" width="320"></picture>
</p>

# fak

**A zero-Python Go+CUDA inference runtime and Live-Dev Engine Framework.**

> **TL;DR:** Run local or single-node Go+CUDA inference (`fak up` / `fak serve`), give coding agents a parity-gated MCP live-dev loop (`fak engine dev`) with automatic rollback, and lock human-owned policy floors (`LockedFloors` and optional `fak guard`).

`fak` is a Live-Dev Inference Engine Framework where AI agents are the primary developer and operator, and human engineers set fail-closed policy floors and consume verified outcomes:

- **Bundled Go+CUDA runtime (`fak up` / `fak serve`) `[HW-WITNESSED]`:** Fits `128K` context on a `16 GB` RTX 5080 via opt-in NVFP4 KV (`0 GiB` spill), hits `59.28 tok/s` 512K FP8 decode and `944.53 tok/s` (`ctx=512`, `f16` KV, `C=16`) on RTX PRO 6000, and sustains `970–1,049` cluster `tok/s` across a 50-subagent A100 fanout (`91/91` ok) — with single-stream short-context losses and pending multi-GPU TP/PP published below.
- **Agent-operable live-dev control plane (`fak engine dev` / `pkg/enginekit`) `[SW-VERIFIED]` + `[HW-WITNESSED]` single-op GPU swap:** SHA-256 content-hashed watcher, parity-gated hot reload with automatic regression rollback (`reload.applied` / `reload.rolled_back`), SSE diagnostics (`/v1/engine/events?stream=1`), self-describing schema (`/v1/engine/schema`), and a 9-tool MCP surface (`/v1/engine/mcp`). On RTX 5080 (`fak@51d4c3b6c4`), live in-process `argmax_f32` CUDA PTX hot-swap matched `64/64` greedy tokens (`426.54 -> 429.41 tok/s`, `63` launches, `0 GiB` weight re-upload, `14/14` probes, broken PTX `rolled_back` with `64/64` post-rollback match; single-op uncaptured decode — CUDA-Graph multi-op swaps remain separate scope).
- **Human-owned policy floors (`LockedFloors` & optional `fak guard`) `[SHIPPED]`:** Fail-closed security invariants (`quarantine`, `zero_egress`, `tenant_isolation`, `signed_receipts` rejecting drift with HTTP `403` `policy_violation` or MCP `isError: true`), clamped `ControlGuardrails`, pinned `engine.lock.json` contracts, and an optional `362 ns` (M3 Pro allow-path) structural tool-call floor (`default_open` + opt-in `fail_closed`, `0/38` local model-free AgentDojo ASR).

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

On an M3 or later Apple Silicon Mac with 24 GB+ unified memory and macOS 26.4+, `fak` `v0.63.0` can also run Inkling-2-Mini by name (about 14.6 GB download; see the [Mac guide](docs/fak/mac-local-models.md#inkling-2-mini-the-first-run-default)):

```sh
go install github.com/anthony-chaudhary/fak/cmd/fak@v0.63.0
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

## Live-Dev Engine Framework (`fak engine dev`)

When static YAML flags hit a wall, `pkg/enginekit` (`v1alpha1`) lets developers and agents scaffold an 8-plane Go engine, lock security floors, and hot-reload changes without restarting the server (`fak@4933f17edf`):

```sh
fak engine init --dir ./my-engine --module example.com/my-engine --preset airgapped-cyber-enclave
cd ./my-engine && go run ./cmd/engine --serve --addr 127.0.0.1:8080
fak engine dev --url http://127.0.0.1:8080 --component decode-kernel --source ./my-engine/engine/kernel.go --json
```

1. **Discover:** Agents read `GET /v1/engine/schema` and `POST /v1/engine/mcp` (`tools/list`) for all 8 planes and 9 typed MCP tools.
2. **Floor holds:** Attempting to weaken `LockedFloors` fails closed with HTTP `403` `policy_violation` on `POST /v1/engine/rsi/policy` (and `isError: true` on MCP `engine_policy_apply`).
3. **Auto-rollback & apply:** Parity-breaking edits emit `rejected`; latency regressions emit `rolled_back` (`auto_rolled_back: true`); verified improvements emit `applied` and increment generation with zero process restarts.

See the [Engine Kit & live-dev guide](docs/engine-init.md) and the [RTX 5080 live CUDA PTX hot-swap receipt](docs/benchmarks/published/rtx5080-enginekit-live-cuda-hotswap-20261205/RESULTS.md).

## Benchmarks

![fak benchmark sweep: Inkling-2-Mini on Blackwell and AMD Vulkan gap, sorted from largest leads to where fak trails](visuals/61-hero-benchmark-sweep.png)

On one RTX 5080 16 GB, `fak`’s CUDA engine decodes Inkling-2-Mini at 122.34 tok/s in-process (`kv=f16`, auto context 29,184). Over HTTP at 16K context (`C4_p2048_d256`), `fak` reaches 2,017.61 ms median TTFT and 130.44 tok/s aggregate E2E output tok/s, leading the `realugbun/llama.cpp` fork (3,718.34 ms / 122.47 tok/s) and stock `llama.cpp` (4,683.83 ms / 115.69 tok/s).

Single-stream served decode trails `realugbun` on post-first rate (115.16 vs 119.50 tok/s at `C1_p512_d128`), while `fak` leads on TTFT (132.93 vs 203.79 ms) and aggregate E2E (103.58 vs 101.06 tok/s). On `sm_120f`, NVFP4 W4A4 prefill reads a 512-token prompt at 5,861 tok/s vs 3,012 for the fork; at 512K context on an RTX PRO 6000 (`sm_120`), `fak` decodes FP8 KV at 59.28 tok/s (`1.23×` vs `realugbun` 48.26, `1.72×` vs stock 34.39) and `944.53 tok/s` at `C=16` (`ctx=512`, `f16` KV).

Published caveats: RTX 5080 16K `f16` KV hits an `HTTP 500` cache limit above 19,456 positions (`>16K` coding runs require `fp8` KV auto-selection); a 14-task 32K `fp8` eval scored `pass@1 = 4/14` (`14/14` hit the 30m cap); speculative decode stays opt-in/off by default (`f32` oracle 294–326 tok/s); multi-GPU TP/PP and pure `internal/metalgemm` resident Metal receipts remain pending. See the [benchmark index](docs/benchmarks/README.md), [512K Blackwell results](docs/benchmarks/published/rtx6000-inkling2-512k-20261128/RESULTS.md), and [RTX 5080 results](docs/benchmarks/published/rtx5080-inkling2-v060/RESULTS.md).

![Aggregate prompt throughput for fak and the realugbun fork at 2, 4, and 8 concurrent requests on an RTX 5080. The table below gives the measured rates.](visuals/inkling2-cuda-prefill.svg)

| Concurrent requests | fak prompt tok/s | Fork prompt tok/s | Smaller half-run speedup |
| ---: | ---: | ---: | ---: |
| 2 | 6,037.586 | 3,337.363 | 1.802× |
| 4 | 6,038.160 | 3,537.808 | 1.675× |
| 8 | 6,033.886 | 3,648.577 | 1.633× |

Measured on one 16 GB RTX 5080 (Inkling-2-Mini 26B hybrid MoE · `UD-Q3_K_XL` · `ctx=131,072` · 121k uncached tokens · opt-in `FAK_INKLING2_KV=nvfp4`): 24/24 expert layers resident (`0 GiB` CPU/PCIe spill vs 12/24 spilled on FP16), 128k prefill `4.21×` (`283 -> 1,190 tok/s`), wall time `4.10×` (`451s -> 110s`), decode `+21.7%` (`13.9 -> 16.9 tok/s`) with exact 128k needle retrieval and 4/4 `llama.cpp` greedy match (`nvfp4` and `fp8` KV stay opt-in while needle-KL gating finishes).

## Reference and guides

[CLI reference](docs/CLI.md) · [Local model setup guide](GETTING-STARTED.md#local-model-setup) · [Engine Kit & live-dev guide](docs/engine-init.md) · [Connect your coding agent](docs/integrations/README.md) · [Hardware benchmarks](docs/benchmarks/README.md) · [Reproduce locally](docs/repro-packet.md#inkling-2-mini-reproducer-cli-only) · [How fak compares with llama.cpp](docs/native-inference-goal.md) · [Documentation](docs/index.md) · [CHANGELOG.md](CHANGELOG.md) · [Apache-2.0 license](LICENSE)

<!-- readme-verified: 2026-12-06 vs VERSION 0.63.0 + BENCHMARK-AUTHORITY · appeal-verified: 2026-12-06 · process: tools/readme_freshness_audit.py + tools/doc_appeal_scorecard.py + /refresh-readme -->
