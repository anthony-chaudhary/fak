# native-cuda-16gb

Standalone reference inference engine for a 16 GB CUDA workstation running `qwen3.8-8b` (`q4_k_m`, 32k context) using `pkg/enginekit` and `pkg/enginekit/runtime` with zero Python sidecar.

## Reproducible Build

```bash
cd examples/engines/native-cuda-16gb
go build -o engine-bin ./cmd/engine
```

For native CUDA kernels (`-tags cuda`) and a real GGUF model on RTX 50-series (`sm_120f`), first build `libfakcuda.a` from the `fak` repo root:

```bash
go run ./cmd/fak-dev build-cuda build --arch=sm_120f
cd examples/engines/native-cuda-16gb
FAK_GGUF_PATH=/path/to/model.gguf go run -tags cuda ./cmd/engine --selfcheck --json
```

## Offline Selfcheck

Emit NDJSON semantic events:

```bash
go run ./cmd/engine --selfcheck
```

Emit the structured JSON selfcheck report:

```bash
go run ./cmd/engine --selfcheck --json
```

## Serve HTTP

Start the OpenAI-compatible HTTP endpoint (`/healthz`, `/v1/chat/completions`, `/v1/engine/metrics`):

```bash
go run ./cmd/engine --serve --addr 127.0.0.1:8080
```

## Live Hot-Reload

```bash
go run ./cmd/engine --serve --addr 127.0.0.1:8080 --watch --watch-interval 500ms
fak engine reload --target http://127.0.0.1:8080 --component cuda-decode-kernel --plane decoding --source engine/kernel.go --require-parity
fak engine components --target http://127.0.0.1:8080
```

## Hill-Climb (`fak engine climb`)

Run a bounded hill-climb loop against the running server to optimize latency/throughput under the `ParityGate`, `ConcurrencyContextGate`, and `MemoryEnvelopeGate` invariants declared in `engine/spec.go`:

```bash
fak engine climb --target http://127.0.0.1:8080 --rounds 3
```

## Upgrade (`fak engine upgrade`)

Upgrade the pinned `fak` dependency and `engine.lock.json` while preserving user-owned `engine/spec.go` and `engine/hooks.go`:

```bash
fak engine upgrade --dir . --fak-version <new-version>
```
