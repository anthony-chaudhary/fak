# native-cuda-16gb

Standalone reference inference engine for a 16 GB CUDA workstation running `qwen3.8-8b` (`q4_k_m`, 32k context) using `pkg/enginekit` and `pkg/enginekit/runtime` with zero Python sidecar.

## Reproducible Build

```bash
cd examples/engines/native-cuda-16gb
go build -o engine-bin ./cmd/engine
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
