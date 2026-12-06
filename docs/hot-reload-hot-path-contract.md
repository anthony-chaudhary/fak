# Hot-Reload Hot-Path Contract

Runtime hot-reload (CUDA PTX kernel slots, `pkg/enginekit` runner policies/hooks, and gateway component/KV reloaders) must add zero steady-state overhead when inactive and preserve live state under failures, graph capture, and concurrent traffic.

## The 5 Invariants

### 1. Zero-Overhead Inactive
- **C++ CUDA bitmask gate (`internal/compute/cuda/hotreload_ptx.cuh`)**: Every `fcuda_hotreload_try_*` entry point must check `g_hr_active_mask` with `__builtin_expect((g_hr_active_mask & (1u << slot)) == 0, 1)` and return `0` before dereferencing `g_hr_slots[...]` or calling `g_hr_api.launch_kernel`.
- **Go CGO gate (`internal/compute/`)**: Every Go caller of `C.fcuda_hotreload_try_*` must guard the call with `isCUDAHotReloadSlotActive(slot)` backed by the atomic `cudaHRSlotActiveMask` bitmask, incurring zero CGO crossings when inactive.
- **Enginekit zero-alloc fast path (`pkg/enginekit/runner.go`)**: `executeTurn` must avoid allocating policy maps/slices (`cloneExternalPolicy`) when no external policy rules or params are active.
- **Gateway isolation (`internal/gateway/`)**: `/v1/fak/components` and `/v1/fak/kv/reload` stay off the inference hot path when unconfigured.

### 2. Atomic Swap & Exact Rollback
- Failed or rejected reloads must leave the live generation, spec digest, active hooks, and CUDA slot state unchanged.
- Rollback to a prior generation must restore the exact prior behavior and digest (`restoreCUDAHotReloadSlotLocked` / `Runner.Rollback`).
- Reload serialization (`reloadMu`) must separate I/O, compilation, and evaluation from `mu`, which guards only the in-memory swap.

### 3. Graph Capture Safety
- **Reset after load (`internal/compute/cuda_hotreload_cuda.go`)**: `loadPTXIntoSlot` must NOT call `C.fcuda_graph_reset()` before `C.fcuda_hotreload_load_ptx(...)`. Graph reset runs only after PTX load succeeds (and on successful unload).
- **No stderr during capture (`internal/compute/cuda/hotreload_ptx.cuh`)**: `fcuda_hotreload_try_*` must never execute an unguarded `fprintf(stderr, ...)` when `g_capture_open` could be active; guard error logging with `if (!g_capture_open)` and record errors in `g_hr_launch_errors[slot]`.

### 4. Bounded State & Cancellable Lifecycle
- `Runner` sample buffers and reload history rings (`samples`, `history`) must remain strictly bounded so long-running servers cannot OOM.
- Background reload/watch goroutines must derive from a cancellable parent `context.Context` rather than `context.Background()` or `context.TODO()`.

### 5. Shift-Left Enforcement
Static gates enforce these invariants before merge:
- `fak-dev hotpath-check` (`cmd/fak-dev/hotpath_check.go`): fast (<1s) static Go + C++ verifier enforcing:
  - `CUDA_HR_ACTIVE_MASK_REQUIRED`
  - `CUDA_HR_NO_STDERR_IN_CAPTURE`
  - `CUDA_HR_GRAPH_RESET_AFTER_LOAD`
  - `CUDA_HR_GO_ACTIVE_MASK_GATE`
- `fak-testlint check` (in `fak-private`): enforces `TESTL_MUTEX_ACROSS_IO` and `TESTL_RELOAD_WATCHER_UNBOUND_CTX`.

## Verification Commands

Run the fast static hot-path gate:
```bash
go run ./cmd/fak-dev hotpath-check
go run ./cmd/fak-dev hotpath-check --json
```

Run the static gate plus paired `-race` contract tests and zero-alloc benchmark:
```bash
go run ./cmd/fak-dev hotpath-check --run-tests
```

Run individual verification suites directly:
```bash
go test -race -count=1 ./cmd/fak-dev/...
go test -race -count=1 ./internal/compute/... ./pkg/enginekit/... ./internal/gateway/...
go test -bench BenchmarkRunnerExecuteTurn -benchmem -run ^$ ./pkg/enginekit/...
```
