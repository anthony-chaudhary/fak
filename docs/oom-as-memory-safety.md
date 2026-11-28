# OOM as a Memory-Safety Bug

> **Invariant.** `fak` treats an out-of-memory failure—whether a device allocation failure (`cudaMalloc` / Vulkan / Metal OOM), a host allocation failure (`runtime: cannot allocate memory`), or an OS OOM-killer / jetsam termination—as a **memory-safety bug** on par with a buffer overflow or memory leak, never an acceptable runtime failure mode.

An OOM means the system committed to work without verifying that the memory budget could hold it, or retained state without a bound. Every layer of `fak` must **plan ahead, enforce live-free floors, shrink under pressure, or refuse cleanly with a typed error** before an allocation can fail.

## Four-Layer Defense

1. **Unified live-free budget with floor (`internal/compute`)**
   - Every device and host budget reserves a headroom fraction **and** an absolute floor via `compute.BudgetAfterHeadroomFloor`:
     - Device: `DefaultDeviceHeadroomFraction = 0.15` (15%), floor `DefaultDeviceHeadroomFloorBytes = 1 GiB`.
     - Host: `DefaultHostHeadroomFraction = 0.15` (15%), floor `DefaultHostHeadroomFloorBytes = 16 GiB`.
   - Live budgets are derived from live free memory plus the process's own already-resident bytes (`compute.LiveBudgetBase`), clamped to total capacity, so re-checks never double-subtract own residency and never exceed physical limits.

2. **Load-time pre-allocation planning (`cmd/fak`, `internal/ggufload`)**
   - Model load plans must account for all resident and transient consumers before uploading: dense weights, KV cache, activation/GEMM scratch, allocator pool slack, and activated-expert rings.
   - If a tier cannot fit, `fak` walks the offload/shrink ladder (drop opportunistic page cache -> unpin host RAM pool -> shrink VRAM expert slots -> shrink admitted context/batch to floor) before emitting a typed `*compute.FitError` refusal.

3. **Request-time admission & pressure shrink (`internal/agent`, `internal/engine`, `internal/ctxmmu`)**
   - In-kernel GPU and host capacity prechecks refuse or trim before allocation-heavy decode/prefill steps.
   - Proactive memory-pressure trims and downward-only KV/ring caps prevent concurrent decode or long contexts from starving activation scratch.

4. **Leak & unbounded-growth prevention (`internal/leakcheck`)**
   - Every long-lived map, cache, queue, and goroutine pool must carry a hard cap and deterministic teardown, verified by `leakcheck.BoundedSize`, `leakcheck.AllocScaling`, or `leakcheck.Stable` with positive-control tests.

## Tracked OOM Closure Map

| Issue | Scope | Layer |
|---|---|---|
| [#14565](https://github.com/anthony-chaudhary/fak/issues/14565) | Epic: `fak` never OOMs — treat OOM as a first-class memory-safety bug | Cross-layer |
| [#14541](https://github.com/anthony-chaudhary/fak/issues/14541) | `--expert-ring-bytes auto` underestimates `non_ring_device` on 96 GiB CUDA | Layer 2 |
| [#14344](https://github.com/anthony-chaudhary/fak/issues/14344) | CUDA KV pool sizing starves activation allocations under concurrent decode | Layer 2 / 3 |
| [#14097](https://github.com/anthony-chaudhary/fak/issues/14097) | Bound sequence-prefill GEMM scratch peak on 24 GiB devices | Layer 2 |
| [#13267](https://github.com/anthony-chaudhary/fak/issues/13267) | `fak up` native Qwen server OOM / jetsam restart | Layer 1 / 2 |
| [#12415](https://github.com/anthony-chaudhary/fak/issues/12415) | Account for resident device weight memory in KV cache geometry sizing | Layer 2 |
| [#11922](https://github.com/anthony-chaudhary/fak/issues/11922) | Admit Vulkan allocations against explicit physical memory pools | Layer 2 |
| [#13667](https://github.com/anthony-chaudhary/fak/issues/13667) | Owner-aware cgroup host-memory admission guard for heavy model jobs | Layer 1 / 3 |
| [#13031](https://github.com/anthony-chaudhary/fak/issues/13031) | Downward-only KV cap so offload-driven residency cannot regrow mapped KV | Layer 3 |
