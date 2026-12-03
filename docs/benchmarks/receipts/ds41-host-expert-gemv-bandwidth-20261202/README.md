# DS4.1 host expert GEMV: GB/s against host read bandwidth (2026-12-02)

Question: how close does the packed host expert GEMV (`kQuantPackedRowsInto`) get to the
host's memory read bandwidth, per decode token?

Bench: `BenchmarkHostExpertPackedIQ2XXSDRAM` in `internal/model/v41_host_expert_packed_test.go`.
Each op is one distinct IQ2_XXS gate projection (I=2304, H=5120, 3,041,280 bytes) from a 264-projection (~766 MiB)
rotation, past any last-level cache. MB/s counts packed bytes per second.

## Single-thread results (AMD Ryzen 9 9950X, Windows, base cc5e5f1230)

| arm | ns/op | MB/s | share of read ceiling |
| --- | ---: | ---: | ---: |
| `membw/workers=1` (plain read of the same bytes) | 310,882 | 9,783 | 100% |
| `dequant-fdot/workers=1` (SIMD block dequant, then fdot) | 10,932,520 | 278 | 2.8% |
| `packed/workers=1` (shipped path: IQ2_XXS device-order dot) | 73,536,933 | 41 | 0.4% |

The workstation was shared and loaded, so only single-thread arms ran there. A worker sweep on an
i9-13900H laptop ran under a foreign all-core process. Its read ceiling measured 0.57 GB/s for one
thread, about 1/17 of a quiet host, so those absolute numbers are rejected. Its packed arm scaled
from 2.2 MB/s at 1 worker to about 31 MB/s at 16 workers, about 14x. The H200 host was unavailable
for this run.

## Per token

A V4.1 Flash IQ2_XXS routed expert has three 3.04 MB projections, so 9.1 MB. Top-6 routing makes
54.7 MB per host-resident MoE layer per token, or 1.09 GB/token with 20 layers on the host.

| path | host time per token, 20 host layers, 1 thread |
| --- | ---: |
| read ceiling (9.8 GB/s) | 0.11 s |
| dequant-fdot (278 MB/s) | 3.9 s |
| device-order packed (41 MB/s) | 26.5 s |

## Meaning

- The host expert GEMV is compute-bound, not memory-bound: 0.4% of single-thread read bandwidth (236x).
  This is inferred from single-thread arms. The all-core read ceiling of a quiet host is still unmeasured, so the multi-thread gap is open.
- The IQ2_XXS device-order dot is 6.7x slower than dequant+fdot because every weight goes through
  `fma32`, a float64 TwoSum plus `Nextafter` emulation of CUDA `fmaf`.
- x86 FMA3 single precision (`VFMADD231PS`) rounds once, exactly like `fmaf`. A vectorized
  device-order kernel can therefore stay bit-identical to the device while removing the emulation.
  That is the next lever. The bandwidth target is roughly the 9.8 GB/s per-thread read figure above.
