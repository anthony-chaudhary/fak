# Inkling-2-Mini split-attention live-key gate

**Hardware-witnessed, 2026-11-26.** One RTX 5080 16 GB (`sm_120`), CUDA 13.5, native fak CUDA execution. This is an in-process decode benchmark, not served throughput.

![Matched split-attention gate measurements](split-gate-matched.svg)

## Result

The candidate selects the reference attention kernel below 320 live keys per sequence and the 32-chunk split kernel when `live keys >= 320 × C`, where C is the number of sequences in the launch. Against the matched base, it recovered short-context throughput while staying within about 0.3% at depths 512 and 1,946. Depth 1,024 retained a -4.8% result in the unprofiled pair and is disclosed as unresolved, not attributed to the gate.

| point | base, tok/s | candidate, tok/s | reported delta |
|---|---:|---:|---:|
| short context, C1 | 96.37 / 96.27 | 103.67 / 103.80 | +7.7% |
| short context, C16 | 410.21 / 409.83 | 666.85 / 666.48 | +62.6% |
| short context, C24 | 491.86 / 491.79 | 907.77 / 908.23 | +84.6% |
| depth 512, C1 | 116.44 | 116.06 | -0.3% |
| depth 1,024, C1, unprofiled | 105.80 | 100.68 | -4.8% |
| depth 1,946, C1 | 112.86 / 112.96 | 112.52 / 112.67 | -0.3% |

A separate profiled diagnostic pair at depth 1,024 measured 100.34 tok/s for the base and 100.09 tok/s for the candidate (-0.25%). Profiling changes the execution envelope, so that pair is shown separately in the figure and does not replace or average with the unprofiled pair. The disagreement between the base's unprofiled 105.80 and profiled 100.34 also prevents a causal claim from one unprofiled pair.

Displayed deltas are recomputed from the means of the displayed, rounded arm values. They can differ by 0.1 percentage point from a headline calculated from unrounded samples.

## Matched envelope

- Model: Inkling-2-Mini UD-Q3_K_XL GGUF; 64 output tokens and 63 timed decode steps.
- Short-context arm: `TestInkling2CUDABatchDecodeBench`, replica prompt, `FAK_INKLING2_BATCH=C`, f16 batch KV, admission disabled. Two alternating repetitions per arm.
- Depth arm: `TestInkling2CUDADecodeBench`, `FAK_INKLING2_BENCH_DEPTH=D`, C1. The scalar KV format was not recorded. Two repetitions per arm at depth 1,946; one unprofiled pair per arm at depths 512 and 1,024.
- Base source: `31816e4c4e7`; candidate source recorded by `890f6f31f9bcbcbc36210689df1e1bc95438be8f`.
- Base binaries: `ggufload.test` SHA-256 `abe11f01db231e1a78cb0969ba3d4502a6e30d111bffca8902807cace54b64b8`; `compute.test` SHA-256 `2c74d7ef51fc1f2a8cc2b04332c44bda017348c3d73d1070218ca58129480931`.
- Candidate binaries: `ggufload.test` SHA-256 `d0ddbd2dbffa38408e605be07ff5598e5e631a1c930a2944c29f21ae7ef798ff`; `compute.test` SHA-256 `2b391aa48cc6dbd626b06852fcd7045bf2ee56700a9f5769078d844043d0da8a`.
- Exact CUDA suite: base 9 pass / 0 fail / 1 skip; candidate 10 pass / 0 fail / 1 skip. The extra candidate test covers the threshold gate.
- The 64-token outputs matched by FNV-64 at every measured depth: 512 `7d00547a83d96fde`, 1,024 `c9559e18b09fd3e4`, and 1,946 `028a7388ddfa4e21`.

## Reproduce

Build each source tree independently, set the model path, then alternate the base and candidate binaries under the same process and device envelope:

```text
go run ./cmd/fak-dev build-cuda build --arch sm_120 --cuda-home /opt/cuda
go test -c -tags cuda ./internal/ggufload
go test -c -tags cuda ./internal/compute

MODEL=/absolute/path/to/Inkling-2-Mini-UD-Q3_K_XL.gguf
export FAK_INKLING2_GGUF="$MODEL"

# Short-context arm.
for C in 1 16 24; do
  FAK_INKLING2_BENCH=64 FAK_INKLING2_BATCH="$C" FAK_INKLING2_BATCH_KV=f16 FAK_INKLING2_BATCH_ADMIT=0 \
    ./ggufload.test -test.run TestInkling2CUDABatchDecodeBench -test.v
done

# Depth arm.
for D in 512 1024 1946; do
  FAK_INKLING2_BENCH=64 FAK_INKLING2_BENCH_DEPTH="$D" \
    ./ggufload.test -test.run TestInkling2CUDADecodeBench -test.v
done

./compute.test -test.run TestCUDAInk2 -test.v
```

The model path and any required CUDA library path are host-specific and must be supplied identically to both arms.

## Limits

- Short-context batch rows use an identical replica prompt; this does not establish mixed-prompt batch throughput.
- Context 16,416 was not measured: the batch harness rejected caps above 4,096 and the single-stream prompt stopped at depth 1,946.
- C16 and C24 were not measured at depth because the batch harness had no depth control in this run.
- The depth-1,024 residual needs more unprofiled alternating pairs before interpretation. The profiled diagnostic is not a substitute.
- These measurements cover this model, quantization, device, and source pair only. They do not establish a general attention-kernel speedup.

Tracking: [#14522](https://github.com/anthony-chaudhary/fak/issues/14522).
