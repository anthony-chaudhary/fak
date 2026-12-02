# hostiq q8 integer-exact contract (v1)

Status: normative for the `ModeQ8K` path. The GPU lane (L4) must match this file
bit for bit. Ticket ds41-hostiq-cpu-kernels-20261201. Default greedy path is
unchanged; this contract is only used when `FAK_V41_STATIC_PLACEMENT=1` selects
the hybrid host path (the hybrid mode has its own greedy shas, gated by KL/top-1).

## Scope

- Weight formats: IQ2_XXS, IQ2_XS, IQ1_M (256-weight super-blocks).
- Activations: f32 input per token row, converted once to q8_K blocks.
- Output: f32 per output row.

The contract fixes three things: the activation quantizer, the per-super-block
integer dot, and the float combine order. Any implementation that does the same
float32 operations in the same order is conforming.

## 1. Activation quantization (once per token row)

Input `x` has `cols = nb * 256` values. For each block `b` in `0..nb-1`, over
`xb = x[256b : 256b+256]`:

1. `amax` and `maxv`: scan j = 0..255 in order. Let `av = |xb[j]|`. Update when
   `av > amax` (strict), setting `amax = av` and `maxv = xb[j]` (signed value).
   The first maximum in scan order wins ties.
2. If `amax == 0`: `D = 0`, all `qs = 0`. Stop for this block.
3. `iscale = float32(-127) / maxv` (float32 division).
4. For each j: `p = float32(iscale * xb[j])` (float32 multiply, rounded to f32),
   `q = RoundToEven(float64(p))`, clamp `q` to `[-127, 127]`, `qs[j] = int8(q)`.
5. `D = float32(1) / iscale` (float32).

The stored block is `{D float32, qs [256]int8}`. This is llama.cpp's q8_K rounding
with `-127` as the scale numerator. There is no `-128` value; `qs` is always in
`[-127, 127]`.

Reference: `QuantizeQ8K` in `hostiq.go`.

## 2. Weight dot (exact integer, per super-block)

For each output row `o`, super-block `b`, and its raw 66/74/56-byte record (see
`Format.BlockBytes`), compute the integer sums below. All integer arithmetic is
exact (int32; the worst case is about 4.3e7, far below 2^31).

- IQ2_XXS: `isum = sum over ib32 in 0..7 of (2*(aux1>>28)+1) * sub(ib32)`, where
  `sub` sums four 8-value groups: `groupSum(grid[l], signs[l], qs[32*ib32+8l ..])`.
  Each `groupSum` is `sum_j (sign_j ? -mag_j : mag_j) * q_j` for j = 0..7.
- IQ2_XS: `isum = sum over ib32, l in 0..3 of wgt(ib32,l) * groupSum(grid[qv&511],
  signs[qv>>9], qs[32*ib32+8l ..])`, with `wgt = 2*(scales[ib32]&15)+1` for
  `l/2 == 0` and `2*(scales[ib32]>>4)+1` otherwise.
- IQ1_M: `isum1 = sum wsel[l/2] * g(ib32,l)` and
  `isum2 = sum wsel[l/2] * dsign[l] * qsum(ib32,l)`, where `g` is the signed grid dot
  and `qsum` is the plain sum of the 8 q values for that group. Both sums run over
  ib32 in 0..7 and l in 0..3. The `wsel`, `dsign`, and `index` derivations follow
  `RefQ8KRow` in `ref.go`.

Within a block, the order of these integer sums does not matter (they are exact).

## 3. Float combine (fixed order, no FMA)

Let `acc` start at `float32(0)`. For `b = 0..nb-1` in ascending order:

- IQ2_XXS and IQ2_XS:
  `acc = acc + (((dw * D) * 0.125) * float32(isum))`
- IQ1_M:
  `acc = acc + ((dw * D) * (float32(isum1) + (0.125 * float32(isum2))))`

Here `dw` is the f16 super-block scale of the weight row (IQ1_M: the 16-bit scale
assembled from the four scale words as in `RefQ8KRow`), `D` is the activation block
scale, and every product is a float32 operation. The row result is `acc`.

No fused multiply-add is allowed. The C build uses no `-mfma`, and the CUDA kernel
must compile with FMA contraction disabled (`--fmad=false` or equivalent) so that
the multiplies and adds above round separately.

Reference: `RefQ8KRow` in `ref.go`. C: `q8k_row` in `hostiq.c`.

## 4. Grouped MulMatID (per-layer host expert forward)

Public Go entry point used by the hybrid host layer:

    func MulMatID(p *Pool, mode Mode, mats []Matrix, ids []int32, x []float32,
                  tokens, k int, y []float32) error

Semantics for the q8 mode: for token `t` and slot `j`, with `e = ids[t*k+j]`,
`y[(t*k+j)*rows : ...] = mats[e] . q8(x[t*cols : ...])`. Each token is quantized
once and shared by every slot that routes it.

### Quantize-once API (v2)

    func QuantizeTokens(x []float32, tokens, cols int) ([]Q8KBlock, error)
    func MulMatIDQ8(p *Pool, mats []Matrix, ids []int32, q []Q8KBlock,
                    tokens, k int, y []float32) error

`QuantizeTokens` quantizes each token row once (section 1). `MulMatIDQ8` runs the
grouped product on those blocks and returns the same bits as `MulMatID` in
`ModeQ8K` on the source activations. The layer forward uses it so that gate and up
share one quantization of `x_t`. The down input is quantized once per (t, j) pair,
since each pair owns its activation row.

### Layer forward (implemented, L2 call surface)

File: `internal/model/v41_hostiq_adapter.go`.

    func hostiqLayerForward(p *hostiq.Pool, mode hostiq.Mode, gate, up, down []hostiq.Matrix,
                            ids []int32, weights, x []float32, tokens, k int, out []float32) error
    func hostiqLayerForwardScratch(s *hostiqLayerScratch, p *hostiq.Pool, mode hostiq.Mode,
                            gate, up, down []hostiq.Matrix, ids []int32, weights, x []float32,
                            tokens, k int, out []float32) error

- `gate[e]`, `up[e]`: `[ffn][d_model]` matrices; `down[e]`: `[d_model][ffn]`.
- `ids`, `weights`: `tokens*k` picks and f32 routing weights, slot order `j = 0..k-1`.
- `x`: `tokens*d_model` f32. `out`: `tokens*d_model` f32, overwritten.
- `hostiqLayerScratch` holds the h1/h2/r/qx/qa buffers. A nil scratch allocates per
  call. Results never depend on the scratch contents.
- Steps per (t, j): `h1 = gate[e] . q8(x_t)`, `h2 = up[e] . q8(x_t)`,
  `a_i = SwiGLU(h1_i, h2_i)` (q8c expf, section 4 notes), `q8(a)` (section 1, rounding applied to `a`),
  `r = down[e] . q8(a)`, then `out_t += weights[t*k+j] * r` accumulated over
  `j = 0..k-1` in ascending order (float32, `out_t` starts at 0).
- SwiGLU (q8 path only): `a_i = SwiGLU(h1_i, h2_i) = g / (1 + qexp(-g)) * u` with
  `g = h1_i`, `u = h2_i`, implemented as `hostiq.SwiGLU` (`swiglu_q8c.go`). When the model
  sets `swiglu_limit = L > 0` (DS4.1: L = 10), the clamp of `k_v41q8c_gate_up` runs first:
  `g = min(g, L)` and `u = clamp(u, -L, L)`, implemented as `hostiq.ClampSwiGLU` and
  `hostiq.SwiGLUClamped`. `L <= 0` means no clamp. The model entry point that takes L is
  `hostiqLayerForwardLimitScratch`; `hostiqLayerForward` and `hostiqLayerForwardScratch` pass 0.
  ModeExact applies the same clamp before `silu(g) * u`. `qexp` is the
  q8c expf: range reduction `n = RoundToEven(float32(x*log2e))`, `r = x - n*ln2hi - n*ln2lo`
  (each product wrapped in float32), degree-7 Horner in float32 (coefficients 1/7!..1, with
  the two trailing 1s), then exact scaling by `2^n` split as `2^(n/2) * 2^(n-n/2)` (truncating
  division). Domain (-87, 88): x <= -87 gives 0, x >= 88 gives +Inf, NaN passes through.
  Measured worst error vs correctly rounded exp is 1 ULP on the test sweep. The C mirror is
  `hostiq_q8c_swiglu` in `hostiq.c` and the device mirror is `v41q8c_expf` in
  `cuda/v41_q8c_mmid.cuh`; `swiglu_q8c_test.go` pins Go and C to the same bits. The device
  side is not yet witnessed (no nvcc on the workstation).
- Float rounding: the Go reference (`ref.go`) wraps each product in an explicit
  `float32(...)` conversion. The Go spec then forbids FMA fusion, so the reference
  matches the C path on every GOARCH.

### Kernel notes (v2)

- IQ2_XXS and IQ2_XS q8_K rows have an AVX2 kernel that works on whole 32-weight
  sub-blocks (one 256-bit maddubs/madd per sub-block). Integer sums are exact, so
  the bits equal the scalar and reference rows. IQ1_M still uses the per-group AVX2
  path.
- Bench shapes: gate/up `2304x5120` (`BenchmarkHostIQMatVec`) and down `5120x2304`
  (`BenchmarkHostIQDownMatVec`). Both are workstation CPU numbers on a shared box and
  are noisy; the speed target is not met (see the lane report).

## Tests that gate this contract

- `hostiq_test.go`: C q8k rows equal `RefQ8KRow` bit for bit for all three formats.
- Layer forward equals the step-by-step reference above, bit for bit, for the q8
  path (the SwiGLU step uses the same Go function on both sides).

## Non-goals of v1

- Not bit-identical to the f32 `ModeExact` path. The q8 path has its own greedy
  shas and needs the KL/top-1 agreement gate (`CompareLogits`) before any default
  use.
- No change to `kQuantPackedRowsInto` or the default path.
