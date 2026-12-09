package compute

import (
	"errors"
	"fmt"
	"math"
	"sync"
	"time"

	"github.com/anthony-chaudhary/fak/internal/compute/strix"
	"github.com/anthony-chaudhary/fak/internal/computetrace"
	"github.com/anthony-chaudhary/fak/internal/mathx"
)

// cpuref.go — the day-1 CPU *reference* backend. It is the only Backend that exists
// yet, and it is the Reference (held to max|Δ|=0): every method reproduces the exact
// arithmetic the model package uses today — the same 8-accumulator fdot tree, the same
// serial RMSNorm sum-of-squares, the same single-accumulator attention score dot, the
// same per-block Q8 reduction order, the same single-rotation eviction re-RoPE, the
// same first-max argmax. So when the model adopts this seam, its bit-identity rungs (R2
// max|Δ|=0, R14 d==0, the HF argmax oracle) see byte-identical results: the only change
// is that the loop reaches the kernel through an interface method instead of a direct
// call.
//
// It is deliberately pure Go, scalar, stdlib-only — no asm, no cgo, no os.Getenv — so it
// is ALSO the portable floor every other backend degrades to (it compiles to wasm
// unchanged). Its one unsafe use is i8View: quantized weights are read through a zero-copy
// byte view of their int8 host buffer (the inverse of NewQ4K's view), because copying the
// whole weight on every MatMul dominated the K-quant/IQ reference path. A real CPU backend
// may later expose the model's x86 AVX2/AVX-512 Q8 kernels through Tier(); that is a
// private acceleration of this same reference contract, selected by the registry, not a
// fork of the loop.

func init() { Register(&cpuBackend{}) }

// hostBuf is the CPU reference Buffer: host-resident, always Ready, holding the bytes as
// an f32 and/or int8 slice. It is the sole HostBuffer implementation, which is what makes
// host addressability unreachable on a device tensor by construction.
type hostBuf struct {
	f32   []float32
	i8    []int8
	nvfp4 bool
	// nvfp4Scales, when set, holds the NVFP4 block scales apart from the packed
	// codes in i8 (a row view cannot keep the two planes adjacent).
	nvfp4Scales []int8
	// nvfp4ScalesValid records that NewNVFP4Owned validated the block scales of
	// a payload no caller can still write, so readers skip re-validating them.
	nvfp4ScalesValid bool
}

// Ready reports the host buffer materialized; the CPU reference is synchronous so it is always true.
func (h *hostBuf) Ready() bool    { return true }
func (h *hostBuf) F32() []float32 { return h.f32 }
func (h *hostBuf) I8() []int8     { return h.i8 }

type cpuBackend struct{ identity byte }

func (c *cpuBackend) Name() string            { return "cpu-ref" }
func (c *cpuBackend) Tier() string            { return "scalar" } // a real cpu backend probes CPUID here
func (c *cpuBackend) Class() CorrectnessClass { return Reference }
func (c *cpuBackend) Caps() Caps              { return Caps{Collective: true, BatchedPrefill: true} } // synchronous, host-memory, no fusion; single-box exact collectives (collective.go)

// ---- host data entry + residency ------------------------------------------------

// NewF32 wraps host f32 data as a Tensor owned by be. This is the host-data entry point
// (used to feed the reference backend, or as the source argument to a device Upload).
func NewF32(be Backend, shape []int, data []float32) Tensor {
	return makeTensor(be, F32, RowMajor, shape, nil, &hostBuf{f32: data})
}

// NewQ8 wraps prequantized Q8_0 weight codes + per-block scales as a Tensor. shape is
// [out, in]; len(codes)==out*in; len(scale)==out*(in/block).
func NewQ8(be Backend, shape []int, codes []int8, scale []float32, block int) Tensor {
	q := &QuantSpec{Block: block, Axis: 2, Bits: 8, Symmetric: true, Scale: scale}
	return makeTensor(be, Q8_0, RowMajor, shape, q, &hostBuf{i8: codes})
}

// QuantizeQ8 builds a Q8_0 weight Tensor from an f32 [out,in] matrix using the exact
// per-block scheme model.quantizeQ8 uses (d=amax/127, code=q8round(w/d)). The result's
// MatMul is Approx vs the f32 reference — exactly the model's Q8 lane.
func QuantizeQ8(be Backend, shape []int, w []float32, block int) Tensor {
	out, in := shape[0], shape[1]
	nblk := in / block
	codes := make([]int8, out*in)
	scale := make([]float32, out*nblk)
	for o := 0; o < out; o++ {
		q, d := quantizeVecQ8(w[o*in:o*in+in], block)
		copy(codes[o*in:o*in+in], q)
		copy(scale[o*nblk:o*nblk+nblk], d)
	}
	return NewQ8(be, shape, codes, scale, block)
}

// Upload is identity for the CPU reference: host data is already resident, so it ignores `as` and returns t unchanged.
func (c *cpuBackend) Upload(t Tensor, as Dtype) Tensor {
	requireRowMajor("cpu-ref Upload", t)
	return t
}
func (c *cpuBackend) Free(Tensor) {} // host GC owns it
func (c *cpuBackend) CloneTensor(t Tensor) (Tensor, error) {
	h, ok := t.buf.(*hostBuf)
	if !ok || h == nil {
		return Tensor{}, errors.New("cpu-ref: CloneTensor requires host buffer")
	}
	var started time.Time
	if computetrace.Emitting() {
		started = time.Now()
	}
	out := t
	out.Shape = append([]int(nil), t.Shape...)
	out.buf = &hostBuf{f32: append([]float32(nil), h.f32...), i8: append([]int8(nil), h.i8...), nvfp4: h.nvfp4}
	if h.nvfp4Scales != nil {
		out.buf.(*hostBuf).nvfp4Scales = append([]int8(nil), h.nvfp4Scales...)
	}
	if t.Quant != nil {
		out.Quant = cloneQuantSpec(t.Quant)
	}
	if !started.IsZero() {
		elapsed := time.Since(started)
		payload, _ := hostTensorPayloadBytes(t)
		computetrace.Record(computetrace.Event{
			Operation: "copy", Phase: "storage", Backend: c.Name(), Device: "host",
			Kernel: "host_tensor_clone", Route: "synchronous-host", TimerDomain: "host_monotonic",
			StartedAt: started.UTC(), DurationNS: elapsed.Nanoseconds(),
			InputDType: t.Dtype.String(), OutputDType: t.Dtype.String(),
			BytesRead: payload, BytesWritten: payload, Shapes: [][]int{out.Shape}, Status: "ok",
			ProvenanceDigest: computetrace.Digest(c.Name(), t.Dtype.String(), "host_tensor_clone"),
		})
	}
	return out, nil
}

func hostTensorPayloadBytes(t Tensor) (int64, bool) {
	h, ok := t.buf.(*hostBuf)
	if !ok || h == nil {
		return 0, false
	}
	n := int64(len(h.f32))*4 + int64(len(h.i8)) + int64(len(h.nvfp4Scales))
	if t.Quant != nil {
		n += int64(len(t.Quant.Scale))*4 + int64(len(t.Quant.ZeroPoint))*4
	}
	return n, true
}

func cloneQuantSpec(q *QuantSpec) *QuantSpec {
	if q == nil {
		return nil
	}
	out := *q
	if q.Scale != nil {
		out.Scale = append([]float32(nil), q.Scale...)
	}
	if q.ZeroPoint != nil {
		out.ZeroPoint = append([]int32(nil), q.ZeroPoint...)
	}
	return &out
}

func (c *cpuBackend) Host(t Tensor) ([]float32, bool) {
	return hostF32(t)
}

// Read returns the host f32 slice backing t (no fence needed on the synchronous reference), or nil if t holds no host buffer.
func (c *cpuBackend) Read(t Tensor) []float32 {
	if hb, ok := t.buf.(*hostBuf); ok {
		return hb.f32
	}
	return nil
}

// f32 / i8 are the backend-private accessors: a device backend's equivalents fence and
// DMA; the reference's are zero-copy host views (so the proven path gains no copies).
func (c *cpuBackend) f32(t Tensor) []float32 { return t.buf.(*hostBuf).f32 }
func (c *cpuBackend) i8(t Tensor) []int8     { return t.buf.(*hostBuf).i8 }

func (c *cpuBackend) result(shape []int, data []float32) Tensor {
	return makeTensor(c, F32, RowMajor, shape, nil, &hostBuf{f32: data})
}

// q4kRows views a Q4_K weight tensor's codes as raw bytes and returns the per-output-row
// byte stride — the shared preamble of the MatMul/BatchedMatMul Q4_K row-dot loops.
func (c *cpuBackend) q4kRows(w Tensor, in int) (raw []byte, rowBytes int) {
	return i8View(c.i8(w)), (in / q4kSuper) * q4kSuperBlock
}

func (c *cpuBackend) traceMatMul(w, x Tensor, started time.Time) {
	computetrace.Record(computetrace.Event{Operation: "matmul", Phase: "kernel", Backend: c.Name(), Device: "host", Kernel: w.Dtype.String() + "_matmul", StartedAt: started.UTC(), DurationNS: time.Since(started).Nanoseconds(), TimerDomain: "host_monotonic", Bytes: int64((w.Numel() + x.Numel()) * w.Dtype.Bytes()), Shapes: [][]int{w.Shape, x.Shape}, ProvenanceDigest: computetrace.Digest(c.Name(), w.Dtype.String(), "matmul")})
}

// ---- matmul family (dtype-dispatched on the WEIGHT — the f32/Q8 twin collapse) -----

// RequireStrixDecodeGEMV is the decode-path fail-closed guard for the roofline target. The
// CPU reference is the scalar floor the roofline campaign must NOT silently degrade to: when an
// operator has opted into the gfx1151 Wave32 decode GEMV (FAK_STRIX_WAVE32_GEMV_DECODE), this
// refuses on the scalar CPU path rather than pretending it achieved the 218.44 GB/s floor.
// When the roofline path is not requested it is a no-op, so the reference semantics are
// unchanged (P3 preserved).
func (c *cpuBackend) RequireStrixDecodeGEMV() error {
	if !strix.StrixDecodeGEMVDeviceRequested() {
		return nil
	}
	toggle, _ := strix.ResolveStrixDecodeGEMVDevice()
	return strix.RequireDecodeGEMVDevice(toggle)
}

// MatMul: y[o] = Σ_i W[o,i]·x[i]. F32 reproduces matRows/parMatRows (fdot reduction);
// Q8_0 reproduces qMatRows (quantize the activation, per-block int8 dot). One method,
// two dtypes — the duplication the audit ranked hardest, expressed as dispatch.
// SupportsDeviceWeightDtype reports the exact dtype set cpuBackend.MatMul supports,
// including F32, Q8_0, Q4_K, Q5_K, Q6_K, Q2_K, Q3_K, Q2_0, NVFP4, I3_GS, and the full
// GSQ-RCO IQ set (IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, IQ4_XS, IQ4_NL, IQ1_S, IQ1_M).
// Every other dtype falls to the switch's panic default, so it is reported false here.
//
// The CPU reference is a host backend (Caps().DeviceMemory is false), so the device seams
// never admit it; declaring its true MatMul dtype set keeps the predicate honest for any
// caller that probes it directly (including a recording wrapper that embeds this backend).
func (c *cpuBackend) SupportsDeviceWeightDtype(dt Dtype) bool {
	switch dt {
	case F32, Q8_0, Q4_K, Q5_K, Q6_K, Q2_K, Q3_K, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, IQ4_XS, IQ4_NL, IQ1_S, IQ1_M, Q2_0, NVFP4, I3_GS:
		return true
	default:
		return isRawIQ(dt)
	}
}

func (c *cpuBackend) MatMul(w, x Tensor) Tensor {
	nvfp4 := nvfp4Tensor(w)
	if !nvfp4 {
		requireRowMajor("cpu-ref MatMul", w, x)
	}
	if computetrace.Emitting() {
		defer c.traceMatMul(w, x, time.Now())
	}
	if nvfp4 {
		return c.nvfp4MatMul(w, x, 1, false)
	}
	out, in := w.Shape[0], w.Shape[1]
	xf := c.f32(x)
	// Output row and dequant panel share one alloc; no pool (race builds drop Puts).
	slab := make([]float32, out+q4kSuper)
	y, buf := slab[:out:out], slab[out:]
	switch w.Dtype {
	case F32:
		wf := c.f32(w)
		for o := 0; o < out; o++ {
			y[o] = mathx.FDot(wf[o*in:o*in+in], xf)
		}
	case Q8_0:
		blk := w.Quant.Block
		nblk := in / blk
		act := cpuRefQ8ActPool.Get().(*cpuRefQ8Act)
		defer cpuRefQ8ActPool.Put(act)
		qx := act.codes(in)
		dx := act.scales(nblk)
		quantizeVecQ8Into(xf, blk, qx, dx)
		wc, ws := c.i8(w), w.Quant.Scale
		// Group-column decode walk (llama.cpp AMX-inspired): the quantized group is the outer
		// unit and the output row the inner one, so each activation block + scale is read once
		// per group instead of once per output row. Per-output accumulation order is unchanged,
		// so the result is bit-identical to the row-innermost walk (pinned by
		// TestCpuRefGroupColumnWalk against an independent oracle).
		q8GroupColumnWalk(y, out, in, blk, wc, ws, qx, dx, amxDecodeGroupRows)
	case Q4_K:
		raw, rowBytes := c.q4kRows(w, in)
		for o := 0; o < out; o++ {
			y[o] = q4kRowDot(raw[o*rowBytes:(o+1)*rowBytes], xf, buf)
		}
	case Q5_K, Q6_K:
		raw := i8View(w.buf.(HostBuffer).I8())
		bs := 176
		if w.Dtype == Q6_K {
			bs = 210
		}
		rowBytes := (in / 256) * bs
		for o := 0; o < out; o++ {
			y[o] = rawKRowDot(w.Dtype, raw[o*rowBytes:(o+1)*rowBytes], xf, buf)
		}
	case Q2_K:
		raw := i8View(w.buf.(HostBuffer).I8())
		rowBytes := (in / q2kSuper) * q2kSuperBlock
		for o := 0; o < out; o++ {
			y[o] = q2kRowDot(raw[o*rowBytes:(o+1)*rowBytes], xf, buf)
		}
	case Q3_K:
		raw := i8View(w.buf.(HostBuffer).I8())
		rowBytes := (in / q3kSuper) * q3kSuperBlock
		for o := 0; o < out; o++ {
			y[o] = q3kRowDot(raw[o*rowBytes:(o+1)*rowBytes], xf, buf)
		}
	case I3_GS:
		raw := i8View(w.buf.(HostBuffer).I8())
		rowBytes := (in / i3gsGroup) * i3gsGroupBytes
		ws := w.Quant.Scale
		nGroups := in / i3gsGroup
		for o := 0; o < out; o++ {
			y[o] = i3gsRowDot(raw[o*rowBytes:(o+1)*rowBytes], ws[o*nGroups:o*nGroups+nGroups], xf)
		}
	case IQ2_XXS:
		raw := i8View(w.buf.(HostBuffer).I8())
		rowBytes := (in / iq2xxsSuper) * iq2xxsSuperBlock
		for o := 0; o < out; o++ {
			y[o] = iq2xxsRowDot(raw[o*rowBytes:(o+1)*rowBytes], xf, buf)
		}
	case IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, IQ4_XS, IQ4_NL, IQ1_S, IQ1_M:
		f := rawIQFormats[w.Dtype]
		raw := i8View(w.buf.(HostBuffer).I8())
		rowBytes := (in / rawIQSuper) * f.blockBytes
		for o := 0; o < out; o++ {
			y[o] = rawIQRowDot(f, raw[o*rowBytes:(o+1)*rowBytes], xf, buf)
		}
	case Q2_0:
		blk := w.Quant.Block
		raw := i8View(c.i8(w))
		rowBytes := in / 4 // 2-bit codes, 4 per byte
		ws := w.Quant.Scale
		nblk := in / blk
		for o := 0; o < out; o++ {
			y[o] = q2RowDot(raw[o*rowBytes:(o+1)*rowBytes], ws[o*nblk:o*nblk+nblk], xf, blk)
		}
	default:
		f, ok := rawIQFormats[w.Dtype]
		if !ok {
			panic("compute: cpu-ref MatMul unsupported weight dtype " + w.Dtype.String())
		}
		raw := i8View(w.buf.(HostBuffer).I8())
		rowBytes := (in / rawIQSuper) * f.blockBytes
		for o := 0; o < out; o++ {
			y[o] = rawIQRowDot(f, raw[o*rowBytes:(o+1)*rowBytes], xf, buf)
		}
	}
	return c.result([]int{out}, y)
}

// BatchedMatMul: Y[t,o] = Σ_i W[o,i]·X[t,i] — the prefill GEMM. F32 reproduces
// matMulBatch; Q8_0 reproduces qGemm8scalar (qgemm8cell deferred-reduction, lanes=16).
func (c *cpuBackend) BatchedMatMul(w, X Tensor, P int) Tensor {
	if nvfp4Tensor(w) {
		return c.nvfp4MatMul(w, X, P, true)
	}
	requireRowMajor("cpu-ref BatchedMatMul", w, X)
	out, in := w.Shape[0], w.Shape[1]
	Xf := c.f32(X)
	slab := make([]float32, P*out+q4kSuper)
	Y, buf := slab[:P*out:P*out], slab[P*out:]
	switch w.Dtype {
	case F32:
		wf := c.f32(w)
		for o := 0; o < out; o++ {
			r := wf[o*in : o*in+in]
			for t := 0; t < P; t++ {
				Y[t*out+o] = mathx.FDot(r, Xf[t*in:t*in+in])
			}
		}
	case Q8_0:
		blk := w.Quant.Block
		nblk := in / blk
		wc, ws := c.i8(w), w.Quant.Scale
		act := cpuRefQ8ActPool.Get().(*cpuRefQ8Act)
		defer cpuRefQ8ActPool.Put(act)
		qx := act.codes(P * in)
		dx := act.scales(P * nblk)
		for t := 0; t < P; t++ {
			quantizeVecQ8Into(Xf[t*in:t*in+in], blk, qx[t*in:(t+1)*in], dx[t*nblk:(t+1)*nblk])
		}
		for o := 0; o < out; o++ {
			for t := 0; t < P; t++ {
				Y[t*out+o] = qgemm8cell(wc[o*in:o*in+in], ws[o*nblk:o*nblk+nblk], qx[t*in:t*in+in], dx[t*nblk:t*nblk+nblk], nblk, blk)
			}
		}
	case Q4_K:
		// Per-(o,t) GEMV — bit-identical to MatMul's Q4_K row dot for each row t, which is the
		// q4kGemm correctness contract (Y[t,o] == q4kMatRows(X_t)[o]).
		raw, rowBytes := c.q4kRows(w, in)
		for o := 0; o < out; o++ {
			row := raw[o*rowBytes : (o+1)*rowBytes]
			for t := 0; t < P; t++ {
				Y[t*out+o] = q4kRowDot(row, Xf[t*in:t*in+in], buf)
			}
		}
	case Q5_K, Q6_K:
		raw := i8View(w.buf.(HostBuffer).I8())
		bs := 176
		if w.Dtype == Q6_K {
			bs = 210
		}
		rowBytes := (in / 256) * bs
		for o := 0; o < out; o++ {
			row := raw[o*rowBytes : (o+1)*rowBytes]
			for t := 0; t < P; t++ {
				Y[t*out+o] = rawKRowDot(w.Dtype, row, Xf[t*in:t*in+in], buf)
			}
		}
	case Q2_K:
		raw := i8View(w.buf.(HostBuffer).I8())
		rowBytes := (in / q2kSuper) * q2kSuperBlock
		for o := 0; o < out; o++ {
			row := raw[o*rowBytes : (o+1)*rowBytes]
			for t := 0; t < P; t++ {
				Y[t*out+o] = q2kRowDot(row, Xf[t*in:t*in+in], buf)
			}
		}
	case Q3_K:
		raw := i8View(w.buf.(HostBuffer).I8())
		rowBytes := (in / q3kSuper) * q3kSuperBlock
		for o := 0; o < out; o++ {
			row := raw[o*rowBytes : (o+1)*rowBytes]
			for t := 0; t < P; t++ {
				Y[t*out+o] = q3kRowDot(row, Xf[t*in:t*in+in], buf)
			}
		}
	case I3_GS:
		raw := i8View(w.buf.(HostBuffer).I8())
		rowBytes := (in / i3gsGroup) * i3gsGroupBytes
		ws := w.Quant.Scale
		nGroups := in / i3gsGroup
		for o := 0; o < out; o++ {
			row := raw[o*rowBytes : (o+1)*rowBytes]
			sc := ws[o*nGroups : o*nGroups+nGroups]
			for t := 0; t < P; t++ {
				Y[t*out+o] = i3gsRowDot(row, sc, Xf[t*in:t*in+in])
			}
		}
	case IQ2_XXS:
		raw := i8View(w.buf.(HostBuffer).I8())
		rowBytes := (in / iq2xxsSuper) * iq2xxsSuperBlock
		for o := 0; o < out; o++ {
			row := raw[o*rowBytes : (o+1)*rowBytes]
			for t := 0; t < P; t++ {
				Y[t*out+o] = iq2xxsRowDot(row, Xf[t*in:t*in+in], buf)
			}
		}
	case IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, IQ4_XS, IQ4_NL, IQ1_S, IQ1_M:
		f := rawIQFormats[w.Dtype]
		raw := i8View(w.buf.(HostBuffer).I8())
		rowBytes := (in / rawIQSuper) * f.blockBytes
		for o := 0; o < out; o++ {
			row := raw[o*rowBytes : (o+1)*rowBytes]
			for t := 0; t < P; t++ {
				Y[t*out+o] = rawIQRowDot(f, row, Xf[t*in:t*in+in], buf)
			}
		}
	case Q2_0:
		// Per-(o,t) ternary GEMV — bit-identical to MatMul's Q2_0 row dot for each row t.
		blk := w.Quant.Block
		raw := i8View(c.i8(w))
		rowBytes := in / 4
		ws := w.Quant.Scale
		nblk := in / blk
		for o := 0; o < out; o++ {
			row := raw[o*rowBytes : (o+1)*rowBytes]
			sc := ws[o*nblk : o*nblk+nblk]
			for t := 0; t < P; t++ {
				Y[t*out+o] = q2RowDot(row, sc, Xf[t*in:t*in+in], blk)
			}
		}
	default:
		f, ok := rawIQFormats[w.Dtype]
		if !ok {
			panic("compute: cpu-ref BatchedMatMul unsupported weight dtype " + w.Dtype.String())
		}
		raw := i8View(w.buf.(HostBuffer).I8())
		rowBytes := (in / rawIQSuper) * f.blockBytes
		for o := 0; o < out; o++ {
			row := raw[o*rowBytes : (o+1)*rowBytes]
			for t := 0; t < P; t++ {
				Y[t*out+o] = rawIQRowDot(f, row, Xf[t*in:t*in+in], buf)
			}
		}
	}
	return makeTensor(c, F32, RowMajor, []int{P, out}, nil, &hostBuf{f32: Y})
}

// RMSNorm reproduces the model's serial in-order sum-of-squares (the one marked
// load-bearing for R2/R14 — NOT the fdot twin), then x·inv·weight across each
// weight-width row of x.
func (c *cpuBackend) RMSNorm(x, weight Tensor, eps float32) Tensor {
	xf, wf := c.f32(x), c.f32(weight)
	wLen := len(wf)
	if wLen == 0 || len(xf) == 0 || len(xf)%wLen != 0 {
		panic(fmt.Sprintf("compute: RMSNorm invalid geometry: input len %d not divisible by weight len %d", len(xf), wLen))
	}
	out := make([]float32, len(xf))
	nRows := len(xf) / wLen
	for r := 0; r < nRows; r++ {
		rowOffset := r * wLen
		var ss float32
		for i := 0; i < wLen; i++ {
			v := xf[rowOffset+i]
			ss += v * v
		}
		inv := float32(1.0 / math.Sqrt(float64(ss/float32(wLen)+eps)))
		for i := 0; i < wLen; i++ {
			out[rowOffset+i] = xf[rowOffset+i] * inv * wf[i]
		}
	}
	return c.result(append([]int(nil), x.Shape...), out)
}

// RoPE rotates each of nHeads head-vectors (length headDim) at absolute position pos,
// using HF's non-interleaved rotate_half — reproducing ropeRow + applyRopeRow. Returns a
// new tensor (functional/SSA value semantics, the shape a graph backend wants).
func (c *cpuBackend) RoPE(x Tensor, pos, nHeads, headDim int, theta float64) Tensor {
	xf := c.f32(x)
	out := append([]float32(nil), xf...)
	cos, sin := cpuRefRopeTables.row(theta, headDim, pos)
	for h := 0; h < nHeads; h++ {
		applyRope(out[h*headDim:(h+1)*headDim], cos, sin)
	}
	return c.result(append([]int(nil), x.Shape...), out)
}

// SwiGLU: silu(gate)·up, elementwise (reproduces the MLP activation).
func (c *cpuBackend) SwiGLU(gate, up Tensor) Tensor {
	g, u := c.f32(gate), c.f32(up)
	out := make([]float32, len(g))
	for i := range g {
		out[i] = silu(g[i]) * u[i]
	}
	return c.result(append([]int(nil), gate.Shape...), out)
}

// AddInPlace adds src into dst elementwise (the residual add: dst += src).
func (c *cpuBackend) AddInPlace(dst, src Tensor) {
	d, s := c.f32(dst), c.f32(src)
	for i := range d {
		d[i] += s[i]
	}
}

// AddBias adds the bias vector into dst elementwise (dst += bias).
func (c *cpuBackend) AddBias(dst, bias Tensor) {
	d, b := c.f32(dst), c.f32(bias)
	for i := range d {
		d[i] += b[i]
	}
}

// Attention is the fused causal GQA op: for each query head, score against the cached
// keys of its KV group (single-accumulator dot · scale — matching tokenHidden), softmax,
// then the in-order ΣwV. q is one position's [nH*hd]; returns [nH*hd]. It reads K/V
// through the KVStore view seam, so the reference path can exercise flat and paged host stores.
func (c *cpuBackend) Attention(q Tensor, kv KVStore, layer int, causal bool, grp int, scale float32) Tensor {
	kg, ok := kv.(KVGeometry)
	if !ok {
		panic("compute: cpu-ref Attention requires KVGeometry")
	}
	cfg := kg.KVConfig()
	hd, nKV := cfg.HeadDim, cfg.NumKVHeads
	nH := grp * nKV
	w := nKV * hd
	qf := c.f32(q)
	K := c.f32(kv.KeysView(layer))
	V := c.f32(kv.ValuesView(layer))
	nPos := len(K) / w
	out := make([]float32, nH*hd)
	// One scores buffer, reused across every query head: softmaxInPlace is applied in place and
	// every entry is overwritten before use, so reuse is bit-identical to a fresh buffer per head.
	scores := make([]float32, nPos)
	for h := 0; h < nH; h++ {
		kvh := h / grp
		qh := qf[h*hd : (h+1)*hd]
		for j := 0; j < nPos; j++ {
			kh := K[j*w+kvh*hd : j*w+(kvh+1)*hd]
			scores[j] = dot(qh, kh) * scale
		}
		softmaxInPlace(scores)
		o := out[h*hd : (h+1)*hd]
		for j := 0; j < nPos; j++ {
			vh := V[j*w+kvh*hd : j*w+(kvh+1)*hd]
			wj := scores[j]
			for d := 0; d < hd; d++ {
				o[d] += wj * vh[d]
			}
		}
	}
	return c.result([]int{nH * hd}, out)
}

// Argmax returns the index of the first maximal logit (the greedy-decode reduction, matching argmaxF32).
func (c *cpuBackend) Argmax(logits Tensor) int { return argmaxF32(c.f32(logits)) }

// ---- KV store (verbatim wrap of the model's flat row-major cache) ----------------

func (c *cpuBackend) NewKV(cfg KVConfig) KVStore {
	if cfg.Precision == KVPrecisionF16 || cfg.Precision == KVPrecisionBF16 {
		panic("compute: F16/BF16 KV storage is only realized by CUDA")
	}
	return &cpuKV{
		be:   c,
		cfg:  cfg,
		K:    make([][]float32, cfg.NumLayers),
		Kraw: make([][]float32, cfg.NumLayers),
		V:    make([][]float32, cfg.NumLayers),
	}
}

// cpuKV reproduces model.KVCache: flat row-major K/Kraw/V per layer, a shared pos[]. The
// numerics of AppendKV/Evict/Clone are byte-for-byte the model's, so the kvmmu witness
// (evict == never-saw, max|Δ|=0) is unaffected when the model adopts this.
type cpuKV struct {
	be   Backend
	cfg  KVConfig
	K    [][]float32
	Kraw [][]float32
	V    [][]float32
	pos  []int
}

func (k *cpuKV) stride() int { return k.cfg.NumKVHeads * k.cfg.HeadDim }

func (k *cpuKV) KVConfig() KVConfig { return k.cfg }

func (k *cpuKV) ResidentBytes() int64 {
	return kvResidentBytes(len(k.K), len(k.pos), func(layer int) (int, int, int) {
		return len(k.K[layer]), len(k.Kraw[layer]), len(k.V[layer])
	})
}

func (k *cpuKV) AppendKV(layer int, kRaw, kRoPE, v Tensor, pos int) {
	hb := k.be.(*cpuBackend)
	k.Kraw[layer] = append(k.Kraw[layer], hb.f32(kRaw)...)
	k.K[layer] = append(k.K[layer], hb.f32(kRoPE)...)
	k.V[layer] = append(k.V[layer], hb.f32(v)...)
	if layer == 0 { // pos is shared across layers; record once per position
		k.pos = append(k.pos, pos)
	}
}

// Len returns the number of cached positions in the KV store.
func (k *cpuKV) Len() int   { return len(k.pos) }
func (k *cpuKV) Pos() []int { return append([]int(nil), k.pos...) }

func (k *cpuKV) KeysView(layer int) Tensor { return k.layerView(k.K[layer]) }

// ValuesView returns the layer's cached values as a flat [pos, nKV*hd] host tensor view (zero-copy on the reference).
func (k *cpuKV) ValuesView(layer int) Tensor { return k.layerView(k.V[layer]) }

// layerView wraps a layer's flat row-major cache slice as a [pos, nKV*hd] host tensor
// view (zero-copy on the reference) — the shared body of KeysView/ValuesView.
func (k *cpuKV) layerView(data []float32) Tensor {
	w := k.stride()
	n := len(data) / w
	return makeTensor(k.be, F32, RowMajor, []int{n, w}, nil, &hostBuf{f32: data})
}

// Evict reproduces model.KVCache.Evict exactly: compact survivors out of every layer,
// then re-derive the post-RoPE K of any survivor whose absolute position changed from
// its pre-RoPE Kraw in a single rotation at the new index (bit-exact to never-saw).
func (k *cpuKV) Evict(from, n int) int {
	if from < 0 || n <= 0 || from >= len(k.pos) {
		return 0
	}
	end := len(k.pos)
	if n < len(k.pos)-from {
		end = from + n
	}
	w := k.stride()
	hd, nKV := k.cfg.HeadDim, k.cfg.NumKVHeads
	for l := 0; l < k.cfg.NumLayers; l++ {
		k.K[l] = append(k.K[l][:from*w], k.K[l][end*w:]...)
		k.Kraw[l] = append(k.Kraw[l][:from*w], k.Kraw[l][end*w:]...)
		k.V[l] = append(k.V[l][:from*w], k.V[l][end*w:]...)
	}
	k.pos = append(k.pos[:from], k.pos[end:]...)
	for i := range k.pos {
		if k.pos[i] != i {
			cos, sin := cpuRefRopeTables.row(k.cfg.RopeTheta, hd, i)
			for l := 0; l < k.cfg.NumLayers; l++ {
				for h := 0; h < nKV; h++ {
					dst := k.K[l][i*w+h*hd : i*w+(h+1)*hd]
					copy(dst, k.Kraw[l][i*w+h*hd:i*w+(h+1)*hd])
					applyRope(dst, cos, sin)
				}
			}
		}
		k.pos[i] = i
	}
	return end - from
}

// Clone deep-copies the KV store (every layer's K/Kraw/V and the shared pos) for prefix reuse.
func (k *cpuKV) Free() {}

func (k *cpuKV) Clone() KVStore {
	n := &cpuKV{be: k.be, cfg: k.cfg,
		K: make([][]float32, len(k.K)), Kraw: make([][]float32, len(k.Kraw)), V: make([][]float32, len(k.V)),
		pos: append([]int(nil), k.pos...)}
	for l := range k.K {
		n.K[l] = append([]float32(nil), k.K[l]...)
		n.Kraw[l] = append([]float32(nil), k.Kraw[l]...)
		n.V[l] = append([]float32(nil), k.V[l]...)
	}
	return n
}

// ---- reference kernels (reproduce model numerics byte-for-byte) ------------------

func fdot(r, x []float32) float32 { return mathx.FDot(r, x) }

// dot: single-accumulator in-order (attention scores use this in the model).
func dot(a, b []float32) float32 {
	var s float32
	for i := range a {
		s += a[i] * b[i]
	}
	return s
}

func softmaxInPlace(s []float32) {
	mx := s[0]
	for _, v := range s {
		if v > mx {
			mx = v
		}
	}
	var sum float32
	for i, v := range s {
		e := float32(math.Exp(float64(v - mx)))
		s[i] = e
		sum += e
	}
	for i := range s {
		s[i] /= sum
	}
}

func silu(z float32) float32 { return z / (1 + float32(math.Exp(float64(-z)))) }

func argmaxF32(v []float32) int {
	bi, bv := 0, v[0]
	for i, x := range v {
		if x > bv {
			bv, bi = x, i
		}
	}
	return bi
}

func absf(v float32) float32 {
	if v < 0 {
		return -v
	}
	return v
}

// ropeRow / applyRope reproduce the model's RoPE cos/sin table + non-interleaved rotation.
func ropeRow(theta float64, headDim, pos int) (cos, sin []float32) {
	half := headDim / 2
	cos = make([]float32, half)
	sin = make([]float32, half)
	for j := 0; j < half; j++ {
		inv := 1.0 / math.Pow(theta, float64(2*j)/float64(headDim))
		a := float64(pos) * inv
		cos[j] = float32(math.Cos(a))
		sin[j] = float32(math.Sin(a))
	}
	return
}

func applyRope(hv, cos, sin []float32) {
	half := len(cos)
	for j := 0; j < half; j++ {
		a, b := hv[j], hv[j+half]
		// Match the serial model's float32 product rounding. Explicit conversions
		// prevent optional FMA fusion from changing the rotated bits.
		hv[j] = float32(a*cos[j]) - float32(b*sin[j])
		hv[j+half] = float32(b*cos[j]) + float32(a*sin[j])
	}
}

// cpuRefRopeCache caches the cos/sin table per (theta, headDim) with a per-position row, so the
// Q and K rotations at the same position (and every decode step reusing a position) share one
// transcendental computation instead of recomputing it per call. It is keyed on the full
// (theta, headDim) pair, so a different geometry just starts a new row rather than returning a
// stale table. The values are bit-identical to ropeRow: the same loop, written into cached rows.
type cpuRefRopeCache struct {
	mu   sync.Mutex
	rows map[cpuRefRopeKey][][]float32 // [pos] -> {cos, sin}
}

type cpuRefRopeKey struct {
	theta float64
	dim   int
}

var cpuRefRopeTables = &cpuRefRopeCache{rows: map[cpuRefRopeKey][][]float32{}}

// row returns the cached (cos, sin) for a (theta, headDim, pos) triple. Callers MUST NOT mutate
// the returned slices; applyRope only reads them.
func (rc *cpuRefRopeCache) row(theta float64, headDim, pos int) (cos, sin []float32) {
	rc.mu.Lock()
	defer rc.mu.Unlock()
	key := cpuRefRopeKey{theta: theta, dim: headDim}
	tbl := rc.rows[key]
	if pos >= len(tbl) {
		grown := make([][]float32, pos+1)
		copy(grown, tbl)
		tbl = grown
		rc.rows[key] = tbl
	}
	if tbl[pos] == nil {
		c, s := ropeRow(theta, headDim, pos)
		tbl[pos] = append(c, s...)
	}
	full := tbl[pos]
	return full[:headDim/2], full[headDim/2:]
}

// q8round: truncate-then-exact-fractional round, half away from zero — byte-identical to
// model.q8round (and to math.Round over the int8 code range).
func q8round(x float32) int8 {
	t := int32(x)
	f := x - float32(t)
	if f >= 0.5 {
		t++
	} else if f <= -0.5 {
		t--
	}
	if t > 127 {
		return 127
	}
	if t < -127 {
		return -127
	}
	return int8(t)
}

// quantizeVecQ8 quantizes one activation vector to Q8_0 (per-block d=amax/127), matching
// model.quantizeVecQ8. It allocates fresh q/d; callers on the hot path quantize into a reused
// buffer with quantizeVecQ8Into instead.
func quantizeVecQ8(x []float32, block int) (q []int8, d []float32) {
	q = make([]int8, len(x))
	d = make([]float32, len(x)/block)
	quantizeVecQ8Into(x, block, q, d)
	return
}

// quantizeVecQ8Into is quantizeVecQ8 writing into caller-owned q and d (len(q)==len(x),
// len(d)==len(x)/block), so the hot path reuses one activation buffer. Every code slot is
// written on every call — a zero block is explicitly cleared — so reuse is bit-identical to a
// fresh allocation.
func quantizeVecQ8Into(x []float32, block int, q []int8, d []float32) {
	nblk := len(x) / block
	for b := 0; b < nblk; b++ {
		blk := x[b*block : b*block+block]
		var amax float32
		for _, v := range blk {
			if a := absf(v); a > amax {
				amax = a
			}
		}
		dd := amax / 127
		d[b] = dd
		if dd == 0 {
			for i := 0; i < block; i++ {
				q[b*block+i] = 0
			}
			continue
		}
		inv := 1.0 / dd
		for i := 0; i < block; i++ {
			q[b*block+i] = q8round(blk[i] * inv)
		}
	}
}

// cpuRefQ8Act holds the quantized-activation scratch (int8 codes + per-block scales) the Q8_0
// MatMul/BatchedMatMul share, so the activation is quantized into a reused buffer rather than
// fresh slices per call. Each pooled entry grows to the largest activation it has seen.
type cpuRefQ8Act struct {
	q []int8
	d []float32
}

var cpuRefQ8ActPool = sync.Pool{New: func() any { return new(cpuRefQ8Act) }}

func (a *cpuRefQ8Act) codes(n int) []int8 {
	if cap(a.q) < n {
		a.q = make([]int8, n)
	}
	return a.q[:n]
}

func (a *cpuRefQ8Act) scales(n int) []float32 {
	if cap(a.d) < n {
		a.d = make([]float32, n)
	}
	return a.d[:n]
}

// qdot8BlockPartial is the single-block contribution of a Q8_0 row dot: the exact 4-lane int32
// code sum scaled by the two block scales, evaluated in the same left-to-right order
// qdot8scalar folds into its accumulator. Factoring it out lets the group-column decode walk
// share the per-block arithmetic without changing a single operation.
func qdot8BlockPartial(qw []int8, dw, dx float32, qx []int8, block int) float32 {
	var s0, s1, s2, s3 int32
	for i := 0; i < block; i += 4 {
		s0 += int32(qw[i]) * int32(qx[i])
		s1 += int32(qw[i+1]) * int32(qx[i+1])
		s2 += int32(qw[i+2]) * int32(qx[i+2])
		s3 += int32(qw[i+3]) * int32(qx[i+3])
	}
	return float32((s0+s1)+(s2+s3)) * dw * dx
}

// qdot8scalar: Q8_0 inner product, 4 int32 accumulators per block, fixed float combine —
// matching model.qdot8scalar (the decode kernel reference). Each block's partial is exactly
// qdot8BlockPartial, accumulated in block order.
func qdot8scalar(qw []int8, dw []float32, qx []int8, dx []float32, block int) float32 {
	nblk := len(qw) / block
	var acc float32
	for b := 0; b < nblk; b++ {
		acc += qdot8BlockPartial(qw[b*block:b*block+block], dw[b], dx[b], qx[b*block:b*block+block], block)
	}
	return acc
}

// amxDecodeGroupRows is the output-row group width of the Q8_0 decode group-column walk. The
// width is a locality knob only: every width yields bit-identical output because the walk never
// reorders any output's block-partial accumulation (see q8GroupColumnWalk).
const amxDecodeGroupRows = 8

// q8GroupColumnWalk computes dst[o] = Σ_b partial(o,b) with the group-column traversal adapted
// next, this fixes the quantized group (block column b) and walks the group of output rows, so
// the activation block and its scale are read once per group instead of once per output row —
// the tile-residency principle behind the reported +13% tg on AMX. Bit identity with the
// row-innermost walk is structural: every output still receives its block partials in block
// order b=0..nblk-1, the same floating-point sequence qdot8scalar folds into its accumulator,
// so any group width produces identical bits (TestCpuRefGroupColumnWalk pins it against an
// independent oracle). Quantization formats are untouched; no throughput claim — unmeasured.
func q8GroupColumnWalk(dst []float32, out, in, blk int, wc []int8, ws []float32, qx []int8, dx []float32, group int) {
	if out == 0 {
		return
	}
	nblk := in / blk
	if group <= 0 || group > out {
		group = out
	}
	for g := 0; g < out; g += group {
		end := g + group
		if end > out {
			end = out
		}
		for o := g; o < end; o++ {
			dst[o] = 0
		}
		for b := 0; b < nblk; b++ {
			base := b * blk
			xb := qx[base : base+blk]
			dxb := dx[b]
			for o := g; o < end; o++ {
				dst[o] += qdot8BlockPartial(wc[o*in+base:o*in+base+blk], ws[o*nblk+b], dxb, xb, blk)
			}
		}
	}
}

// qgemm8cell: the deferred-reduction Q8_0 dot the prefill tile kernel is pinned to
// (lanes=16), matching model.qgemm8cell — block partials kept in 16 float lanes, reduced
// once via the same pairwise tree.
func qgemm8cell(qw []int8, dw []float32, qx []int8, dx []float32, nblk, block int) float32 {
	const lanes = 16
	var acc [16]float32
	for b := 0; b < nblk; b++ {
		wb := qw[b*block : b*block+block]
		xb := qx[b*block : b*block+block]
		var p [16]int32
		for kk := 0; kk < lanes; kk++ {
			p[kk] = int32(wb[2*kk])*int32(xb[2*kk]) + int32(wb[2*kk+1])*int32(xb[2*kk+1])
		}
		s := dw[b] * dx[b]
		for kk := 0; kk < lanes; kk++ {
			acc[kk] += float32(p[kk]) * s
		}
	}
	for kk := 0; kk < 8; kk++ {
		acc[kk] += acc[kk+8]
	}
	for kk := 0; kk < 4; kk++ {
		acc[kk] += acc[kk+4]
	}
	acc[0] += acc[2]
	acc[1] += acc[3]
	return acc[0] + acc[1]
}

// PrepareMatMul freezes the Q8_0 matrix-vector compatibility envelope and workspace
// requirement. Other dtypes retain Backend.MatMul as their direct path.
func (c *cpuBackend) PrepareMatMul(w, x Tensor) (*MatMulPlan, error) {
	if err := checkRowMajor("cpu-ref PrepareMatMul", w, x); err != nil {
		return nil, err
	}
	started := time.Now()
	if w.Backend() != c || x.Backend() != c {
		return nil, errors.New("compute: prepare matmul requires tensors owned by cpu-ref; upload them first")
	}
	if w.Dtype != Q8_0 || x.Dtype != F32 {
		return nil, fmt.Errorf("compute: cpu-ref planned matmul supports q8_0 weight and f32 input, got %s/%s; use Backend.MatMul directly", w.Dtype, x.Dtype)
	}
	if len(w.Shape) != 2 || len(x.Shape) != 1 || w.Shape[1] != x.Shape[0] {
		return nil, fmt.Errorf("compute: prepare matmul needs weight [out,in] and input [in], got %v and %v", w.Shape, x.Shape)
	}
	if w.Quant == nil || w.Quant.Block <= 0 || w.Shape[1]%w.Quant.Block != 0 || w.Quant.Block%4 != 0 {
		return nil, errors.New("compute: prepare matmul requires a q8_0 quant block divisible by 4 and exactly dividing input width")
	}
	workspace := w.Shape[1] + 4*(w.Shape[1]/w.Quant.Block)
	return &MatMulPlan{revision: matMulPlanRevision, desc: MatMulPlanDescriptor{
		Operation: "matmul", Backend: c.Name(), Device: planDevice(c),
		WeightDtype: w.Dtype, InputDtype: x.Dtype,
		WeightShape: append([]int(nil), w.Shape...), InputShape: append([]int(nil), x.Shape...),
		WeightLayout: w.Layout, InputLayout: x.Layout, QuantBlock: w.Quant.Block,
		WorkspaceBytes: workspace, Preparation: time.Since(started),
	}}, nil
}
