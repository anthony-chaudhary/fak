package model

// quant_q4k.go — resident Q4_K (k-quant super-block) weight path: the load+decode+memory
// lever for QWEN36-NATIVE-PERF-PLAN-2026-06-19.md P1. See that plan's §diagnosis:
//
//   - The GGUF→Q8 path streams ~30 GB/token (Q8_0 ≈ 1.125 B/param) and at ~100 GB/s that
//     is a hard ~3 tok/s decode ceiling on the M3 Pro — Q8 physically cannot reach the
//     7.29 tok/s llama.cpp Metal bar.
//   - The Q4_0-from-q8w path (quant_q4.go) re-quants from q8w, so it STILL pays the
//     Q4→f32→Q8 load round-trip AND keeps q8w (~30 GB) resident next to q4w (~17 GB) —
//     measured: ~11 GB of swap on the 36 GB box. It also uses Q4_0, not the GGUF's Q4_K,
//     so it does not remove the Q8 quantization error that drifts the greedy continuation
//     by token 3.
//
// This path instead holds the RAW Q4_K blocks straight from the GGUF: no dequantF32, no
// re-quant, no q8w co-residency. Per the plan that (a) cuts load ~10× (the load profile is
// dominated by gguf_dequant Q4→f32 49% + quant_builder f32→Q8 25% + gguf_normalize 17%),
// (b) drops resident footprint to ~16 GB for 27B so it fits the 36 GB M3 with no swap, and
// (c) streams the exact q4_k_m bytes llama.cpp streams, so the greedy continuation matches
// the llama.cpp q4_k_m artifact (closing token-3 drift, #93) rather than a re-quant of it.
//
// Format (byte-for-byte ggufload.dequantQ4K, so the resident bytes ARE the GGUF bytes):
// one super-block per 256 weights = 144 B = d(f16,2) + min(f16,2) + scales(12) + q(128
// nibbles). 8 sub-blocks of 32 weights; the 8 (scale,min) pairs are packed 6-bit via
// GetScaleMinK4. Per-weight dequant: d*sc*(code) - min*m. Per resident weight:
// 144/256 = 0.5625 B — vs Q8_0's 1.125 and Q4_0's 0.625; fewer bytes than either.
//
// Correctness discipline. Quantization is lossy; this path carries its own gate
// (greedy-continuation agreement with the llama.cpp q4_k_m artifact + first-token id
// parity 248068), never the f32 bit-exact rungs. The inline dequant IS the f32 reference
// dequant factored per super-block, so q4kMatRows is correct-by-construction against the
// same f32 weights the loader would have produced — pinned by TestQ4KMatRowsMatchesF32.

import (
	"encoding/binary"
	"errors"
	"fmt"
	"io"
	"math"
	"os"
	"strconv"
	"strings"
	"sync"
	"unsafe"

	"github.com/anthony-chaudhary/fak/internal/compute"
)

// qkK is the Q4_K super-block size: 256 weights share one (d, min, scales, q) block. This
// matches ggufload.qkK. Every reduction dim a Q4_K dot runs over must be a multiple of 256
// — for Qwen3.6-27B that holds (hidden 5120, intermediate 17408, vocab 49152, and the
// linear/full-attn projection widths). quantizeQ4KFromRaw panics on a non-multiple rather
// than silently dropping a tail.
const qkK = 256

// LazyQ4KRange names one immutable Q4_K payload in a retained checkpoint reader.
type LazyQ4KRange struct {
	Reader       io.ReaderAt
	Offset       int64
	Bytes        int
	MappedSpan   []byte
	MappedOffset int
}

// mappedLazyRaw validates the (Bytes, span, offset) triple of a lazy range against the
// retained page mapping. The validation is format-agnostic, so both the Q4_K and the
// k-quant lazy stores route through it and the two cannot drift.
func mappedLazyRaw(lazy *LazyQ4KRange) (span []byte, offset int, ok bool) {
	if lazy == nil || lazy.Bytes <= 0 || len(lazy.MappedSpan) == 0 {
		return nil, 0, false
	}
	span, offset = lazy.MappedSpan, lazy.MappedOffset
	page := os.Getpagesize()
	if offset < 0 || offset%32 != 0 || page <= 0 || len(span)%page != 0 ||
		uintptr(unsafe.Pointer(&span[0]))%uintptr(page) != 0 ||
		offset > len(span) || lazy.Bytes > len(span)-offset {
		return nil, 0, false
	}
	return span, offset, true
}

// mappedRaw returns a checked tensor view inside the retained page mapping.
// The full span and offset are kept separate because Metal binds the buffer at
// the page-aligned base and applies the tensor offset at encoder dispatch.
func (q *q4kTensor) mappedRaw() (span []byte, offset int, ok bool) {
	if q == nil {
		return nil, 0, false
	}
	return mappedLazyRaw(q.lazy)
}

// q4kMaterializeWindowBytes bounds each non-mmap lazy ReadAt request. Reads fill
// the final page-aligned output directly, without a separate scratch window.
const q4kMaterializeWindowBytes = 64 << 20

func (q *q4kTensor) materializeRaw() ([]byte, error) {
	if len(q.raw) > 0 {
		return q.raw, nil
	}
	if span, offset, ok := q.mappedRaw(); ok {
		// Zero-copy: the validated mapping holds exactly the bytes the historical ReadAt would
		// have copied, so this allocates nothing at all.
		return span[offset : offset+q.lazy.Bytes], nil
	}
	if q.lazy == nil || q.lazy.Reader == nil || q.lazy.Bytes <= 0 {
		return nil, fmt.Errorf("model: Q4_K tensor has no resident or lazy payload")
	}
	// Read directly into Metal-compatible backing. Allocating an ordinary slice and then
	// page-aligning it would transiently hold a second copy of every streamed tensor during
	// first-token promotion — roughly another 10 GiB for Qwen3.8-27B. With no mapping the
	// page-aligned output is still allocated once and filled directly window-by-window,
	// without a scratch allocation or an additional payload copy.
	//
	// #13253 ledger note: unlike the non-Q4_K lazy k-quants (quant_kquant_lazy.go, which
	// MEMOIZE into kQuantTensor.raw), the Q4_K lazy host bytes here are TRANSIENT — the caller
	// hands them to the device and frees them (weightHALQ4K + the FAK_Q4K_FREE_CPU single-
	// residency release), so there is no retained dense bytes to charge. This leaf therefore
	// bounds only the memoizing k-quant path; Q4_K lazy host retention is covered by that
	// transient single-residency release, not by the dense-resident ledger.
	raw := makePageAlignedResidentBytes(q.lazy.Bytes)
	window := q4kMaterializeWindowBytes
	if window <= 0 || window > q.lazy.Bytes {
		window = q.lazy.Bytes
	}
	for done := 0; done < q.lazy.Bytes; {
		n := q.lazy.Bytes - done
		if n > window {
			n = window
		}
		if _, err := q.lazy.Reader.ReadAt(raw[done:done+n], q.lazy.Offset+int64(done)); err != nil {
			return nil, err
		}
		done += n
	}
	return raw, nil
}

// q4kBlockBytes is the resident byte cost of one 256-weight Q4_K super-block:
// 2 (d f16) + 2 (min f16) + 12 (scales) + 128 (256 nibbles) = 144.
const q4kBlockBytes = 2 + 2 + 12 + qkK/2

// q4kTensor is a resident Q4_K weight matrix [out, in], in == nblk*qkK. raw holds the GGUF
// super-block bytes verbatim (no f32), row-major: row o occupies raw[o*rowBytes:], where
// rowBytes = nblk*q4kBlockBytes, and super-block b within a row sits at +b*q4kBlockBytes.
// This is the exact byte stream the GGUF stores and llama.cpp reads, so the loader copies a
// tensor's payload in with no transform. The Metal path can wrap these bytes with a no-copy
// buffer when the resident slice is page-aligned; quantizeQ4KFromRaw preserves the payload while
// moving unaligned loader copies into aligned backing storage.
type q4kTensor struct {
	out, in, nblk int
	raw           []byte
	lazy          *LazyQ4KRange
	replicas      *compute.NUMAReplicaSet
	numaPool      *compute.NUMADecodePool
}

func (qt *q4kTensor) rawForNode(nodeID int) []byte {
	if qt != nil && qt.replicas != nil {
		if r := qt.replicas.For(nodeID); len(r) > 0 {
			return r
		}
	}
	if qt != nil {
		return qt.raw
	}
	return nil
}

// q4kRowBytes is the byte length of one resident row (nblk super-blocks).
func (qt *q4kTensor) q4kRowBytes() int { return qt.nblk * q4kBlockBytes }

// requireRawCPU is the #1067 legibility guardrail for the CPU Q4_K matmul entry points. Under
// single residency (FAK_Q4K_FREE_CPU=1) the resident host copy is dropped after a successful
// device upload — by MetalQ4KWeight on Apple Silicon and by weightHALQ4K on a unified-memory
// Vulkan APU. Decode then takes the device GEMV, but the BATCHED PREFILL GEMM (prefill_q4k.go's
// proj → q4kGemm, and the q4kGemmDispatch CPU fallback) may NOT be device-routed — so a
// multi-thousand-token prompt reaches the CPU q4kGemmRange* and reads the freed nil raw, which
// previously died with a cryptic "slice bounds out of range [N:0]" deep in a parFor worker.
// This turns that into a legible failure that names the misconfig and its two remedies: keep the
// CPU copy (unset FAK_Q4K_FREE_CPU) or route the prefill GEMM through the device. out>0
// distinguishes a real-but-freed weight from a degenerate empty tensor (which holds no rows to
// read either way).
func (qt *q4kTensor) requireRawCPU(op string) {
	if len(qt.raw) == 0 && qt.out > 0 {
		panic(fmt.Sprintf("model: Q4_K %s on a freed CPU weight (out=%d in=%d): the resident raw "+
			"Q4_K bytes were dropped after a device upload (FAK_Q4K_FREE_CPU=1|device, single residency: "+
			"Metal on Apple Silicon, Vulkan on a unified-memory APU, or a discrete device) but a CPU Q4_K matmul ran — "+
			"prefill is not device-routed for this weight. Unset FAK_Q4K_FREE_CPU to keep the CPU "+
			"copy, or route the prefill GEMM through the device (#1067).", op, qt.out, qt.in))
	}
}

// q4kDequantSuperBlock writes the 256 weights of one 144-byte Q4_K super-block into dst
// (len >= 256). It is ggufload.dequantQ4K factored to one super-block, so the resident
// dequant is arithmetically identical to the loader's f32 reference path.
var q4kDequantSuperBlockArch func(dst []float32, blk []byte) bool

func q4kDequantSuperBlock(dst []float32, blk []byte) {
	if q4kDequantSuperBlockArch != nil && q4kDequantSuperBlockArch(dst, blk) {
		return
	}
	q4kDequantSuperBlockScalar(dst, blk)
}

// q4kDequantSuperBlockScalar retains the original byte-for-byte arithmetic and
// malformed-input behavior when an architecture declines before writing.
func q4kDequantSuperBlockScalar(dst []float32, blk []byte) {
	d := math.Float32frombits(F16BitsToF32Bits(binary.LittleEndian.Uint16(blk[0:])))
	min := math.Float32frombits(F16BitsToF32Bits(binary.LittleEndian.Uint16(blk[2:])))
	scales := blk[4 : 4+12]
	q := blk[4+12 : q4kBlockBytes]
	qi := 0
	is := 0
	for j := 0; j < qkK; j += 64 {
		sc, m := GetScaleMinK4(is, scales)
		d1, m1 := d*float32(sc), min*float32(m)
		sc, m = GetScaleMinK4(is+1, scales)
		d2, m2 := d*float32(sc), min*float32(m)
		for l := 0; l < 32; l++ {
			dst[j+l] = d1*float32(q[qi+l]&0x0f) - m1
		}
		for l := 0; l < 32; l++ {
			dst[j+32+l] = d2*float32(q[qi+l]>>4) - m2
		}
		qi += 32
		is += 2
	}
}

// q4kMatRows is the resident-Q4_K decode GEMV: y[o] = dot(weight row o, x). Row-parallel
// exactly like parMatRows/qMatRows/q4MatRows — decode is memory-bound, so spreading rows
// across cores taps aggregate bandwidth; with raw Q4_K each core streams 0.5625 B/weight
// (fewer than Q8_0's 1.125 or Q4_0's 0.625). Each super-block's 256 weights dequant into a
// tiny L1-resident scratch before the dot, so the bandwidth-dominant stream is the 128 code
// bytes + 16 scale bytes per 256 weights.
func q4kMatRows(qt *q4kTensor, x []float32) []float32 {
	y := make([]float32, qt.out)
	q4kMatRowsInto(qt, x, y)
	return y
}

func q4kMatRowsInto(qt *q4kTensor, x, y []float32) {
	qt.requireRawCPU("decode GEMV")
	y = y[:qt.out]
	if qt.numaPool != nil && qt.numaPool.Schedule().Eligible {
		if q4kSDOTEnabled() {
			qv := quantizeVecQ8(x)
			_ = qt.numaPool.Dispatch(qt.out, func(nodeID, lo, hi int) {
				raw := qt.rawForNode(nodeID)
				q4kMatRowsRangeInt8Raw(raw, qt, qv, y, lo, hi)
			})
			return
		}
		_ = qt.numaPool.Dispatch(qt.out, func(nodeID, lo, hi int) {
			raw := qt.rawForNode(nodeID)
			if !q4kMatRowsRangeArchRaw(raw, qt, x, y, lo, hi) {
				q4kMatRowsRangeRaw(raw, qt, x, y, lo, hi)
			}
		})
		return
	}
	if q4kSDOTEnabled() {
		// int8 SDOT decode path (plan P2): the activation is quantized ONCE here (quantizeVecQ8)
		// and reused across every output row — this is a GEMV (one x, many weight rows) — so the
		// per-row work is the compact int8 reduction, not a 256-wide f32 dequant+dot. Q4_K's
		// 32-wide sub-blocks align 1:1 with q8Vec's blocks, so no padding/re-quant. The f32 path
		// below is untouched and stays byte-identical (TestQ4KMatRowsMatchesF32).
		qv := quantizeVecQ8(x)
		// Cap decode workers below GOMAXPROCS on many-core NUMA hosts (witnessed: uncapped
		// 256-worker Q4_K decode collapses; ~workers/4 is 2.35x faster). See Q4KDecodeWorkers.
		parForRangeWorkers(qt.out, qt.out*qt.in, q4kDecodeWorkers(), func(lo, hi int) { q4kMatRowsRangeInt8(qt, qv, y, lo, hi) })
		return
	}
	parForRangeWorkers(qt.out, qt.out*qt.in, q4kDecodeWorkers(), func(lo, hi int) {
		// AVX2 f32 kernel (bit-identical to the scalar reference) on an AVX2+ box; scalar otherwise.
		if !q4kMatRowsRangeArch(qt, x, y, lo, hi) {
			q4kMatRowsRange(qt, x, y, lo, hi)
		}
	})
}

// q4kMatRowsRange computes y[lo:hi] by dequanting each super-block inline and dotting it
// against the matching 256-wide slice of x. Four independent float32 accumulators per
// super-block, combined in fixed order, then summed across super-blocks in row order — so
// the result is deterministic and a future NEON SDOT kernel (P2) can be held to it.
func q4kMatRowsRange(qt *q4kTensor, x, y []float32, lo, hi int) {
	q4kMatRowsRangeRaw(qt.raw, qt, x, y, lo, hi)
}

func q4kMatRowsRangeRaw(raw []byte, qt *q4kTensor, x, y []float32, lo, hi int) {
	if len(raw) == 0 {
		raw = qt.raw
	}
	buf := make([]float32, qkK) // 256 f32, reused per super-block; L1/L2-resident
	rowBytes := qt.q4kRowBytes()
	for o := lo; o < hi; o++ {
		row := raw[o*rowBytes:]
		var acc float32
		for b := 0; b < qt.nblk; b++ {
			q4kDequantSuperBlock(buf, row[b*q4kBlockBytes:(b+1)*q4kBlockBytes])
			xs := x[b*qkK:]
			var s0, s1, s2, s3 float32
			for i := 0; i < qkK; i += 4 {
				s0 += buf[i] * xs[i]
				s1 += buf[i+1] * xs[i+1]
				s2 += buf[i+2] * xs[i+2]
				s3 += buf[i+3] * xs[i+3]
			}
			acc += (s0 + s1) + (s2 + s3)
		}
		y[o] = acc
	}
}

// q4kGemm is the resident-Q4_K PREFILL GEMM: Y[t*out+o] = dot(weight row o, activation
// row t) for all t in [0,P), o in [0,out). It is the batched twin of q4kMatRows — the
// structural prefill win (each weight super-block is dequantized ONCE and reused across
// all P activation rows, instead of re-streaming+re-dequanting the whole weight matrix P
// times as the per-token GEMV does). Prefill is compute-bound, so amortizing the dequant
// + weight-bandwidth across the P free axis is what closes the gap to llama.cpp-Metal
// prefill on the q4_k_m artifact (QWEN36-NATIVE-PERF-PLAN P3).
//
// Correctness contract. For every (o,t), Y[t*out+o] is BIT-IDENTICAL to
// q4kMatRows(qt, X[t*in:(t+1)*in])[o]: the per-super-block dequant is the same
// q4kDequantSuperBlock, the four-accumulator dot is the same fixed-order reduction, and
// the across-super-block accumulation runs in the same row order (b=0..nblk-1). The ONLY
// change is that each super-block's 256 f32 dequant scratch is reused across P token rows
// before eviction — pure compute amortization, no arithmetic difference. Pinned by
// TestQ4KGemmMatchesMatRows. Output is row-major [P, out] (matching matMulBatch/qGemm8).
func q4kGemm(qt *q4kTensor, X []float32, P int) []float32 {
	Y := make([]float32, P*qt.out)
	q4kGemmInto(qt, X, P, Y)
	return Y
}

// q4kGemmInto is q4kGemm writing into a caller-provided Y (len >= P*out), the buffer-reuse
// form matching qGemm8Into / matMulBatch's caller-alloc convention.
func q4kGemmInto(qt *q4kTensor, X []float32, P int, Y []float32) {
	qt.requireRawCPU("prefill GEMM")
	out := qt.out
	Y = Y[:P*out]
	if q4kSDOTEnabled() {
		if q4kExtractOnceGemmEnabled() {
			// Extract-once int8 Q4_K GEMM (#60): lower the Q4_K nibbles into a temporary
			// Q8-shaped weight tensor once per GEMM, run the register-blocked qGemm8 kernel for
			// the d*scale*nibble term, then subtract the affine min term from precomputed
			// activation block sums. The previous int8 GEMM called q4kReduceRow once per
			// (output row, token), re-reading and unpacking the same Q4_K row P times; this path
			// pays that extract cost once and lets qGemm8 reuse the int8 row across token tiles.
			// Numerics follow qGemm8's deferred-reduction order rather than q4kCombineRow's
			// per-token GEMV order, so this path is covered by the Q4_K int8 tolerance/oracle
			// gates, not bit-identity with q4kMatRowsRangeInt8. The f32 path stays selectable
			// with FAK_QKERNEL=scalar.
			qp := quantizeBatchPanel(X, P, qt.in)
			q4kGemmExtractOnceInt8Into(qt, qp, Y)
			return
		}
		qvs := make([]q8Vec, P)
		for t := 0; t < P; t++ {
			qvs[t] = quantizeVecQ8(X[t*qt.in : (t+1)*qt.in])
		}
		parForRange(out, out*qt.in*P, func(lo, hi int) { q4kGemmRangeInt8(qt, qvs, P, Y, lo, hi) })
		return
	}
	parForRange(out, out*qt.in*P, func(lo, hi int) { q4kGemmRange(qt, X, P, Y, lo, hi) })
}

type q4kExtractedGemm struct {
	qt       *q8Tensor
	minScale []float32
}

// q4kGemmExtractOnceInt8Into is the active int8 Q4_K prefill GEMM. On arm64 the hot path
// streams small extracted row tiles through the Q8 GEMM micro-kernel to avoid materializing a
// full Q8-sized copy of the weight. The portable fallback below represents the positive nibble
// term as a temporary Q8-shaped tensor:
//
//	first[t,o] = sum_s (d_o,s*scale_o,s) * dx_t,s * sum_i nibble_o,s,i*qx_t,s,i
//
// and computes it with qGemm8. Q4_K's affine min term cannot be represented as a Q8 dot, so it is
// applied afterwards from block sums of the already-quantized activation panel:
//
//	min[t,o] = sum_s (min_o,s*m_o,s) * dx_t,s * sum_i qx_t,s,i
func q4kGemmExtractOnceInt8Into(qt *q4kTensor, qp *q8Panel, Y []float32) {
	if q4kGemmExtractOnceInt8IntoArch(qt, qp, Y) {
		return
	}
	ex := q4kExtractGemmWeights(qt)
	qGemm8Into(ex.qt, qp, Y)
	sums := q8PanelBlockSums(qp)
	q4kSubtractGemmMinTerm(ex.minScale, sums, qp.d, qp.P, qt.out, ex.qt.nblk, Y)
}

func q4kExtractGemmWeights(qt *q4kTensor) q4kExtractedGemm {
	nblk := qt.nblk * 8
	out, in := qt.out, qt.in
	q8 := newQ8Tensor(out, in, nblk)
	minScale := make([]float32, out*nblk)
	rowBytes := qt.q4kRowBytes()
	body := func(lo, hi int) {
		for o := lo; o < hi; o++ {
			q4kExtractGemmRow(
				qt.raw[o*rowBytes:(o+1)*rowBytes],
				q8.q[o*in:(o+1)*in],
				q8.d[o*nblk:(o+1)*nblk],
				minScale[o*nblk:(o+1)*nblk],
				qt.nblk,
			)
		}
	}
	if out*in < parThreshold {
		body(0, out)
	} else {
		parFor(out, currentWorkerCount(), body)
	}
	return q4kExtractedGemm{qt: q8, minScale: minScale}
}

func q4kExtractGemmRow(row []byte, qdst []int8, ddst, mdst []float32, nblk int) {
	for b := 0; b < nblk; b++ {
		blk := row[b*q4kBlockBytes : (b+1)*q4kBlockBytes]
		d := math.Float32frombits(F16BitsToF32Bits(binary.LittleEndian.Uint16(blk[0:])))
		min := math.Float32frombits(F16BitsToF32Bits(binary.LittleEndian.Uint16(blk[2:])))
		scales := blk[4 : 4+12]
		q := blk[4+12 : q4kBlockBytes]
		qBase := b * qkK
		scaleBase := b * 8
		qi := 0
		for k := 0; k < 4; k++ {
			loBlock := 2 * k
			sc, m := GetScaleMinK4(loBlock, scales)
			ddst[scaleBase+loBlock] = d * float32(sc)
			mdst[scaleBase+loBlock] = min * float32(m)
			for l := 0; l < qBlk; l++ {
				qdst[qBase+loBlock*qBlk+l] = int8(q[qi+l] & 0x0f)
			}

			hiBlock := loBlock + 1
			sc, m = GetScaleMinK4(hiBlock, scales)
			ddst[scaleBase+hiBlock] = d * float32(sc)
			mdst[scaleBase+hiBlock] = min * float32(m)
			for l := 0; l < qBlk; l++ {
				qdst[qBase+hiBlock*qBlk+l] = int8(q[qi+l] >> 4)
			}
			qi += qBlk
		}
	}
}

func q8PanelBlockSums(qp *q8Panel) []int32 {
	sums := make([]int32, qp.P*qp.nblk)
	body := func(lo, hi int) {
		for t := lo; t < hi; t++ {
			qrow := qp.q[t*qp.in : (t+1)*qp.in]
			srow := sums[t*qp.nblk : (t+1)*qp.nblk]
			for b := 0; b < qp.nblk; b++ {
				qb := qrow[b*qBlk : b*qBlk+qBlk]
				var s int32
				for i := 0; i < qBlk; i++ {
					s += int32(qb[i])
				}
				srow[b] = s
			}
		}
	}
	if qp.P*qp.in < parThreshold {
		body(0, qp.P)
	} else {
		parFor(qp.P, currentWorkerCount(), body)
	}
	return sums
}

func q4kSubtractGemmMinTerm(minScale []float32, sums []int32, dx []float32, P, out, nblk int, Y []float32) {
	body := func(lo, hi int) {
		for o := lo; o < hi; o++ {
			ms := minScale[o*nblk : (o+1)*nblk]
			for t := 0; t < P; t++ {
				Y[t*out+o] -= q4kGemmMinTerm(ms, sums[t*nblk:(t+1)*nblk], dx[t*nblk:(t+1)*nblk], nblk)
			}
		}
	}
	if out*P*nblk < parThreshold {
		body(0, out)
	} else {
		parFor(out, currentWorkerCount(), body)
	}
}

func q4kGemmMinTerm(minScale []float32, sums []int32, dx []float32, nblk int) float32 {
	var sub float32
	for b := 0; b < nblk; b++ {
		sub += float32(sums[b]) * minScale[b] * dx[b]
	}
	return sub
}

// q4kGemmRangeInt8 is the legacy int8 SDOT batched-GEMM row loop. It is kept as a focused
// reference/benchmark for the pre-#60 path: for each output row it runs q4kReduceRow against
// every activation row, so it re-reads and unpacks the same Q4_K row P times.
func q4kGemmRangeInt8(qt *q4kTensor, qvs []q8Vec, P int, Y []float32, lo, hi int) {
	nblk := qt.nblk
	out := qt.out
	IS := make([]int32, nblk*8)
	SS := make([]int32, nblk*8)
	rowBytes := qt.q4kRowBytes()
	for o := lo; o < hi; o++ {
		row := qt.raw[o*rowBytes:]
		for t := 0; t < P; t++ {
			q4kReduceRow(row, nblk, qvs[t].q, IS, SS)
			Y[t*out+o] = q4kCombineRow(row, nblk, qvs[t].d, IS, SS)
		}
	}
}

// q4kGemmF32RangeArch is installed once by a qualified architecture. A nil or
// declined hook retains the scalar reference below, including its shape behavior.
var q4kGemmF32RangeArch func(qt *q4kTensor, X []float32, P int, Y []float32, lo, hi int) bool

// q4kGemmRange computes Y[t*out+o] for o in [lo,hi), all t in [0,P). One dequant scratch
// buffer per worker-row (L1/L2-resident); each super-block is dequantized once per output
// row and dotted against all P activation rows. The per-(o,t) reduction matches
// q4kMatRowsRange exactly (same dequant, same 4-accumulator dot, same super-block order).
func q4kGemmRange(qt *q4kTensor, X []float32, P int, Y []float32, lo, hi int) {
	if q4kGemmF32RangeArch != nil && q4kGemmF32RangeArch(qt, X, P, Y, lo, hi) {
		return
	}
	buf := make([]float32, qkK) // 256 f32, reused per (o,b); L1/L2-resident
	rowBytes := qt.q4kRowBytes()
	acc := make([]float32, P) // per-token accumulator, reused per output row
	for o := lo; o < hi; o++ {
		row := qt.raw[o*rowBytes:]
		for t := 0; t < P; t++ {
			acc[t] = 0
		}
		for b := 0; b < qt.nblk; b++ {
			q4kDequantSuperBlock(buf, row[b*q4kBlockBytes:(b+1)*q4kBlockBytes])
			for t := 0; t < P; t++ {
				xs := X[t*qt.in+b*qkK:]
				var s0, s1, s2, s3 float32
				for i := 0; i < qkK; i += 4 {
					s0 += buf[i] * xs[i]
					s1 += buf[i+1] * xs[i+1]
					s2 += buf[i+2] * xs[i+2]
					s3 += buf[i+3] * xs[i+3]
				}
				acc[t] += (s0 + s1) + (s2 + s3)
			}
		}
		for t := 0; t < P; t++ {
			Y[t*qt.out+o] = acc[t]
		}
	}
}

// q4kKernel runs the single-position block in resident Q4_K: prep is the identity (the GEMV
// dequantizes weight super-blocks on the fly and consumes the f32 activation directly, so
// the same prepared activation is reused across q/k/v and gate/up exactly as f32Kernel
// does); mul applies the named resident Q4_K weight. Like q4Kernel this avoids the
// activation quantization of the Q8 path — raw Q4_K weights + f32 activation is the
// llama.cpp q4_k_m decode regime.
type q4kKernel struct{ m *Model }

func (k q4kKernel) prep(x []float32) any { return x }

func (k q4kKernel) mul(name string, x any, out, in int) []float32 {
	return q4kMatRows(k.m.q4k(name), x.([]float32))
}

// sessionQ4KKernel is the allocation-light twin mirroring sessionQ4Kernel/sessionQ8Kernel:
// the Q4_K GEMV takes f32 activations directly, so prep is the identity and there is no
// per-call quant scratch to reuse; it exists only to match the blockStep dispatch shape.
type sessionQ4KKernel struct{ s *Session }

func (k sessionQ4KKernel) prep(x []float32) any { return x }

func (k sessionQ4KKernel) mul(name string, x any, out, in int) []float32 {
	if !k.s.MetalQ4K {
		k.s.admitHostStage(HostStageHostMatmul)
	}
	xf := k.s.M.prismProjectInput(name, x.([]float32))
	if qt := k.s.M.q4kw[name]; qt != nil {
		// Resident raw Q4_K matmul weight (the q4_k_m majority): inline-dequant GEMV on CPU,
		// or the Metal q4_k GEMV under MetalQ4K (q4kMatRowsDispatch).
		return k.s.q4kMatRowsDispatch(name, qt, xf)
	}
	if qt := k.s.M.kqw[name]; qt != nil {
		// Resident Q5_K/Q6_K matmul weight (e.g. the q4_k_m expert down_proj, which loads Q6_K
		// into kqw, not q4kw). Use the resident k-quant GEMV — its int8 reducer quantizes the
		// activation once and is byte-identical to the f32 dequant-then-dot (kQuantMatRows;
		// TestKQuantMatRowsMatchesF32). Without this the weight would miss q4kw and fall to the
		// Q8 dequant-and-requantize path below, the slowest available route for these experts.
		y := make([]float32, qt.out)
		k.s.kQuantMatRowsIntoDispatch(name, qt, xf, y)
		return y
	}
	if qt := k.s.M.q2w[name]; qt != nil {
		requireResidentShape("resident Q2_0", name, qt.out, qt.in, out, in)
		return q2MatRows(qt, xf)
	}
	// Quant matmul weights with no resident Q4_K or k-quant copy (qwen3.5 attn_qkv → split
	// q/k/v) fall back to the proven Q8_0 GEMV. The f32 activation is quantized on demand for
	// this minority, so prep staying the identity for the Q4_K majority is fine.
	return k.s.q8MatRowsDispatch(name, k.s.M.q8(name), xf)
}

// mulGroup applies several weights that share ONE prepared activation xn (same in), returning one
// result per name in order. Under the resident-Q4_K session kernel with MetalQ4K it runs the
// q4_k-resident members and uploaded Q8-minority members through grouped Metal GEMVs — the decode
// lever (one command buffer per resident format instead of one-per-matmul). Every other kernel (and
// the pure-Go build) loops mul; the results are bit-identical either way (GEMVGroup/GEMVGroupQ8 ==
// per-weight GEMV, pinned by the Metal group parity tests).
func mulGroup(mat matKernel, names []string, xn any, outs []int, in int) [][]float32 {
	if sk, ok := mat.(sessionQ4KKernel); ok {
		if xf, ok2 := xn.([]float32); ok2 {
			if r := sk.s.q4kGroupDispatch(names, xf, outs); r != nil {
				return r
			}
		}
	}
	r := make([][]float32, len(names))
	for i, n := range names {
		r[i] = mat.mul(n, xn, outs[i], in)
	}
	return r
}

// quantizeQ4KFromRaw wraps a raw GGUF Q4_K payload (row-major, in == nblk*qkK) as a
// resident q4kTensor with NO transform — the bytes ARE the GGUF bytes. This is the
// direct-q4 loader entry the plan calls for: it skips ggufload's dequantF32 (Q4→f32) and
// the f32→Q8 re-quant entirely, which is the ~10× load win and the drop in resident
// footprint (no q8w co-residency). The ggufload side hands each Q4_K tensor's payload
// slice here verbatim.
func quantizeQ4KFromRaw(raw []byte, out, in int) *q4kTensor {
	if in%qkK != 0 {
		// Mirror the Q8/Q4_0 guards: a non-multiple-of-256 reduction dim would otherwise
		// mis-super-block every row; fail loudly. Every Qwen3.6 reduction dim is a
		// multiple of 256, so this only fires on a model that violates the Q4_K precondition.
		panic("model: Q4_K reduction dim not a multiple of 256")
	}
	nblk := in / qkK
	want := out * nblk * q4kBlockBytes
	if len(raw) != want {
		panic("model: Q4_K payload size mismatch")
	}
	raw = pageAlignResidentBytes(raw)
	return &q4kTensor{out: out, in: in, nblk: nblk, raw: raw}
}

func pageAlignResidentBytes(raw []byte) []byte {
	if len(raw) == 0 {
		return raw
	}
	page := os.Getpagesize()
	if page <= 1 {
		return raw
	}
	rounded := pageRoundResidentLen(len(raw), page)
	ptrAligned := uintptr(unsafe.Pointer(&raw[0]))%uintptr(page) == 0
	if ptrAligned && cap(raw) >= rounded {
		return raw
	}
	out := makePageAlignedResidentBytes(len(raw))
	copy(out, raw)
	return out
}

func makePageAlignedResidentBytes(n int) []byte {
	if n <= 0 {
		return nil
	}
	page := os.Getpagesize()
	if page <= 1 {
		return make([]byte, n)
	}
	rounded := pageRoundResidentLen(n, page)
	backing := make([]byte, rounded+page)
	base := uintptr(unsafe.Pointer(&backing[0]))
	off := int((uintptr(page) - base%uintptr(page)) % uintptr(page))
	return backing[off : off+n]
}

func pageRoundResidentLen(n, page int) int {
	if n <= 0 || page <= 1 {
		return n
	}
	rem := n % page
	if rem == 0 {
		return n
	}
	pad := page - rem
	if n > math.MaxInt-pad {
		return n
	}
	return n + pad
}

// q4k returns the prebuilt resident Q4_K tensor for a name (QuantizeQ4K must have run).
func (m *Model) q4k(name string) *q4kTensor {
	qt, ok := m.q4kw[name]
	if !ok {
		panic("model: resident Q4_K tensor not built: " + name + " (call Model.QuantizeQ4K)")
	}
	return qt
}

type weightCloserState struct {
	mu              sync.Mutex
	once            sync.Once
	c               io.Closer
	err             error
	halWeights      *modelHALWeightResidency
	v41ExpertPacked *v41ExpertDeviceInstall
	v41DensePacked  *v41ModelWKVStore
	sessions        int
	closing         bool
	closed          bool
}

var weightCloserInitMu sync.Mutex

// releaseModelQ4KHandles is replaced by the Darwin Metal build. Other builds
// keep the no-op while sharing the same release-before-checkpoint-close order.
var releaseModelQ4KHandles = func(*Model) {}

// WeightSessionsActiveError reports a deferred model-weight close. The last live session
// completes teardown; new sessions are refused from the first close request.
type WeightSessionsActiveError struct{ Count int }

func (e *WeightSessionsActiveError) Error() string {
	return fmt.Sprintf("model: cannot close weights while %d session(s) remain", e.Count)
}

func (m *Model) ensureWeightCloser() *weightCloserState {
	weightCloserInitMu.Lock()
	defer weightCloserInitMu.Unlock()
	if m.weightCloser == nil {
		m.weightCloser = &weightCloserState{}
	}
	return m.weightCloser
}

func (m *Model) holdModelWeights() bool {
	if m == nil {
		return false
	}
	s := m.ensureWeightCloser()
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.closing || s.closed {
		return false
	}
	s.sessions++
	return true
}

// ModelWeightRetirementIncompleteError reports an earlier weight-close attempt
// that did not return normally. The attempted releases are not retried because
// a backend may have released storage before its panic or Goexit.
type ModelWeightRetirementIncompleteError struct{}

func (*ModelWeightRetirementIncompleteError) Error() string {
	return "model: weight retirement did not complete"
}

func (m *Model) finishWeightClose(s *weightCloserState) {
	s.once.Do(func() {
		complete := false
		defer func() {
			if !complete {
				// Publish before Once releases concurrent followers. Do not recover:
				// the initial caller keeps its original panic or Goexit.
				s.err = &ModelWeightRetirementIncompleteError{}
			}
		}()
		denseErr := s.releaseV41DensePackedStore()
		s.releaseV41ExpertPackedStore()
		// Device FP4 twins own their own buffers; free them with the Model's weights.
		m.releaseV41FP4Twins()
		// Immutable HAL weights are model-owned and may outlive every individual request,
		// but never the mapped Q4_K/Q8 or checkpoint bytes from which they were staged.
		s.halWeights.close()
		// Native buffers stop borrowing mapped Q4_K/Q8 backing before the checkpoint owner can unmap it.
		releaseModelQ4KHandles(m)
		m.releaseMetalQ8Residency()
		_ = m.FreeNUMAReplicas()
		// Persist advisory expert heat counts before releasing hybrid state / rings.
		if err := m.DumpMoEExpertHeat(); err != nil {
			fmt.Fprintf(os.Stderr, "moe expert heat dump refused: %v\n", err)
		}
		// Device q8 tables address pinned ring residents; free them before the rings close below.
		m.v41ReleaseDeviceQ8()
		// The (model, backend)-scoped V4 routed-expert runtime owners are freed exactly once
		// here, after the last session has detached (fak#13479). Sessions detach in Close and
		// never free resident pages themselves.
		m.freeV4ExpertOwners()
		m.closeSharedExpertRings()
		if s.c != nil {
			s.err = s.c.Close()
		}
		if denseErr != nil {
			s.err = errors.Join(s.err, denseErr)
		}
		complete = true // Preserve ordinary checkpoint-close errors verbatim.
	})
}

func (m *Model) releaseWeightSession() {
	if m == nil || m.weightCloser == nil {
		return
	}
	s := m.weightCloser
	s.mu.Lock()
	if s.sessions > 0 {
		s.sessions--
	}
	finish := s.sessions == 0 && s.closing && !s.closed
	if finish {
		s.closed = true
	}
	s.mu.Unlock()
	if finish {
		m.finishWeightClose(s)
	}
}

// SetWeightCloser binds a retained checkpoint lifetime to this model. CloseWeights releases it.
func (m *Model) SetWeightCloser(c io.Closer) {
	if m != nil {
		s := m.ensureWeightCloser()
		s.mu.Lock()
		defer s.mu.Unlock()
		if s.closing || s.closed {
			panic("model: cannot bind a checkpoint owner after weight close has started")
		}
		s.c = c
	}
}

// CloseWeights starts model-weight teardown. Active sessions defer the release and are reported;
// the last Session.Close completes it. NewSession is refused once teardown starts.
func (m *Model) CloseWeights() error {
	if m == nil {
		return nil
	}
	s := m.ensureWeightCloser()
	s.mu.Lock()
	s.closing = true
	if s.sessions > 0 {
		n := s.sessions
		s.mu.Unlock()
		return &WeightSessionsActiveError{Count: n}
	}
	s.closed = true
	s.mu.Unlock()
	// All zero-session callers enter Once: followers wait for the winner before reading s.err.
	m.finishWeightClose(s)
	return s.err
}

// Q4KLazy reports whether a Q4_K tensor is backed by a checkpoint range rather than resident bytes.
func (m *Model) Q4KLazy(name string) bool { return m.q4kw[name] != nil && m.q4kw[name].lazy != nil }

// Q4KCount returns how many tensors hold a resident raw Q4_K copy (diagnostic for the loader).
func (m *Model) Q4KCount() int { return len(m.q4kw) }

// Q4KShape returns the (out, in) shape of one resident Q4_K tensor, or (0,0) if absent.
func (m *Model) Q4KShape(name string) (out, in int) {
	if qt := m.q4kw[name]; qt != nil {
		return qt.out, qt.in
	}
	return 0, 0
}

// ResidentQ4KEligible reports whether a canonical tensor name should be held as resident
// raw Q4_K (so the loader skips the f32 round-trip for it). It must be (a) a matmul weight
// after the qwen35 source-name chain, AND (b) IDENTITY-normalized — i.e. not one of the
// tensors normalizeCanonicalTensorData transforms for qwen35 (self_attn q/k/qkv unpermutes,
// and the linear_attn family reorder). Storing a transformed tensor's raw GGUF bytes would
// feed wrongly-laid-out weights to the forward and produce garbage (the first-token failure
// this predicate existed to fix). Identity matmul weights (FFN gate/up/down, self_attn
// v_proj/o_proj, expert FFN, lm_head) are safe to hold raw. The loader still gates on GGUF
// type == Q4_K, so a Q6_K weight that is name-eligible (attn_qkv, ffn_down, the lm_head) is
// routed to Q8 by the type check, not Q4_K. The qwen35 tensors whose transform is a pure
// output-row permutation can still be held raw after the loader reorders whole rows; that
// route goes through AddCanonicalRowNormalizedQ4K/Q6K (Qwen35RowNormalizedProjection), never
// through this identity gate.
func ResidentQ4KEligible(cfg Config, canon string) bool {
	name, keep := quantSourceTensorName(cfg, canon)
	if !keep || !isQuantWeight(name) {
		return false
	}
	// self_attn q/k/qkv are unpermuted (rotary / gated) for qwen35 → not identity.
	switch {
	case strings.HasSuffix(name, suffixQKVProj),
		strings.HasSuffix(name, suffixQProj),
		strings.HasSuffix(name, suffixKProj):
		return false
	}
	// Every linear_attn.* matmul tensor is reordered/unpermuted for qwen35 (nK=16 ≠ nV=48)
	// → not identity. (in_proj_z absorbs q_gate_proj via the source chain.)
	if strings.Contains(name, ".linear_attn.") {
		return false
	}
	return true
}

// residentQuantTarget runs the shared eligibility gate for the resident raw-quant
// AddResident* builders (Q4_K and the k-quant kinds): it refuses a built builder, resolves
// the canonical name through the qwen35 source chain, and reports whether this tensor should
// be stored as a resident raw-quant block (a 2-D quant weight that is not a fused QKV /
// gate_up projection). ok==false with err==nil means "skip, not eligible" (idempotent).
func (b *QuantBuilder) residentQuantTarget(canon string, shape []int) (name string, ok bool, err error) {
	if err := b.refuseV41(); err != nil {
		return "", false, err
	}
	if b.built {
		return "", false, fmt.Errorf("model: QuantBuilder already built")
	}
	b.started = true
	name, keep := quantSourceTensorNameWithRetention(b.m.Cfg, canon, b.mtpRetention())
	if !keep || !isQuantWeight(name) || len(shape) != 2 {
		return "", false, nil
	}
	if b.m.Cfg.IsDeepSeekV41() && strings.HasPrefix(name, "model.layers.") && strings.HasSuffix(name, ".engram_kv.weight") && b.m.hasResidentWeight(name) {
		return "", false, fmt.Errorf("model: duplicate tensor %s", name)
	}
	if strings.HasSuffix(name, suffixQKVProj) || strings.HasSuffix(name, suffixGateUpProj) {
		return "", false, nil
	}
	return name, true, nil
}

// LazyQ4KPayloadError describes a malformed checkpoint-backed Q4_K descriptor.
// ExpectedBytesKnown is false when invalid or overflowing geometry prevents an
// exact byte count; ActualBytes always preserves the caller's declared size.
type LazyQ4KPayloadError struct {
	Tensor             string
	Shape              [2]int
	ActualBytes        int
	ExpectedBytes      int
	ExpectedBytesKnown bool
	Reason             string
}

func (e *LazyQ4KPayloadError) Error() string {
	expected := "unavailable"
	if e.ExpectedBytesKnown {
		expected = fmt.Sprint(e.ExpectedBytes)
	}
	return fmt.Sprintf("model: tensor %s Q4_K shape %v: %s (payload bytes: expected %s, actual %d)",
		e.Tensor, e.Shape, e.Reason, expected, e.ActualBytes)
}

// AddLazyQ4K stores a checkpoint-backed Q4_K descriptor without reading its payload.
// Malformed eligible descriptors return a *LazyQ4KPayloadError before storage.
func (b *QuantBuilder) AddLazyQ4K(canon string, shape []int, src LazyQ4KRange) error {
	name, ok, err := b.residentQuantTarget(canon, shape)
	if !ok || err != nil {
		return err
	}
	out, in := shape[0], shape[1]
	invalid := &LazyQ4KPayloadError{Tensor: name, Shape: [2]int{out, in}, ActualBytes: src.Bytes}
	if out <= 0 || in <= 0 {
		invalid.Reason = "dimensions must be positive"
		return invalid
	}
	if in%qkK != 0 {
		invalid.Reason = "reduction dimension must be a multiple of 256"
		return invalid
	}
	nblk := in / qkK
	// Divide before multiplying: neither the intermediate block count nor the
	// final payload size may wrap when dimensions originate in a checkpoint.
	if out > int(^uint(0)>>1)/q4kBlockBytes/nblk {
		invalid.Reason = "payload byte count overflows int"
		return invalid
	}
	want := out * nblk * q4kBlockBytes
	if src.Bytes != want {
		invalid.ExpectedBytes, invalid.ExpectedBytesKnown = want, true
		invalid.Reason = "payload size mismatch"
		return invalid
	}
	if b.m.q4kw == nil {
		b.m.q4kw = map[string]*q4kTensor{}
	}
	b.m.q4kw[name] = &q4kTensor{out: out, in: in, nblk: nblk, lazy: &src}
	return nil
}

// AddResidentQ4K stores a raw Q4_K payload as a resident q4kTensor under the canonical name
// resolved through the qwen35 source chain, skipping the f32/Q8 round-trip. shape is the
// model [out, in] convention (in a multiple of 256). Idempotent for non-eligible names
// (returns nil without storing) so the loader can call it unconditionally on Q4_K tensors.
func (b *QuantBuilder) AddResidentQ4K(canon string, shape []int, raw []byte) error {
	return b.addResidentQuant(canon, shape, func(name string) {
		if b.m.q4kw == nil {
			b.m.q4kw = map[string]*q4kTensor{}
		}
		b.m.q4kw[name] = quantizeQ4KFromRaw(raw, shape[0], shape[1])
	})
}

// AddCanonicalMTPQ4K stores an already-reordered Qwen MTP q/k projection in the
// resident Q4_K store. Ordinary q/k projections are deliberately rejected by
// ResidentQ4KEligible because their GGUF row order is not the model row order;
// this narrow entry point exists for the loader after it has performed that
// lossless row permutation. It accepts no target-layer or other MTP weights.
func (b *QuantBuilder) AddCanonicalMTPQ4K(canon string, shape []int, raw []byte) error {
	if b == nil || b.m == nil {
		return fmt.Errorf("model: nil QuantBuilder")
	}
	if err := b.refuseV41(); err != nil {
		return err
	}
	if b.built {
		return fmt.Errorf("model: QuantBuilder already built")
	}
	b.started = true
	if !b.m.Cfg.isQwen35TextFamily() || b.m.Cfg.NumMTPLayers() != 1 || b.m.Cfg.MTPUseDedicatedEmbeddings {
		return fmt.Errorf("model: canonical MTP Q4_K tensor requires an eligible one-layer shared-embedding Qwen3.8 config")
	}
	rest, ok := strings.CutPrefix(canon, "mtp.layers.")
	if !ok {
		return fmt.Errorf("model: canonical MTP Q4_K tensor %q is outside mtp.layers.N", canon)
	}
	layerText, suffix, ok := strings.Cut(rest, ".")
	if !ok {
		return fmt.Errorf("model: malformed canonical MTP Q4_K tensor %q", canon)
	}
	layer, err := strconv.Atoi(layerText)
	if err != nil || layer < 0 || layer >= b.m.Cfg.NumMTPLayers() {
		return fmt.Errorf("model: canonical MTP Q4_K tensor %q has invalid layer %q", canon, layerText)
	}
	if b.m.Cfg.HiddenSize <= 0 || b.m.Cfg.HeadDim <= 0 || b.m.Cfg.NumHeads <= 0 || b.m.Cfg.NumKVHeads <= 0 {
		return fmt.Errorf("model: canonical MTP Q4_K tensor %s has invalid model geometry", canon)
	}
	var wantOut int
	switch suffix {
	case "self_attn.q_proj.weight":
		if b.m.Cfg.NumHeads > math.MaxInt/b.m.Cfg.HeadDim {
			return fmt.Errorf("model: canonical MTP Q4_K tensor %s q projection shape overflows int", canon)
		}
		wantOut = b.m.Cfg.NumHeads * b.m.Cfg.HeadDim
		if b.m.Cfg.AttnOutputGate {
			if wantOut > math.MaxInt/2 {
				return fmt.Errorf("model: canonical MTP Q4_K tensor %s gated q projection shape overflows int", canon)
			}
			wantOut *= 2
		}
	case "self_attn.k_proj.weight":
		if b.m.Cfg.NumKVHeads > math.MaxInt/b.m.Cfg.HeadDim {
			return fmt.Errorf("model: canonical MTP Q4_K tensor %s k projection shape overflows int", canon)
		}
		wantOut = b.m.Cfg.NumKVHeads * b.m.Cfg.HeadDim
	default:
		return fmt.Errorf("model: canonical MTP Q4_K tensor %q is not a q/k projection", canon)
	}
	wantShape := []int{wantOut, b.m.Cfg.HiddenSize}
	if len(shape) != 2 || shape[0] != wantShape[0] || shape[1] != wantShape[1] {
		return fmt.Errorf("model: canonical MTP Q4_K tensor %s has shape %v, want %v", canon, shape, wantShape)
	}
	if shape[1]%qkK != 0 {
		return fmt.Errorf("model: canonical MTP Q4_K tensor %s reduction dim %d is not a multiple of %d", canon, shape[1], qkK)
	}
	elems, err := tensorShapeElems(canon, shape)
	if err != nil {
		return err
	}
	blocks := elems / qkK
	if blocks > math.MaxInt/q4kBlockBytes {
		return fmt.Errorf("model: canonical MTP Q4_K tensor %s payload size overflows int", canon)
	}
	wantBytes := blocks * q4kBlockBytes
	if len(raw) != wantBytes {
		return fmt.Errorf("model: canonical MTP Q4_K tensor %s has %d payload bytes, want %d", canon, len(raw), wantBytes)
	}
	if b.m.q4kw[canon] != nil || b.m.q8w[canon] != nil || b.m.kqw[canon] != nil || b.m.q2w[canon] != nil {
		return fmt.Errorf("model: canonical MTP Q4_K tensor %s already has a resident representation", canon)
	}
	if _, exists := b.m.manifest[canon]; exists {
		return fmt.Errorf("model: canonical MTP Q4_K tensor %s already has a decoded representation", canon)
	}
	if !b.mtpRetention() {
		return nil
	}
	if b.m.q4kw == nil {
		b.m.q4kw = map[string]*q4kTensor{}
	}
	b.m.q4kw[canon] = quantizeQ4KFromRaw(raw, shape[0], shape[1])
	return nil
}

// AddCanonicalMTPFCQ8 stores the exact Qwen3.8 MTP fusion projection from an
// already-typed GGUF Q8_0 payload. mtp.fc is intentionally outside the ordinary
// target-weight eligibility vocabulary, so this entry point accepts only that
// canonical name and the declared one-layer shared-embedding MTP geometry.
func (b *QuantBuilder) AddCanonicalMTPFCQ8(canon string, shape []int, raw []byte) error {
	blocks, retain, err := b.prepareCanonicalMTPFC(canon, shape, raw, kindQ8_0, "Q8_0")
	if err != nil || !retain {
		return err
	}
	qt := newQ8Tensor(shape[0], shape[1], shape[1]/kindQ8_0.blockWeights())
	for block := 0; block < blocks; block++ {
		off := block * kindQ8_0.blockBytes()
		qt.d[block] = math.Float32frombits(F16BitsToF32Bits(binary.LittleEndian.Uint16(raw[off:])))
		for i := 0; i < kindQ8_0.blockWeights(); i++ {
			qt.q[block*kindQ8_0.blockWeights()+i] = int8(raw[off+2+i])
		}
	}
	b.m.q8w[canon] = qt
	return nil
}

// AddCanonicalMTPFCQ6K stores the exact Qwen3.8 MTP fusion projection from an
// already-typed GGUF Q6_K payload (e.g. UD-Q2_K_XL). mtp.fc is intentionally
// outside the ordinary target-weight eligibility vocabulary, so this entry
// point accepts only that canonical name and the declared one-layer
// shared-embedding MTP geometry.
func (b *QuantBuilder) AddCanonicalMTPFCQ6K(canon string, shape []int, raw []byte) error {
	_, retain, err := b.prepareCanonicalMTPFC(canon, shape, raw, kindQ6K, "Q6_K")
	if err != nil || !retain {
		return err
	}
	if b.m.kqw == nil {
		b.m.kqw = map[string]*kQuantTensor{}
	}
	b.m.kqw[canon] = quantizeKQuantFromRaw(raw, shape[0], shape[1], kindQ6K)
	return nil
}

func (b *QuantBuilder) prepareCanonicalMTPFC(canon string, shape []int, raw []byte, kind kQuantKind, label string) (blocks int, retain bool, err error) {
	if b == nil || b.m == nil {
		return 0, false, fmt.Errorf("model: nil QuantBuilder")
	}
	if err := b.refuseV41(); err != nil {
		return 0, false, err
	}
	if b.built {
		return 0, false, fmt.Errorf("model: QuantBuilder already built")
	}
	b.started = true
	if canon != "mtp.fc.weight" {
		return 0, false, fmt.Errorf("model: canonical MTP FC %s tensor %q is not mtp.fc.weight", label, canon)
	}
	if !b.m.Cfg.isQwen35TextFamily() || b.m.Cfg.NumMTPLayers() != 1 || b.m.Cfg.MTPUseDedicatedEmbeddings {
		return 0, false, fmt.Errorf("model: canonical MTP FC %s tensor requires an eligible one-layer shared-embedding Qwen3.8 config", label)
	}
	if b.m.Cfg.HiddenSize <= 0 || b.m.Cfg.HiddenSize > math.MaxInt/2 {
		return 0, false, fmt.Errorf("model: canonical MTP FC %s tensor has invalid hidden size %d", label, b.m.Cfg.HiddenSize)
	}
	wantShape := []int{b.m.Cfg.HiddenSize, 2 * b.m.Cfg.HiddenSize}
	if len(shape) != 2 || shape[0] != wantShape[0] || shape[1] != wantShape[1] {
		return 0, false, fmt.Errorf("model: canonical MTP FC %s tensor %s has shape %v, want %v", label, canon, shape, wantShape)
	}
	elems, err := tensorShapeElems(canon, shape)
	if err != nil {
		return 0, false, err
	}
	if shape[1]%kind.blockWeights() != 0 {
		return 0, false, fmt.Errorf("model: canonical MTP FC %s tensor %s reduction dim %d is not block aligned", label, canon, shape[1])
	}
	blocks = elems / kind.blockWeights()
	if blocks > math.MaxInt/kind.blockBytes() {
		return 0, false, fmt.Errorf("model: canonical MTP FC %s tensor %s payload size overflows int", label, canon)
	}
	wantBytes := blocks * kind.blockBytes()
	if len(raw) != wantBytes {
		return 0, false, fmt.Errorf("model: canonical MTP FC %s tensor %s has %d payload bytes, want %d", label, canon, len(raw), wantBytes)
	}
	if b.m.q4kw[canon] != nil || b.m.q8w[canon] != nil || b.m.kqw[canon] != nil || b.m.q2w[canon] != nil {
		return 0, false, fmt.Errorf("model: canonical MTP FC %s tensor %s already has a resident representation", label, canon)
	}
	if _, exists := b.m.manifest[canon]; exists {
		return 0, false, fmt.Errorf("model: canonical MTP FC %s tensor %s already has a decoded representation", label, canon)
	}
	return blocks, b.mtpRetention(), nil
}

func (b *QuantBuilder) addResidentQuant(canon string, shape []int, store func(name string)) error {
	name, ok, err := b.residentQuantTarget(canon, shape)
	if !ok || err != nil {
		return err
	}
	store(name)
	return nil
}
