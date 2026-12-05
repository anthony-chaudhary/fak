package model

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

const qkK = 256

// LazyQ4KRange names one immutable Q4_K payload in a retained checkpoint reader.
type LazyQ4KRange struct {
	Reader       io.ReaderAt
	Offset       int64
	Bytes        int
	MappedSpan   []byte
	MappedOffset int
}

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

func (q *q4kTensor) mappedRaw() (span []byte, offset int, ok bool) {
	if q == nil {
		return nil, 0, false
	}
	return mappedLazyRaw(q.lazy)
}

const q4kMaterializeWindowBytes = 64 << 20

func (q *q4kTensor) materializeRaw() ([]byte, error) {
	if len(q.raw) > 0 {
		return q.raw, nil
	}
	if span, offset, ok := q.mappedRaw(); ok {
		return span[offset : offset+q.lazy.Bytes], nil
	}
	if q.lazy == nil || q.lazy.Reader == nil || q.lazy.Bytes <= 0 {
		return nil, fmt.Errorf("model: Q4_K tensor has no resident or lazy payload")
	}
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

const q4kBlockBytes = 2 + 2 + 12 + qkK/2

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

func (qt *q4kTensor) requireRawCPU(op string) {
	if len(qt.raw) == 0 && qt.out > 0 {
		panic(fmt.Sprintf("model: Q4_K %s on a freed CPU weight (out=%d in=%d): the resident raw "+
			"Q4_K bytes were dropped after a device upload (FAK_Q4K_FREE_CPU=1|device, single residency: "+
			"Metal on Apple Silicon, Vulkan on a unified-memory APU, or a discrete device) but a CPU Q4_K matmul ran — "+
			"prefill is not device-routed for this weight. Unset FAK_Q4K_FREE_CPU to keep the CPU "+
			"copy, or route the prefill GEMM through the device (#1067).", op, qt.out, qt.in))
	}
}

var q4kDequantSuperBlockArch func(dst []float32, blk []byte) bool

func q4kDequantSuperBlock(dst []float32, blk []byte) {
	if q4kDequantSuperBlockArch != nil && q4kDequantSuperBlockArch(dst, blk) {
		return
	}
	q4kDequantSuperBlockScalar(dst, blk)
}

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
		qv := quantizeVecQ8(x)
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

func q4kGemm(qt *q4kTensor, X []float32, P int) []float32 {
	Y := make([]float32, P*qt.out)
	q4kGemmInto(qt, X, P, Y)
	return Y
}

func q4kGemmInto(qt *q4kTensor, X []float32, P int, Y []float32) {
	qt.requireRawCPU("prefill GEMM")
	out := qt.out
	Y = Y[:P*out]
	if q4kSDOTEnabled() {
		if q4kExtractOnceGemmEnabled() {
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

var q4kGemmF32RangeArch func(qt *q4kTensor, X []float32, P int, Y []float32, lo, hi int) bool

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

type q4kKernel struct{ m *Model }

func (k q4kKernel) prep(x []float32) any { return x }

func (k q4kKernel) mul(name string, x any, out, in int) []float32 {
	return q4kMatRows(k.m.q4k(name), x.([]float32))
}

type sessionQ4KKernel struct{ s *Session }

func (k sessionQ4KKernel) prep(x []float32) any { return x }

func (k sessionQ4KKernel) mul(name string, x any, out, in int) []float32 {
	if !k.s.MetalQ4K {
		k.s.admitHostStage(HostStageHostMatmul)
	}
	xf := k.s.M.prismProjectInput(name, x.([]float32))
	if qt := k.s.M.q4kw[name]; qt != nil {
		return k.s.q4kMatRowsDispatch(name, qt, xf)
	}
	if qt := k.s.M.kqw[name]; qt != nil {
		y := make([]float32, qt.out)
		k.s.kQuantMatRowsIntoDispatch(name, qt, xf, y)
		return y
	}
	if qt := k.s.M.q2w[name]; qt != nil {
		requireResidentShape("resident Q2_0", name, qt.out, qt.in, out, in)
		return q2MatRows(qt, xf)
	}
	return k.s.q8MatRowsDispatch(name, k.s.M.q8(name), xf)
}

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

func quantizeQ4KFromRaw(raw []byte, out, in int) *q4kTensor {
	if in%qkK != 0 {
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

var releaseModelQ4KHandles = func(*Model) {}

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

type ModelWeightRetirementIncompleteError struct{}

func (*ModelWeightRetirementIncompleteError) Error() string {
	return "model: weight retirement did not complete"
}

func (m *Model) finishWeightClose(s *weightCloserState) {
	s.once.Do(func() {
		complete := false
		defer func() {
			if !complete {
				s.err = &ModelWeightRetirementIncompleteError{}
			}
		}()
		denseErr := s.releaseV41DensePackedStore()
		s.releaseV41ExpertPackedStore()
		// Device FP4 twins own their own buffers; free them with the Model's weights.
		m.releaseV41FP4Twins()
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
	if strings.Contains(name, ".linear_attn.") {
		return false
	}
	return true
}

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

func (b *QuantBuilder) AddResidentQ4K(canon string, shape []int, raw []byte) error {
	return b.addResidentQuant(canon, shape, func(name string) {
		if b.m.q4kw == nil {
			b.m.q4kw = map[string]*q4kTensor{}
		}
		b.m.q4kw[name] = quantizeQ4KFromRaw(raw, shape[0], shape[1])
	})
}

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
