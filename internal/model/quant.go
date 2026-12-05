package model

import (
	"sync"
	"time"
	"unsafe"

	"github.com/anthony-chaudhary/fak/internal/computetrace"
)

const qBlk = 32

type q8Tensor struct {
	out, in, nblk int
	q             []int8    // out*in codes, row-major
	d             []float32 // out*nblk per-block scales
	accelOnce     sync.Once
	accelF32      []float32 // optional Accelerate/SGEMM cache of code*scale weights
}

type q8Vec struct {
	q    []int8
	q16  []int16
	d    []float32
	nblk int
}

//go:noinline
func q8round(x float32) int8 {
	t := int32(x) // truncate toward zero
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

func newQ8Tensor(out, in, nblk int) *q8Tensor {
	if out <= 0 || in <= 0 || nblk <= 0 {
		return &q8Tensor{out: out, in: in, nblk: nblk}
	}
	codeBytes := makePageAlignedResidentBytes(out * in)
	scaleBytes := makePageAlignedResidentBytes(out * nblk * 4)
	q := unsafe.Slice((*int8)(unsafe.Pointer(&codeBytes[0])), out*in)
	d := unsafe.Slice((*float32)(unsafe.Pointer(&scaleBytes[0])), out*nblk)
	return &q8Tensor{out: out, in: in, nblk: nblk, q: q, d: d}
}

func quantizeQ8(w []float32, out, in int) *q8Tensor {
	if in%qBlk != 0 {
		panic("model: Q8_0 reduction dim not a multiple of 32")
	}
	nblk := in / qBlk
	qt := newQ8Tensor(out, in, nblk)
	parFor(out, currentWorkerCount(), func(lo, hi int) {
		for o := lo; o < hi; o++ {
			quantizeRowQ8scalar(w[o*in:o*in+in], qt.q[o*in:(o+1)*in], qt.d[o*nblk:(o+1)*nblk], nblk)
		}
	})
	q8PrepareAccelWeight(qt)
	return qt
}

// quantizeVecQ8 quantizes one activation vector to Q8_0 (len must be a multiple of qBlk).
func quantizeVecQ8(x []float32) q8Vec {
	var qv q8Vec
	return quantizeVecQ8Into(&qv, x)
}

func quantizeVecQ8Into(qv *q8Vec, x []float32) q8Vec {
	in := len(x)
	if in%qBlk != 0 {
		panic("model: Q8_0 activation length not a multiple of 32")
	}
	nblk := in / qBlk
	if cap(qv.q) < in {
		qv.q = make([]int8, in)
	} else {
		qv.q = qv.q[:in]
	}
	if cap(qv.d) < nblk {
		qv.d = make([]float32, nblk)
	} else {
		qv.d = qv.d[:nblk]
	}
	qv.nblk = nblk
	quantizeRowQ8(x, qv.q, qv.d, nblk)
	if q8PreextendVec() {
		if cap(qv.q16) < in {
			qv.q16 = make([]int16, in)
		} else {
			qv.q16 = qv.q16[:in]
		}
		extendQ8ToQ16(qv.q, qv.q16, nblk)
	} else {
		qv.q16 = qv.q16[:0]
	}
	return *qv
}

func extendQ8ToQ16Scalar(q []int8, q16 []int16, nblk int) {
	for i, v := range q[:nblk*qBlk] {
		q16[i] = int16(v)
	}
}

func qdot8scalar(qw []int8, dw []float32, qv q8Vec, nblk int) float32 {
	var acc float32
	qx := qv.q
	dx := qv.d
	for b := 0; b < nblk; b++ {
		wb := qw[b*qBlk:]
		xb := qx[b*qBlk:]
		var s0, s1, s2, s3 int32
		for i := 0; i < qBlk; i += 4 {
			s0 += int32(wb[i]) * int32(xb[i])
			s1 += int32(wb[i+1]) * int32(xb[i+1])
			s2 += int32(wb[i+2]) * int32(xb[i+2])
			s3 += int32(wb[i+3]) * int32(xb[i+3])
		}
		acc += float32((s0+s1)+(s2+s3)) * dw[b] * dx[b]
	}
	return acc
}

func qMatRows(qt *q8Tensor, qv q8Vec) []float32 {
	y := make([]float32, qt.out)
	qMatRowsInto(qt, qv, y)
	return y
}

func qMatRowsInto(qt *q8Tensor, qv q8Vec, y []float32) {
	y = y[:qt.out]
	workers := q8DecodeWorkers()
	if workers <= 1 || qt.out*qt.in < parThreshold {
		qMatRowsRange(qt, qv, y, 0, qt.out)
		return
	}
	body := func(lo, hi int) {
		qMatRowsRange(qt, qv, y, lo, hi)
	}
	parFor(qt.out, workers, body)
}

func qMatRowsRange(qt *q8Tensor, qv q8Vec, y []float32, lo, hi int) {
	completed := false
	if hi > lo && computetrace.Emitting() {
		started := time.Now()
		defer func() {
			if completed {
				computetrace.Record(computetrace.Event{Operation: "matmul", Phase: "kernel", Backend: "cpu-ref", Device: "host", Kernel: "q8_gemv_rows", StartedAt: started.UTC(), DurationNS: time.Since(started).Nanoseconds(), TimerDomain: "host_monotonic", Shapes: [][]int{{hi - lo, qt.in}}})
			}
		}()
	}
	if qMatRowsRangeFast(qt, qv, y, lo, hi) {
		completed = true
		return
	}
	for o := lo; o < hi; o++ {
		y[o] = qdot8GEMV(qt.q[o*qt.in:o*qt.in+qt.in], qt.d[o*qt.nblk:o*qt.nblk+qt.nblk], qv, qt.nblk)
	}
	completed = true
}

func (m *Model) Quantize() {
	q8Mu.Lock()
	defer q8Mu.Unlock()
	if m.quantized || m.q8layers != nil {
		return
	}
	qm := m.q8w
	if qm == nil {
		qm = make(map[string]*q8Tensor)
	}
	add := func(name string) *q8Tensor {
		if qt, ok := qm[name]; ok && qt != nil {
			return qt
		}
		meta, ok := m.manifest[name]
		if !ok {
			panic("model: Quantize missing tensor " + name)
		}
		if len(meta.Shape) != 2 {
			panic("model: Quantize non-2D tensor " + name)
		}
		out, in := meta.Shape[0], meta.Shape[1]
		qt := quantizeQ8(m.tensor(name), out, in)
		qm[name] = qt
		return qt
	}
	addIfPresent := func(name string) {
		if m.has(name) {
			add(name)
		}
	}
	for l := 0; l < m.Cfg.NumLayers; l++ {
		p := func(s string) string { return layerName(l, s) }
		if m.Cfg.usesMLAMoELayout() {
			add(p("self_attn.q_a_proj.weight"))
			add(p("self_attn.q_b_proj.weight"))
			add(p("self_attn.kv_a_proj_with_mqa.weight"))
			add(p("self_attn.kv_b_proj.weight"))
			add(p("self_attn.o_proj.weight"))
			if m.Cfg.IndexNHeads > 0 {
				if !glmDsaIndexerIsFull(m.Cfg, l) {
					addIfPresent(p("self_attn.indexer.wq_b.weight"))
					addIfPresent(p("self_attn.indexer.wk.weight"))
					addIfPresent(p("self_attn.indexer.weights_proj.weight"))
				} else {
					add(p("self_attn.indexer.wq_b.weight"))
					add(p("self_attn.indexer.wk.weight"))
					add(p("self_attn.indexer.weights_proj.weight"))
				}
			}
		} else if m.Cfg.isLinearAttnLayer(l) {
			add(p("linear_attn.in_proj_qkv.weight"))
			add(p("linear_attn.in_proj_z.weight"))
			add(p("linear_attn.in_proj_a.weight"))
			add(p("linear_attn.in_proj_b.weight"))
			add(p("linear_attn.out_proj.weight"))
		} else {
			add(p("self_attn.q_proj.weight"))
			add(p("self_attn.k_proj.weight"))
			add(p("self_attn.v_proj.weight"))
			add(p("self_attn.o_proj.weight"))
		}
		if m.has(routerName(l)) {
			add(routerName(l))
			for e := 0; e < m.Cfg.NumExperts; e++ {
				add(expertName(l, e, "gate_proj.weight"))
				add(expertName(l, e, "up_proj.weight"))
				add(expertName(l, e, "down_proj.weight"))
			}
			if m.Cfg.usesMLAMoELayout() {
				addIfPresent(p("mlp.shared_experts.gate_proj.weight"))
				addIfPresent(p("mlp.shared_experts.up_proj.weight"))
				addIfPresent(p("mlp.shared_experts.down_proj.weight"))
			}
		} else if m.Cfg.DenseMLP {
			add(p("mlp.gate_proj.weight"))
			add(p("mlp.down_proj.weight"))
		} else {
			add(p("mlp.gate_proj.weight"))
			add(p("mlp.up_proj.weight"))
			add(p("mlp.down_proj.weight"))
		}
	}
	add(m.headName())
	m.q8w = qm
	m.quantized = true
	m.initQ8CacheIfComplete()
}

type q8Layer struct {
	qProj, kProj, vProj *q8Tensor
	oProj               *q8Tensor
	gateProj, upProj    *q8Tensor
	downProj            *q8Tensor
	inputNorm, postNorm []float32
	qBias, kBias, vBias []float32
}

func (m *Model) headName() string {
	if m.has("lm_head.weight") {
		return "lm_head.weight"
	}
	if m.residentHeadName() == "lm_head.weight" {
		return "lm_head.weight"
	}
	return "model.embed_tokens.weight"
}

var q8Mu sync.RWMutex

func (m *Model) quantizeOnDemand(name string) *q8Tensor {
	if m == nil || !m.has(name) {
		return nil
	}
	meta, ok := m.manifest[name]
	if !ok || len(meta.Shape) != 2 {
		return nil
	}
	out, in := meta.Shape[0], meta.Shape[1]
	qt := quantizeQ8(m.tensor(name), out, in)
	q8Mu.Lock()
	if m.q8w == nil {
		m.q8w = make(map[string]*q8Tensor)
	}
	m.q8w[name] = qt
	q8Mu.Unlock()
	return qt
}

func (m *Model) q8(name string) *q8Tensor {
	q8Mu.RLock()
	if m.q8w != nil {
		if qt, ok := m.q8w[name]; ok && qt != nil {
			q8Mu.RUnlock()
			return qt
		}
	}
	q8Mu.RUnlock()

	if qt := m.quantizeOnDemand(name); qt != nil {
		return qt
	}
	panic("model: q8 tensor not built: " + name + " (call Model.Quantize)")
}

func (m *Model) initQ8Cache() {
	get := func(name string) *q8Tensor {
		qt, ok := m.q8w[name]
		if !ok {
			panic("model: q8 tensor not built: " + name)
		}
		return qt
	}
	layers := make([]q8Layer, m.Cfg.NumLayers)
	for l := 0; l < m.Cfg.NumLayers; l++ {
		p := func(s string) string { return layerName(l, s) }
		ql := q8Layer{
			qProj:     get(p("self_attn.q_proj.weight")),
			kProj:     get(p("self_attn.k_proj.weight")),
			vProj:     get(p("self_attn.v_proj.weight")),
			oProj:     get(p("self_attn.o_proj.weight")),
			gateProj:  get(p("mlp.gate_proj.weight")),
			upProj:    get(p("mlp.up_proj.weight")),
			downProj:  get(p("mlp.down_proj.weight")),
			inputNorm: m.tensor(p("input_layernorm.weight")),
			postNorm:  m.tensor(p("post_attention_layernorm.weight")),
		}
		if m.Cfg.AttentionBias {
			ql.qBias = m.tensor(p("self_attn.q_proj.bias"))
			ql.kBias = m.tensor(p("self_attn.k_proj.bias"))
			ql.vBias = m.tensor(p("self_attn.v_proj.bias"))
		}
		layers[l] = ql
	}
	m.q8layers = layers
	m.q8head = get(m.headName())
}

func (m *Model) initQ8CacheIfComplete() bool {
	has := func(name string) bool {
		return m.q8w[name] != nil
	}
	if !has(m.headName()) {
		return false
	}
	m.q8head = m.q8w[m.headName()]
	if m.Cfg.IsQwen35Hybrid() {
		return false
	}
	for l := 0; l < m.Cfg.NumLayers; l++ {
		p := func(s string) string { return layerName(l, s) }
		if !has(p("self_attn.q_proj.weight")) ||
			!has(p("self_attn.k_proj.weight")) ||
			!has(p("self_attn.v_proj.weight")) ||
			!has(p("self_attn.o_proj.weight")) ||
			!has(p("mlp.gate_proj.weight")) ||
			!has(p("mlp.up_proj.weight")) ||
			!has(p("mlp.down_proj.weight")) {
			return false
		}
	}
	m.initQ8Cache()
	return true
}

func (m *Model) q8Layer(layer int) *q8Layer {
	if m.q8layers == nil || layer < 0 || layer >= len(m.q8layers) {
		panic("model: q8 layer cache not built (call Model.Quantize)")
	}
	return &m.q8layers[layer]
}

func (m *Model) q8Head() *q8Tensor {
	if m.q8head == nil {
		if m.q8w != nil {
			m.q8head = m.q8w[m.headName()]
		}
		if m.q8head == nil {
			panic("model: q8 head not built (call Model.Quantize)")
		}
	}
	return m.q8head
}
