package model

import (
	"math"
	"runtime"
)

const qBlk4 = 32

type q4Tensor struct {
	out, in, nblk int
	d             []float32 // out*nblk per-block f32 scales
	q             []byte    // out*nblk*16 packed 4-bit codes (2 per byte, low nibble first)
}

func quantizeQ4Block(dst []byte, src []float32) float32 {
	var amax float32
	for _, v := range src {
		a := v
		if a < 0 {
			a = -a
		}
		if a > amax {
			amax = a
		}
	}
	if amax == 0 {
		for i := 0; i < qBlk4/2; i++ {
			dst[i] = 0
		}
		return 0
	}
	d := amax / 7
	inv := 1.0 / float64(d)
	for i := 0; i < qBlk4/2; i++ {
		c0 := int(math.Round(float64(src[2*i])*inv)) + 8
		c1 := int(math.Round(float64(src[2*i+1])*inv)) + 8
		if c0 < 0 {
			c0 = 0
		} else if c0 > 15 {
			c0 = 15
		}
		if c1 < 0 {
			c1 = 0
		} else if c1 > 15 {
			c1 = 15
		}
		dst[i] = byte(c0) | byte(c1<<4)
	}
	return d
}

// dequantQ4Block writes the 32 weights of one (d, 16 nibble bytes) block into dst.
func dequantQ4Block(dst []float32, d float32, q []byte) {
	for i := 0; i < qBlk4/2; i++ {
		c0 := int(q[i] & 0x0f)
		c1 := int(q[i] >> 4)
		dst[2*i] = d * float32(c0-8)
		dst[2*i+1] = d * float32(c1-8)
	}
}

func quantizeQ4(w []float32, out, in int) *q4Tensor {
	if in%qBlk4 != 0 {
		panic("model: int4 reduction dim not a multiple of 32")
	}
	nblk := in / qBlk4
	qt := &q4Tensor{out: out, in: in, nblk: nblk, d: make([]float32, out*nblk), q: make([]byte, out*nblk*(qBlk4/2))}
	parFor(out, currentWorkerCount(), func(lo, hi int) {
		blk := make([]float32, qBlk4)
		for o := lo; o < hi; o++ {
			for b := 0; b < nblk; b++ {
				off := o*in + b*qBlk4
				qt.d[o*nblk+b] = quantizeQ4Block(qt.q[o*nblk*(qBlk4/2)+b*(qBlk4/2):], w[off:off+qBlk4])
			}
			_ = blk
		}
	})
	return qt
}

func q4MatRows(qt *q4Tensor, x []float32) []float32 {
	y := make([]float32, qt.out)
	q4MatRowsInto(qt, x, y)
	return y
}

func q4MatRowsInto(qt *q4Tensor, x, y []float32) {
	y = y[:qt.out]
	parForRange(qt.out, qt.out*qt.in, func(lo, hi int) { q4MatRowsRange(qt, x, y, lo, hi) })
}

func q4MatRowsRange(qt *q4Tensor, x, y []float32, lo, hi int) {
	blk := make([]float32, qBlk4)
	nblk := qt.nblk
	half := qBlk4 / 2
	for o := lo; o < hi; o++ {
		qrow := qt.q[o*nblk*half:]
		drow := qt.d[o*nblk:]
		var s0, s1, s2, s3 float32
		for b := 0; b < nblk; b++ {
			dequantQ4Block(blk, drow[b], qrow[b*half:])
			xs := x[b*qBlk4:]
			s0 += blk[0]*xs[0] + blk[1]*xs[1] + blk[2]*xs[2] + blk[3]*xs[3]
			s1 += blk[4]*xs[4] + blk[5]*xs[5] + blk[6]*xs[6] + blk[7]*xs[7]
			s2 += blk[8]*xs[8] + blk[9]*xs[9] + blk[10]*xs[10] + blk[11]*xs[11]
			s3 += blk[12]*xs[12] + blk[13]*xs[13] + blk[14]*xs[14] + blk[15]*xs[15]
			s0 += blk[16]*xs[16] + blk[17]*xs[17] + blk[18]*xs[18] + blk[19]*xs[19]
			s1 += blk[20]*xs[20] + blk[21]*xs[21] + blk[22]*xs[22] + blk[23]*xs[23]
			s2 += blk[24]*xs[24] + blk[25]*xs[25] + blk[26]*xs[26] + blk[27]*xs[27]
			s3 += blk[28]*xs[28] + blk[29]*xs[29] + blk[30]*xs[30] + blk[31]*xs[31]
		}
		y[o] = ((s0 + s1) + (s2 + s3))
	}
}

func quantizeQ4FromQ8(q8 *q8Tensor) *q4Tensor {
	out, in, nblk := q8.out, q8.in, q8.nblk
	qt := &q4Tensor{out: out, in: in, nblk: nblk, d: make([]float32, out*nblk), q: make([]byte, out*nblk*(qBlk4/2))}
	half := qBlk4 / 2
	parFor(out, currentWorkerCount(), func(lo, hi int) {
		blk := make([]float32, qBlk4)
		for o := lo; o < hi; o++ {
			for b := 0; b < nblk; b++ {
				db := q8.d[o*nblk+b]
				qb := q8.q[o*in+b*qBlk : o*in+b*qBlk+qBlk]
				for i := 0; i < qBlk4; i++ {
					blk[i] = float32(qb[i]) * db
				}
				qt.d[o*nblk+b] = quantizeQ4Block(qt.q[o*nblk*half+b*half:], blk)
			}
		}
	})
	return qt
}

func (m *Model) QuantizeQ4() {
	if m.q4w != nil {
		return
	}
	qm := make(map[string]*q4Tensor)
	add := func(name string) *q4Tensor {
		if meta, ok := m.manifest[name]; ok && len(meta.Shape) == 2 {
			qt := quantizeQ4(m.tensor(name), meta.Shape[0], meta.Shape[1])
			qm[name] = qt
			return qt
		}
		if q8, ok := m.q8w[name]; ok {
			res := quantizeQ4FromQ8(q8)
			qm[name] = res
			delete(m.q8w, name) // free the Q8_0 copy now that its int4 twin exists (lean q4-only mode)
			return res
		}
		panic("model: QuantizeQ4 missing tensor " + name)
	}
	for l := 0; l < m.Cfg.NumLayers; l++ {
		p := func(s string) string { return layerName(l, s) }
		if m.Cfg.isLinearAttnLayer(l) {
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
		} else if m.Cfg.DenseMLP {
			add(p("mlp.gate_proj.weight"))
			add(p("mlp.down_proj.weight"))
		} else {
			add(p("mlp.gate_proj.weight"))
			add(p("mlp.up_proj.weight"))
			add(p("mlp.down_proj.weight"))
		}
		runtime.GC()
	}
	headKey := m.headName()
	add(headKey)
	runtime.GC()
	m.q4head = qm[headKey] // pinned; headQ4 reads this pointer, never re-resolves the name
	m.q4w = qm
}

// q4 returns the prebuilt int4 tensor for a name (QuantizeQ4 must have run).
func (m *Model) q4(name string) *q4Tensor {
	qt, ok := m.q4w[name]
	if !ok {
		panic("model: int4 tensor not built: " + name + " (call Model.QuantizeQ4)")
	}
	return qt
}

type q4Kernel struct{ m *Model }

func (k q4Kernel) prep(x []float32) any { return x }

func (k q4Kernel) mul(name string, x any, out, in int) []float32 {
	return q4MatRows(k.m.q4(name), x.([]float32))
}

type sessionQ4Kernel struct{ s *Session }

func (k sessionQ4Kernel) prep(x []float32) any { return x }

func (k sessionQ4Kernel) mul(name string, x any, out, in int) []float32 {
	k.s.admitHostStage(HostStageHostMatmul)
	return q4MatRows(k.s.M.q4(name), x.([]float32))
}

// headQ4 applies the resident int4 LM head to a post-final-norm hidden vector.
func (s *Session) headQ4(xf []float32) []float32 {
	y, t := s.headLogitsBuf()
	qt := s.M.q4head
	if qt == nil {
		qt = s.M.q4(s.M.headName()) // fallback when q4w was built without freeing q8w
	}
	q4MatRowsInto(qt, xf, y)
	logitScaleInPlace(y, s.M.Cfg)
	s.phaseEnd("lm_head_q4", t)
	return y
}
