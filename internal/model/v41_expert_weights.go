package model

import (
	"fmt"
)

func (m *Model) v41ExpertF32(l int, leaf string) ([]float32, error) {
	name := layerName(l, leaf)
	if w, ok := m.residentF32Mat(name); ok {
		return w, nil
	}
	if m.expertCheckpoint.Has(name) {
		ew, err := m.expertCheckpoint.fault(name)
		if err != nil {
			return nil, v41StageErr(v41StageMoE, l,
				fmt.Errorf("%w: tensor %s: %w", ErrV41ForwardStage, name, err))
		}
		w, err := expertWeightF32(ew)
		if err != nil {
			return nil, v41StageErr(v41StageMoE, l,
				fmt.Errorf("%w: tensor %s: %v", ErrV41ForwardStage, name, err))
		}
		if w != nil {
			return w, nil
		}
	}
	return nil, v41StageErr(v41StageMoE, l,
		fmt.Errorf("%w: missing tensor %s", ErrV41ForwardStage, name))
}

func expertWeightF32(w expertWeight) ([]float32, error) {
	if w.q4 != nil {
		qt := w.q4
		raw, err := qt.materializeRaw()
		if err != nil {
			return nil, err
		}
		rowBytes := qt.nblk * q4kBlockBytes
		out := make([]float32, qt.out*qt.in)
		for o := 0; o < qt.out; o++ {
			row := raw[o*rowBytes : (o+1)*rowBytes]
			for j := 0; j < qt.nblk; j++ {
				q4kDequantSuperBlock(out[o*qt.in+j*qkK:], row[j*q4kBlockBytes:(j+1)*q4kBlockBytes])
			}
		}
		return out, nil
	}
	if w.kq != nil {
		qt := w.kq
		qt.ensureRawCPU("routed-expert tier read")
		bb := qt.kind.blockBytes()
		rowBytes := qt.rowBytes()
		out := make([]float32, qt.out*qt.in)
		for b := 0; b < qt.out; b++ {
			row := qt.raw[b*rowBytes : (b+1)*rowBytes]
			for j := 0; j < qt.nblk; j++ {
				kQuantDequantSuperBlock(out[b*qt.in+j*qt.kind.blockWeights():b*qt.in+(j+1)*qt.kind.blockWeights()], row[j*bb:(j+1)*bb], qt.kind)
			}
		}
		return out, nil
	}
	return nil, nil
}

func expertWeightF32Into(w expertWeight, dst []float32) ([]float32, error) {
	grow := func(n int) []float32 {
		if cap(dst) < n {
			return make([]float32, n)
		}
		return dst[:n]
	}
	if w.q4 != nil {
		qt := w.q4
		raw, err := qt.materializeRaw()
		if err != nil {
			return nil, err
		}
		rowBytes := qt.nblk * q4kBlockBytes
		out := grow(qt.out * qt.in)
		for o := 0; o < qt.out; o++ {
			row := raw[o*rowBytes : (o+1)*rowBytes]
			for j := 0; j < qt.nblk; j++ {
				q4kDequantSuperBlock(out[o*qt.in+j*qkK:], row[j*q4kBlockBytes:(j+1)*q4kBlockBytes])
			}
		}
		return out, nil
	}
	if w.kq != nil {
		qt := w.kq
		qt.ensureRawCPU("routed-expert tier read")
		bb := qt.kind.blockBytes()
		rowBytes := qt.rowBytes()
		out := grow(qt.out * qt.in)
		for b := 0; b < qt.out; b++ {
			row := qt.raw[b*rowBytes : (b+1)*rowBytes]
			for j := 0; j < qt.nblk; j++ {
				kQuantDequantSuperBlock(out[b*qt.in+j*qt.kind.blockWeights():b*qt.in+(j+1)*qt.kind.blockWeights()], row[j*bb:(j+1)*bb], qt.kind)
			}
		}
		return out, nil
	}
	return nil, nil
}

func (m *Model) v41ExpertTripleInto(l int, stem string, scratch *v41ProjScratch, retain bool) (w1, w3, w2 []float32, err error) {
	return m.v41ExpertTripleIntoFault(l, stem, scratch, retain, nil)
}

func (m *Model) v41ExpertTripleIntoFault(l int, stem string, scratch *v41ProjScratch, retain bool, fault func(string) (expertWeight, error)) (w1, w3, w2 []float32, err error) {
	names := m.v41ExpertStemNames(l, stem)
	for i, name := range names {
		if w, ok := scratch.v41LayerCacheGet(name); ok {
			m.v41NoteExpertResidentHit()
			switch i {
			case 0:
				w1 = w
			case 1:
				w3 = w
			case 2:
				w2 = w
			}
			continue
		}
		var dst []float32
		switch i {
		case 0:
			dst = scratch.exp1
		case 1:
			dst = scratch.exp3
		case 2:
			dst = scratch.exp2
		}
		w, rerr := m.v41ExpertF32IntoNamedFault(l, name, dst, fault)
		if rerr != nil {
			return nil, nil, nil, v41StageErr(v41StageMoE, l, rerr)
		}
		switch i {
		case 0:
			scratch.exp1 = w
			w1 = w
		case 1:
			scratch.exp3 = w
			w3 = w
		case 2:
			scratch.exp2 = w
			w2 = w
		}
	}
	if retain {
		m.v41CacheExpertNames(names, scratch, w1, w3, w2)
		v41NoteExpertTripleRetention()
	}
	return w1, w3, w2, nil
}

func (m *Model) hostExpertDown(l int, stem string, scratch *v41ProjScratch) ([]float32, error) {
	names := m.v41ExpertStemNames(l, stem)
	if w, ok := scratch.v41LayerCacheGet(names[2]); ok {
		m.v41NoteExpertResidentHit()
		return w, nil
	}
	w, rerr := m.v41ExpertF32IntoNamed(l, names[2], scratch.exp2)
	if rerr != nil {
		return nil, v41StageErr(v41StageMoE, l, rerr)
	}
	scratch.exp2 = w
	m.v41CacheExpertNames(names, scratch, nil, nil, w)
	return w, nil
}

func (m *Model) v41CacheExpertTriple(l int, stem string, scratch *v41ProjScratch, w1, w3, w2 []float32) {
	for i, w := range [][]float32{w1, w3, w2} {
		if len(w) == 0 {
			continue
		}
		leaf := [3]string{".w1.weight", ".w3.weight", ".w2.weight"}[i]
		m.v41CacheExpertWeight(layerName(l, stem+leaf), scratch, w)
	}
}

func (m *Model) v41CacheExpertNames(names [3]string, scratch *v41ProjScratch, w1, w3, w2 []float32) {
	for i, w := range [3][]float32{w1, w3, w2} {
		if len(w) != 0 {
			m.v41CacheExpertWeight(names[i], scratch, w)
		}
	}
}

func (m *Model) v41CacheExpertWeight(name string, scratch *v41ProjScratch, w []float32) {
	if _, ok := scratch.v41LayerCacheGet(name); ok {
		return
	}
	if scratch == nil || scratch.expertLayerCacheBytes <= 0 {
		return
	}
	cp := make([]float32, len(w))
	copy(cp, w)
	scratch.v41LayerCachePut(name, cp)
}

func (m *Model) v41ExpertF32Into(l int, leaf string, dst []float32) ([]float32, error) {
	return m.v41ExpertF32IntoNamed(l, layerName(l, leaf), dst)
}

func (m *Model) v41ExpertF32IntoNamed(l int, name string, dst []float32) ([]float32, error) {
	return m.v41ExpertF32IntoNamedFault(l, name, dst, nil)
}

func (m *Model) v41ExpertF32IntoNamedFault(l int, name string, dst []float32, fault func(string) (expertWeight, error)) ([]float32, error) {
	if w, ok := m.residentF32Mat(name); ok {
		m.v41NoteExpertResidentHit()
		return append(dst[:0], w...), nil
	}
	if m.expertCheckpoint.Has(name) {
		doorOpen := m.v41NowNanos()
		if fault == nil {
			fault = m.expertCheckpoint.fault
		}
		ew, err := fault(name)
		if err != nil {
			return nil, v41StageErr(v41StageMoE, l,
				fmt.Errorf("%w: tensor %s: %w", ErrV41ForwardStage, name, err))
		}
		if doorOpen != 0 {
			m.v41NoteExpertFaultDoorNanos(m.v41NowNanos() - doorOpen)
		}
		faultedBytes := faultedRawBytes(ew)
		dequantOpen := m.v41NowNanos()
		w, err := expertWeightF32Into(ew, dst)
		if err != nil {
			return nil, v41StageErr(v41StageMoE, l,
				fmt.Errorf("%w: tensor %s: %v", ErrV41ForwardStage, name, err))
		}
		if dequantOpen != 0 {
			m.v41NoteExpertDequantNanos(m.v41NowNanos() - dequantOpen)
		}
		if w != nil {
			m.v41NoteExpertTierFault(faultedBytes, int64(len(w))*4)
			return w, nil
		}
	}
	return nil, v41StageErr(v41StageMoE, l,
		fmt.Errorf("%w: missing tensor %s", ErrV41ForwardStage, name))
}

func faultedRawBytes(w expertWeight) int64 {
	if w.q4 != nil {
		return int64(len(w.q4.raw))
	}
	if w.kq != nil {
		return int64(len(w.kq.raw))
	}
	return 0
}
