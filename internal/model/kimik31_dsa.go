package model

import (
	"errors"
	"fmt"
	"sort"
	"strconv"
)

type KimiK31DSALayerState struct {
	LatentDim int       // kv_lora_rank + qk_rope (576 for K3.1)
	IdxDim    int       // indexer key dim (128 for K3.1)
	Latent    []float32 // [nCells x LatentDim]
	IndexK    []float32 // [nCells x IdxDim]
}

func NewKimiK31DSALayerState(capacity, latentDim, idxDim int) *KimiK31DSALayerState {
	if capacity < 0 {
		capacity = 0
	}
	return &KimiK31DSALayerState{
		LatentDim: latentDim,
		IdxDim:    idxDim,
		Latent:    make([]float32, 0, capacity*latentDim),
		IndexK:    make([]float32, 0, capacity*idxDim),
	}
}

func (s *KimiK31DSALayerState) Append(latent, indexK []float32) {
	if len(latent) != s.LatentDim || len(indexK) != s.IdxDim {
		panic(fmt.Sprintf("model: kimik31 dsa state append: row lengths (%d,%d) != dims (%d,%d)",
			len(latent), len(indexK), s.LatentDim, s.IdxDim))
	}
	s.Latent = append(s.Latent, latent...)
	s.IndexK = append(s.IndexK, indexK...)
}

// Len is the number of cached cells.
func (s *KimiK31DSALayerState) Len() int { return len(s.Latent) / s.LatentDim }

// Reset drops all cells (the backing arrays keep their capacity).
func (s *KimiK31DSALayerState) Reset() {
	s.Latent = s.Latent[:0]
	s.IndexK = s.IndexK[:0]
}

// Clone returns a deep copy of the state.
func (s *KimiK31DSALayerState) Clone() *KimiK31DSALayerState {
	if s == nil {
		return nil
	}
	return &KimiK31DSALayerState{
		LatentDim: s.LatentDim,
		IdxDim:    s.IdxDim,
		Latent:    append([]float32(nil), s.Latent...),
		IndexK:    append([]float32(nil), s.IndexK...),
	}
}

// ByteSize is the live byte count of the two cell arrays.
func (s *KimiK31DSALayerState) ByteSize() int64 {
	return int64(len(s.Latent)+len(s.IndexK)) * 4
}

type KimiK31DSAWeightNames struct {
	QaProj, QaNorm, QbProj string
	KvAProj, KvANorm       string
	KvBCombined            string
	KBProj, VBProj         string
	OGate                  string // optional (TENSOR_NOT_REQUIRED)
	OProj                  string
	IdxQb, IdxK, IdxProj   string
	IdxKNormW, IdxKNormB   string
}

func KimiK31DSAWeightNamesFor(layer int) KimiK31DSAWeightNames {
	p := "model.layers." + strconv.Itoa(layer) + ".self_attn."
	return KimiK31DSAWeightNames{
		QaProj:      p + "q_a_proj.weight",
		QaNorm:      p + "q_a_layernorm.weight",
		QbProj:      p + "q_b_proj.weight",
		KvAProj:     p + "kv_a_proj_with_mqa.weight",
		KvANorm:     p + "kv_a_layernorm.weight",
		KvBCombined: p + "kv_b_proj.weight",
		KBProj:      p + "k_b_proj.weight",
		VBProj:      p + "v_b_proj.weight",
		OGate:       p + "o_gate.weight",
		OProj:       p + "o_proj.weight",
		IdxQb:       p + "indexer.wq_b.weight",
		IdxK:        p + "indexer.wk.weight",
		IdxProj:     p + "indexer.weights_proj.weight",
		IdxKNormW:   p + "indexer.k_norm.weight",
		IdxKNormB:   p + "indexer.k_norm.bias",
	}
}

type KimiK31DSAParams struct {
	NumHeads, QLoRA, KVLoRA, QkNope, QkRope, VDim, Hidden int
	IdxHeads, IdxDim, TopK                                int
	RMSEps, IdxEps                                        float32

	WQa       []float32 // [QLoRA x Hidden]
	WQaNorm   []float32 // [QLoRA]
	WQb       []float32 // [NumHeads*(QkNope+QkRope) x QLoRA]
	WKvA      []float32 // [(KVLoRA+QkRope) x Hidden]
	WKvANorm  []float32 // [KVLoRA]
	WKb       []float32 // [NumHeads*QkNope x KVLoRA]
	WVb       []float32 // [NumHeads*VDim x KVLoRA]
	WO        []float32 // [Hidden x NumHeads*VDim]
	WGate     []float32 // [NumHeads*VDim x Hidden]; nil/empty = no output gate
	WIdxQ     []float32 // [IdxHeads*IdxDim x QLoRA]
	WIdxK     []float32 // [IdxDim x Hidden]
	WIdxProj  []float32 // [IdxHeads x Hidden]
	IdxKNormW []float32 // [IdxDim]
	IdxKNormB []float32 // [IdxDim]
}

var ErrKimiK31DSAParamShape = errors.New("model: kimi-k31 DSA param shape mismatch")

func ValidateKimiK31DSAParams(p *KimiK31DSAParams) error {
	if p == nil {
		return fmt.Errorf("%w: nil params", ErrKimiK31DSAParamShape)
	}
	if p.NumHeads <= 0 || p.QLoRA <= 0 || p.KVLoRA <= 0 || p.QkNope <= 0 ||
		p.QkRope <= 0 || p.VDim <= 0 || p.Hidden <= 0 ||
		p.IdxHeads <= 0 || p.IdxDim <= 0 || p.TopK <= 0 {
		return fmt.Errorf("%w: bad geometry (heads=%d qlora=%d kvlora=%d nope=%d rope=%d vdim=%d hidden=%d idxheads=%d idxdim=%d topk=%d)",
			ErrKimiK31DSAParamShape, p.NumHeads, p.QLoRA, p.KVLoRA, p.QkNope,
			p.QkRope, p.VDim, p.Hidden, p.IdxHeads, p.IdxDim, p.TopK)
	}
	if p.RMSEps <= 0 {
		return fmt.Errorf("%w: RMSEps %v must be > 0", ErrKimiK31DSAParamShape, p.RMSEps)
	}
	if p.IdxEps <= 0 {
		return fmt.Errorf("%w: IdxEps %v must be > 0", ErrKimiK31DSAParamShape, p.IdxEps)
	}
	headK := p.QkNope + p.QkRope
	if len(p.WQa) != p.QLoRA*p.Hidden {
		return fmt.Errorf("%w: WQa len %d != qlora*hidden %d", ErrKimiK31DSAParamShape, len(p.WQa), p.QLoRA*p.Hidden)
	}
	if len(p.WQaNorm) != p.QLoRA {
		return fmt.Errorf("%w: WQaNorm len %d != qlora %d", ErrKimiK31DSAParamShape, len(p.WQaNorm), p.QLoRA)
	}
	if len(p.WQb) != p.NumHeads*headK*p.QLoRA {
		return fmt.Errorf("%w: WQb len %d != numHeads*headK*qlora %d", ErrKimiK31DSAParamShape, len(p.WQb), p.NumHeads*headK*p.QLoRA)
	}
	if len(p.WKvA) != (p.KVLoRA+p.QkRope)*p.Hidden {
		return fmt.Errorf("%w: WKvA len %d != (kvlora+rope)*hidden %d", ErrKimiK31DSAParamShape, len(p.WKvA), (p.KVLoRA+p.QkRope)*p.Hidden)
	}
	if len(p.WKvANorm) != p.KVLoRA {
		return fmt.Errorf("%w: WKvANorm len %d != kvlora %d", ErrKimiK31DSAParamShape, len(p.WKvANorm), p.KVLoRA)
	}
	if len(p.WKb) != p.NumHeads*p.QkNope*p.KVLoRA {
		return fmt.Errorf("%w: WKb len %d != numHeads*nope*kvlora %d", ErrKimiK31DSAParamShape, len(p.WKb), p.NumHeads*p.QkNope*p.KVLoRA)
	}
	if len(p.WVb) != p.NumHeads*p.VDim*p.KVLoRA {
		return fmt.Errorf("%w: WVb len %d != numHeads*vdim*kvlora %d", ErrKimiK31DSAParamShape, len(p.WVb), p.NumHeads*p.VDim*p.KVLoRA)
	}
	if len(p.WO) != p.Hidden*p.NumHeads*p.VDim {
		return fmt.Errorf("%w: WO len %d != hidden*numHeads*vdim %d", ErrKimiK31DSAParamShape, len(p.WO), p.Hidden*p.NumHeads*p.VDim)
	}
	if len(p.WIdxQ) != p.IdxHeads*p.IdxDim*p.QLoRA {
		return fmt.Errorf("%w: WIdxQ len %d != idxHeads*idxdim*qlora %d", ErrKimiK31DSAParamShape, len(p.WIdxQ), p.IdxHeads*p.IdxDim*p.QLoRA)
	}
	if len(p.WIdxK) != p.IdxDim*p.Hidden {
		return fmt.Errorf("%w: WIdxK len %d != idxdim*hidden %d", ErrKimiK31DSAParamShape, len(p.WIdxK), p.IdxDim*p.Hidden)
	}
	if len(p.WIdxProj) != p.IdxHeads*p.Hidden {
		return fmt.Errorf("%w: WIdxProj len %d != idxHeads*hidden %d", ErrKimiK31DSAParamShape, len(p.WIdxProj), p.IdxHeads*p.Hidden)
	}
	if len(p.IdxKNormW) != p.IdxDim {
		return fmt.Errorf("%w: IdxKNormW len %d != idxdim %d", ErrKimiK31DSAParamShape, len(p.IdxKNormW), p.IdxDim)
	}
	if len(p.IdxKNormB) != p.IdxDim {
		return fmt.Errorf("%w: IdxKNormB len %d != idxdim %d", ErrKimiK31DSAParamShape, len(p.IdxKNormB), p.IdxDim)
	}
	if p.WGate != nil && len(p.WGate) != p.NumHeads*p.VDim*p.Hidden {
		return fmt.Errorf("%w: WGate len %d != numHeads*vDim*hidden %d",
			ErrKimiK31DSAParamShape, len(p.WGate), p.NumHeads*p.VDim*p.Hidden)
	}
	return nil
}

func SelectKimiK31DSATopK(scores []float32, topK int) []int {
	n := len(scores)
	if n == 0 || topK <= 0 {
		return nil
	}
	k := topK
	if k > n {
		k = n
	}
	idx := make([]int, n)
	for i := range idx {
		idx[i] = i
	}
	sort.SliceStable(idx, func(a, b int) bool {
		sa, sb := scores[idx[a]], scores[idx[b]]
		if sa != sb { // NaN compares unequal to everything: it sorts to the end.
			return sa > sb
		}
		return idx[a] < idx[b]
	})
	sel := make([]int, k)
	copy(sel, idx[:k])
	sort.Ints(sel)
	return sel
}
