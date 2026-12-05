package model

import "fmt"

type KimiK31ForwardParams struct {
	Hidden    int
	RMSEps    float32
	AttnNorm  [][]float32
	FinalNorm []float32
	KDA       []*KimiK31KDAParams
	DSA       []*KimiK31DSAParams
	PostNorm  [][]float32
	Moe       []*KimiK31MoEParams
}

type KimiK31ForwardState struct {
	KDA map[int]*GLM5NextKDALayerState
	DSA map[int]*KimiK31DSALayerState
}

func NewKimiK31ForwardState(cfg Config, p *KimiK31ForwardParams, capacity int) (*KimiK31ForwardState, error) {
	if p == nil {
		return nil, fmt.Errorf("model: kimi-k31 forward: nil params")
	}
	if cfg.NumLayers <= 0 || p.Hidden <= 0 {
		return nil, fmt.Errorf("model: kimi-k31 forward: bad geometry (layers=%d hidden=%d)", cfg.NumLayers, p.Hidden)
	}
	if len(p.AttnNorm) != cfg.NumLayers {
		return nil, fmt.Errorf("model: kimi-k31 forward: AttnNorm has %d layers, want %d", len(p.AttnNorm), cfg.NumLayers)
	}
	if capacity < 1 {
		capacity = 1
	}
	st := &KimiK31ForwardState{
		KDA: make(map[int]*GLM5NextKDALayerState),
		DSA: make(map[int]*KimiK31DSALayerState),
	}
	for l := 0; l < cfg.NumLayers; l++ {
		kda := l < len(p.KDA) && p.KDA[l] != nil
		dsa := l < len(p.DSA) && p.DSA[l] != nil
		switch {
		case cfg.IsKimiK31KDALayer(l):
			if !kda {
				return nil, fmt.Errorf("model: kimi-k31 forward: layer %d is KDA but has no KDA params", l)
			}
			st.KDA[l] = NewGLM5NextKDALayerState(p.KDA[l].NumHeads, p.KDA[l].HeadDim, p.KDA[l].ConvKernel)
		case cfg.IsKimiK31DSALayer(l):
			if !dsa {
				return nil, fmt.Errorf("model: kimi-k31 forward: layer %d is DSA but has no DSA params", l)
			}
			dp := p.DSA[l]
			st.DSA[l] = NewKimiK31DSALayerState(capacity, dp.KVLoRA+dp.QkRope, dp.IdxDim)
		default:
			return nil, fmt.Errorf("model: kimi-k31 forward: layer %d carries no kda/dsa layer_types token", l)
		}
	}
	return st, nil
}

func ForwardKimiK31Token(cfg Config, p *KimiK31ForwardParams, st *KimiK31ForwardState, x []float32) []float32 {
	if p == nil || st == nil {
		panic("model: kimi-k31 forward: nil params or state")
	}
	if len(x) != p.Hidden {
		panic(fmt.Sprintf("model: kimi-k31 forward: input length %d != Hidden %d", len(x), p.Hidden))
	}
	cur := append([]float32(nil), x...)
	xn := make([]float32, p.Hidden)
	for l := 0; l < cfg.NumLayers; l++ {
		rmsnormInto(xn, cur, p.AttnNorm[l], p.RMSEps)
		var attn []float32
		switch {
		case cfg.IsKimiK31KDALayer(l):
			attn = ForwardKimiK31KDAStep(st.KDA[l], p.KDA[l], xn)
		case cfg.IsKimiK31DSALayer(l):
			attn = ForwardKimiK31DSAStep(st.DSA[l], p.DSA[l], xn)
		default:
			panic(fmt.Sprintf("model: kimi-k31 forward: layer %d carries no kda/dsa layer_types token", l))
		}
		for i := range cur {
			cur[i] += attn[i]
		}
		hasPost, hasMoE := l < len(p.PostNorm) && p.PostNorm[l] != nil, l < len(p.Moe) && p.Moe[l] != nil
		switch {
		case hasPost && hasMoE:
			rmsnormInto(xn, cur, p.PostNorm[l], p.RMSEps)
			ffn := ForwardKimiK31MoEToken(p.Moe[l], xn)
			for i := range cur {
				cur[i] += ffn[i]
			}
		case hasPost || hasMoE:
			panic(fmt.Sprintf("model: kimi-k31 forward: layer %d has post-norm=%v moe=%v; both or neither", l, hasPost, hasMoE))
		}
	}
	if p.FinalNorm != nil {
		out := make([]float32, p.Hidden)
		rmsnormInto(out, cur, p.FinalNorm, p.RMSEps)
		return out
	}
	return cur
}

func RunKimiK31Forward(cfg Config, p *KimiK31ForwardParams, st *KimiK31ForwardState, xSeq []float32, T int) []float32 {
	if p == nil {
		panic("model: kimi-k31 forward: nil params")
	}
	if len(xSeq) != T*p.Hidden {
		panic(fmt.Sprintf("model: kimi-k31 forward: xSeq length %d != T*Hidden %d", len(xSeq), T*p.Hidden))
	}
	out := make([]float32, T*p.Hidden)
	for t := 0; t < T; t++ {
		o := ForwardKimiK31Token(cfg, p, st, xSeq[t*p.Hidden:(t+1)*p.Hidden])
		copy(out[t*p.Hidden:(t+1)*p.Hidden], o)
	}
	return out
}
