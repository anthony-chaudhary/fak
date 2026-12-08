package model

import (
	"fmt"

	"github.com/anthony-chaudhary/fak/internal/model/ffn"
)

// Adapted from llama.cpp src/models/ergo.cpp (MIT): resid-gated sandwich norms, sigmoid-routed ReLU^2 MoE.
const (
	ergoAttnResidScale = "attn_residual_scale.weight"
	ergoFFNResidScale  = "ffn_residual_scale.weight"

	ErgoRouterBiasSuffix       = "mlp.gate.e_score_correction_bias"
	ErgoExpertOutputNormSuffix = "mlp.experts_output_norm.weight"
	ErgoSharedOutputNormSuffix = "mlp.shared_experts_output_norm.weight"
)

func ErgoNoPELayers(layerTypes []string) []bool {
	out := make([]bool, len(layerTypes))
	for l, t := range layerTypes {
		out[l] = t == "full_attention"
	}
	return out
}

func (c Config) layerIsNoPE(l int) bool {
	return l >= 0 && l < len(c.NoPELayers) && c.NoPELayers[l]
}

func (c Config) ergoRoutedScale() float32 {
	if c.MoERoutedScalingFactor > 0 {
		return float32(c.MoERoutedScalingFactor)
	}
	if c.RoutedScalingFactor > 0 {
		return float32(c.RoutedScalingFactor)
	}
	return ErgoDefaultRoutedScalingFactor
}

func (c Config) ergoDenseIntermediate() int {
	if c.FirstDenseIntermediateSize > 0 {
		return c.FirstDenseIntermediateSize
	}
	return c.IntermediateSize
}

func (c Config) ergoSharedIntermediate() int {
	if c.SharedIntermediateSize > 0 {
		return c.SharedIntermediateSize
	}
	return c.expertIntermediate()
}

func (m *Model) ergoResidScale(layer int, suffix string) []float32 {
	if !m.Cfg.IsErgo() {
		return nil
	}
	return m.tensorOptional(layerName(layer, suffix))
}

func addResidual(x, out, residScale []float32) {
	if residScale == nil {
		for i := range x {
			x[i] += out[i]
		}
		return
	}
	for i := range x {
		x[i] = x[i]*residScale[i] + out[i]
	}
}

func (m *Model) ergoFFNForLayer(layer int) ffnKind {
	if m.hasWeight(routerName(layer)) {
		return ergoMoEFFN{}
	}
	return ergoDenseFFN{}
}

func ergoReLU2(mat matKernel, upName, downName string, xn any, inter, hidden int) []float32 {
	up := mat.mul(upName, xn, inter, hidden)
	out, err := ffn.NonGatedReLU2(up, func(act []float32) ([]float32, error) {
		return mat.mul(downName, mat.prep(act), hidden, inter), nil
	})
	if err != nil {
		panic(fmt.Sprintf("model: ergo relu2 %s: %v", upName, err))
	}
	return out
}

type ergoDenseFFN struct{}

func (ergoDenseFFN) apply(m *Model, layer int, xn any, mat matKernel) []float32 {
	cfg := m.Cfg
	return ergoReLU2(mat, layerName(layer, "mlp.up_proj.weight"), layerName(layer, "mlp.down_proj.weight"),
		xn, cfg.ergoDenseIntermediate(), cfg.HiddenSize)
}

func ergoRoute(m *Model, layer int, xn any, mat matKernel) []routePick {
	cfg := m.Cfg
	logits := mat.mul(routerName(layer), xn, cfg.NumExperts, cfg.HiddenSize)
	bias := m.tensorOptional(layerName(layer, ErgoRouterBiasSuffix))
	res, err := ErgoSigmoidTopKRouteLogits(logits, bias, cfg.NumExpertsPerTok, cfg.ergoRoutedScale())
	if err != nil {
		panic(fmt.Sprintf("model: ergo route layer %d: %v", layer, err))
	}
	picks := make([]routePick, len(res.ExpertIndices))
	for i, e := range res.ExpertIndices {
		picks[i] = routePick{expert: e, weight: res.Weights[i]}
	}
	m.emitExpertRoute(layer, picks)
	m.emitRouteObserved(layer, picks)
	return picks
}

func ergoLRUFor(mat matKernel, xn any) (*ergoExpertLRU, []float32, bool) {
	if k, split := mat.(splitKernel); split {
		if s := ergoKernelSession(k.device); s != nil && s.ergoLRU != nil {
			s.ergoLRU.noteFallback("cpu-offload split expert kernel")
		}
		return nil, nil, false
	}
	lru := ergoKernelSession(mat).ergoExpertLRU()
	if lru == nil {
		return nil, nil, false
	}
	x, ok := xn.([]float32)
	if !ok {
		lru.noteFallback(fmt.Sprintf("%T activations", xn))
		return nil, nil, false
	}
	return lru, x, true
}

type ergoMoEFFN struct{}

func (ergoMoEFFN) apply(m *Model, layer int, xn any, mat matKernel) []float32 {
	cfg := m.Cfg
	H := cfg.HiddenSize
	I := cfg.expertIntermediate()
	eps := float32(cfg.RMSNormEps)
	picks := ergoRoute(m, layer, xn, mat)
	expertNorms := m.tensorOptional(layerName(layer, ErgoExpertOutputNormSuffix))
	if expertNorms != nil && len(expertNorms) < cfg.NumExperts*H {
		panic(fmt.Sprintf("model: ergo layer %d expert output norm has %d values, want %d", layer, len(expertNorms), cfg.NumExperts*H))
	}
	var delta []float32
	if lru, x, ok := ergoLRUFor(mat, xn); ok {
		delta = lru.routedDelta(m, layer, picks, x)
	} else {
		prefetchActivatedExperts(m, layer, picks, mat)
		delta = make([]float32, H)
		for _, pk := range picks {
			out := ergoReLU2(mat, expertName(layer, pk.expert, "up_proj.weight"), expertName(layer, pk.expert, "down_proj.weight"), xn, I, H)
			if expertNorms != nil {
				out = rmsnorm(out, expertNorms[pk.expert*H:(pk.expert+1)*H], eps)
			}
			_ = ffn.AddScaled(delta, out, pk.weight)
		}
	}

	sharedUp := layerName(layer, "mlp.shared_experts.up_proj.weight")
	if m.hasWeight(sharedUp) {
		shared := ergoReLU2(mat, sharedUp, layerName(layer, "mlp.shared_experts.down_proj.weight"), xn, cfg.ergoSharedIntermediate(), H)
		if w := m.tensorOptional(layerName(layer, ErgoSharedOutputNormSuffix)); w != nil {
			shared = rmsnorm(shared, w, eps)
		}
		for i := range delta {
			delta[i] += shared[i]
		}
	}
	return delta
}
