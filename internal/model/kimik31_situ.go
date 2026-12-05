package model

import "math"

func situGateOut(gate, beta float32) float32 {
	g64 := float64(gate)
	b64 := float64(beta)
	softcap := b64 * math.Tanh(g64/b64)
	sig := 1.0 / (1.0 + math.Exp(-g64))
	return float32(softcap * sig)
}

func situUpOut(up, linearBeta float32) float32 {
	if linearBeta <= 0 {
		return up
	}
	return float32(float64(linearBeta) * math.Tanh(float64(up)/float64(linearBeta)))
}

func SituAndMul(gate, up []float32, beta, linearBeta float32) []float32 {
	if len(gate) == 0 || len(gate) != len(up) {
		panic("model: kimi-k31 situ: gate and up must be nonempty and of equal length")
	}
	if beta <= 0 {
		panic("model: kimi-k31 situ: beta must be > 0")
	}
	for i := range gate {
		gate[i] = situGateOut(gate[i], beta) * situUpOut(up[i], linearBeta)
	}
	return gate
}

func (c Config) usesSituActivation() bool {
	return c.HiddenAct == "situ"
}
