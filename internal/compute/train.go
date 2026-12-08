package compute

type AdamWConfig struct {
	LR          float32
	Beta1       float32
	Beta2       float32
	Eps         float32
	WeightDecay float32
	GradClip    float32
	Step        int
}

type ChunkedCEConfig struct {
	ChunkSize   int
	IgnoreIndex int
}

type TrainBackend interface {
	MatMulTransposeA(a, b Tensor, m, k, n int) Tensor
	MatMulTransposeB(a, b Tensor, m, k, n int) Tensor
	RMSNormBackward(dy, x, weight Tensor, eps float32) (dx, dweight Tensor)
	RoPEBackward(dy Tensor, pos, nHeads, headDim int, theta float64) Tensor
	SwiGLUBackward(dy, gate, up Tensor) (dgate, dup Tensor)
	AttentionBackward(dqOut, q, k, v, out, lse Tensor, causal bool, grp int, scale float32) (dq, dk, dv Tensor)
	ChunkedCrossEntropyBackward(hidden, lmHeadWeight Tensor, targets []int, cfg ChunkedCEConfig) (loss float32, dHidden, dLMHead Tensor)
	AdamWStep(param, grad, m, v Tensor, cfg AdamWConfig)
}

func AsTrainBackend(be Backend) (TrainBackend, bool) {
	if be == nil {
		return nil, false
	}
	tb, ok := be.(TrainBackend)
	return tb, ok
}
