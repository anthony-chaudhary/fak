package train

import "math"

// ChunkedCrossEntropy computes mean cross-entropy loss and dLogits over [len(targets), vocab] in chunks.
func ChunkedCrossEntropy(logits []float32, targets []int, vocab, chunkSize int) (float32, []float32) {
	n := len(targets)
	dLogits := make([]float32, n*vocab)
	if n == 0 || vocab <= 0 {
		return 0, dLogits
	}
	if chunkSize <= 0 {
		chunkSize = n
	}

	var totalLoss float64
	valid := 0
	for start := 0; start < n; start += chunkSize {
		end := start + chunkSize
		if end > n {
			end = n
		}
		for row := start; row < end; row++ {
			tgt := targets[row]
			if tgt < 0 || tgt >= vocab {
				continue
			}
			valid++
			rowLogits := logits[row*vocab : (row+1)*vocab]
			rowGrad := dLogits[row*vocab : (row+1)*vocab]

			maxVal := float64(rowLogits[0])
			for _, v := range rowLogits[1:] {
				if float64(v) > maxVal {
					maxVal = float64(v)
				}
			}
			var sumExp float64
			for c, v := range rowLogits {
				e := math.Exp(float64(v) - maxVal)
				rowGrad[c] = float32(e)
				sumExp += e
			}
			invSum := 1.0 / sumExp
			for c := range rowGrad {
				rowGrad[c] = float32(float64(rowGrad[c]) * invSum)
			}
			pTarget := math.Max(float64(rowGrad[tgt]), 1e-12)
			totalLoss -= math.Log(pTarget)
			rowGrad[tgt] -= 1
		}
	}

	if valid == 0 {
		return 0, dLogits
	}
	invValid := float32(1.0 / float64(valid))
	for i := range dLogits {
		dLogits[i] *= invValid
	}
	return float32(totalLoss / float64(valid)), dLogits
}

type AdamW struct {
	LR          float32
	Beta1       float32
	Beta2       float32
	Eps         float32
	WeightDecay float32
	StepCount   int
	m           [][]float32
	v           [][]float32
}

func NewAdamW(lr, weightDecay float32) *AdamW {
	return &AdamW{
		LR:          lr,
		Beta1:       0.9,
		Beta2:       0.999,
		Eps:         1e-8,
		WeightDecay: weightDecay,
	}
}

func (a *AdamW) Step(params, grads [][]float32) {
	if len(a.m) != len(params) {
		a.m = make([][]float32, len(params))
		a.v = make([][]float32, len(params))
		for i, p := range params {
			a.m[i] = make([]float32, len(p))
			a.v[i] = make([]float32, len(p))
		}
	}
	a.StepCount++
	bc1 := 1.0 - math.Pow(float64(a.Beta1), float64(a.StepCount))
	bc2 := 1.0 - math.Pow(float64(a.Beta2), float64(a.StepCount))
	b1 := float64(a.Beta1)
	b2 := float64(a.Beta2)
	lr := float64(a.LR)
	wd := float64(a.WeightDecay)
	eps := float64(a.Eps)

	for i, p := range params {
		g := grads[i]
		m := a.m[i]
		v := a.v[i]
		for j := range p {
			gj := float64(g[j])
			pj := float64(p[j])
			pj *= 1.0 - lr*wd
			mj := b1*float64(m[j]) + (1.0-b1)*gj
			vj := b2*float64(v[j]) + (1.0-b2)*gj*gj
			m[j] = float32(mj)
			v[j] = float32(vj)
			mHat := mj / bc1
			vHat := vj / bc2
			p[j] = float32(pj - lr*mHat/(math.Sqrt(vHat)+eps))
		}
	}
}
