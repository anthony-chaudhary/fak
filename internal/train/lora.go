package train

import (
	"math"
	"math/rand"
)

type LoRALayer struct {
	Name   string
	InDim  int
	OutDim int
	Rank   int
	Alpha  float32
	A      []float32
	B      []float32
	GradA  []float32
	GradB  []float32
}

// NewLoRALayer initializes a LoRA adapter with deterministic A weights and zero B weights.
func NewLoRALayer(name string, inDim, outDim, rank int, alpha float32, seed int64) *LoRALayer {
	rng := rand.New(rand.NewSource(seed))
	a := make([]float32, rank*inDim)
	scale := float64(1.0) / math.Sqrt(float64(inDim))
	for i := range a {
		a[i] = float32(rng.NormFloat64() * scale)
	}
	return &LoRALayer{
		Name:   name,
		InDim:  inDim,
		OutDim: outDim,
		Rank:   rank,
		Alpha:  alpha,
		A:      a,
		B:      make([]float32, outDim*rank),
		GradA:  make([]float32, rank*inDim),
		GradB:  make([]float32, outDim*rank),
	}
}

func (l *LoRALayer) Scale() float32 {
	if l.Rank <= 0 {
		return 1
	}
	return l.Alpha / float32(l.Rank)
}

func (l *LoRALayer) ZeroGrad() {
	clear(l.GradA)
	clear(l.GradB)
}

func (l *LoRALayer) Forward(x []float32, batch int) []float32 {
	h := l.projectA(x, batch)
	y := make([]float32, batch*l.OutDim)
	s := l.Scale()
	for b := 0; b < batch; b++ {
		hRow := h[b*l.Rank:]
		yRow := y[b*l.OutDim:]
		for o := 0; o < l.OutDim; o++ {
			bRow := l.B[o*l.Rank:]
			var sum float32
			for r := 0; r < l.Rank; r++ {
				sum += hRow[r] * bRow[r]
			}
			yRow[o] = sum * s
		}
	}
	return y
}

func (l *LoRALayer) Backward(x, dy []float32, batch int) []float32 {
	h := l.projectA(x, batch)
	s := l.Scale()
	dh := make([]float32, batch*l.Rank)

	for b := 0; b < batch; b++ {
		dyRow := dy[b*l.OutDim:]
		hRow := h[b*l.Rank:]
		dhRow := dh[b*l.Rank:]
		for o := 0; o < l.OutDim; o++ {
			g := dyRow[o] * s
			gbRow := l.GradB[o*l.Rank:]
			bRow := l.B[o*l.Rank:]
			for r := 0; r < l.Rank; r++ {
				gbRow[r] += g * hRow[r]
				dhRow[r] += g * bRow[r]
			}
		}
	}

	dx := make([]float32, batch*l.InDim)
	for b := 0; b < batch; b++ {
		dhRow := dh[b*l.Rank:]
		xRow := x[b*l.InDim:]
		dxRow := dx[b*l.InDim:]
		for r := 0; r < l.Rank; r++ {
			g := dhRow[r]
			gaRow := l.GradA[r*l.InDim:]
			aRow := l.A[r*l.InDim:]
			for i := 0; i < l.InDim; i++ {
				gaRow[i] += g * xRow[i]
				dxRow[i] += g * aRow[i]
			}
		}
	}
	return dx
}

func (l *LoRALayer) projectA(x []float32, batch int) []float32 {
	h := make([]float32, batch*l.Rank)
	for b := 0; b < batch; b++ {
		xRow := x[b*l.InDim:]
		hRow := h[b*l.Rank:]
		for r := 0; r < l.Rank; r++ {
			aRow := l.A[r*l.InDim:]
			var sum float32
			for i := 0; i < l.InDim; i++ {
				sum += xRow[i] * aRow[i]
			}
			hRow[r] = sum
		}
	}
	return h
}

func (l *LoRALayer) Tensors() []TensorSpec {
	return []TensorSpec{
		{Name: l.Name + ".lora_A.weight", DType: "F32", Shape: []int{l.Rank, l.InDim}, Data: append([]float32(nil), l.A...)},
		{Name: l.Name + ".lora_B.weight", DType: "F32", Shape: []int{l.OutDim, l.Rank}, Data: append([]float32(nil), l.B...)},
	}
}
