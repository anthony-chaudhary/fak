package hostiq

import "math"

// Agreement compares a reference output (the ModeExact device-order path) with a
// candidate (ModeQ8K). It is the gate that decides whether the fast mode may be used.
type Agreement struct {
	// MaxAbsDiff is the largest |ref-got| over the vector.
	MaxAbsDiff float64
	// KL is KL(softmax(ref) || softmax(got)) in nats, computed in float64.
	KL float64
	// Top1Match is true when both vectors have the same argmax.
	Top1Match bool
}

// CompareLogits measures how far got drifts from ref. Both must be the same length
// and nonempty; otherwise the zero Agreement is returned with Top1Match false.
func CompareLogits(ref, got []float32) Agreement {
	if len(ref) == 0 || len(ref) != len(got) {
		return Agreement{}
	}
	var a Agreement
	for i := range ref {
		d := math.Abs(float64(ref[i]) - float64(got[i]))
		if d > a.MaxAbsDiff {
			a.MaxAbsDiff = d
		}
	}
	a.Top1Match = argmax(ref) == argmax(got)
	pr := softmax64(ref)
	pq := softmax64(got)
	for i := range pr {
		if pr[i] > 0 {
			a.KL += pr[i] * (math.Log(pr[i]) - math.Log(math.Max(pq[i], 1e-300)))
		}
	}
	return a
}

func argmax(v []float32) int {
	best := 0
	for i := 1; i < len(v); i++ {
		if v[i] > v[best] {
			best = i
		}
	}
	return best
}

func softmax64(v []float32) []float64 {
	maxv := float64(v[argmax(v)])
	out := make([]float64, len(v))
	var sum float64
	for i, x := range v {
		out[i] = math.Exp(float64(x) - maxv)
		sum += out[i]
	}
	for i := range out {
		out[i] /= sum
	}
	return out
}
