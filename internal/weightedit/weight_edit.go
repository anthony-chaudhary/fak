package weightedit

import (
	"fmt"
	"math"
	"math/rand"
	"sort"
)

type SteeringVector struct {
	Layer          int
	Vector         []float32
	Alpha          float32
	Condition      []float32
	Threshold      float32
	ConditionBelow bool
}

func ComputeContrastiveDirection(pos, neg [][]float32) ([]float32, error) {
	if len(pos) == 0 || len(neg) == 0 {
		return nil, fmt.Errorf("weightedit: pos and neg samples must be non-empty")
	}
	dim := len(pos[0])
	if dim == 0 {
		return nil, fmt.Errorf("weightedit: sample dimension must be positive")
	}
	meanPos := make([]float64, dim)
	for i, s := range pos {
		if len(s) != dim {
			return nil, fmt.Errorf("weightedit: pos[%d] len %d != %d", i, len(s), dim)
		}
		for j, v := range s {
			meanPos[j] += float64(v)
		}
	}
	meanNeg := make([]float64, dim)
	for i, s := range neg {
		if len(s) != dim {
			return nil, fmt.Errorf("weightedit: neg[%d] len %d != %d", i, len(s), dim)
		}
		for j, v := range s {
			meanNeg[j] += float64(v)
		}
	}
	invPos := 1.0 / float64(len(pos))
	invNeg := 1.0 / float64(len(neg))
	diff := make([]float64, dim)
	var sqNorm float64
	for j := 0; j < dim; j++ {
		d := meanPos[j]*invPos - meanNeg[j]*invNeg
		diff[j] = d
		sqNorm += d * d
	}
	norm := math.Sqrt(sqNorm)
	if norm == 0 || math.IsNaN(norm) || math.IsInf(norm, 0) {
		return nil, fmt.Errorf("weightedit: contrastive direction has zero or nonfinite norm")
	}
	out := make([]float32, dim)
	for j, d := range diff {
		out[j] = float32(d / norm)
	}
	return out, nil
}

func OrthogonalizeRows(w []float32, rows, cols int, dir []float32, strength float32, preserveNorm bool) error {
	if rows <= 0 || cols <= 0 {
		return fmt.Errorf("weightedit: rows and cols must be positive")
	}
	if len(w) != rows*cols {
		return fmt.Errorf("weightedit: weight len %d != rows*cols %d", len(w), rows*cols)
	}
	if len(dir) != cols {
		return fmt.Errorf("weightedit: dir len %d != cols %d", len(dir), cols)
	}
	var dirSq float64
	for _, v := range dir {
		dirSq += float64(v) * float64(v)
	}
	dirNorm := math.Sqrt(dirSq)
	if dirNorm == 0 || math.IsNaN(dirNorm) || math.IsInf(dirNorm, 0) {
		return fmt.Errorf("weightedit: direction has zero or nonfinite norm")
	}
	unit := make([]float64, cols)
	for j, v := range dir {
		unit[j] = float64(v) / dirNorm
	}
	scale := float64(strength)
	for r := 0; r < rows; r++ {
		row := w[r*cols : (r+1)*cols]
		var origSq, dot float64
		for c := 0; c < cols; c++ {
			val := float64(row[c])
			origSq += val * val
			dot += val * unit[c]
		}
		var newSq float64
		for c := 0; c < cols; c++ {
			updated := float64(row[c]) - scale*dot*unit[c]
			newSq += updated * updated
			row[c] = float32(updated)
		}
		if preserveNorm && origSq > 0 && newSq > 0 {
			rescale := math.Sqrt(origSq / newSq)
			for c := 0; c < cols; c++ {
				row[c] = float32(float64(row[c]) * rescale)
			}
		}
	}
	return nil
}

func ApplySteering(hidden []float32, sv SteeringVector) (bool, error) {
	if len(hidden) == 0 {
		return false, fmt.Errorf("weightedit: hidden state must be non-empty")
	}
	if len(sv.Vector) != len(hidden) {
		return false, fmt.Errorf("weightedit: steering vector len %d != hidden len %d", len(sv.Vector), len(hidden))
	}
	if len(sv.Condition) > 0 {
		if len(sv.Condition) != len(hidden) {
			return false, fmt.Errorf("weightedit: condition len %d != hidden len %d", len(sv.Condition), len(hidden))
		}
		cos := cosineSimilarity(hidden, sv.Condition)
		if sv.ConditionBelow {
			if cos > float64(sv.Threshold) {
				return false, nil
			}
		} else if cos < float64(sv.Threshold) {
			return false, nil
		}
	}
	for i := range hidden {
		hidden[i] += sv.Alpha * sv.Vector[i]
	}
	return true, nil
}

func MergeLinear(tensors [][]float32, weights []float32) ([]float32, error) {
	if len(tensors) == 0 {
		return nil, fmt.Errorf("weightedit: at least one tensor required")
	}
	if len(tensors) != len(weights) {
		return nil, fmt.Errorf("weightedit: tensors len %d != weights len %d", len(tensors), len(weights))
	}
	n := len(tensors[0])
	out := make([]float32, n)
	for i, t := range tensors {
		if len(t) != n {
			return nil, fmt.Errorf("weightedit: tensor[%d] len %d != %d", i, len(t), n)
		}
		w := weights[i]
		for j, v := range t {
			out[j] += w * v
		}
	}
	return out, nil
}

func MergeSLERP(a, b []float32, t float32) ([]float32, error) {
	if len(a) != len(b) {
		return nil, fmt.Errorf("weightedit: slerp len %d != %d", len(a), len(b))
	}
	n := len(a)
	out := make([]float32, n)
	if n == 0 {
		return out, nil
	}
	var normASq, normBSq, dot float64
	for i := 0; i < n; i++ {
		va := float64(a[i])
		vb := float64(b[i])
		normASq += va * va
		normBSq += vb * vb
		dot += va * vb
	}
	normA := math.Sqrt(normASq)
	normB := math.Sqrt(normBSq)
	tf := float64(t)
	if normA == 0 || normB == 0 {
		for i := 0; i < n; i++ {
			out[i] = float32((1-tf)*float64(a[i]) + tf*float64(b[i]))
		}
		return out, nil
	}
	cosTheta := dot / (normA * normB)
	if cosTheta > 1 {
		cosTheta = 1
	} else if cosTheta < -1 {
		cosTheta = -1
	}
	if math.Abs(cosTheta) > 0.9995 {
		for i := 0; i < n; i++ {
			out[i] = float32((1-tf)*float64(a[i]) + tf*float64(b[i]))
		}
		return out, nil
	}
	theta0 := math.Acos(cosTheta)
	sinTheta0 := math.Sin(theta0)
	theta := theta0 * tf
	s0 := math.Sin(theta0-theta) / sinTheta0
	s1 := math.Sin(theta) / sinTheta0
	for i := 0; i < n; i++ {
		out[i] = float32(s0*float64(a[i]) + s1*float64(b[i]))
	}
	return out, nil
}

func MergeTaskArithmetic(base []float32, models [][]float32, lambdas []float32) ([]float32, error) {
	if len(models) != len(lambdas) {
		return nil, fmt.Errorf("weightedit: models len %d != lambdas len %d", len(models), len(lambdas))
	}
	n := len(base)
	out := append([]float32(nil), base...)
	for i, m := range models {
		if len(m) != n {
			return nil, fmt.Errorf("weightedit: model[%d] len %d != base len %d", i, len(m), n)
		}
		lam := lambdas[i]
		for j := 0; j < n; j++ {
			out[j] += lam * (m[j] - base[j])
		}
	}
	return out, nil
}

func MergeTIES(base []float32, models [][]float32, weights []float32, density float32) ([]float32, error) {
	if len(models) == 0 {
		return nil, fmt.Errorf("weightedit: at least one model required")
	}
	if len(models) != len(weights) {
		return nil, fmt.Errorf("weightedit: models len %d != weights len %d", len(models), len(weights))
	}
	if density <= 0 || density > 1 {
		return nil, fmt.Errorf("weightedit: density %v must be in (0, 1]", density)
	}
	n := len(base)
	trimmed := make([][]float32, len(models))
	for i, m := range models {
		if len(m) != n {
			return nil, fmt.Errorf("weightedit: model[%d] len %d != base len %d", i, len(m), n)
		}
		deltas := make([]float32, n)
		mags := make([]float32, n)
		for j := 0; j < n; j++ {
			d := m[j] - base[j]
			deltas[j] = d
			if d < 0 {
				mags[j] = -d
			} else {
				mags[j] = d
			}
		}
		if density < 1 && n > 0 {
			keep := int(math.Ceil(float64(n) * float64(density)))
			if keep < 1 {
				keep = 1
			}
			sorted := append([]float32(nil), mags...)
			sort.Slice(sorted, func(a, b int) bool { return sorted[a] < sorted[b] })
			thresh := sorted[n-keep]
			for j := 0; j < n; j++ {
				if mags[j] < thresh {
					deltas[j] = 0
				}
			}
		}
		trimmed[i] = deltas
	}
	out := append([]float32(nil), base...)
	for j := 0; j < n; j++ {
		var signMass float64
		for i := range trimmed {
			signMass += float64(weights[i]) * float64(trimmed[i][j])
		}
		if signMass == 0 {
			continue
		}
		var sum, weightSum float64
		for i := range trimmed {
			d := float64(trimmed[i][j])
			if d == 0 {
				continue
			}
			if (signMass > 0 && d > 0) || (signMass < 0 && d < 0) {
				w := float64(weights[i])
				sum += w * d
				weightSum += w
			}
		}
		if weightSum > 0 {
			out[j] += float32(sum / weightSum)
		}
	}
	return out, nil
}

func MergeDARE(base []float32, models [][]float32, weights []float32, dropRate float32, seed int64) ([]float32, error) {
	if len(models) == 0 {
		return nil, fmt.Errorf("weightedit: at least one model required")
	}
	if len(models) != len(weights) {
		return nil, fmt.Errorf("weightedit: models len %d != weights len %d", len(models), len(weights))
	}
	if dropRate < 0 || dropRate >= 1 {
		return nil, fmt.Errorf("weightedit: dropRate %v must be in [0, 1)", dropRate)
	}
	n := len(base)
	rng := rand.New(rand.NewSource(seed))
	rescale := float32(1.0 / (1.0 - float64(dropRate)))
	out := append([]float32(nil), base...)
	for i, m := range models {
		if len(m) != n {
			return nil, fmt.Errorf("weightedit: model[%d] len %d != base len %d", i, len(m), n)
		}
		w := weights[i]
		for j := 0; j < n; j++ {
			if dropRate > 0 && rng.Float32() < dropRate {
				continue
			}
			out[j] += w * (m[j] - base[j]) * rescale
		}
	}
	return out, nil
}

func cosineSimilarity(a, b []float32) float64 {
	var dot, na, nb float64
	for i := range a {
		va := float64(a[i])
		vb := float64(b[i])
		dot += va * vb
		na += va * va
		nb += vb * vb
	}
	if na == 0 || nb == 0 {
		return 0
	}
	return dot / (math.Sqrt(na) * math.Sqrt(nb))
}
