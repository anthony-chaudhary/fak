package model

import (
	"context"
	"encoding/json"
	"fmt"
	"math"
	"math/rand"
	"os"
	"sort"

	"github.com/anthony-chaudhary/fak/internal/quantprov"
)

type MergeMethod string

const (
	MergeSLERP          MergeMethod = "slerp"
	MergeTaskArithmetic MergeMethod = "task_arithmetic"
	MergeTIES           MergeMethod = "ties"
	MergeDARE           MergeMethod = "dare"
)

type MergeOptions struct {
	Method  MergeMethod
	T       float64
	Weights []float64
	Density float64
	Seed    int64
	Lineage *quantprov.Record
}

type MergeReport struct {
	MergedTensors int    `json:"merged_tensors"`
	Method        string `json:"method"`
	OutputPath    string `json:"output_path"`
}

func MergeTensors(method MergeMethod, base []float32, models [][]float32, opts MergeOptions) ([]float32, error) {
	if len(models) == 0 {
		return nil, fmt.Errorf("merge: at least one model required")
	}
	n := len(models[0])
	if len(base) > 0 && len(base) != n {
		return nil, fmt.Errorf("merge: base len %d != %d", len(base), n)
	}
	for i, m := range models {
		if len(m) != n {
			return nil, fmt.Errorf("merge: model %d len %d != %d", i, len(m), n)
		}
	}
	switch method {
	case MergeSLERP:
		if len(models) != 2 {
			return nil, fmt.Errorf("merge: slerp requires exactly 2 models")
		}
		return slerpF32(models[0], models[1], opts.T), nil
	case MergeTaskArithmetic:
		if len(base) == 0 {
			return nil, fmt.Errorf("merge: task_arithmetic requires base tensor")
		}
		return taskArithmeticF32(base, models, opts.Weights), nil
	case MergeTIES:
		if len(base) == 0 {
			return nil, fmt.Errorf("merge: ties requires base tensor")
		}
		return tiesF32(base, models, opts.Weights, opts.Density), nil
	case MergeDARE:
		if len(base) == 0 {
			return nil, fmt.Errorf("merge: dare requires base tensor")
		}
		return dareF32(base, models, opts.Weights, opts.Density, opts.Seed), nil
	default:
		return nil, fmt.Errorf("merge: unknown method %q", method)
	}
}

func slerpF32(a, b []float32, t float64) []float32 {
	out := make([]float32, len(a))
	var na, nb, dot float64
	for i := range a {
		fa, fb := float64(a[i]), float64(b[i])
		na += fa * fa
		nb += fb * fb
		dot += fa * fb
	}
	na = math.Sqrt(na)
	nb = math.Sqrt(nb)
	if na < 1e-12 || nb < 1e-12 {
		for i := range a {
			out[i] = float32((1-t)*float64(a[i]) + t*float64(b[i]))
		}
		return out
	}
	cosTheta := math.Max(-1, math.Min(1, dot/(na*nb)))
	if math.Abs(cosTheta) > 0.9995 {
		for i := range a {
			out[i] = float32((1-t)*float64(a[i]) + t*float64(b[i]))
		}
		return out
	}
	theta0 := math.Acos(cosTheta)
	sinTheta0 := math.Sin(theta0)
	s0 := math.Sin((1-t)*theta0) / sinTheta0
	s1 := math.Sin(t*theta0) / sinTheta0
	for i := range a {
		out[i] = float32(s0*float64(a[i]) + s1*float64(b[i]))
	}
	return out
}

func taskArithmeticF32(base []float32, models [][]float32, weights []float64) []float32 {
	out := make([]float32, len(base))
	copy(out, base)
	for mIdx, m := range models {
		w := 1.0
		if mIdx < len(weights) {
			w = weights[mIdx]
		}
		for i := range out {
			out[i] += float32(w * float64(m[i]-base[i]))
		}
	}
	return out
}

func tiesF32(base []float32, models [][]float32, weights []float64, density float64) []float32 {
	if density <= 0 || density > 1 {
		density = 0.5
	}
	n := len(base)
	trimmed := make([][]float64, len(models))
	for mIdx, m := range models {
		w := 1.0
		if mIdx < len(weights) {
			w = weights[mIdx]
		}
		deltas := make([]float64, n)
		absVals := make([]float64, n)
		for i := 0; i < n; i++ {
			d := w * float64(m[i]-base[i])
			deltas[i] = d
			absVals[i] = math.Abs(d)
		}
		sorted := append([]float64(nil), absVals...)
		sort.Float64s(sorted)
		keep := int(math.Ceil(density * float64(n)))
		if keep < 1 {
			keep = 1
		}
		if keep > n {
			keep = n
		}
		thresh := sorted[n-keep]
		for i := 0; i < n; i++ {
			if absVals[i] < thresh {
				deltas[i] = 0
			}
		}
		trimmed[mIdx] = deltas
	}
	out := make([]float32, n)
	for i := 0; i < n; i++ {
		var mass float64
		for _, td := range trimmed {
			mass += td[i]
		}
		sign := 0.0
		if mass > 0 {
			sign = 1
		} else if mass < 0 {
			sign = -1
		}
		if sign == 0 {
			out[i] = base[i]
			continue
		}
		var sum float64
		var count int
		for _, td := range trimmed {
			if td[i]*sign > 0 {
				sum += td[i]
				count++
			}
		}
		if count > 0 {
			out[i] = base[i] + float32(sum/float64(count))
		} else {
			out[i] = base[i]
		}
	}
	return out
}

func dareF32(base []float32, models [][]float32, weights []float64, density float64, seed int64) []float32 {
	if density <= 0 || density > 1 {
		density = 0.5
	}
	rng := rand.New(rand.NewSource(seed))
	rescale := 1.0 / density
	out := make([]float32, len(base))
	copy(out, base)
	for mIdx, m := range models {
		w := 1.0
		if mIdx < len(weights) {
			w = weights[mIdx]
		}
		for i := range out {
			if rng.Float64() < density {
				out[i] += float32(w * float64(m[i]-base[i]) * rescale)
			}
		}
	}
	return out
}

func MergeSafetensors(ctx context.Context, basePath string, modelPaths []string, outputPath string, opts MergeOptions) (MergeReport, error) {
	var report MergeReport
	if len(modelPaths) == 0 || outputPath == "" {
		return report, fmt.Errorf("merge: model paths and output required")
	}
	if _, err := os.Stat(outputPath); err == nil {
		return report, fmt.Errorf("merge: output already exists: %s", outputPath)
	}
	var baseSF *safetensorsFile
	var err error
	if basePath != "" {
		baseSF, err = openSafetensorsFile(basePath)
		if err != nil {
			return report, err
		}
		defer func() { _ = baseSF.Close() }()
	}
	modelSFs := make([]*safetensorsFile, len(modelPaths))
	for i, p := range modelPaths {
		sf, err := openSafetensorsFile(p)
		if err != nil {
			return report, err
		}
		defer func(f *safetensorsFile) { _ = f.Close() }(sf)
		modelSFs[i] = sf
	}
	names := safetensorsTensorNames(modelSFs[0].hdr)
	sort.Strings(names)
	outTensors := make([]SafetensorsTensor, 0, len(names))
	for _, name := range names {
		var baseF32 []float32
		if baseSF != nil {
			var be stEntry
			if rawHdr, ok := baseSF.hdr[name]; ok {
				if err := json.Unmarshal(rawHdr, &be); err != nil {
					return report, err
				}
				bRaw, err := baseSF.tensorBytes(be)
				if err != nil {
					return report, err
				}
				bF32, err := decodeSafetensorF32(name, be, bRaw)
				if err != nil {
					return report, err
				}
				baseF32 = f32sFromLE(bF32)
			}
		}
		var shape []int
		modelsF32 := make([][]float32, len(modelSFs))
		for i, sf := range modelSFs {
			var e stEntry
			if err := json.Unmarshal(sf.hdr[name], &e); err != nil {
				return report, err
			}
			if i == 0 {
				shape = e.Shape
			}
			raw, err := sf.tensorBytes(e)
			if err != nil {
				return report, err
			}
			f32b, err := decodeSafetensorF32(name, e, raw)
			if err != nil {
				return report, err
			}
			modelsF32[i] = f32sFromLE(f32b)
		}
		merged, err := MergeTensors(opts.Method, baseF32, modelsF32, opts)
		if err != nil {
			return report, fmt.Errorf("merge %s: %w", name, err)
		}
		outTensors = append(outTensors, SafetensorsTensor{
			Name:  name,
			Dtype: "F32",
			Shape: shape,
			Data:  encodeF32LE(merged),
		})
		report.MergedTensors++
	}
	if err := WriteSafetensors(ctx, outputPath, outTensors, SafetensorsWriteOptions{Lineage: opts.Lineage}); err != nil {
		return report, err
	}
	report.Method = string(opts.Method)
	report.OutputPath = outputPath
	return report, nil
}
