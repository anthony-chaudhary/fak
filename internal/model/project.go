package model

import (
	"context"
	"encoding/json"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"sort"

	"github.com/anthony-chaudhary/fak/internal/quantprov"
)

func OrthogonalizeDirection(w []float32, rows, cols int, dir []float32) error {
	if rows <= 0 || cols <= 0 || len(w) != rows*cols {
		return fmt.Errorf("project: weight len %d != %d*%d", len(w), rows, cols)
	}
	if len(dir) != cols {
		return fmt.Errorf("project: direction len %d != cols %d", len(dir), cols)
	}
	var normSq float64
	for _, v := range dir {
		normSq += float64(v) * float64(v)
	}
	if normSq < 1e-18 {
		return fmt.Errorf("project: zero-norm direction")
	}
	invNorm := 1.0 / math.Sqrt(normSq)
	unit := make([]float64, cols)
	for j, v := range dir {
		unit[j] = float64(v) * invNorm
	}
	for r := 0; r < rows; r++ {
		base := r * cols
		var dot float64
		for c := 0; c < cols; c++ {
			dot += float64(w[base+c]) * unit[c]
		}
		for c := 0; c < cols; c++ {
			w[base+c] = float32(float64(w[base+c]) - dot*unit[c])
		}
	}
	return nil
}

func AlphaEditNullSpaceProjection(k0 [][]float64, lambda float64) ([][]float64, error) {
	if len(k0) == 0 || len(k0[0]) == 0 {
		return nil, fmt.Errorf("project: empty K0 matrix")
	}
	d := len(k0)
	m := len(k0[0])
	for i := range k0 {
		if len(k0[i]) != m {
			return nil, fmt.Errorf("project: ragged K0 row %d", i)
		}
	}
	if lambda < 0 {
		return nil, fmt.Errorf("project: negative lambda")
	}
	gram := make([][]float64, m)
	for i := 0; i < m; i++ {
		gram[i] = make([]float64, m)
		for j := 0; j < m; j++ {
			var sum float64
			for r := 0; r < d; r++ {
				sum += k0[r][i] * k0[r][j]
			}
			if i == j {
				sum += lambda
			}
			gram[i][j] = sum
		}
	}
	invGram, err := invertMatrix(gram)
	if err != nil {
		return nil, err
	}
	k0Inv := make([][]float64, d)
	for r := 0; r < d; r++ {
		k0Inv[r] = make([]float64, m)
		for c := 0; c < m; c++ {
			var sum float64
			for j := 0; j < m; j++ {
				sum += k0[r][j] * invGram[j][c]
			}
			k0Inv[r][c] = sum
		}
	}
	proj := make([][]float64, d)
	for i := 0; i < d; i++ {
		proj[i] = make([]float64, d)
		for j := 0; j < d; j++ {
			var sum float64
			for c := 0; c < m; c++ {
				sum += k0Inv[i][c] * k0[j][c]
			}
			if i == j {
				proj[i][j] = 1.0 - sum
			} else {
				proj[i][j] = -sum
			}
		}
	}
	return proj, nil
}

func ApplyNullSpaceProjection(w []float32, rows, cols int, delta []float32, p [][]float64) error {
	if rows <= 0 || cols <= 0 || len(w) != rows*cols || len(delta) != rows*cols {
		return fmt.Errorf("project: shape mismatch")
	}
	if len(p) != cols {
		return fmt.Errorf("project: projection dim %d != cols %d", len(p), cols)
	}
	for r := 0; r < rows; r++ {
		base := r * cols
		for c := 0; c < cols; c++ {
			var sum float64
			for j := 0; j < cols; j++ {
				sum += float64(delta[base+j]) * p[j][c]
			}
			w[base+c] += float32(sum)
		}
	}
	return nil
}

func invertMatrix(a [][]float64) ([][]float64, error) {
	n := len(a)
	aug := make([][]float64, n)
	for i := 0; i < n; i++ {
		aug[i] = make([]float64, 2*n)
		copy(aug[i][:n], a[i])
		aug[i][n+i] = 1
	}
	for col := 0; col < n; col++ {
		pivot := col
		best := math.Abs(aug[col][col])
		for r := col + 1; r < n; r++ {
			if v := math.Abs(aug[r][col]); v > best {
				best = v
				pivot = r
			}
		}
		if best < 1e-15 {
			return nil, fmt.Errorf("project: singular matrix")
		}
		aug[col], aug[pivot] = aug[pivot], aug[col]
		div := aug[col][col]
		for c := 0; c < 2*n; c++ {
			aug[col][c] /= div
		}
		for r := 0; r < n; r++ {
			if r == col || aug[r][col] == 0 {
				continue
			}
			f := aug[r][col]
			for c := 0; c < 2*n; c++ {
				aug[r][c] -= f * aug[col][c]
			}
		}
	}
	inv := make([][]float64, n)
	for i := 0; i < n; i++ {
		inv[i] = append([]float64(nil), aug[i][n:]...)
	}
	return inv, nil
}

type ProjectOptions struct {
	TargetTensors []string
	Direction     []float32
	Lineage       *quantprov.Record
}

type ProjectReport struct {
	ProjectedTensors int    `json:"projected_tensors"`
	PreservedTensors int    `json:"preserved_tensors"`
	OutputPath       string `json:"output_path"`
}

func ProjectSafetensors(ctx context.Context, inputPath, outputPath string, opts ProjectOptions) (ProjectReport, error) {
	var report ProjectReport
	if inputPath == "" || outputPath == "" {
		return report, fmt.Errorf("project: input and output paths required")
	}
	inAbs, err1 := filepath.Abs(inputPath)
	outAbs, err2 := filepath.Abs(outputPath)
	if err1 == nil && err2 == nil && inAbs == outAbs {
		return report, fmt.Errorf("project: stock-lane isolation forbids overwriting input %s", inputPath)
	}
	if _, err := os.Stat(outputPath); err == nil {
		return report, fmt.Errorf("project: output already exists: %s", outputPath)
	}
	sf, err := openSafetensorsFile(inputPath)
	if err != nil {
		return report, err
	}
	defer func() { _ = sf.Close() }()

	targets := make(map[string]bool, len(opts.TargetTensors))
	for _, t := range opts.TargetTensors {
		targets[t] = true
	}
	names := safetensorsTensorNames(sf.hdr)
	sort.Strings(names)
	outTensors := make([]SafetensorsTensor, 0, len(names))
	for _, name := range names {
		var e stEntry
		if err := json.Unmarshal(sf.hdr[name], &e); err != nil {
			return report, err
		}
		raw, err := sf.tensorBytes(e)
		if err != nil {
			return report, err
		}
		if (len(targets) == 0 || targets[name]) && len(e.Shape) == 2 && len(opts.Direction) == e.Shape[1] {
			f32b, err := decodeSafetensorF32(name, e, raw)
			if err != nil {
				return report, err
			}
			f32 := f32sFromLE(f32b)
			if err := OrthogonalizeDirection(f32, e.Shape[0], e.Shape[1], opts.Direction); err != nil {
				return report, err
			}
			outTensors = append(outTensors, SafetensorsTensor{
				Name:  name,
				Dtype: "F32",
				Shape: e.Shape,
				Data:  encodeF32LE(f32),
			})
			report.ProjectedTensors++
		} else {
			outTensors = append(outTensors, SafetensorsTensor{
				Name:  name,
				Dtype: e.Dtype,
				Shape: e.Shape,
				Data:  append([]byte(nil), raw...),
			})
			report.PreservedTensors++
		}
	}
	if err := WriteSafetensors(ctx, outputPath, outTensors, SafetensorsWriteOptions{Lineage: opts.Lineage}); err != nil {
		return report, err
	}
	report.OutputPath = outputPath
	return report, nil
}
