package agent

import "fmt"

// A10LineBytes is the 128-byte continuous cache/memory line alignment target
// for reduction-axis weight loads.
const A10LineBytes = 128

// A10WeightLayout describes a weight matrix pre-transposed (when needed) and
// padded so every reduction-axis row hits continuous 128-byte lines.
type A10WeightLayout struct {
	Rows        int
	Cols        int
	ElemBytes   int
	PaddedCols  int
	StrideBytes int
	TotalElems  int
	TotalBytes  int
	Transposed  bool
}

// PlanA10WeightLayout computes the 128-byte line-aligned layout for a [rows, cols]
// weight matrix, optionally transposing it to [cols, rows] so the reduction axis
// is contiguous along rows.
func PlanA10WeightLayout(rows, cols, elemBytes int, transpose bool) (A10WeightLayout, error) {
	if rows <= 0 || cols <= 0 {
		return A10WeightLayout{}, fmt.Errorf("a10 weight layout: rows=%d cols=%d must be > 0", rows, cols)
	}
	if elemBytes <= 0 || A10LineBytes%elemBytes != 0 {
		return A10WeightLayout{}, fmt.Errorf("a10 weight layout: elemBytes=%d must divide %d", elemBytes, A10LineBytes)
	}

	outRows, outCols := rows, cols
	if transpose {
		outRows, outCols = cols, rows
	}
	elemsPerLine := A10LineBytes / elemBytes
	paddedCols := ((outCols + elemsPerLine - 1) / elemsPerLine) * elemsPerLine
	strideBytes := paddedCols * elemBytes

	return A10WeightLayout{
		Rows:        outRows,
		Cols:        outCols,
		ElemBytes:   elemBytes,
		PaddedCols:  paddedCols,
		StrideBytes: strideBytes,
		TotalElems:  outRows * paddedCols,
		TotalBytes:  outRows * strideBytes,
		Transposed:  transpose,
	}, nil
}

// PrepareA10WeightsFloat32 pre-transposes (if transpose is true) and zero-pads
// src[rows, cols] in the untimed phase so each reduction-axis row is aligned to
// 128-byte lines (32 float32 elements).
func PrepareA10WeightsFloat32(src []float32, rows, cols int, transpose bool) ([]float32, A10WeightLayout, error) {
	layout, err := PlanA10WeightLayout(rows, cols, 4, transpose)
	if err != nil {
		return nil, A10WeightLayout{}, err
	}
	if len(src) != rows*cols {
		return nil, A10WeightLayout{}, fmt.Errorf("a10 weight prepare: src len %d != rows*cols %d", len(src), rows*cols)
	}

	dst := make([]float32, layout.TotalElems)
	if !transpose {
		for r := 0; r < rows; r++ {
			copy(dst[r*layout.PaddedCols:r*layout.PaddedCols+cols], src[r*cols:(r+1)*cols])
		}
		return dst, layout, nil
	}

	for r := 0; r < rows; r++ {
		for c := 0; c < cols; c++ {
			dst[c*layout.PaddedCols+r] = src[r*cols+c]
		}
	}
	return dst, layout, nil
}

// DotA10PreparedRow computes the dot product of a single prepared weight row
// (contiguous along the reduction axis) with x.
func DotA10PreparedRow(prepared []float32, layout A10WeightLayout, row int, x []float32) (float32, error) {
	if row < 0 || row >= layout.Rows {
		return 0, fmt.Errorf("a10 dot: row %d out of range [0, %d)", row, layout.Rows)
	}
	if len(x) != layout.Cols {
		return 0, fmt.Errorf("a10 dot: x len %d != layout.Cols %d", len(x), layout.Cols)
	}
	if len(prepared) < layout.TotalElems {
		return 0, fmt.Errorf("a10 dot: prepared len %d < TotalElems %d", len(prepared), layout.TotalElems)
	}

	wRow := prepared[row*layout.PaddedCols : row*layout.PaddedCols+layout.Cols]
	var acc float64
	for c := 0; c < layout.Cols; c++ {
		acc += float64(wRow[c]) * float64(x[c])
	}
	return float32(acc), nil
}
