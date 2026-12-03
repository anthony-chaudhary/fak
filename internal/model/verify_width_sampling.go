package model

import (
	"errors"
	"math"
	"sort"
)

const (
	// VerifyWidthTileStepLow and VerifyWidthTileStepHigh bracket the 4-bit
	// quantized matmul tile-step boundary (small-M / skinny-QMM transition)
	// between 8 and 9 verify rows.
	VerifyWidthTileStepLow  = 8
	VerifyWidthTileStepHigh = 9
)

var (
	// ErrVerifyWidthInvalidMax refuses a non-positive maximum verify width.
	ErrVerifyWidthInvalidMax = errors.New("model: verify max width must be at least 1")
	// ErrVerifyWidthInvalidSample refuses out-of-range or non-finite measured latencies.
	ErrVerifyWidthInvalidSample = errors.New("model: invalid verify width sample")
	// ErrVerifyWidthMissingEndpoints refuses interpolation without width 1 and maxWidth measured.
	ErrVerifyWidthMissingEndpoints = errors.New("model: verify width curve requires measured endpoints 1 and maxWidth")
	// ErrVerifyWidthMissingTileStepAnchors refuses interpolation across the 8->9
	// tile step when maxWidth >= 9 and either 8 or 9 was not measured.
	ErrVerifyWidthMissingTileStepAnchors = errors.New("model: verify width curve requires both 8 and 9 measured to avoid tile-step interpolation")
)

var defaultSparseVerifyWidths = []int{1, 2, 4, 6, 8, 9, 12, 16, 24, 32}

// VerifyWidthSampleSchedule returns a sorted, deduplicated list of verify widths
// in [1, maxWidth] to measure during calibration. It always includes 1, maxWidth,
// and the 4-bit tile-step anchors 8 and 9 (when within maxWidth) so downstream
// interpolation never smears the row-9 step back onto width 7.
func VerifyWidthSampleSchedule(maxWidth int, baseWidths []int) ([]int, error) {
	if maxWidth < 1 {
		return nil, ErrVerifyWidthInvalidMax
	}
	seen := make(map[int]struct{})
	addIfInRange := func(w int) {
		if w >= 1 && w <= maxWidth {
			seen[w] = struct{}{}
		}
	}

	if len(baseWidths) == 0 {
		for _, w := range defaultSparseVerifyWidths {
			addIfInRange(w)
		}
	} else {
		for _, w := range baseWidths {
			if w < 1 || w > maxWidth {
				return nil, ErrVerifyWidthInvalidSample
			}
			seen[w] = struct{}{}
		}
	}

	addIfInRange(1)
	addIfInRange(maxWidth)
	if maxWidth >= VerifyWidthTileStepLow {
		seen[VerifyWidthTileStepLow] = struct{}{}
	}
	if maxWidth >= VerifyWidthTileStepHigh {
		seen[VerifyWidthTileStepHigh] = struct{}{}
	}

	out := make([]int, 0, len(seen))
	for w := range seen {
		out = append(out, w)
	}
	sort.Ints(out)
	return out, nil
}

// InterpolateVerifyWidthCurve builds a dense 1-indexed verify latency slice
// of length maxWidth+1 (index 0 unused) by piecewise linear interpolation over
// measured widths. When maxWidth >= 9, both 8 and 9 must be present in measured
// so the 4-bit tile step at 9 rows is never interpolated onto narrower widths.
func InterpolateVerifyWidthCurve(maxWidth int, measured map[int]float64) ([]float64, error) {
	if maxWidth < 1 {
		return nil, ErrVerifyWidthInvalidMax
	}
	if _, ok := measured[1]; !ok {
		return nil, ErrVerifyWidthMissingEndpoints
	}
	if _, ok := measured[maxWidth]; !ok {
		return nil, ErrVerifyWidthMissingEndpoints
	}
	if maxWidth >= VerifyWidthTileStepHigh {
		if _, ok := measured[VerifyWidthTileStepLow]; !ok {
			return nil, ErrVerifyWidthMissingTileStepAnchors
		}
		if _, ok := measured[VerifyWidthTileStepHigh]; !ok {
			return nil, ErrVerifyWidthMissingTileStepAnchors
		}
	}

	anchors := make([]int, 0, len(measured))
	for w, ms := range measured {
		if w < 1 || w > maxWidth || math.IsNaN(ms) || math.IsInf(ms, 0) || ms < 0 {
			return nil, ErrVerifyWidthInvalidSample
		}
		anchors = append(anchors, w)
	}
	sort.Ints(anchors)

	curve := make([]float64, maxWidth+1)
	for i := 0; i < len(anchors)-1; i++ {
		w0, w1 := anchors[i], anchors[i+1]
		y0, y1 := measured[w0], measured[w1]
		curve[w0] = y0
		span := float64(w1 - w0)
		for w := w0 + 1; w < w1; w++ {
			t := float64(w-w0) / span
			curve[w] = y0 + t*(y1-y0)
		}
		curve[w1] = y1
	}
	if len(anchors) == 1 {
		curve[anchors[0]] = measured[anchors[0]]
	}
	return curve, nil
}
