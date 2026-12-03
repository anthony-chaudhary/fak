package metalgemm

import (
	"errors"
	"fmt"
	"math"
)

// ErrSignFoldUnsafe is returned when folding pre-rotation signs into a norm
// gain at load time would corrupt an unrotated consumer or mismatched width.
var ErrSignFoldUnsafe = errors.New("metalgemm: sign fold into norm gain unsafe for consumers")

// SignFoldConsumer describes one downstream consumer of a normalization layer.
type SignFoldConsumer struct {
	Name       string
	Width      int
	Rotated    bool
	KeepNormed bool
}

// SignFoldSpec describes the normalization layer and its downstream consumers.
type SignFoldSpec struct {
	LayerName string
	Width     int
	Consumers []SignFoldConsumer
}

// SignFoldReceipt records whether signs were folded into norm gain at load.
type SignFoldReceipt struct {
	LayerName            string
	Width                int
	Folded               bool
	EliminatedSignPasses int
	RefusalReason        string
}

// FoldSignsIntoNormGain folds pre-rotation signs into normGain at weight-load
// time when every downstream consumer of the norm output is a rotated projection
// of the exact same width and none require the unsigned normed activation.
//
// When unsafe, it fails closed with ErrSignFoldUnsafe and returns an unmuted
// copy of normGain alongside the refusal reason in the receipt.
func FoldSignsIntoNormGain(spec SignFoldSpec, normGain, signs []float32) ([]float32, SignFoldReceipt, error) {
	receipt := SignFoldReceipt{
		LayerName: spec.LayerName,
		Width:     spec.Width,
	}

	if spec.Width <= 0 {
		return nil, receipt, fmt.Errorf("metalgemm: sign fold width must be positive, got %d", spec.Width)
	}
	if len(normGain) != spec.Width || len(signs) != spec.Width {
		return nil, receipt, fmt.Errorf("metalgemm: sign fold len mismatch: gain=%d signs=%d want=%d",
			len(normGain), len(signs), spec.Width)
	}
	if len(spec.Consumers) == 0 {
		receipt.RefusalReason = "no consumers declared"
		return append([]float32(nil), normGain...), receipt, fmt.Errorf("%w: %s", ErrSignFoldUnsafe, receipt.RefusalReason)
	}

	for _, c := range spec.Consumers {
		if c.KeepNormed {
			receipt.RefusalReason = fmt.Sprintf("consumer %q keeps unsigned normed activation", c.Name)
			return append([]float32(nil), normGain...), receipt, fmt.Errorf("%w: %s", ErrSignFoldUnsafe, receipt.RefusalReason)
		}
		if !c.Rotated {
			receipt.RefusalReason = fmt.Sprintf("consumer %q is unrotated", c.Name)
			return append([]float32(nil), normGain...), receipt, fmt.Errorf("%w: %s", ErrSignFoldUnsafe, receipt.RefusalReason)
		}
		if c.Width != spec.Width {
			receipt.RefusalReason = fmt.Sprintf("consumer %q width %d != norm width %d", c.Name, c.Width, spec.Width)
			return append([]float32(nil), normGain...), receipt, fmt.Errorf("%w: %s", ErrSignFoldUnsafe, receipt.RefusalReason)
		}
	}

	folded := make([]float32, spec.Width)
	for i := 0; i < spec.Width; i++ {
		g := normGain[i]
		s := signs[i]
		if math.IsNaN(float64(g)) || math.IsInf(float64(g), 0) ||
			math.IsNaN(float64(s)) || math.IsInf(float64(s), 0) {
			return nil, receipt, fmt.Errorf("metalgemm: non-finite norm gain or sign at index %d", i)
		}
		folded[i] = g * s
	}

	receipt.Folded = true
	receipt.EliminatedSignPasses = len(spec.Consumers)
	return folded, receipt, nil
}
