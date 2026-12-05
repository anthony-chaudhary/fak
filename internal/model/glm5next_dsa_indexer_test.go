package model

import (
	"testing"
)

func TestSelectGLM5NextDSATopK(t *testing.T) {
	const numIndexHeads = 2
	const indexHeadDim = 4
	const blockDim = numIndexHeads * indexHeadDim
	const totalBlocks = 8

	qIdx := make([]float32, blockDim)
	for i := range qIdx {
		qIdx[i] = 1.0
	}

	downsampledKeys := make([]float32, totalBlocks*blockDim)
	for b := 0; b < totalBlocks; b++ {
		var val float32
		switch b {
		case 0:
			val = 0.1
		case 1:
			val = 0.5
		case 2:
			val = 0.9
		case 3:
			val = 0.01
		default:
			val = 10.0
		}
		for i := 0; i < blockDim; i++ {
			downsampledKeys[b*blockDim+i] = val
		}
	}

	selected := SelectGLM5NextDSATopK(qIdx, downsampledKeys, totalBlocks, 3, numIndexHeads, indexHeadDim, 2)

	for _, b := range selected {
		if b > 3 {
			t.Fatalf("causal violation: selected future block %d (currentBlock=3)", b)
		}
	}

	hasCurrent := false
	for _, b := range selected {
		if b == 3 {
			hasCurrent = true
		}
	}
	if !hasCurrent {
		t.Fatalf("local block 3 was not retained: selected=%v", selected)
	}

	hasBlock2 := false
	for _, b := range selected {
		if b == 2 {
			hasBlock2 = true
		}
	}
	if !hasBlock2 {
		t.Fatalf("highest scoring block 2 was not selected: %v", selected)
	}
}
