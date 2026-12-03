package metalgemm

import (
	"math"
	"testing"
)

func TestB9RotateOnceAndStackedQ2Gemv(t *testing.T) {
	const inDim = 64
	const blockSize = 32

	x := make([]float32, inDim)
	signs := make([]float32, inDim)
	for i := range x {
		x[i] = float32(i%9-4) * 0.25
		if i%2 == 0 {
			signs[i] = 1
		} else {
			signs[i] = -1
		}
	}

	cache := NewRotatedInputCache()
	key := RotatedInputKey{InputID: 42, Epoch: 1, BlockSize: blockSize}

	// Simulate Q, K, V, Z siblings sharing the same distinct input.
	var rotQ, rotK, rotV, rotZ []float32
	var err error
	if rotQ, err = cache.GetOrRotate(key, x, signs); err != nil {
		t.Fatalf("Q rotate failed: %v", err)
	}
	if rotK, err = cache.GetOrRotate(key, x, signs); err != nil {
		t.Fatalf("K rotate failed: %v", err)
	}
	if rotV, err = cache.GetOrRotate(key, x, signs); err != nil {
		t.Fatalf("V rotate failed: %v", err)
	}
	if rotZ, err = cache.GetOrRotate(key, x, signs); err != nil {
		t.Fatalf("Z rotate failed: %v", err)
	}

	if cache.Rotations != 1 || cache.CacheHits != 3 {
		t.Fatalf("expected 1 rotation and 3 cache hits, got rotations=%d hits=%d", cache.Rotations, cache.CacheHits)
	}
	if &rotQ[0] != &rotK[0] || &rotQ[0] != &rotV[0] || &rotQ[0] != &rotZ[0] {
		t.Fatal("expected cached rotated slice to be reused across siblings")
	}

	// Distinct epoch triggers a fresh rotation.
	keyNext := RotatedInputKey{InputID: 42, Epoch: 2, BlockSize: blockSize}
	if _, err := cache.GetOrRotate(keyNext, x, signs); err != nil {
		t.Fatalf("epoch 2 rotate failed: %v", err)
	}
	if cache.Rotations != 2 {
		t.Fatalf("expected 2 rotations after new epoch, got %d", cache.Rotations)
	}

	makeSib := func(name string, outRows int, seed byte) Q2SiblingMatrix {
		nblk := inDim / 32
		codes := make([]byte, outRows*nblk*8)
		scales := make([]float32, outRows*nblk)
		for i := range codes {
			// Emit ternary codes in {1,2,3}
			c0 := ((seed + byte(i)) % 3) + 1
			c1 := ((seed + byte(i+1)) % 3) + 1
			c2 := ((seed + byte(i+2)) % 3) + 1
			c3 := ((seed + byte(i+3)) % 3) + 1
			codes[i] = c0 | (c1 << 2) | (c2 << 4) | (c3 << 6)
		}
		for i := range scales {
			scales[i] = 0.5 + float32(i%3)*0.25
		}
		return Q2SiblingMatrix{Name: name, Out: outRows, In: inDim, Codes: codes, Scales: scales}
	}

	qMat := makeSib("q", 3, 1)
	kMat := makeSib("k", 2, 2)
	vMat := makeSib("v", 2, 3)
	zMat := makeSib("z", 4, 4)

	stackedDesc, err := BuildStackedQ2GemvDescriptor([]Q2SiblingMatrix{qMat, kMat, vMat, zMat})
	if err != nil {
		t.Fatalf("BuildStackedQ2GemvDescriptor failed: %v", err)
	}
	if stackedDesc.TotalOut != 11 || stackedDesc.LaunchesSaved != 3 {
		t.Fatalf("unexpected descriptor summary: %+v", stackedDesc)
	}

	stackedOut := make([]float32, stackedDesc.TotalOut)
	if err := ExecuteStackedQ2Gemv(stackedDesc, rotQ, stackedOut); err != nil {
		t.Fatalf("ExecuteStackedQ2Gemv failed: %v", err)
	}

	// Compare against individual single-matrix GEMVs.
	for i, sib := range []Q2SiblingMatrix{qMat, kMat, vMat, zMat} {
		singleDesc, err := BuildStackedQ2GemvDescriptor([]Q2SiblingMatrix{sib})
		if err != nil {
			t.Fatalf("single BuildStackedQ2GemvDescriptor(%s) failed: %v", sib.Name, err)
		}
		singleOut := make([]float32, sib.Out)
		if err := ExecuteStackedQ2Gemv(singleDesc, rotQ, singleOut); err != nil {
			t.Fatalf("single ExecuteStackedQ2Gemv(%s) failed: %v", sib.Name, err)
		}
		off := stackedDesc.OutputOffsets[i]
		for r := 0; r < sib.Out; r++ {
			if diff := math.Abs(float64(stackedOut[off+r] - singleOut[r])); diff > 1e-6 {
				t.Fatalf("sibling %s row %d mismatch: stacked=%v single=%v", sib.Name, r, stackedOut[off+r], singleOut[r])
			}
		}
	}
}
