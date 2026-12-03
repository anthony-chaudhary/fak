package agent

import (
	"math"
	"testing"
)

func TestA6SelectDecodeKernel(t *testing.T) {
	m1, err := SelectA6DecodeKernel(1, 128, 64)
	if err != nil {
		t.Fatalf("SelectA6DecodeKernel M=1: %v", err)
	}
	if m1.Mode != A6ModeGEMV1D || m1.UseSharedMemory || m1.RegisterAccumulators != 128 {
		t.Fatalf("unexpected M=1 dispatch: %+v", m1)
	}

	m4, err := SelectA6DecodeKernel(4, 128, 64)
	if err != nil {
		t.Fatalf("SelectA6DecodeKernel M=4: %v", err)
	}
	if m4.Mode != A6ModeTiledGEMM || !m4.UseSharedMemory || m4.RegisterAccumulators != 0 {
		t.Fatalf("unexpected M=4 dispatch: %+v", m4)
	}
}

func TestA6RunDecodeDispatch(t *testing.T) {
	// M=1: x=[1,2,3], W=[[1,0,1],[0,2,1]] -> [4, 7]
	dst1 := make([]float32, 2)
	plan1, err := RunA6DecodeDispatch(dst1, []float32{1, 2, 3}, []float32{1, 0, 1, 0, 2, 1}, 1, 2, 3)
	if err != nil {
		t.Fatalf("RunA6DecodeDispatch M=1: %v", err)
	}
	if plan1.Mode != A6ModeGEMV1D || plan1.UseSharedMemory {
		t.Fatalf("expected M=1 GEMV1D without shared memory, got %+v", plan1)
	}
	if math.Abs(float64(dst1[0]-4)) > 1e-6 || math.Abs(float64(dst1[1]-7)) > 1e-6 {
		t.Fatalf("unexpected M=1 output: %v", dst1)
	}

	// M=2: A=[[1,2,3],[2,1,0]], B=[[1,0,1],[0,2,1]] -> [[4,7],[2,2]]
	dst2 := make([]float32, 4)
	plan2, err := RunA6DecodeDispatch(dst2, []float32{1, 2, 3, 2, 1, 0}, []float32{1, 0, 1, 0, 2, 1}, 2, 2, 3)
	if err != nil {
		t.Fatalf("RunA6DecodeDispatch M=2: %v", err)
	}
	if plan2.Mode != A6ModeTiledGEMM || !plan2.UseSharedMemory {
		t.Fatalf("expected M=2 TiledGEMM with shared memory, got %+v", plan2)
	}
	want := []float32{4, 7, 2, 2}
	for i, w := range want {
		if math.Abs(float64(dst2[i]-w)) > 1e-6 {
			t.Fatalf("dst2[%d] = %v, want %v", i, dst2[i], w)
		}
	}
}

func TestA6ValidationErrors(t *testing.T) {
	if _, err := SelectA6DecodeKernel(0, 4, 4); err == nil {
		t.Fatal("expected error for m=0")
	}
	if err := RunA6DecodeGEMV1D(make([]float32, 1), make([]float32, 2), make([]float32, 4), 1, 2); err == nil {
		t.Fatal("expected error for weight length mismatch")
	}
	if _, err := RunA6DecodeDispatch(make([]float32, 2), make([]float32, 3), make([]float32, 4), 1, 2, 3); err == nil {
		t.Fatal("expected error for b length mismatch")
	}
}
