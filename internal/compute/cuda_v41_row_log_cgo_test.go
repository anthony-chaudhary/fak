//go:build cuda && cgo

package compute

import (
	"math"
	"math/rand"
	"testing"
)

// Env gate: the capability probe is false unless FAK_CUDA_V41_ROW_LOG=on, so default callers keep
// the host upload. CPU-only portion; device round trips are in the G4 witness below.
func TestCUDAV41RowLogAvailableFollowsEnvGate(t *testing.T) {
	var nilBackend *cudaBackend
	if nilBackend.V41RowLogAvailable() {
		t.Fatal("nil backend must not report the row log")
	}
	t.Setenv("FAK_CUDA_V41_ROW_LOG", "")
	if cudaV41RowLogEnabled() {
		t.Fatal("unset env must keep the row log off")
	}
	t.Setenv("FAK_CUDA_V41_ROW_LOG", "on")
	if !cudaV41RowLogEnabled() {
		t.Fatal("FAK_CUDA_V41_ROW_LOG=on must enable the row log")
	}
}

// G4 witness (not run on the workstation): Copy and Gather are byte-exact against a host reference
// for random spans. Run on the G4 host with -tags "cuda cgo".
// fak-test:runtime slow est=10s lane=gpu
func TestCUDAV41RowLogCopyGatherRoundTrip(t *testing.T) {
	t.Setenv("FAK_CUDA_V41_ROW_LOG", "on")
	cb := cudaOrSkip(t)
	const rows, width = 24, 16
	rng := rand.New(rand.NewSource(20261130))
	host := make([]float32, rows*width)
	for i := range host {
		host[i] = math.Float32frombits(rng.Uint32())
	}
	src, err := cb.V41RowLogAlloc(rows, width)
	if err != nil {
		t.Fatalf("alloc src: %v", err)
	}
	dst, err := cb.V41RowLogAlloc(rows, width)
	if err != nil {
		t.Fatalf("alloc dst: %v", err)
	}
	staged := cb.Upload(NewF32(cb, []int{rows, width}, host), F32)
	t.Cleanup(func() { cb.Free(staged) })
	if err := cb.V41RowLogCopy(src, 0, staged, 0, rows); err != nil {
		t.Fatalf("stage src: %v", err)
	}
	if err := cb.V41RowLogCopy(dst, 3, src, 10, 5); err != nil {
		t.Fatalf("copy: %v", err)
	}
	got := cb.Read(dst)
	for r := 0; r < 5; r++ {
		for c := 0; c < width; c++ {
			want := host[(10+r)*width+c]
			if math.Float32bits(got[(3+r)*width+c]) != math.Float32bits(want) {
				t.Fatalf("copy row %d col %d not byte-exact", r, c)
			}
		}
	}
	spans := []V41RowSpan{{Src: src, Row: 20, Rows: 4}, {Src: src, Row: 0, Rows: 2}}
	panel, err := cb.V41RowLogGather(spans, width)
	if err != nil {
		t.Fatalf("gather: %v", err)
	}
	pg := cb.Read(panel)
	wantRows := []int{20, 21, 22, 23, 0, 1}
	for i, srcRow := range wantRows {
		for c := 0; c < width; c++ {
			if math.Float32bits(pg[i*width+c]) != math.Float32bits(host[srcRow*width+c]) {
				t.Fatalf("gather panel row %d (src %d) col %d not byte-exact", i, srcRow, c)
			}
		}
	}
	cb.Free(panel)
	cb.Free(dst)
	cb.Free(src)
}
