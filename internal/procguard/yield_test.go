package procguard

import (
	"os"
	"runtime"
	"testing"
)

func TestYieldMemoryPIDHandling(t *testing.T) {
	cases := []struct {
		name string
		pids []int
	}{
		{name: "basic", pids: nil},
		{name: "invalid", pids: []int{0, -1, -9999}},
		{name: "current", pids: []int{os.Getpid()}},
		{name: "mixed", pids: []int{os.Getpid(), 0, -5, 99999999}},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			var m1, m2 runtime.MemStats
			runtime.ReadMemStats(&m1)
			YieldMemory(tc.pids...)
			runtime.ReadMemStats(&m2)
			if m2.NumGC <= m1.NumGC {
				t.Fatalf("expected GC count to advance (%d -> %d)", m1.NumGC, m2.NumGC)
			}
		})
	}
}

func TestYieldMemoryHeapAllocation(t *testing.T) {
	// Allocate memory on the heap
	alloc := make([]byte, 20<<20) // 20 MB
	alloc[0] = 1
	alloc[len(alloc)-1] = 1

	var m1, m2 runtime.MemStats
	runtime.ReadMemStats(&m1)

	// Release reference to allocation and invoke YieldMemory
	alloc = nil
	_ = alloc
	YieldMemory()

	runtime.ReadMemStats(&m2)
	// Verify that GC has run by checking NumGC increased
	if m2.NumGC <= m1.NumGC {
		t.Fatalf("expected NumGC to increase after YieldMemory: before=%d after=%d", m1.NumGC, m2.NumGC)
	}
}
