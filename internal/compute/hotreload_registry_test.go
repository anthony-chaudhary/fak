package compute

import (
	"slices"
	"sync"
	"testing"
)

func TestHotReloadSlotCatalogCompleteness(t *testing.T) {
	catalog := HotReloadSlotCatalog()
	if len(catalog) != cudaHRSlotCount {
		t.Fatalf("catalog len=%d, want %d", len(catalog), cudaHRSlotCount)
	}
	seen := make(map[string]int, len(catalog))
	for i, spec := range catalog {
		if spec.SlotID != i {
			t.Fatalf("slot %d has SlotID=%d", i, spec.SlotID)
		}
		if spec.Op != cudaHROpNames[i] {
			t.Fatalf("slot %d has Op=%q, want %q", i, spec.Op, cudaHROpNames[i])
		}
		if spec.DefaultSymbol != defaultCUDAHotReloadSymbol(spec.Op) {
			t.Fatalf("slot %s has DefaultSymbol=%q, want %q", spec.Op, spec.DefaultSymbol, defaultCUDAHotReloadSymbol(spec.Op))
		}
		if spec.ABISignature == "" || spec.WitnessScope == "" || len(spec.ModelFamilies) == 0 || len(spec.Backends) == 0 {
			t.Fatalf("slot %s has incomplete metadata: %+v", spec.Op, spec)
		}
		seen[spec.Op]++
	}
	for _, op := range cudaHROpNames {
		if seen[op] != 1 {
			t.Fatalf("op %q seen %d times in catalog", op, seen[op])
		}
	}

	catalog[0].ModelFamilies[0] = "mutated"
	fresh := HotReloadSlotCatalog()
	if fresh[0].ModelFamilies[0] == "mutated" {
		t.Fatal("HotReloadSlotCatalog returned shared slice backing")
	}
}

func TestHotReloadSlotsForFamily(t *testing.T) {
	if got := HotReloadSlotsForFamily(""); len(got) != 0 {
		t.Fatalf("empty family returned %d slots", len(got))
	}
	ink2 := HotReloadSlotsForFamily("INKLING2")
	var ops []string
	for _, s := range ink2 {
		ops = append(ops, s.Op)
	}
	for _, want := range []string{"rmsnorm", "add", "q8_0_gemv", "routed_expert_gemv", "cascade_attend", "inkling2_iq_expert_gemv", "inkling2_attend_decode"} {
		if !slices.Contains(ops, want) {
			t.Fatalf("inkling2 family missing %q in %v", want, ops)
		}
	}
	dense := HotReloadSlotsForFamily("dense")
	ops = ops[:0]
	for _, s := range dense {
		ops = append(ops, s.Op)
	}
	for _, want := range []string{"q4k_mmq_prefill", "q8_0_mmq_prefill"} {
		if !slices.Contains(ops, want) {
			t.Fatalf("dense family missing %q in %v", want, ops)
		}
	}
	q35 := HotReloadSlotsForFamily("qwen35")
	ops = ops[:0]
	for _, s := range q35 {
		ops = append(ops, s.Op)
	}
	for _, want := range []string{"rmsnorm", "add", "gdn_decode", "qknorm_rope_cache"} {
		if !slices.Contains(ops, want) {
			t.Fatalf("qwen35 family missing %q in %v", want, ops)
		}
	}
}

func TestGraphGenerationTrackerLifecycle(t *testing.T) {
	var tracker GraphGenerationTracker
	if !tracker.Stale(0) {
		t.Fatal("uncaptured tracker should report Stale(0)=true")
	}
	if tracker.Current() != 0 {
		t.Fatalf("uncaptured Current()=%d, want 0", tracker.Current())
	}

	tracker.MarkCaptured(0)
	if tracker.Stale(0) {
		t.Fatal("captured gen=0 should not be stale for current=0")
	}
	if !tracker.Stale(1) {
		t.Fatal("captured gen=0 should be stale for current=1")
	}

	tracker.MarkCaptured(7)
	if tracker.Current() != 7 {
		t.Fatalf("Current()=%d, want 7", tracker.Current())
	}
	if tracker.Stale(7) {
		t.Fatal("captured gen=7 should not be stale for current=7")
	}
	if !tracker.Stale(8) {
		t.Fatal("captured gen=7 should be stale for current=8")
	}

	tracker.Reset()
	if !tracker.Stale(7) || !tracker.Stale(0) {
		t.Fatal("reset tracker should report stale")
	}
	if tracker.Current() != 0 {
		t.Fatalf("reset Current()=%d, want 0", tracker.Current())
	}
}

func TestGraphGenerationTrackerConcurrent(t *testing.T) {
	var tracker GraphGenerationTracker
	var wg sync.WaitGroup
	for g := range 8 {
		wg.Add(1)
		go func(id int) {
			defer wg.Done()
			for i := range 200 {
				gen := uint64(id*200 + i)
				tracker.MarkCaptured(gen)
				_ = tracker.Stale(gen)
				_ = tracker.Current()
				if i%10 == 0 {
					tracker.Reset()
				}
			}
		}(g)
	}
	wg.Wait()
}

func TestCUDAHotReloadStatusIncludesRegistryMetadata(t *testing.T) {
	_ = CUDAHotReloadGraphGeneration()
	_, slots := CUDAHotReloadStatus()
	if len(slots) != cudaHRSlotCount {
		t.Fatalf("slots len=%d, want %d", len(slots), cudaHRSlotCount)
	}
	for i, s := range slots {
		if len(s.ModelFamilies) == 0 || s.WitnessScope == "" {
			t.Fatalf("slot %d (%s) missing registry metadata: %+v", i, s.Op, s)
		}
	}
}

func TestHotReloadPrefillAndCascadeSlotsAndSM120Arch(t *testing.T) {
	if got := nvrtcArchFlag("sm_120"); got != "--gpu-architecture=compute_120" {
		t.Fatalf("nvrtcArchFlag(sm_120) = %q, want --gpu-architecture=compute_120", got)
	}
	if got := nvrtcArchFlag(" SM_120 "); got != "--gpu-architecture=compute_120" {
		t.Fatalf("nvrtcArchFlag( SM_120 ) = %q, want --gpu-architecture=compute_120", got)
	}
	cases := []struct {
		op    string
		slot  int
		scope string
	}{
		{"q4k_mmq_prefill", cudaHRSlotQ4KMMQPrefill, "prefill"},
		{"cascade_attend", cudaHRSlotCascadeAttend, "attention"},
		{"q8_0_mmq_prefill", cudaHRSlotQ80MMQPrefill, "prefill"},
	}
	for _, tc := range cases {
		idx, canon, err := parseCUDAHotReloadSlot(tc.op)
		if err != nil || idx != tc.slot || canon != tc.op {
			t.Fatalf("parseCUDAHotReloadSlot(%q) = (%d,%q,%v)", tc.op, idx, canon, err)
		}
		spec, ok := hotReloadSlotSpec(tc.slot)
		if !ok {
			t.Fatalf("hotReloadSlotSpec(%d) not found", tc.slot)
		}
		if spec.Op != tc.op || spec.DefaultSymbol != "k_"+tc.op || spec.WitnessScope != tc.scope {
			t.Fatalf("unexpected spec for %s: %+v", tc.op, spec)
		}
		if spec.ABISignature == "" || !slices.Contains(spec.Backends, "cuda") {
			t.Fatalf("incomplete ABI/backend for %s: %+v", tc.op, spec)
		}
	}
}
