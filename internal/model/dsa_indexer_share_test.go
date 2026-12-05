package model

import (
	"reflect"
	"sync"
	"testing"
)

func dsaShareFixture() (scores [][]float64, queryPositions, keyPositions []int, topK int) {
	keyPositions = []int{0, 1, 2, 3, 4, 5}
	queryPositions = []int{5}
	scores = [][]float64{{10, 40, 5, 90, 20, 30}}
	topK = 3
	return scores, queryPositions, keyPositions, topK
}

func TestDsaIndexerShareAliasingLayersGetIdenticalSelection(t *testing.T) {
	scores, qPos, kPos, topK := dsaShareFixture()
	cache := newDSAIndexerGroupCache()

	const group = "layers-0-3"
	const step = 7
	var first, broadcast [][]int
	for layer := 0; layer < 4; layer++ {
		sel, ok := cache.Select(group, step, scores, qPos, kPos, topK)
		if !ok {
			t.Fatalf("layer %d: group selection failed", layer)
		}
		if layer == 0 {
			first = sel
			if want := [][]int{{3, 1, 5}}; !reflect.DeepEqual(sel, want) {
				t.Fatalf("group selection = %v, want %v", sel, want)
			}
			continue
		}
		if !reflect.DeepEqual(sel, first) {
			t.Fatalf("aliasing layer %d got %v, want identical to layer 0 %v", layer, sel, first)
		}
		broadcast = sel
	}

	first[0][0] = 999
	again, ok := cache.Select(group, step, scores, qPos, kPos, topK)
	if !ok {
		t.Fatal("re-select after mutation failed")
	}
	if again[0][0] == 999 {
		t.Fatalf("cached selection aliases a caller's mutable slice: %v", again)
	}

	broadcast[0][0] = 999
	after, ok := cache.Select(group, step, scores, qPos, kPos, topK)
	if !ok {
		t.Fatal("re-select after mutating a broadcast view failed")
	}
	if want := [][]int{{3, 1, 5}}; !reflect.DeepEqual(after, want) {
		t.Fatalf("mutating a broadcast view corrupted the group selection: got %v, want %v", after, want)
	}
}

func TestDsaIndexerShareComputesOncePerGroupPerStep(t *testing.T) {
	scores, qPos, kPos, topK := dsaShareFixture()
	cache := newDSAIndexerGroupCache()

	const group = "layers-0-3"
	const step = 7
	for layer := 0; layer < 8; layer++ {
		if _, ok := cache.Select(group, step, scores, qPos, kPos, topK); !ok {
			t.Fatalf("layer %d selection failed", layer)
		}
	}
	if got := cache.Computes(); got != 1 {
		t.Fatalf("computes = %d, want 1 (aliasing layers must share one selection)", got)
	}
}

func TestDsaIndexerShareNewStepRecomputes(t *testing.T) {
	scores, qPos, kPos, topK := dsaShareFixture()
	cache := newDSAIndexerGroupCache()

	const group = "layers-0-3"
	if _, ok := cache.Select(group, 7, scores, qPos, kPos, topK); !ok {
		t.Fatal("step 7 selection failed")
	}
	if got := cache.Computes(); got != 1 {
		t.Fatalf("computes after step 7 = %d, want 1", got)
	}
	if _, ok := cache.Select(group, 8, scores, qPos, kPos, topK); !ok {
		t.Fatal("step 8 selection failed")
	}
	if got := cache.Computes(); got != 2 {
		t.Fatalf("computes after new step = %d, want 2 (new step must recompute)", got)
	}
	if _, ok := cache.Select(group, 8, scores, qPos, kPos, topK); !ok {
		t.Fatal("step 8 re-selection failed")
	}
	if got := cache.Computes(); got != 2 {
		t.Fatalf("computes after re-selecting step 8 = %d, want 2", got)
	}
}

func TestDsaIndexerShareChangedGroupKeyRecomputes(t *testing.T) {
	scores, qPos, kPos, topK := dsaShareFixture()
	cache := newDSAIndexerGroupCache()

	if _, ok := cache.Select("layers-0-3", 7, scores, qPos, kPos, topK); !ok {
		t.Fatal("group A selection failed")
	}
	if _, ok := cache.Select("layers-4-7", 7, scores, qPos, kPos, topK); !ok {
		t.Fatal("group B selection failed")
	}
	if got := cache.Computes(); got != 2 {
		t.Fatalf("computes across two groups = %d, want 2 (changed group key must recompute)", got)
	}
}

func TestDsaIndexerShareLayerOutsideGroupDoesNotShare(t *testing.T) {
	scores, qPos, kPos, topK := dsaShareFixture()
	cache := newDSAIndexerGroupCache()

	const step = 7
	if _, ok := cache.Select("layers-0-3", step, scores, qPos, kPos, topK); !ok {
		t.Fatal("group A layer 0 failed")
	}
	if _, ok := cache.Select("layers-0-3", step, scores, qPos, kPos, topK); !ok {
		t.Fatal("group A layer 1 failed")
	}
	if got := cache.Computes(); got != 1 {
		t.Fatalf("group A computes = %d, want 1", got)
	}

	outsideScores := [][]float64{{90, 40, 5, 10, 20, 30}}
	outside, ok := cache.Select("layers-8-11", step, outsideScores, qPos, kPos, topK)
	if !ok {
		t.Fatal("outside-group selection failed")
	}
	if got := cache.Computes(); got != 2 {
		t.Fatalf("computes after outside-group layer = %d, want 2 (outside layer must not share)", got)
	}
	if cache.Digest("layers-8-11", step) == "" {
		t.Fatal("outside group has no cached digest of its own")
	}
	if cache.Digest("layers-0-3", step) == cache.Digest("layers-8-11", step) {
		t.Fatal("outside group shares group A's digest; it must hold its own selection")
	}
	if want := [][]int{{0, 1, 5}}; !reflect.DeepEqual(outside, want) {
		t.Fatalf("outside-group selection = %v, want its own %v", outside, want)
	}
	groupA, ok := cache.Select("layers-0-3", step, scores, qPos, kPos, topK)
	if !ok || !reflect.DeepEqual(groupA, [][]int{{3, 1, 5}}) {
		t.Fatalf("group A selection after outside compute = %v (ok=%v), want [[3 1 5]]", groupA, ok)
	}
	if got := cache.Computes(); got != 2 {
		t.Fatalf("computes after re-reading group A = %d, want 2", got)
	}
}

func TestDsaIndexerShareInvalidateForcesRecompute(t *testing.T) {
	scores, qPos, kPos, topK := dsaShareFixture()
	cache := newDSAIndexerGroupCache()

	const group = "layers-0-3"
	const step = 7
	if _, ok := cache.Select(group, step, scores, qPos, kPos, topK); !ok {
		t.Fatal("initial selection failed")
	}
	if got := cache.Computes(); got != 1 {
		t.Fatalf("computes = %d, want 1", got)
	}
	cache.Invalidate(group)
	if cache.Digest(group, step) != "" {
		t.Fatal("digest survived invalidation")
	}
	if _, ok := cache.Select(group, step, scores, qPos, kPos, topK); !ok {
		t.Fatal("post-invalidate selection failed")
	}
	if got := cache.Computes(); got != 2 {
		t.Fatalf("computes after invalidate = %d, want 2", got)
	}
}

func TestDsaIndexerShareFailsClosedOnBadInput(t *testing.T) {
	scores, qPos, kPos, topK := dsaShareFixture()
	cache := newDSAIndexerGroupCache()

	if _, ok := cache.Select("", 7, scores, qPos, kPos, topK); ok {
		t.Fatal("empty group id should fail closed")
	}
	if _, ok := cache.Select("layers-0-3", 7, scores, qPos, kPos, 0); ok {
		t.Fatal("non-positive topK should fail closed")
	}
	if got := cache.Computes(); got != 0 {
		t.Fatalf("computes after rejected inputs = %d, want 0", got)
	}
}

func TestDsaIndexerShareConcurrentAliasingLayersComputeOnce(t *testing.T) {
	scores, qPos, kPos, topK := dsaShareFixture()
	cache := newDSAIndexerGroupCache()

	const group = "layers-0-3"
	const step = 7
	const layers = 16
	var wg sync.WaitGroup
	results := make([][][]int, layers)
	oks := make([]bool, layers)
	for layer := 0; layer < layers; layer++ {
		wg.Add(1)
		go func(i int) {
			defer wg.Done()
			results[i], oks[i] = cache.Select(group, step, scores, qPos, kPos, topK)
		}(layer)
	}
	wg.Wait()

	for i := 0; i < layers; i++ {
		if !oks[i] {
			t.Fatalf("concurrent layer %d selection failed", i)
		}
		if !reflect.DeepEqual(results[i], results[0]) {
			t.Fatalf("concurrent layer %d got %v, want identical to layer 0 %v", i, results[i], results[0])
		}
	}
	if got := cache.Computes(); got != 1 {
		t.Fatalf("concurrent computes = %d, want 1 (compute-once must hold under contention)", got)
	}
}

func TestDsaIndexerShareGroupFromArchDescriptor(t *testing.T) {
	scores, qPos, kPos, topK := dsaShareFixture()
	const step = 3

	cfg := Config{NumLayers: 5, IndexerTypes: []string{"full", "shared", "shared", "full", "shared"}}
	wantGroups := []string{"indexer-layer-0", "indexer-layer-0", "indexer-layer-0", "indexer-layer-3", "indexer-layer-3"}
	for layer, want := range wantGroups {
		if got, ok := dsaIndexerGroupForLayer(cfg, layer); !ok || got != want {
			t.Fatalf("layer %d group = %q, %v; want %q", layer, got, ok, want)
		}
	}
	cache := newDSAIndexerGroupCache()
	otherScores := [][]float64{{90, 40, 5, 10, 20, 30}}
	for layer := range wantGroups {
		layerScores, want := scores, [][]int{{3, 1, 5}}
		if layer >= 3 {
			layerScores, want = otherScores, [][]int{{0, 1, 5}}
		}
		got, ok := cache.SelectForLayer(cfg, layer, step, layerScores, qPos, kPos, topK)
		if !ok || !reflect.DeepEqual(got, want) {
			t.Fatalf("layer %d selection = %v, %v; want %v", layer, got, ok, want)
		}
	}
	if got := cache.Computes(); got != 2 {
		t.Fatalf("computes = %d, want 2", got)
	}

	for name, tc := range map[string]struct {
		cfg   Config
		layer int
	}{
		"leading shared layer has no full source":  {Config{NumLayers: 3, IndexerTypes: []string{"shared", "full", "shared"}}, 0},
		"dense layer publishes no selection":       {Config{NumLayers: 3, IndexerTypes: []string{"dense", "full", "shared"}}, 0},
		"dense layer clears the share source":      {Config{NumLayers: 3, IndexerTypes: []string{"full", "dense", "shared"}}, 2},
		"unknown indexer kind":                     {Config{NumLayers: 2, IndexerTypes: []string{"full", "sparse-ish"}}, 1},
		"unknown kind behind a shared layer":       {Config{NumLayers: 2, IndexerTypes: []string{"sparse-ish", "shared"}}, 1},
		"legal layer of a plan that starts shared": {Config{NumLayers: 3, IndexerTypes: []string{"shared", "full", "shared"}}, 2},
		"legal layer before an unknown kind":       {Config{NumLayers: 3, IndexerTypes: []string{"full", "shared", "sparse-ish"}}, 1},
		"no layer count":                           {Config{IndexerTypes: []string{"full", "shared"}}, 1},
		"negative layer":                           {cfg, -1},
		"layer past the model":                     {cfg, 5},
	} {
		refused := newDSAIndexerGroupCache()
		if group, ok := dsaIndexerGroupForLayer(tc.cfg, tc.layer); ok {
			t.Fatalf("%s: resolved group %q", name, group)
		}
		if sel, ok := refused.SelectForLayer(tc.cfg, tc.layer, step, scores, qPos, kPos, topK); ok || sel != nil {
			t.Fatalf("%s: SelectForLayer = %v, %v; want refusal", name, sel, ok)
		}
		if refused.Computes() != 0 {
			t.Fatalf("%s: a refused layer computed a selection", name)
		}
	}
	densePlan := Config{NumLayers: 4, IndexerTypes: []string{"dense", "full", "shared"}}
	for layer, want := range map[int]string{1: "indexer-layer-1", 2: "indexer-layer-1", 3: "indexer-layer-3"} {
		if got, ok := dsaIndexerGroupForLayer(densePlan, layer); !ok || got != want {
			t.Fatalf("dense-head plan layer %d = %q, %v; want %q", layer, got, ok, want)
		}
	}
}
