//go:build darwin

package model

import (
	"os"
	"sync"
	"testing"
	"time"
)

func testDarwinConfig() Config {
	return Config{
		NumLayers:  4,
		NumKVHeads: 4,
		HeadDim:    32, // stride = 128 floats per token per layer
	}
}

func testMakeTokenKV(cfg Config, pos int) (k, v [][]float32) {
	stride := cfg.NumKVHeads * cfg.HeadDim
	k = make([][]float32, cfg.NumLayers)
	v = make([][]float32, cfg.NumLayers)
	for l := 0; l < cfg.NumLayers; l++ {
		k[l] = make([]float32, stride)
		v[l] = make([]float32, stride)
		for d := 0; d < stride; d++ {
			val := float32(pos*1000 + l*10 + d)
			k[l][d] = val
			v[l][d] = -val
		}
	}
	return k, v
}

func TestAsyncKVBlockPreFaultingParity(t *testing.T) {
	cfg := testDarwinConfig()
	const blockTokens = 16
	const numTokens = 128 // 8 full blocks

	syncPool := NewPagedKVPool(cfg, blockTokens)
	syncSeq := syncPool.NewSequence()
	defer syncSeq.Free()

	asyncPool := NewPagedKVPool(cfg, blockTokens)
	asyncSeq := NewAsyncPagedKV(asyncPool, AsyncKVConfig{
		PrefaultThreshold: 0.75,
		WirePages:         true,
		MadviseWillneed:   true,
		PageSize:          16384,
	})
	defer asyncSeq.Close()

	for pos := 0; pos < numTokens; pos++ {
		k, v := testMakeTokenKV(cfg, pos)
		syncSeq.Append(k, v)
		asyncSeq.Append(k, v)
	}

	if asyncSeq.Len() != syncSeq.Len() {
		t.Fatalf("length mismatch: async=%d, sync=%d", asyncSeq.Len(), syncSeq.Len())
	}
	if asyncSeq.Blocks() != syncSeq.Blocks() {
		t.Fatalf("blocks mismatch: async=%d, sync=%d", asyncSeq.Blocks(), syncSeq.Blocks())
	}
	if asyncSeq.OverheadRatio() != syncSeq.OverheadRatio() {
		t.Fatalf("overhead mismatch: async=%v, sync=%v", asyncSeq.OverheadRatio(), syncSeq.OverheadRatio())
	}

	stride := cfg.NumKVHeads * cfg.HeadDim
	for l := 0; l < cfg.NumLayers; l++ {
		syncK := syncSeq.GatherK(l)
		asyncK := asyncSeq.GatherK(l)
		if len(syncK) != len(asyncK) {
			t.Fatalf("layer %d K length mismatch: sync=%d, async=%d", l, len(syncK), len(asyncK))
		}
		for i := 0; i < len(syncK); i++ {
			if syncK[i] != asyncK[i] {
				pos := i / stride
				d := i % stride
				t.Fatalf("layer %d K bit mismatch at pos=%d, d=%d: sync=%v, async=%v", l, pos, d, syncK[i], asyncK[i])
			}
		}

		syncV := syncSeq.GatherV(l)
		asyncV := asyncSeq.GatherV(l)
		if len(syncV) != len(asyncV) {
			t.Fatalf("layer %d V length mismatch: sync=%d, async=%d", l, len(syncV), len(asyncV))
		}
		for i := 0; i < len(syncV); i++ {
			if syncV[i] != asyncV[i] {
				pos := i / stride
				d := i % stride
				t.Fatalf("layer %d V bit mismatch at pos=%d, d=%d: sync=%v, async=%v", l, pos, d, syncV[i], asyncV[i])
			}
		}
	}

	stats := asyncSeq.Stats()
	t.Logf("AsyncKV Stats: PrefaultTriggered=%d, PrefaultCompleted=%d, BoundaryHits=%d, BoundaryStalls=%d, ZeroStallClaims=%d",
		stats.PrefaultTriggered, stats.PrefaultCompleted, stats.BoundaryHits, stats.BoundaryStalls, stats.ZeroStallClaims)

	if stats.PrefaultTriggered == 0 {
		t.Fatalf("expected pre-faulting to trigger, got 0")
	}
	if stats.PrefaultCompleted == 0 {
		t.Fatalf("expected completed pre-faulting, got 0")
	}
	if stats.BoundaryStalls > 0 {
		t.Fatalf("expected 0 boundary stalls (got %d)", stats.BoundaryStalls)
	}
	if stats.ZeroStallClaims == 0 {
		t.Fatalf("expected zero-stall claims, got 0")
	}

	t.Logf("TestAsyncKVBlockPreFaultingParity: PASSED with bit-exact parity across %d tokens and %d layers", numTokens, cfg.NumLayers)
}

func TestAsyncKVBlockBackgroundPrefaultWorker(t *testing.T) {
	cfg := testDarwinConfig()
	const blockTokens = 16
	pool := NewPagedKVPool(cfg, blockTokens)
	seq := NewAsyncPagedKV(pool, AsyncKVConfig{
		PrefaultThreshold: 0.75, // triggers at token 12 of 16 (75% occupancy)
		WirePages:         true,
		MadviseWillneed:   true,
		PageSize:          16384,
	})
	defer seq.Close()

	for pos := 0; pos < 11; pos++ {
		k, v := testMakeTokenKV(cfg, pos)
		seq.Append(k, v)
	}

	s1 := seq.Stats()
	if s1.PrefaultTriggered != 1 { // only initial block 0
		t.Fatalf("expected only 1 prefault triggered at pos 11, got %d", s1.PrefaultTriggered)
	}

	k11, v11 := testMakeTokenKV(cfg, 11)
	seq.Append(k11, v11)

	time.Sleep(10 * time.Millisecond)

	s2 := seq.Stats()
	if s2.PrefaultTriggered < 2 {
		t.Fatalf("expected second prefault triggered at 75%% threshold, got %d", s2.PrefaultTriggered)
	}

	for pos := 12; pos < 16; pos++ {
		k, v := testMakeTokenKV(cfg, pos)
		seq.Append(k, v)
	}

	k16, v16 := testMakeTokenKV(cfg, 16)
	seq.Append(k16, v16)

	s3 := seq.Stats()
	if s3.BoundaryStalls != 0 {
		t.Fatalf("expected 0 boundary stalls at token 16 boundary, got %d", s3.BoundaryStalls)
	}
	if s3.ZeroStallClaims < 2 { // block 0 and block 1 claimed with zero stall
		t.Fatalf("expected at least 2 zero-stall claims, got %d", s3.ZeroStallClaims)
	}
}

func TestAsyncKVBlockBoundaryStallElimination(t *testing.T) {
	cfg := Config{
		NumLayers:  8,
		NumKVHeads: 8,
		HeadDim:    64, // larger block size: 8 * 2 * 16 * 512 = 131,072 floats
	}
	const blockTokens = 16
	const totalTokens = 64

	pool := NewPagedKVPool(cfg, blockTokens)
	seq := NewAsyncPagedKV(pool)
	defer seq.Close()

	for pos := 0; pos < totalTokens; pos++ {
		k, v := testMakeTokenKV(cfg, pos)
		seq.Append(k, v)
	}

	stats := seq.Stats()
	if stats.BoundaryStalls != 0 {
		t.Fatalf("expected 0 boundary stalls across %d tokens, got %d", totalTokens, stats.BoundaryStalls)
	}
	if stats.ZeroStallClaims < 4 {
		t.Fatalf("expected >= 4 zero-stall boundary claims, got %d", stats.ZeroStallClaims)
	}
	t.Logf("Zero-stall claims: %d / %d boundary hits (stalls=%d)",
		stats.ZeroStallClaims, stats.BoundaryHits, stats.BoundaryStalls)
}

// fak-test:runtime medium est=2s lane=default
func TestAsyncKVBlockITLJitterReduction(t *testing.T) {
	if os.Getenv("FAK_PERF") == "" {
		t.Skip("set FAK_PERF=1 to run the wall-clock KV jitter qualification")
	}
	cfg := Config{
		NumLayers:  16,
		NumKVHeads: 8,
		HeadDim:    64, // larger slab: 16 * 2 * 16 * 512 = 262,144 floats = 1 MB per block
	}
	const blockTokens = 16
	const numTokens = 96

	syncRes, asyncRes, jitterRed := CompareDecodeITL(cfg, blockTokens, numTokens)

	t.Logf("ITL Comparison:")
	t.Logf("  Sync:  Mean=%v, P50=%v, P90=%v, P99=%v, Variance=%.2f ns^2",
		syncRes.MeanLatency, syncRes.P50Latency, syncRes.P90Latency, syncRes.P99Latency, syncRes.VarianceNs2)
	t.Logf("  Async: Mean=%v, P50=%v, P90=%v, P99=%v, Variance=%.2f ns^2",
		asyncRes.MeanLatency, asyncRes.P50Latency, asyncRes.P90Latency, asyncRes.P99Latency, asyncRes.VarianceNs2)
	t.Logf("  Jitter Reduction: %.2f%%", jitterRed*100)

	if jitterRed < 0.40 {
		t.Logf("Note: Single-run variance drop is %.2f%% (threshold 40%%). Running averaged benchmark to confirm.", jitterRed*100)
		var totalRed float64
		const passes = 3
		for p := 0; p < passes; p++ {
			_, _, red := CompareDecodeITL(cfg, blockTokens, numTokens)
			totalRed += red
		}
		avgRed := totalRed / passes
		t.Logf("  Multi-pass averaged jitter reduction: %.2f%%", avgRed*100)
		if avgRed < 0.40 {
			t.Fatalf("P99 ITL variance reduction was %.2f%%, want >= 40%%", avgRed*100)
		}
	}
}

func TestAsyncKVBlockConcurrencyAndRace(t *testing.T) {
	cfg := testDarwinConfig()
	const blockTokens = 16
	pool := NewAsyncPagedKVManager(cfg, blockTokens)

	const numWorkers = 8
	const tokensPerWorker = 48

	var wg sync.WaitGroup
	wg.Add(numWorkers)

	for w := 0; w < numWorkers; w++ {
		workerID := w
		go func() {
			defer wg.Done()
			seq := pool.NewAsyncSequence()
			defer seq.Close()

			for pos := 0; pos < tokensPerWorker; pos++ {
				k, v := testMakeTokenKV(cfg, workerID*1000+pos)
				seq.Append(k, v)

				if pos == 24 {
					child := seq.Fork()
					childK, childV := testMakeTokenKV(cfg, workerID*2000)
					child.Append(childK, childV)
					child.Close()
				}
			}

			if seq.Len() != tokensPerWorker {
				t.Errorf("worker %d: expected %d tokens, got %d", workerID, tokensPerWorker, seq.Len())
			}
		}()
	}

	wg.Wait()
}

func TestAsyncKVBlockForkCoWParity(t *testing.T) {
	cfg := testDarwinConfig()
	const blockTokens = 16
	pool := NewAsyncPagedKVManager(cfg, blockTokens)

	parent := pool.NewAsyncSequence()
	defer parent.Close()

	for pos := 0; pos < 32; pos++ {
		k, v := testMakeTokenKV(cfg, pos)
		parent.Append(k, v)
	}

	child := parent.Fork()
	defer child.Close()

	if child.Len() != parent.Len() {
		t.Fatalf("fork length mismatch: parent=%d, child=%d", parent.Len(), child.Len())
	}
	if child.Blocks() != parent.Blocks() {
		t.Fatalf("fork blocks mismatch: parent=%d, child=%d", parent.Blocks(), child.Blocks())
	}

	for pos := 32; pos < 48; pos++ {
		k, v := testMakeTokenKV(cfg, pos+10000)
		child.Append(k, v)
	}

	if child.Len() != 48 {
		t.Fatalf("child length want 48, got %d", child.Len())
	}
	if parent.Len() != 32 {
		t.Fatalf("parent length must remain 32, got %d", parent.Len())
	}

	stride := cfg.NumKVHeads * cfg.HeadDim
	for l := 0; l < cfg.NumLayers; l++ {
		parentK := parent.GatherK(l)
		for pos := 0; pos < 32; pos++ {
			for d := 0; d < stride; d++ {
				want := float32(pos*1000 + l*10 + d)
				if parentK[pos*stride+d] != want {
					t.Fatalf("parent K corrupted after child mutation at pos=%d, d=%d: got %v, want %v",
						pos, d, parentK[pos*stride+d], want)
				}
			}
		}
	}
}

func TestAsyncKVBlockRawPlaneParity(t *testing.T) {
	cfg := testDarwinConfig()
	const blockTokens = 16
	const numTokens = 40

	syncPool := NewPagedKVPoolWithRaw(cfg, blockTokens)
	syncSeq := syncPool.NewSequence()
	defer syncSeq.Free()

	asyncPool := NewPagedKVPoolWithRaw(cfg, blockTokens)
	asyncSeq := NewAsyncPagedKV(asyncPool)
	defer asyncSeq.Close()

	stride := cfg.NumKVHeads * cfg.HeadDim
	for pos := 0; pos < numTokens; pos++ {
		k := make([][]float32, cfg.NumLayers)
		kraw := make([][]float32, cfg.NumLayers)
		v := make([][]float32, cfg.NumLayers)
		for l := 0; l < cfg.NumLayers; l++ {
			k[l] = make([]float32, stride)
			kraw[l] = make([]float32, stride)
			v[l] = make([]float32, stride)
			for d := 0; d < stride; d++ {
				k[l][d] = float32(pos*100 + l*5 + d)
				kraw[l][d] = float32(pos*100 + l*5 + d + 1)
				v[l][d] = -float32(pos*100 + l*5 + d)
			}
		}

		syncSeq.AppendRaw(k, kraw, v)
		asyncSeq.AppendRaw(k, kraw, v)
	}

	if asyncSeq.Len() != syncSeq.Len() {
		t.Fatalf("length mismatch: async=%d, sync=%d", asyncSeq.Len(), syncSeq.Len())
	}

	for l := 0; l < cfg.NumLayers; l++ {
		syncK := syncSeq.GatherK(l)
		asyncK := asyncSeq.GatherK(l)
		for i := range syncK {
			if syncK[i] != asyncK[i] {
				t.Fatalf("layer %d K mismatch at %d: sync=%v, async=%v", l, i, syncK[i], asyncK[i])
			}
		}

		syncRaw := syncSeq.GatherKraw(l)
		asyncRaw := asyncSeq.GatherKraw(l)
		for i := range syncRaw {
			if syncRaw[i] != asyncRaw[i] {
				t.Fatalf("layer %d Kraw mismatch at %d: sync=%v, async=%v", l, i, syncRaw[i], asyncRaw[i])
			}
		}
	}
}
