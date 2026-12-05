package compute

import (
	"sync"
	"testing"
)

func TestHotPathNext100Bug38_FlashAttentionExecuteMLAAndRace(t *testing.T) {
	cfg := FlashAttentionConfig{
		NumQueryHeads:    2,
		NumKVHeads:       2,
		HeadDim:          8,
		ValueDim:         8,
		LatentDim:        4,
		DecoupledRopeDim: 2,
		Topology:         TopologyMLA,
	}
	eng, err := NewFlashAttentionEngine(cfg)
	if err != nil {
		t.Fatalf("NewFlashAttentionEngine failed: %v", err)
	}

	q := make([]float32, 1*2*8)
	kvLatent := make([]float32, 2*4)
	kRope := make([]float32, 2*2)
	wUK := make([]float32, 4*2*6)
	wUV := make([]float32, 4*2*8)

	if _, err := eng.ExecuteMLA(q, kvLatent, kRope, wUK, wUV, 1, 0); err == nil {
		t.Fatal("expected error for kvTokens=0, got nil")
	}
	if _, err := eng.ExecuteMLA(q, kvLatent, kRope, wUK, wUV, 1, -1); err == nil {
		t.Fatal("expected error for negative kvTokens, got nil")
	}
	if _, err := eng.ExecuteMLA(q, make([]float32, 1), kRope, wUK, wUV, 1, 2); err == nil {
		t.Fatal("expected error for short kvLatent, got nil")
	}
	if _, err := eng.ExecuteMLA(q, kvLatent, make([]float32, 1), wUK, wUV, 1, 2); err == nil {
		t.Fatal("expected error for short kRope, got nil")
	}
	if _, err := eng.ExecuteMLA(q, kvLatent, kRope, make([]float32, 1), wUV, 1, 2); err == nil {
		t.Fatal("expected error for short wUK, got nil")
	}
	if _, err := eng.ExecuteMLA(q, kvLatent, kRope, wUK, make([]float32, 1), 1, 2); err == nil {
		t.Fatal("expected error for short wUV, got nil")
	}

	mhaCfg := FlashAttentionConfig{
		NumQueryHeads: 2,
		NumKVHeads:    2,
		HeadDim:       8,
		ValueDim:      8,
	}
	mhaEng, err := NewFlashAttentionEngine(mhaCfg)
	if err != nil {
		t.Fatalf("NewFlashAttentionEngine MHA failed: %v", err)
	}
	k := make([]float32, 2*2*8)
	v := make([]float32, 2*2*8)

	var wg sync.WaitGroup
	for g := 0; g < 4; g++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for i := 0; i < 10; i++ {
				if _, execErr := mhaEng.Execute(q, k, v, 1, 2); execErr != nil {
					t.Errorf("Execute failed: %v", execErr)
					return
				}
				_ = mhaEng.Stats()
			}
		}()
	}
	wg.Wait()
}

func TestHotPathNext100Bug39_SelectiveStateUpdateDecodeShortDZ(t *testing.T) {
	const batch = 2
	const dim = 4
	const dstate = 3

	state := make([]float32, batch*dim*dstate)
	x := make([]float32, batch*dim)
	dt := make([]float32, batch*dim)
	a := make([]float32, dim*dstate)
	b := make([]float32, batch*dstate)
	c := make([]float32, batch*dstate)

	if _, err := SelectiveStateUpdateDecode(state, nil, x, dt, a, b, c, []float32{1}, nil, batch, dim, dstate); err == nil {
		t.Fatal("expected error for short d slice, got nil")
	}
	if _, err := SelectiveStateUpdateDecode(state, nil, x, dt, a, b, c, nil, []float32{1, 2}, batch, dim, dstate); err == nil {
		t.Fatal("expected error for short z slice, got nil")
	}
}
