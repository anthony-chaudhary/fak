package ctxmmu

import (
	"context"
	"encoding/binary"
	"sync"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/abi"
)

type pinTrackResolver struct {
	abi.Resolver
	abi.CASPinner
	mu   sync.Mutex
	pins map[string]int
}

func (r *pinTrackResolver) Pin(digest string) {
	r.mu.Lock()
	r.pins[digest]++
	r.mu.Unlock()
	r.CASPinner.Pin(digest)
}

func (r *pinTrackResolver) Unpin(digest string) {
	r.mu.Lock()
	r.pins[digest]--
	r.mu.Unlock()
	r.CASPinner.Unpin(digest)
}

func (r *pinTrackResolver) pinCount(digest string) int {
	r.mu.Lock()
	defer r.mu.Unlock()
	return r.pins[digest]
}

type pinTrackBackend struct {
	abi.RegionBackend
	res *pinTrackResolver
}

func (b *pinTrackBackend) Resolver() abi.Resolver {
	return b.res
}

func TestCOWPageTableReleaseSessionThenSquashCandidateAccounting(t *testing.T) {
	tbl := NewCOWPageTable()
	if _, err := tbl.CreateSession("s1"); err != nil {
		t.Fatalf("CreateSession s1: %v", err)
	}
	tokens := make([]int, tbl.blockCapacity)
	for i := range tokens {
		tokens[i] = i + 1
	}
	if err := tbl.AppendTokens("s1", tokens); err != nil {
		t.Fatalf("AppendTokens s1: %v", err)
	}
	if _, err := tbl.ForkCandidate("s1", "c1"); err != nil {
		t.Fatalf("ForkCandidate c1: %v", err)
	}
	if err := tbl.ReleaseSession("s1"); err != nil {
		t.Fatalf("ReleaseSession s1: %v", err)
	}
	if err := tbl.SquashCandidate("c1"); err != nil {
		t.Fatalf("SquashCandidate c1: %v", err)
	}

	tbl.mu.RLock()
	allocBytes := tbl.totalAllocatedBytes
	physCount := len(tbl.physicalBlocks)
	tbl.mu.RUnlock()
	if allocBytes != 0 || physCount != 0 {
		t.Fatalf("expected 0 allocated bytes and 0 physical blocks after release+squash, got bytes=%d blocks=%d", allocBytes, physCount)
	}

	if _, err := tbl.CreateSession("s2"); err != nil {
		t.Fatalf("CreateSession s2: %v", err)
	}
	if err := tbl.AppendTokens("s2", tokens); err != nil {
		t.Fatalf("AppendTokens s2: %v", err)
	}
	tbl.mu.RLock()
	allocBytes2 := tbl.totalAllocatedBytes
	physCount2 := len(tbl.physicalBlocks)
	tbl.mu.RUnlock()
	if allocBytes2 != tbl.blockSize || physCount2 != 1 {
		t.Fatalf("expected bytes=%d blocks=1 for s2, got bytes=%d blocks=%d", tbl.blockSize, allocBytes2, physCount2)
	}
}

func TestMMUPageToPointerDuplicateOversizePinLeak(t *testing.T) {
	res := abi.ActiveResolver()
	origBackend, ok := res.(abi.RegionBackend)
	if !ok {
		t.Fatalf("active resolver does not implement RegionBackend")
	}
	origPinner, ok := res.(abi.CASPinner)
	if !ok {
		t.Fatalf("active resolver does not implement CASPinner")
	}
	tracker := &pinTrackResolver{
		Resolver:  res,
		CASPinner: origPinner,
		pins:      make(map[string]int),
	}
	abi.RegisterRegionBackend(&pinTrackBackend{
		RegionBackend: origBackend,
		res:           tracker,
	})
	defer abi.RegisterRegionBackend(origBackend)

	ctx := context.Background()
	m := NewWithLimit(1)

	makeDistinct := func(seed uint64, size int) []byte {
		buf := make([]byte, size)
		for off := 0; off+8 <= size; off += 8 {
			binary.LittleEndian.PutUint64(buf[off:], seed+uint64(off))
		}
		return buf
	}
	payload1 := makeDistinct(1000, OversizeBytes+512)
	c1 := &abi.ToolCall{Tool: "custom_tool", SeqNo: 1}
	r1 := &abi.Result{Call: c1, Payload: abi.Ref{Kind: abi.RefInline, Inline: payload1}}
	v1 := m.Admit(ctx, c1, r1)
	if v1.Kind != abi.VerdictTransform {
		t.Fatalf("expected VerdictTransform on first oversize admit, got %v", v1.Kind)
	}

	held := m.Held()
	if len(held) != 1 {
		t.Fatalf("expected 1 held entry, got %d", len(held))
	}
	var firstDigest string
	for k, h := range held {
		firstDigest = h.Digest
		if firstDigest == "" {
			firstDigest = k
		}
	}

	c1b := &abi.ToolCall{Tool: "custom_tool", SeqNo: 2}
	r1b := &abi.Result{Call: c1b, Payload: abi.Ref{Kind: abi.RefInline, Inline: payload1}}
	v1b := m.Admit(ctx, c1b, r1b)
	if v1b.Kind != abi.VerdictTransform {
		t.Fatalf("expected VerdictTransform on duplicate oversize admit, got %v", v1b.Kind)
	}

	payload2 := makeDistinct(100000, OversizeBytes+512)
	c2 := &abi.ToolCall{Tool: "custom_tool", SeqNo: 3}
	r2 := &abi.Result{Call: c2, Payload: abi.Ref{Kind: abi.RefInline, Inline: payload2}}
	v2 := m.Admit(ctx, c2, r2)
	if v2.Kind != abi.VerdictTransform {
		t.Fatalf("expected VerdictTransform on second distinct oversize admit, got %v", v2.Kind)
	}

	if got := tracker.pinCount(firstDigest); got != 0 {
		t.Fatalf("CAS pin leaked for evicted digest %q: pinCount=%d, want 0", firstDigest, got)
	}
}

func TestKVPoolForkSequenceAfterSwapBlockAndReleaseParent(t *testing.T) {
	pool, err := NewKVPool(KVPoolConfig{
		TokensPerPage: 16,
		TotalPages:    8,
		NumLayers:     2,
		DType:         KVDTypeFP16,
	})
	if err != nil {
		t.Fatalf("NewKVPool: %v", err)
	}
	if _, err := pool.CreateSequence("p"); err != nil {
		t.Fatalf("CreateSequence p: %v", err)
	}
	if err := pool.AppendTokens("p", 16); err != nil {
		t.Fatalf("AppendTokens p: %v", err)
	}
	if err := pool.SwapBlock("p", 0); err != nil {
		t.Fatalf("SwapBlock p: %v", err)
	}
	if _, err := pool.ForkSequence("p", "c"); err != nil {
		t.Fatalf("ForkSequence p->c: %v", err)
	}
	if err := pool.ReleaseSequence("p"); err != nil {
		t.Fatalf("ReleaseSequence p: %v", err)
	}

	if err := pool.SwapInBlock("c", 0); err != nil {
		t.Fatalf("SwapInBlock c: %v", err)
	}
	if _, _, err := pool.ReadTokenKV("c", 0, 0); err != nil {
		t.Fatalf("ReadTokenKV c: %v", err)
	}
}
