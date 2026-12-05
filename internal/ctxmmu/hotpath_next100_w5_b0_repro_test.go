package ctxmmu_test

import (
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/blobfs"
	"github.com/anthony-chaudhary/fak/internal/ctxmmu"
)

func TestHotPathNext100Bug41_PromoteCandidateLogicalBytes(t *testing.T) {
	tbl := ctxmmu.NewCOWPageTable()
	if _, err := tbl.CreateSession("s1"); err != nil {
		t.Fatalf("CreateSession s1: %v", err)
	}
	blockTokens := make([]int, ctxmmu.DefaultCOWBlockCapacity)
	for i := range blockTokens {
		blockTokens[i] = i + 1
	}
	if err := tbl.AppendTokens("s1", blockTokens); err != nil {
		t.Fatalf("AppendTokens s1: %v", err)
	}
	blockSize := int64(ctxmmu.DefaultCOWBlockCapacity * ctxmmu.DefaultCOWBytesPerToken)
	if m := tbl.Metrics(); m.LogicalBytes != blockSize || m.TotalLogicalBlocks != 1 {
		t.Fatalf("initial Metrics = (bytes=%d, blocks=%d), want (%d, 1)", m.LogicalBytes, m.TotalLogicalBlocks, blockSize)
	}

	c1, err := tbl.ForkCandidate("s1", "c1")
	if err != nil {
		t.Fatalf("ForkCandidate c1: %v", err)
	}
	extraTokens := make([]int, ctxmmu.DefaultCOWBlockCapacity*2)
	for i := range extraTokens {
		extraTokens[i] = 1000 + i
	}
	if err := c1.AppendTokens(extraTokens); err != nil {
		t.Fatalf("c1.AppendTokens: %v", err)
	}
	if err := tbl.PromoteCandidate("c1"); err != nil {
		t.Fatalf("PromoteCandidate c1: %v", err)
	}
	if m := tbl.Metrics(); m.LogicalBytes != 3*blockSize || m.TotalLogicalBlocks != 3 {
		t.Fatalf("post-promote Metrics = (bytes=%d, blocks=%d), want (%d, 3)", m.LogicalBytes, m.TotalLogicalBlocks, 3*blockSize)
	}
	if err := tbl.ReleaseSession("s1"); err != nil {
		t.Fatalf("ReleaseSession s1: %v", err)
	}
	if m := tbl.Metrics(); m.LogicalBytes != 0 || m.TotalLogicalBlocks != 0 {
		t.Fatalf("post-release Metrics = (bytes=%d, blocks=%d), want (0, 0)", m.LogicalBytes, m.TotalLogicalBlocks)
	}

	if _, err := tbl.CreateSession("s2"); err != nil {
		t.Fatalf("CreateSession s2: %v", err)
	}
	if err := tbl.AppendTokens("s2", extraTokens); err != nil {
		t.Fatalf("AppendTokens s2: %v", err)
	}
	c2, err := tbl.ForkCandidate("s2", "c2")
	if err != nil {
		t.Fatalf("ForkCandidate c2: %v", err)
	}
	if err := c2.AppendTokens(blockTokens); err != nil {
		t.Fatalf("c2.AppendTokens: %v", err)
	}
	if err := tbl.PromoteCandidate("c2", 16); err != nil {
		t.Fatalf("PromoteCandidate c2 partial: %v", err)
	}
	if m := tbl.Metrics(); m.LogicalBytes != blockSize || m.TotalLogicalBlocks != 1 {
		t.Fatalf("post-shrink Metrics = (bytes=%d, blocks=%d), want (%d, 1)", m.LogicalBytes, m.TotalLogicalBlocks, blockSize)
	}
	if err := tbl.ReleaseSession("s2"); err != nil {
		t.Fatalf("ReleaseSession s2: %v", err)
	}
	if m := tbl.Metrics(); m.LogicalBytes != 0 || m.TotalLogicalBlocks != 0 {
		t.Fatalf("post-shrink-release Metrics = (bytes=%d, blocks=%d), want (0, 0)", m.LogicalBytes, m.TotalLogicalBlocks)
	}
}

func TestHotPathNext100Bug42_VirtualContextDuplicateContentChecksum(t *testing.T) {
	ctx := context.Background()
	store, err := blobfs.New(t.TempDir())
	if err != nil {
		t.Fatalf("blobfs.New: %v", err)
	}
	t.Cleanup(func() { _ = store.Close() })

	vc, err := ctxmmu.NewVirtualContextWithOptions(ctxmmu.VirtualContextConfig{
		RecentTurns:            2,
		DiskStore:              store,
		EnableTransferChecksum: true,
	})
	if err != nil {
		t.Fatalf("NewVirtualContextWithOptions: %v", err)
	}

	sameBytes := bytes.Repeat([]byte("identical-tool-output-line\n"), 8)
	vc.AddToolOutput(1, "t", sameBytes)
	vc.AddToolOutput(2, "t", sameBytes)

	snapDigest, err := vc.SaveSnapshotToDisk(ctx)
	if err != nil {
		t.Fatalf("SaveSnapshotToDisk: %v", err)
	}

	vc2, err := ctxmmu.RecoverVirtualContextFromDisk(ctx, store, snapDigest, ctxmmu.VirtualContextConfig{
		EnableTransferChecksum: true,
	})
	if err != nil {
		t.Fatalf("RecoverVirtualContextFromDisk failed with duplicate content: %v", err)
	}

	sum := sha256.Sum256(sameBytes)
	got, err := vc2.PageIn(hex.EncodeToString(sum[:]))
	if err != nil {
		t.Fatalf("vc2.PageIn: %v", err)
	}
	if !bytes.Equal(got, sameBytes) {
		t.Fatalf("vc2.PageIn content mismatch: len=%d want=%d", len(got), len(sameBytes))
	}
}

func TestHotPathNext100Bug43_EvictLRUReclaimsPhysicalBlocks(t *testing.T) {
	pool, err := ctxmmu.NewKVPool(ctxmmu.KVPoolConfig{
		TokensPerPage:          4,
		NumLayers:              2,
		NumKVHeads:             2,
		HeadDim:                8,
		DType:                  ctxmmu.KVDTypeFP16,
		TotalPages:             2,
		EnableTransferChecksum: true,
	})
	if err != nil {
		t.Fatalf("NewKVPool: %v", err)
	}

	if _, err := pool.CreateSequence("seq1"); err != nil {
		t.Fatalf("CreateSequence seq1: %v", err)
	}
	if err := pool.AppendTokens("seq1", 8); err != nil {
		t.Fatalf("AppendTokens seq1: %v", err)
	}
	k0 := bytes.Repeat([]byte{0x11}, 32)
	v0 := bytes.Repeat([]byte{0x22}, 32)
	k1 := bytes.Repeat([]byte{0x33}, 32)
	v1 := bytes.Repeat([]byte{0x44}, 32)
	if err := pool.WriteTokenKV("seq1", 0, 0, k0, v0); err != nil {
		t.Fatalf("WriteTokenKV page 0: %v", err)
	}
	if err := pool.WriteTokenKV("seq1", 4, 0, k1, v1); err != nil {
		t.Fatalf("WriteTokenKV page 1: %v", err)
	}
	if got := pool.PhysicalBlocksAllocated(); got != 2 {
		t.Fatalf("PhysicalBlocksAllocated before EvictLRU = %d, want 2", got)
	}

	evicted, err := pool.EvictLRU(1)
	if err != nil {
		t.Fatalf("EvictLRU(1): %v", err)
	}
	if evicted != 1 {
		t.Fatalf("EvictLRU(1) evicted = %d, want 1", evicted)
	}
	if got := pool.PhysicalBlocksAllocated(); got != 1 {
		t.Fatalf("PhysicalBlocksAllocated after EvictLRU(1) = %d, want 1", got)
	}

	if _, err := pool.CreateSequence("seq2"); err != nil {
		t.Fatalf("CreateSequence seq2: %v", err)
	}
	if err := pool.AppendTokens("seq2", 4); err != nil {
		t.Fatalf("AppendTokens seq2 after EvictLRU: %v", err)
	}
	if got := pool.PhysicalBlocksAllocated(); got != 2 {
		t.Fatalf("PhysicalBlocksAllocated after seq2 AppendTokens = %d, want 2", got)
	}

	evictedPage := -1
	for pageIdx, tokPos := range []int{0, 4} {
		_, _, rErr := pool.ReadTokenKV("seq1", tokPos, 0)
		if errors.Is(rErr, ctxmmu.ErrBlockSwapped) {
			evictedPage = pageIdx
			break
		}
	}
	if evictedPage < 0 {
		t.Fatalf("expected one page of seq1 to report ErrBlockSwapped")
	}

	if err := pool.ReleaseSequence("seq2"); err != nil {
		t.Fatalf("ReleaseSequence seq2: %v", err)
	}
	if err := pool.SwapInBlock("seq1", evictedPage); err != nil {
		t.Fatalf("SwapInBlock seq1 page %d: %v", evictedPage, err)
	}
	gotK, gotV, err := pool.ReadTokenKV("seq1", evictedPage*4, 0)
	if err != nil {
		t.Fatalf("ReadTokenKV seq1 after SwapInBlock: %v", err)
	}
	wantK, wantV := k0, v0
	if evictedPage == 1 {
		wantK, wantV = k1, v1
	}
	if !bytes.Equal(gotK, wantK) || !bytes.Equal(gotV, wantV) {
		t.Fatalf("data mismatch after SwapInBlock on evicted page %d", evictedPage)
	}
}
