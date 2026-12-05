package ctxmmu_test

import (
	"bytes"
	"context"
	"errors"
	"fmt"
	"sync"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/blobfs"
	"github.com/anthony-chaudhary/fak/internal/ctxmmu"
)

func TestHotPathNext100Bug4_PromoteCandidatePoolABA(t *testing.T) {
	table := ctxmmu.NewCOWPageTable()
	if _, err := table.CreateSession("s1"); err != nil {
		t.Fatalf("CreateSession: %v", err)
	}
	if err := table.AppendTokens("s1", []int{1, 2, 3}); err != nil {
		t.Fatalf("AppendTokens: %v", err)
	}

	const iters = 5000
	for i := 0; i < iters; i++ {
		c1ID := fmt.Sprintf("c1-%d", i)
		c2ID := fmt.Sprintf("c2-%d", i)

		c1, err := table.ForkCandidate("s1", c1ID)
		if err != nil {
			t.Fatalf("ForkCandidate(c1): %v", err)
		}
		if err := c1.AppendTokens([]int{100}); err != nil {
			t.Fatalf("c1.AppendTokens: %v", err)
		}

		var (
			wg         sync.WaitGroup
			promoteErr error
			squashErr  error
			c2         *ctxmmu.ForkedCandidate
			forkC2Err  error
		)

		start := make(chan struct{})
		wg.Add(2)
		go func() {
			defer wg.Done()
			<-start
			promoteErr = table.PromoteCandidate(c1ID)
		}()
		go func() {
			defer wg.Done()
			<-start
			squashErr = table.SquashCandidate(c1ID)
			c2, forkC2Err = table.ForkCandidate("s1", c2ID)
		}()
		close(start)
		wg.Wait()

		if forkC2Err != nil {
			t.Fatalf("iter %d: ForkCandidate(c2): %v", i, forkC2Err)
		}
		if promoteErr == nil && squashErr == nil {
			t.Fatalf("iter %d: both PromoteCandidate and SquashCandidate succeeded for %s", i, c1ID)
		}
		if err := c2.AppendTokens([]int{200}); err != nil {
			t.Fatalf("iter %d: c2.AppendTokens after concurrent Promote/Squash(c1) failed: %v (promoteErr=%v, squashErr=%v)", i, err, promoteErr, squashErr)
		}
		if err := table.SquashCandidate(c2ID); err != nil {
			t.Fatalf("iter %d: SquashCandidate(c2): %v", i, err)
		}
	}
}

func TestHotPathNext100Bug5_RecoverSequencePartialFailure(t *testing.T) {
	ctx := context.Background()
	store, err := blobfs.New(t.TempDir())
	if err != nil {
		t.Fatalf("blobfs.New: %v", err)
	}
	t.Cleanup(func() { _ = store.Close() })

	pool, err := ctxmmu.NewKVPool(ctxmmu.KVPoolConfig{
		TokensPerPage:          4,
		NumLayers:              2,
		NumKVHeads:             2,
		HeadDim:                8,
		DType:                  ctxmmu.KVDTypeFP16,
		TotalPages:             2,
		DiskStore:              store,
		EnableTransferChecksum: true,
	})
	if err != nil {
		t.Fatalf("NewKVPool: %v", err)
	}

	if _, err := pool.CreateSequence("seq1"); err != nil {
		t.Fatalf("CreateSequence(seq1): %v", err)
	}
	if err := pool.AppendTokens("seq1", 8); err != nil {
		t.Fatalf("AppendTokens(seq1): %v", err)
	}
	k := bytes.Repeat([]byte{0x11}, 32)
	v := bytes.Repeat([]byte{0x22}, 32)
	if err := pool.WriteTokenKV("seq1", 0, 0, k, v); err != nil {
		t.Fatalf("WriteTokenKV(seq1, 0): %v", err)
	}
	if err := pool.WriteTokenKV("seq1", 4, 1, k, v); err != nil {
		t.Fatalf("WriteTokenKV(seq1, 1): %v", err)
	}
	manifestDigest, err := pool.SaveSequenceCheckpoint(ctx, "seq1")
	if err != nil {
		t.Fatalf("SaveSequenceCheckpoint: %v", err)
	}
	if err := pool.ReleaseSequence("seq1"); err != nil {
		t.Fatalf("ReleaseSequence(seq1): %v", err)
	}

	if _, err := pool.CreateSequence("seq2"); err != nil {
		t.Fatalf("CreateSequence(seq2): %v", err)
	}
	if err := pool.AppendTokens("seq2", 4); err != nil {
		t.Fatalf("AppendTokens(seq2): %v", err)
	}
	if err := pool.WriteTokenKV("seq2", 0, 0, k, v); err != nil {
		t.Fatalf("WriteTokenKV(seq2, 0): %v", err)
	}

	if _, err := pool.RecoverSequenceFromNVMe(ctx, store, manifestDigest, false); err == nil {
		t.Fatalf("expected RecoverSequenceFromNVMe to fail with insufficient pages")
	}

	if err := pool.ReleaseSequence("seq1"); !errors.Is(err, ctxmmu.ErrSequenceNotFound) {
		t.Fatalf("ReleaseSequence(seq1) after failed recovery = %v, want ErrSequenceNotFound", err)
	}

	if err := pool.AppendTokens("seq2", 4); err != nil {
		t.Fatalf("AppendTokens(seq2) after failed recovery (block leak): %v", err)
	}
}
