package ctxmmu

import (
	"errors"
	"fmt"
	"math/rand"
	"sync"
	"testing"
	"time"

	"github.com/anthony-chaudhary/fak/internal/abi"
)

func TestInPlaceCheckpoint_SaveAndRestore(t *testing.T) {
	mmu := New()
	pool := NewSharedTokenPool()
	forkMgr := NewForkManager()
	cowTable := NewCOWPageTable()
	cm := NewCheckpointManager(mmu, pool, forkMgr, cowTable)

	sessionID := "agent-stream-save-restore-1"

	forkedSess, err := forkMgr.RegisterSession(sessionID, BlockGranularity64)
	if err != nil {
		t.Fatalf("RegisterSession failed: %v", err)
	}

	tokenCount := 128
	tokens := make([]int32, tokenCount)
	for i := 0; i < tokenCount; i++ {
		tokens[i] = int32(1000 + i)
	}
	if err := forkedSess.AppendTokens(tokens...); err != nil {
		t.Fatalf("AppendTokens failed: %v", err)
	}

	cowSess, err := cowTable.RegisterSession(sessionID)
	if err != nil {
		t.Fatalf("COW RegisterSession failed: %v", err)
	}
	cowTokens := make([]int, 64)
	for i := 0; i < 64; i++ {
		cowTokens[i] = 2000 + i
	}
	if err := cowSess.AppendTokens(cowTokens); err != nil {
		t.Fatalf("COW AppendTokens failed: %v", err)
	}

	if err := pool.Reserve(sessionID, 1000); err != nil {
		t.Fatalf("pool.Reserve failed: %v", err)
	}
	if err := pool.Commit(sessionID, 400); err != nil {
		t.Fatalf("pool.Commit failed: %v", err)
	}

	mmu.mu.Lock()
	mmu.held["q101"] = abi.Ref{Kind: abi.RefBlob, Digest: "q101"}
	mmu.held["q102"] = abi.Ref{Kind: abi.RefBlob, Digest: "q102"}
	mmu.mu.Unlock()

	initialEntries := forkedSess.PageTableEntries()
	if len(initialEntries) == 0 {
		t.Fatalf("expected page table entries in forked session")
	}
	initialRef := initialEntries[0].PhysicalBlock.RefCount()

	desc, err := cm.SaveInPlaceCheckpoint(sessionID)
	if err != nil {
		t.Fatalf("SaveInPlaceCheckpoint failed: %v", err)
	}
	if desc == nil {
		t.Fatalf("expected non-nil descriptor")
	}

	if desc.SessionID != sessionID {
		t.Errorf("expected session ID %q, got %q", sessionID, desc.SessionID)
	}
	if desc.CommittedTokens != 400 {
		t.Errorf("expected 400 committed tokens, got %d", desc.CommittedTokens)
	}
	if desc.HeadroomTokens != 600 {
		t.Errorf("expected 600 headroom tokens, got %d", desc.HeadroomTokens)
	}

	committedUsage, reservedUsage := pool.StreamUsage(sessionID)
	if committedUsage != 400 {
		t.Errorf("expected committed usage 400, got %d", committedUsage)
	}
	if reservedUsage != 0 {
		t.Errorf("expected reserved headroom 0 after pause, got %d", reservedUsage)
	}

	if len(desc.PinnedBlocks) == 0 {
		t.Fatalf("expected pinned physical blocks in descriptor")
	}
	retainedRef := desc.PinnedBlocks[0].RefCount()
	if retainedRef != initialRef+1 {
		t.Errorf("expected retained ref count %d, got %d", initialRef+1, retainedRef)
	}

	if desc.AttentionMask.Geometry != GeometryCausal {
		t.Errorf("expected GeometryCausal, got %v", desc.AttentionMask.Geometry)
	}
	if !desc.AttentionMask.Causal {
		t.Errorf("expected causal mask")
	}
	if len(desc.AttentionMask.QuarantinedIDs) != 2 {
		t.Errorf("expected 2 quarantined IDs, got %d", len(desc.AttentionMask.QuarantinedIDs))
	}

	if desc.DeltaNetState.NumLayers != 48 {
		t.Errorf("expected 48 layers, got %d", desc.DeltaNetState.NumLayers)
	}
	if desc.DeltaNetState.TotalStateBytes < 100*1024*1024 {
		t.Errorf("expected ~110 MB DeltaNet total state bytes, got %d", desc.DeltaNetState.TotalStateBytes)
	}

	if desc.RoPE.PositionIndex != int64(tokenCount) {
		t.Errorf("expected RoPE position index %d, got %d", tokenCount, desc.RoPE.PositionIndex)
	}
	if desc.RoPE.BaseFrequency != 1000000.0 {
		t.Errorf("expected RoPE base frequency 1000000.0, got %f", desc.RoPE.BaseFrequency)
	}

	if desc.MTPState.DraftDepth != 4 {
		t.Errorf("expected MTP draft depth 4, got %d", desc.MTPState.DraftDepth)
	}

	if desc.PrefixHash == [32]byte{} {
		t.Errorf("expected non-empty prefix hash")
	}
	if desc.PrefixHashHex == "" {
		t.Errorf("expected non-empty prefix hash hex")
	}

	gotDesc, err := cm.GetCheckpoint(sessionID)
	if err != nil {
		t.Fatalf("GetCheckpoint failed: %v", err)
	}
	if gotDesc != desc {
		t.Errorf("GetCheckpoint returned mismatched descriptor")
	}

	if err := cm.RestoreInPlaceCheckpoint(sessionID, desc); err != nil {
		t.Fatalf("RestoreInPlaceCheckpoint failed: %v", err)
	}

	if !desc.Restored {
		t.Errorf("expected descriptor to be marked restored")
	}
	if desc.PhysicalBytesTransferred != 0 {
		t.Errorf("expected 0 physical bytes transferred (zero-copy), got %d", desc.PhysicalBytesTransferred)
	}

	committedAfter, reservedAfter := pool.StreamUsage(sessionID)
	if committedAfter != 400 {
		t.Errorf("expected committed usage 400, got %d", committedAfter)
	}
	if reservedAfter != 600 {
		t.Errorf("expected re-reserved headroom 600, got %d", reservedAfter)
	}

	restoredRef := desc.PinnedBlocks[0].RefCount()
	if restoredRef != initialRef {
		t.Errorf("expected block ref count returned to %d, got %d", initialRef, restoredRef)
	}

	if err := cm.RestoreInPlaceCheckpoint(sessionID, desc); !errors.Is(err, ErrCheckpointAlreadyRestored) {
		t.Errorf("expected ErrCheckpointAlreadyRestored on double restore, got %v", err)
	}
}

func TestInPlaceCheckpoint_PrefixHashIntegrity(t *testing.T) {
	forkMgr := NewForkManager()
	cm := NewCheckpointManager(nil, nil, forkMgr, nil)

	sessionID := "prefix-integrity-stream"
	sess, err := forkMgr.RegisterSession(sessionID, BlockGranularity64)
	if err != nil {
		t.Fatalf("RegisterSession failed: %v", err)
	}

	tokens := []int32{10, 20, 30, 40, 50, 60, 70, 80}
	if err := sess.AppendTokens(tokens...); err != nil {
		t.Fatalf("AppendTokens failed: %v", err)
	}

	desc, err := cm.SaveInPlaceCheckpoint(sessionID)
	if err != nil {
		t.Fatalf("SaveInPlaceCheckpoint failed: %v", err)
	}

	expectedHash := ComputePrefixMerkleRoot(desc.TokenSequence, desc.PinnedBlocks, desc.PinnedCOWBlocks)
	if desc.PrefixHash != expectedHash {
		t.Fatalf("initial prefix hash mismatch: got %x, want %x", desc.PrefixHash, expectedHash)
	}

	originalHash := desc.PrefixHash
	desc.PrefixHash[0] ^= 0xff

	err = cm.RestoreInPlaceCheckpoint(sessionID, desc)
	if !errors.Is(err, ErrPrefixHashMismatch) {
		t.Fatalf("expected ErrPrefixHashMismatch for corrupted PrefixHash, got %v", err)
	}

	desc.PrefixHash = originalHash

	desc.TokenSequence[0] = 999999
	err = cm.RestoreInPlaceCheckpoint(sessionID, desc)
	if !errors.Is(err, ErrPrefixHashMismatch) {
		t.Fatalf("expected ErrPrefixHashMismatch for corrupted token sequence, got %v", err)
	}

	desc.TokenSequence[0] = 10

	if len(desc.PinnedBlocks) > 0 {
		origDigest := desc.PinnedBlocks[0].Digest
		desc.PinnedBlocks[0].Digest[0] ^= 0xff

		err = cm.RestoreInPlaceCheckpoint(sessionID, desc)
		if !errors.Is(err, ErrPrefixHashMismatch) {
			t.Fatalf("expected ErrPrefixHashMismatch for corrupted block digest, got %v", err)
		}

		desc.PinnedBlocks[0].Digest = origDigest
	}

	if err := cm.RestoreInPlaceCheckpoint(sessionID, desc); err != nil {
		t.Fatalf("untampered restore failed: %v", err)
	}
}

func TestInPlaceCheckpoint_SharedTokenPoolPinning(t *testing.T) {
	maxTokens := 5000
	pool := NewSharedTokenPoolWithConfig(maxTokens, int64(maxTokens)*DefaultPoolBytesPerToken, DefaultPoolBytesPerToken, 1.0)
	forkMgr := NewForkManager()
	cm := NewCheckpointManager(nil, pool, forkMgr, nil)

	streamA := "agent-stream-A"
	streamB := "agent-stream-B"

	if err := pool.Reserve(streamA, 2000); err != nil {
		t.Fatalf("pool.Reserve streamA failed: %v", err)
	}
	if err := pool.Commit(streamA, 500); err != nil {
		t.Fatalf("pool.Commit streamA failed: %v", err)
	}

	forkedA, regErr := forkMgr.RegisterSession(streamA, BlockGranularity64)
	if regErr != nil {
		t.Fatalf("RegisterSession streamA failed: %v", regErr)
	}
	streamATokens := make([]int32, 500)
	for i := range streamATokens {
		streamATokens[i] = int32(7000 + i)
	}
	if appErr := forkedA.AppendTokens(streamATokens...); appErr != nil {
		t.Fatalf("AppendTokens streamA failed: %v", appErr)
	}

	if pool.CommittedTokens() != 500 || pool.ReservedTokens() != 1500 {
		t.Fatalf("unexpected pool tokens: committed=%d reserved=%d", pool.CommittedTokens(), pool.ReservedTokens())
	}

	if err := pool.Reserve(streamB, 3500); !errors.Is(err, ErrPoolExhausted) {
		t.Fatalf("expected ErrPoolExhausted for streamB before streamA pause, got %v", err)
	}

	descA, err := cm.SaveInPlaceCheckpoint(streamA)
	if err != nil {
		t.Fatalf("SaveInPlaceCheckpoint streamA failed: %v", err)
	}

	comA, resA := pool.StreamUsage(streamA)
	if comA != 500 {
		t.Fatalf("expected streamA committed tokens pinned at 500, got %d", comA)
	}
	if resA != 0 {
		t.Fatalf("expected streamA reserved headroom freed to 0, got %d", resA)
	}
	if pool.CommittedTokens() != 500 {
		t.Fatalf("expected pool committed tokens 500, got %d", pool.CommittedTokens())
	}
	if pool.ReservedTokens() != 0 {
		t.Fatalf("expected pool reserved tokens 0, got %d", pool.ReservedTokens())
	}
	if pool.FreeTokens() != 4500 {
		t.Fatalf("expected 4500 free tokens in pool, got %d", pool.FreeTokens())
	}

	if err := pool.Reserve(streamB, 3500); err != nil {
		t.Fatalf("streamB reservation failed while streamA was paused: %v", err)
	}
	if pool.ReservedTokens() != 3500 {
		t.Fatalf("expected pool reserved tokens 3500, got %d", pool.ReservedTokens())
	}

	pool.Release(streamB)
	if pool.ReservedTokens() != 0 || pool.CommittedTokens() != 500 {
		t.Fatalf("unexpected pool state after streamB release: com=%d res=%d", pool.CommittedTokens(), pool.ReservedTokens())
	}

	if err := cm.RestoreInPlaceCheckpoint(streamA, descA); err != nil {
		t.Fatalf("RestoreInPlaceCheckpoint streamA failed: %v", err)
	}

	comAfter, resAfter := pool.StreamUsage(streamA)
	if comAfter != 500 {
		t.Fatalf("expected streamA committed tokens 500 after restore, got %d", comAfter)
	}
	if resAfter != 1500 {
		t.Fatalf("expected streamA headroom re-reserved to 1500 after restore, got %d", resAfter)
	}
	if pool.CommittedTokens() != 500 || pool.ReservedTokens() != 1500 {
		t.Fatalf("unexpected pool totals after restore: com=%d res=%d", pool.CommittedTokens(), pool.ReservedTokens())
	}
}

func TestInPlaceCheckpoint_ExpiryAndReaping(t *testing.T) {
	forkMgr := NewForkManager()
	cm := NewCheckpointManager(nil, nil, forkMgr, nil)

	sessions := []string{"sess-exp-1", "sess-exp-2", "sess-live-3"}
	descs := make([]*SessionDescriptor, len(sessions))

	for i, sid := range sessions {
		s, err := forkMgr.RegisterSession(sid, BlockGranularity64)
		if err != nil {
			t.Fatalf("RegisterSession %s failed: %v", sid, err)
		}
		if err := s.AppendTokens(100, 200, 300); err != nil {
			t.Fatalf("AppendTokens %s failed: %v", sid, err)
		}
		desc, err := cm.SaveInPlaceCheckpoint(sid)
		if err != nil {
			t.Fatalf("SaveInPlaceCheckpoint %s failed: %v", sid, err)
		}
		descs[i] = desc

		if descs[i].PinnedBlocks[0].RefCount() < 2 {
			t.Fatalf("expected pinned block refcount >= 2, got %d", descs[i].PinnedBlocks[0].RefCount())
		}
	}

	pastTime := time.Now().Add(-5 * time.Minute)
	descs[0].SetExpiresAt(pastTime)
	descs[1].SetExpiresAt(pastTime)

	err := cm.RestoreInPlaceCheckpoint(sessions[0], descs[0])
	if !errors.Is(err, ErrCheckpointExpired) {
		t.Fatalf("expected ErrCheckpointExpired for session 0, got %v", err)
	}

	reaped := cm.ReapExpiredCheckpoints(time.Now())
	if reaped != 2 {
		t.Fatalf("expected 2 checkpoints reaped, got %d", reaped)
	}

	if _, err := cm.GetCheckpoint(sessions[0]); !errors.Is(err, ErrCheckpointNotFound) {
		t.Errorf("expected ErrCheckpointNotFound for session 0, got %v", err)
	}
	if _, err := cm.GetCheckpoint(sessions[1]); !errors.Is(err, ErrCheckpointNotFound) {
		t.Errorf("expected ErrCheckpointNotFound for session 1, got %v", err)
	}

	if descs[0].PinnedBlocks[0].RefCount() != 1 {
		t.Errorf("expected session 0 block refcount restored to 1, got %d", descs[0].PinnedBlocks[0].RefCount())
	}
	if descs[1].PinnedBlocks[0].RefCount() != 1 {
		t.Errorf("expected session 1 block refcount restored to 1, got %d", descs[1].PinnedBlocks[0].RefCount())
	}

	gotLive, err := cm.GetCheckpoint(sessions[2])
	if err != nil {
		t.Fatalf("expected session 3 to be present, got err: %v", err)
	}
	if err := cm.RestoreInPlaceCheckpoint(sessions[2], gotLive); err != nil {
		t.Fatalf("failed to restore live session 3: %v", err)
	}
}

func TestInPlaceCheckpoint_ZeroCopyResumptionLatency(t *testing.T) {
	forkMgr := NewForkManager()
	pool := NewSharedTokenPool()
	cm := NewCheckpointManager(nil, pool, forkMgr, nil)

	sessionID := "large-latency-stream"
	sess, err := forkMgr.RegisterSession(sessionID, BlockGranularity64)
	if err != nil {
		t.Fatalf("RegisterSession failed: %v", err)
	}

	tokenCount := 2048
	tokens := make([]int32, tokenCount)
	for i := 0; i < tokenCount; i++ {
		tokens[i] = int32(5000 + i)
	}
	if err := sess.AppendTokens(tokens...); err != nil {
		t.Fatalf("AppendTokens failed: %v", err)
	}

	if err := pool.Reserve(sessionID, 4000); err != nil {
		t.Fatalf("pool.Reserve failed: %v", err)
	}
	if err := pool.Commit(sessionID, 2048); err != nil {
		t.Fatalf("pool.Commit failed: %v", err)
	}

	desc, err := cm.SaveInPlaceCheckpoint(sessionID)
	if err != nil {
		t.Fatalf("SaveInPlaceCheckpoint failed: %v", err)
	}

	if desc.DeltaNetState.TotalStateBytes < 100*1024*1024 {
		t.Fatalf("expected ~110 MB DeltaNet state, got %d bytes", desc.DeltaNetState.TotalStateBytes)
	}

	desc.DeltaNetState.AllocateBuffers()

	start := time.Now()
	if err := cm.RestoreInPlaceCheckpoint(sessionID, desc); err != nil {
		t.Fatalf("RestoreInPlaceCheckpoint failed: %v", err)
	}
	elapsed := time.Since(start)

	if desc.PhysicalBytesTransferred != 0 {
		t.Errorf("expected 0 physical bytes transferred, got %d", desc.PhysicalBytesTransferred)
	}

	maxLatency := 2500 * time.Millisecond
	if elapsed > maxLatency {
		t.Fatalf("resumption latency %v exceeded 2.5s deadline", elapsed)
	}
	if desc.ResumptionLatency > maxLatency {
		t.Fatalf("recorded descriptor resumption latency %v exceeded 2.5s deadline", desc.ResumptionLatency)
	}

	t.Logf("Zero-copy resumption of ~110 MB descriptor completed in %v (< 2.5s deadline, 0 physical bytes transferred)", elapsed)
}

func TestInPlaceCheckpoint_Concurrency(t *testing.T) {
	forkMgr := NewForkManager()
	pool := NewSharedTokenPool()
	cm := NewCheckpointManager(nil, pool, forkMgr, nil)

	numWorkers := 16
	iterationsPerWorker := 10

	var wg sync.WaitGroup
	wg.Add(numWorkers)

	stopReaper := make(chan struct{})
	go func() {
		ticker := time.NewTicker(5 * time.Millisecond)
		defer ticker.Stop()
		for {
			select {
			case <-stopReaper:
				return
			case <-ticker.C:
				cm.ReapExpiredCheckpoints(time.Now())
			}
		}
	}()

	for w := 0; w < numWorkers; w++ {
		go func(workerID int) {
			defer wg.Done()

			for iter := 0; iter < iterationsPerWorker; iter++ {
				sid := fmt.Sprintf("concurrent-sess-%d-%d", workerID, iter)

				sess, err := forkMgr.RegisterSession(sid, BlockGranularity16)
				if err != nil {
					t.Errorf("worker %d RegisterSession failed: %v", workerID, err)
					return
				}

				toks := []int32{int32(workerID*100 + iter), int32(workerID*100 + iter + 1)}
				if err := sess.AppendTokens(toks...); err != nil {
					t.Errorf("worker %d AppendTokens failed: %v", workerID, err)
					return
				}

				if err := pool.Reserve(sid, 100); err != nil {
					t.Errorf("worker %d pool.Reserve failed: %v", workerID, err)
					return
				}
				if err := pool.Commit(sid, 50); err != nil {
					t.Errorf("worker %d pool.Commit failed: %v", workerID, err)
					return
				}

				desc, err := cm.SaveInPlaceCheckpoint(sid)
				if err != nil {
					t.Errorf("worker %d SaveInPlaceCheckpoint failed: %v", workerID, err)
					return
				}

				gotDesc, err := cm.GetCheckpoint(sid)
				if err != nil || gotDesc != desc {
					t.Errorf("worker %d GetCheckpoint failed: %v", workerID, err)
					return
				}

				time.Sleep(time.Duration(rand.Intn(5)) * time.Millisecond)

				if err := cm.RestoreInPlaceCheckpoint(sid, desc); err != nil {
					t.Errorf("worker %d RestoreInPlaceCheckpoint failed: %v", workerID, err)
					return
				}

				if desc.PhysicalBytesTransferred != 0 {
					t.Errorf("worker %d non-zero physical transfer: %d", workerID, desc.PhysicalBytesTransferred)
					return
				}

				pool.Release(sid)
				_ = forkMgr.ReleaseSession(sid)
			}
		}(w)
	}

	wg.Wait()
	close(stopReaper)
}

func TestInPlaceCheckpoint_EdgeCasesAndConvenienceFunctions(t *testing.T) {
	mmu := New()
	pool := NewSharedTokenPool()
	cm := mmu.CheckpointManager(pool)

	if _, err := cm.SaveInPlaceCheckpoint(""); !errors.Is(err, ErrEmptySessionID) {
		t.Fatalf("expected ErrEmptySessionID for empty SaveInPlaceCheckpoint, got %v", err)
	}
	if err := cm.RestoreInPlaceCheckpoint("", nil); !errors.Is(err, ErrEmptySessionID) {
		t.Fatalf("expected ErrEmptySessionID for empty RestoreInPlaceCheckpoint, got %v", err)
	}
	if err := cm.RestoreInPlaceCheckpoint("s1", nil); !errors.Is(err, ErrNilDescriptor) {
		t.Fatalf("expected ErrNilDescriptor for nil descriptor, got %v", err)
	}
	if _, err := cm.GetCheckpoint(""); !errors.Is(err, ErrEmptySessionID) {
		t.Fatalf("expected ErrEmptySessionID for empty GetCheckpoint, got %v", err)
	}
	if _, err := cm.GetCheckpoint("non-existent"); !errors.Is(err, ErrCheckpointNotFound) {
		t.Fatalf("expected ErrCheckpointNotFound for unknown session, got %v", err)
	}

	desc := &SessionDescriptor{SessionID: "session-alpha"}
	if err := cm.RestoreInPlaceCheckpoint("session-beta", desc); !errors.Is(err, ErrSessionMismatch) {
		t.Fatalf("expected ErrSessionMismatch, got %v", err)
	}

	incoherentBlock := &PhysicalKVBlock{
		ID:                9999,
		Granularity:       BlockGranularity64,
		HostAddress:       0, // null host address triggers coherence failure
		GPUVirtualAddress: RDNA35GPUVABase + 0x1000,
	}
	incoherentDesc := &SessionDescriptor{
		SessionID:    "incoherent-sess",
		PinnedBlocks: []*PhysicalKVBlock{incoherentBlock},
	}
	if err := cm.RestoreInPlaceCheckpoint("incoherent-sess", incoherentDesc); !errors.Is(err, ErrBlockIncoherent) {
		t.Fatalf("expected ErrBlockIncoherent, got %v", err)
	}

	defaultMgr := DefaultCheckpointManager()
	if defaultMgr == nil {
		t.Fatalf("expected non-nil default checkpoint manager")
	}

	pkgSid := "pkg-level-test-sess"
	_ = pool.Reserve(pkgSid, 200)
	_ = pool.Commit(pkgSid, 100)

	pkgForkMgr := NewForkManager()
	pkgForkSess, pkgRegErr := pkgForkMgr.RegisterSession(pkgSid, BlockGranularity64)
	if pkgRegErr != nil {
		t.Fatalf("RegisterSession %s failed: %v", pkgSid, pkgRegErr)
	}
	pkgTokens := make([]int32, 100)
	for i := range pkgTokens {
		pkgTokens[i] = int32(9000 + i)
	}
	if pkgAppErr := pkgForkSess.AppendTokens(pkgTokens...); pkgAppErr != nil {
		t.Fatalf("AppendTokens %s failed: %v", pkgSid, pkgAppErr)
	}
	pkgMgr := NewCheckpointManager(mmu, pool, pkgForkMgr, nil)
	SetDefaultCheckpointManager(pkgMgr)

	pkgDesc, err := SaveInPlaceCheckpoint(pkgSid)
	if err != nil {
		t.Fatalf("package-level SaveInPlaceCheckpoint failed: %v", err)
	}
	gotPkgDesc, err := GetCheckpoint(pkgSid)
	if err != nil || gotPkgDesc != pkgDesc {
		t.Fatalf("package-level GetCheckpoint failed: %v", err)
	}
	if err := RestoreInPlaceCheckpoint(pkgSid, pkgDesc); err != nil {
		t.Fatalf("package-level RestoreInPlaceCheckpoint failed: %v", err)
	}
	_ = ReapExpiredCheckpoints(time.Now())
}

func TestCheckpointRejectsPoolOnlyAccounting(t *testing.T) {
	pool := NewSharedTokenPoolWithConfig(16, 16*1024, 1024, 1)
	if err := pool.Reserve("request-a", 4); err != nil {
		t.Fatalf("Reserve: %v", err)
	}
	if err := pool.Commit("request-a", 2); err != nil {
		t.Fatalf("Commit: %v", err)
	}

	cm := NewCheckpointManager(nil, pool, nil, nil)
	desc, err := cm.SaveInPlaceCheckpoint("request-a")
	if errors.Is(err, ErrSessionNotFound) {
		return
	}
	if err != nil {
		t.Fatalf("SaveInPlaceCheckpoint error = %v, want ErrSessionNotFound", err)
	}
	restoreErr := cm.RestoreInPlaceCheckpoint("request-a", desc)
	t.Fatalf("pool-only checkpoint fabricated tokens=%v pinned_physical=%d pinned_cow=%d and restore_err=%v; want SaveInPlaceCheckpoint to fail with ErrSessionNotFound",
		desc.TokenSequence, len(desc.PinnedBlocks), len(desc.PinnedCOWBlocks), restoreErr)
}

// fak-test:runtime fast est=1ms
func TestMTPCheckpointPageOwnershipLifecycle(t *testing.T) {
	table := NewCOWPageTable(WithBlockCapacity(2), WithBytesPerToken(8))
	baseline := table.TotalAllocatedBytes()
	const sessionID = "mtp-checkpoint-owner"
	session, err := table.CreateSession(sessionID)
	if err != nil {
		t.Fatal(err)
	}
	if err := session.AppendTokens([]int{10, 11, 12, 13, 14, 15}); err != nil {
		t.Fatal(err)
	}
	blocks := append([]*PageBlock(nil), session.Blocks...)
	if len(blocks) != 3 {
		t.Fatalf("allocated blocks = %d, want 3", len(blocks))
	}
	manager := NewCheckpointManager(nil, nil, nil, table)
	desc, err := manager.SaveInPlaceCheckpoint(sessionID)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		desc.ReleasePins()
		if err := session.Release(); err != nil && !errors.Is(err, ErrSessionNotFound) && !errors.Is(err, ErrSessionReleased) {
			t.Errorf("cleanup session: %v", err)
		}
	})
	checkRefs := func(phase string, want ...int32) {
		t.Helper()
		for i, block := range blocks {
			if got := block.RefCount(); got != want[i] {
				t.Errorf("%s: block %d refs = %d, want %d", phase, i, got, want[i])
			}
		}
	}
	checkRefs("checkpoint pins", 2, 2, 2)
	if err := manager.RecordMTPDraftPages(sessionID, []int32{10, 12}, blocks[0], blocks[1]); err != nil {
		t.Fatal(err)
	}
	checkRefs("first draft", 3, 3, 2)
	if committed, freed, err := manager.CommitMTPDraft(sessionID, 1); err != nil || committed != 1 || freed != 1 {
		t.Fatalf("first commit = (%d, %d, %v), want (1, 1, nil)", committed, freed, err)
	}
	checkRefs("rejected tail released", 3, 2, 2)
	if err := manager.RecordMTPDraftPages(sessionID, []int32{14}, blocks[2]); err != nil {
		t.Fatal(err)
	}
	checkRefs("accepted round replaced", 2, 2, 3)
	if committed, freed, err := manager.CommitMTPDraft(sessionID, 1); err != nil || committed != 1 || freed != 0 {
		t.Fatalf("second commit = (%d, %d, %v), want (1, 0, nil)", committed, freed, err)
	}
	desc.ReleasePins()
	checkRefs("accepted checkpoint cleanup", 1, 1, 1)
	desc.ReleasePins()
	checkRefs("repeated cleanup", 1, 1, 1)
	if len(desc.MTPState.DraftPages) != 0 || desc.MTPState.FreedPages != 3 {
		t.Errorf("cleanup draft pages = %d, freed = %d; want 0, 3", len(desc.MTPState.DraftPages), desc.MTPState.FreedPages)
	}

	if err := manager.RecordMTPDraftPages(sessionID, []int32{10, 11}, blocks[0], blocks[0]); err != nil {
		t.Fatal(err)
	}
	checkRefs("draft after cleanup", 3, 1, 1)
	if committed, freed, err := manager.CommitMTPDraft(sessionID, 2); err != nil || committed != 2 || freed != 0 {
		t.Fatalf("later commit = (%d, %d, %v), want (2, 0, nil)", committed, freed, err)
	}
	desc.ReleasePins()
	desc.ReleasePins()
	checkRefs("later cleanup", 1, 1, 1)
	if len(desc.MTPState.DraftPages) != 0 || desc.MTPState.FreedPages != 5 {
		t.Errorf("later draft pages = %d, freed = %d; want 0, 5", len(desc.MTPState.DraftPages), desc.MTPState.FreedPages)
	}

	if err := session.Release(); err != nil {
		t.Fatal(err)
	}
	checkRefs("final owner released", 0, 0, 0)
	if got := table.TotalAllocatedBytes(); got != baseline {
		t.Errorf("allocated bytes after final cleanup = %d, want baseline %d", got, baseline)
	}
}
