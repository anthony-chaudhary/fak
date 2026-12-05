package radixkv

import (
	"context"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/compute"
	"github.com/anthony-chaudhary/fak/internal/model"
)

func w10b2InsertSnapshot(t *testing.T, tree *Tree, m *model.Model, be compute.Backend, ids []int) (*node, string) {
	t.Helper()
	s, err := m.NewBackendSessionChecked(be)
	if err != nil {
		t.Fatal(err)
	}
	s.Prefill(ids)
	snap, err := s.PrefixSnapshot()
	s.Close()
	if err != nil {
		t.Fatal(err)
	}
	root, _ := tree.Lookup(nil)
	leaf, err := tree.InsertSnapshot(root, ids, snap, nil)
	if err != nil {
		snap.Close()
		t.Fatal(err)
	}
	tree.Done(leaf)
	return leaf, tree.snapshotDigest("", leaf)
}

type w10b2BlockingAsyncSSDStore struct {
	ssdSpillCountingStore
	started  chan struct{}
	gate     chan struct{}
	finished chan struct{}
}

func (s *w10b2BlockingAsyncSSDStore) GetAsync(ctx context.Context, key string, cb func([]byte, bool, error)) {
	go func() {
		defer close(s.finished)
		close(s.started)
		<-s.gate
		b, ok, err := s.ssdSpillCountingStore.Get(ctx, key)
		cb(b, ok, err)
	}()
}

type w10b2BlockingGetSSDStore struct {
	ssdSpillCountingStore
	started chan struct{}
	gate    chan struct{}
}

func (s *w10b2BlockingGetSSDStore) Get(ctx context.Context, key string) ([]byte, bool, error) {
	close(s.started)
	<-s.gate
	return s.ssdSpillCountingStore.Get(ctx, key)
}

func TestHotPathNext100Bug97_EvictAdminFullPath(t *testing.T) {
	t.Run("preserves_multi_token_ancestor_and_sibling", func(t *testing.T) {
		tree := New(0)
		_, l1 := servePure(tree, []int{1, 2, 3})
		tree.Done(l1)
		_, l2 := servePure(tree, []int{1, 2, 4})
		tree.Done(l2)

		if got := tree.Stats().Tokens; got != 4 {
			t.Fatalf("Tokens before EvictAdmin = %d, want 4", got)
		}

		evicted, err := EvictAdmin(tree, nil, 1)
		if err != nil {
			t.Fatalf("EvictAdmin error: %v", err)
		}
		if evicted != 1 {
			t.Fatalf("evicted = %d, want 1", evicted)
		}
		if got := tree.MatchLen([]int{1, 2}); got != 2 {
			t.Fatalf("ancestor [1,2] MatchLen = %d, want 2 (over-evicted)", got)
		}
		m3 := tree.MatchLen([]int{1, 2, 3})
		m4 := tree.MatchLen([]int{1, 2, 4})
		if m3+m4 != 5 {
			t.Fatalf("sibling survival mismatch: MatchLen([1,2,3])=%d MatchLen([1,2,4])=%d, want one 3 and one 2", m3, m4)
		}
		if got := tree.Stats().Tokens; got != 3 {
			t.Fatalf("Stats.Tokens = %d, want 3", got)
		}

		if _, err := EvictAdmin(tree, nil, 10); err != nil {
			t.Fatalf("EvictAdmin exhaust error: %v", err)
		}
		if got := tree.Stats().Tokens; got != 0 {
			t.Fatalf("Stats.Tokens after exhaust = %d, want 0", got)
		}
	})

	t.Run("multi_level_multi_token_edges_in_namespace", func(t *testing.T) {
		tree := New(0)
		_, l1 := servePureTreeNS(tree, "ns", []int{10, 11, 12, 13})
		tree.Done(l1)
		_, l2 := servePureTreeNS(tree, "ns", []int{10, 11, 12, 14})
		tree.Done(l2)
		_, l3 := servePureTreeNS(tree, "ns", []int{10, 11, 22, 23})
		tree.Done(l3)

		evicted, err := EvictAdmin(tree, []byte("ns"), 1)
		if err != nil {
			t.Fatalf("EvictAdmin error: %v", err)
		}
		if evicted != 1 {
			t.Fatalf("evicted = %d, want 1", evicted)
		}
		if got := tree.MatchLenNS("ns", []int{10, 11}); got != 2 {
			t.Fatalf("ns ancestor [10,11] MatchLenNS = %d, want 2", got)
		}
		if got := SnapshotAdminNS(tree, "ns").Nodes; got < 3 {
			t.Fatalf("remaining nodes = %d, want >= 3", got)
		}
		if _, err := EvictAdmin(tree, []byte("ns"), 10); err != nil {
			t.Fatalf("EvictAdmin ns exhaust error: %v", err)
		}
		if !SnapshotAdminNS(tree, "ns").Empty() {
			t.Fatalf("ns not empty after exhaust: %+v", SnapshotAdminNS(tree, "ns"))
		}
	})
}

func TestHotPathNext100Bug98_HostSnapshotVictimImmunityAndTiers(t *testing.T) {
	t.Run("pin_prefix_immune_under_l2_pressure", func(t *testing.T) {
		m := model.NewSynthetic(remoteL3TestConfig())
		be := &deviceCapsBackend{Backend: compute.Default()}
		tree := NewWithTierBudgetsAndEvictionPolicy(0, 0, 1<<30, EvictionLRU)

		idsA := []int{3, 7, 11, 13}
		leafA, digestA := w10b2InsertSnapshot(t, tree, m, be, idsA)
		tree.PinPrefix(idsA)
		if got := tree.StageSnapshotToHost(digestA); got.Outcome != SnapshotTransferOK {
			t.Fatalf("stage A: %+v", got)
		}
		tree.EvictHotSnapshot(digestA)
		tree.maxHostSnapshotBytes = tree.hostSnapshotBytes

		idsB := []int{5, 9, 2, 4}
		_, digestB := w10b2InsertSnapshot(t, tree, m, be, idsB)
		res := tree.StageSnapshotToHost(digestB)
		if res.Outcome != SnapshotTransferFault {
			t.Fatalf("expected fault staging B over pinned A, got %+v", res)
		}
		if got := tree.Stats().L2Evictions; got != 0 {
			t.Fatalf("L2Evictions = %d, want 0", got)
		}
		if leafA.hostSnapshot == nil {
			t.Fatal("pinned node hostSnapshot was evicted")
		}
	})

	t.Run("session_holder_refs_immune_under_l2_pressure", func(t *testing.T) {
		m := model.NewSynthetic(remoteL3TestConfig())
		be := &deviceCapsBackend{Backend: compute.Default()}
		tree := NewWithTierBudgetsAndEvictionPolicy(0, 0, 1<<30, EvictionLRU)

		idsA := []int{3, 7, 11, 13}
		leafA, digestA := w10b2InsertSnapshot(t, tree, m, be, idsA)
		gen := tree.OpenSession("sess-1")
		if covered := tree.RegisterSessionLeaf("", "sess-1", gen, idsA); covered != len(idsA) {
			t.Fatalf("RegisterSessionLeaf covered = %d, want %d", covered, len(idsA))
		}
		if got := tree.StageSnapshotToHost(digestA); got.Outcome != SnapshotTransferOK {
			t.Fatalf("stage A: %+v", got)
		}
		tree.EvictHotSnapshot(digestA)
		tree.maxHostSnapshotBytes = tree.hostSnapshotBytes

		idsB := []int{5, 9, 2, 4}
		_, digestB := w10b2InsertSnapshot(t, tree, m, be, idsB)
		res := tree.StageSnapshotToHost(digestB)
		if res.Outcome != SnapshotTransferFault {
			t.Fatalf("expected fault staging B over session-immune A, got %+v", res)
		}
		if leafA.hostSnapshot == nil {
			t.Fatal("session-immune node hostSnapshot was evicted")
		}
	})

	t.Run("computing_node_immune_under_l2_pressure", func(t *testing.T) {
		m := model.NewSynthetic(remoteL3TestConfig())
		be := &deviceCapsBackend{Backend: compute.Default()}
		tree := NewWithTierBudgetsAndEvictionPolicy(0, 0, 1<<30, EvictionLRU)

		idsA := []int{3, 7, 11, 13}
		leafA, digestA := w10b2InsertSnapshot(t, tree, m, be, idsA)
		if got := tree.StageSnapshotToHost(digestA); got.Outcome != SnapshotTransferOK {
			t.Fatalf("stage A: %+v", got)
		}
		tree.EvictHotSnapshot(digestA)
		leafA.SetState(NodeComputingPrefill)
		tree.maxHostSnapshotBytes = tree.hostSnapshotBytes

		idsB := []int{5, 9, 2, 4}
		_, digestB := w10b2InsertSnapshot(t, tree, m, be, idsB)
		res := tree.StageSnapshotToHost(digestB)
		if res.Outcome != SnapshotTransferFault {
			t.Fatalf("expected fault staging B over computing A, got %+v", res)
		}
		if leafA.hostSnapshot == nil {
			t.Fatal("computing node hostSnapshot was evicted")
		}
	})

	t.Run("tier_seg_evicts_probationary_before_tier1", func(t *testing.T) {
		m := model.NewSynthetic(remoteL3TestConfig())
		be := &deviceCapsBackend{Backend: compute.Default()}
		tree := NewWithTierBudgetsAndEvictionPolicy(0, 0, 1<<30, EvictionLRU)

		idsA := []int{3, 7, 11, 13}
		leafA, digestA := w10b2InsertSnapshot(t, tree, m, be, idsA)
		if err := tree.SetNodeRetention(leafA, RetentionRequest{
			Priority: 70,
			TTL:      RetainForever,
			Admitted: int64(tree.clock),
		}); err != nil {
			t.Fatalf("SetNodeRetention A: %v", err)
		}
		if got := tree.StageSnapshotToHost(digestA); got.Outcome != SnapshotTransferOK {
			t.Fatalf("stage A: %+v", got)
		}
		tree.EvictHotSnapshot(digestA)

		idsB := []int{5, 9, 2, 4}
		leafB, digestB := w10b2InsertSnapshot(t, tree, m, be, idsB)
		if got := tree.StageSnapshotToHost(digestB); got.Outcome != SnapshotTransferOK {
			t.Fatalf("stage B: %+v", got)
		}
		tree.EvictHotSnapshot(digestB)

		tree.maxHostSnapshotBytes = tree.hostSnapshotBytes

		idsC := []int{6, 8, 10, 12}
		_, digestC := w10b2InsertSnapshot(t, tree, m, be, idsC)
		if res := tree.StageSnapshotToHost(digestC); res.Outcome != SnapshotTransferOK {
			t.Fatalf("stage C: %+v", res)
		}
		if leafA.hostSnapshot == nil {
			t.Fatal("Tier 1 node A hostSnapshot was evicted ahead of probationary B")
		}
		if leafB.hostSnapshot != nil {
			t.Fatal("probationary node B hostSnapshot should have been evicted")
		}
	})
}

func TestHotPathNext100Bug99_ParkedLocalSSDRestoreRewindClosesDone(t *testing.T) {
	t.Run("async_rewind_while_parked_closes_done", func(t *testing.T) {
		store := &w10b2BlockingAsyncSSDStore{
			started:  make(chan struct{}),
			gate:     make(chan struct{}),
			finished: make(chan struct{}),
		}
		tree, _, _, idsA := localSSDFixture(t, func(tree *Tree, m *model.Model, be compute.Backend) {
			if err := tree.ConfigureLocalSSDSnapshotStore(store, "synthetic-ssd-test", be, m.Cfg, 1<<30); err != nil {
				t.Fatal(err)
			}
		})

		job, parked, err := tree.ParkLocalSSDRestore(t.Context(), idsA)
		if err != nil || !parked || job == nil {
			t.Fatalf("ParkLocalSSDRestore parked=%v job=%v err=%v", parked, job, err)
		}
		<-store.started

		job.Rewind()
		close(store.gate)
		<-store.finished

		select {
		case <-job.Done():
		default:
			t.Fatal("Done() channel remained unclosed after Rewind() and async finish()")
		}
		if got := job.State(); got != LocalSSDRestoreRewound {
			t.Fatalf("job.State() = %v, want LocalSSDRestoreRewound", got)
		}
		if got := tree.Stats().ProtectedTokens; got != 0 {
			t.Fatalf("ProtectedTokens = %d, want 0", got)
		}
		if tree.l3LocalParked != 0 {
			t.Fatalf("l3LocalParked = %d, want 0", tree.l3LocalParked)
		}
	})

	t.Run("blocking_get_rewind_wakes_done_waiter", func(t *testing.T) {
		store := &w10b2BlockingGetSSDStore{
			started: make(chan struct{}),
			gate:    make(chan struct{}),
		}
		tree, _, _, idsA := localSSDFixture(t, func(tree *Tree, m *model.Model, be compute.Backend) {
			if err := tree.ConfigureLocalSSDSnapshotStore(store, "synthetic-ssd-test", be, m.Cfg, 1<<30); err != nil {
				t.Fatal(err)
			}
		})

		job, parked, err := tree.ParkLocalSSDRestore(t.Context(), idsA)
		if err != nil || !parked || job == nil {
			t.Fatalf("ParkLocalSSDRestore parked=%v job=%v err=%v", parked, job, err)
		}
		<-store.started

		waiterDone := make(chan struct{})
		go func() {
			<-job.Done()
			close(waiterDone)
		}()

		job.Rewind()
		select {
		case <-job.Done():
		default:
			close(store.gate)
			t.Fatal("Done() channel not closed immediately on Rewind()")
		}
		<-waiterDone
		close(store.gate)

		if got := job.State(); got != LocalSSDRestoreRewound {
			t.Fatalf("job.State() = %v, want LocalSSDRestoreRewound", got)
		}
		if got := tree.Stats().ProtectedTokens; got != 0 {
			t.Fatalf("ProtectedTokens = %d, want 0", got)
		}
	})

	t.Run("rewind_after_ready_and_idempotent_calls", func(t *testing.T) {
		store := &w10b2BlockingGetSSDStore{
			started: make(chan struct{}),
			gate:    make(chan struct{}),
		}
		tree, _, _, idsA := localSSDFixture(t, func(tree *Tree, m *model.Model, be compute.Backend) {
			if err := tree.ConfigureLocalSSDSnapshotStore(store, "synthetic-ssd-test", be, m.Cfg, 1<<30); err != nil {
				t.Fatal(err)
			}
		})

		job, parked, err := tree.ParkLocalSSDRestore(t.Context(), idsA)
		if err != nil || !parked || job == nil {
			t.Fatalf("ParkLocalSSDRestore parked=%v job=%v err=%v", parked, job, err)
		}
		<-store.started
		close(store.gate)
		<-job.Done()

		job.Rewind()
		job.Rewind()
		<-job.Done()

		if got := job.State(); got != LocalSSDRestoreRewound {
			t.Fatalf("job.State() = %v, want LocalSSDRestoreRewound", got)
		}
		if got := tree.Stats().ProtectedTokens; got != 0 {
			t.Fatalf("ProtectedTokens = %d, want 0", got)
		}
	})
}
