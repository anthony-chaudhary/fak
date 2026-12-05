package model

import (
	"reflect"
	"testing"
)

func v41PrefixSnapshotSession(t *testing.T, layers int, window []int, prompt []int) *Session {
	t.Helper()
	m := v41DecodeStateModel(t, layers)
	if window != nil {
		m.Cfg.Window = window
	}
	s := m.NewSession()
	if got := s.Prefill(prompt); len(got) == 0 {
		t.Fatalf("priming prefill of %v returned no logits", prompt)
	}
	if s.v41Forward == nil {
		t.Fatal("V4.1 prefill did not install a continuation state")
	}
	if s.Cache == nil {
		t.Fatal("session has no KV cache to snapshot")
	}
	return s
}

func TestV41CompletePrefixSnapshot(t *testing.T) {
	const (
		prompt = 4
		suffix = 3
	)
	base := []int{1, 3, 5, 7}

	t.Run("restore continues identically and owns complete state", func(t *testing.T) {
		s := v41PrefixSnapshotSession(t, 2, []int{1, 2}, base)

		snap, err := s.PrefixSnapshot()
		if err != nil {
			t.Fatalf("PrefixSnapshot: %v", err)
		}
		if snap.v41 == nil {
			t.Fatal("snapshot carries no V4.1 continuation state")
		}
		if got, want := snap.v41.history, base; !reflect.DeepEqual(got, want) {
			t.Fatalf("snapshot history = %v, want committed %v", got, want)
		}
		if len(snap.v41.layers) != 2 || snap.v41.layers[0] == nil || snap.v41.layers[1] == nil {
			t.Fatalf("snapshot layers = %v, want two populated temporal states", snap.v41.layers)
		}
		if s.v41Forward.attn != nil && snap.v41.attn == nil {
			t.Fatal("snapshot dropped the shared source-publication registry")
		}

		if &snap.v41.history[0] == &s.v41Forward.history[0] {
			t.Fatal("snapshot history aliases the live session history")
		}
		if snap.v41.layers[0] == s.v41Forward.layerState(0) {
			t.Fatal("snapshot layer state aliases the live session layer state")
		}

		branch := &Session{M: s.M, Cache: s.Cache.Clone()}
		if err := snap.Restore(branch); err != nil {
			t.Fatalf("Restore: %v", err)
		}
		want := s.Step(6)
		got := branch.Step(6)
		assertV41LogitsClose(t, got, want, "restored-vs-original")

		wantAgain := s.Step(2)
		gotAgain := branch.Step(2)
		assertV41LogitsClose(t, gotAgain, wantAgain, "restored-vs-original second step")

		if snap.v41 != nil {
			t.Fatal("Restore did not clear the snapshot's ownership")
		}
	})

	t.Run("shared publications and selections survive capture", func(t *testing.T) {
		state, err := NewV41AttentionState(2, 8)
		if err != nil {
			t.Fatal(err)
		}
		if err := state.PublishCandidates(4, []bool{true, false, true}); err != nil {
			t.Fatalf("PublishCandidates: %v", err)
		}
		if err := state.PublishTopK(4, [][]int32{{0, 2}, {1, 3}}); err != nil {
			t.Fatalf("PublishTopK: %v", err)
		}
		if err := state.publishUpdates([]V41AttentionStateUpdate{
			{Ref: V41AttentionStateRef{LayerID: 2, Ratio: 4, IsKVSource: true, IsIndexSource: true}, Latent: []float32{1, 2}, IndexKey: []float32{11, 12}},
			{Ref: V41AttentionStateRef{LayerID: 2, Ratio: 4, IsKVSource: true, IsIndexSource: true}, Latent: []float32{3, 4}, IndexKey: []float32{13, 14}},
		}); err != nil {
			t.Fatalf("publishUpdates: %v", err)
		}

		snap := &PrefixSnapshot{owner: nil, Cache: NewKVCache(Config{}), v41: &v41ForwardSnapshot{
			history:  []int{1, 3},
			attn:     state,
			hadState: true,
		}}
		clone, err := snap.Clone()
		if err != nil {
			t.Fatalf("Clone: %v", err)
		}
		got, ok := clone.v41.attn.KVSourceRows(2)
		if !ok || !reflect.DeepEqual(got, [][]float32{{1, 2}, {3, 4}}) {
			t.Fatalf("carried KV publications = %v, %t, want [[1 2] [3 4]]", got, ok)
		}
		idx, ok := clone.v41.attn.IndexKeys(2)
		if !ok || !reflect.DeepEqual(idx, [][]float32{{11, 12}, {13, 14}}) {
			t.Fatalf("carried index publications = %v, %t", idx, ok)
		}
		topk, ratio, ok := clone.v41.attn.TopK()
		if !ok || ratio != 4 || !reflect.DeepEqual(topk, [][]int32{{0, 2}, {1, 3}}) {
			t.Fatalf("carried top-k = %v ratio %d set %t", topk, ratio, ok)
		}
		cand, cRatio, ok := clone.v41.attn.Candidates()
		if !ok || cRatio != 4 || !reflect.DeepEqual(cand, []bool{true, false, true}) {
			t.Fatalf("carried candidates = %v ratio %d set %t", cand, cRatio, ok)
		}
		clone.v41.attn.kvPublications[v41AttentionPublicationKey{sourceLayer: 2, start: 0, end: 1}][0] = 99
		if got := snap.v41.attn.kvPublications[v41AttentionPublicationKey{sourceLayer: 2, start: 0, end: 1}][0]; got == 99 {
			t.Fatal("clone shares publication rows with its source")
		}
	})

	t.Run("clone isolates branches and close is safe", func(t *testing.T) {
		s := v41PrefixSnapshotSession(t, 2, []int{1, 2}, base)
		snap, err := s.PrefixSnapshot()
		if err != nil {
			t.Fatalf("PrefixSnapshot: %v", err)
		}
		second, err := snap.Clone()
		if err != nil {
			t.Fatalf("Clone: %v", err)
		}
		if second == nil || second.v41 == nil {
			t.Fatal("Clone produced no V4.1 state")
		}
		second.v41.history[0] = 999
		if snap.v41.history[0] == 999 {
			t.Fatal("clone shares mutable history with its source")
		}
		second.v41.layers[0].window[0][0] = -7
		if snap.v41.layers[0].window[0][0] == -7 {
			t.Fatal("clone shares mutable window rows with its source")
		}
		second.Close()
		if second.v41 != nil {
			t.Fatal("Close did not release the V4.1 state")
		}
		third, err := snap.Clone()
		if err != nil {
			t.Fatalf("Clone after sibling Close: %v", err)
		}
		owned := third.v41
		history := owned.history
		branch := m2Session(t, s)
		if err := third.Restore(branch); err != nil {
			t.Fatalf("Restore clone: %v", err)
		}
		if &branch.v41Forward.history[0] != &history[0] {
			t.Fatal("Restore copied the clone's already-owned history")
		}
		if third.v41 != nil || owned.history != nil || owned.attn != nil || owned.layers != nil {
			t.Fatal("Restore retained transferred continuation ownership")
		}
		third.Close()
		assertV41LogitsClose(t, branch.Step(6), s.Step(6), "restored clone after Close")
		branch.v41Forward.history[0] = 999
		if !reflect.DeepEqual(snap.v41.history, base) || s.v41Forward.history[0] != base[0] {
			t.Fatal("restored history aliases the cached snapshot or original session")
		}
	})

	t.Run("failed restore is atomic and mismatched geometry refused", func(t *testing.T) {
		s := v41PrefixSnapshotSession(t, 2, []int{1, 2}, base)
		snap, err := s.PrefixSnapshot()
		if err != nil {
			t.Fatalf("PrefixSnapshot: %v", err)
		}
		if err := snap.Restore(nil); err == nil {
			t.Fatal("Restore(nil) succeeded")
		}
		s.cacheGeometryMu.Lock()
		s.cacheGeometryEpoch++
		s.cacheGeometryMu.Unlock()
		target := m2Session(t, s)
		if err := snap.Restore(target); err == nil {
			t.Fatal("Restore after cache rebuild succeeded, want stale-epoch refusal")
		}
		if snap.v41 == nil {
			t.Fatal("failed restore consumed the snapshot's V4.1 state")
		}
	})

	t.Run("resident bytes include the complete state", func(t *testing.T) {
		s := v41PrefixSnapshotSession(t, 2, []int{1, 2}, base)
		snap, err := s.PrefixSnapshot()
		if err != nil {
			t.Fatalf("PrefixSnapshot: %v", err)
		}
		if got := snap.v41ResidentBytes(); got <= 0 {
			t.Fatalf("v41ResidentBytes = %d, want a positive payload for a populated snapshot", got)
		}
		bare := &PrefixSnapshot{Cache: NewKVCache(s.M.Cfg)}
		if got := bare.v41ResidentBytes(); got != 0 {
			t.Fatalf("bare snapshot v41ResidentBytes = %d, want 0", got)
		}
		if snap.ResidentBytes() < snap.v41ResidentBytes() {
			t.Fatalf("ResidentBytes %d < V4.1 payload %d", snap.ResidentBytes(), snap.v41ResidentBytes())
		}
	})
}

func m2Session(t *testing.T, s *Session) *Session {
	t.Helper()
	return &Session{M: s.M, Cache: s.Cache.Clone()}
}
