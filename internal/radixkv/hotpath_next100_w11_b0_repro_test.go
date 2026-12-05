package radixkv

import (
	"context"
	"errors"
	"sync"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/model"
)

type w11b0SignalDoneContext struct {
	context.Context
	once     sync.Once
	onSelect chan struct{}
}

func (c *w11b0SignalDoneContext) Done() <-chan struct{} {
	c.once.Do(func() { close(c.onSelect) })
	return c.Context.Done()
}

type w11b0CoalesceNSResult struct {
	kv     *model.KVCache
	logits []float32
	leader bool
	err    error
}

type w11b0CoalescePrefixResult struct {
	node   *node
	leader bool
	err    error
}

func TestHotPathNext100Bug106_CoalesceNSLogitsNoAlias(t *testing.T) {
	t.Run("leader_and_follower_logits_independent", func(t *testing.T) {
		g := NewPrefixFlightGroup(nil)
		prefix := []int{1, 2, 3, 4}
		entered := make(chan struct{})
		release := make(chan struct{})
		leaderDone := make(chan w11b0CoalesceNSResult, 1)

		go func() {
			kv, logits, leader, err := g.CoalesceNS(t.Context(), "ns", prefix, func(context.Context) (*model.KVCache, []float32, error) {
				close(entered)
				<-release
				return nil, []float32{10, 20, 30, 40}, nil
			})
			leaderDone <- w11b0CoalesceNSResult{kv: kv, logits: logits, leader: leader, err: err}
		}()

		<-entered

		followerWaiting := make(chan struct{})
		followerCtx := &w11b0SignalDoneContext{Context: t.Context(), onSelect: followerWaiting}
		followerDone := make(chan w11b0CoalesceNSResult, 1)
		go func() {
			kv, logits, leader, err := g.CoalesceNS(followerCtx, "ns", prefix, func(context.Context) (*model.KVCache, []float32, error) {
				return nil, nil, errors.New("follower should not execute prefill")
			})
			followerDone <- w11b0CoalesceNSResult{kv: kv, logits: logits, leader: leader, err: err}
		}()

		<-followerWaiting
		close(release)

		lr := <-leaderDone
		fr := <-followerDone
		if lr.err != nil || !lr.leader {
			t.Fatalf("leader result: leader=%v err=%v", lr.leader, lr.err)
		}
		if fr.err != nil || fr.leader {
			t.Fatalf("follower result: leader=%v err=%v", fr.leader, fr.err)
		}
		if len(lr.logits) != 4 || len(fr.logits) != 4 {
			t.Fatalf("logits lengths = (%d, %d), want (4, 4)", len(lr.logits), len(fr.logits))
		}
		if &lr.logits[0] == &fr.logits[0] {
			t.Fatal("leader and follower logits share backing array")
		}
		lr.logits[0] = 999
		if fr.logits[0] != 10 {
			t.Fatalf("leader mutation aliased follower logits[0] = %v, want 10", fr.logits[0])
		}
		fr.logits[1] = 888
		if lr.logits[1] != 20 {
			t.Fatalf("follower mutation aliased leader logits[1] = %v, want 20", lr.logits[1])
		}
	})

	t.Run("multiple_followers_and_concurrent_mutations_race_free", func(t *testing.T) {
		for iter := 0; iter < 16; iter++ {
			g := NewPrefixFlightGroup(nil)
			prefix := []int{5, 6, 7, iter + 1}
			entered := make(chan struct{})
			release := make(chan struct{})
			const numFollowers = 4
			results := make([]w11b0CoalesceNSResult, numFollowers+1)
			var wg sync.WaitGroup
			wg.Add(numFollowers + 1)

			go func() {
				defer wg.Done()
				kv, logits, leader, err := g.CoalesceNS(t.Context(), "ns-race", prefix, func(context.Context) (*model.KVCache, []float32, error) {
					close(entered)
					<-release
					return nil, []float32{1.5, 2.5, 3.5, 4.5}, nil
				})
				if err == nil && len(logits) > 0 {
					logits[0] = 1000
				}
				results[0] = w11b0CoalesceNSResult{kv: kv, logits: logits, leader: leader, err: err}
			}()

			<-entered

			for f := 0; f < numFollowers; f++ {
				waiting := make(chan struct{})
				fCtx := &w11b0SignalDoneContext{Context: t.Context(), onSelect: waiting}
				idx := f + 1
				go func() {
					defer wg.Done()
					kv, logits, leader, err := g.CoalesceNS(fCtx, "ns-race", prefix, func(context.Context) (*model.KVCache, []float32, error) {
						return nil, nil, errors.New("follower should not execute prefill")
					})
					if err == nil && len(logits) > 0 {
						logits[0] = float32(100 + idx)
					}
					results[idx] = w11b0CoalesceNSResult{kv: kv, logits: logits, leader: leader, err: err}
				}()
				<-waiting
			}

			close(release)
			wg.Wait()

			for idx, r := range results {
				if r.err != nil {
					t.Fatalf("iter %d caller %d err: %v", iter, idx, r.err)
				}
				if len(r.logits) != 4 || r.logits[1] != 2.5 {
					t.Fatalf("iter %d caller %d logits=%v", iter, idx, r.logits)
				}
				want0 := float32(1000)
				if idx > 0 {
					want0 = float32(100 + idx)
				}
				if r.logits[0] != want0 {
					t.Fatalf("iter %d caller %d logits[0]=%v, want %v", iter, idx, r.logits[0], want0)
				}
			}
		}
	})
}

func TestHotPathNext100Bug107_CoalescePrefixSplitBoundaryNotFailed(t *testing.T) {
	t.Run("short_prefix_splits_and_fails_then_long_commits", func(t *testing.T) {
		m := newSyntheticTiny()
		tree := New(0)
		g := NewPrefixFlightGroup(tree)
		longPrefix := []int{1, 2, 3, 4}
		shortPrefix := []int{1, 2}

		longEntered := make(chan struct{})
		longRelease := make(chan struct{})
		longLeaderDone := make(chan w11b0CoalescePrefixResult, 1)

		go func() {
			n, leader, err := g.CoalescePrefix(t.Context(), "", longPrefix, func(context.Context) (*model.KVCache, []float32, error) {
				close(longEntered)
				<-longRelease
				s := m.NewSession()
				l := s.Prefill(longPrefix)
				return s.Cache, l, nil
			})
			longLeaderDone <- w11b0CoalescePrefixResult{node: n, leader: leader, err: err}
		}()

		<-longEntered

		followerWaiting := make(chan struct{})
		followerCtx := &w11b0SignalDoneContext{Context: t.Context(), onSelect: followerWaiting}
		longFollowerDone := make(chan w11b0CoalescePrefixResult, 1)
		go func() {
			n, leader, err := g.CoalescePrefix(followerCtx, "", longPrefix, func(context.Context) (*model.KVCache, []float32, error) {
				return nil, nil, errors.New("longer follower should not execute")
			})
			longFollowerDone <- w11b0CoalescePrefixResult{node: n, leader: leader, err: err}
		}()
		<-followerWaiting

		shortErr := errors.New("short failed")
		_, shortLeader, errShort := g.CoalescePrefix(t.Context(), "", shortPrefix, func(context.Context) (*model.KVCache, []float32, error) {
			return nil, nil, shortErr
		})
		if !shortLeader || !errors.Is(errShort, shortErr) {
			t.Fatalf("short CoalescePrefix = (leader=%v, err=%v), want (true, %v)", shortLeader, errShort, shortErr)
		}

		select {
		case r := <-longFollowerDone:
			t.Fatalf("longer follower unblocked prematurely on shorter failure: %+v", r)
		default:
		}

		mid, matched := tree.Lookup(shortPrefix)
		tree.Done(mid)
		if matched != len(shortPrefix) || mid == nil {
			t.Fatalf("Lookup(%v) = (%v, %d), want non-nil and %d", shortPrefix, mid, matched, len(shortPrefix))
		}
		if mid.State() == NodeFailed {
			t.Fatalf("split boundary %v left in NodeFailed while child still computing", shortPrefix)
		}
		if mid.FlightErr() != nil {
			t.Fatalf("split boundary %v recorded flightErr=%v while child still computing", shortPrefix, mid.FlightErr())
		}
		select {
		case <-mid.Ready():
			t.Fatal("split boundary ready closed prematurely while child still computing")
		default:
		}

		close(longRelease)

		lr := <-longLeaderDone
		fr := <-longFollowerDone
		if lr.err != nil || !lr.leader || lr.node == nil {
			t.Fatalf("long leader = (%+v), want success", lr)
		}
		if fr.err != nil || fr.leader || fr.node != lr.node {
			t.Fatalf("long follower = (%+v), want node %p", fr, lr.node)
		}
		g.Done(lr.node)
		g.Done(fr.node)

		if mid.State() != NodeWarm || !mid.IsWarm() {
			t.Fatalf("split boundary %v state after child commit = %v, want NodeWarm", shortPrefix, mid.State())
		}
		if mid.FlightErr() != nil {
			t.Fatalf("split boundary %v flightErr after child commit = %v, want nil", shortPrefix, mid.FlightErr())
		}
		if mid.KV() == nil || mid.KV().Len() != len(shortPrefix) {
			t.Fatalf("split boundary %v KV = %v, want len %d", shortPrefix, mid.KV(), len(shortPrefix))
		}
		select {
		case <-mid.Ready():
		default:
			t.Fatal("split boundary ready did not close after child commit")
		}

		warmMid, warmLeader, warmErr := g.CoalescePrefix(t.Context(), "", shortPrefix, func(context.Context) (*model.KVCache, []float32, error) {
			return nil, nil, errors.New("warm short prefix should not recompute")
		})
		if warmErr != nil || warmLeader || warmMid != mid {
			t.Fatalf("warm CoalescePrefix(%v) = (%p, leader=%v, err=%v), want (%p, false, nil)", shortPrefix, warmMid, warmLeader, warmErr, mid)
		}
		g.Done(warmMid)
	})

	t.Run("preexisting_split_boundary_preserves_ready_when_short_succeeds", func(t *testing.T) {
		m := newSyntheticTiny()
		tree := New(0)
		g := NewPrefixFlightGroup(tree)
		longPrefix := []int{10, 20, 30, 40}
		shortPrefix := []int{10, 20}

		longEntered := make(chan struct{})
		longRelease := make(chan struct{})
		longLeaderDone := make(chan w11b0CoalescePrefixResult, 1)

		go func() {
			n, leader, err := g.CoalescePrefix(t.Context(), "", longPrefix, func(context.Context) (*model.KVCache, []float32, error) {
				close(longEntered)
				<-longRelease
				s := m.NewSession()
				l := s.Prefill(longPrefix)
				return s.Cache, l, nil
			})
			longLeaderDone <- w11b0CoalescePrefixResult{node: n, leader: leader, err: err}
		}()

		<-longEntered

		mid, matched := tree.Lookup(shortPrefix)
		tree.Done(mid)
		if matched != len(shortPrefix) || mid == nil {
			t.Fatalf("Lookup(%v) = (%v, %d)", shortPrefix, mid, matched)
		}
		readyBefore := mid.Ready()

		followerWaiting := make(chan struct{})
		followerCtx := &w11b0SignalDoneContext{Context: t.Context(), onSelect: followerWaiting}
		longFollowerDone := make(chan w11b0CoalescePrefixResult, 1)
		go func() {
			n, leader, err := g.CoalescePrefix(followerCtx, "", longPrefix, func(context.Context) (*model.KVCache, []float32, error) {
				return nil, nil, errors.New("longer follower should not execute")
			})
			longFollowerDone <- w11b0CoalescePrefixResult{node: n, leader: leader, err: err}
		}()
		<-followerWaiting

		shortNode, shortLeader, shortErr := g.CoalescePrefix(t.Context(), "", shortPrefix, func(context.Context) (*model.KVCache, []float32, error) {
			s := m.NewSession()
			l := s.Prefill(shortPrefix)
			return s.Cache, l, nil
		})
		if shortErr != nil || !shortLeader || shortNode != mid {
			t.Fatalf("short CoalescePrefix = (%p, leader=%v, err=%v), want (%p, true, nil)", shortNode, shortLeader, shortErr, mid)
		}
		g.Done(shortNode)

		if mid.Ready() != readyBefore {
			t.Fatal("CoalescePrefix overwrote preexisting split boundary ready channel")
		}
		select {
		case <-readyBefore:
			t.Fatal("shared ready channel closed before longer child committed")
		default:
		}
		select {
		case r := <-longFollowerDone:
			t.Fatalf("longer follower unblocked prematurely on shorter commit: %+v", r)
		default:
		}

		close(longRelease)

		lr := <-longLeaderDone
		fr := <-longFollowerDone
		if lr.err != nil || fr.err != nil || lr.node == nil || fr.node != lr.node {
			t.Fatalf("long results: leader=%+v follower=%+v", lr, fr)
		}
		if lr.node.KV() == nil || lr.node.KV().Len() != len(longPrefix) {
			t.Fatalf("long node KV = %v, want len %d", lr.node.KV(), len(longPrefix))
		}
		g.Done(lr.node)
		g.Done(fr.node)
	})

	t.Run("long_commits_while_short_inflight_then_short_fails", func(t *testing.T) {
		m := newSyntheticTiny()
		tree := New(0)
		g := NewPrefixFlightGroup(tree)
		longPrefix := []int{11, 22, 33, 44}
		shortPrefix := []int{11, 22}

		longEntered := make(chan struct{})
		longRelease := make(chan struct{})
		longDone := make(chan w11b0CoalescePrefixResult, 1)
		go func() {
			n, leader, err := g.CoalescePrefix(t.Context(), "", longPrefix, func(context.Context) (*model.KVCache, []float32, error) {
				close(longEntered)
				<-longRelease
				s := m.NewSession()
				l := s.Prefill(longPrefix)
				return s.Cache, l, nil
			})
			longDone <- w11b0CoalescePrefixResult{node: n, leader: leader, err: err}
		}()
		<-longEntered

		shortEntered := make(chan struct{})
		shortRelease := make(chan struct{})
		shortDone := make(chan w11b0CoalescePrefixResult, 1)
		shortErr := errors.New("short failed after long committed")
		go func() {
			n, leader, err := g.CoalescePrefix(t.Context(), "", shortPrefix, func(context.Context) (*model.KVCache, []float32, error) {
				close(shortEntered)
				<-shortRelease
				return nil, nil, shortErr
			})
			shortDone <- w11b0CoalescePrefixResult{node: n, leader: leader, err: err}
		}()
		<-shortEntered

		close(longRelease)
		lr := <-longDone
		if lr.err != nil || lr.node == nil {
			t.Fatalf("long result = %+v", lr)
		}
		g.Done(lr.node)

		close(shortRelease)
		sr := <-shortDone
		if !errors.Is(sr.err, shortErr) {
			t.Fatalf("short result = %+v, want %v", sr, shortErr)
		}

		mid, matched := tree.Lookup(shortPrefix)
		tree.Done(mid)
		if matched != len(shortPrefix) || mid == nil {
			t.Fatalf("Lookup(%v) = (%v, %d)", shortPrefix, mid, matched)
		}
		if mid.State() != NodeWarm || !mid.IsWarm() {
			t.Fatalf("split boundary %v state = %v, want NodeWarm", shortPrefix, mid.State())
		}
		if mid.FlightErr() != nil {
			t.Fatalf("split boundary %v flightErr = %v, want nil", shortPrefix, mid.FlightErr())
		}
		if mid.KV() == nil || mid.KV().Len() != len(shortPrefix) {
			t.Fatalf("split boundary %v KV = %v, want len %d", shortPrefix, mid.KV(), len(shortPrefix))
		}
	})

	t.Run("long_aborts_while_short_inflight_then_short_fails_prunes_tree", func(t *testing.T) {
		tree := New(0)
		g := NewPrefixFlightGroup(tree)
		longPrefix := []int{12, 24, 36, 48}
		shortPrefix := []int{12, 24}

		longEntered := make(chan struct{})
		longRelease := make(chan struct{})
		longDone := make(chan w11b0CoalescePrefixResult, 1)
		go func() {
			n, leader, err := g.CoalescePrefix(t.Context(), "", longPrefix, func(context.Context) (*model.KVCache, []float32, error) {
				close(longEntered)
				<-longRelease
				return nil, nil, errors.New("long failed")
			})
			longDone <- w11b0CoalescePrefixResult{node: n, leader: leader, err: err}
		}()
		<-longEntered

		shortEntered := make(chan struct{})
		shortRelease := make(chan struct{})
		shortDone := make(chan w11b0CoalescePrefixResult, 1)
		go func() {
			n, leader, err := g.CoalescePrefix(t.Context(), "", shortPrefix, func(context.Context) (*model.KVCache, []float32, error) {
				close(shortEntered)
				<-shortRelease
				return nil, nil, errors.New("short failed")
			})
			shortDone <- w11b0CoalescePrefixResult{node: n, leader: leader, err: err}
		}()
		<-shortEntered

		close(longRelease)
		if lr := <-longDone; lr.err == nil {
			t.Fatal("expected long error")
		}

		close(shortRelease)
		if sr := <-shortDone; sr.err == nil {
			t.Fatal("expected short error")
		}

		if got := tree.MatchLen(longPrefix); got != 0 {
			t.Fatalf("MatchLen(%v) = %d, want 0", longPrefix, got)
		}
		if got := tree.Stats().Tokens; got != 0 {
			t.Fatalf("Stats().Tokens = %d, want 0", got)
		}
	})
}
