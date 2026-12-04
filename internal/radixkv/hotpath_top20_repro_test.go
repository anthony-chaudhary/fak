package radixkv

import (
	"context"
	"errors"
	"fmt"
	"sync"
	"testing"
	"time"

	"github.com/anthony-chaudhary/fak/internal/ctxmmu"
	"github.com/anthony-chaudhary/fak/internal/model"
)

func TestBug3CoalescePrefixShorterSplitAbort(t *testing.T) {
	t.Run("shorter_abort_preserves_longer_inflight", func(t *testing.T) {
		m := newSyntheticTiny()
		tree := New(0)
		g := NewPrefixFlightGroup(tree)
		ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
		defer cancel()

		longPrefix := []int{1, 2, 3, 4}
		shortPrefix := []int{1, 2}

		started1 := make(chan struct{})
		release1 := make(chan struct{})
		type res1 struct {
			n   *node
			err error
		}
		done1 := make(chan res1, 1)

		go func() {
			n, _, err := g.CoalescePrefix(ctx, "", longPrefix, func(pctx context.Context) (*model.KVCache, []float32, error) {
				close(started1)
				<-release1
				sess := m.NewSession()
				l := sess.Prefill(longPrefix)
				return sess.Cache, l, nil
			})
			done1 <- res1{n: n, err: err}
		}()

		<-started1

		_, _, err2 := g.CoalescePrefix(ctx, "", shortPrefix, func(pctx context.Context) (*model.KVCache, []float32, error) {
			return nil, nil, errors.New("short failed")
		})
		if err2 == nil {
			t.Fatalf("expected error from shorter prefix")
		}

		close(release1)
		r1 := <-done1
		if r1.err != nil {
			t.Fatalf("longer prefix failed: %v", r1.err)
		}
		if r1.n == nil {
			t.Fatalf("expected non-nil node for longer prefix")
		}
		g.Done(r1.n)

		if got := tree.MatchLen(longPrefix); got != len(longPrefix) {
			t.Fatalf("MatchLen(%v) = %d, want %d", longPrefix, got, len(longPrefix))
		}
		if got := tree.tokens; got != len(longPrefix) {
			t.Fatalf("tokens = %d, want %d", got, len(longPrefix))
		}
	})

	t.Run("both_abort_prunes_empty_ancestors", func(t *testing.T) {
		tree := New(0)
		g := NewPrefixFlightGroup(tree)
		ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
		defer cancel()

		longPrefix := []int{1, 2, 3, 4}
		shortPrefix := []int{1, 2}

		started1 := make(chan struct{})
		release1 := make(chan struct{})
		done1 := make(chan error, 1)

		go func() {
			_, _, err := g.CoalescePrefix(ctx, "", longPrefix, func(pctx context.Context) (*model.KVCache, []float32, error) {
				close(started1)
				<-release1
				return nil, nil, errors.New("long failed")
			})
			done1 <- err
		}()

		<-started1

		_, _, err2 := g.CoalescePrefix(ctx, "", shortPrefix, func(pctx context.Context) (*model.KVCache, []float32, error) {
			return nil, nil, errors.New("short failed")
		})
		if err2 == nil {
			t.Fatalf("expected error from shorter prefix")
		}

		close(release1)
		if err1 := <-done1; err1 == nil {
			t.Fatalf("expected error from longer prefix")
		}

		if got := tree.MatchLen(longPrefix); got != 0 {
			t.Fatalf("MatchLen(%v) = %d, want 0", longPrefix, got)
		}
		if got := tree.tokens; got != 0 {
			t.Fatalf("tokens = %d, want 0", got)
		}
	})
}

func TestBug4PagedRadixKVPoolDataRace(t *testing.T) {
	kvPool, err := ctxmmu.NewKVPool(ctxmmu.KVPoolConfig{
		TotalPages:    64,
		TokensPerPage: 2,
		NumLayers:     2,
		NumKVHeads:    2,
		HeadDim:       16,
		DType:         ctxmmu.KVDTypeFP32,
		Topology:      ctxmmu.KVTopologyGQA,
	})
	if err != nil {
		t.Fatalf("NewKVPool failed: %v", err)
	}
	pool := NewPagedRadixKVPool(0, kvPool)

	boundary, _ := pool.Tree.Lookup(nil)
	leaf, _, err := pool.InsertWithAllocatedTokens(boundary, []int{1, 2, 3, 4})
	if err != nil {
		t.Fatalf("InsertWithAllocatedTokens failed: %v", err)
	}
	pool.Tree.Done(leaf)

	var wg sync.WaitGroup
	start := make(chan struct{})
	for i := 0; i < 4; i++ {
		wg.Add(1)
		go func(id int) {
			defer wg.Done()
			<-start
			for j := 0; j < 20; j++ {
				if id%2 == 0 {
					tbl, _, hit, err := pool.BindPrefix([]int{1, 2}, fmt.Sprintf("s-%d-%d", id, j))
					if err == nil && hit && tbl != nil {
						_ = pool.ReleaseBlockTable(tbl)
					}
				} else {
					_ = pool.ResolveMetalPageTable(leaf)
					_ = pool.ResolvePublishedChain([]int{1, 2, 3, 4})
				}
			}
		}(i)
	}
	close(start)
	wg.Wait()
}
