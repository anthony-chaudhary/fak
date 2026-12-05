package radixkv

import "testing"

func TestHotPathNext100Bug105_UnpinNodeUnpinsAncestors(t *testing.T) {
	t.Run("repro_unpin_prefix_evicts_ancestor", func(t *testing.T) {
		tree := New(2)
		b1, _ := tree.Lookup([]int{1})
		n1 := tree.Insert(b1, []int{1}, nil)
		tree.Done(n1)

		n12 := tree.PinPrefix([]int{1, 2})
		b3, m3 := tree.Lookup([]int{1, 2, 3})
		if m3 != 2 {
			t.Fatalf("matched = %d, want 2", m3)
		}
		n3 := tree.Insert(b3, []int{1, 2, 3}[m3:], nil)
		tree.Done(n3)

		tree.UnpinPrefix([]int{1, 2})
		if tree.IsNodePinned(n12) {
			t.Fatal("n12 still pinned after UnpinPrefix")
		}
		if tree.IsNodePinned(n1) {
			t.Fatal("ancestor n1 still pinned after UnpinPrefix")
		}
		if got := tree.PinnedNodes(); got != 0 {
			t.Fatalf("PinnedNodes = %d, want 0", got)
		}

		b4, _ := tree.Lookup([]int{4, 5})
		n4 := tree.Insert(b4, []int{4, 5}, nil)
		tree.Done(n4)

		if got := tree.MatchLen([]int{1}); got != 0 {
			t.Fatalf("ancestor [1] survived evictToBudget: MatchLen = %d, want 0", got)
		}
		if got := tree.Stats().Tokens; got != 2 {
			t.Fatalf("Stats.Tokens = %d, want 2", got)
		}
	})

	t.Run("split_pinned_prefix_unpins_ancestor", func(t *testing.T) {
		tree := New(2)
		n12 := tree.PinPrefix([]int{1, 2})
		n1, m := tree.Lookup([]int{1})
		if m != 1 || n1 == n12 {
			t.Fatalf("split failed: matched=%d n1=%p n12=%p", m, n1, n12)
		}
		tree.Done(n1)
		if !tree.IsNodePinned(n1) || !tree.IsNodePinned(n12) {
			t.Fatal("expected split nodes to remain pinned before unpin")
		}

		tree.UnpinPrefix([]int{1, 2})
		if tree.IsNodePinned(n1) || tree.IsNodePinned(n12) || tree.PinnedNodes() != 0 {
			t.Fatalf("expected all nodes unpinned, got n1=%v n12=%v total=%d",
				tree.IsNodePinned(n1), tree.IsNodePinned(n12), tree.PinnedNodes())
		}
		tree.SetRetention(0)
		if got := tree.Stats().Tokens; got != 0 {
			t.Fatalf("Stats.Tokens = %d after SetRetention(0), want 0", got)
		}
	})

	t.Run("shared_ancestor_stays_pinned_while_sibling_pinned", func(t *testing.T) {
		tree := New(10)
		n12 := tree.PinPrefix([]int{1, 2})
		n13 := tree.PinPrefix([]int{1, 3})
		n1, m := tree.Lookup([]int{1})
		if m != 1 {
			t.Fatalf("matched = %d, want 1", m)
		}
		tree.Done(n1)

		tree.UnpinPrefix([]int{1, 2})
		if tree.IsNodePinned(n12) {
			t.Fatal("n12 still pinned after UnpinPrefix")
		}
		if !tree.IsNodePinned(n1) || !tree.IsNodePinned(n13) {
			t.Fatal("shared ancestor n1 and sibling n13 must remain pinned")
		}

		tree.SetRetention(0)
		if got := tree.MatchLen([]int{1, 2}); got != 1 {
			t.Fatalf("unpinned sibling [1,2] MatchLen = %d, want 1", got)
		}
		if got := tree.MatchLen([]int{1, 3}); got != 2 {
			t.Fatalf("pinned sibling [1,3] MatchLen = %d, want 2", got)
		}

		tree.UnpinPrefix([]int{1, 3})
		if tree.IsNodePinned(n13) || tree.IsNodePinned(n1) || tree.PinnedNodes() != 0 {
			t.Fatalf("expected all unpinned after unpinning last sibling: n1=%v n13=%v total=%d",
				tree.IsNodePinned(n1), tree.IsNodePinned(n13), tree.PinnedNodes())
		}
		tree.SetRetention(0)
		if got := tree.Stats().Tokens; got != 0 {
			t.Fatalf("Stats.Tokens = %d after SetRetention(0), want 0", got)
		}
	})

	t.Run("unpin_soft_child_keeps_pinned_ancestor", func(t *testing.T) {
		tree := New(10)
		n1 := tree.PinPrefix([]int{1})
		b, m := tree.Lookup([]int{1, 2})
		n12 := tree.Insert(b, []int{1, 2}[m:], nil)
		tree.Done(n12)
		if err := tree.SetNodeRetention(n12, RetentionRequest{
			Priority: ContinuationSoftPriority,
			TTL:      ContinuationSoftTTLTicks,
			Admitted: int64(tree.clock),
		}); err != nil {
			t.Fatalf("SetNodeRetention failed: %v", err)
		}

		tree.UnpinNode(n12)
		if !tree.IsNodePinned(n1) || tree.PinnedNodes() != 1 {
			t.Fatalf("unpinning soft child cleared explicit ancestor pin: n1=%v total=%d",
				tree.IsNodePinned(n1), tree.PinnedNodes())
		}
	})

	t.Run("namespace_unpin_unpins_ancestors_within_namespace", func(t *testing.T) {
		tree := New(10)
		b, _ := tree.LookupNS("ns-a", []int{1})
		a1 := tree.Insert(b, []int{1}, nil)
		tree.Done(a1)
		a12 := tree.PinPrefixNS("ns-a", []int{1, 2})
		b12 := tree.PinPrefixNS("ns-b", []int{1, 2})

		tree.UnpinPrefixNS("ns-a", []int{1, 2})
		if tree.IsNodePinned(a12) || tree.IsNodePinned(a1) {
			t.Fatalf("ns-a nodes remained pinned: a1=%v a12=%v", tree.IsNodePinned(a1), tree.IsNodePinned(a12))
		}
		if !tree.IsNodePinned(b12) {
			t.Fatal("ns-b pin was affected by ns-a unpin")
		}

		tree.SetRetention(0)
		if got := tree.MatchLenNS("ns-a", []int{1}); got != 0 {
			t.Fatalf("ns-a MatchLen = %d, want 0", got)
		}
		if got := tree.MatchLenNS("ns-b", []int{1, 2}); got != 2 {
			t.Fatalf("ns-b MatchLen = %d, want 2", got)
		}
	})

	t.Run("unpin_intermediate_keeps_pinned_descendant_path", func(t *testing.T) {
		tree := New(10)
		n123 := tree.PinPrefix([]int{1, 2, 3})
		n12, _ := tree.Lookup([]int{1, 2})
		tree.Done(n12)
		n1, _ := tree.Lookup([]int{1})
		tree.Done(n1)

		tree.UnpinPrefix([]int{1, 2})
		if !tree.IsNodePinned(n123) || !tree.IsNodePinned(n12) || !tree.IsNodePinned(n1) {
			t.Fatalf("ancestor path lost pin while descendant still pinned: n1=%v n12=%v n123=%v",
				tree.IsNodePinned(n1), tree.IsNodePinned(n12), tree.IsNodePinned(n123))
		}

		tree.UnpinPrefix([]int{1, 2, 3})
		if tree.IsNodePinned(n123) || tree.IsNodePinned(n12) || tree.IsNodePinned(n1) || tree.PinnedNodes() != 0 {
			t.Fatalf("expected entire chain unpinned: n1=%v n12=%v n123=%v total=%d",
				tree.IsNodePinned(n1), tree.IsNodePinned(n12), tree.IsNodePinned(n123), tree.PinnedNodes())
		}
		tree.SetRetention(0)
		if got := tree.Stats().Tokens; got != 0 {
			t.Fatalf("Stats.Tokens = %d after SetRetention(0), want 0", got)
		}
	})

	t.Run("finite_ttl_child_does_not_block_ancestor_unpin", func(t *testing.T) {
		tree := New(10)
		b1, _ := tree.Lookup([]int{1})
		n1 := tree.Insert(b1, []int{1}, nil)
		tree.Done(n1)
		n12 := tree.PinPrefix([]int{1, 2})

		b3, m3 := tree.Lookup([]int{1, 3})
		n13 := tree.Insert(b3, []int{1, 3}[m3:], nil)
		tree.Done(n13)
		if err := tree.SetNodeRetention(n13, RetentionRequest{
			Priority: MaxRetentionPriority,
			TTL:      2,
			Admitted: int64(tree.clock),
		}); err != nil {
			t.Fatalf("SetNodeRetention failed: %v", err)
		}

		tree.UnpinNode(n12)
		if tree.IsNodePinned(n12) || tree.IsNodePinned(n1) {
			t.Fatalf("finite-TTL sibling blocked ancestor unpin: n1=%v n12=%v",
				tree.IsNodePinned(n1), tree.IsNodePinned(n12))
		}
		if !tree.IsNodePinned(n13) {
			t.Fatal("finite-TTL child lost retention before TTL expiry")
		}

		tree.clock += 3
		if tree.IsNodePinned(n13) {
			t.Fatal("finite-TTL child remained pinned after TTL expiry")
		}
		tree.SetRetention(0)
		if got := tree.Stats().Tokens; got != 0 {
			t.Fatalf("Stats.Tokens = %d after SetRetention(0), want 0", got)
		}
	})

	t.Run("session_coverage_independent_of_unpin", func(t *testing.T) {
		tree := New(10)
		b1, _ := tree.Lookup([]int{1})
		n1 := tree.Insert(b1, []int{1}, nil)
		tree.Done(n1)
		n12 := tree.PinPrefix([]int{1, 2})

		b3, m3 := tree.Lookup([]int{1, 2, 3})
		n3 := tree.Insert(b3, []int{1, 2, 3}[m3:], nil)
		tree.Done(n3)

		gen := tree.OpenSession("s1")
		if got := tree.RegisterSessionLeaf("", "s1", gen, []int{1, 2, 3}); got != 3 {
			t.Fatalf("RegisterSessionLeaf = %d, want 3", got)
		}

		tree.UnpinPrefix([]int{1, 2})
		if n1.pinned || n12.pinned {
			t.Fatalf("pinned flags should be cleared: n1=%v n12=%v", n1.pinned, n12.pinned)
		}
		if !tree.IsNodePinned(n1) || !tree.IsNodePinned(n12) {
			t.Fatal("nodes covered by active session must remain immune")
		}

		tree.SetRetention(0)
		if got := tree.MatchLen([]int{1, 2, 3}); got != 3 {
			t.Fatalf("session-covered path evicted early: MatchLen = %d, want 3", got)
		}

		tree.ReleaseSession("s1")
		if tree.IsNodePinned(n1) || tree.IsNodePinned(n12) || tree.PinnedNodes() != 0 {
			t.Fatal("nodes stayed immune after ReleaseSession")
		}
		tree.SetRetention(0)
		if got := tree.Stats().Tokens; got != 0 {
			t.Fatalf("Stats.Tokens = %d after ReleaseSession + SetRetention(0), want 0", got)
		}
	})

	t.Run("unpin_detached_node_does_not_unpin_tree", func(t *testing.T) {
		tree := New(10)
		n1 := tree.PinPrefix([]int{1})
		n12 := tree.PinPrefix([]int{1, 2})
		if freed := tree.EvictNode(n12); freed != 1 {
			t.Fatalf("EvictNode freed %d, want 1", freed)
		}

		tree.UnpinNode(n12)
		if tree.IsNodePinned(n12) {
			t.Fatal("detached node stayed pinned")
		}
		if !tree.IsNodePinned(n1) {
			t.Fatal("unpinning detached node affected attached ancestor")
		}
	})
}
