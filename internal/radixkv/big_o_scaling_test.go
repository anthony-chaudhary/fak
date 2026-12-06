package radixkv

import (
	"fmt"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/ctxmmu"
)

func BenchmarkCheckpointRingEvictScaling(b *testing.B) {
	for _, n := range []int{32, 256, 2048} {
		b.Run(fmt.Sprintf("n=%d", n), func(b *testing.B) {
			alloc := ctxmmu.NewPhysicalBlockAllocator(4, 16)
			blk, err := alloc.Allocate()
			if err != nil {
				b.Fatal(err)
			}
			pages := []int{blk.ID}
			ring := NewCheckpointRing(alloc, n, 1)
			pos := 1
			for i := 0; i < n; i++ {
				if err := ring.Advance("lane", pos, pages); err != nil {
					b.Fatal(err)
				}
				if _, err := ring.Save("lane"); err != nil {
					b.Fatal(err)
				}
				pos++
			}
			b.ReportAllocs()
			b.ResetTimer()
			for i := 0; i < b.N; i++ {
				if err := ring.Advance("lane", pos, pages); err != nil {
					b.Fatal(err)
				}
				if _, err := ring.Save("lane"); err != nil {
					b.Fatal(err)
				}
				pos++
			}
		})
	}
}

func BenchmarkCheckpointRingEraseMiddleScaling(b *testing.B) {
	for _, n := range []int{32, 256, 2048} {
		b.Run(fmt.Sprintf("n=%d", n), func(b *testing.B) {
			alloc := ctxmmu.NewPhysicalBlockAllocator(4, 16)
			blk, err := alloc.Allocate()
			if err != nil {
				b.Fatal(err)
			}
			pages := []int{blk.ID}
			ring := NewCheckpointRing(alloc, n, 1)
			ids := make([]CheckpointID, n)
			pos := 1
			for i := 0; i < n; i++ {
				if err := ring.Advance("lane", pos, pages); err != nil {
					b.Fatal(err)
				}
				id, err := ring.Save("lane")
				if err != nil {
					b.Fatal(err)
				}
				ids[i] = id
				pos++
			}
			mid := n / 2
			b.ReportAllocs()
			b.ResetTimer()
			for i := 0; i < b.N; i++ {
				target := ids[mid]
				if err := ring.Erase("lane", target); err != nil {
					b.Fatal(err)
				}
				if err := ring.Advance("lane", pos, pages); err != nil {
					b.Fatal(err)
				}
				newID, err := ring.Save("lane")
				if err != nil {
					b.Fatal(err)
				}
				ids[mid] = newID
				pos++
			}
		})
	}
}

func BenchmarkFingerprintRegisterEvictScaling(b *testing.B) {
	for _, n := range []int{16, 128, 1024} {
		b.Run(fmt.Sprintf("n=%d", n), func(b *testing.B) {
			const chunkSize = 16
			seqs := make([][]int32, n)
			for s := 0; s < n; s++ {
				toks := make([]int32, chunkSize)
				for j := range toks {
					toks[j] = int32(s*chunkSize + j + 1)
				}
				seqs[s] = toks
			}
			b.ReportAllocs()
			b.ResetTimer()
			for i := 0; i < b.N; i++ {
				idx := NewFingerprintIndex(chunkSize)
				for s := 0; s < n; s++ {
					if _, err := idx.Register(seqs[s], s*chunkSize); err != nil {
						b.Fatal(err)
					}
				}
				for s := 0; s < n; s++ {
					idx.Evict(s * chunkSize)
				}
			}
		})
	}
}

func BenchmarkFingerprintMatchScaling(b *testing.B) {
	for _, n := range []int{64, 512, 4096} {
		b.Run(fmt.Sprintf("n=%d", n), func(b *testing.B) {
			const chunkSize = 16
			idx := NewFingerprintIndex(chunkSize)
			toks := make([]int32, n)
			for i := range toks {
				toks[i] = int32(i + 1)
			}
			if _, err := idx.Register(toks, 0); err != nil {
				b.Fatal(err)
			}
			b.ReportAllocs()
			b.ResetTimer()
			for i := 0; i < b.N; i++ {
				cands := idx.Match(toks)
				if len(cands) == 0 {
					b.Fatal("expected match")
				}
			}
		})
	}
}

func BenchmarkPagedBindingShallowestDescendantScaling(b *testing.B) {
	for _, n := range []int{16, 128, 1024} {
		b.Run(fmt.Sprintf("n=%d", n), func(b *testing.B) {
			pool := NewPagedRadixKVPool(100000, nil)
			parent := &node{
				createdAt: 100,
				children:  make(map[int]*node, n),
			}
			for i := 0; i < n; i++ {
				ch := &node{
					parent:    parent,
					createdAt: uint64(200 + n - i),
				}
				parent.children[i] = ch
				pool.nodeBlocks[ch] = []int{i + 1}
			}
			b.ReportAllocs()
			b.ResetTimer()
			for i := 0; i < b.N; i++ {
				blks := pool.findShallowestDescendantBlocksLocked(parent)
				if len(blks) == 0 {
					b.Fatal("expected blocks")
				}
			}
		})
	}
}

func BenchmarkSessionCoverScaling(b *testing.B) {
	for _, n := range []int{64, 512, 4096} {
		b.Run(fmt.Sprintf("n=%d", n), func(b *testing.B) {
			tree := New(100000)
			toks := make([]int, n)
			for i := range toks {
				toks[i] = i + 1
			}
			boundary := tree.root
			for k := 0; k < n; k++ {
				boundary = tree.Insert(boundary, toks[k:k+1], nil)
				tree.Done(boundary)
			}
			gen := tree.OpenSession("s1")
			b.ReportAllocs()
			b.ResetTimer()
			for i := 0; i < b.N; i++ {
				matched := tree.RegisterSessionLeaf("", "s1", gen, toks)
				if matched != n {
					b.Fatalf("matched %d != %d", matched, n)
				}
			}
		})
	}
}

func TestCheckpointRingFIFOAndBoundedSpaceParity(t *testing.T) {
	alloc := ctxmmu.NewPhysicalBlockAllocator(4, 16)
	blk, err := alloc.Allocate()
	if err != nil {
		t.Fatal(err)
	}
	pages := []int{blk.ID}
	ring := NewCheckpointRing(alloc, 3, 1)
	defer ring.Close()

	ids := make([]CheckpointID, 5)
	for i := 0; i < 5; i++ {
		if err := ring.Advance("l1", i+1, pages); err != nil {
			t.Fatal(err)
		}
		id, err := ring.Save("l1")
		if err != nil {
			t.Fatal(err)
		}
		ids[i] = id
	}
	if ring.Len("l1") != 3 {
		t.Fatalf("len = %d, want 3", ring.Len("l1"))
	}
	for _, evicted := range ids[:2] {
		if _, err := ring.Restore("l1", evicted); err != ErrCheckpointUnknown {
			t.Fatalf("evicted %v restore = %v, want ErrCheckpointUnknown", evicted, err)
		}
	}
	if err := ring.Erase("l1", ids[3]); err != nil {
		t.Fatal(err)
	}
	if ring.Len("l1") != 2 {
		t.Fatalf("len after erase = %d, want 2", ring.Len("l1"))
	}
	list := ring.order["l1"]
	if list == nil || list.head == nil || list.tail == nil {
		t.Fatal("expected non-empty checkpoint list")
	}
	if list.head.id != ids[2] || list.tail.id != ids[4] || list.head.next != list.tail || list.tail.prev != list.head {
		t.Fatalf("list order mismatch: head=%v tail=%v", list.head.id, list.tail.id)
	}
	latestID, latestPos, ok := ring.Latest("l1")
	if !ok || latestID != ids[4] || latestPos != 5 {
		t.Fatalf("Latest = (%v, %d, %v), want (%v, 5, true)", latestID, latestPos, ok, ids[4])
	}
	if err := ring.Erase("l1", ids[2]); err != nil {
		t.Fatal(err)
	}
	if err := ring.Erase("l1", ids[4]); err != nil {
		t.Fatal(err)
	}
	if ring.Len("l1") != 0 || ring.order["l1"] != nil || ring.checkpts["l1"] != nil {
		t.Fatal("expected empty lane maps after erasing all checkpoints")
	}
}

func TestFingerprintIndexParity(t *testing.T) {
	idx := NewFingerprintIndex(4)
	if n, err := idx.Register([]int32{1, 2}, 0); err != nil || n != 0 {
		t.Fatalf("short Register = (%d, %v), want (0, nil)", n, err)
	}
	toks := []int32{10, 20, 30, 40, 50, 60, 70, 80}
	if n, err := idx.Register(toks, 100); err != nil || n != 2 {
		t.Fatalf("Register = (%d, %v), want (2, nil)", n, err)
	}
	if _, err := idx.Register(toks, 100); err == nil {
		t.Fatal("expected duplicate srcOffset error")
	}
	cands := idx.Match(toks)
	if len(cands) != 1 || cands[0].ID != "fp:100" || cands[0].DstStart != 0 || cands[0].DstEnd != 8 {
		t.Fatalf("Match = %+v", cands)
	}
	if removed := idx.Evict(100); removed != 2 || idx.Len() != 0 {
		t.Fatalf("Evict = %d, len = %d, want 2, 0", removed, idx.Len())
	}
	if n, err := idx.Register(toks, 100); err != nil || n != 2 {
		t.Fatalf("re-Register after Evict = (%d, %v), want (2, nil)", n, err)
	}
}

func TestPagedBindingSortedChildNodesParity(t *testing.T) {
	pool := NewPagedRadixKVPool(1024, nil)
	parent := &node{createdAt: 50, children: make(map[int]*node)}
	c1 := &node{parent: parent, createdAt: 80}
	c2 := &node{parent: parent, createdAt: 30}
	c3 := &node{parent: parent, createdAt: 40}
	parent.children[1] = c1
	parent.children[2] = c2
	parent.children[3] = c3
	pool.nodeBlocks[c1] = []int{1}
	pool.nodeBlocks[c2] = []int{2}
	pool.nodeBlocks[c3] = []int{3}

	sorted := sortedChildNodes(parent.children)
	if len(sorted) != 3 || sorted[0] != c2 || sorted[1] != c3 || sorted[2] != c1 {
		t.Fatalf("sortedChildNodes order mismatch: %+v", sorted)
	}
	blks := pool.findShallowestDescendantBlocksLocked(parent)
	if len(blks) != 1 || blks[0] != 2 {
		t.Fatalf("findShallowestDescendantBlocksLocked = %v, want [2]", blks)
	}
}

func TestSessionCoverDropParity(t *testing.T) {
	tree := New(1024)
	b1 := tree.Insert(tree.root, []int{1, 2, 3, 4}, nil)
	tree.Done(b1)
	gen := tree.OpenSession("s1")
	if m := tree.RegisterSessionLeaf("", "s1", gen, []int{1, 2, 3, 4}); m != 4 {
		t.Fatalf("RegisterSessionLeaf = %d, want 4", m)
	}
	boundary, matched := tree.Lookup([]int{1, 2, 9, 10})
	b2 := tree.Insert(boundary, []int{1, 2, 9, 10}[matched:], nil)
	tree.Done(b2)
	if tree.SessionImmuneNodes() != 2 {
		t.Fatalf("SessionImmuneNodes after split = %d, want 2", tree.SessionImmuneNodes())
	}
	tree.ReleaseSession("s1")
	if tree.SessionImmuneNodes() != 0 {
		t.Fatalf("SessionImmuneNodes after ReleaseSession = %d, want 0", tree.SessionImmuneNodes())
	}
}
