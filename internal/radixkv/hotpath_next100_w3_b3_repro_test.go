package radixkv

import "testing"

func TestHotPathNext100Bug101_InsertPagedErrorReleasesLeaf(t *testing.T) {
	pool, _ := newReproPagedPool(t, 64, 16)
	root, _ := pool.Tree.Lookup(nil)
	before := pool.Tree.tokens
	_, err := pool.InsertPaged(root, []int{1, 2}, []int{999999})
	if err == nil {
		t.Fatal("expected error for invalid block ID")
	}
	if pool.Tree.tokens != before {
		t.Fatalf("tree tokens changed after failed insert: before=%d after=%d", before, pool.Tree.tokens)
	}
	n, matched := pool.Tree.Lookup([]int{1, 2})
	if n != nil {
		pool.Tree.Done(n)
	}
	if matched != 0 {
		t.Fatalf("matched=%d, want 0", matched)
	}
}
