package ctxmmu

import (
	"runtime"
	"testing"
	"weak"
)

func TestMMUCloseReleasesGlobalRegistries(t *testing.T) {
	ResetActiveMMUsForTest()
	activeMMUsMu.RLock()
	baseActive := len(activeMMUs)
	activeMMUsMu.RUnlock()
	mmuCOWMu.Lock()
	baseCOW := len(mmuCOWPageTables)
	mmuCOWMu.Unlock()
	mmuForkMu.Lock()
	baseFork := len(mmuForkManagers)
	mmuForkMu.Unlock()
	mmuKVPoolMu.Lock()
	baseKV := len(mmuKVPools)
	mmuKVPoolMu.Unlock()

	var nilMMU *MMU
	nilMMU.Close()

	const n = 64
	mmus := make([]*MMU, 0, n)
	for i := 0; i < n; i++ {
		m := NewWithLimit(4)
		_ = m.COWPageTable()
		_ = m.ForkManager()
		_ = m.KVPool()
		mmus = append(mmus, m)
	}

	for _, m := range mmus {
		m.Close()
	}
	mmus[0].Close()

	activeMMUsMu.RLock()
	gotActive := len(activeMMUs)
	activeMMUsMu.RUnlock()
	if gotActive != baseActive {
		t.Fatalf("activeMMUs len = %d, want %d after Close (LEAK)", gotActive, baseActive)
	}

	mmuCOWMu.Lock()
	gotCOW := len(mmuCOWPageTables)
	mmuCOWMu.Unlock()
	if gotCOW != baseCOW {
		t.Fatalf("mmuCOWPageTables len = %d, want %d after Close (LEAK)", gotCOW, baseCOW)
	}

	mmuForkMu.Lock()
	gotFork := len(mmuForkManagers)
	mmuForkMu.Unlock()
	if gotFork != baseFork {
		t.Fatalf("mmuForkManagers len = %d, want %d after Close (LEAK)", gotFork, baseFork)
	}

	mmuKVPoolMu.Lock()
	gotKV := len(mmuKVPools)
	mmuKVPoolMu.Unlock()
	if gotKV != baseKV {
		t.Fatalf("mmuKVPools len = %d, want %d after Close (LEAK)", gotKV, baseKV)
	}
}

func TestUnclosedMMUsAreReclaimedByGCAndPruned(t *testing.T) {
	ResetActiveMMUsForTest()
	var refs []weak.Pointer[MMU]
	func() {
		for i := 0; i < 32; i++ {
			m := NewWithLimit(4)
			refs = append(refs, weak.Make(m))
		}
	}()

	for i := 0; i < 5; i++ {
		runtime.GC()
	}
	reclaimed := 0
	for _, r := range refs {
		if r.Value() == nil {
			reclaimed++
		}
	}
	if reclaimed == 0 {
		t.Fatal("expected unclosed MMUs to be reclaimed by GC")
	}

	live := NewWithLimit(4)
	defer live.Close()
	activeMMUsMu.RLock()
	gotLen := len(activeMMUs)
	activeMMUsMu.RUnlock()
	if gotLen > (len(refs)-reclaimed)+1 {
		t.Fatalf("activeMMUs len = %d after GC prune, expected <= %d", gotLen, (len(refs)-reclaimed)+1)
	}
}
