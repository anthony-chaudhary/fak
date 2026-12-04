package ctxmmu

import (
	"sync"
	"testing"
)

func TestCompactInPlaceFreelistSliceAliasing(t *testing.T) {
	comp := NewCompactor(CompactorConfig{WindowSizeK: 1})
	sw := NewSlidingWindow(comp)
	sw.AddPrefixSystem([]byte("system prompt"))
	sw.AddToolResultPages(1, "read_file", [][]byte{
		[]byte("first chunk"),
		[]byte("continuation chunk"),
	})
	sw.AddUserTurn(2, []byte("live turn 2 user message"))

	report, err := sw.Compact()
	if err != nil {
		t.Fatalf("Compact failed: %v", err)
	}
	if report.PagesReclaimed != 1 {
		t.Fatalf("expected 1 reclaimed page, got %d", report.PagesReclaimed)
	}

	reused := comp.Freelist().Get()
	reused.Content = append(reused.Content[:0], "corrupted"...)
	reused.TurnIndex = 99

	pages := sw.Pages()
	if len(pages) != 3 {
		t.Fatalf("expected 3 pages, got %d", len(pages))
	}
	last := pages[2]
	if last.Kind != PageKindUser || last.TurnIndex != 2 || string(last.Content) != "live turn 2 user message" {
		t.Fatalf("live page corrupted after freelist reuse: %+v", last)
	}
}

func TestForkCandidateConcurrentSquashRace(t *testing.T) {
	tokens := make([]int, 512)
	for i := range tokens {
		tokens[i] = i + 1
	}
	for i := 0; i < 1000; i++ {
		tbl := NewCOWPageTable()
		if _, err := tbl.CreateSession("s1"); err != nil {
			t.Fatalf("CreateSession: %v", err)
		}
		if err := tbl.AppendTokens("s1", tokens); err != nil {
			t.Fatalf("AppendTokens: %v", err)
		}
		if _, err := tbl.ForkCandidate("s1", "c1"); err != nil {
			t.Fatalf("ForkCandidate c1: %v", err)
		}

		start := make(chan struct{})
		var wg sync.WaitGroup
		wg.Add(2)
		go func() {
			defer wg.Done()
			<-start
			if _, err := tbl.ForkCandidate("c1", "c2"); err == nil {
				_ = tbl.SquashCandidate("c2")
			}
		}()
		go func() {
			defer wg.Done()
			<-start
			_ = tbl.SquashCandidate("c1")
		}()
		close(start)
		wg.Wait()

		start2 := make(chan struct{})
		wg.Add(2)
		go func() {
			defer wg.Done()
			<-start2
			if _, err := tbl.ForkCandidate("s1", "c3"); err == nil {
				_ = tbl.SquashCandidate("c3")
			}
		}()
		go func() {
			defer wg.Done()
			<-start2
			_ = tbl.ReleaseSession("s1")
		}()
		close(start2)
		wg.Wait()
	}
}

func TestPromoteCandidateErrorNoDoubleRelease(t *testing.T) {
	tbl := NewCOWPageTable()
	if _, err := tbl.CreateSession("s1"); err != nil {
		t.Fatalf("CreateSession: %v", err)
	}
	cand, err := tbl.ForkCandidate("s1", "c1")
	if err != nil {
		t.Fatalf("ForkCandidate: %v", err)
	}
	tokens := make([]int, 256)
	for i := range tokens {
		tokens[i] = i + 1
	}
	if err := cand.AppendTokens(tokens); err != nil {
		t.Fatalf("AppendTokens: %v", err)
	}
	if len(cand.Blocks) < 2 {
		t.Fatalf("expected at least 2 blocks, got %d", len(cand.Blocks))
	}
	tailBlk := cand.Blocks[len(cand.Blocks)-1]

	if err := tbl.ReleaseSession("s1"); err != nil {
		t.Fatalf("ReleaseSession: %v", err)
	}

	err = tbl.PromoteCandidate("c1", 1)
	if err != ErrParentNotFound {
		t.Fatalf("expected ErrParentNotFound, got %v", err)
	}

	if rc := tailBlk.RefCount(); rc != 1 {
		t.Fatalf("tail block prematurely released on failed PromoteCandidate: refcount=%d", rc)
	}

	if err := tbl.SquashCandidate("c1"); err != nil {
		t.Fatalf("SquashCandidate: %v", err)
	}
	if rc := tailBlk.RefCount(); rc != 0 {
		t.Fatalf("expected refcount 0 after SquashCandidate, got %d", rc)
	}
}
