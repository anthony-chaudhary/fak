package sessionjournal

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"sync"
	"testing"
	"time"
)

func dirDataBytes(t *testing.T, dir string) int64 {
	t.Helper()
	entries, err := os.ReadDir(dir)
	if err != nil {
		t.Fatalf("readdir %s: %v", dir, err)
	}
	var total int64
	for _, entry := range entries {
		if entry.IsDir() {
			continue
		}
		info, err := entry.Info()
		if err != nil {
			t.Fatalf("stat %s: %v", entry.Name(), err)
		}
		total += info.Size()
	}
	return total
}

func TestAutoCompactEnforcesStrictByteCapUnderSustainedAppend(t *testing.T) {
	const budget int64 = 4096
	t.Setenv(EnvMaxBytes, fmt.Sprintf("%d", budget))

	dir := t.TempDir()
	path := filepath.Join(dir, "events.jsonl")
	base := time.Date(2026, 12, 6, 12, 0, 0, 0, time.UTC)

	if err := Append(path, Event{
		Kind:  KindOpen,
		ID:    "active-keep",
		TS:    base.Format(time.RFC3339),
		PID:   4242,
		Agent: "codex",
		Drive: &DriveCarry{TurnsLeft: 7, Generation: 2},
	}); err != nil {
		t.Fatalf("open active: %v", err)
	}

	for i := 0; i < 80; i++ {
		tsOpen := base.Add(time.Duration(i*2+1) * time.Second).Format(time.RFC3339)
		tsClose := base.Add(time.Duration(i*2+2) * time.Second).Format(time.RFC3339)
		id := fmt.Sprintf("closed-%03d", i)
		if err := Append(path, Event{Kind: KindOpen, ID: id, TS: tsOpen, PID: 1000 + i, Agent: "opencode"}); err != nil {
			t.Fatalf("append open %d: %v", i, err)
		}
		if err := Append(path, Event{Kind: KindClose, ID: id, TS: tsClose, PID: 1000 + i, Reason: "exit 0"}); err != nil {
			t.Fatalf("append close %d: %v", i, err)
		}
		if got := dirDataBytes(t, dir); got > budget {
			t.Fatalf("step %d: total dir bytes=%d exceeds budget=%d", i, got, budget)
		}
	}

	if err := Append(path, Event{
		Kind: KindBeat,
		ID:   "active-keep",
		TS:   base.Add(10 * time.Minute).Format(time.RFC3339),
		PID:  4242,
	}); err != nil {
		t.Fatalf("beat active: %v", err)
	}

	if got := dirDataBytes(t, dir); got > budget {
		t.Fatalf("final dir bytes=%d exceeds budget=%d", got, budget)
	}

	events, health := LoadFileReport(path)
	if health.Degraded() {
		t.Fatalf("degraded journal after auto-compact: %+v", health)
	}
	sessions := FoldEvents(events)
	var foundActive *Session
	for i := range sessions {
		if sessions[i].ID == "active-keep" {
			foundActive = &sessions[i]
			break
		}
	}
	if foundActive == nil {
		t.Fatalf("active session lost after sustained auto-compaction")
	}
	if foundActive.Closed || foundActive.PID != 4242 || foundActive.Drive == nil || foundActive.Drive.TurnsLeft != 7 {
		t.Fatalf("active session state corrupted: %+v", *foundActive)
	}
	if !foundActive.LastSeen.Equal(base.Add(10 * time.Minute)) {
		t.Fatalf("active LastSeen=%s, want %s", foundActive.LastSeen, base.Add(10*time.Minute))
	}
}

func TestAppendToPreexistingOversizedJournalCompactsCleanly(t *testing.T) {
	const budget int64 = 8192
	t.Setenv(EnvMaxBytes, fmt.Sprintf("%d", budget))

	dir := t.TempDir()
	path := filepath.Join(dir, "events.jsonl")
	base := time.Date(2026, 8, 19, 1, 0, 0, 0, time.UTC)

	f, err := os.Create(path)
	if err != nil {
		t.Fatalf("create oversized journal: %v", err)
	}
	enc := json.NewEncoder(f)
	for i := 0; i < 600; i++ {
		id := fmt.Sprintf("hist-%04d", i)
		if err := enc.Encode(Event{
			Schema: Schema,
			Kind:   KindOpen,
			ID:     id,
			TS:     base.Add(time.Duration(i) * time.Minute).Format(time.RFC3339),
			PID:    2000 + i,
			Agent:  "opencode",
		}); err != nil {
			f.Close()
			t.Fatalf("seed open %d: %v", i, err)
		}
		if err := enc.Encode(Event{
			Schema: Schema,
			Kind:   KindClose,
			ID:     id,
			TS:     base.Add(time.Duration(i)*time.Minute + 30*time.Second).Format(time.RFC3339),
			Reason: "exit 0",
		}); err != nil {
			f.Close()
			t.Fatalf("seed close %d: %v", i, err)
		}
	}
	if err := enc.Encode(Event{
		Schema: Schema,
		Kind:   KindOpen,
		ID:     "live-existing",
		TS:     base.Add(24 * time.Hour).Format(time.RFC3339),
		PID:    9999,
		Agent:  "claude",
	}); err != nil {
		f.Close()
		t.Fatalf("seed live: %v", err)
	}
	for i := 1; i <= 50; i++ {
		if err := enc.Encode(Event{
			Schema: Schema,
			Kind:   KindBeat,
			ID:     "live-existing",
			TS:     base.Add(24*time.Hour + time.Duration(i)*time.Minute).Format(time.RFC3339),
		}); err != nil {
			f.Close()
			t.Fatalf("seed beat %d: %v", i, err)
		}
	}
	_, _ = f.WriteString("{torn-tail-line\n")
	if err := f.Close(); err != nil {
		t.Fatalf("close seeded journal: %v", err)
	}

	beforeInfo, err := os.Stat(path)
	if err != nil {
		t.Fatalf("stat seeded: %v", err)
	}
	if beforeInfo.Size() <= budget*10 {
		t.Fatalf("expected oversized seed > %d, got %d", budget*10, beforeInfo.Size())
	}

	folder := NewIncrementalFolder(path)
	if _, err := folder.Load(); err != nil {
		t.Fatalf("initial incremental load: %v", err)
	}

	newTS := base.Add(48 * time.Hour)
	if err := Append(path, Event{
		Kind:  KindOpen,
		ID:    "new-after-compact",
		TS:    newTS.Format(time.RFC3339),
		PID:   7777,
		Agent: "gemini",
	}); err != nil {
		t.Fatalf("append to oversized journal: %v", err)
	}

	afterInfo, err := os.Stat(path)
	if err != nil {
		t.Fatalf("stat compacted: %v", err)
	}
	if afterInfo.Size() > budget {
		t.Fatalf("compacted size=%d exceeds budget=%d", afterInfo.Size(), budget)
	}
	if got := dirDataBytes(t, dir); got > budget {
		t.Fatalf("total dir bytes=%d exceeds budget=%d", got, budget)
	}

	events, health := LoadFileReport(path)
	if health.Degraded() {
		t.Fatalf("degraded journal after oversized compaction: %+v", health)
	}
	sessions := FoldEvents(events)
	byID := map[string]Session{}
	for _, s := range sessions {
		byID[s.ID] = s
	}
	live, ok := byID["live-existing"]
	if !ok {
		t.Fatalf("pre-existing live session missing after compaction")
	}
	if live.Closed || live.PID != 9999 || !live.LastSeen.Equal(base.Add(24*time.Hour+50*time.Minute)) {
		t.Fatalf("pre-existing live session folded wrong: %+v", live)
	}
	newest, ok := byID["new-after-compact"]
	if !ok || newest.PID != 7777 || newest.Closed {
		t.Fatalf("newly appended session missing or wrong: %+v", newest)
	}

	incSessions, err := folder.Load()
	if err != nil {
		t.Fatalf("incremental reload after compaction: %v", err)
	}
	if len(incSessions) != len(sessions) {
		t.Fatalf("incremental sessions=%d, want %d", len(incSessions), len(sessions))
	}
}

func TestConcurrentAppendUnderAutoCompactRemainsSafe(t *testing.T) {
	const budget int64 = 4096
	t.Setenv(EnvMaxBytes, fmt.Sprintf("%d", budget))

	dir := t.TempDir()
	path := filepath.Join(dir, "events.jsonl")
	base := time.Date(2026, 12, 6, 15, 0, 0, 0, time.UTC)

	const workers = 8
	const perWorker = 16
	var wg sync.WaitGroup
	errs := make(chan error, workers*perWorker)

	for w := 0; w < workers; w++ {
		wg.Add(1)
		go func(w int) {
			defer wg.Done()
			for i := 0; i < perWorker; i++ {
				id := fmt.Sprintf("w%02d-s%02d", w, i)
				ts := base.Add(time.Duration(w*100+i) * time.Second).Format(time.RFC3339)
				if err := Append(path, Event{
					Kind:  KindOpen,
					ID:    id,
					TS:    ts,
					PID:   3000 + w*100 + i,
					Agent: "worker",
				}); err != nil {
					errs <- err
					return
				}
				if i%2 == 0 {
					if err := Append(path, Event{
						Kind:   KindClose,
						ID:     id,
						TS:     base.Add(time.Duration(w*100+i)*time.Second + 500*time.Millisecond).Format(time.RFC3339Nano),
						Reason: "done",
					}); err != nil {
						errs <- err
						return
					}
				}
			}
		}(w)
	}

	wg.Wait()
	close(errs)
	for err := range errs {
		if err != nil {
			t.Fatalf("concurrent append failed: %v", err)
		}
	}

	if got := dirDataBytes(t, dir); got > budget {
		t.Fatalf("concurrent dir bytes=%d exceeds budget=%d", got, budget)
	}
	events, health := LoadFileReport(path)
	if health.Degraded() {
		t.Fatalf("degraded journal after concurrent auto-compaction: %+v", health)
	}
	if len(events) == 0 {
		t.Fatalf("expected non-empty journal after concurrent appends")
	}
}

func TestConcurrentAppendAndLoadFileReportNoNotFoundWindow(t *testing.T) {
	const budget int64 = 2048
	t.Setenv(EnvMaxBytes, fmt.Sprintf("%d", budget))

	dir := t.TempDir()
	path := filepath.Join(dir, "events.jsonl")
	base := time.Date(2026, 12, 6, 12, 0, 0, 0, time.UTC)

	if err := Append(path, Event{
		Kind:  KindOpen,
		ID:    "active-keep",
		TS:    base.Format(time.RFC3339),
		PID:   1001,
		Agent: "codex",
	}); err != nil {
		t.Fatalf("seed append: %v", err)
	}

	stop := make(chan struct{})
	readErrs := make(chan string, 16)
	var readerWG sync.WaitGroup
	for r := 0; r < 2; r++ {
		readerWG.Add(1)
		go func() {
			defer readerWG.Done()
			for {
				select {
				case <-stop:
					return
				default:
					_, health := LoadFileReport(path)
					if health.ReadError == "not_found" {
						select {
						case readErrs <- health.ReadError:
						default:
						}
						return
					}
				}
			}
		}()
	}

	for i := 0; i < 120; i++ {
		id := fmt.Sprintf("sess-%03d", i)
		tsOpen := base.Add(time.Duration(i*2+1) * time.Second).Format(time.RFC3339)
		tsClose := base.Add(time.Duration(i*2+2) * time.Second).Format(time.RFC3339)
		if err := Append(path, Event{Kind: KindOpen, ID: id, TS: tsOpen, PID: 2000 + i, Agent: "worker"}); err != nil {
			close(stop)
			readerWG.Wait()
			t.Fatalf("append open %d: %v", i, err)
		}
		if err := Append(path, Event{Kind: KindClose, ID: id, TS: tsClose, Reason: "done"}); err != nil {
			close(stop)
			readerWG.Wait()
			t.Fatalf("append close %d: %v", i, err)
		}
	}

	close(stop)
	readerWG.Wait()
	close(readErrs)
	for kind := range readErrs {
		t.Fatalf("LoadFileReport observed read error during compaction: %s", kind)
	}
}
