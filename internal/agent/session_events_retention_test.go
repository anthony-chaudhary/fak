package agent

import (
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/anthony-chaudhary/fak/pkg/boundedlog"
)

// fak-test:runtime fast est=100ms lane=default
func TestSessionEventLogRotatesWhenOverCap(t *testing.T) {
	if sessionEventLogMaxBytes != 16<<20 {
		t.Fatalf("sessionEventLogMaxBytes = %d, want %d", sessionEventLogMaxBytes, 16<<20)
	}

	origCap := sessionEventLogMaxBytes
	sessionEventLogMaxBytes = 512
	t.Cleanup(func() { sessionEventLogMaxBytes = origCap })

	logPath := filepath.Join(t.TempDir(), "events.jsonl")
	log, err := NewSessionEventLog(logPath)
	if err != nil {
		t.Fatalf("NewSessionEventLog: %v", err)
	}

	payload := strings.Repeat("a", 128)
	for i := 1; i <= 16; i++ {
		ev, err := log.RecordObservation(i, fmt.Sprintf("call-%d", i), "read_file", payload, false)
		if err != nil {
			t.Fatalf("RecordObservation %d: %v", i, err)
		}
		if ev.ID != int64(i) {
			t.Fatalf("ev.ID = %d, want %d", ev.ID, i)
		}
	}

	if _, err := os.Stat(boundedlog.RotatedPath(logPath)); err != nil {
		t.Fatalf("expected rotated events.jsonl.1: %v", err)
	}
	activeInfo, err := os.Stat(logPath)
	if err != nil {
		t.Fatalf("stat active events.jsonl: %v", err)
	}
	if activeInfo.Size() > 1024 {
		t.Fatalf("active events.jsonl size %d exceeds bounded rotation ceiling", activeInfo.Size())
	}

	replayed, err := ReplaySessionEvents(logPath, 0)
	if err != nil {
		t.Fatalf("ReplaySessionEvents after rotation: %v", err)
	}
	if replayed.LastID != 16 {
		t.Fatalf("replayed.LastID = %d, want 16", replayed.LastID)
	}
}
