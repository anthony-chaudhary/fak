package leasequeue

import (
	"os"
	"path/filepath"
	"testing"
	"time"
)

// fak-test:runtime fast est=50ms
func TestStorePruneLapsedRemovesExpiredTicketsAndStaleTemps(t *testing.T) {
	s := testStore(t)
	t0 := time.Unix(1_000_000, 0)

	expired, err := s.Mint(Ticket{Actor: "session:old", Lane: "gateway", TTLSeconds: 60}, t0)
	if err != nil {
		t.Fatalf("mint expired: %v", err)
	}
	withinGrace, err := s.Mint(Ticket{Actor: "session:grace", Lane: "gateway", TTLSeconds: 7000}, t0)
	if err != nil {
		t.Fatalf("mint withinGrace: %v", err)
	}
	active, err := s.Mint(Ticket{Actor: "session:live", Lane: "model", TTLSeconds: 14400}, t0)
	if err != nil {
		t.Fatalf("mint active: %v", err)
	}

	now := t0.Add(2 * time.Hour)
	staleTmp := filepath.Join(s.Dir(), "dead.json.tmp123")
	freshTmp := filepath.Join(s.Dir(), "live.json.tmp456")
	for _, tc := range []struct {
		path string
		age  time.Duration
	}{
		{staleTmp, 2 * time.Hour},
		{freshTmp, 10 * time.Minute},
	} {
		if err := os.WriteFile(tc.path, []byte("{}"), 0o600); err != nil {
			t.Fatalf("write %s: %v", tc.path, err)
		}
		mt := now.Add(-tc.age)
		if err := os.Chtimes(tc.path, mt, mt); err != nil {
			t.Fatalf("chtimes %s: %v", tc.path, err)
		}
	}

	live, err := s.Live(now)
	if err != nil {
		t.Fatalf("Live: %v", err)
	}
	if len(live) != 1 || live[0].ID != active.ID {
		t.Fatalf("live = %+v, want only %s", live, active.ID)
	}

	if _, err := os.Stat(filepath.Join(s.Dir(), expired.ID+".json")); !os.IsNotExist(err) {
		t.Fatalf("expected expired ticket file removed")
	}
	if _, err := os.Stat(filepath.Join(s.Dir(), withinGrace.ID+".json")); err != nil {
		t.Fatalf("expected within-grace ticket file preserved: %v", err)
	}
	if _, err := os.Stat(filepath.Join(s.Dir(), active.ID+".json")); err != nil {
		t.Fatalf("expected active ticket file preserved: %v", err)
	}
	if _, err := os.Stat(staleTmp); !os.IsNotExist(err) {
		t.Fatalf("expected stale tmp removed")
	}
	if _, err := os.Stat(freshTmp); err != nil {
		t.Fatalf("expected fresh tmp preserved: %v", err)
	}
}
