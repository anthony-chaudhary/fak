package radixkv

import (
	"testing"
	"time"
)

func TestSlotstreamElasticGovernor(t *testing.T) {
	t0 := time.Unix(1000, 0)
	cfg := DefaultElasticGovernorConfig(4<<30, 32<<30)
	g := NewElasticGovernor(cfg, 24<<30, t0)

	// Warning sheds max(2 GiB, 15% of 24 GiB = 3.6 GiB) -> 20.4 GiB.
	got := g.OnPressure(PressureWarning, t0.Add(5*time.Second))
	wantWarn := uint64(24<<30) - (uint64(24<<30)*15)/100
	if got != wantWarn {
		t.Fatalf("warning target=%d, want %d", got, wantWarn)
	}

	// Critical sheds max(4 GiB, 50%) -> ~10.2 GiB.
	got = g.OnPressure(PressureCritical, t0.Add(10*time.Second))
	wantCrit := wantWarn - (wantWarn*50)/100
	if got != wantCrit {
		t.Fatalf("critical target=%d, want %d", got, wantCrit)
	}

	// Grow is blocked during cooldowns.
	before := g.Target()
	if after := g.PollAvailability(28<<30, 4<<30, 2<<30, t0.Add(30*time.Second)); after != before {
		t.Fatalf("grew during cooldown: got %d, want %d", after, before)
	}

	// After cooldowns, transient check blocks grow if candidate+transient > credited.
	tCalm := t0.Add(80 * time.Second)
	if after := g.PollAvailability(28<<30, 4<<30, 4<<30, tCalm); after != before {
		t.Fatalf("grew despite transient overflow: got %d, want %d", after, before)
	}

	// When transient fits and deadband is met, grow succeeds crediting own holdings.
	if after := g.PollAvailability(28<<30, 4<<30, 0, tCalm); after != 32<<30 {
		t.Fatalf("calm grow=%d, want %d", after, uint64(32<<30))
	}
}
