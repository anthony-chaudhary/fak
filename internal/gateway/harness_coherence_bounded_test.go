package gateway

import (
	"fmt"
	"testing"
	"time"
)

func TestHarnessCoherenceCoordsBounded(t *testing.T) {
	m := newHarnessCoherenceMetrics(0)
	t0 := time.Unix(1_700_000_000, 0)

	obs := func(trace string, now time.Time) {
		m.observe(trace, now, "", false, "", false, false, 0, 0, 0)
	}

	obs("warm", t0)

	const flood = maxCoherenceSessions*2 + 137
	for i := 0; i < flood; i++ {
		now := t0.Add(time.Duration(i+1) * time.Millisecond)
		obs(fmt.Sprintf("cold-%d", i), now)
		if i%100 == 0 {
			obs("warm", now)
		}
	}
	obs("warm", t0.Add(time.Duration(flood+1)*time.Millisecond))

	if got := len(m.coords); got > maxCoherenceSessions {
		t.Fatalf("coords len = %d, want <= cap %d — map is not bounded", got, maxCoherenceSessions)
	}

	if _, ok := m.coords["warm"]; !ok {
		t.Fatalf("warm trace was evicted — eviction must drop the COLDEST trace, never a live one")
	}

	if _, ok := m.coords["cold-0"]; ok {
		t.Fatalf("cold-0 (oldest trace) survived %d newer sessions — coldest-first eviction did not fire", flood)
	}

	wantObserved := uint64(flood) + 1 + uint64((flood+99)/100) + 1
	if m.observedTurns != wantObserved {
		t.Fatalf("observedTurns = %d, want %d — eviction must not drop aggregate counters", m.observedTurns, wantObserved)
	}
}
