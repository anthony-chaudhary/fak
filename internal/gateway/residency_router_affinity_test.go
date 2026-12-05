package gateway

import (
	"fmt"
	"testing"
	"time"
)

func affinityLen(p *CacheAwarePolicy) int {
	p.mu.Lock()
	defer p.mu.Unlock()
	return len(p.affinities)
}

func TestPickWithAffinity_CapacityBounds(t *testing.T) {
	const max = 10000
	simTime := time.Unix(2000, 0)
	p := NewCacheAwarePolicy(nil, DefaultSkewThreshold()).
		WithClock(func() time.Time { return simTime })

	candidates := []PlannerReplica{{Name: "w0"}, {Name: "w1"}}

	for i := 0; i < max*5; i++ {
		key := fmt.Sprintf("transient-sess-%06d", i)
		if _, ok := p.PickWithAffinity(candidates, []string{"prompt"}, key, nil); !ok {
			t.Fatalf("pick %d failed", i)
		}
		if got := affinityLen(p); got > max {
			t.Fatalf("affinities map grew to %d after %d one-shot keys, want <= %d", got, i+1, max)
		}
	}

	if got := affinityLen(p); got > max {
		t.Fatalf("final affinities size = %d, want <= %d", got, max)
	}
}
