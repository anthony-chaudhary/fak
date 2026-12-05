package gateway

import (
	"encoding/json"
	"math"
	"testing"
)

func TestKVAwareFleetRoutingHitRate(t *testing.T) {
	res := MeasureKVAwareFleetRouting(DefaultKVFleetWorkload)

	const (
		wantStream   = 464
		wantBlindHit = 0.8512931034482759 // cache-blind round-robin (what ReplicaDispatch does today)
		wantAwareHit = 0.9396551724137931 // KV-aware locality routing
		wantLift     = 1.1037974683544303 // aware / blind
		eps          = 1e-9
	)

	if got := res.CacheBlind.Requests; got != wantStream {
		t.Fatalf("cache-blind requests = %d, want %d", got, wantStream)
	}
	if got := res.KVAware.Requests; got != wantStream {
		t.Fatalf("kv-aware requests = %d, want %d", got, wantStream)
	}
	if math.Abs(res.CacheBlind.HitRate-wantBlindHit) > eps {
		t.Errorf("cache-blind hit-rate = %.16f, want %.16f", res.CacheBlind.HitRate, wantBlindHit)
	}
	if math.Abs(res.KVAware.HitRate-wantAwareHit) > eps {
		t.Errorf("kv-aware hit-rate = %.16f, want %.16f", res.KVAware.HitRate, wantAwareHit)
	}
	if math.Abs(res.HitRateLift-wantLift) > eps {
		t.Errorf("hit-rate lift = %.16f, want %.16f", res.HitRateLift, wantLift)
	}

	if res.KVAware.HitRate <= res.CacheBlind.HitRate {
		t.Errorf("kv-aware hit-rate %.4f must exceed cache-blind %.4f",
			res.KVAware.HitRate, res.CacheBlind.HitRate)
	}
	if res.KVAware.HitRate < res.Competitor.CrossReplicaHit {
		t.Errorf("kv-aware hit-rate %.4f below competitor cross-replica hit %.4f",
			res.KVAware.HitRate, res.Competitor.CrossReplicaHit)
	}

	b, _ := json.MarshalIndent(res, "", "  ")
	t.Logf("\n%s", b)
}
