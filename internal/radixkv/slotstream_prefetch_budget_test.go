package radixkv

import "testing"

func TestSlotstreamPrefetchIOBudget(t *testing.T) {
	b := NewPrefetchIOBudget(4, 1) // speculative cap = 3, demand cap = 4

	t1, ok := b.Admit("k1", IOSpeculative)
	if !ok || t1.TouchesLRU {
		t.Fatalf("speculative admit k1=%+v ok=%v, want TouchesLRU=false", t1, ok)
	}
	if _, ok := b.Admit("k2", IOSpeculative); !ok {
		t.Fatal("expected k2 speculative admit")
	}
	if _, ok := b.Admit("k3", IOSpeculative); !ok {
		t.Fatal("expected k3 speculative admit")
	}
	// 4th speculative must be rejected because 1 slot is reserved for demand.
	if _, ok := b.Admit("k4", IOSpeculative); ok {
		t.Fatal("expected k4 speculative to be rejected by demand reserve")
	}

	// Demand request for k4 uses the reserved slot.
	t4, ok := b.Admit("k4", IODemand)
	if !ok || !t4.TouchesLRU || t4.Class != IODemand {
		t.Fatalf("demand admit k4=%+v ok=%v", t4, ok)
	}

	// Demand arrival for in-flight speculative k1 promotes it in place.
	promoted, ok := b.Admit("k1", IODemand)
	if !ok || promoted.Class != IODemand || !promoted.TouchesLRU {
		t.Fatalf("promoted k1=%+v ok=%v, want IODemand TouchesLRU=true", promoted, ok)
	}
	b.Complete("k1")
	b.Complete("k2")
	b.Complete("k3")
	b.Complete("k4")
}
