package model

import (
	"runtime"
	"testing"
	"weak"
)

// fak-test:runtime fast est=100ms lane=default
func TestV41ExpertFaultLedgerDoesNotRetainModel(t *testing.T) {
	m := &Model{}
	m.v41SetExpertFaultPhase(V41PhasePrefill)
	key := weak.Make(m)
	if v41ExpertFaultLedgerOf(m, false) == nil {
		t.Fatal("setting a phase did not install the model's ledger")
	}
	m = nil
	for i := 0; i < 50; i++ {
		runtime.GC()
		if _, ok := v41ExpertFaultLedgers.Load(key); !ok && key.Value() == nil {
			return
		}
		runtime.Gosched()
	}
	_, held := v41ExpertFaultLedgers.Load(key)
	t.Fatalf("released model still reachable=%v, ledger entry held=%v", key.Value() != nil, held)
}
