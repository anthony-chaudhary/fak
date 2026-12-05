package model

import "testing"

func TestCreditLedgerReserveRefusedPastGrant(t *testing.T) {
	l := NewCreditLedger()
	key := CreditKey{Receiver: "decode0", Sender: "prefill0", QoS: "gold"}

	if !l.Grant(key, 1, 1, 10) {
		t.Fatalf("first grant should advance the ceiling")
	}
	if got := l.Available(key); got != 10 {
		t.Fatalf("Available after grant=10: got %d", got)
	}
	if l.TryReserve(key, 11) {
		t.Fatalf("reserve of 11 past a grant of 10 must be refused")
	}
	if got := l.Available(key); got != 10 {
		t.Fatalf("refused reserve must not change Available: got %d", got)
	}
	if !l.TryReserve(key, 6) {
		t.Fatalf("reserve of 6 within a grant of 10 must succeed")
	}
	if got := l.Available(key); got != 4 {
		t.Fatalf("Available after reserving 6 of 10: got %d", got)
	}
	if l.TryReserve(key, 5) {
		t.Fatalf("reserve of 5 with 4 available must be refused")
	}
	if !l.TryReserve(key, 4) {
		t.Fatalf("reserve of the exact remaining 4 must succeed")
	}
	if got := l.Available(key); got != 0 {
		t.Fatalf("Available after exhausting the grant: got %d", got)
	}
}

func TestCreditGrantMonotonicAndDeduped(t *testing.T) {
	l := NewCreditLedger()
	key := CreditKey{Receiver: "decode1", Sender: "prefill1", QoS: "silver"}

	if !l.Grant(key, 2, 5, 100) {
		t.Fatalf("initial grant should apply")
	}
	if l.Grant(key, 2, 5, 999) {
		t.Fatalf("replayed (epoch,seq) must be ignored")
	}
	if got := l.Available(key); got != 100 {
		t.Fatalf("replayed grant must not change the ceiling: got %d", got)
	}
	if l.Grant(key, 1, 9999, 500) {
		t.Fatalf("older epoch grant must be ignored")
	}
	if got := l.Available(key); got != 100 {
		t.Fatalf("older-epoch grant must not change the ceiling: got %d", got)
	}
	if l.Grant(key, 3, 1, 40) {
		t.Fatalf("newer grant with a lower cumulative must not advance the ceiling")
	}
	if got := l.Available(key); got != 100 {
		t.Fatalf("monotonic ceiling must not drop to a lower cumulative: got %d", got)
	}
	if !l.Grant(key, 3, 2, 150) {
		t.Fatalf("newer grant with a higher cumulative must advance the ceiling")
	}
	if got := l.Available(key); got != 150 {
		t.Fatalf("ceiling should advance to 150: got %d", got)
	}
	if !l.Grant(key, 3, 3, 175) {
		t.Fatalf("same-epoch newer seq with higher cumulative must advance")
	}
	if got := l.Available(key); got != 175 {
		t.Fatalf("ceiling should advance to 175 via seq: got %d", got)
	}
}

func TestCreditReserveRollbackRestoresExactly(t *testing.T) {
	l := NewCreditLedger()
	key := CreditKey{Receiver: "decode2", Sender: "prefill2", QoS: "bronze"}

	l.Grant(key, 1, 1, 20)
	before := l.Available(key)
	if before != 20 {
		t.Fatalf("Available before reserve=20: got %d", before)
	}
	if !l.TryReserve(key, 12) {
		t.Fatalf("reserve of 12 within 20 must succeed")
	}
	if got := l.Available(key); got != 8 {
		t.Fatalf("Available after reserving 12: got %d", got)
	}
	l.Rollback(key, 12)
	if got := l.Available(key); got != before {
		t.Fatalf("rollback must restore Available exactly to %d: got %d", before, got)
	}
	l.Rollback(key, 1000)
	if got := l.Available(key); got != before {
		t.Fatalf("clamped rollback must not exceed the ceiling: got %d", got)
	}
}

func TestCreditConsumeSpendsPermanently(t *testing.T) {
	l := NewCreditLedger()
	key := CreditKey{Receiver: "decode3", Sender: "prefill3", QoS: "gold"}

	l.Grant(key, 1, 1, 30)
	if !l.TryReserve(key, 25) {
		t.Fatalf("reserve of 25 within 30 must succeed")
	}
	if spent := l.Consume(key, 40); spent != 25 {
		t.Fatalf("consume clamped to the reserved 25: got %d", spent)
	}
	snap := l.Snapshot(key)
	if snap.Consumed != 25 {
		t.Fatalf("Consumed should be 25: got %d", snap.Consumed)
	}
	if snap.Reserved != 0 {
		t.Fatalf("Reserved should return to 0 after consume: got %d", snap.Reserved)
	}
	if snap.Available != 5 {
		t.Fatalf("Available after consuming 25 of 30: got %d", snap.Available)
	}
	if !l.Grant(key, 2, 1, 60) {
		t.Fatalf("raising the ceiling to 60 must advance")
	}
	if got := l.Available(key); got != 35 {
		t.Fatalf("Available = 60 granted - 25 consumed: got %d", got)
	}
}

func TestCreditBackpressureTuplesIsolated(t *testing.T) {
	l := NewCreditLedger()
	gold := CreditKey{Receiver: "r", Sender: "s", QoS: "gold"}
	bulk := CreditKey{Receiver: "r", Sender: "s", QoS: "bulk"}

	l.Grant(gold, 1, 1, 10)
	l.Grant(bulk, 1, 1, 3)

	if !l.TryReserve(bulk, 3) {
		t.Fatalf("reserve of the full bulk grant must succeed")
	}
	if l.TryReserve(bulk, 1) {
		t.Fatalf("bulk class is exhausted; further reserve must be refused")
	}
	if got := l.Available(gold); got != 10 {
		t.Fatalf("gold class must be unaffected by bulk backpressure: got %d", got)
	}
	if !l.TryReserve(gold, 10) {
		t.Fatalf("gold class still has its full grant available")
	}
}
