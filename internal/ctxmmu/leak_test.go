package ctxmmu_test

import (
	"context"
	"fmt"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/abi"
	"github.com/anthony-chaudhary/fak/internal/ctxmmu"
)

func poison(i int) []byte {
	return []byte(fmt.Sprintf("api_key=sk-abcdef0123456789abcdef%010d leaked", i))
}

func TestQuarantineLedgerIsBounded(t *testing.T) {
	ctx := context.Background()
	const cap = 16
	const N = 10000
	m := ctxmmu.NewWithLimit(cap)

	for i := 0; i < N; i++ {
		c := call("read_file")
		r := result(c, poison(i))
		v := m.Admit(ctx, c, r)
		if v.Kind != abi.VerdictQuarantine {
			t.Fatalf("result %d: want VerdictQuarantine, got %v", i, v.Kind)
		}
		if i%3 == 0 {
			m.Clear(r.Meta["quarantine_id"])
		}
		if hl := m.HeldLen(); hl > cap {
			t.Fatalf("after %d admits, HeldLen=%d exceeds cap %d (LEAK)", i+1, hl, cap)
		}
	}

	if hl := m.HeldLen(); hl != cap {
		t.Fatalf("final HeldLen=%d, want exactly cap %d", hl, cap)
	}
	cleared := m.Cleared()
	if len(cleared) > cap {
		t.Fatalf("cleared map len=%d exceeds cap %d (LEAK)", len(cleared), cap)
	}
	held := m.Held()
	for id := range cleared {
		if _, ok := held[id]; !ok {
			t.Fatalf("cleared id %q is not in held — cleared is not ⊆ held", id)
		}
	}
	if got, want := m.Evicted(), int64(N-cap); got != want {
		t.Fatalf("Evicted=%d, want %d (N-cap)", got, want)
	}
}

func TestEvictedQuarantineRefusesPageIn(t *testing.T) {
	ctx := context.Background()
	const cap = 8
	m := ctxmmu.NewWithLimit(cap)

	c0 := call("read_file")
	r0 := result(c0, poison(0))
	if v := m.Admit(ctx, c0, r0); v.Kind != abi.VerdictQuarantine {
		t.Fatalf("first admit: want Quarantine, got %v", v.Kind)
	}
	oldID := r0.Meta["quarantine_id"]
	m.Clear(oldID)
	if _, err := m.PageIn(ctx, oldID); err != nil {
		t.Fatalf("fresh cleared id should page in: %v", err)
	}

	var freshID string
	var freshOrig []byte
	for i := 1; i <= cap+4; i++ {
		c := call("read_file")
		body := poison(i)
		r := result(c, append([]byte(nil), body...))
		if v := m.Admit(ctx, c, r); v.Kind != abi.VerdictQuarantine {
			t.Fatalf("admit %d: want Quarantine, got %v", i, v.Kind)
		}
		freshID = r.Meta["quarantine_id"]
		freshOrig = body
	}

	if _, err := m.PageIn(ctx, oldID); err == nil {
		t.Fatalf("evicted id %q must refuse PageIn, but it returned bytes", oldID)
	}
	m.Clear(oldID)
	if _, err := m.PageIn(ctx, oldID); err == nil {
		t.Fatalf("re-cleared evicted id %q must still refuse PageIn", oldID)
	}

	m.Clear(freshID)
	got, err := m.PageIn(ctx, freshID)
	if err != nil {
		t.Fatalf("fresh in-cap id should page in after clear: %v", err)
	}
	if string(got) != string(freshOrig) {
		t.Fatalf("fresh page-in bytes mismatch:\n want %q\n got  %q", freshOrig, got)
	}
}
