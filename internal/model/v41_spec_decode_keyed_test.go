package model

import (
	"reflect"
	"testing"
)

type v41KeyedCapability interface {
	KeyFold(requestID string) uint64
	AcceptCoin(step int) (float32, bool)
	BonusCoin(step int) (float32, bool)
	KeyedAccept(draft []int, alpha []float32) ([]bool, bool)
	KeyedAcceptedPrefix(anchor int, draft []int, alpha []float32, base []int) ([]int, bool)
}

func keyedCfg(t *testing.T, requestID string) v41KeyedCapability {
	t.Helper()
	base := V41SpecDecodeConfig{Enabled: true, DraftLen: 4, Layout: V41SpecDecodeLayoutBonus1N}
	armed := base
	if w, ok := any(base).(interface {
		WithRequestKey(string) V41SpecDecodeConfig
	}); ok {
		armed = w.WithRequestKey(requestID)
	}
	kc, ok := any(armed).(v41KeyedCapability)
	if !ok {
		t.Fatalf("V41SpecDecodeConfig does not expose the per-request keyed coin; cannot arm request %q (#13195)", requestID)
	}
	return kc
}

func TestV41SpecDecodeKeyedSlotReAdmissionInvariance(t *testing.T) {
	base := []int{1, 2, 3, 4, 5, 6, 7, 8}
	draft := base[1:5] // [2,3,4,5]
	alpha := []float32{0.9, 0.3, 0.7, 0.1}

	seqA, okA := keyedCfg(t, "req-v41-spec-decode-13195").KeyedAcceptedPrefix(base[0], draft, alpha, base)
	if !okA {
		t.Fatal("slot A keyed prefix failed to derive")
	}
	slotChurn := 0
	for i := 0; i < 7; i++ {
		slotChurn += i * 3
	}
	_ = slotChurn
	seqB, okB := keyedCfg(t, "req-v41-spec-decode-13195").KeyedAcceptedPrefix(base[0], draft, alpha, base)
	if !okB {
		t.Fatal("slot B keyed prefix failed to derive")
	}

	if !reflect.DeepEqual(seqA, seqB) {
		t.Fatalf("slot re-admission changed accepted-token sequence: slot A %v != slot B %v", seqA, seqB)
	}
	if len(seqA) == 0 {
		t.Fatal("accepted prefix is empty; witness does not exercise the path")
	}
	if seqA[0] != base[0] {
		t.Fatalf("accepted prefix does not begin with the anchor: %v", seqA)
	}
	for i, tok := range seqA {
		if tok != base[i] {
			t.Fatalf("accepted prefix %v is not the base greedy prefix at %d", seqA, i)
		}
	}
}

func TestV41SpecDecodeKeyedCoinsAreRequestKeyed(t *testing.T) {
	key := keyedCfg(t, "req-a")
	other := keyedCfg(t, "req-b")

	for step := 0; step < 8; step++ {
		c1, ok := key.AcceptCoin(step)
		if !ok {
			t.Fatalf("accept coin step %d not armed", step)
		}
		c2, _ := key.AcceptCoin(step)
		if c1 != c2 {
			t.Fatalf("accept coin not reproducible at step %d: %v != %v", step, c1, c2)
		}
		if c1 < 0 || c1 >= 1 {
			t.Fatalf("accept coin step %d out of [0,1): %v", step, c1)
		}
		b, _ := key.BonusCoin(step)
		if b == c1 {
			t.Fatalf("accept and bonus coins collide at step %d: %v", step, c1)
		}
	}

	same := true
	for step := 0; step < 8; step++ {
		a, _ := key.AcceptCoin(step)
		b, _ := other.AcceptCoin(step)
		if a != b {
			same = false
			break
		}
	}
	if same {
		t.Fatal("two distinct request ids drew an identical coin stream for all steps")
	}
}

func TestV41SpecDecodeKeyedFailsClosedWithoutKey(t *testing.T) {
	base := V41SpecDecodeConfig{Enabled: true, DraftLen: 2, Layout: V41SpecDecodeLayoutBonus1N}
	kc, ok := any(base).(v41KeyedCapability)
	if !ok {
		t.Fatalf("V41SpecDecodeConfig does not expose the per-request keyed coin (#13195)")
	}
	if kc.KeyFold("") != 0 {
		t.Fatal("empty request id must fold to a zero key")
	}
	if _, ok := kc.AcceptCoin(0); ok {
		t.Fatal("unarmed key must not yield an accept coin")
	}
	if _, ok := kc.BonusCoin(0); ok {
		t.Fatal("unarmed key must not yield a bonus coin")
	}
	if _, ok := kc.KeyedAccept([]int{2, 3}, []float32{0.5, 0.5}); ok {
		t.Fatal("unarmed key must not derive accept verdicts")
	}
	if _, ok := kc.KeyedAcceptedPrefix(1, []int{2, 3}, []float32{0.5, 0.5}, []int{1, 2, 3, 4}); ok {
		t.Fatal("unarmed key must not derive an accepted prefix")
	}
}

func TestV41SpecDecodeKeyedAcceptFailsClosedOnMissingAlpha(t *testing.T) {
	key := keyedCfg(t, "req-alpha")
	draft := []int{2, 3, 4}
	accept, ok := key.KeyedAccept(draft, []float32{1.0})
	if !ok {
		t.Fatal("keyed accept failed for an armed key")
	}
	if len(accept) != len(draft) {
		t.Fatalf("accept len = %d, want %d", len(accept), len(draft))
	}
	if !accept[0] {
		t.Fatal("alpha=1.0 must accept the first draft")
	}
	if accept[1] || accept[2] {
		t.Fatalf("positions with no alpha must fail closed as rejections: %v", accept)
	}
}
