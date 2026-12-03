package adjudicator

import (
	"testing"

	"github.com/anthony-chaudhary/fak/internal/abi"
)

func TestExactMemoPureOnlyAndBounds(t *testing.T) {
	memo := NewExactMemo(2, 100)

	k1 := ExactMemoKey("arg_pred", "digest-1", []byte(`{"path":"a.go"}`))
	k2 := ExactMemoKey("arg_pred", "digest-2", []byte(`{"path":"a.go"}`))
	if k1 == k2 {
		t.Fatal("expected domain/policy-separated keys to differ")
	}

	// Impure check must never be cached.
	if memo.Put(k1, MemoImpure, abi.Verdict{Kind: abi.VerdictAllow}, 40) {
		t.Fatal("expected MemoImpure to be rejected")
	}
	if _, ok := memo.Get(k1); ok {
		t.Fatal("expected MemoImpure entry not to be stored")
	}

	// Oversized single entry (> maxBytes) must be rejected.
	if memo.Put(k1, MemoPure, abi.Verdict{Kind: abi.VerdictAllow}, 150) {
		t.Fatal("expected oversized entry to be rejected")
	}

	// Store two pure entries within bounds (40 + 40 = 80 <= 100, count 2 <= 2).
	if !memo.Put(k1, MemoPure, abi.Verdict{Kind: abi.VerdictAllow}, 40) {
		t.Fatal("expected k1 Put to succeed")
	}
	if !memo.Put(k2, MemoPure, abi.Verdict{Kind: abi.VerdictDeny, Reason: abi.ReasonPolicyBlock}, 40) {
		t.Fatal("expected k2 Put to succeed")
	}
	if n, b := memo.Stats(); n != 2 || b != 80 {
		t.Fatalf("unexpected stats: entries=%d bytes=%d", n, b)
	}

	// Third entry (40 bytes) triggers count+byte eviction of k1.
	k3 := ExactMemoKey("arg_pred", "digest-3", []byte(`{"path":"c.go"}`))
	if !memo.Put(k3, MemoPure, abi.Verdict{Kind: abi.VerdictAllow}, 40) {
		t.Fatal("expected k3 Put to succeed")
	}
	if _, ok := memo.Get(k1); ok {
		t.Fatal("expected oldest entry k1 to be evicted")
	}
	if v, ok := memo.Get(k2); !ok || v.Reason != abi.ReasonPolicyBlock {
		t.Fatalf("expected k2 to remain cached, got ok=%v v=%+v", ok, v)
	}
	if n, b := memo.Stats(); n != 2 || b != 80 {
		t.Fatalf("unexpected stats after eviction: entries=%d bytes=%d", n, b)
	}
}
