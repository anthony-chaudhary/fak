package adjudicator

import (
	"context"
	"fmt"
	"testing"
	"time"

	"github.com/anthony-chaudhary/fak/internal/abi"
	"github.com/anthony-chaudhary/fak/internal/leakcheck"
)

type adjudicatorFakeTB struct {
	failed bool
	msgs   []string
}

func (f *adjudicatorFakeTB) Helper() {}
func (f *adjudicatorFakeTB) Errorf(format string, args ...any) {
	f.failed = true
	f.msgs = append(f.msgs, fmt.Sprintf(format, args...))
}
func (f *adjudicatorFakeTB) Fatalf(format string, args ...any) {
	f.failed = true
	f.msgs = append(f.msgs, fmt.Sprintf(format, args...))
}

// fak-test:runtime fast est=10ms lane=default
func TestLeakCheck_WriteReceiptsBoundedSize(t *testing.T) {
	a := New(Policy{})
	a.receiptRoot = t.TempDir()
	ctx := context.Background()

	countAuthoredReceipts := func() int {
		count := 0
		a.authored.Range(func(k, v any) bool {
			if _, ok := k.(writeReceiptKey); ok {
				if _, ok := v.(writeReceipt); ok {
					count++
				}
			}
			return true
		})
		return count
	}

	const steps = writeReceiptLimit + 128
	leakcheck.BoundedSize(t, steps, writeReceiptLimit, func(i int) {
		target := fmt.Sprintf("%s/file_%04d.go", a.receiptRoot, i)
		call := &abi.ToolCall{
			Tool:    "Write",
			TraceID: "trace-bounded-receipts",
			SeqNo:   uint64(i + 1),
			Args:    abi.Ref{Kind: abi.RefInline, Inline: []byte(fmt.Sprintf(`{"path":%q,"content":"package p"}`, target))},
		}
		res := &abi.Result{Status: abi.StatusOK, Outcome: abi.OutcomeCommitted}
		a.ObserveResult(ctx, call, res)
	}, countAuthoredReceipts)

	if got := countAuthoredReceipts(); got != writeReceiptLimit {
		t.Fatalf("final write receipt count = %d, want %d", got, writeReceiptLimit)
	}

	// Positive control: an unbounded receipt map without trimWriteReceipts fires BoundedSize.
	unbounded := make(map[writeReceiptKey]writeReceipt)
	f := &adjudicatorFakeTB{}
	leakcheck.BoundedSize(f, steps, writeReceiptLimit, func(i int) {
		key := writeReceiptKey{trace: "trace-unbounded", path: fmt.Sprintf("file_%04d.go", i)}
		unbounded[key] = writeReceipt{operation: uint64(i + 1), order: uint64(i + 1)}
	}, func() int { return len(unbounded) })
	if !f.failed {
		t.Fatal("positive control: BoundedSize must fail on unbounded write receipt growth")
	}
}

// fak-test:runtime fast est=10ms lane=default
func TestLeakCheck_CircuitBreakerSessionsBoundedSize(t *testing.T) {
	p := Policy{
		Allow: map[string]bool{"calculate": true},
		Deny:  map[string]abi.ReasonCode{"Bash": abi.ReasonPolicyBlock},
	}
	a := New(p)
	ctx := context.Background()
	cb := a.getCircuitBreaker()

	cbLen := func() int {
		cb.mu.Lock()
		defer cb.mu.Unlock()
		return len(cb.sessions)
	}

	const activeCap = 16
	const steps = 400
	leakcheck.BoundedSize(t, steps, activeCap, func(i int) {
		sessID := fmt.Sprintf("sess-%04d", i)
		if i >= activeCap {
			oldID := fmt.Sprintf("sess-%04d", i-activeCap)
			// Permitted call or explicit reset retires the old session's refusal tracking.
			a.Adjudicate(ctx, &abi.ToolCall{
				Tool:    "calculate",
				TraceID: oldID,
				Args:    abi.Ref{Kind: abi.RefInline, Inline: []byte(`{"expr":"1+1"}`)},
			})
		}
		a.Adjudicate(ctx, &abi.ToolCall{
			Tool:    "Bash",
			TraceID: sessID,
			Args:    abi.Ref{Kind: abi.RefInline, Inline: []byte(`{"command":"rm -rf /"}`)},
		})
	}, cbLen)

	// Positive control: never resetting or permitting sessions causes len(cb.sessions) to exceed activeCap.
	aLeak := New(p)
	cbLeak := aLeak.getCircuitBreaker()
	f := &adjudicatorFakeTB{}
	leakcheck.BoundedSize(f, activeCap*2, activeCap, func(i int) {
		sessID := fmt.Sprintf("leak-sess-%04d", i)
		aLeak.Adjudicate(ctx, &abi.ToolCall{
			Tool:    "Bash",
			TraceID: sessID,
			Args:    abi.Ref{Kind: abi.RefInline, Inline: []byte(`{"command":"rm -rf /"}`)},
		})
	}, func() int {
		cbLeak.mu.Lock()
		defer cbLeak.mu.Unlock()
		return len(cbLeak.sessions)
	})
	if !f.failed {
		t.Fatal("positive control: BoundedSize must fail when sessions accumulate without reset/recovery")
	}
}

// fak-test:runtime fast est=25ms lane=default
func TestLeakCheck_AdjudicateStableAndAllocScaling(t *testing.T) {
	ctx := context.Background()

	// 1. Goroutine stability across AdjudicateWithFSM + SetPolicy + ResetRun cycles.
	a := New(Policy{
		Allow: map[string]bool{"read_doc": true},
		Deny:  map[string]abi.ReasonCode{"Bash": abi.ReasonPolicyBlock},
	})
	leakcheck.Stable(t, leakcheck.StableOpts{
		Iters:  32,
		Warmup: 2,
		Slack:  4,
		Settle: 500 * time.Millisecond,
	}, func(i int) {
		call := &abi.ToolCall{
			Tool:    "read_doc",
			TraceID: fmt.Sprintf("trace-%d", i%4),
			Args:    abi.Ref{Kind: abi.RefInline, Inline: []byte(`{"file_path":"README.md"}`)},
		}
		v, fsm := a.AdjudicateWithFSM(ctx, call)
		if v.Kind != abi.VerdictAllow || !fsm.IsTerminal() {
			t.Fatalf("iter %d: unexpected verdict=%v terminal=%v", i, v.Kind, fsm.IsTerminal())
		}
		if i%8 == 0 {
			a.ResetRun()
		}
	})

	// Positive control for Stable: a per-call leaked goroutine fires Stable.
	release := make(chan struct{})
	defer close(release)
	fStable := &adjudicatorFakeTB{}
	leakcheck.Stable(fStable, leakcheck.StableOpts{
		Iters:  12,
		Warmup: 1,
		Slack:  2,
		Settle: 100 * time.Millisecond,
	}, func(i int) {
		go func() { <-release }()
	})
	if !fStable.failed {
		t.Fatal("positive control: Stable must fail when each adjudication leaks a goroutine")
	}

	// 2. AllocScaling: per-call Adjudicate allocation does not scale with policy Deny/Allow table size.
	setup := func(size int) func() {
		allow := make(map[string]bool, size+1)
		deny := make(map[string]abi.ReasonCode, size)
		preds := make([]ArgPredicate, 0, size)
		allow["read_target"] = true
		for i := 0; i < size; i++ {
			tName := fmt.Sprintf("other_tool_%05d", i)
			deny[tName] = abi.ReasonPolicyBlock
			preds = append(preds, ArgPredicate{
				Tool:   tName,
				Arg:    "path",
				Kind:   ArgAllowGlob,
				Glob:   "docs/**",
				Reason: abi.ReasonPolicyBlock,
			})
		}
		adj := New(Policy{
			Allow:         allow,
			Deny:          deny,
			ArgPredicates: preds,
		})
		call := &abi.ToolCall{
			Tool: "read_target",
			Args: abi.Ref{Kind: abi.RefInline, Inline: []byte(`{"path":"docs/overview.md"}`)},
		}
		return func() {
			v := adj.Adjudicate(ctx, call)
			if v.Kind != abi.VerdictAllow {
				t.Fatalf("expected Allow, got %v", v.Kind)
			}
		}
	}
	ratio := leakcheck.AllocScaling(t, leakcheck.ScalingOpts{
		Small:    16,
		Large:    2048,
		Iters:    64,
		Warmup:   32,
		MaxRatio: 2.0,
	}, setup)
	if ratio > 2.0 {
		t.Fatalf("Adjudicate per-op allocation scaled with policy size: ratio=%.2f", ratio)
	}

	// Positive control for AllocScaling: an O(policy-size) per-call copy fires AllocScaling.
	fScale := &adjudicatorFakeTB{}
	leakcheck.AllocScaling(fScale, leakcheck.ScalingOpts{
		Small:    16,
		Large:    4096,
		Iters:    32,
		Warmup:   16,
		MaxRatio: 2.0,
	}, func(size int) func() {
		return func() {
			buf := make([]byte, size*16)
			buf[0] = 1
			_ = buf
		}
	})
	if !fScale.failed {
		t.Fatal("positive control: AllocScaling must fail on O(size) per-call allocation")
	}
}
