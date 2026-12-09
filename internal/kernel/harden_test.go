package kernel

import (
	"context"
	"errors"
	"fmt"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/anthony-chaudhary/fak/internal/abi"
)

type panicAdj struct{ msg string }

func (p panicAdj) Adjudicate(context.Context, *abi.ToolCall) abi.Verdict { panic(p.msg) }
func (panicAdj) Caps() []abi.Capability                                  { return nil }

type panicAdmitter struct{ msg string }

func (p panicAdmitter) Admit(context.Context, *abi.ToolCall, *abi.Result) abi.Verdict {
	panic(p.msg)
}
func (panicAdmitter) Caps() []abi.Capability { return nil }

type panicFastPath struct{ msg string }

func (p panicFastPath) Lookup(context.Context, *abi.ToolCall) (*abi.Result, bool) { panic(p.msg) }
func (panicFastPath) Caps() []abi.Capability                                      { return nil }

type customResolver struct{ tag string }

func (r customResolver) Resolve(context.Context, abi.Ref) ([]byte, error) {
	return []byte(r.tag), nil
}
func (r customResolver) Put(_ context.Context, b []byte) (abi.Ref, error) {
	return abi.Ref{Kind: abi.RefInline, Inline: append([]byte(nil), b...), Len: int64(len(b))}, nil
}

type failingSeqEngine struct {
	curConcurrent atomic.Int64
	maxConcurrent atomic.Int64
	hold          time.Duration
}

var errTestEngineFail = errors.New("test engine fail")

func (e *failingSeqEngine) Complete(_ context.Context, c *abi.ToolCall) (*abi.Result, error) {
	cur := e.curConcurrent.Add(1)
	for {
		prev := e.maxConcurrent.Load()
		if cur <= prev || e.maxConcurrent.CompareAndSwap(prev, cur) {
			break
		}
	}
	if e.hold > 0 {
		time.Sleep(e.hold)
	}
	e.curConcurrent.Add(-1)
	if strings.HasPrefix(c.Tool, "fail_") {
		return nil, fmt.Errorf("%w: %s", errTestEngineFail, c.Tool)
	}
	return &abi.Result{Call: c, Status: abi.StatusOK, Payload: c.Args}, nil
}
func (*failingSeqEngine) Caps() []abi.Capability { return nil }

func TestFoldIsolatesAdjudicatorPanicFailClosed(t *testing.T) {
	setup()
	eng := &countEngine{}
	abi.RegisterEngine("e", eng)
	k := New("e", WithAdjudicators([]abi.Adjudicator{
		fakeAdj{abi.Verdict{Kind: abi.VerdictAllow, By: "allow-first"}},
		panicAdj{msg: "boom-adj"},
	}))

	v := Fold(context.Background(), []abi.Adjudicator{panicAdj{msg: "boom-adj"}}, call("x", "{}"))
	if v.Kind != abi.VerdictDeny || v.Reason != abi.ReasonPolicyBlock || v.By != "adjudicator-panic" {
		t.Fatalf("Fold panic verdict = %+v, want Deny/POLICY_BLOCK/adjudicator-panic", v)
	}
	if v.Meta["panic"] != "boom-adj" || v.Meta["adjudicator"] == "" {
		t.Fatalf("Fold panic diagnostic missing: %+v", v.Meta)
	}

	r, sv := k.Syscall(context.Background(), call("x", "{}"))
	if sv.Kind != abi.VerdictDeny || r.Status != abi.StatusError {
		t.Fatalf("Syscall with panicking adjudicator = (%+v, %+v), want Deny/StatusError", r, sv)
	}
	if atomic.LoadInt64(&eng.n) != 0 {
		t.Fatalf("panicking adjudicator reached engine %d times", eng.n)
	}
}

func TestAdmitResultIsolatesAdmitterPanicFailClosed(t *testing.T) {
	setup()
	k := New("", WithResultAdmitters([]abi.ResultAdmitter{panicAdmitter{msg: "boom-ra"}}))
	c := call("read_x", "{}")
	r := &abi.Result{Call: c, Status: abi.StatusOK, Payload: abi.Ref{Kind: abi.RefInline, Inline: []byte("secret")}}

	v := k.AdmitResult(context.Background(), c, r)
	if v.Kind != abi.VerdictDeny || v.Reason != abi.ReasonTrustViolation || v.By != "result-admitter-panic" {
		t.Fatalf("AdmitResult panic verdict = %+v, want Deny/TRUST_VIOLATION/result-admitter-panic", v)
	}
	if v.Meta["panic"] != "boom-ra" || v.Meta["admitter"] == "" {
		t.Fatalf("AdmitResult panic diagnostic missing: %+v", v.Meta)
	}
	if r.Status != abi.StatusError || r.Meta["admit"] != "denied" || len(r.Payload.Inline) != 0 {
		t.Fatalf("AdmitResult did not scrub denied result: %+v", r)
	}
	if k.Counters().ResultDenies != 1 || k.Counters().Admitted != 0 {
		t.Fatalf("counters = %+v, want ResultDenies=1 Admitted=0", k.Counters())
	}
}

func TestFastPathPanicTreatedAsMiss(t *testing.T) {
	setup()
	eng := &countEngine{}
	abi.RegisterEngine("e", eng)
	k := New("e",
		WithAdjudicators([]abi.Adjudicator{fakeAdj{abi.Verdict{Kind: abi.VerdictAllow}}}),
		WithFastPaths([]abi.FastPath{panicFastPath{msg: "boom-fp"}, fakeFP{hit: true}}),
	)

	r, v := k.Syscall(context.Background(), call("read_x", "{}"))
	if v.Kind != abi.VerdictAllow || v.By != "vdso" || r.Meta["served_by"] != "fp" {
		t.Fatalf("panicking fastpath should fall through to next fastpath: r=%+v v=%+v", r, v)
	}

	kMiss := New("e",
		WithAdjudicators([]abi.Adjudicator{fakeAdj{abi.Verdict{Kind: abi.VerdictAllow}}}),
		WithFastPaths([]abi.FastPath{panicFastPath{msg: "boom-fp"}}),
	)
	r2, v2 := kMiss.Syscall(context.Background(), call("read_x", "{}"))
	if v2.Kind != abi.VerdictAllow || r2.Status != abi.StatusOK || atomic.LoadInt64(&eng.n) != 1 {
		t.Fatalf("panicking fastpath miss must dispatch to engine: r=%+v v=%+v eng=%d", r2, v2, eng.n)
	}
}

func TestKernelPendingBoundedAndContextCleanup(t *testing.T) {
	setup()
	k := New("",
		WithAdjudicators([]abi.Adjudicator{fakeAdj{abi.Verdict{Kind: abi.VerdictAllow}}}),
		WithMaxPending(4),
	)
	var handles []abi.SubmissionHandle
	for i := 0; i < 10; i++ {
		h, _ := k.Submit(context.Background(), call("read_x", "{}"))
		handles = append(handles, h)
	}
	if got := k.PendingLen(); got != 4 {
		t.Fatalf("PendingLen = %d, want 4", got)
	}
	if !k.Discard(handles[9]) {
		t.Fatal("Discard(latest) returned false")
	}
	if got := k.PendingLen(); got != 3 {
		t.Fatalf("PendingLen after Discard = %d, want 3", got)
	}

	ctx, cancel := context.WithCancel(context.Background())
	hCancel, _ := k.Submit(ctx, call("read_x", "{}"))
	if got := k.PendingLen(); got != 4 {
		t.Fatalf("PendingLen before cancel = %d, want 4", got)
	}
	cancel()
	deadline := time.Now().Add(2 * time.Second)
	for time.Now().Before(deadline) {
		if k.PendingLen() == 3 {
			break
		}
		time.Sleep(5 * time.Millisecond)
	}
	if got := k.PendingLen(); got != 3 {
		t.Fatalf("PendingLen after context cancel = %d, want 3", got)
	}
	if k.Discard(hCancel) {
		t.Fatal("canceled handle was still present in pending")
	}
}

func TestReapAllBoundedConcurrencyAndJoinsAllErrors(t *testing.T) {
	setup()
	eng := &failingSeqEngine{hold: 5 * time.Millisecond}
	abi.RegisterEngine("e", eng)
	k := New("e", WithAdjudicators([]abi.Adjudicator{fakeAdj{abi.Verdict{Kind: abi.VerdictAllow}}}))

	const total = 80
	handles := make([]abi.SubmissionHandle, total)
	ctx := context.Background()
	for i := 0; i < total; i++ {
		name := "ok_tool"
		if i == 5 || i == 25 || i == 70 {
			name = fmt.Sprintf("fail_%d", i)
		}
		h, _ := k.Submit(ctx, call(name, "{}"))
		handles[i] = h
	}
	results, err := k.ReapAll(ctx, handles)
	if err == nil {
		t.Fatal("expected joined error from ReapAll")
	}
	if !errors.Is(err, errTestEngineFail) {
		t.Fatalf("ReapAll joined error does not unwrap errTestEngineFail: %v", err)
	}
	for _, want := range []string{"fail_5", "fail_25", "fail_70"} {
		if !strings.Contains(err.Error(), want) {
			t.Fatalf("ReapAll error %q missing %q", err.Error(), want)
		}
	}
	if results[0] == nil || results[0].Status != abi.StatusOK {
		t.Fatalf("successful handle result[0] = %+v", results[0])
	}
	if results[5] != nil || results[25] != nil || results[70] != nil {
		t.Fatal("failed handles should have nil results")
	}
	if got := eng.maxConcurrent.Load(); got > defaultReapAllWorkers {
		t.Fatalf("ReapAll max concurrency = %d > %d", got, defaultReapAllWorkers)
	}
}

func TestPerKernelOptionsIsolateFromGlobals(t *testing.T) {
	setup()
	abi.RegisterAdjudicator(0, fakeAdj{abi.Verdict{Kind: abi.VerdictAllow}})
	abi.RegisterFastPath(0, fakeFP{hit: true})
	abi.RegisterResultAdmitter(0, quarantineAdmitter{})
	abi.RegisterEngine("e", &countEngine{})

	k1 := New("e",
		WithFastPaths([]abi.FastPath{}),
		WithResultAdmitters([]abi.ResultAdmitter{
			scopedAdmitter{v: abi.Verdict{Kind: abi.VerdictQuarantine, By: "k1"}, tools: []string{"fetch"}},
		}),
		WithResolver(customResolver{tag: "r1"}),
	)
	k2 := New("e",
		WithFastPaths([]abi.FastPath{fakeFP{hit: true}}),
		WithResultAdmitters([]abi.ResultAdmitter{}),
		WithResolver(customResolver{tag: "r2"}),
	)

	var wg sync.WaitGroup
	wg.Add(2)
	var errMsg string
	var errMu sync.Mutex
	recordErr := func(msg string) {
		errMu.Lock()
		if errMsg == "" {
			errMsg = msg
		}
		errMu.Unlock()
	}

	go func() {
		defer wg.Done()
		for i := 0; i < 50; i++ {
			rRead, _ := k1.Syscall(context.Background(), call("read_x", "{}"))
			if rRead.Meta["admit"] == "quarantined" || rRead.Meta["served_by"] == "fp" {
				recordErr(fmt.Sprintf("k1 read_x polluted: %+v", rRead.Meta))
				return
			}
			rFetch, _ := k1.Syscall(context.Background(), call("fetch", "{}"))
			if rFetch.Meta["admit"] != "quarantined" {
				recordErr(fmt.Sprintf("k1 fetch not quarantined: %+v", rFetch.Meta))
				return
			}
		}
	}()
	go func() {
		defer wg.Done()
		for i := 0; i < 50; i++ {
			r, v := k2.Syscall(context.Background(), call("fetch", "{}"))
			if v.By != "vdso" || r.Meta["served_by"] != "fp" || r.Meta["admit"] == "quarantined" {
				recordErr(fmt.Sprintf("k2 polluted: v=%+v r=%+v", v, r.Meta))
				return
			}
		}
	}()
	wg.Wait()
	if errMsg != "" {
		t.Fatal(errMsg)
	}

	b1, _ := k1.Resolver().Resolve(context.Background(), abi.Ref{})
	b2, _ := k2.Resolver().Resolve(context.Background(), abi.Ref{})
	if string(b1) != "r1" || string(b2) != "r2" {
		t.Fatalf("resolvers collided: b1=%q b2=%q", b1, b2)
	}
}
