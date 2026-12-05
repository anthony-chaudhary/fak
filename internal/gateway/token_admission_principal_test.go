package gateway

import (
	"context"
	"errors"
	"fmt"
	"net/http"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/anthony-chaudhary/fak/internal/agent"
	"github.com/anthony-chaudhary/fak/internal/ratelimit"
)

func principalTestPrompt() []agent.Message {
	return []agent.Message{{Role: "user", Content: strings.Repeat("x", 196)}}
}

func TestPrincipalAllotmentExhaustionSparesOtherTenants(t *testing.T) {
	book := NewPrincipalTokenRates(TokenRatePolicy{Caps: ratelimit.TokenCaps{MaxTotalTokens: 100}}, 0)

	resA, err := book.Admit("org-a", ratelimit.NewTokenUsage(100, 0, 0))
	if err != nil {
		t.Fatalf("org-a first Admit err = %v, want admit against an empty allotment", err)
	}
	resA.Settle(ratelimit.NewTokenUsage(100, 0, 0))

	_, err = book.Admit("org-a", ratelimit.NewTokenUsage(1, 0, 0))
	var ae *AdmissionError
	if !errors.As(err, &ae) || ae.Verdict != VerdictShed {
		t.Fatalf("org-a over-cap Admit err = %v, want a VerdictShed *AdmissionError", err)
	}

	resB, err := book.Admit("org-b", ratelimit.NewTokenUsage(100, 0, 0))
	if err != nil || resB == nil {
		t.Fatalf("org-b Admit = (%v, %v), want admit — org-a's exhausted allotment must not refuse a different principal", resB, err)
	}

	if !strings.Contains(ae.Reason, `principal "org-a"`) || !strings.Contains(ae.Reason, ratelimit.TokenCapTotalTokens) {
		t.Fatalf("shed reason = %q, want it to name principal \"org-a\" and the %q cap", ae.Reason, ratelimit.TokenCapTotalTokens)
	}

	if got := book.SnapshotFor("org-a"); got.Settled.TotalTokens() != 100 || got.InFlight != 0 {
		t.Fatalf("org-a snapshot = %+v, want 100 settled and nothing in flight", got)
	}
	if got := book.SnapshotFor("org-b"); got.Settled.TotalTokens() != 0 || got.InFlight != 1 {
		t.Fatalf("org-b snapshot = %+v, want an empty settled window with 1 reservation in flight", got)
	}
	if named, total := book.AllotmentCounts(); named != 2 || total != 2 {
		t.Fatalf("allotment counts = (%d named, %d total), want exactly the two named tenants", named, total)
	}
}

func TestUnidentifiedCallersShareOneAllotment(t *testing.T) {
	book := NewPrincipalTokenRates(TokenRatePolicy{Caps: ratelimit.TokenCaps{MaxTotalTokens: 100}}, 0)

	res, err := book.Admit("", ratelimit.NewTokenUsage(100, 0, 0))
	if err != nil {
		t.Fatalf("unidentified Admit err = %v, want admit against an empty shared allotment", err)
	}
	res.Settle(ratelimit.NewTokenUsage(100, 0, 0))

	_, err = book.Admit("", ratelimit.NewTokenUsage(1, 0, 0))
	var ae *AdmissionError
	if !errors.As(err, &ae) || !strings.Contains(ae.Reason, "unidentified caller") {
		t.Fatalf("second unidentified Admit err = %v, want a shed naming the unidentified caller's shared budget", err)
	}

	if _, err = book.Admit("   ", ratelimit.NewTokenUsage(1, 0, 0)); err == nil {
		t.Fatal("whitespace-only principal Admit = admit, want the same shed as the empty principal")
	}

	if _, err = book.Admit("org-a", ratelimit.NewTokenUsage(100, 0, 0)); err != nil {
		t.Fatalf("org-a Admit err = %v, want admit — the unidentified allotment must not bill named tenants", err)
	}
	if named, total := book.AllotmentCounts(); named != 1 || total != 2 {
		t.Fatalf("allotment counts = (%d named, %d total), want 1 named tenant plus the single shared unidentified allotment", named, total)
	}
}

func TestPrincipalAllotmentCeilingBoundsBookGrowth(t *testing.T) {
	book := NewPrincipalTokenRates(TokenRatePolicy{Caps: ratelimit.TokenCaps{MaxTotalTokens: 100}}, 3)
	clock := time.Unix(1_700_000_000, 0)
	book.now = func() time.Time { return clock }

	held := make([]*TokenReservation, 0, 3)
	for i := 0; i < 3; i++ {
		res, err := book.Admit(fmt.Sprintf("tenant-%d", i), ratelimit.NewTokenUsage(10, 0, 0))
		if err != nil {
			t.Fatalf("tenant-%d Admit err = %v, want admit under the ceiling", i, err)
		}
		held = append(held, res)
	}
	if named, total := book.AllotmentCounts(); named != 3 || total != 3 {
		t.Fatalf("allotment counts = (%d, %d), want the 3 named tenants at the ceiling", named, total)
	}

	if _, err := book.Admit("tenant-overflow-a", ratelimit.NewTokenUsage(100, 0, 0)); err != nil {
		t.Fatalf("overflow Admit err = %v, want the ceiling to fold a new principal into the shared overflow allotment", err)
	}
	var ae *AdmissionError
	_, err := book.Admit("tenant-overflow-b", ratelimit.NewTokenUsage(1, 0, 0))
	if !errors.As(err, &ae) || !strings.Contains(ae.Reason, "shared overflow principal") {
		t.Fatalf("saturated overflow Admit err = %v, want a shed naming the shared overflow budget", err)
	}

	for i := 0; i < 500; i++ {
		_, _ = book.Admit(fmt.Sprintf("mint-%d", i), ratelimit.NewTokenUsage(1, 0, 0))
	}
	if named, total := book.AllotmentCounts(); named != 3 || total != 4 {
		t.Fatalf("allotment counts after 500 minted principals = (%d named, %d total), want (3, 4) — the ceiling plus one shared overflow allotment", named, total)
	}

	for _, res := range held {
		res.Settle(ratelimit.NewTokenUsage(10, 0, 0))
	}
	clock = clock.Add(defaultTokenRateWindow)
	if _, err := book.Admit("tenant-late", ratelimit.NewTokenUsage(100, 0, 0)); err != nil {
		t.Fatalf("post-sweep Admit err = %v, want a reclaimed allotment for a new tenant", err)
	}
	if named, _ := book.AllotmentCounts(); named != 1 {
		t.Fatalf("named allotments after the idle sweep = %d, want 1 (the three idle ones reclaimed)", named)
	}
	if got := book.SnapshotFor("tenant-late"); got.Settled.TotalTokens() != 0 {
		t.Fatalf("tenant-late snapshot = %+v, want a fresh window — a reclaimed slot must not inherit settled usage", got)
	}
}

func TestServedAdmissionIsolatesTenantsEndToEnd(t *testing.T) {
	srv := newTestServer(t)
	shared := NewTokenRateGate(TokenRatePolicy{Caps: ratelimit.TokenCaps{MaxTotalTokens: 100_000}})
	srv.SetTokenRateGate(shared)
	book := NewPrincipalTokenRates(TokenRatePolicy{Caps: ratelimit.TokenCaps{MaxTotalTokens: 60}}, 0)
	srv.SetPrincipalTokenRates(book)

	turn := servedSessionTurn{traceID: "per-principal", state: SessionState{Priority: 0}, maxTokens: 1}
	msgs := principalTestPrompt() // 51 estimated total tokens per turn
	ctxA := WithPrincipal(context.Background(), "org-a")
	ctxB := WithPrincipal(context.Background(), "org-b")

	leaseA, err := srv.beginServedAdmission(ctxA, turn, msgs, nil, 1)
	if err != nil || leaseA == nil {
		t.Fatalf("org-a beginServedAdmission = (%v, %v), want an admitted lease", leaseA, err)
	}
	leaseA.SettleUsage(agent.Usage{PromptTokens: 55, CompletionTokens: 5}) // 60 total: A's cap
	leaseA.Release()
	if got := book.SnapshotFor("org-a"); got.Settled.TotalTokens() != 60 {
		t.Fatalf("org-a allotment after settle = %+v, want the provider's real 60 tokens charged to the tenant", got)
	}
	if got := shared.Snapshot(); got.Settled.TotalTokens() != 60 {
		t.Fatalf("shared window after settle = %+v, want the same 60 tokens settled in lockstep", got)
	}

	_, err = srv.beginServedAdmission(ctxA, turn, msgs, nil, 1)
	status, code, _, ok := admissionErrorStatus(err)
	if !ok || status != http.StatusTooManyRequests || code != "scheduler_overloaded" {
		t.Fatalf("org-a shed mapping = (%d, %q, %v), want (429, scheduler_overloaded, true); err=%v", status, code, ok, err)
	}
	shedErr := err

	leaseB, err := srv.beginServedAdmission(ctxB, turn, msgs, nil, 1)
	if err != nil || leaseB == nil {
		t.Fatalf("org-b beginServedAdmission = (%v, %v), want admit — org-a exhausting its allotment must not 429 org-b", leaseB, err)
	}
	var ae *AdmissionError
	if !errors.As(shedErr, &ae) || !strings.Contains(ae.Reason, `principal "org-a"`) {
		t.Fatalf("org-a shed reason = %v, want the refusal to name the principal whose cap fired", shedErr)
	}
	if got := book.SnapshotFor("org-b"); got.InFlight != 1 || got.Settled.TotalTokens() != 0 {
		t.Fatalf("org-b allotment = %+v, want its own empty window with 1 reservation in flight", got)
	}
	leaseB.Release()

	plain := newTestServer(t)
	plain.SetTokenRateGate(NewTokenRateGate(TokenRatePolicy{Caps: ratelimit.TokenCaps{MaxTotalTokens: 100_000}}))
	if lease, err := plain.beginServedAdmission(ctxA, turn, msgs, nil, 1); err != nil || lease == nil {
		t.Fatalf("unwired-book beginServedAdmission = (%v, %v), want the historical single-budget admit", lease, err)
	}
}

func TestServedAdmissionOrdersPrincipalBeforeProviderWindow(t *testing.T) {
	turn := servedSessionTurn{traceID: "ordering", state: SessionState{Priority: 0}, maxTokens: 1}
	msgs := principalTestPrompt() // 51 estimated total tokens
	ctxA := WithPrincipal(context.Background(), "org-a")

	both := newTestServer(t)
	both.SetTokenRateGate(NewTokenRateGate(TokenRatePolicy{Caps: ratelimit.TokenCaps{MaxTotalTokens: 10}}))
	both.SetPrincipalTokenRates(NewPrincipalTokenRates(TokenRatePolicy{Caps: ratelimit.TokenCaps{MaxTotalTokens: 10}}, 0))
	_, err := both.beginServedAdmission(ctxA, turn, msgs, nil, 1)
	var ae *AdmissionError
	if !errors.As(err, &ae) {
		t.Fatalf("doubly-over-budget beginServedAdmission err = %v, want a typed *AdmissionError", err)
	}
	if !strings.Contains(ae.Reason, `principal "org-a"`) || strings.Contains(ae.Reason, "provider token budget") {
		t.Fatalf("shed reason = %q, want the PER-PRINCIPAL allotment consulted before the shared provider window", ae.Reason)
	}

	starved := newTestServer(t)
	starved.SetTokenRateGate(NewTokenRateGate(TokenRatePolicy{Caps: ratelimit.TokenCaps{MaxTotalTokens: 10}}))
	book := NewPrincipalTokenRates(TokenRatePolicy{Caps: ratelimit.TokenCaps{MaxTotalTokens: 10_000}}, 0)
	starved.SetPrincipalTokenRates(book)
	_, err = starved.beginServedAdmission(ctxA, turn, msgs, nil, 1)
	if !errors.As(err, &ae) || !strings.Contains(ae.Reason, "provider token budget") {
		t.Fatalf("provider-saturated beginServedAdmission err = %v, want the shared provider window to name itself", err)
	}
	if got := book.SnapshotFor("org-a"); got.InFlight != 0 || got.Settled != (ratelimit.TokenUsage{}) {
		t.Fatalf("org-a allotment after a PROVIDER shed = %+v, want nothing reserved and nothing charged — the request never reached the provider", got)
	}
}

func TestPrincipalTokenRatesConcurrentAdmitIsRaceFree(t *testing.T) {
	const ceiling = 8
	book := NewPrincipalTokenRates(TokenRatePolicy{Caps: ratelimit.TokenCaps{MaxTotalTokens: 1_000_000}}, ceiling)

	var wg sync.WaitGroup
	for worker := 0; worker < 24; worker++ {
		wg.Add(1)
		go func(worker int) {
			defer wg.Done()
			for i := 0; i < 40; i++ {
				principal := fmt.Sprintf("tenant-%d", (worker*7+i)%50)
				if i%5 == 0 {
					principal = "" // the shared unidentified allotment, contended too
				}
				res, err := book.Admit(principal, ratelimit.NewTokenUsage(1, 0, 0))
				if err != nil {
					continue
				}
				if i%2 == 0 {
					res.Settle(ratelimit.NewTokenUsage(1, 0, 0))
					continue
				}
				res.Release()
			}
			_ = book.SnapshotFor(fmt.Sprintf("tenant-%d", worker))
		}(worker)
	}
	wg.Wait()

	named, total := book.AllotmentCounts()
	if named > ceiling || total > ceiling+2 {
		t.Fatalf("allotment counts under concurrency = (%d named, %d total), want at most (%d, %d)", named, total, ceiling, ceiling+2)
	}
}
