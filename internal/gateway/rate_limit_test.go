package gateway

// fak-test:runtime unit est=1s lane=gateway

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/anthony-chaudhary/fak/internal/agent"
	"github.com/anthony-chaudhary/fak/internal/ratelimit"
)

type manualClock struct {
	mu sync.Mutex
	t  time.Time
}

func newManualClock() *manualClock {
	return &manualClock{t: time.Unix(1_700_000_000, 0).UTC()}
}

func (c *manualClock) now() time.Time {
	c.mu.Lock()
	defer c.mu.Unlock()
	return c.t
}

func (c *manualClock) advance(d time.Duration) {
	c.mu.Lock()
	c.t = c.t.Add(d)
	c.mu.Unlock()
}

func TestRateLimitLeakyBucketBurstAndSustainedRate(t *testing.T) {
	clk := newManualClock()
	lim := NewPrincipalRateLimiter(PrincipalRateLimitConfig{
		Default: PrincipalBudget{
			RequestsPerMinute: 60,
			RequestBurst:      4,
		},
	})
	lim.SetClock(clk.now)

	for i := 0; i < 4; i++ {
		dec, err := lim.Allow("tenant-a", 10)
		if err != nil || dec.Verdict != VerdictAdmitted {
			t.Fatalf("burst request %d = (%+v, %v), want VerdictAdmitted", i+1, dec, err)
		}
	}

	dec, err := lim.Allow("tenant-a", 10)
	if err == nil || dec.Verdict != VerdictShed {
		t.Fatalf("5th immediate request = (%+v, %v), want VerdictShed", dec, err)
	}
	if dec.LimitedBy != "rpm" || dec.RetryAfter != time.Second || dec.RetryAfterSeconds != 1 {
		t.Fatalf("5th request decision = %+v, want LimitedBy=rpm RetryAfter=1s RetryAfterSeconds=1", dec)
	}

	clk.advance(500 * time.Millisecond)
	dec, err = lim.Allow("tenant-a", 10)
	if err == nil || dec.Verdict != VerdictShed || dec.RetryAfter != 500*time.Millisecond || dec.RetryAfterSeconds != 1 {
		t.Fatalf("at +500ms decision = (%+v, %v), want shed with 500ms remaining", dec, err)
	}

	admittedSustained := 0
	for step := 0; step < 238; step++ { // 238 * 250ms = 59.5s => total 60.0s
		clk.advance(250 * time.Millisecond)
		d, aerr := lim.Allow("tenant-a", 10)
		if aerr == nil && d.Verdict == VerdictAdmitted {
			admittedSustained++
		}
	}
	if admittedSustained != 60 {
		t.Fatalf("sustained admissions over 60s after full burst = %d, want exactly 60", admittedSustained)
	}
}

func TestRateLimitIndependentRPMAndTPM(t *testing.T) {
	clk := newManualClock()
	lim := NewPrincipalRateLimiter(PrincipalRateLimitConfig{
		Default: PrincipalBudget{
			RequestsPerMinute: 120,
			RequestBurst:      2,
			TokensPerMinute:   600,
			TokenBurst:        100,
		},
	})
	lim.SetClock(clk.now)

	for i := 0; i < 2; i++ {
		if _, err := lim.Allow("key-a", 5); err != nil {
			t.Fatalf("key-a small req %d failed: %v", i+1, err)
		}
	}
	dec, err := lim.Allow("key-a", 5)
	if err == nil || dec.LimitedBy != "rpm" || dec.RetryAfter != 500*time.Millisecond || dec.RetryAfterSeconds != 1 {
		t.Fatalf("RPM-bound check = (%+v, %v), want LimitedBy=rpm RetryAfter=500ms", dec, err)
	}

	if _, err := lim.Allow("key-b", 90); err != nil {
		t.Fatalf("key-b independent admission failed: %v", err)
	}

	if _, err := lim.Allow("key-c", 80); err != nil {
		t.Fatalf("key-c first 80-tok req failed: %v", err)
	}
	dec, err = lim.Allow("key-c", 50)
	if err == nil || dec.LimitedBy != "tpm" || dec.RetryAfter != 3*time.Second || dec.RetryAfterSeconds != 3 {
		t.Fatalf("TPM-bound check = (%+v, %v), want LimitedBy=tpm RetryAfter=3s RetryAfterSeconds=3", dec, err)
	}
	if _, err := lim.Allow("key-c", 20); err != nil {
		t.Fatalf("key-c 20-tok req should succeed because prior TPM refusal did not charge RPM: %v", err)
	}

	dec, err = lim.Allow("key-c", 40)
	if err == nil || dec.LimitedBy != "rpm+tpm" || dec.RetryAfter != 4*time.Second || dec.RetryAfterSeconds != 4 {
		t.Fatalf("dual-axis check = (%+v, %v), want LimitedBy=rpm+tpm RetryAfter=4s", dec, err)
	}
	clk.advance(dec.RetryAfter)
	if _, err := lim.Allow("key-c", 40); err != nil {
		t.Fatalf("retry after exact RetryAfter (%v) failed: %v", dec.RetryAfter, err)
	}
}

func TestRateLimitRetryAfterHeaderAndHTTP429(t *testing.T) {
	t.Setenv("FAK_PROVIDER_EXTRA_BODY_JSON", "")
	t.Setenv("FAK_PLANNER_MAX_ATTEMPTS", "1")

	var upstreamHits atomic.Int32
	upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		upstreamHits.Add(1)
		w.Header().Set("Content-Type", "application/json")
		fmt.Fprint(w, `{"model":"rl-fixture","choices":[{"message":{"role":"assistant","content":"ok"},"finish_reason":"stop"}],"usage":{"prompt_tokens":4,"completion_tokens":2,"total_tokens":6}}`)
	}))
	defer upstream.Close()

	clk := newManualClock()
	srv := newTestServer(t)
	srv.keyset = newKeyset(map[string]string{
		"key-heavy": "principal-heavy",
		"key-peer":  "principal-peer",
	})
	srv.planner = &agent.HTTPPlanner{
		Provider:  agent.ProviderOpenAI,
		BaseURL:   upstream.URL,
		ModelID:   "rl-fixture",
		Client:    upstream.Client(),
		MaxTokens: 8,
	}

	lim := NewPrincipalRateLimiter(PrincipalRateLimitConfig{
		Default: PrincipalBudget{
			RequestsPerMinute: 20,
			RequestBurst:      2,
		},
	})
	lim.SetClock(clk.now)
	srv.SetPrincipalRateLimiter(lim)

	gw := httptest.NewServer(srv.Handler())
	defer gw.Close()

	sendChat := func(apiKey string) (*http.Response, string) {
		t.Helper()
		ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
		defer cancel()
		req, err := http.NewRequestWithContext(ctx, http.MethodPost, gw.URL+"/v1/chat/completions",
			strings.NewReader(`{"model":"rl-fixture","max_tokens":8,"messages":[{"role":"user","content":"ping"}]}`))
		if err != nil {
			t.Fatal(err)
		}
		req.Header.Set("Content-Type", "application/json")
		req.Header.Set("Authorization", "Bearer "+apiKey)
		resp, err := gw.Client().Do(req)
		if err != nil {
			t.Fatal(err)
		}
		raw, _ := io.ReadAll(resp.Body)
		resp.Body.Close()
		return resp, string(raw)
	}

	for i := 0; i < 2; i++ {
		resp, body := sendChat("key-heavy")
		if resp.StatusCode != http.StatusOK {
			t.Fatalf("principal-heavy burst %d status=%d, want 200: %s", i+1, resp.StatusCode, body)
		}
	}

	resp, body := sendChat("key-heavy")
	if resp.StatusCode != http.StatusTooManyRequests {
		t.Fatalf("over-budget status=%d, want 429: %s", resp.StatusCode, body)
	}
	raHeader := resp.Header.Get("Retry-After")
	raSec, err := strconv.Atoi(raHeader)
	if err != nil || raSec != 3 {
		t.Fatalf("Retry-After header=%q, want \"3\"", raHeader)
	}
	var env struct {
		Error struct {
			Type    string `json:"type"`
			Code    string `json:"code"`
			Message string `json:"message"`
		} `json:"error"`
	}
	if err := json.Unmarshal([]byte(body), &env); err != nil {
		t.Fatalf("429 JSON decode failed: %v\n%s", err, body)
	}
	if env.Error.Type != "rate_limit_error" {
		t.Fatalf("429 error.type=%q, want rate_limit_error", env.Error.Type)
	}

	peerResp, peerBody := sendChat("key-peer")
	if peerResp.StatusCode != http.StatusOK {
		t.Fatalf("principal-peer status=%d, want 200: %s", peerResp.StatusCode, peerBody)
	}

	clk.advance(time.Duration(raSec) * time.Second)
	retryResp, retryBody := sendChat("key-heavy")
	if retryResp.StatusCode != http.StatusOK {
		t.Fatalf("post-Retry-After status=%d, want 200: %s", retryResp.StatusCode, retryBody)
	}
	if got := upstreamHits.Load(); got != 4 {
		t.Fatalf("upstream hits=%d, want 4 (shed 429 never hit upstream)", got)
	}
}

func TestRateLimitWFQFairShareUnderContention(t *testing.T) {
	sched := NewFairQueueScheduler(FairQueueConfig{
		MaxConcurrency: 1,
		MaxQueueDepth:  128,
		Weights: map[string]int{
			"gold":   3,
			"silver": 2,
			"bronze": 1,
		},
		AgingRounds: 16,
	})

	seedLease, err := sched.Acquire(context.Background(), FairQueueRequest{Principal: "seed", Tokens: 1})
	if err != nil {
		t.Fatalf("seed acquire failed: %v", err)
	}

	type queued struct {
		principal string
		ticket    *FairQueueTicket
	}
	var all []queued
	for _, p := range []string{"bronze", "silver", "gold"} {
		for i := 0; i < 12; i++ {
			tk, err := sched.Submit(FairQueueRequest{Principal: p, Tokens: 1})
			if err != nil {
				t.Fatalf("submit %s #%d failed: %v", p, i, err)
			}
			all = append(all, queued{principal: p, ticket: tk})
		}
	}

	var mu sync.Mutex
	var order []string
	var wg sync.WaitGroup
	readyToRelease := make(chan *FairQueueLease, len(all))
	for _, q := range all {
		wg.Add(1)
		go func(p string, tk *FairQueueTicket) {
			defer wg.Done()
			lease, werr := tk.Wait(context.Background())
			if werr != nil {
				t.Errorf("wait %s failed: %v", p, werr)
				return
			}
			mu.Lock()
			order = append(order, p)
			mu.Unlock()
			readyToRelease <- lease
		}(q.principal, q.ticket)
	}

	seedLease.Release()
	for i := 0; i < len(all); i++ {
		select {
		case lease := <-readyToRelease:
			lease.Release()
		case <-time.After(3 * time.Second):
			t.Fatalf("stalled waiting for promotion %d/%d (non-work-conserving stall)", i+1, len(all))
		}
	}
	wg.Wait()

	counts := map[string]int{}
	for _, p := range order[:12] {
		counts[p]++
	}
	if counts["gold"] != 6 || counts["silver"] != 4 || counts["bronze"] != 2 {
		t.Fatalf("first 12 WFQ admissions = %v (order=%v), want gold=6 silver=4 bronze=2", counts, order[:12])
	}

	blocker, err := sched.Acquire(context.Background(), FairQueueRequest{Principal: "gold", Tokens: 1})
	if err != nil {
		t.Fatal(err)
	}
	var secondWave []*FairQueueTicket
	for i := 0; i < 4; i++ {
		tk, _ := sched.Submit(FairQueueRequest{Principal: "latecomer", Tokens: 1})
		secondWave = append(secondWave, tk)
	}
	goldTk, _ := sched.Submit(FairQueueRequest{Principal: "gold", Tokens: 1})
	secondWave = append(secondWave, goldTk)

	var wave2Order []string
	wave2Ch := make(chan *FairQueueLease, len(secondWave))
	var wg2 sync.WaitGroup
	for idx, tk := range secondWave {
		p := "latecomer"
		if idx == len(secondWave)-1 {
			p = "gold"
		}
		wg2.Add(1)
		go func(name string, ticket *FairQueueTicket) {
			defer wg2.Done()
			l, _ := ticket.Wait(context.Background())
			mu.Lock()
			wave2Order = append(wave2Order, name)
			mu.Unlock()
			wave2Ch <- l
		}(p, tk)
	}
	blocker.Release()
	for i := 0; i < len(secondWave); i++ {
		l := <-wave2Ch
		l.Release()
	}
	wg2.Wait()
	if len(wave2Order) == 0 || wave2Order[0] != "gold" {
		t.Fatalf("latecomer hoarded credit or starved gold: wave2Order=%v", wave2Order)
	}
}

func TestRateLimitAgingPreventsStarvationBoundedWait(t *testing.T) {
	runScenario := func(t *testing.T, disableAging bool) int {
		t.Helper()
		sched := NewFairQueueScheduler(FairQueueConfig{
			MaxConcurrency: 1,
			MaxQueueDepth:  256,
			Weights: map[string]int{
				"flood-high":  20,
				"starved-low": 1,
			},
			AgingRounds:  2,
			DisableAging: disableAging,
		})

		hold, err := sched.Acquire(context.Background(), FairQueueRequest{Principal: "seed", Tokens: 1})
		if err != nil {
			t.Fatal(err)
		}

		starvedTicket, err := sched.Submit(FairQueueRequest{Principal: "starved-low", Tokens: 20})
		if err != nil {
			t.Fatal(err)
		}

		type item struct {
			principal string
			tk        *FairQueueTicket
		}
		items := []item{{principal: "starved-low", tk: starvedTicket}}
		for i := 0; i < 40; i++ {
			tk, err := sched.Submit(FairQueueRequest{Principal: "flood-high", Tokens: 1})
			if err != nil {
				t.Fatal(err)
			}
			items = append(items, item{principal: "flood-high", tk: tk})
		}

		var mu sync.Mutex
		starvedAdmitIndex := -1
		admitCount := 0
		ch := make(chan *FairQueueLease, len(items))
		var wg sync.WaitGroup
		for _, it := range items {
			wg.Add(1)
			go func(p string, tk *FairQueueTicket) {
				defer wg.Done()
				l, werr := tk.Wait(context.Background())
				if werr != nil {
					t.Errorf("wait %s error: %v", p, werr)
					return
				}
				mu.Lock()
				admitCount++
				if p == "starved-low" {
					starvedAdmitIndex = admitCount
				}
				mu.Unlock()
				ch <- l
			}(it.principal, it.tk)
		}

		hold.Release()
		for i := 0; i < len(items); i++ {
			l := <-ch
			l.Release()
		}
		wg.Wait()
		return starvedAdmitIndex
	}

	agedPos := runScenario(t, false)
	unagedPos := runScenario(t, true)

	if unagedPos != 41 {
		t.Fatalf("unaged position = %d, want 41 (starved behind all 40 flood items)", unagedPos)
	}
	if agedPos <= 0 || agedPos > 20 {
		t.Fatalf("aged position = %d, want bounded wait <= 20 (vs unaged 41)", agedPos)
	}
}

func TestRateLimitPreemptionAgainstHeavierPrincipal(t *testing.T) {
	t.Run("queue_tail_preemption_against_hog", func(t *testing.T) {
		sched := NewFairQueueScheduler(FairQueueConfig{
			MaxConcurrency:        1,
			MaxQueueDepth:         3,
			Preemption:            true,
			RetryAfterHintSeconds: 2,
			Weights: map[string]int{
				"vip":   5,
				"heavy": 1,
			},
		})

		active, err := sched.Acquire(context.Background(), FairQueueRequest{Principal: "heavy", Tokens: 50})
		if err != nil {
			t.Fatal(err)
		}
		defer active.Release()

		var heavyTickets []*FairQueueTicket
		for i := 0; i < 3; i++ {
			tk, err := sched.Submit(FairQueueRequest{Principal: "heavy", Tokens: 50})
			if err != nil {
				t.Fatalf("heavy queue slot %d failed: %v", i+1, err)
			}
			heavyTickets = append(heavyTickets, tk)
		}

		vipTicket, err := sched.Submit(FairQueueRequest{Principal: "vip", Tokens: 10})
		if err != nil {
			t.Fatalf("vip submit should preempt heavy's queued tail instead of failing: %v", err)
		}

		ctxShort, cancel := context.WithTimeout(context.Background(), time.Second)
		defer cancel()
		_, evictedErr := heavyTickets[2].Wait(ctxShort)
		var rlErr *PrincipalRateLimitError
		if !errors.As(evictedErr, &rlErr) || rlErr.LimitedBy != "preempted" || rlErr.RetryAfterHeader() != "2" {
			t.Fatalf("evicted heavy tail err = %v, want *PrincipalRateLimitError LimitedBy=preempted Retry-After=2", evictedErr)
		}

		active.Release()
		vipLease, err := vipTicket.Wait(ctxShort)
		if err != nil || vipLease == nil {
			t.Fatalf("vip did not promote first after preemption: (%v, %v)", vipLease, err)
		}
		vipLease.Release()

		for i := 0; i < 2; i++ {
			l, err := heavyTickets[i].Wait(ctxShort)
			if err != nil {
				t.Fatalf("remaining heavy waiter %d failed: %v", i, err)
			}
			l.Release()
		}
	})

	t.Run("active_preemptable_slot_preemption_for_high_weight_and_aged", func(t *testing.T) {
		clk := newManualClock()
		sched := NewFairQueueScheduler(FairQueueConfig{
			MaxConcurrency:    2,
			MaxInFlightTokens: 100,
			Preemption:        true,
			AgingRounds:       1,
			AgingInterval:     100 * time.Millisecond,
			Weights: map[string]int{
				"vip":   8,
				"peer":  1,
				"heavy": 1,
			},
		})
		sched.SetClock(clk.now)

		h1, err := sched.Acquire(context.Background(), FairQueueRequest{Principal: "heavy", Tokens: 50, Preemptable: true})
		if err != nil {
			t.Fatal(err)
		}
		h2, err := sched.Acquire(context.Background(), FairQueueRequest{Principal: "heavy", Tokens: 50, Preemptable: true})
		if err != nil {
			t.Fatal(err)
		}

		ctx, cancel := context.WithTimeout(context.Background(), time.Second)
		defer cancel()
		vipLease, err := sched.Acquire(ctx, FairQueueRequest{Principal: "vip", Tokens: 40})
		if err != nil || vipLease == nil {
			t.Fatalf("vip Acquire failed to preempt heavy hog: (%v, %v)", vipLease, err)
		}
		if !h2.IsPreempted() {
			t.Fatal("expected h2 to be marked preempted")
		}
		if h1.IsPreempted() {
			t.Fatal("expected only one heavy lease (h2) to be preempted when 50 freed tokens suffice for 40")
		}

		peerTicket, err := sched.Submit(FairQueueRequest{Principal: "peer", Tokens: 30})
		if err != nil {
			t.Fatal(err)
		}
		if h1.IsPreempted() {
			t.Fatal("un-aged equal-weight peer should not have preempted h1 at t=0")
		}
		clk.advance(150 * time.Millisecond)
		probeCfgSched := sched
		probeCfgSched.mu.Lock()
		probeCfgSched.promoteLocked()
		probeCfgSched.mu.Unlock()

		peerLease, err := peerTicket.Wait(ctx)
		if err != nil || peerLease == nil {
			t.Fatalf("aged peer failed to preempt h1 and make progress: (%v, %v)", peerLease, err)
		}
		if !h1.IsPreempted() {
			t.Fatal("expected h1 to be preempted by aged peer")
		}
		vipLease.Release()
		peerLease.Release()
		h1.Release()
		h2.Release()

		if snap := sched.Snapshot(); snap.InFlight != 0 || snap.InFlightTokens != 0 {
			t.Fatalf("post-release snapshot = %+v, want zero in-flight state", snap)
		}
	})
}

func TestRateLimitGatewayRefundOnDownstreamRefusalAndConcurrency(t *testing.T) {
	clk := newManualClock()
	srv := newTestServer(t)
	lim := NewPrincipalRateLimiter(PrincipalRateLimitConfig{
		Default: PrincipalBudget{
			RequestsPerMinute: 60,
			RequestBurst:      1,
			TokensPerMinute:   10_000,
			TokenBurst:        10_000,
		},
		FairQueue: FairQueueConfig{
			MaxConcurrency: 4,
			Preemption:     true,
		},
	})
	lim.SetClock(clk.now)
	srv.SetPrincipalRateLimiter(lim)

	shared := NewTokenRateGate(TokenRatePolicy{Caps: ratelimit.TokenCaps{MaxTotalTokens: 5}})
	srv.SetTokenRateGate(shared)

	ctxA := WithPrincipal(context.Background(), "tenant-refund")
	turn := servedSessionTurn{traceID: "refund-trace", maxTokens: 16}
	msgs := []agent.Message{{Role: "user", Content: "hello world"}}
	_, err := srv.beginServedAdmission(ctxA, turn, msgs, nil, 16)
	if err == nil {
		t.Fatal("expected downstream shared TokenRateGate refusal")
	}

	srv.SetTokenRateGate(nil)
	lease, err := srv.beginServedAdmission(ctxA, turn, msgs, nil, 16)
	if err != nil || lease == nil {
		t.Fatalf("expected refunded burst to admit immediately, got (%v, %v)", lease, err)
	}
	lease.Release()

	limConc := NewPrincipalRateLimiter(PrincipalRateLimitConfig{
		Default: PrincipalBudget{
			RequestsPerMinute: 60_000,
			RequestBurst:      100,
			TokensPerMinute:   6_000_000,
			TokenBurst:        100_000,
		},
		FairQueue: FairQueueConfig{
			MaxConcurrency: 3,
			MaxQueueDepth:  64,
			Preemption:     true,
		},
	})
	srv.SetPrincipalRateLimiter(limConc)

	var wg sync.WaitGroup
	for p := 0; p < 8; p++ {
		principal := fmt.Sprintf("p-%d", p)
		wg.Add(1)
		go func(id string) {
			defer wg.Done()
			pCtx := WithPrincipal(context.Background(), id)
			for i := 0; i < 10; i++ {
				l, aerr := srv.beginServedAdmission(pCtx, servedSessionTurn{traceID: fmt.Sprintf("%s-%d", id, i), maxTokens: 4}, msgs, nil, 4)
				if aerr == nil && l != nil {
					l.Release()
				}
			}
		}(principal)
	}
	wg.Wait()

	if snap := limConc.FairQueue().Snapshot(); snap.InFlight != 0 || snap.Waiting != 0 || snap.AdmittedTotal != 80 {
		t.Fatalf("post-concurrency snapshot = %+v, want InFlight=0 Waiting=0 AdmittedTotal=80", snap)
	}
}
