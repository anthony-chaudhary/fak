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

// TestRateLimitLeakyBucketBurstAndSustainedRate verifies configurable burst spikes,
// smooth leaky-bucket drain, and enforcement of the sustained RPM ceiling.
func TestRateLimitLeakyBucketBurstAndSustainedRate(t *testing.T) {
	clk := newManualClock()
	// 60 RPM (1 req/s sustained) with a configurable burst of 4 requests.
	lim := NewPrincipalRateLimiter(PrincipalRateLimitConfig{
		Default: PrincipalBudget{
			RequestsPerMinute: 60,
			RequestBurst:      4,
		},
	})
	lim.SetClock(clk.now)

	// Burst allowance admits 4 immediate requests at t=0.
	for i := 0; i < 4; i++ {
		dec, err := lim.Allow("tenant-a", 10)
		if err != nil || dec.Verdict != VerdictAdmitted {
			t.Fatalf("burst request %d = (%+v, %v), want VerdictAdmitted", i+1, dec, err)
		}
	}

	// 5th request at t=0 exceeds the bucket ceiling: 429 shed with Retry-After = 1s.
	dec, err := lim.Allow("tenant-a", 10)
	if err == nil || dec.Verdict != VerdictShed {
		t.Fatalf("5th immediate request = (%+v, %v), want VerdictShed", dec, err)
	}
	if dec.LimitedBy != "rpm" || dec.RetryAfter != time.Second || dec.RetryAfterSeconds != 1 {
		t.Fatalf("5th request decision = %+v, want LimitedBy=rpm RetryAfter=1s RetryAfterSeconds=1", dec)
	}

	// Halfway through drain (500ms), bucket still lacks a full request space; RetryAfter = 500ms (1s header).
	clk.advance(500 * time.Millisecond)
	dec, err = lim.Allow("tenant-a", 10)
	if err == nil || dec.Verdict != VerdictShed || dec.RetryAfter != 500*time.Millisecond || dec.RetryAfterSeconds != 1 {
		t.Fatalf("at +500ms decision = (%+v, %v), want shed with 500ms remaining", dec, err)
	}

	// Over the next 59.5s (total 60s elapsed after the initial burst of 4), advancing in
	// 250ms ticks attempting a request on every tick must admit at most 60 additional
	// requests (exact sustained rate of 60 RPM after the initial burst).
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

// TestRateLimitIndependentRPMAndTPM verifies per-principal RPM and TPM leaky buckets
// are tracked independently and atomically without cross-tenant or cross-axis pollution.
func TestRateLimitIndependentRPMAndTPM(t *testing.T) {
	clk := newManualClock()
	// 120 RPM (2 req/s, burst 2) and 600 TPM (10 tok/s, burst 100).
	lim := NewPrincipalRateLimiter(PrincipalRateLimitConfig{
		Default: PrincipalBudget{
			RequestsPerMinute: 120,
			RequestBurst:      2,
			TokensPerMinute:   600,
			TokenBurst:        100,
		},
	})
	lim.SetClock(clk.now)

	// 1. Exhaust RPM on key-a with tiny 5-token requests while TPM has plenty of headroom (90 left).
	for i := 0; i < 2; i++ {
		if _, err := lim.Allow("key-a", 5); err != nil {
			t.Fatalf("key-a small req %d failed: %v", i+1, err)
		}
	}
	dec, err := lim.Allow("key-a", 5)
	if err == nil || dec.LimitedBy != "rpm" || dec.RetryAfter != 500*time.Millisecond || dec.RetryAfterSeconds != 1 {
		t.Fatalf("RPM-bound check = (%+v, %v), want LimitedBy=rpm RetryAfter=500ms", dec, err)
	}

	// Neighbour key-b is completely independent.
	if _, err := lim.Allow("key-b", 90); err != nil {
		t.Fatalf("key-b independent admission failed: %v", err)
	}

	// 2. Exhaust TPM on key-c while RPM still has burst headroom:
	// First request uses 80/100 token burst and 1/2 request burst.
	if _, err := lim.Allow("key-c", 80); err != nil {
		t.Fatalf("key-c first 80-tok req failed: %v", err)
	}
	// Second request at t=0 asks for 50 tokens: RPM fits (2/2), TPM overflows by 30 tokens.
	// At 600 TPM (10 tok/s), 30 tokens takes exactly 3s to drain -> Retry-After = 3.
	dec, err = lim.Allow("key-c", 50)
	if err == nil || dec.LimitedBy != "tpm" || dec.RetryAfter != 3*time.Second || dec.RetryAfterSeconds != 3 {
		t.Fatalf("TPM-bound check = (%+v, %v), want LimitedBy=tpm RetryAfter=3s RetryAfterSeconds=3", dec, err)
	}
	// Crucially, the TPM-rejected request must NOT have consumed key-c's 2nd RPM burst slot:
	// a 20-token request at t=0 fits both RPM (2/2) and TPM (80+20 = 100/100)!
	if _, err := lim.Allow("key-c", 20); err != nil {
		t.Fatalf("key-c 20-tok req should succeed because prior TPM refusal did not charge RPM: %v", err)
	}

	// 3. When both RPM and TPM are exceeded simultaneously, RetryAfter takes max(rpmWait, tpmWait).
	// At t=0 on key-c, reqLevel = 2/2 (needs 0.5s for 1 req) and tokLevel = 100/100 (needs 4s for 40 tok).
	dec, err = lim.Allow("key-c", 40)
	if err == nil || dec.LimitedBy != "rpm+tpm" || dec.RetryAfter != 4*time.Second || dec.RetryAfterSeconds != 4 {
		t.Fatalf("dual-axis check = (%+v, %v), want LimitedBy=rpm+tpm RetryAfter=4s", dec, err)
	}
	// Advancing the exact reported RetryAfter (4s) lets the retried 40-token request succeed.
	clk.advance(dec.RetryAfter)
	if _, err := lim.Allow("key-c", 40); err != nil {
		t.Fatalf("retry after exact RetryAfter (%v) failed: %v", dec.RetryAfter, err)
	}
}

// TestRateLimitRetryAfterHeaderAndHTTP429 exercises the live gateway HTTP surface
// (/v1/chat/completions) with authenticated per-key principals, proving over-budget
// calls return 429 + Retry-After header and recover once Retry-After elapses.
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

	// 20 RPM => 1 request per 3 seconds, burst 2.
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

	// principal-heavy consumes its 2-request burst.
	for i := 0; i < 2; i++ {
		resp, body := sendChat("key-heavy")
		if resp.StatusCode != http.StatusOK {
			t.Fatalf("principal-heavy burst %d status=%d, want 200: %s", i+1, resp.StatusCode, body)
		}
	}

	// 3rd request at t=0 returns HTTP 429 with computable Retry-After: 3.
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

	// Meanwhile principal-peer succeeds unimpeded.
	peerResp, peerBody := sendChat("key-peer")
	if peerResp.StatusCode != http.StatusOK {
		t.Fatalf("principal-peer status=%d, want 200: %s", peerResp.StatusCode, peerBody)
	}

	// Honoring Retry-After (advancing 3s) lets principal-heavy succeed again.
	clk.advance(time.Duration(raSec) * time.Second)
	retryResp, retryBody := sendChat("key-heavy")
	if retryResp.StatusCode != http.StatusOK {
		t.Fatalf("post-Retry-After status=%d, want 200: %s", retryResp.StatusCode, retryBody)
	}
	if got := upstreamHits.Load(); got != 4 {
		t.Fatalf("upstream hits=%d, want 4 (shed 429 never hit upstream)", got)
	}
}

// TestRateLimitWFQFairShareUnderContention proves work-conserving weighted fair queueing
// allocates admission slots in proportion to principal weights and prevents an idle
// principal from hoarding historical credit.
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

	// Occupy the single active slot so subsequent arrivals contend in the queue.
	seedLease, err := sched.Acquire(context.Background(), FairQueueRequest{Principal: "seed", Tokens: 1})
	if err != nil {
		t.Fatalf("seed acquire failed: %v", err)
	}

	// Stage 12 requests per principal into the contended queue (36 total).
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

	// Collect completions in exact promotion order, releasing each promoted lease to drive
	// the next work-conserving promotion step.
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

	// Release the seed slot: work conservation immediately promotes the first waiter,
	// and each release promotes the next until all 36 complete.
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

	// Inspect the first 12 admissions (while all three principals still have ample backlog):
	// weights 3:2:1 over 12 admissions should yield 6 gold, 4 silver, 2 bronze.
	counts := map[string]int{}
	for _, p := range order[:12] {
		counts[p]++
	}
	if counts["gold"] != 6 || counts["silver"] != 4 || counts["bronze"] != 2 {
		t.Fatalf("first 12 WFQ admissions = %v (order=%v), want gold=6 silver=4 bronze=2", counts, order[:12])
	}

	// Verify an idle principal ("latecomer" with weight 1) arriving after virtualTime advanced
	// cannot hoard credit to starve active principals: its virtual start clamps to virtualTime.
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
	// Gold (w=3, F=V+0.33) must be admitted first ahead of latecomer's 4-item burst (w=1, F=V+1..V+4).
	if len(wave2Order) == 0 || wave2Order[0] != "gold" {
		t.Fatalf("latecomer hoarded credit or starved gold: wave2Order=%v", wave2Order)
	}
}

// TestRateLimitAgingPreventsStarvationBoundedWait is the explicit starvation witness:
// a low-weight, larger-cost principal contending against an unending flood of high-weight
// tiny requests makes progress within a strictly bounded wait when aging is enabled,
// whereas disabling aging leaves it waiting behind the entire flood.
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

		// Enqueue one heavier request for starved-low (cost 20, weight 1 => initial F = 20)
		// alongside a continuous flood of 40 tiny requests from flood-high (cost 1, weight 20 => F = 0.05, 0.10, ...).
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

	// Without aging, F_starved = 20 while 40 flood items only reach F = 40 * 0.05 = 2.0,
	// so starved-low is pushed all the way to last place (41st)!
	if unagedPos != 41 {
		t.Fatalf("unaged position = %d, want 41 (starved behind all 40 flood items)", unagedPos)
	}
	// With aging (AgingRounds=2), starved-low overtakes the flood in bounded rounds (<= 20).
	if agedPos <= 0 || agedPos > 20 {
		t.Fatalf("aged position = %d, want bounded wait <= 20 (vs unaged 41)", agedPos)
	}
}

// TestRateLimitPreemptionAgainstHeavierPrincipal verifies all preemption paths:
// 1. High-weight principal preempts a full queue hogged by a heavier principal (shedding the hog's tail with 429 + Retry-After).
// 2. High-weight or aged principal preempts an active Preemptable lease held by a heavier principal to make immediate progress.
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

		// "heavy" fills all 3 waiting queue slots.
		var heavyTickets []*FairQueueTicket
		for i := 0; i < 3; i++ {
			tk, err := sched.Submit(FairQueueRequest{Principal: "heavy", Tokens: 50})
			if err != nil {
				t.Fatalf("heavy queue slot %d failed: %v", i+1, err)
			}
			heavyTickets = append(heavyTickets, tk)
		}

		// Now "vip" arrives while queue is at MaxQueueDepth (3/3): preemption evicts heavy's tail waiter
		// and admits "vip" at the head of the queue!
		vipTicket, err := sched.Submit(FairQueueRequest{Principal: "vip", Tokens: 10})
		if err != nil {
			t.Fatalf("vip submit should preempt heavy's queued tail instead of failing: %v", err)
		}

		// The evicted tail waiter (heavyTickets[2]) wakes immediately with a 429 PrincipalRateLimitError + Retry-After=2.
		ctxShort, cancel := context.WithTimeout(context.Background(), time.Second)
		defer cancel()
		_, evictedErr := heavyTickets[2].Wait(ctxShort)
		var rlErr *PrincipalRateLimitError
		if !errors.As(evictedErr, &rlErr) || rlErr.LimitedBy != "preempted" || rlErr.RetryAfterHeader() != "2" {
			t.Fatalf("evicted heavy tail err = %v, want *PrincipalRateLimitError LimitedBy=preempted Retry-After=2", evictedErr)
		}

		// Releasing active promotes vip FIRST ahead of heavy's remaining queued items!
		active.Release()
		vipLease, err := vipTicket.Wait(ctxShort)
		if err != nil || vipLease == nil {
			t.Fatalf("vip did not promote first after preemption: (%v, %v)", vipLease, err)
		}
		vipLease.Release()

		// Drain remaining 2 heavy waiters cleanly.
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

		// "heavy" occupies both slots (2 * 50 = 100 tokens) with Preemptable leases.
		h1, err := sched.Acquire(context.Background(), FairQueueRequest{Principal: "heavy", Tokens: 50, Preemptable: true})
		if err != nil {
			t.Fatal(err)
		}
		h2, err := sched.Acquire(context.Background(), FairQueueRequest{Principal: "heavy", Tokens: 50, Preemptable: true})
		if err != nil {
			t.Fatal(err)
		}

		// High-weight "vip" arrives needing 40 tokens: immediately preempts h2 (newest hog slot) and promotes!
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

		// Now equal-weight "peer" (weight 1) arrives while h1 (weight 1, non-hog now since count=1) + vip (weight 8) fill both slots.
		// Initially peer queues without preempting equal-weight h1; once clk advances by AgingInterval (100ms),
		// peer becomes aged (agedSteps=1, effWeight=2 > 1) and preempts h1 on the next promotion check!
		peerTicket, err := sched.Submit(FairQueueRequest{Principal: "peer", Tokens: 30})
		if err != nil {
			t.Fatal(err)
		}
		if h1.IsPreempted() {
			t.Fatal("un-aged equal-weight peer should not have preempted h1 at t=0")
		}
		clk.advance(150 * time.Millisecond)
		// Trigger scheduler promotion (e.g. vip releases or another check runs); verify aged peer preempts if still needed.
		// Keep slots full first by replacing vip with non-preemptable vip2? Easier: call promote via releasing a no-op or checking vip release:
		// Wait: to prove AGED preemption specifically while vip stays running, submit a tiny probe that triggers promoteLocked!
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

// TestRateLimitGatewayRefundOnDownstreamRefusalAndConcurrency verifies beginServedAdmission
// refunds the leaky-bucket budget when a downstream gate refuses, and stays race-free
// under concurrent multi-principal traffic.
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

	// Attach a saturated downstream provider token window so beginServedAdmission fails AFTER PrincipalRateLimiter admits.
	shared := NewTokenRateGate(TokenRatePolicy{Caps: ratelimit.TokenCaps{MaxTotalTokens: 5}})
	srv.SetTokenRateGate(shared)

	ctxA := WithPrincipal(context.Background(), "tenant-refund")
	turn := servedSessionTurn{traceID: "refund-trace", maxTokens: 16}
	msgs := []agent.Message{{Role: "user", Content: "hello world"}}
	_, err := srv.beginServedAdmission(ctxA, turn, msgs, nil, 16)
	if err == nil {
		t.Fatal("expected downstream shared TokenRateGate refusal")
	}

	// Detach the downstream blocker: because the earlier refusal refunded tenant-refund's 1-request burst,
	// tenant-refund must be admitted immediately at the same frozen clock timestamp!
	srv.SetTokenRateGate(nil)
	lease, err := srv.beginServedAdmission(ctxA, turn, msgs, nil, 16)
	if err != nil || lease == nil {
		t.Fatalf("expected refunded burst to admit immediately, got (%v, %v)", lease, err)
	}
	lease.Release()

	// Concurrent multi-principal stress across 8 principals.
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
