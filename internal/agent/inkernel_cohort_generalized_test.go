package agent

import (
	"context"
	"sync"
	"testing"
	"time"

	"github.com/anthony-chaudhary/fak/internal/cohortbatch"
	"github.com/anthony-chaudhary/fak/internal/model"
)

type fakeAgentClock struct {
	mu     sync.Mutex
	now    time.Time
	timers map[*fakeAgentTimer]struct{}
	armed  chan time.Duration
}

type fakeAgentTimer struct {
	at time.Time
	ch chan time.Time
}

func newFakeAgentClock() *fakeAgentClock {
	return &fakeAgentClock{
		now:    time.Unix(1000, 0),
		timers: map[*fakeAgentTimer]struct{}{},
		armed:  make(chan time.Duration, 64),
	}
}

func (c *fakeAgentClock) Now() time.Time {
	c.mu.Lock()
	defer c.mu.Unlock()
	return c.now
}

func (c *fakeAgentClock) After(d time.Duration) (<-chan time.Time, func()) {
	c.mu.Lock()
	t := &fakeAgentTimer{at: c.now.Add(d), ch: make(chan time.Time, 1)}
	c.timers[t] = struct{}{}
	c.mu.Unlock()
	c.armed <- d
	return t.ch, func() {
		c.mu.Lock()
		delete(c.timers, t)
		c.mu.Unlock()
	}
}

func (c *fakeAgentClock) advance(d time.Duration) {
	c.mu.Lock()
	defer c.mu.Unlock()
	c.now = c.now.Add(d)
	for t := range c.timers {
		if !t.at.After(c.now) {
			t.ch <- c.now
			delete(c.timers, t)
		}
	}
}

func (c *fakeAgentClock) waitArmed(t *testing.T) time.Duration {
	t.Helper()
	select {
	case d := <-c.armed:
		return d
	case <-time.After(5 * time.Second):
		t.Fatal("timed out waiting for coalescer timer arm")
		return 0
	}
}

// fak-test:runtime fast est=50ms lane=default
func TestInKernelCoalescerAdaptiveBurstWindow(t *testing.T) {
	cfg := tinyConcurrencyConfig()
	cfg.EOSTokenID = -1
	m := model.NewSynthetic(cfg)
	m.Quantize()

	clk := newFakeAgentClock()
	p := NewInKernelPlannerWithConfig(m, loadProbeTok(t), "synthetic-adaptive-burst", true, nil, false, InKernelPlannerConfig{
		BatchDecode:          true,
		CoalesceGap:          4 * time.Millisecond,
		CoalesceMaxWait:      25 * time.Millisecond,
		CoalesceGenericDense: true,
	})
	p.coalesceClock = clk
	p.maxNew = 4

	var mu sync.Mutex
	var batchWidths []int
	p.coalesceBatchHook = func(n int) {
		mu.Lock()
		batchWidths = append(batchWidths, n)
		mu.Unlock()
	}

	const N = 3
	results := make([]inKernelGenerateResult, N)
	errs := make([]error, N)
	var wg sync.WaitGroup
	stubRun := func(context.Context) (inKernelGenerateResult, error) {
		return inKernelGenerateResult{}, nil
	}

	// Leader arrives first and arms the adaptive gap timer.
	wg.Add(1)
	go func() {
		defer wg.Done()
		results[0], errs[0] = p.runCoalescedGenerate(context.Background(), stubRun)
	}()
	clk.waitArmed(t)

	// Two followers arrive within the 4ms quiet gap, extending the burst window.
	for i := 1; i < N; i++ {
		clk.advance(2 * time.Millisecond)
		wg.Add(1)
		go func(idx int) {
			defer wg.Done()
			results[idx], errs[idx] = p.runCoalescedGenerate(context.Background(), stubRun)
		}(i)
		clk.waitArmed(t)
	}

	// Let the quiet gap expire so all 3 form one cohort.
	clk.advance(4 * time.Millisecond)
	wg.Wait()

	for i, err := range errs {
		if err != nil {
			t.Fatalf("request %d err: %v", i, err)
		}
	}
	if len(batchWidths) != 1 || batchWidths[0] != 0 {
		// stubRun returned without calling coalescedDecode so active=0, but all 3 drained in 1 cohort.
		t.Fatalf("expected 1 cohort drain, got batchWidths=%v", batchWidths)
	}
}

// fak-test:runtime fast est=100ms lane=default
func TestInKernelCoalescerGenericDenseModel(t *testing.T) {
	t.Setenv(batchStepHealthEnv, "0")
	cfg := tinyConcurrencyConfig()
	cfg.EOSTokenID = -1
	m := model.NewSynthetic(cfg)
	m.Quantize()
	tok := loadProbeTok(t)

	serial := NewInKernelPlannerWithConfig(m, tok, "synthetic-dense-serial", false, nil, false, InKernelPlannerConfig{})
	serial.maxNew = 5

	prompts := []string{"alpha", "beta", "gamma", "delta"}
	want := make([]string, len(prompts))
	for i, prompt := range prompts {
		comp, err := serial.Complete(context.Background(), []Message{{Role: RoleUser, Content: prompt}}, nil)
		if err != nil {
			t.Fatalf("serial[%d]: %v", i, err)
		}
		want[i] = comp.Message.Content
	}

	p := NewInKernelPlannerWithConfig(m, tok, "synthetic-dense-coalesced", false, nil, false, InKernelPlannerConfig{
		BatchDecode:          true,
		CoalesceGap:          5 * time.Millisecond,
		CoalesceMaxWait:      20 * time.Millisecond,
		CoalesceGenericDense: true,
	})
	p.maxNew = 5
	if !p.coalescesGenericDenseDecode() {
		t.Fatal("expected coalescesGenericDenseDecode() to be true for PreNorm dense model")
	}

	released := make(chan struct{})
	restoreHook := p.SetCoalesceReadyHookForTest(func() { <-released })
	defer restoreHook()

	var mu sync.Mutex
	var batchWidths []int
	p.coalesceBatchHook = func(n int) {
		mu.Lock()
		batchWidths = append(batchWidths, n)
		mu.Unlock()
	}
	var sharedPanels int
	p.coalesceSharedHook = func(panels int, _ int64) {
		sharedPanels += panels
	}

	got := make([]*Completion, len(prompts))
	errs := make([]error, len(prompts))
	var wg sync.WaitGroup
	for i, prompt := range prompts {
		wg.Add(1)
		go func(i int, prompt string) {
			defer wg.Done()
			got[i], errs[i] = p.Complete(context.Background(), []Message{{Role: RoleUser, Content: prompt}}, nil)
		}(i, prompt)
	}

	deadline := time.Now().Add(5 * time.Second)
	for time.Now().Before(deadline) {
		if p.CoalesceReadyLenForTest() == len(prompts) {
			break
		}
		time.Sleep(time.Millisecond)
	}
	if ready := p.CoalesceReadyLenForTest(); ready != len(prompts) {
		close(released)
		t.Fatalf("ready = %d, want %d", ready, len(prompts))
	}
	close(released)
	wg.Wait()

	for i := range prompts {
		if errs[i] != nil {
			t.Fatalf("coalesced[%d]: %v", i, errs[i])
		}
		if got[i].Message.Content != want[i] {
			t.Fatalf("coalesced[%d] = %q, want %q", i, got[i].Message.Content, want[i])
		}
	}
	if len(batchWidths) != 1 || batchWidths[0] != len(prompts) {
		t.Fatalf("batchWidths = %v, want [%d]", batchWidths, len(prompts))
	}
	if sharedPanels <= 0 {
		t.Fatalf("expected sharedPanels > 0 for generic dense cohort, got %d", sharedPanels)
	}
	// Verify AdmissionConfig default export compiles and matches expected bounds.
	if cohortbatch.DefaultGap <= 0 || cohortbatch.DefaultMaxWait <= 0 {
		t.Fatal("invalid cohortbatch default durations")
	}
}
