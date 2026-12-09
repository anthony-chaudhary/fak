package agent

import (
	"context"
	"errors"
	"fmt"
	"os"
	"os/exec"
	"sync"
	"testing"
	"time"

	"github.com/anthony-chaudhary/fak/internal/compute"
	"github.com/anthony-chaudhary/fak/internal/metalgemm"
	"github.com/anthony-chaudhary/fak/internal/model"
)

func TestCoalescedMetalStallReturnsRequestError(t *testing.T) {
	if os.Getenv("FAK_TEST_COALESCED_METAL_STALL_HELPER") == "1" {
		cfg := tinyConcurrencyConfig()
		cfg.EOSTokenID = -1
		cfg.LayerTypes = []string{"linear_attention"}
		cfg.LinearConvKernelDim = 3
		cfg.LinearKeyHeadDim = 8
		cfg.LinearNumKeyHeads = 2
		cfg.LinearValueHeadDim = 8
		cfg.LinearNumValueHeads = 4
		m := model.NewSynthetic(cfg)
		m.Quantize()
		p := NewInKernelPlanner(m, loadProbeTok(t), "synthetic-metal-stall", true, nil, false)
		p.maxNew, p.batchDecode, p.metal = 1, true, true
		p.coalesceReadyHook = func() {}
		var batchCalls int
		p.coalesceBatchHook = func(int) {
			batchCalls++
			panic(fmt.Errorf("decode cohort: %w", metalgemm.MetalCommandBufferStallError{
				Operation: "graph finish", WaitedMilliseconds: 10_001, LimitMilliseconds: 10_000,
			}))
		}
		comp, err := p.Complete(context.Background(), []Message{{Role: RoleUser, Content: "stall"}}, nil)
		if comp != nil || err == nil {
			t.Fatalf("Complete = (%#v, %v), want nil typed stall", comp, err)
		}
		var stall metalgemm.MetalCommandBufferStallError
		if !errors.As(err, &stall) {
			t.Fatalf("Complete error = %T %v, want MetalCommandBufferStallError", err, err)
		}
		if batchCalls != 1 {
			t.Fatalf("decode cohort calls = %d, want 1 (no retry)", batchCalls)
		}
		return
	}
	cmd := exec.Command(os.Args[0], "-test.run=^TestCoalescedMetalStallReturnsRequestError$", "-test.v")
	cmd.Env = append(os.Environ(), "FAK_TEST_COALESCED_METAL_STALL_HELPER=1")
	out, err := cmd.CombinedOutput()
	if err != nil {
		t.Fatalf("coalesced Metal stall killed the worker process instead of returning a request error: %v\n%s", err, out)
	}
}

func TestInKernelPlannerCoalescesConcurrentQwenTurns(t *testing.T) {
	// The probe-replaced forward and the "shared work executed" receipt
	// assertions assume every cohort step takes the batched driver; disable the
	// adaptive batched->serial governor so driver selection stays out of this
	// mechanical witness.
	t.Setenv(batchStepHealthEnv, "0")
	restoreProbe := installQwenSharedReceiptProbeForTest(func(bs *model.BatchSession, ids []int, active []bool) ([][]float32, int, int64, bool) {
		out := make([][]float32, len(ids))
		lanes := 0
		for i, on := range active {
			if !on {
				continue
			}
			out[i] = bs.Seqs[i].Step(ids[i])
			lanes++
		}
		if lanes < 2 {
			return out, 0, 0, true
		}
		return out, 1, int64(lanes), true
	})
	defer restoreProbe()
	cfg := tinyConcurrencyConfig()
	cfg.EOSTokenID = -1
	cfg.LayerTypes = []string{"linear_attention"}
	cfg.LinearConvKernelDim = 3
	cfg.LinearKeyHeadDim = 8
	cfg.LinearNumKeyHeads = 2
	cfg.LinearValueHeadDim = 8
	cfg.LinearNumValueHeads = 4
	newPlanner := func(enabled bool) *InKernelPlanner {
		m := model.NewSynthetic(cfg)
		m.Quantize()
		p := NewInKernelPlanner(m, loadProbeTok(t), "synthetic-qwen-coalesce", true, nil, false)
		p.maxNew = 6
		p.batchDecode = enabled
		// Synthetic tests install a shared-panel hook; production additionally gates on Metal.
		p.metal = enabled
		return p
	}
	messages := [][]Message{
		{{Role: RoleUser, Content: "alpha"}},
		{{Role: RoleUser, Content: "beta"}},
	}
	serial := newPlanner(false)
	refs := make([]*Completion, len(messages))
	for i := range messages {
		var err error
		refs[i], err = serial.Complete(context.Background(), messages[i], nil)
		if err != nil {
			t.Fatalf("serial[%d]: %v", i, err)
		}
	}

	p := newPlanner(true)
	ready := make(chan struct{})
	var readyOnce sync.Once
	p.coalesceReadyHook = func() { <-ready }
	var mu sync.Mutex
	var batches []int
	p.coalesceBatchHook = func(n int) { mu.Lock(); batches = append(batches, n); mu.Unlock() }
	var sharedPanels int
	var sharedMACs int64
	p.coalesceSharedHook = func(panels int, macs int64) {
		mu.Lock()
		sharedPanels += panels
		sharedMACs += macs
		mu.Unlock()
	}
	type answer struct {
		c   *Completion
		err error
	}
	answers := make([]answer, len(messages))
	var wg sync.WaitGroup
	for i := range messages {
		wg.Add(1)
		go func(i int) {
			defer wg.Done()
			answers[i].c, answers[i].err = p.Complete(context.Background(), messages[i], nil)
		}(i)
	}
	for {
		p.coalesceMu.Lock()
		n := len(p.coalesceReady)
		p.coalesceMu.Unlock()
		if n == 2 {
			break
		}
	}
	readyOnce.Do(func() { close(ready) })
	wg.Wait()
	var cohortID uint64
	for i := range answers {
		if answers[i].c == nil || answers[i].c.InKernelBatch == nil {
			t.Fatalf("coalesced[%d] missing batch receipt", i)
		}
		r := answers[i].c.InKernelBatch
		if r.CohortSize != len(messages) || r.SharedPanels == 0 || r.SharedMACs == 0 || r.SessionCloses != uint32(len(messages)) {
			t.Fatalf("coalesced[%d] receipt=%+v", i, r)
		}
		if cohortID == 0 {
			cohortID = r.CohortID
		} else if r.CohortID != cohortID {
			t.Fatalf("coalesced receipts identify different cohorts: %d != %d", r.CohortID, cohortID)
		}
	}
	for i := range answers {
		if answers[i].err != nil {
			t.Fatalf("coalesced[%d]: %v", i, answers[i].err)
		}
		if answers[i].c.Message.Content != refs[i].Message.Content || answers[i].c.FinishReason != refs[i].FinishReason {
			t.Fatalf("coalesced[%d]=%q/%s, serial=%q/%s", i, answers[i].c.Message.Content, answers[i].c.FinishReason, refs[i].Message.Content, refs[i].FinishReason)
		}
	}
	mu.Lock()
	observed := append([]int(nil), batches...)
	mu.Unlock()
	if len(observed) == 0 || observed[0] < 2 {
		t.Fatalf("observed batches %v, want a forward with B>=2", observed)
	}
	if sharedPanels == 0 || sharedMACs == 0 {
		t.Fatalf("B>=2 was admitted but no shared model work executed: panels=%d macs=%d", sharedPanels, sharedMACs)
	}

	// Cancellation is request-scoped: a canceled ready lane retires while its peer
	// retains the serial output and finish reason.
	p = newPlanner(true)
	ready = make(chan struct{})
	p.coalesceReadyHook = func() { <-ready }
	ctx, cancel := context.WithCancel(context.Background())
	answers = make([]answer, 2)
	wg = sync.WaitGroup{}
	wg.Add(2)
	go func() { defer wg.Done(); answers[0].c, answers[0].err = p.Complete(ctx, messages[0], nil) }()
	go func() {
		defer wg.Done()
		answers[1].c, answers[1].err = p.Complete(context.Background(), messages[1], nil)
	}()
	for {
		p.coalesceMu.Lock()
		n := len(p.coalesceReady)
		p.coalesceMu.Unlock()
		if n == 2 {
			break
		}
	}
	cancel()
	close(ready)
	wg.Wait()
	if !errors.Is(answers[0].err, context.Canceled) {
		t.Fatalf("canceled lane err=%v", answers[0].err)
	}
	if answers[1].err != nil || answers[1].c.Message.Content != refs[1].Message.Content || answers[1].c.FinishReason != refs[1].FinishReason {
		t.Fatalf("peer changed: %#v err=%v", answers[1].c, answers[1].err)
	}

	// Singleton uses the same coordinator at B=1; default-off bypasses it.
	p = newPlanner(true)
	p.coalesceReadyHook = func() {}
	batches = nil
	p.coalesceBatchHook = func(n int) { batches = append(batches, n) }
	one, err := p.Complete(context.Background(), messages[0], nil)
	if err != nil || one.Message.Content != refs[0].Message.Content || len(batches) != 1 || batches[0] != 1 {
		t.Fatalf("singleton=%#v err=%v batches=%v", one, err, batches)
	}
	off := newPlanner(false)
	off.coalesceBatchHook = func(int) { t.Fatal("default-off entered coordinator") }
	got, err := off.Complete(context.Background(), messages[0], nil)
	if err != nil || got.Message.Content != refs[0].Message.Content {
		t.Fatalf("default-off=%#v err=%v", got, err)
	}
}

func TestCoalescedDecodeDoesNotReplayAfterAcceptedPass(t *testing.T) {
	var calls int
	restoreProbe := installQwenSharedReceiptProbeForTest(func(*model.BatchSession, []int, []bool) ([][]float32, int, int64, bool) {
		calls++
		return nil, 0, 0, true
	})
	defer restoreProbe()

	req := &inKernelCoalesceRequest{}
	req.decodePass.Store(1) // one cohort pass was already accepted and may have mutated state
	ln := &decodeLane{s: model.NewSynthetic(tinyConcurrencyConfig()).NewSession()}
	ctx := context.WithValue(context.Background(), inKernelCoalesceContextKey{}, req)
	coordinated, err := coalescedDecode(ctx, ln)
	if !coordinated || err != nil {
		t.Fatalf("coordinated=%v err=%v", coordinated, err)
	}
	if calls != 0 {
		t.Fatalf("accepted coordinated pass replayed %d model forwards", calls)
	}
	if got := req.decodePass.Load(); got != 2 {
		t.Fatalf("decode pass count=%d, want 2 attempts with only the first executed", got)
	}
}

type plainDeviceStubBackend struct{ compute.Backend }

type genericDenseBatchStubBackend struct {
	compute.Backend
	supported bool
}

func (b *genericDenseBatchStubBackend) DenseDecodeBatchSupported() bool { return b.supported }

// fak-test:runtime fast est=200ms lane=default
func TestInKernelDecodeCohortScalesBeyondEightToSixtyFour(t *testing.T) {
	if inKernelDecodeCohortMax != 64 {
		t.Fatalf("inKernelDecodeCohortMax=%d, want 64", inKernelDecodeCohortMax)
	}

	t.Run("hybrid-width-16", func(t *testing.T) {
		t.Setenv(batchStepHealthEnv, "0")
		restoreProbe := installQwenSharedReceiptProbeForTest(func(bs *model.BatchSession, ids []int, active []bool) ([][]float32, int, int64, bool) {
			out := make([][]float32, len(ids))
			lanes := 0
			for i, on := range active {
				if !on {
					continue
				}
				out[i] = bs.Seqs[i].Step(ids[i])
				lanes++
			}
			if lanes < 2 {
				return out, 0, 0, true
			}
			return out, 1, int64(lanes), true
		})
		defer restoreProbe()

		cfg := tinyConcurrencyConfig()
		cfg.EOSTokenID = -1
		cfg.LayerTypes = []string{"linear_attention"}
		cfg.LinearConvKernelDim = 3
		cfg.LinearKeyHeadDim = 8
		cfg.LinearNumKeyHeads = 2
		cfg.LinearValueHeadDim = 8
		cfg.LinearNumValueHeads = 4
		tok := loadProbeTok(t)

		const width = 16
		serialModel := model.NewSynthetic(cfg)
		serialModel.Quantize()
		serial := NewInKernelPlanner(serialModel, tok, "synthetic-hybrid-16-serial", true, nil, false)
		serial.maxNew = 2
		ref, err := serial.Complete(context.Background(), []Message{{Role: RoleUser, Content: "batch16"}}, nil)
		if err != nil {
			t.Fatalf("serial: %v", err)
		}

		m := model.NewSynthetic(cfg)
		m.Quantize()
		p := NewInKernelPlanner(m, tok, "synthetic-hybrid-16", true, nil, false)
		p.maxNew = 2
		p.batchDecode = true
		p.metal = true
		released := make(chan struct{})
		restoreHook := p.SetCoalesceReadyHookForTest(func() { <-released })
		defer restoreHook()
		var mu sync.Mutex
		var widths []int
		p.coalesceBatchHook = func(n int) {
			mu.Lock()
			widths = append(widths, n)
			mu.Unlock()
		}

		comps := make([]*Completion, width)
		errs := make([]error, width)
		var wg sync.WaitGroup
		for i := 0; i < width; i++ {
			wg.Add(1)
			go func(idx int) {
				defer wg.Done()
				comps[idx], errs[idx] = p.Complete(context.Background(), []Message{{Role: RoleUser, Content: "batch16"}}, nil)
			}(i)
		}
		deadline := time.Now().Add(5 * time.Second)
		for time.Now().Before(deadline) {
			if p.CoalesceReadyLenForTest() == width {
				break
			}
			time.Sleep(time.Millisecond)
		}
		if ready := p.CoalesceReadyLenForTest(); ready != width {
			close(released)
			t.Fatalf("ready=%d, want %d", ready, width)
		}
		close(released)
		wg.Wait()

		for i := 0; i < width; i++ {
			if errs[i] != nil {
				t.Fatalf("lane[%d] err=%v", i, errs[i])
			}
			if comps[i].Message.Content != ref.Message.Content {
				t.Fatalf("lane[%d]=%q, want %q", i, comps[i].Message.Content, ref.Message.Content)
			}
			if comps[i].InKernelBatch == nil || comps[i].InKernelBatch.CohortSize != width {
				t.Fatalf("lane[%d] receipt=%+v, want CohortSize=%d", i, comps[i].InKernelBatch, width)
			}
		}
		if len(widths) != 1 || widths[0] != width {
			t.Fatalf("widths=%v, want [%d]", widths, width)
		}
	})

	t.Run("dense-width-64-and-spill-65", func(t *testing.T) {
		cfg := tinyConcurrencyConfig()
		cfg.EOSTokenID = -1
		m := model.NewSynthetic(cfg)
		m.Quantize()
		p := NewInKernelPlannerWithConfig(m, loadProbeTok(t), "synthetic-dense-64", true, nil, false, InKernelPlannerConfig{
			BatchDecode:          true,
			CoalesceGenericDense: true,
		})
		if !p.coalescesGenericDenseDecode() {
			t.Fatal("coalescesGenericDenseDecode=false for PreNorm dense config")
		}
		released := make(chan struct{})
		restoreHook := p.SetCoalesceReadyHookForTest(func() { <-released })
		defer restoreHook()

		const total = inKernelDecodeCohortMax + 1
		var mu sync.Mutex
		cohortCounts := map[uint64]int{}
		errs := make([]error, total)
		var wg sync.WaitGroup
		stubRun := func(context.Context) (inKernelGenerateResult, error) {
			return inKernelGenerateResult{}, nil
		}
		for i := 0; i < total; i++ {
			wg.Add(1)
			go func(idx int) {
				defer wg.Done()
				res, err := p.runCoalescedGenerate(context.Background(), stubRun)
				errs[idx] = err
				if err == nil {
					mu.Lock()
					cohortCounts[res.batchReceipt.CohortID]++
					mu.Unlock()
				}
			}(i)
		}
		deadline := time.Now().Add(5 * time.Second)
		for time.Now().Before(deadline) {
			if p.CoalesceReadyLenForTest() == total {
				break
			}
			time.Sleep(time.Millisecond)
		}
		if ready := p.CoalesceReadyLenForTest(); ready != total {
			close(released)
			t.Fatalf("ready=%d, want %d", ready, total)
		}
		close(released)
		wg.Wait()

		for i, err := range errs {
			if err != nil {
				t.Fatalf("req[%d] err=%v", i, err)
			}
		}
		if len(cohortCounts) != 2 {
			t.Fatalf("cohortCounts=%v, want 2 cohorts (64 and 1)", cohortCounts)
		}
		got64, got1 := 0, 0
		for _, count := range cohortCounts {
			switch count {
			case inKernelDecodeCohortMax:
				got64++
			case 1:
				got1++
			default:
				t.Fatalf("unexpected cohort width %d in %v", count, cohortCounts)
			}
		}
		if got64 != 1 || got1 != 1 {
			t.Fatalf("cohortCounts=%v, want one 64-wide and one 1-wide cohort", cohortCounts)
		}
	})
}

// fak-test:runtime fast est=50ms lane=default
func TestCoalescesGenericDenseDecodeBackendCapabilityGate(t *testing.T) {
	cfg := tinyConcurrencyConfig()
	cfg.EOSTokenID = -1
	m := model.NewSynthetic(cfg)
	m.Quantize()

	newPlanner := func(be compute.Backend) *InKernelPlanner {
		return &InKernelPlanner{
			m:                    m,
			backend:              be,
			quant:                true,
			batchDecode:          true,
			coalesceGenericDense: true,
		}
	}

	var typedNil *genericDenseBatchStubBackend
	cases := []struct {
		name    string
		backend compute.Backend
		want    bool
	}{
		{"host-nil-backend", nil, true},
		{"uncapable-device-backend", &plainDeviceStubBackend{}, false},
		{"capable-backend-disabled", &genericDenseBatchStubBackend{supported: false}, false},
		{"capable-backend-enabled", &genericDenseBatchStubBackend{supported: true}, true},
		{"typed-nil-capable-backend", typedNil, false},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			if got := newPlanner(tc.backend).coalescesGenericDenseDecode(); got != tc.want {
				t.Fatalf("coalescesGenericDenseDecode()=%t, want %t", got, tc.want)
			}
		})
	}
}
