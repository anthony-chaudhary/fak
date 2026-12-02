package agent

import (
	"context"
	"errors"
	"sync"
	"testing"
	"time"

	"github.com/anthony-chaudhary/fak/internal/cohortbatch"
	"github.com/anthony-chaudhary/fak/internal/model"
)

// fak-test:runtime fast est=2s lane=default
func TestInKernelGenericDenseCohortEngineProductionAdapter(t *testing.T) {
	t.Setenv(batchStepHealthEnv, "0")
	newModel := func() *model.Model {
		cfg := tinyConcurrencyConfig()
		cfg.EOSTokenID = -1
		m := model.NewSynthetic(cfg)
		m.Quantize()
		return m
	}

	t.Run("default off and unsupported opt-in fail loud", func(t *testing.T) {
		off := NewInKernelPlannerWithConfig(newModel(), loadProbeTok(t), "cohort-engine-off", false, nil, false, InKernelPlannerConfig{})
		defer off.Close()
		if off.genericDenseCohort != nil || off.genericDenseCohortErr != nil {
			t.Fatalf("default-off engine=%v err=%v", off.genericDenseCohort, off.genericDenseCohortErr)
		}

		bad := NewInKernelPlannerWithConfig(newModel(), loadProbeTok(t), "cohort-engine-bad", false, nil, false, InKernelPlannerConfig{CoalesceGenericDense: true, UseModelCohortEngine: true})
		defer bad.Close()
		_, err := bad.Complete(context.Background(), []Message{{Role: RoleUser, Content: "refuse before model work"}}, nil)
		if err == nil || err.Error() != "agent: CoalesceGenericDense requires BatchDecode" {
			t.Fatalf("unsupported opt-in err=%v", err)
		}
	})

	t.Run("opt-in rejects incompatible KV storage", func(t *testing.T) {
		p := NewInKernelPlannerWithConfig(newModel(), loadProbeTok(t), "cohort-engine-kv", false, nil, false, InKernelPlannerConfig{
			BatchDecode: true, CoalesceGenericDense: true, UseModelCohortEngine: true, KVPrecision: model.KVPrecisionQ8_0,
		})
		defer p.Close()
		_, err := p.Complete(context.Background(), []Message{{Role: RoleUser, Content: "keep the requested KV storage"}}, nil)
		if err == nil || err.Error() != "agent: generic dense cohorts require f32 KV storage" {
			t.Fatalf("incompatible KV storage err=%v", err)
		}
	})

	tok := loadProbeTok(t)
	serial := NewInKernelPlannerWithConfig(newModel(), tok, "cohort-engine-serial", false, nil, false, InKernelPlannerConfig{})
	defer serial.Close()
	serial.maxNew = 5

	prompts := []string{"alpha", "beta", "gamma", "delta"}
	seeds := []int64{0, 41, 0, 73}
	temperature := 0.8
	opts := make([][]SampleOpt, len(prompts))
	for i := range prompts {
		if seeds[i] != 0 {
			seed := seeds[i]
			opts[i] = []SampleOpt{WithTemperature(&temperature), WithSeed(&seed)}
		}
	}
	want := make([]*Completion, len(prompts))
	for i := range prompts {
		var err error
		want[i], err = serial.Complete(context.Background(), []Message{{Role: RoleUser, Content: prompts[i]}}, nil, opts[i]...)
		if err != nil {
			t.Fatalf("serial[%d]: %v", i, err)
		}
	}

	p := NewInKernelPlannerWithConfig(newModel(), tok, "cohort-engine-production", false, nil, false, InKernelPlannerConfig{
		BatchDecode:          true,
		CoalesceGenericDense: true,
		UseModelCohortEngine: true,
		CoalesceGap:          15 * time.Millisecond,
		CoalesceMaxWait:      100 * time.Millisecond,
	})
	p.maxNew = 5
	if p.genericDenseCohort == nil || p.genericDenseCohortErr != nil {
		t.Fatalf("production adapter engine=%v err=%v", p.genericDenseCohort, p.genericDenseCohortErr)
	}

	start := make(chan struct{})
	got := make([]*Completion, len(prompts))
	errs := make([]error, len(prompts))
	var wg sync.WaitGroup
	for i := range prompts {
		wg.Add(1)
		go func(i int) {
			defer wg.Done()
			<-start
			got[i], errs[i] = p.Complete(context.Background(), []Message{{Role: RoleUser, Content: prompts[i]}}, nil, opts[i]...)
		}(i)
	}
	close(start)
	wg.Wait()

	for i := range prompts {
		if errs[i] != nil {
			t.Fatalf("cohort[%d]: %v", i, errs[i])
		}
		if got[i].Message.Content != want[i].Message.Content {
			t.Fatalf("cohort[%d] content=%q, want serial %q", i, got[i].Message.Content, want[i].Message.Content)
		}
	}
	if stats := p.genericDenseCohort.Stats(); stats.PeakWidth < 2 || stats.BatchGroups == 0 {
		t.Fatalf("CohortEngine stats=%+v, want a shared production cohort", stats)
	}

	p.Close()
	_, err := p.Complete(context.Background(), []Message{{Role: RoleUser, Content: "after close"}}, nil)
	if !errors.Is(err, cohortbatch.ErrClosed) {
		t.Fatalf("post-Close Complete err=%v, want %v", err, cohortbatch.ErrClosed)
	}
}
