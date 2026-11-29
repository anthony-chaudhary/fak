package model

import (
	"context"
	"errors"
	"math/rand"
	"reflect"
	"sync"
	"testing"
	"time"

	"github.com/anthony-chaudhary/fak/internal/cohortbatch"
)

func cohortSynthCfg() Config {
	return Config{
		HiddenSize:            32,
		NumLayers:             2,
		NumHeads:              4,
		NumKVHeads:            2,
		HeadDim:               8,
		IntermediateSize:      64,
		VocabSize:             128,
		RMSNormEps:            1e-5,
		RopeTheta:             10000,
		MaxPositionEmbeddings: 256,
		TieWordEmbeddings:     true,
		EOSTokenID:            -1,
	}
}

func cohortPrompt(vocab, n int, seed int) []int {
	out := make([]int, n)
	for i := range out {
		out[i] = (i*17 + seed*31 + 3) % vocab
	}
	return out
}

func serialGreedyTokens(m *Model, prompt []int, maxNew int, quant bool) []int {
	s := m.NewSession()
	s.Quant = quant
	defer s.Close()
	logits := s.Prefill(prompt)
	var out []int
	for i := 0; i < maxNew; i++ {
		tok := argmaxF32(logits)
		out = append(out, tok)
		if len(out) >= maxNew {
			break
		}
		logits = s.Step(tok)
	}
	return out
}

func serialSampledTokens(m *Model, prompt []int, maxNew int, seed int64, quant bool) []int {
	s := m.NewSession()
	s.Quant = quant
	defer s.Close()
	rng := rand.New(rand.NewSource(seed))
	logits := s.Prefill(prompt)
	var out []int
	for i := 0; i < maxNew; i++ {
		tok := int(rng.Int31n(int32(len(logits))))
		// Incorporate logits argmax deterministically so logits differences would show up.
		tok = (tok + argmaxF32(logits)) % len(logits)
		out = append(out, tok)
		if len(out) >= maxNew {
			break
		}
		logits = s.Step(tok)
	}
	return out
}

// fak-test:runtime fast est=50ms
func TestCohortEngineBitExactMatchesSerialPreNormF32(t *testing.T) {
	cfg := cohortSynthCfg()
	m := NewSynthetic(cfg)
	ce := NewCohortEngine(m, CohortEngineConfig{
		Admission: cohortbatch.AdmissionConfig{Gap: 15 * time.Millisecond, MaxWait: 50 * time.Millisecond, MaxWidth: 8},
	})
	defer ce.Close()

	const N = 6
	prompts := make([][]int, N)
	maxNew := make([]int, N)
	want := make([][]int, N)
	for i := 0; i < N; i++ {
		prompts[i] = cohortPrompt(cfg.VocabSize, 5+i*2, i+1)
		maxNew[i] = 3 + i
		want[i] = serialGreedyTokens(m, prompts[i], maxNew[i], false)
	}

	got := make([][]int, N)
	gens := make([]CohortGeneration, N)
	errs := make([]error, N)
	var wg sync.WaitGroup
	for i := 0; i < N; i++ {
		wg.Add(1)
		go func(i int) {
			defer wg.Done()
			gens[i], errs[i] = ce.Generate(context.Background(), CohortRequest{
				Prompt:    prompts[i],
				MaxTokens: maxNew[i],
			}, func(tok int) bool {
				got[i] = append(got[i], tok)
				return true
			})
		}(i)
	}
	wg.Wait()

	for i := 0; i < N; i++ {
		if errs[i] != nil {
			t.Fatalf("lane %d err: %v", i, errs[i])
		}
		if !reflect.DeepEqual(got[i], want[i]) {
			t.Fatalf("lane %d tokens = %v, want %v", i, got[i], want[i])
		}
	}
	if st := ce.Stats(); st.PeakWidth < 2 || st.BatchGroups < 1 {
		t.Fatalf("expected coalesced batch execution, got stats=%+v", st)
	}
}

// fak-test:runtime fast est=50ms
func TestCohortEngineMixedGreedyAndSampledCoBatch(t *testing.T) {
	cfg := cohortSynthCfg()
	m := NewSynthetic(cfg)
	ce := NewCohortEngine(m, CohortEngineConfig{
		Admission: cohortbatch.AdmissionConfig{Gap: 15 * time.Millisecond, MaxWait: 50 * time.Millisecond, MaxWidth: 8},
	})
	defer ce.Close()

	p0 := cohortPrompt(cfg.VocabSize, 7, 11)
	p1 := cohortPrompt(cfg.VocabSize, 9, 22)
	p2 := cohortPrompt(cfg.VocabSize, 6, 33)
	want0 := serialGreedyTokens(m, p0, 5, false)
	want1 := serialSampledTokens(m, p1, 6, 42, false)
	want2 := serialSampledTokens(m, p2, 4, 99, false)

	mkSampler := func(seed int64) func([]float32) (int, error) {
		rng := rand.New(rand.NewSource(seed))
		return func(logits []float32) (int, error) {
			tok := int(rng.Int31n(int32(len(logits))))
			return (tok + argmaxF32(logits)) % len(logits), nil
		}
	}

	reqs := []CohortRequest{
		{Prompt: p0, MaxTokens: 5},
		{Prompt: p1, MaxTokens: 6, Sample: mkSampler(42)},
		{Prompt: p2, MaxTokens: 4, Sample: mkSampler(99)},
	}
	got := make([][]int, len(reqs))
	errs := make([]error, len(reqs))
	var wg sync.WaitGroup
	for i, req := range reqs {
		wg.Add(1)
		go func(i int, req CohortRequest) {
			defer wg.Done()
			_, errs[i] = ce.Generate(context.Background(), req, func(tok int) bool {
				got[i] = append(got[i], tok)
				return true
			})
		}(i, req)
	}
	wg.Wait()

	for i, want := range [][]int{want0, want1, want2} {
		if errs[i] != nil {
			t.Fatalf("lane %d err: %v", i, errs[i])
		}
		if !reflect.DeepEqual(got[i], want) {
			t.Fatalf("lane %d = %v, want %v", i, got[i], want)
		}
	}
}

// fak-test:runtime fast est=50ms
func TestCohortEngineDynamicSlotAdmissionAndHoLBackfill(t *testing.T) {
	cfg := cohortSynthCfg()
	m := NewSynthetic(cfg)

	ce := NewCohortEngine(m, CohortEngineConfig{
		Admission:           cohortbatch.AdmissionConfig{Gap: 5 * time.Millisecond, MaxWait: 10 * time.Millisecond, MaxWidth: 4},
		HoLBackfillMax:      1,
		HoLBackfillExplicit: true,
		HeadroomDisabled:    true,
		MaxCohortTokens:     120,
	})
	defer ce.Close()

	// Test dynamic slot admission directly through runBatchAdmitting with a pre-populated queue.
	pShort := cohortPrompt(cfg.VocabSize, 5, 3)
	pLong := cohortPrompt(cfg.VocabSize, 10, 7)
	wantShort := serialGreedyTokens(m, pShort, 3, false)
	wantLong := serialGreedyTokens(m, pLong, 12, false)

	// Initial cohort: 1 short (3 tokens) + 1 long (12 tokens) -> slot opens at step 3.
	// Queued: 1 oversized (110+10=120 > remaining) -> becomes pending, then 2 short (5+3=8) -> 1 backfills!
	mkQ := func(prompt []int, maxNew int, out *[]int) *cohortbatch.QueuedRequest[CohortRequest, CohortGeneration, int] {
		return &cohortbatch.QueuedRequest[CohortRequest, CohortGeneration, int]{
			Ctx:  context.Background(),
			Req:  CohortRequest{Prompt: prompt, MaxTokens: maxNew},
			Sink: cohortbatch.NewRowSink(func(tok int) bool { *out = append(*out, tok); return true }),
			Done: make(chan cohortbatch.RowOutcome[CohortGeneration], 1),
		}
	}
	var g0, g1, gBig, gBackfill []int
	q0 := mkQ(pShort, 3, &g0)
	q1 := mkQ(pLong, 12, &g1)
	qBig := mkQ(cohortPrompt(cfg.VocabSize, 110, 9), 10, &gBig)
	qBackfill := mkQ(pShort, 3, &gBackfill)

	// Stop background worker cleanly before driving Execute synchronously? Or just build an unstarted engine!
	ceSync := &CohortEngine{m: m, contextMax: 256, maxTokens: 120}
	bcfg := cohortbatch.Config[CohortRequest, CohortGeneration, int]{
		Admission:           cohortbatch.AdmissionConfig{MaxWidth: 4},
		HoLBackfillMax:      1,
		HoLBackfillExplicit: true,
		Validate:            ceSync.validateRequest,
		Positions:           func(req CohortRequest, hr int) int { return len(req.Prompt) + req.MaxTokens },
		RunScalar:           ceSync.runScalar,
		RunBatchAdmitting:   ceSync.runBatchAdmitting,
	}
	eng := cohortbatch.NewEngine(bcfg)
	qField := reflect.ValueOf(eng).Elem().FieldByName("queue")
	_ = qField
	// Submit via Execute after enqueuing through Submit? Use RunBatchAdmitting on unstarted CohortEngine by keeping ceSync.
	// Even cleaner: drive ceSync through a small unstarted helper via a separate NewCohortEngine? No, Start() runs Run().
	// Wait: let's test dynamic admission end-to-end by driving ceSync.eng if we construct an unstarted engine!
	// Since eng.queue is unexported in cohortbatch, test dynamic admission by passing Queue in cohortbatch.Config!
	ch := make(chan *cohortbatch.QueuedRequest[CohortRequest, CohortGeneration, int], 8)
	bcfg.Queue = ch
	eng = cohortbatch.NewEngine(bcfg)
	ch <- qBig
	ch <- qBackfill
	eng.Execute([]*cohortbatch.QueuedRequest[CohortRequest, CohortGeneration, int]{q0, q1})

	for name, q := range map[string]*cohortbatch.QueuedRequest[CohortRequest, CohortGeneration, int]{
		"q0": q0, "q1": q1, "qBackfill": qBackfill,
	} {
		if res := <-q.Done; res.Err != nil {
			t.Fatalf("%s err: %v", name, res.Err)
		}
	}
	if !reflect.DeepEqual(g0, wantShort) || !reflect.DeepEqual(g1, wantLong) || !reflect.DeepEqual(gBackfill, wantShort) {
		t.Fatalf("outputs mismatch: g0=%v g1=%v gBackfill=%v", g0, g1, gBackfill)
	}
	if st := eng.Stats(); st.AdmittedRows != 1 || st.HoLBackfills != 1 {
		t.Fatalf("expected 1 admitted HoL backfill, got %+v", st)
	}
	_ = eng.Close()
	if res := <-qBig.Done; !errors.Is(res.Err, cohortbatch.ErrClosed) {
		t.Fatalf("pending qBig drain = %v, want ErrClosed", res.Err)
	}
}

// fak-test:runtime fast est=50ms
func TestCohortEngineQ8QuantizedMatchesSerial(t *testing.T) {
	cfg := cohortSynthCfg()
	m := NewSynthetic(cfg)
	m.Quantize()
	ce := NewCohortEngine(m, CohortEngineConfig{
		Admission: cohortbatch.AdmissionConfig{Gap: 15 * time.Millisecond, MaxWait: 50 * time.Millisecond, MaxWidth: 4},
		Quant:     true,
	})
	defer ce.Close()

	p0 := cohortPrompt(cfg.VocabSize, 6, 5)
	p1 := cohortPrompt(cfg.VocabSize, 8, 9)
	want0 := serialGreedyTokens(m, p0, 4, true)
	want1 := serialGreedyTokens(m, p1, 4, true)

	got := make([][]int, 2)
	errs := make([]error, 2)
	var wg sync.WaitGroup
	for i, p := range [][]int{p0, p1} {
		wg.Add(1)
		go func(i int, p []int) {
			defer wg.Done()
			_, errs[i] = ce.Generate(context.Background(), CohortRequest{Prompt: p, MaxTokens: 4}, func(tok int) bool {
				got[i] = append(got[i], tok)
				return true
			})
		}(i, p)
	}
	wg.Wait()
	if errs[0] != nil || errs[1] != nil {
		t.Fatalf("errs = %v", errs)
	}
	if !reflect.DeepEqual(got[0], want0) || !reflect.DeepEqual(got[1], want1) {
		t.Fatalf("Q8 cohort mismatch: got=%v want=[%v %v]", got, want0, want1)
	}
}

// fak-test:runtime fast est=50ms
func TestCohortEngineMemorySplitAndRefusalHalving(t *testing.T) {
	cfg := cohortSynthCfg()
	m := NewSynthetic(cfg)

	// Force CohortMemoryError by bypassing Split (MaxCohortTokens unset in Split, enforced directly in runBatchAdmitting).
	ce := &CohortEngine{m: m, contextMax: 256, maxTokens: 12}
	eng := cohortbatch.NewEngine(cohortbatch.Config[CohortRequest, CohortGeneration, int]{
		Admission:         cohortbatch.AdmissionConfig{MaxWidth: 8},
		Validate:          ce.validateRequest,
		Positions:         func(req CohortRequest, hr int) int { return len(req.Prompt) + req.MaxTokens },
		RunScalar:         ce.runScalar,
		RunBatchAdmitting: ce.runBatchAdmitting,
		IsMemoryRefusal:   func(err error) bool { return errors.Is(err, ErrCohortMemoryBudget) },
	})
	defer eng.Close()

	// 4 rows each needing 6 positions = 24 > 12 -> halves to 2+2 (each 12 <= 12) and succeeds!
	prompts := [][]int{
		cohortPrompt(cfg.VocabSize, 4, 1),
		cohortPrompt(cfg.VocabSize, 4, 2),
		cohortPrompt(cfg.VocabSize, 4, 3),
		cohortPrompt(cfg.VocabSize, 4, 4),
	}
	got := make([][]int, 4)
	group := make([]*cohortbatch.QueuedRequest[CohortRequest, CohortGeneration, int], 4)
	for i := range prompts {
		idx := i
		group[i] = &cohortbatch.QueuedRequest[CohortRequest, CohortGeneration, int]{
			Ctx:  context.Background(),
			Req:  CohortRequest{Prompt: prompts[i], MaxTokens: 2},
			Sink: cohortbatch.NewRowSink(func(tok int) bool { got[idx] = append(got[idx], tok); return true }),
			Done: make(chan cohortbatch.RowOutcome[CohortGeneration], 1),
		}
	}
	eng.Execute(group)
	for i := range group {
		if res := <-group[i].Done; res.Err != nil {
			t.Fatalf("row %d err: %v", i, res.Err)
		}
		want := serialGreedyTokens(m, prompts[i], 2, false)
		if !reflect.DeepEqual(got[i], want) {
			t.Fatalf("row %d = %v, want %v", i, got[i], want)
		}
	}
	if st := eng.Stats(); st.SplitGroups != 1 || st.BatchGroups != 3 {
		t.Fatalf("expected 1 split into 2 halves (3 batch attempts), got %+v", st)
	}
}

// fak-test:runtime fast est=50ms
func TestCohortEngineCancelAndClose(t *testing.T) {
	cfg := cohortSynthCfg()
	m := NewSynthetic(cfg)
	ce := NewCohortEngine(m, CohortEngineConfig{
		Admission: cohortbatch.AdmissionConfig{Gap: time.Millisecond, MaxWait: 2 * time.Millisecond, MaxWidth: 4},
	})

	ctx, cancel := context.WithCancel(context.Background())
	var count int
	_, err := ce.Generate(ctx, CohortRequest{Prompt: cohortPrompt(cfg.VocabSize, 5, 1), MaxTokens: 10}, func(int) bool {
		count++
		if count == 2 {
			cancel()
		}
		return true
	})
	if !errors.Is(err, context.Canceled) {
		t.Fatalf("cancelled Generate err = %v, want context.Canceled", err)
	}
	if err := ce.Close(); err != nil {
		t.Fatalf("Close: %v", err)
	}
	if _, err := ce.Generate(context.Background(), CohortRequest{Prompt: []int{1, 2}, MaxTokens: 2}, func(int) bool { return true }); !errors.Is(err, cohortbatch.ErrClosed) {
		t.Fatalf("post-Close Generate err = %v, want ErrClosed", err)
	}
}
