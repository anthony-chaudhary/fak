package ggufload

import (
	"context"
	"reflect"
	"testing"
	"time"

	"github.com/anthony-chaudhary/fak/internal/compute"
)

type fakeInk2VerifyCohort struct {
	*fakeInk2Cohort
	vRowsCalls     []int
	convLogCalls   int
	convCommitHist []int
}

func newFakeInk2VerifyCohort() *fakeInk2VerifyCohort {
	return &fakeInk2VerifyCohort{fakeInk2Cohort: newFakeInk2Cohort()}
}

func (v *fakeInk2VerifyCohort) Ink2PConvLog(x, _, _, hist, logRef, out, resid compute.Ink2Ref, n, _, kn int, _ float32, T int) error {
	v.convLogCalls++
	past := kn - 1
	L := past + T
	hBuf := v.rows(hist)
	lBuf := v.rows(logRef)
	xBuf := v.rows(x)
	oBuf := v.rows(out)
	for c := 0; c < n; c++ {
		copy(lBuf[c*L:c*L+past], hBuf[c*past:(c+1)*past])
		for t := 0; t < T; t++ {
			val := xBuf[t*n+c]
			lBuf[c*L+past+t] = val
			oBuf[t*n+c] = val
			if resid.T.Buf() != nil {
				oBuf[t*n+c] += v.rows(resid)[t*n+c]
			}
		}
		copy(hBuf[c*past:(c+1)*past], lBuf[c*L+T:c*L+T+past])
	}
	return nil
}

func (v *fakeInk2VerifyCohort) Ink2PCombineConvLog(_, _ compute.Ink2Ref, _ int, _, _, _, _, _ compute.Ink2Ref, _, _ int, _ float32, _ int) error {
	return nil
}

func (v *fakeInk2VerifyCohort) Ink2PConvCommit(hist, logRef compute.Ink2Ref, channels, past, L, keep int) error {
	v.convCommitHist = append(v.convCommitHist, keep)
	hBuf := v.rows(hist)
	lBuf := v.rows(logRef)
	for c := 0; c < channels; c++ {
		copy(hBuf[c*past:(c+1)*past], lBuf[c*L+keep:c*L+keep+past])
	}
	return nil
}

func (v *fakeInk2VerifyCohort) Ink2VRows(w compute.Tensor, x, y compute.Ink2Ref, rows int) (bool, error) {
	v.vRowsCalls = append(v.vRowsCalls, rows)
	return true, v.matmul(w, x, y, rows)
}

func (v *fakeInk2VerifyCohort) Ink2VQ8Rows(w compute.Tensor, x, _, _, y compute.Ink2Ref, rows int, _ bool) (bool, error) {
	v.vRowsCalls = append(v.vRowsCalls, rows)
	return true, v.matmul(w, x, y, rows)
}

func (v *fakeInk2VerifyCohort) Ink2VQ8Segs([]compute.Tensor, []compute.Ink2Ref, []compute.Ink2Ref, compute.Ink2Ref, int) (bool, error) {
	return false, nil
}

func (v *fakeInk2VerifyCohort) Ink2VMix(states []compute.Ink2Ref, _ compute.Ink2Ref, nq int, _ []compute.Ink2Ref, _ float32, out compute.Ink2Ref, n, T int) (bool, error) {
	return true, v.Ink2PMix(states, compute.Ink2Ref{}, nq, out, n, T)
}

func (v *fakeInk2VerifyCohort) Ink2PControlMulti(_, _, _, _, _, _, _ []compute.Ink2Ref, _, _, _ int) error {
	return nil
}

func (v *fakeInk2VerifyCohort) Ink2PConvPairLog(_, _, _, _, _, _ []compute.Ink2Ref, _ []float32, _, _, _, _ int) error {
	return nil
}

func (v *fakeInk2VerifyCohort) Ink2VRepeatRows(_, _ compute.Ink2Ref, _, _, _ int) error { return nil }

func (v *fakeInk2VerifyCohort) Ink2PConvCommitDev(_, _, _ compute.Ink2Ref, _, _, _ int) error {
	return nil
}

func (v *fakeInk2VerifyCohort) Ink2PQKVPostDev(_, _, _, _, _, _, _, _, _ compute.Ink2Ref, _ compute.Ink2AttnParams, _, _ int) error {
	return nil
}

func (v *fakeInk2VerifyCohort) Ink2PAttendDev(_, _, _, _, _, _, _, _ compute.Ink2Ref, _ compute.Ink2AttnParams, _, _, _, _ int) error {
	return nil
}

func (v *fakeInk2VerifyCohort) Ink2GraphEndSlot(int) error    { return nil }
func (v *fakeInk2VerifyCohort) Ink2GraphLaunchSlot(int) error { return nil }

type fakeBatchOracleDrafter struct {
	corrupt func(stepIdx int) bool
	kCap    int
}

func (d *fakeBatchOracleDrafter) Draft(history []int, _ int, k int) []int {
	if len(history) == 0 || k <= 0 {
		return nil
	}
	if d.kCap > 0 && k > d.kCap {
		k = d.kCap
	}
	last := history[len(history)-1]
	base := len(history)
	out := make([]int, k)
	for j := 0; j < k; j++ {
		tok := last + j + 1
		if d.corrupt != nil && d.corrupt(base+j) {
			tok += 100
		}
		out[j] = tok
	}
	return out
}

func (*fakeBatchOracleDrafter) Observe([]int, int) error       { return nil }
func (*fakeBatchOracleDrafter) ObserveCost(int, time.Duration) {}
func (*fakeBatchOracleDrafter) NeedsVerifyTap() bool           { return false }

func TestInkling2BatchSpecParity(t *testing.T) {
	t.Run("C2_MixedAcceptRejectAndIndependentPositions", func(t *testing.T) {
		t.Setenv("FAK_INKLING2_COHORT_PREFILL", "1")
		t.Setenv("FAK_INKLING2_BATCH_SPEC", "6")
		d := newFakeInk2VerifyCohort()
		bt := NewInkling2LoopCohorts(fakeInk2CohortModel(), d)
		defer bt.Close()

		bt.batchSpecDrafter = func(row int, _ []int) inkling2BatchRowDrafter {
			if row == 0 {
				return &fakeBatchOracleDrafter{
					kCap:    4,
					corrupt: func(idx int) bool { return idx%5 == 3 },
				}
			}
			return &fakeBatchOracleDrafter{
				kCap:    6,
				corrupt: func(idx int) bool { return idx%7 == 1 || idx%7 == 5 },
			}
		}

		p0 := make([]int, 20)
		for i := range p0 {
			p0[i] = 100 + i
		}
		p1 := make([]int, 5)
		for i := range p1 {
			p1[i] = 500 + i
		}
		prompts := [][]int{p0, p1}
		budgets := []int{32, 28}
		got := make([][]int, 2)
		reqs := make([]Inkling2LoopBatchRequest, 2)
		for i := range reqs {
			i := i
			reqs[i] = Inkling2LoopBatchRequest{
				Prompt:    prompts[i],
				MaxTokens: budgets[i],
				Emit:      func(tok int) bool { got[i] = append(got[i], tok); return true },
			}
		}

		res, err := bt.Generate(reqs)
		if err != nil {
			t.Fatalf("Generate: %v", err)
		}
		st := bt.BatchSpecStats()
		if st.Verifies == 0 || st.Drafted == 0 || st.Accepted == 0 {
			t.Fatalf("expected active batched spec stats, got %+v", st)
		}
		for i := range reqs {
			var want []int
			turn := Inkling2LoopTurn{
				MaxTokens: budgets[i],
				Emit:      func(tok int) bool { want = append(want, tok); return true },
			}
			if _, err := Inkling2LoopSessionDecode(context.Background(), fakeInk2Session{}, prompts[i], &turn); err != nil {
				t.Fatalf("scalar row %d: %v", i, err)
			}
			if !reflect.DeepEqual(got[i], want) {
				t.Fatalf("row %d mismatch:\n got  %v\n want %v", i, got[i], want)
			}
			if res[i].Generated != turn.Generated || res[i].Stopped != turn.Stopped || res[i].Err != nil {
				t.Fatalf("row %d accounting mismatch: got %+v, want generated=%d stopped=%v", i, res[i], turn.Generated, turn.Stopped)
			}
		}
	})

	t.Run("C2_PromptLookupAutoDraft", func(t *testing.T) {
		t.Setenv("FAK_INKLING2_COHORT_PREFILL", "1")
		t.Setenv("FAK_INKLING2_BATCH_SPEC", "4")
		d := newFakeInk2VerifyCohort()
		bt := NewInkling2LoopCohorts(fakeInk2CohortModel(), d)
		defer bt.Close()

		p0 := []int{10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 10, 11, 12}
		p1 := []int{40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 40, 41, 42}
		prompts := [][]int{p0, p1}
		got := make([][]int, 2)
		reqs := []Inkling2LoopBatchRequest{
			{Prompt: p0, MaxTokens: 12, Emit: func(tok int) bool { got[0] = append(got[0], tok); return true }},
			{Prompt: p1, MaxTokens: 12, Emit: func(tok int) bool { got[1] = append(got[1], tok); return true }},
		}

		res, err := bt.Generate(reqs)
		if err != nil {
			t.Fatalf("Generate: %v", err)
		}
		st := bt.BatchSpecStats()
		if st.Verifies == 0 || st.Accepted == 0 {
			t.Fatalf("expected prompt-lookup verifies and accepts, got %+v", st)
		}
		for i := range reqs {
			var want []int
			turn := Inkling2LoopTurn{
				MaxTokens: 12,
				Emit:      func(tok int) bool { want = append(want, tok); return true },
			}
			if _, err := Inkling2LoopSessionDecode(context.Background(), fakeInk2Session{}, prompts[i], &turn); err != nil {
				t.Fatalf("scalar row %d: %v", i, err)
			}
			if !reflect.DeepEqual(got[i], want) || res[i].Generated != turn.Generated {
				t.Fatalf("row %d: got %v (gen=%d), want %v (gen=%d)", i, got[i], res[i].Generated, want, turn.Generated)
			}
		}
	})

	t.Run("C2_StopTokenAndEmitRefusalAndBudgetBoundaries", func(t *testing.T) {
		t.Setenv("FAK_INKLING2_COHORT_PREFILL", "1")
		t.Setenv("FAK_INKLING2_BATCH_SPEC", "4")
		d := newFakeInk2VerifyCohort()
		bt := NewInkling2LoopCohorts(fakeInk2CohortModel(), d)
		defer bt.Close()

		bt.batchSpecDrafter = func(row int, _ []int) inkling2BatchRowDrafter {
			return &fakeBatchOracleDrafter{kCap: 4}
		}

		cases := inkling2ParityCases
		got := make([][]int, len(cases))
		reqs := make([]Inkling2LoopBatchRequest, len(cases))
		for i, c := range cases {
			stop, emit := c.callbacks(&got[i])
			reqs[i] = Inkling2LoopBatchRequest{Prompt: c.prompt, MaxTokens: c.maxNew, Stop: stop, Emit: emit}
		}
		res, err := bt.Generate(reqs)
		if err != nil {
			t.Fatalf("Generate: %v", err)
		}
		for i, c := range cases {
			var want []int
			stop, emit := c.callbacks(&want)
			turn := Inkling2LoopTurn{MaxTokens: c.maxNew, Stop: stop, Emit: emit}
			if _, err := Inkling2LoopSessionDecode(context.Background(), fakeInk2Session{}, c.prompt, &turn); err != nil {
				t.Fatalf("scalar %s: %v", c.name, err)
			}
			if !reflect.DeepEqual(got[i], want) || res[i].Generated != turn.Generated || res[i].Stopped != turn.Stopped || res[i].Err != nil {
				t.Fatalf("%s: batch %v gen=%d stopped=%v err=%v; scalar %v gen=%d stopped=%v",
					c.name, got[i], res[i].Generated, res[i].Stopped, res[i].Err, want, turn.Generated, turn.Stopped)
			}
		}
	})

	t.Run("C2_ContinuousAdmissionResetsRowDrafter", func(t *testing.T) {
		t.Setenv("FAK_INKLING2_COHORT_PREFILL", "1")
		t.Setenv("FAK_NATIVE_LONG_PREFILL_TOKEN_THRESHOLD", "64")
		t.Setenv("FAK_INKLING2_BATCH_SPEC", "4")
		d := newFakeInk2VerifyCohort()
		bt := NewInkling2LoopCohorts(fakeInk2CohortModel(), d)
		defer bt.Close()

		bt.batchSpecDrafter = func(row int, _ []int) inkling2BatchRowDrafter {
			return &fakeBatchOracleDrafter{
				kCap:    4,
				corrupt: func(idx int) bool { return idx%4 == 2 },
			}
		}

		got := make([][]int, 3)
		done2 := false
		var res2 Inkling2LoopBatchResult
		p0 := []int{10, 11, 12, 13, 14}
		p1 := []int{20, 21}
		p2 := []int{70, 71, 72}
		reqs := []Inkling2LoopBatchRequest{
			{Prompt: p0, MaxTokens: 16, Emit: func(tok int) bool { got[0] = append(got[0], tok); return true }},
			{Prompt: p1, MaxTokens: 3, Emit: func(tok int) bool { got[1] = append(got[1], tok); return true }},
		}
		admitted := false
		admit := func(maxPos int) (Inkling2LoopBatchRequest, bool) {
			if admitted {
				return Inkling2LoopBatchRequest{}, false
			}
			admitted = true
			return Inkling2LoopBatchRequest{
				Prompt:    p2,
				MaxTokens: 10,
				Emit:      func(tok int) bool { got[2] = append(got[2], tok); return true },
				Done:      func(r Inkling2LoopBatchResult) { done2 = true; res2 = r },
			}, true
		}

		res, err := bt.GenerateAdmitting(reqs, admit)
		if err != nil {
			t.Fatalf("GenerateAdmitting: %v", err)
		}
		if !done2 || res2.Err != nil {
			t.Fatalf("admitted row done=%v res=%+v", done2, res2)
		}
		allPrompts := [][]int{p0, p1, p2}
		allBudgets := []int{16, 3, 10}
		allRes := []Inkling2LoopBatchResult{res[0], res[1], res2}
		for i := range allPrompts {
			var want []int
			turn := Inkling2LoopTurn{
				MaxTokens: allBudgets[i],
				Emit:      func(tok int) bool { want = append(want, tok); return true },
			}
			if _, err := Inkling2LoopSessionDecode(context.Background(), fakeInk2Session{}, allPrompts[i], &turn); err != nil {
				t.Fatalf("scalar %d: %v", i, err)
			}
			if !reflect.DeepEqual(got[i], want) || allRes[i].Generated != turn.Generated {
				t.Fatalf("row %d: got %v (gen=%d), want %v (gen=%d)", i, got[i], allRes[i].Generated, want, turn.Generated)
			}
		}
	})

	t.Run("C2_ConvHistoryRewindExactness", func(t *testing.T) {
		v := newFakeInk2VerifyCohort()
		const (
			C        = 2
			channels = 4
			kn       = 4
			past     = kn - 1
			T        = 5
			L        = past + T
		)
		histT, err := v.Ink2Alloc(C * channels * past)
		if err != nil {
			t.Fatal(err)
		}
		logT, err := v.Ink2Alloc(C * channels * L)
		if err != nil {
			t.Fatal(err)
		}
		xT, err := v.Ink2Alloc(C * T * channels)
		if err != nil {
			t.Fatal(err)
		}
		outT, err := v.Ink2Alloc(C * T * channels)
		if err != nil {
			t.Fatal(err)
		}

		initHist := make([]float32, C*channels*past)
		for i := range initHist {
			initHist[i] = float32(i + 1)
		}
		if err := v.Ink2Write(compute.Ink2At(histT, 0), initHist); err != nil {
			t.Fatal(err)
		}
		xData := make([]float32, C*T*channels)
		for row := 0; row < C; row++ {
			for tok := 0; tok < T; tok++ {
				for c := 0; c < channels; c++ {
					xData[(row*T+tok)*channels+c] = float32(1000*(row+1) + 10*tok + c)
				}
			}
		}
		if err := v.Ink2Write(compute.Ink2At(xT, 0), xData); err != nil {
			t.Fatal(err)
		}

		for row := 0; row < C; row++ {
			err := v.Ink2PConvLog(
				compute.Ink2At(xT, row*T*channels),
				compute.Ink2Ref{},
				compute.Ink2Ref{},
				compute.Ink2At(histT, row*channels*past),
				compute.Ink2At(logT, row*channels*L),
				compute.Ink2At(outT, row*T*channels),
				compute.Ink2Ref{},
				channels, 1, kn, 1, T,
			)
			if err != nil {
				t.Fatal(err)
			}
		}

		keeps := []int{2, 4}
		for row, keep := range keeps {
			err := v.Ink2PConvCommit(
				compute.Ink2At(histT, row*channels*past),
				compute.Ink2At(logT, row*channels*L),
				channels, past, L, keep,
			)
			if err != nil {
				t.Fatal(err)
			}
		}

		gotHist, err := v.Ink2Read(compute.Ink2At(histT, 0), C*channels*past)
		if err != nil {
			t.Fatal(err)
		}
		for row, keep := range keeps {
			for c := 0; c < channels; c++ {
				seq := make([]float32, 0, past+keep)
				base := row*channels*past + c*past
				seq = append(seq, initHist[base:base+past]...)
				for tok := 0; tok < keep; tok++ {
					seq = append(seq, xData[(row*T+tok)*channels+c])
				}
				want := seq[len(seq)-past:]
				got := gotHist[base : base+past]
				if !reflect.DeepEqual(got, want) {
					t.Fatalf("row %d ch %d rewound hist = %v, want %v", row, c, got, want)
				}
			}
		}
	})

	t.Run("DepthResolutionAndEnvKnobs", func(t *testing.T) {
		env := func(kv map[string]string) func(string) (string, bool) {
			return func(k string) (string, bool) { v, ok := kv[k]; return v, ok }
		}
		lookupSpec := &Inkling2ServeSpec{
			depth: 6,
			kind:  inkling2DraftLookup,
			m:     fakeInk2CohortModel(),
			be:    newFakeInk2VerifyCohort(),
		}
		dflashSpec := &Inkling2ServeSpec{
			depth:   6,
			kind:    inkling2DraftDFlash,
			m:       fakeInk2CohortModel(),
			be:      newFakeInk2VerifyCohort(),
			dflash2: &Inkling2DFlash2Model{},
		}
		dsparkSpec := &Inkling2ServeSpec{
			depth:  5,
			kind:   inkling2DraftDSpark,
			m:      fakeInk2CohortModel(),
			be:     newFakeInk2VerifyCohort(),
			dspark: &Inkling2DSparkModel{},
		}
		// Default-off regression guard: an unset env never enables batch spec,
		// even when an active serveSpec is wired.
		if got := inkling2BatchSpecDepthFrom(env(nil), lookupSpec, false); got != 0 {
			t.Fatalf("default-off guard: unset env with active lookup serveSpec = %d, want 0", got)
		}
		if got := inkling2BatchSpecDepthFrom(env(map[string]string{inkling2BatchSpecEnv: "on"}), lookupSpec, false); got != 6 {
			t.Fatalf("explicit BATCH_SPEC=on with lookup serveSpec = %d, want 6", got)
		}
		if got := inkling2BatchSpecDepthFrom(env(map[string]string{inkling2BatchSpecEnv: "1"}), lookupSpec, false); got != 6 {
			t.Fatalf("explicit BATCH_SPEC=1 with lookup serveSpec = %d, want 6", got)
		}
		if got := inkling2BatchSpecDepthFrom(env(map[string]string{inkling2BatchSpecEnv: "1"}), nil, false); got != 4 {
			t.Fatalf("explicit BATCH_SPEC=1 without serveSpec = %d, want 4", got)
		}
		if got := inkling2BatchSpecDepthFrom(env(nil), dflashSpec, false); got != 0 {
			t.Fatalf("unset env with dflash2 serveSpec = %d, want 0", got)
		}
		if got := inkling2BatchSpecDepthFrom(env(nil), dsparkSpec, false); got != 0 {
			t.Fatalf("unset env with dspark serveSpec = %d, want 0", got)
		}
		if got := inkling2BatchSpecDepthFrom(env(nil), nil, true); got != 4 {
			t.Fatalf("programmatic custom drafter with unset env = %d, want 4", got)
		}
		if got := inkling2BatchSpecDepthFrom(env(map[string]string{inkling2BatchSpecEnv: "0"}), dflashSpec, false); got != 0 {
			t.Fatalf("explicit off with neural serveSpec = %d, want 0", got)
		}
		if got := inkling2BatchSpecDepthFrom(env(map[string]string{inkling2BatchSpecEnv: "8"}), nil, false); got != 8 {
			t.Fatalf("explicit 8 = %d, want 8", got)
		}
		if got := inkling2BatchSpecDepthFrom(env(map[string]string{inkling2BatchSpecEnv: "99"}), nil, false); got != inkling2SpecMaxDraft {
			t.Fatalf("clamped 99 = %d, want %d", got, inkling2SpecMaxDraft)
		}
		if got := inkling2BatchSpecDepthFrom(env(map[string]string{"FAK_INKLING2_SPEC": "5"}), nil, false); got != 0 {
			t.Fatalf("bare FAK_INKLING2_SPEC=5 without neural draft = %d, want 0", got)
		}
		if got := inkling2BatchSpecDepthFrom(env(map[string]string{"FAK_INKLING2_SPEC": "4"}), dsparkSpec, false); got != 5 {
			t.Fatalf("explicit FAK_INKLING2_SPEC=4 with dspark serveSpec = %d, want 5", got)
		}
		if got := inkling2BatchSpecDepthFrom(env(map[string]string{"FAK_INKLING2_SPEC": "4", inkling2BatchSpecEnv: "0"}), dsparkSpec, false); got != 0 {
			t.Fatalf("explicit BATCH_SPEC=0 overrides FAK_INKLING2_SPEC=4 = %d, want 0", got)
		}
		if got := inkling2BatchSpecDepthFrom(env(nil), nil, false); got != 0 {
			t.Fatalf("unset without serveSpec = %d, want 0", got)
		}
	})
}
