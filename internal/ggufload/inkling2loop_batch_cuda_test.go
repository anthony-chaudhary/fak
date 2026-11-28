//go:build cuda && cgo

package ggufload

import (
	"context"
	"errors"
	"fmt"
	"os"
	"runtime"
	"strconv"
	"strings"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/compute"
)

// The batched decode gives every sequence the greedy continuation the llama.cpp
// oracle gives its prompt alone, with sequences of different prompt lengths (so
// different positions every step) sharing each step, and two copies of one prompt
// agreeing token for token. The 1946-token passphrase case is left to the
// single-sequence oracle test: its cache would not fit beside the others' on 16 GB.
func TestInkling2CUDABatchDecodeMatchesOracle(t *testing.T) {
	m, be := openInkling2CUDAForTest(t, "")
	defer m.Close()
	var cases = inkling2OracleCases[:0:0]
	for _, c := range inkling2OracleCases {
		if len(c.prompt) < 256 {
			cases = append(cases, c)
		}
	}
	cases = append(cases, cases[0])
	prompts := make([][]int, len(cases))
	n := 0
	for i, c := range cases {
		prompts[i] = c.prompt
		n = max(n, len(c.greedy))
	}
	got, st, err := inkling2BatchGreedy(m, be, prompts, n, 512)
	if err != nil {
		t.Fatal(err)
	}
	t.Logf("C=%d state %.1f MiB; prompt %s; %d decode steps %s = %.2f aggregate tok/s", st.Sequences,
		float64(st.StateBytes)/(1<<20), st.Prompt, st.DecodeSteps, st.Decode, st.AggregateTokensPerSecond())
	ties := 0
	for i, c := range cases {
		at, nearTie, why := inkling2CohortDivergence(c.greedy, c.runnerUp, c.margin, got[i])
		switch {
		case at < 0:
		case nearTie:
			ties++
			t.Logf("sequence %d (%s): NEAR_TIE %s", i, c.name, why)
		default:
			t.Errorf("sequence %d (%s): %s (got %v)", i, c.name, why, got[i][:len(c.greedy)])
		}
	}
	if ties > inkling2OracleMaxNearTies {
		t.Errorf("%d of %d sequences are near ties, more than %d", ties, len(cases), inkling2OracleMaxNearTies)
	}
	last := len(cases) - 1
	for j := range got[0] {
		if got[last][j] != got[0][j] {
			t.Fatalf("two copies of one prompt diverge at token %d: %v vs %v", j, got[0], got[last])
		}
	}
}

// FAK_INKLING2_BATCH=1,2,4,8,12,16 decodes FAK_INKLING2_BENCH (default 64) greedy
// tokens after the capitals prompt in every one of C lockstep sequences, and logs
// the aggregate and per-sequence decode tok/s at each C.
func TestInkling2CUDABatchDecodeBench(t *testing.T) {
	m, be := openInkling2CUDAForTest(t, "FAK_INKLING2_BATCH")
	defer m.Close()
	n := 64
	if v, err := strconv.Atoi(os.Getenv("FAK_INKLING2_BENCH")); err == nil && v > 1 {
		n = v
	}
	ctx := inkling2BatchCtx
	if v, err := strconv.Atoi(os.Getenv("FAK_INKLING2_BATCH_CTX")); err == nil && v > 0 {
		ctx = v
	}
	prompt := inkling2OracleCases[0].prompt
	t.Logf("hparams %+v", m.HP)
	for _, f := range strings.Split(os.Getenv("FAK_INKLING2_BATCH"), ",") {
		c, err := strconv.Atoi(strings.TrimSpace(f))
		if err != nil || c < 1 {
			t.Fatalf("bad batch size %q", f)
		}
		prompts := make([][]int, c)
		for i := range prompts {
			prompts[i] = prompt
		}
		got, st, err := inkling2BatchGreedy(m, be, prompts, n, ctx)
		var refused *Inkling2BatchMemoryError
		if errors.As(err, &refused) {
			t.Logf("inkling2 batch bench: C=%d refused: %v (device %s before the resident)", c, err, inkling2MiB(st.FreeBefore, st.DeviceTotal))
			continue
		}
		if err != nil {
			t.Fatalf("C=%d: %v", c, err)
		}
		t.Logf("inkling2 batch bench: C=%d memory: need %.1f MiB; device %s before the resident, %s after the batch",
			c, float64(st.NeedBytes)/(1<<20), inkling2MiB(st.FreeBefore, st.DeviceTotal), inkling2MiB(st.FreeAfter, st.DeviceTotal))
		same := true
		for i := range got {
			for j := range got[i] {
				same = same && got[i][j] == got[0][j]
			}
		}
		agg := st.AggregateTokensPerSecond()
		t.Logf("inkling2 batch bench: C=%d decode %d steps %s = %.2f aggregate tok/s, %.2f tok/s per sequence, %.3f ms/step; state %.1f MiB; prompt %s; rows identical %v; first tokens %v",
			c, st.DecodeSteps, st.Decode, agg, agg/float64(c), st.Decode.Seconds()*1000/float64(max(st.DecodeSteps, 1)),
			float64(st.StateBytes)/(1<<20), st.Prompt, same, got[0][:min(8, len(got[0]))])
	}
}

// inkling2MiB renders a free/total probe; an unprobed free prints as unknown.
func inkling2MiB(free, total int64) string {
	if free < 0 {
		return fmt.Sprintf("free unknown of %.1f MiB", float64(total)/(1<<20))
	}
	return fmt.Sprintf("%.1f of %.1f MiB free", float64(free)/(1<<20), float64(total)/(1<<20))
}

// inkling2ResidentGreedyMargins is inkling2ResidentGreedy that also returns, per
// greedy step, the scalar runner-up and the top-1 minus top-2 logit gap. The argmax
// kernel softcaps the logits in place before reading them back, so the gap is
// already in logprob nats.
func inkling2ResidentGreedyMargins(m *Inkling2LoopModel, be compute.Backend, prompt []int, n int) (toks, runnerUp []int, margin []float64, err error) {
	if len(prompt) == 0 {
		return nil, nil, nil, fmt.Errorf("inkling2 resident margins: empty prompt")
	}
	s, err := newInkling2Resident(m, be)
	if err != nil {
		return nil, nil, nil, err
	}
	defer s.close()
	// a CUDA stream capture is bound to the OS thread that opened it
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	var next int
	if s.batched {
		next, err = s.prefill(context.Background(), prompt)
	} else {
		for _, tok := range prompt {
			if next, err = s.step(tok); err != nil {
				break
			}
		}
	}
	if err != nil {
		return nil, nil, nil, err
	}
	for i := 0; i < n; i++ {
		logits, err := s.lastLogits()
		if err != nil {
			return nil, nil, nil, err
		}
		top, second := inkling2TopTwo(logits[:s.hp.VocabUnpadded])
		if top != next {
			return nil, nil, nil, fmt.Errorf("step %d: greedy token %d, but the logits' top-1 is %d", i, next, top)
		}
		toks = append(toks, next)
		runnerUp = append(runnerUp, second)
		margin = append(margin, float64(logits[top]-logits[second]))
		if i+1 < n {
			if next, err = s.step(next); err != nil {
				return nil, nil, nil, err
			}
		}
	}
	return toks, runnerUp, margin, nil
}

// inkling2ResidentGapAt runs prompt through the scalar resident session up to
// greedy step at and returns the scalar top-1 token and how many softcapped
// nats candTok sits below it.
func inkling2ResidentGapAt(m *Inkling2LoopModel, be compute.Backend, prompt []int, at, candTok int) (top int, gap float64, err error) {
	s, err := newInkling2Resident(m, be)
	if err != nil {
		return 0, 0, err
	}
	defer s.close()
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	var next int
	if s.batched {
		next, err = s.prefill(context.Background(), prompt)
	} else {
		for _, tok := range prompt {
			if next, err = s.step(tok); err != nil {
				break
			}
		}
	}
	if err != nil {
		return 0, 0, err
	}
	for i := 0; i < at; i++ {
		if next, err = s.step(next); err != nil {
			return 0, 0, err
		}
	}
	logits, err := s.lastLogits()
	if err != nil {
		return 0, 0, err
	}
	top, _ = inkling2TopTwo(logits[:s.hp.VocabUnpadded])
	return top, float64(logits[top] - logits[candTok]), nil
}

// inkling2TopTwo returns the indices of the largest and second-largest entries of v,
// with ties to the lower index as the argmax kernel breaks them.
func inkling2TopTwo(v []float32) (top, second int) {
	top, second = 0, 1
	if v[1] > v[0] {
		top, second = 1, 0
	}
	for i := 2; i < len(v); i++ {
		switch {
		case v[i] > v[top]:
			top, second = i, top
		case v[i] > v[second]:
			second = i
		}
	}
	return top, second
}

// A cohort prefilled as one ragged token stream gives every row the greedy tokens the
// single-sequence resident session gives its prompt alone with the batched prefill.
// The scalar reference is compared up to the first divergence, which must be an
// admissible near tie: the rows legitimately diverge after it. The lockstep prompt path
// runs the prompt through the decode kernels, whose rounding can flip a near-tied greedy
// token, so its divergence is logged, not asserted.
func TestInkling2CUDACohortPrefillMatchesScalar(t *testing.T) {
	m, be := openInkling2CUDAForTest(t, "")
	defer m.Close()
	t.Setenv("FAK_INKLING2_BATCHED_PREFILL", "1")
	var prompts [][]int
	for _, c := range inkling2OracleCases {
		if len(c.prompt) < 256 {
			prompts = append(prompts, c.prompt)
		}
	}
	// eight rows: sixteen rows of fp32 KV at this context do not fit beside the scalar
	// session on a 16 GB card
	for len(prompts) < 8 {
		prompts = append(prompts, inkling2PrefillPrompt(40+7*len(prompts)))
	}
	prompts = prompts[:8]
	const n = 16
	ctx := 0
	for _, pr := range prompts {
		ctx = max(ctx, len(pr)+n)
	}
	ctx = (ctx + inkling2BatchCtxAlign - 1) / inkling2BatchCtxAlign * inkling2BatchCtxAlign
	cohort := func(prefill string) [][]int {
		t.Setenv("FAK_INKLING2_COHORT_PREFILL", prefill)
		got, st, err := inkling2BatchGreedy(m, be, prompts, n, ctx)
		if err != nil {
			t.Fatal(err)
		}
		t.Logf("cohort prefill=%s C=%d prompt %s; %d decode steps %s = %.2f aggregate tok/s", prefill, st.Sequences, st.Prompt,
			st.DecodeSteps, st.Decode, st.AggregateTokensPerSecond())
		return got
	}
	pre, lock := cohort("1"), cohort("0")
	ties := 0
	for i, prompt := range prompts {
		want, runnerUp, margin, err := inkling2ResidentGreedyMargins(m, be, prompt, n)
		if err != nil {
			t.Fatal(err)
		}
		at, nearTie, why := inkling2CohortDivergence(want, runnerUp, margin, pre[i])
		if at >= 0 && !nearTie {
			if top, gap, gerr := inkling2ResidentGapAt(m, be, prompt, at, pre[i][at]); gerr == nil && top == want[at] && gap < inkling2OracleNearTieNats {
				nearTie = true
				why = fmt.Sprintf("%s; scalar gap for %d is %.4f nats", why, pre[i][at], gap)
			}
		}
		switch {
		case at < 0:
			t.Logf("COHORT_VERDICT row %d PASS (%d prompt tokens)", i, len(prompt))
		case nearTie:
			ties++
			t.Logf("COHORT_VERDICT row %d NEAR_TIE (%d prompt tokens) %s", i, len(prompt), why)
		default:
			t.Errorf("COHORT_VERDICT row %d FAIL (%d prompt tokens): %s", i, len(prompt), why)
		}
		for j := range want {
			if lock[i][j] != want[j] {
				t.Logf("row %d: lockstep diverges from scalar at token %d (%d vs %d)", i, j, lock[i][j], want[j])
				break
			}
		}
	}
	if ties > inkling2OracleMaxNearTies {
		t.Errorf("%d of %d rows are near ties, more than %d: the cohort drifts from scalar, not ties", ties, len(prompts), inkling2OracleMaxNearTies)
	}
}

// A cohort whose packed prompts pass 512 tokens forwards a 1024-token chunk under
// FAK_INKLING2_PREFILL_CHUNK=1024, and every row still gets the greedy tokens the
// single-sequence session gives its prompt alone at the same chunk setting.
func TestInkling2CUDAWideCohortPrefillMatchesScalar(t *testing.T) {
	t.Setenv(inkling2PrefillChunkEnv, "1024")
	t.Setenv("FAK_INKLING2_BATCHED_PREFILL", "1")
	t.Setenv("FAK_INKLING2_COHORT_PREFILL", "1")
	m, be := openInkling2CUDAForTest(t, "")
	defer m.Close()
	prompts := [][]int{inkling2PrefillPrompt(700), inkling2PrefillPrompt(600)}
	const n = 16
	longest := len(prompts[0])
	ctx := (longest + n + inkling2BatchCtxAlign - 1) / inkling2BatchCtxAlign * inkling2BatchCtxAlign

	// the state the cohort runs on, built the way inkling2BatchGreedy builds it
	b, err := newInkling2Batch(m, be, len(prompts), ctx, longest)
	if err != nil {
		t.Fatal(err)
	}
	prefillT := b.prefillT
	b.close()
	if prefillT != 1024 {
		t.Fatalf("cohort prefill chunk %d, want 1024: the device refused the wide state", prefillT)
	}
	widest := 0
	for _, segs := range inkling2PrefillChunks([]int{len(prompts[0]), len(prompts[1])}, prefillT) {
		tokens := 0
		for _, sg := range segs {
			tokens += sg.n
		}
		widest = max(widest, tokens)
	}
	if widest != 1024 {
		t.Fatalf("widest cohort forward %d tokens, want 1024", widest)
	}

	got, st, err := inkling2BatchGreedy(m, be, prompts, n, ctx)
	if err != nil {
		t.Fatal(err)
	}
	t.Logf("wide cohort C=%d prompt %s; %d decode steps %s", st.Sequences, st.Prompt, st.DecodeSteps, st.Decode)
	for i, prompt := range prompts {
		want, sst, err := inkling2ResidentGreedy(m, be, prompt, n)
		if err != nil {
			t.Fatal(err)
		}
		if sst.PrefillChunk != len(prompt) {
			t.Fatalf("row %d: scalar reference forwarded %d tokens at once, want %d", i, sst.PrefillChunk, len(prompt))
		}
		for j := range want {
			if got[i][j] != want[j] {
				t.Errorf("row %d (%d prompt tokens): token %d cohort %d, scalar %d", i, len(prompt), j, got[i][j], want[j])
				break
			}
		}
	}
}

// TestInkling2CUDABatchDecodeIdenticalPromptsConverge guards against mixed-chunk
// precision cliffs (small-T GEMM/controller kernel cutoffs) where identical prompts
// split across unequal prefill chunk sizes diverge and cause greedy batch rows to
// break lockstep identity.
func TestInkling2CUDABatchDecodeIdenticalPromptsConverge(t *testing.T) {
	m, be := openInkling2CUDAForTest(t, "")
	defer m.Close()
	prompt := inkling2OracleCases[0].prompt
	const n = 64
	const ctx = 512

	checkCohort := func(t *testing.T, c int) {
		t.Helper()
		prompts := make([][]int, c)
		for i := range prompts {
			prompts[i] = prompt
		}
		got, st, err := inkling2BatchGreedy(m, be, prompts, n, ctx)
		var refused *Inkling2BatchMemoryError
		if errors.As(err, &refused) {
			t.Skipf("C=%d refused for memory: %v", c, err)
		}
		if err != nil {
			t.Fatalf("C=%d: %v", c, err)
		}
		for i := 1; i < len(got); i++ {
			for j := range got[i] {
				if got[i][j] != got[0][j] {
					t.Fatalf("C=%d: row %d diverged from row 0 at step %d (%d vs %d; prefill=%s)",
						c, i, j, got[i][j], got[0][j], st.Prompt)
				}
			}
		}
		t.Logf("C=%d converged across %d steps (prefill=%s, agg=%.2f tok/s)",
			c, st.DecodeSteps, st.Prompt, st.AggregateTokensPerSecond())
	}

	t.Run("default_chunk_C27_30_32", func(t *testing.T) {
		for _, c := range []int{27, 30, 32} {
			checkCohort(t, c)
		}
	})

	t.Run("chunk96_C32", func(t *testing.T) {
		t.Setenv(inkling2PrefillChunkEnv, "96")
		checkCohort(t, 32)
	})
}
