package ggufload

import (
	"context"
	"errors"
	"fmt"
	"time"

	"github.com/anthony-chaudhary/fak/internal/model"
)

type SpeculativeDrafter interface {
	Draft(history []int, k int) []int
	Observe(fed []int, keep int) error
}

type SpeculativeTarget interface {
	Step(tok int) (int, error)
	Verify(tokens []int) ([]int, error)
	CommitVerify(total, keep int) error
}

type ForcedSpanCommitter interface {
	CommitForcedSpan(ctx context.Context, prevToken int, forced []int) (next int, batched bool, err error)
}

type SpeculativeLoopConfig struct {
	MaxNew          int
	Depth           int
	PlainUsesVerify bool
	EOS             int
	HasEOS          bool
	Stops           map[int]bool
	Emit            func(tok int) bool
	CostObserver    func(width int, took time.Duration)
}

type SpeculativeLoopStats struct {
	Generated  int
	Verifies   int
	Drafted    int
	Accepted   int
	PlainSteps int
	Stopped    bool
	DraftTime  time.Duration
	VerifyTime time.Duration
}

func RunSpeculativeVerifyLoop(ctx context.Context, cfg SpeculativeLoopConfig, target SpeculativeTarget, drafter SpeculativeDrafter, next int) (SpeculativeLoopStats, error) {
	var st SpeculativeLoopStats
	if target == nil {
		return st, errors.New("spec: nil target")
	}
	if cfg.MaxNew <= 0 {
		return st, nil
	}
	hist := make([]int, 0, min(cfg.MaxNew, 256))
	for st.Generated < cfg.MaxNew {
		if err := ctx.Err(); err != nil {
			return st, err
		}
		if (cfg.HasEOS && next == cfg.EOS) || cfg.Stops[next] {
			st.Stopped = true
			return st, nil
		}
		st.Generated++
		if cfg.Emit != nil && !cfg.Emit(next) {
			if err := ctx.Err(); err != nil {
				return st, err
			}
			st.Stopped = true
			return st, nil
		}
		if st.Generated == cfg.MaxNew {
			return st, nil
		}
		hist = append(hist, next)
		rem := cfg.MaxNew - st.Generated
		k := min(cfg.Depth, rem-1)
		var props []int
		if k > 0 && drafter != nil {
			t0 := time.Now()
			props = drafter.Draft(hist, k)
			st.DraftTime += time.Since(t0)
			if len(props) > k {
				props = props[:k]
			}
		}
		if props == nil && !cfg.PlainUsesVerify {
			prev := next
			t0 := time.Now()
			var err error
			next, err = target.Step(prev)
			took := time.Since(t0)
			st.VerifyTime += took
			if err != nil {
				return st, err
			}
			st.PlainSteps++
			if cfg.CostObserver != nil {
				cfg.CostObserver(1, took)
			}
			if drafter != nil {
				if err := drafter.Observe([]int{prev}, 1); err != nil {
					return st, err
				}
			}
			continue
		}
		fed := make([]int, 1+len(props))
		fed[0] = next
		copy(fed[1:], props)
		t0 := time.Now()
		g, err := target.Verify(fed)
		if err != nil {
			st.VerifyTime += time.Since(t0)
			return st, err
		}
		if len(g) < len(fed) {
			st.VerifyTime += time.Since(t0)
			return st, fmt.Errorf("spec: verify returned %d tokens for %d fed", len(g), len(fed))
		}
		a := 0
		for a < len(props) && props[a] == g[a] {
			a++
		}
		if err := target.CommitVerify(len(fed), a+1); err != nil {
			st.VerifyTime += time.Since(t0)
			return st, err
		}
		took := time.Since(t0)
		st.VerifyTime += took
		st.Verifies++
		st.Drafted += len(props)
		st.Accepted += a
		if cfg.CostObserver != nil {
			cfg.CostObserver(len(fed), took)
		}
		if drafter != nil {
			if err := drafter.Observe(fed, a+1); err != nil {
				return st, err
			}
		}
		for _, tok := range props[:a] {
			if (cfg.HasEOS && tok == cfg.EOS) || cfg.Stops[tok] {
				st.Stopped = true
				return st, nil
			}
			st.Generated++
			if cfg.Emit != nil && !cfg.Emit(tok) {
				if err := ctx.Err(); err != nil {
					return st, err
				}
				st.Stopped = true
				return st, nil
			}
			if st.Generated == cfg.MaxNew {
				return st, nil
			}
			hist = append(hist, tok)
		}
		next = g[a]
	}
	return st, nil
}

type ResidentDrafterAdapter struct {
	Resident *inkling2Resident
	Drafter  inkling2Drafter
}

func (a ResidentDrafterAdapter) Draft(history []int, k int) []int {
	if a.Drafter == nil {
		return nil
	}
	return a.Drafter.Draft(history, k)
}

func (a ResidentDrafterAdapter) Observe(fed []int, keep int) error {
	if a.Drafter == nil {
		return nil
	}
	return a.Drafter.Observe(a.Resident, fed, keep)
}

func NewDFlash2DrafterAdapter(r *inkling2Resident, d *ink2DFlash2Draft) SpeculativeDrafter {
	return ResidentDrafterAdapter{Resident: r, Drafter: inkling2DFlash2Drafter{d: d}}
}

func NewDSparkDrafterAdapter(r *inkling2Resident, d *ink2DeviceDraft) SpeculativeDrafter {
	return ResidentDrafterAdapter{Resident: r, Drafter: inkling2DSparkDrafter{d: d}}
}

type Inkling2SpecSessionAdapter struct {
	Session Inkling2LoopSpecSession
}

func (a Inkling2SpecSessionAdapter) Step(tok int) (int, error) {
	return a.Session.Step(tok)
}

func (a Inkling2SpecSessionAdapter) Verify(tokens []int) ([]int, error) {
	return a.Session.SpecVerify(tokens)
}

func (a Inkling2SpecSessionAdapter) CommitVerify(total, keep int) error {
	return a.Session.SpecCommitVerify(total, keep)
}

func (a Inkling2SpecSessionAdapter) Draft(history []int, k int) []int {
	return a.Session.SpecDraft(history, k)
}

func (a Inkling2SpecSessionAdapter) Observe(fed []int, keep int) error {
	return a.Session.SpecObserve(fed, keep)
}

type ModelDraftVerifierTarget struct {
	Verifier  model.DraftVerifier
	Committed []int
	StepFn    func(tok int) (int, error)
}

func (t *ModelDraftVerifierTarget) Step(tok int) (int, error) {
	if t.StepFn == nil {
		return 0, errors.New("spec: step function not configured")
	}
	next, err := t.StepFn(tok)
	if err == nil {
		t.Committed = append(t.Committed, tok)
	}
	return next, err
}

func (t *ModelDraftVerifierTarget) Verify(tokens []int) ([]int, error) {
	if t.Verifier == nil {
		return nil, errors.New("spec: nil model.DraftVerifier")
	}
	if len(tokens) == 0 {
		return nil, nil
	}
	proposal := model.DraftProposal{
		Tokens: append([]int(nil), tokens[1:]...),
	}
	res, err := t.Verifier.Verify(context.Background(), t.Committed, proposal)
	if err != nil {
		return nil, err
	}
	out := make([]int, len(tokens))
	for i := 0; i < res.NumAccepted && i < len(tokens)-1; i++ {
		out[i] = tokens[i+1]
	}
	if res.NumAccepted < len(out) {
		out[res.NumAccepted] = res.CorrectionToken
	}
	t.Committed = append(t.Committed, tokens[0])
	t.Committed = append(t.Committed, res.AcceptedTokens...)
	return out, nil
}

func (t *ModelDraftVerifierTarget) CommitVerify(total, keep int) error {
	return nil
}

type ForcedVerifyAdapter struct {
	Session Inkling2LoopSession
	Drafter SpeculativeDrafter
	Batched bool
}

func (a *ForcedVerifyAdapter) CommitForcedSpan(ctx context.Context, prevToken int, forced []int) (int, bool, error) {
	if a == nil || a.Session == nil {
		return 0, false, errors.New("spec: nil forced verify session")
	}
	if len(forced) == 0 {
		next, err := a.Session.Step(prevToken)
		if err != nil {
			return 0, false, err
		}
		if a.Drafter != nil {
			if err := a.Drafter.Observe([]int{prevToken}, 1); err != nil {
				return 0, false, err
			}
		}
		return next, false, nil
	}
	batch := make([]int, 1+len(forced))
	batch[0] = prevToken
	copy(batch[1:], forced)
	next, err := a.Session.Prefill(ctx, batch)
	if err != nil {
		return 0, false, err
	}
	if a.Drafter != nil {
		if err := a.Drafter.Observe(batch, len(batch)); err != nil {
			return 0, a.Batched, err
		}
	}
	return next, a.Batched, nil
}
