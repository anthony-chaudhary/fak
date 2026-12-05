// fak-test:runtime fast est=1s lane=default
package ggufload

import (
	"context"
	"slices"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/model"
)

type parityMockTarget struct {
	seq     []int
	pos     int
	commits []int
}

func (m *parityMockTarget) Step(tok int) (int, error) {
	if m.pos >= len(m.seq) {
		return 0, nil
	}
	next := m.seq[m.pos]
	m.pos++
	return next, nil
}

func (m *parityMockTarget) Verify(tokens []int) ([]int, error) {
	out := make([]int, len(tokens))
	for i := range tokens {
		idx := m.pos + i
		if idx < len(m.seq) {
			out[i] = m.seq[idx]
		}
	}
	return out, nil
}

func (m *parityMockTarget) CommitVerify(total, keep int) error {
	m.pos += keep
	m.commits = append(m.commits, keep)
	return nil
}

type parityMockDrafter struct {
	table    map[int][]int
	observed [][]int
	keeps    []int
}

func (d *parityMockDrafter) Draft(history []int, k int) []int {
	if len(history) == 0 {
		return nil
	}
	last := history[len(history)-1]
	p := d.table[last]
	if len(p) > k {
		p = p[:k]
	}
	return p
}

func (d *parityMockDrafter) Observe(fed []int, keep int) error {
	d.observed = append(d.observed, append([]int(nil), fed...))
	d.keeps = append(d.keeps, keep)
	return nil
}

func TestRunSpeculativeVerifyLoopMultiModelParity(t *testing.T) {
	families := []struct {
		name   string
		seq    []int
		drafts map[int][]int
		depth  int
		maxNew int
	}{
		{
			name: "inkling2_dflash2_looped",
			seq:  []int{11, 12, 13, 14, 15, 16, 17, 18},
			drafts: map[int][]int{
				10: {11, 12, 99},
				13: {14, 15, 16},
			},
			depth:  3,
			maxNew: 8,
		},
		{
			name: "qwen38_mtp_gqa",
			seq:  []int{21, 22, 23, 24, 25, 26},
			drafts: map[int][]int{
				20: {21, 88},
				22: {23, 24, 25},
			},
			depth:  3,
			maxNew: 6,
		},
	}

	for _, fam := range families {
		t.Run(fam.name, func(t *testing.T) {
			initial := fam.seq[0] - 1

			var refOut []int
			refTarget := &parityMockTarget{seq: fam.seq}
			_, err := RunSpeculativeVerifyLoop(context.Background(), SpeculativeLoopConfig{
				MaxNew: fam.maxNew,
				Depth:  0,
				Emit: func(tok int) bool {
					refOut = append(refOut, tok)
					return true
				},
			}, refTarget, nil, initial)
			if err != nil {
				t.Fatalf("baseline loop: %v", err)
			}

			var specOut []int
			specTarget := &parityMockTarget{seq: fam.seq}
			drafter := &parityMockDrafter{table: fam.drafts}
			st, err := RunSpeculativeVerifyLoop(context.Background(), SpeculativeLoopConfig{
				MaxNew: fam.maxNew,
				Depth:  fam.depth,
				Emit: func(tok int) bool {
					specOut = append(specOut, tok)
					return true
				},
			}, specTarget, drafter, initial)
			if err != nil {
				t.Fatalf("spec loop: %v", err)
			}
			if !slices.Equal(specOut, refOut) {
				t.Fatalf("parity mismatch: spec=%v ref=%v", specOut, refOut)
			}
			if st.Accepted == 0 || st.Verifies == 0 {
				t.Fatalf("expected non-zero speculative progress, got %+v", st)
			}
		})
	}
}

func TestModelDraftVerifierTargetAdapter(t *testing.T) {
	mock := &model.MockDraftVerifier{
		VerifyFunc: func(_ context.Context, committed []int, proposal model.DraftProposal) (model.VerificationResult, error) {
			return model.VerificationResult{
				AcceptedTokens:  proposal.Tokens[:1],
				CorrectionToken: 42,
				NumAccepted:     1,
			}, nil
		},
	}
	target := &ModelDraftVerifierTarget{
		Verifier:  mock,
		Committed: []int{1, 2},
		StepFn: func(tok int) (int, error) {
			return tok + 1, nil
		},
	}
	drafter := &parityMockDrafter{
		table: map[int][]int{
			3:  {10, 11},
			42: {12},
		},
	}
	var out []int
	st, err := RunSpeculativeVerifyLoop(context.Background(), SpeculativeLoopConfig{
		MaxNew: 4,
		Depth:  2,
		Emit: func(tok int) bool {
			out = append(out, tok)
			return true
		},
	}, target, drafter, 3)
	if err != nil {
		t.Fatalf("RunSpeculativeVerifyLoop: %v", err)
	}
	want := []int{3, 10, 42, 43}
	if !slices.Equal(out, want) {
		t.Fatalf("out=%v, want %v (stats=%+v)", out, want, st)
	}
}

func TestForcedVerifyAdapterMultiSpan(t *testing.T) {
	sess := &mockInkling2LoopSessionForForced{nextTok: 77}
	drafter := &parityMockDrafter{}
	var committer ForcedSpanCommitter = &ForcedVerifyAdapter{
		Session: sess,
		Drafter: drafter,
		Batched: true,
	}
	next, batched, err := committer.CommitForcedSpan(context.Background(), 5, []int{6, 7})
	if err != nil || !batched || next != 77 {
		t.Fatalf("CommitForcedSpan=(%d,%v,%v), want (77,true,nil)", next, batched, err)
	}
	if !slices.Equal(sess.prefillBatch, []int{5, 6, 7}) {
		t.Fatalf("prefillBatch=%v, want [5 6 7]", sess.prefillBatch)
	}
	if len(drafter.observed) != 1 || !slices.Equal(drafter.observed[0], []int{5, 6, 7}) {
		t.Fatalf("drafter.observed=%v, want [[5 6 7]]", drafter.observed)
	}
}

type mockInkling2LoopSessionForForced struct {
	Inkling2LoopSession
	nextTok      int
	prefillBatch []int
}

func (m *mockInkling2LoopSessionForForced) Step(tok int) (int, error) {
	return m.nextTok, nil
}

func (m *mockInkling2LoopSessionForForced) Prefill(_ context.Context, tokens []int) (int, error) {
	m.prefillBatch = append([]int(nil), tokens...)
	return m.nextTok, nil
}
