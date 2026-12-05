package model

import (
	"context"
	"errors"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/compute"
)

func TestHotPathNext100Bug94_DraftModelProposeEqualCacheLen(t *testing.T) {
	ctx := context.Background()
	cfg := cfgV(48, 2, 4, 2, 16, 96)
	m := NewSynthetic(cfg)

	committed := []int{1, 2, 3}
	ref := m.NewSession()
	t.Cleanup(ref.Close)
	refLogits := ref.Prefill(committed)
	want0 := argmaxF32(refLogits)
	want1 := argmaxF32(ref.Step(want0))

	draftSession := m.NewSession()
	t.Cleanup(draftSession.Close)
	draftSession.Prefill(committed)
	gen := NewDraftModelProposalGenerator(draftSession, 2)

	prop, err := gen.Propose(ctx, committed, 2)
	if err != nil {
		t.Fatalf("Propose error: %v", err)
	}
	if len(prop.Tokens) != 2 {
		t.Fatalf("expected 2 draft tokens, got %d (%v)", len(prop.Tokens), prop.Tokens)
	}
	if prop.Tokens[0] != want0 || prop.Tokens[1] != want1 {
		t.Fatalf("got draft %v, want [%d %d]", prop.Tokens, want0, want1)
	}

	altToken := (want0 + 1) % m.Cfg.VocabSize
	committed2 := []int{1, 2, 3, altToken}
	ref2 := m.NewSession()
	t.Cleanup(ref2.Close)
	ref2Logits := ref2.Prefill(committed2)
	want2_0 := argmaxF32(ref2Logits)
	want2_1 := argmaxF32(ref2.Step(want2_0))

	prop2, err := gen.Propose(ctx, committed2, 2)
	if err != nil {
		t.Fatalf("second Propose error: %v", err)
	}
	if len(prop2.Tokens) != 2 {
		t.Fatalf("expected 2 draft tokens on second Propose, got %d (%v)", len(prop2.Tokens), prop2.Tokens)
	}
	if prop2.Tokens[0] != want2_0 || prop2.Tokens[1] != want2_1 {
		t.Fatalf("got second draft %v, want [%d %d]", prop2.Tokens, want2_0, want2_1)
	}

	single := []int{7}
	refSingle := m.NewSession()
	t.Cleanup(refSingle.Close)
	wantSingle := argmaxF32(refSingle.Prefill(single))

	singleDraft := m.NewSession()
	t.Cleanup(singleDraft.Close)
	singleDraft.Prefill(single)
	singleGen := NewDraftModelProposalGenerator(singleDraft, 1)
	propSingle, err := singleGen.Propose(ctx, single, 1)
	if err != nil {
		t.Fatalf("single Propose error: %v", err)
	}
	if len(propSingle.Tokens) != 1 || propSingle.Tokens[0] != wantSingle {
		t.Fatalf("single draft = %v, want [%d]", propSingle.Tokens, wantSingle)
	}
}

type v4RMSNormTrackBackend struct {
	compute.Backend
	rmsNormLive map[compute.Buffer]int
	allocCount  int
	freeCount   int
}

func (b *v4RMSNormTrackBackend) RMSNorm(x, weight compute.Tensor, eps float32) compute.Tensor {
	out := b.Backend.RMSNorm(x, weight, eps)
	b.allocCount++
	b.rmsNormLive[out.Buf()]++
	return out
}

func (b *v4RMSNormTrackBackend) Free(t compute.Tensor) {
	if b.rmsNormLive[t.Buf()] > 0 {
		b.freeCount++
		b.rmsNormLive[t.Buf()]--
		if b.rmsNormLive[t.Buf()] == 0 {
			delete(b.rmsNormLive, t.Buf())
		}
	}
	b.Backend.Free(t)
}

type v4FailingRouted struct {
	err error
}

func (f *v4FailingRouted) forward(layer, tokenID int, x, logits, correctionBias []float32) ([]float32, error) {
	return nil, f.err
}

func (f *v4FailingRouted) Close() error { return nil }

func (f *v4FailingRouted) Stats() v4ExpertRuntimeStats { return v4ExpertRuntimeStats{} }

func TestHotPathNext100Bug96_ApplyV4ExpertHALFreesRMSNorm(t *testing.T) {
	cfg, m := v4SharedExpertTestFixture(t, true)
	be := &v4RMSNormTrackBackend{
		Backend:     compute.Default(),
		rmsNormLive: make(map[compute.Buffer]int),
	}
	s := m.NewSession()
	t.Cleanup(s.Close)
	s.Backend = be
	s.v4Expert = &sharedExpertFakeRouted{hidden: cfg.HiddenSize, out: sharedRoutedProbe(cfg, 0.25)}

	residual := s.uploadHostF32([]int{cfg.HiddenSize}, sharedTestProbe(cfg), compute.MemoryActivation, "v4-test-residual")
	t.Cleanup(func() { be.Free(residual) })
	normGain := make([]float32, cfg.HiddenSize)
	for i := range normGain {
		normGain[i] = 1
	}
	postAttnNorm := s.uploadHostF32([]int{cfg.HiddenSize}, normGain, compute.MemoryActivation, "v4-test-norm")
	t.Cleanup(func() { be.Free(postAttnNorm) })

	for i := 0; i < 4; i++ {
		if err := s.applyV4ExpertHAL(sharedTestLayer, 1, residual, postAttnNorm, 1e-5); err != nil {
			t.Fatalf("applyV4ExpertHAL iteration %d: %v", i, err)
		}
		if len(be.rmsNormLive) != 0 {
			t.Fatalf("iteration %d leaked %d RMSNorm tensors (alloc=%d free=%d)", i, len(be.rmsNormLive), be.allocCount, be.freeCount)
		}
	}

	s.v4Expert = &v4FailingRouted{err: errors.New("injected forward failure")}
	if err := s.applyV4ExpertHAL(sharedTestLayer, 1, residual, postAttnNorm, 1e-5); err == nil {
		t.Fatal("expected error from applyV4ExpertHAL on failing expert")
	}
	if len(be.rmsNormLive) != 0 {
		t.Fatalf("error path leaked %d RMSNorm tensors (alloc=%d free=%d)", len(be.rmsNormLive), be.allocCount, be.freeCount)
	}
}
