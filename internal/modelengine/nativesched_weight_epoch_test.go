package modelengine

import (
	"testing"

	"github.com/anthony-chaudhary/fak/internal/model"
	"github.com/anthony-chaudhary/fak/internal/radixkv"
)

func testWeightEpochModel() (*model.Model, *model.WeightDeltaSource, *model.LoRAAdapter) {
	cfg := model.Config{
		NumLayers:         1,
		HiddenSize:        32,
		NumHeads:          4,
		NumKVHeads:        4,
		HeadDim:           8,
		IntermediateSize:  64,
		VocabSize:         64,
		RMSNormEps:        1e-5,
		RopeTheta:         10000,
		TieWordEmbeddings: true,
		EOSTokenID:        -1,
	}
	m := model.NewSynthetic(cfg)
	wds := model.NewWeightDeltaSource(m, nil)
	a := make([]float32, 4*32)
	b := make([]float32, 32*4)
	for i := range a {
		a[i] = 0.01
	}
	for i := range b {
		b[i] = 0.02
	}
	adapter := &model.LoRAAdapter{
		Adapter: "math-lora",
		Target:  "model.layers.0.self_attn.q_proj.weight",
		In:      32,
		Out:     32,
		Rank:    4,
		Alpha:   8,
		A:       a,
		B:       b,
	}
	return m, wds, adapter
}

func TestNativeSchedulerWeightEpochCheckSpanEpoch(t *testing.T) {
	m, wds, adapter := testWeightEpochModel()
	s := NewNativeScheduler(m)
	defer s.Close()
	s.SetWeightDeltaSource(wds)

	tree := radixkv.New(0)
	s.SetRadixKV(tree)

	prompt := []int{1, 2, 3, 4}
	seedSess := m.NewSession()
	defer seedSess.Close()
	seedSess.PrefillNoLogits(prompt)
	s.maybeInsertRadixKV(prompt, seedSess, []float32{0.5, 0.5})

	if matched, b, owner := s.lookupPrefix(prompt); matched != len(prompt) {
		t.Fatalf("initial lookupPrefix matched=%d, want %d", matched, len(prompt))
	} else {
		owner.Done(b)
	}

	compatDelta := model.WeightDelta{
		Kind:       model.WeightDeltaLoRAAdapterAdd,
		BaseDigest: wds.Digest(),
		KVCompat:   model.KVCompatCompatible,
		Adapters:   []*model.LoRAAdapter{adapter},
	}
	if _, err := s.ApplyWeightDelta(compatDelta); err != nil {
		t.Fatalf("ApplyWeightDelta(compat): %v", err)
	}
	if matched, b, owner := s.lookupPrefix(prompt); matched != len(prompt) {
		t.Fatalf("compatible delta broke lookupPrefix: matched=%d, want %d", matched, len(prompt))
	} else {
		owner.Done(b)
	}

	bumpAdapter := *adapter
	bumpAdapter.Adapter = "code-lora"
	bumpDelta := model.WeightDelta{
		Kind:       model.WeightDeltaLoRAAdapterAdd,
		BaseDigest: wds.Digest(),
		KVCompat:   model.KVCompatEpochBump,
		Adapters:   []*model.LoRAAdapter{&bumpAdapter},
	}
	if _, err := s.ApplyWeightDelta(bumpDelta); err != nil {
		t.Fatalf("ApplyWeightDelta(bump): %v", err)
	}
	if matched, _, _ := s.lookupPrefix(prompt); matched != 0 {
		t.Fatalf("epoch_bump lookupPrefix matched=%d, want 0 (fail-closed)", matched)
	}

	if _, err := s.RevertWeightDelta(); err != nil {
		t.Fatalf("RevertWeightDelta(bump): %v", err)
	}
	if _, err := s.RevertWeightDelta(); err != nil {
		t.Fatalf("RevertWeightDelta(compat): %v", err)
	}
	if matched, b, owner := s.lookupPrefix(prompt); matched != len(prompt) {
		t.Fatalf("after revert to compatible state matched=%d, want %d", matched, len(prompt))
	} else {
		owner.Done(b)
	}
}

func TestNativeSchedulerRecordedPrefixHitFailsClosedOnDirectWDSApply(t *testing.T) {
	m, wds, adapter := testWeightEpochModel()
	s := NewNativeScheduler(m)
	defer s.Close()
	s.SetWeightDeltaSource(wds)

	tree := radixkv.New(0)
	s.SetRadixKV(tree)

	prompt := []int{5, 6, 7, 8}
	seedSess := m.NewSession()
	defer seedSess.Close()
	seedSess.PrefillNoLogits(prompt)
	s.maybeInsertRadixKV(prompt, seedSess, []float32{0.5, 0.5})

	matched, boundary, owner := s.lookupPrefix(prompt)
	if matched != len(prompt) {
		t.Fatalf("lookupPrefix matched=%d, want %d", matched, len(prompt))
	}

	sess := m.NewSession()
	defer sess.Close()
	ln := &schedLane{
		sess:   sess,
		prompt: prompt,
		state:  schedLanePrefilling,
		cancel: func() {},
	}
	s.mu.Lock()
	s.lanes = append(s.lanes, ln)
	s.mu.Unlock()
	s.recordPrefixLookup(sess, prompt, matched, matched, boundary, owner)

	if _, err := wds.Apply(model.WeightDelta{
		Kind:       model.WeightDeltaLoRAAdapterAdd,
		BaseDigest: wds.Digest(),
		KVCompat:   model.KVCompatEpochBump,
		Adapters:   []*model.LoRAAdapter{adapter},
	}); err != nil {
		t.Fatalf("wds.Apply: %v", err)
	}

	s.mu.Lock()
	s.applyPrefixHitsLocked()
	cursor, promptLen, state := ln.promptCursor, ln.promptLen, ln.state
	s.mu.Unlock()

	if cursor != 0 || promptLen != 0 || state != schedLanePrefilling {
		t.Fatalf("cursor=%d promptLen=%d state=%d, want cold prefill 0/0/PREFILLING", cursor, promptLen, state)
	}
	if sess.Cache != nil && sess.Cache.Len() != 0 {
		t.Fatalf("cold prefill consumed %d cached KV tokens", sess.Cache.Len())
	}
}
