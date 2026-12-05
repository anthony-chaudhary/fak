package model

import (
	"errors"
	"testing"
)

func v41ResidentHeadConfig(t *testing.T) Config {
	t.Helper()
	cfg := v41FullGeometryConfig(t)
	cfg.HiddenSize = 2 * qkK
	cfg.NumHeads = 1
	cfg.HeadDim = v41KVLoraRank
	cfg.NumKVHeads = 1
	return cfg
}

func v41BuildHeadlessModel(cfg Config, kvRank int) *Model {
	m := v41BuildFullModel(cfg, kvRank)
	delete(m.manifest, "lm_head.weight")
	return m
}

func TestV41HeadAdmitsResidentKQuantHead(t *testing.T) {
	cfg := v41ResidentHeadConfig(t)
	m := v41BuildHeadlessModel(cfg, v41KVLoraRank)
	m.kqw = map[string]*kQuantTensor{
		"lm_head.weight": q6kTestTensor(cfg.VocabSize, cfg.HiddenSize, 0x51ed),
	}

	if m.has("lm_head.weight") {
		t.Fatal("fixture invariant broken: lm_head.weight is still in the f32 manifest")
	}
	if !m.hasWeight("lm_head.weight") {
		t.Fatal("fixture invariant broken: kqw-resident head not visible to hasWeight")
	}
	if err := m.v41ForwardAdmitted(); err != nil {
		t.Fatalf("v41ForwardAdmitted refused a kqw-resident head: %v (want admission)", err)
	}
	if got := m.headName(); got != "lm_head.weight" {
		t.Fatalf("headName() = %q, want lm_head.weight (resident kqw head unreachable)", got)
	}

}

func TestV41HeadAbsentFromEveryStoreStillRefuses(t *testing.T) {
	cfg := v41ResidentHeadConfig(t)
	m := v41BuildHeadlessModel(cfg, v41KVLoraRank)
	delete(m.manifest, "model.embed_tokens.weight")

	err := m.v41ForwardAdmitted()
	if !errors.Is(err, ErrV41ForwardStage) {
		t.Fatalf("absent head admission error = %v, want ErrV41ForwardStage", err)
	}
}

func TestV41HeadResidentMisShapeStillRefuses(t *testing.T) {
	cfg := v41ResidentHeadConfig(t)
	m := v41BuildHeadlessModel(cfg, v41KVLoraRank)
	m.kqw = map[string]*kQuantTensor{
		"lm_head.weight": q6kTestTensor(cfg.VocabSize, cfg.HiddenSize, 0x51ee),
	}
	m.kqw["lm_head.weight"].in = cfg.HiddenSize * 2

	err := m.v41ForwardAdmitted()
	if !errors.Is(err, ErrV41ForwardStage) {
		t.Fatalf("mis-shaped resident head admission error = %v, want ErrV41ForwardStage", err)
	}
}
