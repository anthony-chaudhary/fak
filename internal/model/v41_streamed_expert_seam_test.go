package model

import (
	"bytes"
	"testing"
)

func v41StreamedTierQ2K(t *testing.T, arch, proj string, experts int) *ExpertCheckpointTier {
	t.Helper()
	const rows, cols = qkK, qkK
	nblk := cols / qkK
	stride := int64(rows * nblk * q2kBlockBytes)
	blob := make([]byte, int64(experts)*stride)
	tier := NewExpertCheckpointTier(0)
	if err := tier.AddShard(bytes.NewReader(blob), int64(len(blob)), []FusedExpertTensor{{
		Name: "blk.0.ffn_gate_exps.weight", Layer: 0, Proj: proj, Arch: arch,
		Quant: ExpertCheckpointQ2K, Offset: 0, Experts: experts, Rows: rows, Cols: cols,
	}}); err != nil {
		t.Fatalf("AddShard over a well-formed Q2_K slab (arch=%q): %v", arch, err)
	}
	return tier
}

func TestV41ExpertNameArchSpelling(t *testing.T) {
	cases := []struct {
		arch string
		proj string
		leaf string
		want string
	}{
		{"deepseek41", "gate_proj", "w1", "model.layers.0.ffn.experts.0.w1.weight"},
		{"deepseek41", "up_proj", "w3", "model.layers.0.ffn.experts.0.w3.weight"},
		{"deepseek41", "down_proj", "w2", "model.layers.0.ffn.experts.0.w2.weight"},
		{"", "gate_proj", "gate_proj", "model.layers.0.mlp.experts.0.gate_proj.weight"},
		{"glm_moe_dsa", "up_proj", "up_proj", "model.layers.0.mlp.experts.0.up_proj.weight"},
		{"deepseek2", "down_proj", "down_proj", "model.layers.0.mlp.experts.0.down_proj.weight"},
	}
	for _, c := range cases {
		if got := expertNameArch(c.arch, 0, 0, c.proj+".weight"); got != c.want {
			t.Errorf("expertNameArch(%q,0,0,%q.weight) = %q, want %q", c.arch, c.proj, got, c.want)
		}
	}
	if got, want := expertName(3, 7, "gate_proj.weight"), "model.layers.3.mlp.experts.7.gate_proj.weight"; got != want {
		t.Errorf("expertName(3,7,gate_proj.weight) = %q, want the unchanged default spelling %q", got, want)
	}
}

func TestExpertCheckpointTierIndexesArchAwareNames(t *testing.T) {
	v41 := v41StreamedTierQ2K(t, "deepseek41", "gate_proj", 2)
	if !v41.Has("model.layers.0.ffn.experts.0.w1.weight") {
		t.Error("deepseek41 tier does not index model.layers.0.ffn.experts.0.w1.weight — the V4.1 forward would refuse the streamed expert by name")
	}
	if !v41.Has("model.layers.0.ffn.experts.1.w1.weight") {
		t.Error("deepseek41 tier does not index expert 1's ffn.experts.1.w1.weight")
	}
	if v41.Has("model.layers.0.mlp.experts.0.gate_proj.weight") {
		t.Error("deepseek41 tier still indexes the GLM mlp.experts spelling — the loader/forward names would drift")
	}

	glm := v41StreamedTierQ2K(t, "", "gate_proj", 2)
	if !glm.Has("model.layers.0.mlp.experts.0.gate_proj.weight") {
		t.Error("empty-arch tier lost the historical mlp.experts.0.gate_proj.weight key")
	}
	if glm.Has("model.layers.0.ffn.experts.0.w1.weight") {
		t.Error("empty-arch tier indexed a V4 ffn.experts name — the arch gate did not hold")
	}

	var nilTier *ExpertCheckpointTier
	if nilTier.Has("model.layers.0.ffn.experts.0.w1.weight") {
		t.Error("nil tier Has() = true, want false")
	}
}

func TestV41AdmitShapeFallsBackToStreamedTier(t *testing.T) {
	m := v41ReducedModel(t)
	if err := m.v41ForwardAdmitted(); err != nil {
		t.Fatalf("baseline reduced V4.1 model is not admitted: %v", err)
	}

	name := layerName(0, "ffn.experts.0.w1.weight")
	want := []int{m.Cfg.MoEIntermediateSize, m.Cfg.HiddenSize}

	if err := m.v41AdmitShape(name, v41StageMoE, 0, want...); err != nil {
		t.Fatalf("resident %s refused: %v", name, err)
	}

	delete(m.manifest, name)
	if err := m.v41AdmitShape(name, v41StageMoE, 0, want...); err == nil {
		t.Fatalf("v41AdmitShape admitted %s with no resident store and no tier; the refusal must name the tensor", name)
	}
	if err := m.v41ForwardAdmitted(); err == nil {
		t.Fatalf("v41ForwardAdmitted passed with %s absent from every store — the streamed seam would never fail closed", name)
	}

	m.SetExpertCheckpoint(v41StreamedTierQ2K(t, "deepseek41", "gate_proj", m.Cfg.NumExperts))
	if err := m.v41AdmitShape(name, v41StageMoE, 0, want...); err != nil {
		t.Fatalf("streamed tier did not admit %s: %v", name, err)
	}
	if err := m.v41ForwardAdmitted(); err != nil {
		t.Fatalf("v41ForwardAdmitted refused after the streamed tier served %s: %v", name, err)
	}

	absent := layerName(0, "ffn.experts."+itoa(m.Cfg.NumExperts)+".w1.weight")
	delete(m.manifest, absent)
	if err := m.v41AdmitShape(absent, v41StageMoE, 0, want...); err == nil {
		t.Fatalf("v41AdmitShape admitted %s although the tier does not carry it", absent)
	}
}
