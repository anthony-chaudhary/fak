package quantmatrix

import "testing"

func TestModelOptimizer18StandaloneDraftManifestRoundTrip(t *testing.T) {
	m := &SpecDraftArtifactManifest{
		SchemaVersion:          "fak-spec-draft/1",
		Architecture:           SpecDraftArchEagle3,
		BaseModelID:            "Qwen/Qwen3.8-32B",
		DecoupledFromBase:      true,
		AuxHiddenStateLayerIDs: []int{24, 2, 12},
		VocabSize:              151936,
		DraftVocabSize:         32000,
		HiddenSize:             5120,
		WeightFiles:            []string{"model.safetensors"},
		LoRA: &SpecDraftLoRAConfig{
			Enabled:       true,
			Rank:          16,
			Alpha:         32.0,
			TargetModules: []string{"q_proj", "v_proj"},
		},
		QuantConfig: &HFEmbeddedQuantizationConfig{
			QuantMethod: "modelopt",
			QuantAlgo:   "FP8",
		},
	}

	raw, err := m.MarshalJSONIndented()
	if err != nil {
		t.Fatalf("MarshalJSONIndented failed: %v", err)
	}
	parsed, err := ParseSpecDraftArtifactManifest(raw)
	if err != nil {
		t.Fatalf("ParseSpecDraftArtifactManifest failed: %v", err)
	}
	aux := parsed.SortedAuxLayerIDs()
	if len(aux) != 3 || aux[0] != 2 || aux[1] != 12 || aux[2] != 24 {
		t.Fatalf("unexpected sorted aux layer ids: %v", aux)
	}
	if !parsed.DecoupledFromBase || parsed.LoRA == nil || parsed.LoRA.Rank != 16 {
		t.Fatalf("unexpected parsed manifest: %+v", parsed)
	}
}

func TestModelOptimizer18StandaloneDraftValidationErrors(t *testing.T) {
	base := SpecDraftArtifactManifest{
		SchemaVersion:     "fak-spec-draft/1",
		Architecture:      SpecDraftArchEagle3,
		DecoupledFromBase: true,
		VocabSize:         32000,
		HiddenSize:        1024,
		WeightFiles:       []string{"draft.safetensors"},
	}
	// Missing aux_hidden_state_layer_ids for eagle3.
	if err := base.Validate(); err == nil {
		t.Fatal("expected error for eagle3 without aux_hidden_state_layer_ids")
	}
	// Duplicate aux layer id.
	base.AuxHiddenStateLayerIDs = []int{1, 1}
	if err := base.Validate(); err == nil {
		t.Fatal("expected error for duplicate aux layer id")
	}
	// Coupled to base.
	base.AuxHiddenStateLayerIDs = []int{1}
	base.DecoupledFromBase = false
	if err := base.Validate(); err == nil {
		t.Fatal("expected error when decoupled_from_base=false")
	}
}
