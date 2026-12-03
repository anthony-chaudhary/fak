package quantmatrix

import (
	"encoding/json"
	"fmt"
	"sort"
)

// SpecDraftArchitecture names the speculative draft model family.
type SpecDraftArchitecture string

const (
	SpecDraftArchEagle3        SpecDraftArchitecture = "eagle3"
	SpecDraftArchMedusa        SpecDraftArchitecture = "medusa"
	SpecDraftArchDFlash        SpecDraftArchitecture = "dflash"
	SpecDraftArchExternalDraft SpecDraftArchitecture = "external_draft"
)

// SpecDraftLoRAConfig captures optional LoRA adapter metadata bundled in a standalone draft checkpoint.
type SpecDraftLoRAConfig struct {
	Enabled       bool     `json:"enabled"`
	Rank          int      `json:"rank,omitempty"`
	Alpha         float64  `json:"alpha,omitempty"`
	TargetModules []string `json:"target_modules,omitempty"`
}

// SpecDraftArtifactManifest describes a standalone speculative draft checkpoint decoupled from the base model.
type SpecDraftArtifactManifest struct {
	SchemaVersion          string                        `json:"schema_version"`
	Architecture           SpecDraftArchitecture         `json:"architecture"`
	BaseModelID            string                        `json:"base_model_id,omitempty"`
	DecoupledFromBase      bool                          `json:"decoupled_from_base"`
	AuxHiddenStateLayerIDs []int                         `json:"aux_hidden_state_layer_ids"`
	VocabSize              int                           `json:"vocab_size"`
	DraftVocabSize         int                           `json:"draft_vocab_size,omitempty"`
	HiddenSize             int                           `json:"hidden_size"`
	WeightFiles            []string                      `json:"weight_files"`
	LoRA                   *SpecDraftLoRAConfig          `json:"lora,omitempty"`
	QuantConfig            *HFEmbeddedQuantizationConfig `json:"quantization_config,omitempty"`
}

// Validate checks that the standalone draft artifact manifest is self-contained and well-formed.
func (m *SpecDraftArtifactManifest) Validate() error {
	if m.SchemaVersion == "" {
		return fmt.Errorf("quantmatrix: schema_version is required")
	}
	switch m.Architecture {
	case SpecDraftArchEagle3, SpecDraftArchMedusa, SpecDraftArchDFlash, SpecDraftArchExternalDraft:
	default:
		return fmt.Errorf("quantmatrix: unsupported spec draft architecture %q", m.Architecture)
	}
	if !m.DecoupledFromBase {
		return fmt.Errorf("quantmatrix: standalone draft artifact must set decoupled_from_base=true")
	}
	if m.VocabSize < 1 || m.HiddenSize < 1 {
		return fmt.Errorf("quantmatrix: vocab_size (%d) and hidden_size (%d) must be >= 1", m.VocabSize, m.HiddenSize)
	}
	if m.DraftVocabSize < 0 || m.DraftVocabSize > m.VocabSize {
		return fmt.Errorf("quantmatrix: draft_vocab_size (%d) must be in [0,%d]", m.DraftVocabSize, m.VocabSize)
	}
	if len(m.WeightFiles) == 0 {
		return fmt.Errorf("quantmatrix: standalone draft artifact requires at least one weight file")
	}
	for _, wf := range m.WeightFiles {
		if wf == "" {
			return fmt.Errorf("quantmatrix: empty weight file entry")
		}
	}
	if m.Architecture == SpecDraftArchEagle3 && len(m.AuxHiddenStateLayerIDs) == 0 {
		return fmt.Errorf("quantmatrix: eagle3 draft requires aux_hidden_state_layer_ids")
	}
	seen := make(map[int]bool, len(m.AuxHiddenStateLayerIDs))
	for _, id := range m.AuxHiddenStateLayerIDs {
		if id < 0 {
			return fmt.Errorf("quantmatrix: aux layer id must be >= 0, got %d", id)
		}
		if seen[id] {
			return fmt.Errorf("quantmatrix: duplicate aux layer id %d", id)
		}
		seen[id] = true
	}
	if m.LoRA != nil && m.LoRA.Enabled {
		if m.LoRA.Rank < 1 || m.LoRA.Alpha <= 0 {
			return fmt.Errorf("quantmatrix: enabled LoRA requires rank >= 1 and alpha > 0")
		}
	}
	if m.QuantConfig != nil {
		if m.QuantConfig.QuantMethod == "" || m.QuantConfig.QuantAlgo == "" {
			return fmt.Errorf("quantmatrix: quantization_config requires quant_method and quant_algo")
		}
	}
	return nil
}

// SortedAuxLayerIDs returns a sorted copy of aux hidden-state layer IDs required from the base model.
func (m *SpecDraftArtifactManifest) SortedAuxLayerIDs() []int {
	out := append([]int(nil), m.AuxHiddenStateLayerIDs...)
	sort.Ints(out)
	return out
}

// MarshalJSONIndented validates and serializes the standalone draft artifact manifest.
func (m *SpecDraftArtifactManifest) MarshalJSONIndented() ([]byte, error) {
	if err := m.Validate(); err != nil {
		return nil, err
	}
	return json.MarshalIndent(m, "", "  ")
}

// ParseSpecDraftArtifactManifest parses and validates a standalone draft artifact manifest.
func ParseSpecDraftArtifactManifest(data []byte) (*SpecDraftArtifactManifest, error) {
	var m SpecDraftArtifactManifest
	if err := json.Unmarshal(data, &m); err != nil {
		return nil, fmt.Errorf("quantmatrix: parse spec draft manifest: %w", err)
	}
	if err := m.Validate(); err != nil {
		return nil, err
	}
	return &m, nil
}
