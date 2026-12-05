package model

import (
	"fmt"
	"io"
	"os"
)

type V41EngramAttachSpec struct {
	LayerIDs            []int
	MaxNgramSize        int
	VocabSize           int
	NHeads              int
	HeadDim             int
	PadTokenID          int
	CompressedVocabSize int
	CachePolicy         V41EngramCachePolicy
	ReadWorkers         int
}

func V41EngramDigestExtent(reader io.ReaderAt, offset, size int64) (string, error) {
	return v41EngramDigestExtent(reader, offset, size)
}

func (m *Model) AttachV41Engram(spec V41EngramAttachSpec, layout V41EngramLayout, srcs []V41EngramRowSource, budgetBytes int64) error {
	if m == nil {
		return fmt.Errorf("%w: Engram attach needs a model", ErrV41NativeUnsupported)
	}
	// Refuse an unknown policy before changing model configuration or wiring.
	if err := spec.CachePolicy.validate(); err != nil {
		return fmt.Errorf("%w: %v", ErrV41NativeUnsupported, err)
	}
	if err := v41EngramValidateReadWorkers(spec.ReadWorkers); err != nil {
		return fmt.Errorf("%w: %v", ErrV41NativeUnsupported, err)
	}
	if len(spec.LayerIDs) == 0 {
		return fmt.Errorf("%w: Engram attach declares no layers", ErrV41NativeUnsupported)
	}
	if len(spec.LayerIDs) != len(layout.Rows) || len(srcs) != len(layout.Rows) {
		return fmt.Errorf("%w: Engram declares %d layers, layout has %d row counts, %d sources",
			ErrV41NativeUnsupported, len(spec.LayerIDs), len(layout.Rows), len(srcs))
	}
	if err := layout.validate(); err != nil {
		return fmt.Errorf("%w: %v", ErrV41NativeUnsupported, err)
	}
	for i, src := range srcs {
		if src == nil {
			return fmt.Errorf("%w: nil Engram row source for layer %d", ErrV41NativeUnsupported, spec.LayerIDs[i])
		}
		if _, ok := V41EngramBinding(src); !ok {
			return fmt.Errorf("%w: Engram source for layer %d carries no verified artifact binding", ErrV41NativeUnsupported, spec.LayerIDs[i])
		}
	}

	if m.Cfg.DeepSeekV41 == nil {
		m.Cfg.DeepSeekV41 = v41ConfigFromFlat(m.Cfg)
	}
	d41 := m.Cfg.DeepSeekV41
	d41.EngramLayerIDs = append([]int(nil), spec.LayerIDs...)
	d41.EngramNumEmbeddings = make([]int, len(layout.Rows))
	for i, rows := range layout.Rows {
		d41.EngramNumEmbeddings[i] = int(rows)
	}
	d41.EngramMaxNgramSize = spec.MaxNgramSize
	d41.EngramVocabSize = spec.VocabSize
	d41.EngramNHeads = spec.NHeads
	d41.EngramHeadDim = spec.HeadDim
	d41.EngramPadTokenID = spec.PadTokenID
	d41.EngramCompressedVocabSize = spec.CompressedVocabSize

	if os.Getenv("FAK_MODEL_ENGRAM_HOST_PLACEMENT") == "1" && budgetBytes > 0 && len(layout.Rows) > 0 && spec.HeadDim > 0 {
		if _, err := SelectV41EngramHostTablePlacement(V41EngramHostTableRequest{
			TableBytes: int64(layout.Rows[0]) * int64(spec.HeadDim),
			HostBudget: budgetBytes,
			Ranks:      1,
			Layout:     "shared",
		}); err != nil {
			return fmt.Errorf("%w: %v", ErrV41NativeUnsupported, err)
		}
	}
	if err := m.wireV41EngramWithPolicy(layout, srcs, budgetBytes, spec.CachePolicy, spec.ReadWorkers); err != nil {
		return fmt.Errorf("%w: %v", ErrV41NativeUnsupported, err)
	}
	return nil
}

func (m *Model) V41EngramAttached() bool {
	stage := m.v41EngramStageFor()
	if stage == nil || m.Cfg.DeepSeekV41 == nil {
		return false
	}
	ids := m.Cfg.DeepSeekV41.EngramLayerIDs
	if len(ids) == 0 || len(ids) != len(stage.layerIDs) {
		return false
	}
	for i, id := range ids {
		if stage.layerIDs[i] != id {
			return false
		}
	}
	return true
}

func (m *Model) V41EngramStageBindings() ([]V41EngramArtifactBinding, bool) {
	stage := m.v41EngramStageFor()
	if stage == nil || len(stage.bindings) == 0 {
		return nil, false
	}
	out := make([]V41EngramArtifactBinding, len(stage.bindings))
	copy(out, stage.bindings)
	return out, true
}

func v41ConfigFromFlat(cfg Config) *DeepSeekV41Config {
	d41 := &DeepSeekV41Config{
		CompressRatios:         append([]int(nil), cfg.CompressRatios...),
		CompressRopeTheta:      cfg.CompressRopeTheta,
		HCMult:                 cfg.HCMult,
		HCSinkhornIters:        cfg.HCSinkhornIters,
		HCEps:                  cfg.HCEps,
		CandidateSourceLayerID: -1,
	}
	for layer, kind := range cfg.IndexerTypes {
		if kind == "full" {
			d41.IndexSourceLayerIDs = append(d41.IndexSourceLayerIDs, layer)
		}
	}
	return d41
}
