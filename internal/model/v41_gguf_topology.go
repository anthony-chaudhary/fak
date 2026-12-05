package model

import "fmt"

var (
	v41PublishedCompressRatios = []int{
		0, 0,
		2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2,
		1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
		0, 0, 0,
	}
	v41PublishedKVSourceLayerIDs    = []int{2, 8, 14, 20}
	v41PublishedIndexSourceLayerIDs = []int{2, 8, 14, 20, 24, 28, 32, 36}
)

const (
	v41PublishedNumLayers              = 40
	v41PublishedCompressRopeTheta      = 160000
	v41PublishedCandidateSourceLayerID = 20
	v41PublishedCandidateTopKBlocks    = 2048
	v41PublishedCandidateBlockSize     = 8
)

type V41GGUFTopology struct {
	KVSourceLayerIDs    []int
	IndexSourceLayerIDs []int
}

func NewDeepSeekV41GGUFConfig(c Config, t V41GGUFTopology) (*DeepSeekV41Config, error) {
	d41 := v41ConfigFromFlat(c)
	if t.KVSourceLayerIDs != nil || t.IndexSourceLayerIDs != nil {
		d41.KVSourceLayerIDs = append([]int(nil), t.KVSourceLayerIDs...)
		d41.IndexSourceLayerIDs = append([]int(nil), t.IndexSourceLayerIDs...)
	}
	if !v41PublishedDecoderSchedule(c) {
		if err := v41ValidateSharedTopology(c, d41); err != nil {
			return nil, err
		}
		return d41, nil
	}
	for _, src := range []struct {
		name      string
		got       *[]int
		published []int
	}{
		{"kv sources", &d41.KVSourceLayerIDs, v41PublishedKVSourceLayerIDs},
		{"index sources", &d41.IndexSourceLayerIDs, v41PublishedIndexSourceLayerIDs},
	} {
		if t.KVSourceLayerIDs == nil && t.IndexSourceLayerIDs == nil {
			*src.got = append([]int(nil), src.published...)
			continue
		}
		if !v41EqualInts(*src.got, src.published) {
			return nil, fmt.Errorf("%w: GGUF %s=%v disagree with the published schedule %v", ErrV41ConfigAdmission, src.name, *src.got, src.published)
		}
	}
	if err := v41AdmitPublishedGGUFHParams(c); err != nil {
		return nil, err
	}
	d41.CandidateSourceLayerID = v41PublishedCandidateSourceLayerID
	d41.CandidateTopKBlocks = v41PublishedCandidateTopKBlocks
	d41.CandidateBlockSize = v41PublishedCandidateBlockSize
	return d41, nil
}

func v41AdmitPublishedGGUFHParams(c Config) error {
	for _, ax := range []struct {
		name      string
		ok        bool
		got, want any
	}{
		{"hyper_connection.count", c.HCMult == 4, c.HCMult, 4},
		{"hyper_connection.sinkhorn_iterations", c.HCSinkhornIters == 20, c.HCSinkhornIters, 20},
		{"hyper_connection.epsilon", float32(c.HCEps) == float32(1e-6), c.HCEps, 1e-6},
		{"swiglu_clamp", float32(c.SwigluLimit) == 10, c.SwigluLimit, 10},
		{"expert_weights_norm", c.NormTopKProb, c.NormTopKProb, true},
	} {
		if !ax.ok {
			return fmt.Errorf("%w: GGUF %s=%v, published %v", ErrV41ConfigAdmission, ax.name, ax.got, ax.want)
		}
	}
	return nil
}

func v41PublishedDecoderSchedule(c Config) bool {
	n := v41PublishedNumLayers
	return c.NumLayers == n && len(c.CompressRatios) >= n && v41EqualInts(c.CompressRatios[:n], v41PublishedCompressRatios[:n])
}
