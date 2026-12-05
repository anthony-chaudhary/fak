package model

import (
	"fmt"
	"strings"

	"github.com/anthony-chaudhary/fak/internal/qwen4exp"
)

type Qwen4ExpHParams struct {
	HCCount         int
	HCLowRank       int
	RopeSections    []int
	IndexNHeads     int
	IndexHeadDim    int
	IndexTopK       int
	CompressRatios  []int
	SharedExpertFFN int
	PLE             *Qwen4ExpPLE
}

// Qwen4ExpPLE is the per-layer n-gram hash embedding read from the GGUF ple.* keys.
type Qwen4ExpPLE struct {
	Layers           []int
	NgramSize        int
	HeadsPerNgram    int
	NumHeads         int
	ConvKernel       int
	EOSTokenID       int
	ImageTokenID     int
	EmbedPerLayer    int
	LayerMultipliers []uint64
	HeadOffsets      []uint64
	HeadVocabSizes   []uint64
	DType            string
	DTypeSource      PLEDTypeSource
}

// PLEDTypeSource records how a PLE dtype was resolved.
type PLEDTypeSource string

const (
	// PLEDTypeDeclared means the checkpoint metadata declared the PLE dtype.
	PLEDTypeDeclared PLEDTypeSource = "declared"
	PLEDTypeAssumed  PLEDTypeSource = "assumed"
)

// PLEDTypeResolution is the outcome of resolving the PLE table's dtype.
type PLEDTypeResolution struct {
	DType  string
	Source PLEDTypeSource
}

func (r PLEDTypeResolution) Declared() bool { return r.Source == PLEDTypeDeclared }

func ResolvePLEDType(metadata []byte, modelDefault string) (PLEDTypeResolution, error) {
	meta, err := qwen4exp.PLEDTypeFromManifest(metadata)
	if err != nil {
		return PLEDTypeResolution{}, err
	}
	if meta.Declared {
		return PLEDTypeResolution{DType: meta.DType, Source: PLEDTypeDeclared}, nil
	}
	fallback := strings.TrimSpace(modelDefault)
	if fallback == "" {
		return PLEDTypeResolution{}, fmt.Errorf("model: PLE dtype absent from metadata and no model default to fall back to")
	}
	return PLEDTypeResolution{DType: fallback, Source: PLEDTypeAssumed}, nil
}

// qwen4ExpGGUFModelType is the canonical ModelType a qwen4exp GGUF loads as.
const qwen4ExpGGUFModelType = "qwen4exp"

// IsQwen4Exp reports whether c is a Qwen3.8-Flash-Next config, from a GGUF or HF.
func (c Config) IsQwen4Exp() bool {
	return c.ModelType == qwen4ExpGGUFModelType || c.ModelType == qwen4ExpModelType
}

func refuseQwen4ExpNative(c Config) error {
	if !c.IsQwen4Exp() {
		return nil
	}
	return &UnsupportedQwen4ExpExecutionError{Engine: "fak-native", ModelType: c.ModelType, Architecture: qwen4ExpArchitecture}
}
