package model

import (
	"bytes"
	"encoding/json"
	"fmt"
	"io"
)

const FP4MetadataSchema = "fp4meta/v1"

type FP4Format string

const (
	FP4FormatE2M1    FP4Format = "e2m1"
	FP4FormatNVFP4   FP4Format = "nvfp4"
	FP4FormatMXFP4   FP4Format = "mxfp4"
	FP4FormatROCmFP4 FP4Format = "rocmfp4"
)

type FP4ScaleEncoding string

const (
	FP4ScaleNone FP4ScaleEncoding = "none"
	FP4ScaleE4M3 FP4ScaleEncoding = "e4m3"
	FP4ScaleE8M0 FP4ScaleEncoding = "e8m0"
	FP4ScaleFP16 FP4ScaleEncoding = "fp16"
)

type FP4Accumulator string

const (
	FP4AccumulatorFP16 FP4Accumulator = "fp16"
	FP4AccumulatorBF16 FP4Accumulator = "bf16"
	FP4AccumulatorFP32 FP4Accumulator = "fp32"
)

type FP4ClaimScope string

const (
	FP4ClaimArtifact         FP4ClaimScope = "artifact"
	FP4ClaimRecipe           FP4ClaimScope = "recipe"
	FP4ClaimRuntimeDelegated FP4ClaimScope = "runtime_delegated"
	FP4ClaimMeasuredHardware FP4ClaimScope = "measured_hardware"
)

type FP4BlockScale struct {
	Elements uint32           `json:"elements"`
	Encoding FP4ScaleEncoding `json:"encoding"`
	Levels   uint8            `json:"levels"`
}

// FP4Exponent is the exponent field of one 4-bit ELEMENT (not of the scale).
type FP4Exponent struct {
	Bits uint8 `json:"bits"`
	Bias int8  `json:"bias"`
}

type FP4HardwareCapability struct {
	Runtime      string `json:"runtime,omitempty"`
	Accelerator  string `json:"accelerator,omitempty"`
	NativeDecode bool   `json:"native_decode"`
	NativeGEMM   bool   `json:"native_gemm"`
}

// FP4Metadata is the whole self-describing document.
type FP4Metadata struct {
	Schema      string                `json:"schema"`
	Format      FP4Format             `json:"format"`
	Encoding    string                `json:"encoding"`
	BlockScale  FP4BlockScale         `json:"block_scale"`
	Exponent    FP4Exponent           `json:"exponent"`
	Accumulator FP4Accumulator        `json:"accumulator"`
	Hardware    FP4HardwareCapability `json:"hardware"`
	ClaimScope  FP4ClaimScope         `json:"claim_scope"`
}

// FP4Disposition is the typed verdict. There is no fifth, implicit "assume it is fine".
type FP4Disposition string

const (
	FP4Accept   FP4Disposition = "accept"
	FP4Abstain  FP4Disposition = "abstain"
	FP4Refuse   FP4Disposition = "refuse"
	FP4Delegate FP4Disposition = "delegate"
)

type FP4Reason string

const (
	FP4ReasonSupported              FP4Reason = "FP4_SUPPORTED"
	FP4ReasonUnknownSchema          FP4Reason = "FP4_UNKNOWN_SCHEMA"
	FP4ReasonUnknownFormat          FP4Reason = "FP4_UNKNOWN_FORMAT"
	FP4ReasonUnsupportedCombination FP4Reason = "FP4_UNSUPPORTED_COMBINATION"
	FP4ReasonRuntimeDelegation      FP4Reason = "FP4_RUNTIME_DELEGATION_REQUIRED"
	FP4ReasonMalformed              FP4Reason = "FP4_MALFORMED"
)

type FP4Result struct {
	Disposition FP4Disposition `json:"disposition"`
	Reason      FP4Reason      `json:"reason"`
	Metadata    *FP4Metadata   `json:"metadata,omitempty"`
	Detail      string         `json:"detail,omitempty"`
}

func ParseFP4Metadata(data []byte) FP4Result {
	var m FP4Metadata
	dec := json.NewDecoder(bytes.NewReader(data))
	dec.DisallowUnknownFields()
	if err := dec.Decode(&m); err != nil {
		return FP4Result{Disposition: FP4Refuse, Reason: FP4ReasonMalformed, Detail: err.Error()}
	}
	if err := ensureJSONEOF(dec); err != nil {
		return FP4Result{Disposition: FP4Refuse, Reason: FP4ReasonMalformed, Detail: err.Error()}
	}
	if m.Schema != FP4MetadataSchema {
		return FP4Result{Disposition: FP4Abstain, Reason: FP4ReasonUnknownSchema, Detail: fmt.Sprintf("unsupported schema %q", m.Schema)}
	}
	return AdjudicateFP4Metadata(m)
}

func AdjudicateFP4Metadata(m FP4Metadata) FP4Result {
	if m.Schema != FP4MetadataSchema {
		return fp4Verdict(FP4Abstain, FP4ReasonUnknownSchema, nil, fmt.Sprintf("unsupported schema %q", m.Schema))
	}

	if !m.Format.known() {
		return fp4Verdict(FP4Abstain, FP4ReasonUnknownFormat, nil, fmt.Sprintf("unknown fp4 format %q", m.Format))
	}
	if !m.BlockScale.Encoding.known() {
		return fp4Verdict(FP4Abstain, FP4ReasonUnknownFormat, nil, fmt.Sprintf("unknown block-scale encoding %q", m.BlockScale.Encoding))
	}
	if !m.Accumulator.known() {
		return fp4Verdict(FP4Abstain, FP4ReasonUnknownFormat, nil, fmt.Sprintf("unknown accumulator %q", m.Accumulator))
	}
	if !m.ClaimScope.known() {
		return fp4Verdict(FP4Abstain, FP4ReasonUnknownFormat, nil, fmt.Sprintf("unknown claim scope %q", m.ClaimScope))
	}

	if detail, ok := fp4SelfContradiction(m); !ok {
		return fp4Verdict(FP4Refuse, FP4ReasonMalformed, nil, detail)
	}
	if detail, ok := fp4FormatDefinition(m); !ok {
		return fp4Verdict(FP4Refuse, FP4ReasonUnsupportedCombination, nil, detail)
	}

	if m.Accumulator != FP4AccumulatorFP32 {
		return fp4Verdict(FP4Refuse, FP4ReasonUnsupportedCombination, nil,
			fmt.Sprintf("%s blocks accumulate in fp32, got %q: a 4-bit product summed in %s discards the dynamic range the shared scale was chosen to preserve", m.Format, m.Accumulator, m.Accumulator))
	}

	if m.ClaimScope == FP4ClaimMeasuredHardware && (m.Hardware.Accelerator == "" || m.Hardware.Runtime == "") {
		return fp4Verdict(FP4Refuse, FP4ReasonMalformed, nil,
			"claim scope measured_hardware requires hardware.accelerator and hardware.runtime to name the device and runtime that were measured")
	}

	if m.ClaimScope == FP4ClaimRuntimeDelegated {
		return fp4Verdict(FP4Delegate, FP4ReasonRuntimeDelegation, &m,
			fmt.Sprintf("metadata delegates execution to runtime %q", m.Hardware.Runtime))
	}
	if !m.Hardware.NativeDecode || !m.Hardware.NativeGEMM {
		return fp4Verdict(FP4Delegate, FP4ReasonRuntimeDelegation, &m,
			fmt.Sprintf("declared target (accelerator %q, runtime %q) reports native_decode=%t native_gemm=%t; execution belongs to a runtime that has both",
				m.Hardware.Accelerator, m.Hardware.Runtime, m.Hardware.NativeDecode, m.Hardware.NativeGEMM))
	}

	return fp4Verdict(FP4Accept, FP4ReasonSupported, &m,
		fmt.Sprintf("%s: %s elements in %d-element blocks, %s scale x%d, fp32 accumulate",
			m.Format, m.Encoding, m.BlockScale.Elements, m.BlockScale.Encoding, m.BlockScale.Levels))
}

func fp4SelfContradiction(m FP4Metadata) (string, bool) {
	if m.Encoding == "" {
		return "element encoding is empty: the metadata does not say how the 4-bit payload is laid out", false
	}
	if m.Exponent.Bits == 0 || m.Exponent.Bits > 3 {
		return fmt.Sprintf("exponent.bits=%d does not fit a 4-bit element (1 sign bit leaves at most 3)", m.Exponent.Bits), false
	}
	switch {
	case m.BlockScale.Encoding == FP4ScaleNone:
		if m.BlockScale.Elements != 0 || m.BlockScale.Levels != 0 {
			return fmt.Sprintf("block_scale.encoding is %q but declares elements=%d levels=%d", FP4ScaleNone, m.BlockScale.Elements, m.BlockScale.Levels), false
		}
	default:
		if m.BlockScale.Elements == 0 {
			return fmt.Sprintf("block_scale.encoding %q covers 0 elements", m.BlockScale.Encoding), false
		}
		if m.BlockScale.Elements&(m.BlockScale.Elements-1) != 0 {
			return fmt.Sprintf("block_scale.elements=%d is not a power of two", m.BlockScale.Elements), false
		}
		if m.BlockScale.Levels == 0 {
			return fmt.Sprintf("block_scale.encoding %q declares 0 scale levels", m.BlockScale.Encoding), false
		}
	}
	return "", true
}

func fp4FormatDefinition(m FP4Metadata) (string, bool) {
	if m.Encoding == string(FP4FormatE2M1) {
		if m.Exponent.Bits != 2 || m.Exponent.Bias != 1 {
			return fmt.Sprintf("e2m1 elements have a 2-bit exponent with bias 1, got bits=%d bias=%d", m.Exponent.Bits, m.Exponent.Bias), false
		}
	}
	switch m.Format {
	case FP4FormatNVFP4:
		return fp4RequireBlock(m, FP4ScaleE4M3, 16, 2)
	case FP4FormatMXFP4:
		return fp4RequireBlock(m, FP4ScaleE8M0, 32, 1)
	case FP4FormatROCmFP4:
		return fp4RequireBlock(m, FP4ScaleFP16, 32, 1)
	case FP4FormatE2M1:
		// The bare element format pins no block geometry of its own; any coherent scale is valid.
		return "", true
	default:
		return fmt.Sprintf("unknown fp4 format %q", m.Format), false
	}
}

func fp4RequireBlock(m FP4Metadata, enc FP4ScaleEncoding, elements uint32, levels uint8) (string, bool) {
	if m.Encoding != string(FP4FormatE2M1) {
		return fmt.Sprintf("%s carries e2m1 elements, got encoding %q", m.Format, m.Encoding), false
	}
	if m.BlockScale.Encoding != enc || m.BlockScale.Elements != elements || m.BlockScale.Levels != levels {
		return fmt.Sprintf("%s is defined as a %s scale over %d-element blocks with %d scale level(s), got %s over %d with %d",
			m.Format, enc, elements, levels, m.BlockScale.Encoding, m.BlockScale.Elements, m.BlockScale.Levels), false
	}
	return "", true
}

func fp4Verdict(d FP4Disposition, r FP4Reason, m *FP4Metadata, detail string) FP4Result {
	return FP4Result{Disposition: d, Reason: r, Metadata: m, Detail: detail}
}

func (f FP4Format) known() bool {
	switch f {
	case FP4FormatE2M1, FP4FormatNVFP4, FP4FormatMXFP4, FP4FormatROCmFP4:
		return true
	}
	return false
}

func (e FP4ScaleEncoding) known() bool {
	switch e {
	case FP4ScaleNone, FP4ScaleE4M3, FP4ScaleE8M0, FP4ScaleFP16:
		return true
	}
	return false
}

func ROCmFP4MetadataPreset() FP4Metadata {
	return FP4Metadata{
		Schema:      FP4MetadataSchema,
		Format:      FP4FormatROCmFP4,
		Encoding:    "e2m1",
		BlockScale:  FP4BlockScale{Elements: 32, Encoding: FP4ScaleFP16, Levels: 1},
		Exponent:    FP4Exponent{Bits: 2, Bias: 1},
		Accumulator: FP4AccumulatorFP32,
		Hardware: FP4HardwareCapability{
			Runtime:      "rocm",
			Accelerator:  "gfx1151",
			NativeDecode: true,
			NativeGEMM:   true,
		},
		ClaimScope: FP4ClaimArtifact,
	}
}

func (a FP4Accumulator) known() bool {
	switch a {
	case FP4AccumulatorFP16, FP4AccumulatorBF16, FP4AccumulatorFP32:
		return true
	}
	return false
}

func (c FP4ClaimScope) known() bool {
	switch c {
	case FP4ClaimArtifact, FP4ClaimRecipe, FP4ClaimRuntimeDelegated, FP4ClaimMeasuredHardware:
		return true
	}
	return false
}

func ensureJSONEOF(dec *json.Decoder) error {
	var extra any
	if err := dec.Decode(&extra); err != io.EOF {
		if err == nil {
			return fmt.Errorf("multiple JSON values")
		}
		return err
	}
	return nil
}
