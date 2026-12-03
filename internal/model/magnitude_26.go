package model

import "fmt"

// AssessmentVerdict classifies whether a model configuration fits on target hardware.
type AssessmentVerdict string

const (
	AssessmentFits        AssessmentVerdict = "Fits"
	AssessmentDoesNotFit  AssessmentVerdict = "DoesNotFit"
	AssessmentUnsupported AssessmentVerdict = "Unsupported"
)

// LimitingResource identifies the resource that prevented a model from fitting.
type LimitingResource string

const (
	ResourceNone        LimitingResource = ""
	ResourceVRAM        LimitingResource = "vram"
	ResourceRAM         LimitingResource = "ram"
	ResourceContext     LimitingResource = "context"
	ResourceUnsupported LimitingResource = "unsupported"
)

// MemoryBreakdown captures the typed byte components of a model's runtime footprint.
type MemoryBreakdown struct {
	WeightsBytes   int64
	KVCacheBytes   int64
	WorkspaceBytes int64
	OverheadBytes  int64
}

// TotalBytes returns the sum of all memory breakdown components.
func (m MemoryBreakdown) TotalBytes() int64 {
	return m.WeightsBytes + m.KVCacheBytes + m.WorkspaceBytes + m.OverheadBytes
}

// ModelAssessmentInput describes the model footprint and available host/device budgets.
type ModelAssessmentInput struct {
	ModelID            string
	Supported          bool
	UnsupportedReason  string
	RequestedContext   int
	MaxModelContext    int
	AvailableVRAMBytes int64
	AvailableRAMBytes  int64
	Placement          string
	Memory             MemoryBreakdown
}

// ModelAssessment is the typed result of evaluating whether a model fits.
type ModelAssessment struct {
	ModelID          string
	Verdict          AssessmentVerdict
	ServedContext    int
	Placement        string
	Memory           MemoryBreakdown
	LimitingResource LimitingResource
	DeficitBytes     int64
	Reason           string
}

// IsFit reports whether the assessment verdict is Fits.
func (a ModelAssessment) IsFit() bool {
	return a.Verdict == AssessmentFits
}

// AssessModelFit evaluates whether a model fits within context and memory budgets,
// returning a typed Fits, DoesNotFit (with limiting resource and deficit bytes), or Unsupported verdict.
func AssessModelFit(in ModelAssessmentInput) (ModelAssessment, error) {
	if in.RequestedContext < 0 {
		return ModelAssessment{}, fmt.Errorf("model: requested context must be non-negative: %d", in.RequestedContext)
	}
	if in.MaxModelContext < 0 {
		return ModelAssessment{}, fmt.Errorf("model: max model context must be non-negative: %d", in.MaxModelContext)
	}
	if in.AvailableVRAMBytes < 0 || in.AvailableRAMBytes < 0 {
		return ModelAssessment{}, fmt.Errorf("model: available memory budgets must be non-negative (vram=%d ram=%d)", in.AvailableVRAMBytes, in.AvailableRAMBytes)
	}
	if in.Memory.WeightsBytes < 0 || in.Memory.KVCacheBytes < 0 || in.Memory.WorkspaceBytes < 0 || in.Memory.OverheadBytes < 0 {
		return ModelAssessment{}, fmt.Errorf("model: memory breakdown components must be non-negative: %+v", in.Memory)
	}

	if !in.Supported {
		reason := in.UnsupportedReason
		if reason == "" {
			reason = "model architecture or quantization is unsupported"
		}
		return ModelAssessment{
			ModelID:          in.ModelID,
			Verdict:          AssessmentUnsupported,
			Memory:           in.Memory,
			LimitingResource: ResourceUnsupported,
			Reason:           reason,
		}, nil
	}

	if in.MaxModelContext > 0 && in.RequestedContext > in.MaxModelContext {
		return ModelAssessment{
			ModelID:          in.ModelID,
			Verdict:          AssessmentDoesNotFit,
			Placement:        in.Placement,
			Memory:           in.Memory,
			LimitingResource: ResourceContext,
			Reason:           fmt.Sprintf("requested context %d exceeds model max %d", in.RequestedContext, in.MaxModelContext),
		}, nil
	}

	total := in.Memory.TotalBytes()
	if in.AvailableVRAMBytes > 0 && total > in.AvailableVRAMBytes {
		deficit := total - in.AvailableVRAMBytes
		return ModelAssessment{
			ModelID:          in.ModelID,
			Verdict:          AssessmentDoesNotFit,
			Placement:        in.Placement,
			Memory:           in.Memory,
			LimitingResource: ResourceVRAM,
			DeficitBytes:     deficit,
			Reason:           fmt.Sprintf("required %d bytes exceeds available VRAM %d by %d bytes", total, in.AvailableVRAMBytes, deficit),
		}, nil
	}

	if in.AvailableVRAMBytes == 0 && in.AvailableRAMBytes > 0 && total > in.AvailableRAMBytes {
		deficit := total - in.AvailableRAMBytes
		return ModelAssessment{
			ModelID:          in.ModelID,
			Verdict:          AssessmentDoesNotFit,
			Placement:        in.Placement,
			Memory:           in.Memory,
			LimitingResource: ResourceRAM,
			DeficitBytes:     deficit,
			Reason:           fmt.Sprintf("required %d bytes exceeds available RAM %d by %d bytes", total, in.AvailableRAMBytes, deficit),
		}, nil
	}

	return ModelAssessment{
		ModelID:          in.ModelID,
		Verdict:          AssessmentFits,
		ServedContext:    in.RequestedContext,
		Placement:        in.Placement,
		Memory:           in.Memory,
		LimitingResource: ResourceNone,
	}, nil
}
