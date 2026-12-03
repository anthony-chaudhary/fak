package model

import (
	"errors"
	"fmt"
	"math"
	"slices"
)

var (
	// ErrDFlashHeadConfig indicates an invalid DFlash diffusion head or scheduler configuration.
	ErrDFlashHeadConfig = errors.New("model: invalid dflash diffusion head config")
	// ErrDFlashHeadTapMismatch indicates target-layer tap count disagrees with configuration.
	ErrDFlashHeadTapMismatch = errors.New("model: dflash diffusion head tap mismatch")
	// ErrDFlashHeadStepOutput indicates an invalid denoising step output shape.
	ErrDFlashHeadStepOutput = errors.New("model: dflash diffusion head step output invalid")
	// ErrDFlashHeadCommitInvalid indicates a negative or out-of-range commit count.
	ErrDFlashHeadCommitInvalid = errors.New("model: dflash diffusion head commit invalid")
)

// DFlashScheduleKind selects the unmasking schedule across diffusion denoising steps.
type DFlashScheduleKind string

const (
	DFlashScheduleLinear  DFlashScheduleKind = "linear"
	DFlashScheduleCosine  DFlashScheduleKind = "cosine"
	DFlashScheduleOneStep DFlashScheduleKind = "one_step"
)

// DFlashDiffusionHeadConfig configures a DFlash diffusion drafter head and scheduler.
type DFlashDiffusionHeadConfig struct {
	BlockSize           int
	DiffusionSteps      int
	MaskTokenID         uint32
	TargetLayerIDs      []int
	Schedule            DFlashScheduleKind
	ConfidenceThreshold float32
	ContextWindow       int
}

// Validate checks that the DFlash diffusion head configuration is valid.
func (c DFlashDiffusionHeadConfig) Validate() error {
	if c.BlockSize <= 0 || c.DiffusionSteps <= 0 || c.ContextWindow <= 0 {
		return fmt.Errorf("%w: block_size, diffusion_steps, and context_window must be > 0", ErrDFlashHeadConfig)
	}
	if len(c.TargetLayerIDs) == 0 {
		return fmt.Errorf("%w: target_layer_ids must be non-empty", ErrDFlashHeadConfig)
	}
	if c.ConfidenceThreshold < 0 || c.ConfidenceThreshold > 1 {
		return fmt.Errorf("%w: confidence_threshold (%v) must be in [0, 1]", ErrDFlashHeadConfig, c.ConfidenceThreshold)
	}
	switch c.Schedule {
	case "", DFlashScheduleLinear, DFlashScheduleCosine, DFlashScheduleOneStep:
	default:
		return fmt.Errorf("%w: unsupported schedule %q", ErrDFlashHeadConfig, c.Schedule)
	}
	if c.Schedule == DFlashScheduleOneStep && c.DiffusionSteps != 1 {
		return fmt.Errorf("%w: one_step schedule requires diffusion_steps=1, got %d", ErrDFlashHeadConfig, c.DiffusionSteps)
	}
	return nil
}

// DFlashHeadStepInput is the per-denoising-step input passed to the DFlash head runner.
type DFlashHeadStepInput struct {
	StepIndex   int
	AnchorToken uint32
	BlockTokens []uint32
	Unmasked    []bool
	TargetTaps  [][]float32
	ContextLen  int
}

// DFlashHeadStepOutput holds predicted tokens and per-position confidence scores [0, 1].
type DFlashHeadStepOutput struct {
	PredictedTokens []uint32
	Confidences     []float32
}

// DFlashHeadRunner executes one parallel denoising step over the draft block.
type DFlashHeadRunner interface {
	DenoiseStep(in DFlashHeadStepInput) (DFlashHeadStepOutput, error)
}

// DFlashDraftStats summarizes the denoising execution for a single drafted block.
type DFlashDraftStats struct {
	StepsExecuted int
	EarlyStopped  bool
}

// DFlashDiffusionHead schedules and executes DFlash block-diffusion drafting.
type DFlashDiffusionHead struct {
	cfg          DFlashDiffusionHeadConfig
	runner       DFlashHeadRunner
	contextLen   int
	committedLen int
}

// NewDFlashDiffusionHead constructs and validates a DFlash diffusion drafter head.
func NewDFlashDiffusionHead(cfg DFlashDiffusionHeadConfig, runner DFlashHeadRunner) (*DFlashDiffusionHead, error) {
	if runner == nil {
		return nil, fmt.Errorf("%w: runner must not be nil", ErrDFlashHeadConfig)
	}
	if err := cfg.Validate(); err != nil {
		return nil, err
	}
	cfgCopy := cfg
	if cfgCopy.Schedule == "" {
		cfgCopy.Schedule = DFlashScheduleLinear
	}
	cfgCopy.TargetLayerIDs = slices.Clone(cfg.TargetLayerIDs)
	return &DFlashDiffusionHead{
		cfg:    cfgCopy,
		runner: runner,
	}, nil
}

// ContextLen returns the committed context length tracked by the scheduler.
func (h *DFlashDiffusionHead) ContextLen() int {
	return h.contextLen
}

// CommittedLen returns the total number of committed tokens observed.
func (h *DFlashDiffusionHead) CommittedLen() int {
	return h.committedLen
}

// UnmaskTargetCount returns the cumulative number of block positions that must be
// unmasked after completing the given 0-based denoising step.
func (h *DFlashDiffusionHead) UnmaskTargetCount(step int) int {
	if step < 0 {
		return 0
	}
	if step >= h.cfg.DiffusionSteps-1 || h.cfg.Schedule == DFlashScheduleOneStep {
		return h.cfg.BlockSize
	}
	progress := float64(step+1) / float64(h.cfg.DiffusionSteps)
	var ratio float64
	switch h.cfg.Schedule {
	case DFlashScheduleCosine:
		// Cosine unmasking starts gradual and accelerates toward final steps.
		ratio = 1.0 - math.Cos(progress*math.Pi*0.5)
	default:
		ratio = progress
	}
	count := int(math.Ceil(ratio * float64(h.cfg.BlockSize)))
	if count < 1 {
		count = 1
	}
	if count > h.cfg.BlockSize {
		count = h.cfg.BlockSize
	}
	return count
}

// DraftBlock runs the scheduled denoising loop over BlockSize masked positions.
func (h *DFlashDiffusionHead) DraftBlock(anchorToken uint32, targetTaps [][]float32) ([]uint32, DFlashDraftStats, error) {
	if len(targetTaps) != len(h.cfg.TargetLayerIDs) {
		return nil, DFlashDraftStats{}, fmt.Errorf("%w: got %d taps, want %d", ErrDFlashHeadTapMismatch, len(targetTaps), len(h.cfg.TargetLayerIDs))
	}

	blockTokens := make([]uint32, h.cfg.BlockSize)
	for i := range blockTokens {
		blockTokens[i] = h.cfg.MaskTokenID
	}
	unmasked := make([]bool, h.cfg.BlockSize)
	unmaskedCount := 0
	stats := DFlashDraftStats{}

	for step := 0; step < h.cfg.DiffusionSteps; step++ {
		out, err := h.runner.DenoiseStep(DFlashHeadStepInput{
			StepIndex:   step,
			AnchorToken: anchorToken,
			BlockTokens: slices.Clone(blockTokens),
			Unmasked:    slices.Clone(unmasked),
			TargetTaps:  targetTaps,
			ContextLen:  h.contextLen,
		})
		if err != nil {
			return nil, DFlashDraftStats{}, err
		}
		if len(out.PredictedTokens) != h.cfg.BlockSize || len(out.Confidences) != h.cfg.BlockSize {
			return nil, DFlashDraftStats{}, fmt.Errorf("%w: step %d got tokens=%d conf=%d, want %d", ErrDFlashHeadStepOutput, step, len(out.PredictedTokens), len(out.Confidences), h.cfg.BlockSize)
		}
		stats.StepsExecuted = step + 1

		// Confidence-gated unmasking if threshold > 0.
		if h.cfg.ConfidenceThreshold > 0 {
			for i := 0; i < h.cfg.BlockSize; i++ {
				if !unmasked[i] && out.Confidences[i] >= h.cfg.ConfidenceThreshold {
					blockTokens[i] = out.PredictedTokens[i]
					unmasked[i] = true
					unmaskedCount++
				}
			}
		}

		// Ensure at least the schedule's cumulative target count is unmasked.
		targetCount := h.UnmaskTargetCount(step)
		for unmaskedCount < targetCount {
			bestIdx := -1
			bestConf := float32(-math.MaxFloat32)
			for i := 0; i < h.cfg.BlockSize; i++ {
				if !unmasked[i] && out.Confidences[i] > bestConf {
					bestConf = out.Confidences[i]
					bestIdx = i
				}
			}
			if bestIdx < 0 {
				break
			}
			blockTokens[bestIdx] = out.PredictedTokens[bestIdx]
			unmasked[bestIdx] = true
			unmaskedCount++
		}

		if unmaskedCount == h.cfg.BlockSize {
			stats.EarlyStopped = step < h.cfg.DiffusionSteps-1
			break
		}
	}

	return blockTokens, stats, nil
}

// Commit absorbs acceptedCount newly committed tokens into the context window.
func (h *DFlashDiffusionHead) Commit(acceptedCount int) error {
	if acceptedCount < 0 || acceptedCount > h.cfg.BlockSize {
		return fmt.Errorf("%w: accepted %d out of [0, %d]", ErrDFlashHeadCommitInvalid, acceptedCount, h.cfg.BlockSize)
	}
	h.committedLen += acceptedCount
	h.contextLen += acceptedCount
	if h.contextLen > h.cfg.ContextWindow {
		h.contextLen = h.cfg.ContextWindow
	}
	return nil
}
