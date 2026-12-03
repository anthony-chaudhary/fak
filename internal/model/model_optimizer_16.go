package model

import (
	"errors"
	"fmt"
	"slices"
)

var (
	// ErrEagle3Config indicates an invalid Eagle3 online drafter configuration.
	ErrEagle3Config = errors.New("model: invalid eagle3 online drafter config")
	// ErrEagle3AuxTapMismatch indicates the base-model auxiliary hidden-state taps do not match config.
	ErrEagle3AuxTapMismatch = errors.New("model: eagle3 aux hidden-state tap mismatch")
	// ErrEagle3StepFailure indicates an invalid runner output during an online draft step.
	ErrEagle3StepFailure = errors.New("model: eagle3 online draft step failure")
	// ErrEagle3CommitInvalid indicates a negative or out-of-bounds commit count.
	ErrEagle3CommitInvalid = errors.New("model: eagle3 commit count invalid")
)

// Eagle3DrafterConfig configures an Eagle3 online speculative drafter.
type Eagle3DrafterConfig struct {
	DraftSteps     int
	HiddenSize     int
	AuxLayerIDs    []int
	VocabSize      int
	DraftVocabSize int
	DraftToTarget  []int
	ContextWindow  int
}

// Validate checks that the Eagle3 drafter configuration is internally consistent.
func (c Eagle3DrafterConfig) Validate() error {
	if c.DraftSteps <= 0 || c.HiddenSize <= 0 || c.VocabSize <= 0 || c.ContextWindow <= 0 {
		return fmt.Errorf("%w: draft_steps, hidden_size, vocab_size, and context_window must be > 0", ErrEagle3Config)
	}
	if len(c.AuxLayerIDs) == 0 {
		return fmt.Errorf("%w: aux_layer_ids must be non-empty", ErrEagle3Config)
	}
	seen := make(map[int]bool, len(c.AuxLayerIDs))
	for _, id := range c.AuxLayerIDs {
		if id < 0 {
			return fmt.Errorf("%w: aux layer id %d must be >= 0", ErrEagle3Config, id)
		}
		if seen[id] {
			return fmt.Errorf("%w: duplicate aux layer id %d", ErrEagle3Config, id)
		}
		seen[id] = true
	}
	effectiveDraftVocab := c.DraftVocabSize
	if effectiveDraftVocab < 0 || effectiveDraftVocab > c.VocabSize {
		return fmt.Errorf("%w: draft_vocab_size (%d) must be in [0, %d]", ErrEagle3Config, c.DraftVocabSize, c.VocabSize)
	}
	if effectiveDraftVocab > 0 && effectiveDraftVocab < c.VocabSize {
		if len(c.DraftToTarget) != effectiveDraftVocab {
			return fmt.Errorf("%w: draft_to_target length (%d) must equal draft_vocab_size (%d)", ErrEagle3Config, len(c.DraftToTarget), effectiveDraftVocab)
		}
		for i, targetID := range c.DraftToTarget {
			if targetID < 0 || targetID >= c.VocabSize {
				return fmt.Errorf("%w: draft_to_target[%d]=%d out of range [0, %d)", ErrEagle3Config, i, targetID, c.VocabSize)
			}
		}
	}
	return nil
}

// Eagle3StepInput is the per-step input to an Eagle3 online drafter runner.
type Eagle3StepInput struct {
	StepIndex  int
	TokenID    uint32
	PrevHidden []float32
	AuxTaps    [][]float32
	ContextLen int
}

// Eagle3StepOutput is the per-step output from an Eagle3 online drafter runner.
type Eagle3StepOutput struct {
	NextHidden []float32
	Logits     []float32
}

// Eagle3StepRunner executes a single autoregressive online draft step.
type Eagle3StepRunner interface {
	Step(in Eagle3StepInput) (Eagle3StepOutput, error)
}

// Eagle3OnlineDrafter manages the online state and step loop for Eagle3 drafting.
type Eagle3OnlineDrafter struct {
	cfg          Eagle3DrafterConfig
	runner       Eagle3StepRunner
	contextLen   int
	committedLen int
	lastHidden   []float32
	lastDraft    []uint32
}

// NewEagle3OnlineDrafter constructs and validates an Eagle3 online drafter.
func NewEagle3OnlineDrafter(cfg Eagle3DrafterConfig, runner Eagle3StepRunner) (*Eagle3OnlineDrafter, error) {
	if runner == nil {
		return nil, fmt.Errorf("%w: runner must not be nil", ErrEagle3Config)
	}
	if err := cfg.Validate(); err != nil {
		return nil, err
	}
	cfgCopy := cfg
	cfgCopy.AuxLayerIDs = slices.Clone(cfg.AuxLayerIDs)
	cfgCopy.DraftToTarget = slices.Clone(cfg.DraftToTarget)
	return &Eagle3OnlineDrafter{
		cfg:    cfgCopy,
		runner: runner,
	}, nil
}

// ContextLen returns the current committed context length tracked by the drafter.
func (d *Eagle3OnlineDrafter) ContextLen() int {
	return d.contextLen
}

// CommittedLen returns the total number of committed tokens observed across rounds.
func (d *Eagle3OnlineDrafter) CommittedLen() int {
	return d.committedLen
}

// LastDraft returns a copy of the most recently proposed target-vocab token IDs.
func (d *Eagle3OnlineDrafter) LastDraft() []uint32 {
	return slices.Clone(d.lastDraft)
}

// Reset clears ephemeral hidden and draft state while preserving committed context counters.
func (d *Eagle3OnlineDrafter) Reset() {
	d.lastHidden = nil
	d.lastDraft = nil
}

// ProposeRound runs DraftSteps online steps starting from anchorToken and base-model auxTaps.
func (d *Eagle3OnlineDrafter) ProposeRound(anchorToken uint32, auxTaps [][]float32) ([]uint32, error) {
	if len(auxTaps) != len(d.cfg.AuxLayerIDs) {
		return nil, fmt.Errorf("%w: got %d layers, want %d", ErrEagle3AuxTapMismatch, len(auxTaps), len(d.cfg.AuxLayerIDs))
	}
	for i, tap := range auxTaps {
		if len(tap) != d.cfg.HiddenSize {
			return nil, fmt.Errorf("%w: layer %d hidden len %d != %d", ErrEagle3AuxTapMismatch, i, len(tap), d.cfg.HiddenSize)
		}
	}

	expectedLogitLen := d.cfg.VocabSize
	if d.cfg.DraftVocabSize > 0 {
		expectedLogitLen = d.cfg.DraftVocabSize
	}

	proposed := make([]uint32, d.cfg.DraftSteps)
	curToken := anchorToken
	var prevHidden []float32

	for step := 0; step < d.cfg.DraftSteps; step++ {
		var stepAux [][]float32
		if step == 0 {
			stepAux = auxTaps
		}
		out, err := d.runner.Step(Eagle3StepInput{
			StepIndex:  step,
			TokenID:    curToken,
			PrevHidden: prevHidden,
			AuxTaps:    stepAux,
			ContextLen: d.contextLen + step,
		})
		if err != nil {
			return nil, err
		}
		if len(out.NextHidden) != d.cfg.HiddenSize {
			return nil, fmt.Errorf("%w: step %d hidden len %d != %d", ErrEagle3StepFailure, step, len(out.NextHidden), d.cfg.HiddenSize)
		}
		if len(out.Logits) != expectedLogitLen {
			return nil, fmt.Errorf("%w: step %d logits len %d != %d", ErrEagle3StepFailure, step, len(out.Logits), expectedLogitLen)
		}

		draftID := eagle3Argmax(out.Logits)
		targetID := draftID
		if len(d.cfg.DraftToTarget) > 0 {
			targetID = uint32(d.cfg.DraftToTarget[draftID])
		}
		proposed[step] = targetID
		curToken = targetID
		prevHidden = out.NextHidden
	}

	d.lastHidden = slices.Clone(prevHidden)
	d.lastDraft = slices.Clone(proposed)
	return proposed, nil
}

// Commit advances committed context state by acceptedCount tokens and clears ephemeral draft state.
func (d *Eagle3OnlineDrafter) Commit(acceptedCount int) error {
	if acceptedCount < 0 {
		return fmt.Errorf("%w: %d", ErrEagle3CommitInvalid, acceptedCount)
	}
	if len(d.lastDraft) > 0 && acceptedCount > len(d.lastDraft) {
		return fmt.Errorf("%w: accepted %d > proposed %d", ErrEagle3CommitInvalid, acceptedCount, len(d.lastDraft))
	}
	d.committedLen += acceptedCount
	d.contextLen += acceptedCount
	if d.contextLen > d.cfg.ContextWindow {
		d.contextLen = d.cfg.ContextWindow
	}
	d.Reset()
	return nil
}

func eagle3Argmax(logits []float32) uint32 {
	bestIdx := 0
	bestVal := logits[0]
	for i := 1; i < len(logits); i++ {
		if logits[i] > bestVal {
			bestVal = logits[i]
			bestIdx = i
		}
	}
	return uint32(bestIdx)
}
