package radixkv

import "errors"

var ErrGDNVerifyStepNotRecorded = errors.New("radixkv: no recorded GDN verify state for rollback step")

// GDNStateTape records recurrent GDN state snapshots across speculative verify
// steps so any rejected suffix rolls back to the exact accepted step state.
type GDNStateTape struct {
	stateSize int
	steps     [][]float32
}

// NewGDNStateTape allocates a tape for recurrent state vectors of length stateSize.
func NewGDNStateTape(stateSize int) *GDNStateTape {
	return &GDNStateTape{stateSize: stateSize}
}

// RecordStep appends a defensive copy of the recurrent state after a verify step.
func (t *GDNStateTape) RecordStep(state []float32) {
	cp := make([]float32, len(state))
	copy(cp, state)
	t.steps = append(t.steps, cp)
}

// RollbackToAccepted restores the state at acceptedSteps (1-indexed count of
// accepted steps, or 0 to reset to empty) and truncates any rejected tail.
func (t *GDNStateTape) RollbackToAccepted(acceptedSteps int) ([]float32, error) {
	if acceptedSteps < 0 || acceptedSteps > len(t.steps) {
		return nil, ErrGDNVerifyStepNotRecorded
	}
	t.steps = t.steps[:acceptedSteps]
	if acceptedSteps == 0 {
		return make([]float32, t.stateSize), nil
	}
	out := make([]float32, len(t.steps[acceptedSteps-1]))
	copy(out, t.steps[acceptedSteps-1])
	return out, nil
}
