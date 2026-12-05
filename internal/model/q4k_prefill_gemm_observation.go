package model

import (
	"strings"

	"github.com/anthony-chaudhary/fak/internal/metalgemm"
)

const (
	Q4KPrefillGEMMNone = "none"
	// Q4KPrefillGEMMCPU: the batched prefill served its Q4_K projections with CPU q4kGemm.
	Q4KPrefillGEMMCPU = "cpu"
	// Q4KPrefillGEMMTokenLoop: the prompt ran one full decode forward per token.
	Q4KPrefillGEMMTokenLoop = "token_loop"
)

const q4kPrefillGEMMMaxLabels = 4

func (s *Session) qwen35HybridMetalResidentPrefill() bool {
	if s == nil || s.Backend != nil || !s.Q4K || !s.MetalQ4K {
		return false
	}
	if s.qwen35HAL != nil && s.qwen35HAL.sequenceAccepted {
		return true
	}
	return metalgemm.Available()
}

func (s *Session) observeQ4KPrefillGEMM(label string) {
	if s == nil || label == "" {
		return
	}
	for _, seen := range s.q4kPrefillGEMMLabels {
		if seen == label {
			return
		}
	}
	if len(s.q4kPrefillGEMMLabels) >= q4kPrefillGEMMMaxLabels {
		return
	}
	// Full-slice expression: always reallocate so a copied Session never shares backing.
	n := len(s.q4kPrefillGEMMLabels)
	s.q4kPrefillGEMMLabels = append(s.q4kPrefillGEMMLabels[:n:n], label)
}

func (s *Session) ResetQ4KPrefillGEMMObservation() {
	if s == nil {
		return
	}
	s.q4kPrefillGEMMLabels = nil
}

func (s *Session) Q4KPrefillGEMMObservation() string {
	if s == nil || len(s.q4kPrefillGEMMLabels) == 0 {
		return Q4KPrefillGEMMNone
	}
	return strings.Join(s.q4kPrefillGEMMLabels, "+")
}

// Q4KPrefillGEMMHALPanel labels a HAL prefill that took the prompt panel.
const Q4KPrefillGEMMHALPanel = "hal_panel"

func promptPanelRouteLabel(r promptPanelWitnessReason) string {
	if r == promptPanelSelected {
		return Q4KPrefillGEMMHALPanel
	}
	return Q4KPrefillGEMMTokenLoop + "(" + promptPanelReasonNames[r] + ")"
}
