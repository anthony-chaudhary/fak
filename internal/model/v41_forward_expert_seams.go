package model

type v41ExpertGateUpOutcome uint8

const (
	v41GateUpDeclined v41ExpertGateUpOutcome = iota
	v41GateUpHandled
	// v41GateUpError: a selected device execution failed; it must remain visible.
	v41GateUpError
)

type v41ExpertGateUpFunc func(layer int, stem string, xn []float32) ([]float32, v41ExpertGateUpOutcome, error)

func v41DeviceOnlyGateUp(s *Session, f v41ExpertGateUpFunc) v41ExpertGateUpFunc {
	return func(layer int, stem string, xn []float32) ([]float32, v41ExpertGateUpOutcome, error) {
		if f != nil {
			y, outcome, err := f(layer, stem, xn)
			if outcome != v41GateUpDeclined {
				return y, outcome, err
			}
		}
		return nil, v41GateUpError, s.v41DeviceOnlyDeclined(layer, "routed-expert-gate-up")
	}
}

type v41ExpertDownOutcome uint8

const (
	v41DownDeclined v41ExpertDownOutcome = iota
	v41DownHandled
	// v41DownError: a selected device execution failed; it must remain visible.
	v41DownError
)

type v41ExpertDownFunc func(layer int, stem string, fused []float32) ([]float32, v41ExpertDownOutcome, error)
