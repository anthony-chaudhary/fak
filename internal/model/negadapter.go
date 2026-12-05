package model

import (
	"fmt"
	"math"
)

const MaxNegAdapterRank = 8

type NegAdapterRoute struct {
	DetectorFired  bool
	AdapterApplied bool
	AdapterMACs    int
}

type NegAdapter struct {
	Probe   NegationProbeArtifact
	Adapter *LoRAAdapter
	Layer   int
	Enabled bool
}

func NewNegAdapter(probe NegationProbeArtifact, adapter *LoRAAdapter) (*NegAdapter, error) {
	if adapter == nil {
		return nil, fmt.Errorf("negation adapter is nil")
	}
	if err := adapter.validate(); err != nil {
		return nil, err
	}
	if probe.Version != "fak-negation-probe/1" || probe.Layer < 0 || len(probe.Weights) == 0 || probe.Threshold <= 0 || probe.Threshold >= 1 {
		return nil, fmt.Errorf("invalid negation probe artifact")
	}
	if adapter.Rank > MaxNegAdapterRank {
		return nil, fmt.Errorf("negation adapter rank %d exceeds maximum %d", adapter.Rank, MaxNegAdapterRank)
	}
	if adapter.In != len(probe.Weights) || adapter.Out != adapter.In {
		return nil, fmt.Errorf("negation adapter shape out=%d in=%d does not match residual width %d", adapter.Out, adapter.In, len(probe.Weights))
	}
	return &NegAdapter{Probe: probe, Adapter: adapter, Layer: probe.Layer, Enabled: true}, nil
}

func (a *NegAdapter) ParameterCount() int {
	if a == nil || a.Adapter == nil {
		return 0
	}
	return len(a.Adapter.A) + len(a.Adapter.B)
}

func (a *NegAdapter) Apply(layer int, hidden []float32) NegAdapterRoute {
	if a == nil || !a.Enabled || a.Adapter == nil || layer != a.Layer || len(hidden) != len(a.Probe.Weights) {
		return NegAdapterRoute{}
	}
	z := a.Probe.Bias
	for i, weight := range a.Probe.Weights {
		z += weight * float64(hidden[i])
	}
	fired := 1/(1+math.Exp(-z)) >= a.Probe.Threshold
	if !fired {
		return NegAdapterRoute{}
	}
	delta := a.Adapter.Delta(hidden)
	for i := range hidden {
		hidden[i] += delta[i]
	}
	return NegAdapterRoute{
		DetectorFired:  true,
		AdapterApplied: true,
		AdapterMACs:    a.Adapter.Rank * (a.Adapter.In + a.Adapter.Out),
	}
}

// Hook exposes the adapter through the model's gated residual-hook seam.
func (a *NegAdapter) Hook() ResidualHook {
	return func(layer int, hidden []float32) { a.Apply(layer, hidden) }
}
