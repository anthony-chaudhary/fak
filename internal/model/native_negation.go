package model

import "fmt"

type NegationPrimitive interface {
	Name() string
	Apply(state []float64) ([]float64, error)
	ParameterCount() int
	OperationCount(width int) int
}

type LearnedInvolutionPrimitive struct{ Operator NegationOperator }

func (p LearnedInvolutionPrimitive) Name() string { return "learned_involution" }
func (p LearnedInvolutionPrimitive) Apply(state []float64) ([]float64, error) {
	return p.Operator.Apply(state)
}
func (p LearnedInvolutionPrimitive) ParameterCount() int {
	n := 0
	for _, row := range p.Operator.Matrix {
		n += len(row)
	}
	return n
}
func (p LearnedInvolutionPrimitive) OperationCount(width int) int { return width * width }

type PhaseNegationPrimitive struct{}

func (PhaseNegationPrimitive) Name() string                 { return "pi_phase" }
func (PhaseNegationPrimitive) ParameterCount() int          { return 0 }
func (PhaseNegationPrimitive) OperationCount(width int) int { return width }
func (PhaseNegationPrimitive) Apply(state []float64) ([]float64, error) {
	if len(state) == 0 || len(state)%2 != 0 {
		return nil, fmt.Errorf("phase negation requires non-empty complex coordinate pairs")
	}
	out := make([]float64, len(state))
	for i, v := range state {
		out[i] = -v
	}
	return out, nil
}

type PolarityChannelPrimitive struct{}

func (PolarityChannelPrimitive) Name() string           { return "polarity_channel" }
func (PolarityChannelPrimitive) ParameterCount() int    { return 0 }
func (PolarityChannelPrimitive) OperationCount(int) int { return 1 }
func (PolarityChannelPrimitive) Apply(state []float64) ([]float64, error) {
	if len(state) < 2 {
		return nil, fmt.Errorf("polarity channel requires content plus polarity")
	}
	out := append([]float64(nil), state...)
	out[len(out)-1] = -out[len(out)-1]
	return out, nil
}

func DefaultNegationPrimitives() ([]NegationPrimitive, error) {
	op, err := NewNegationOperator(NegationStrict, true)
	if err != nil {
		return nil, err
	}
	return []NegationPrimitive{
		LearnedInvolutionPrimitive{Operator: op},
		PhaseNegationPrimitive{},
		PolarityChannelPrimitive{},
	}, nil
}
