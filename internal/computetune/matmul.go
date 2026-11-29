package computetune

import (
	"context"
	"errors"
	"runtime"

	"github.com/anthony-chaudhary/fak/internal/compute"
)

// MatMulInputs resolves the resident tensors associated with a replay profile.
// Keeping inputs outside Profile makes traces replayable without embedding model data.
type MatMulInputs func(Profile) (weight, input compute.Tensor, err error)

// MatMulImplementation adapts a real compute Backend MatMul implementation to the
// offline candidate contract. Run performs the actual operation and reads its result.
type MatMulImplementation struct {
	CandidateID string
	Backend     compute.Backend
	Inputs      MatMulInputs
}

// ID returns the candidate ID used in manifest entries and tuning reports.
func (c MatMulImplementation) ID() string { return c.CandidateID }

// Run executes the adapted backend GEMM for one profile and frees the output
// buffer when it returns. When ctx carries a TrialSpec (via TuneAudited /
// PostTimingCheck), it allocates a fresh pointer-poisoned input tensor with
// deterministic per-trial content variation so H4 pointer/profile caches fail.
func (c MatMulImplementation) Run(ctx context.Context, profile Profile) ([]float32, error) {
	if profile.Operation != OpMatMul {
		return nil, errors.New("computetune: candidate only supports matmul")
	}
	if c.Backend == nil || c.Inputs == nil {
		return nil, errors.New("computetune: incomplete matmul candidate")
	}
	weight, input, err := c.Inputs(profile)
	if err != nil {
		return nil, err
	}
	if trial, ok := TrialFromContext(ctx); ok {
		vals := c.Backend.Read(input)
		decoy := make([]float32, len(vals)+int(trial.PointerSalt%17)+1)
		if len(decoy) > 0 {
			decoy[0] = float32(trial.TrialIndex + 1)
		}
		perturbed := make([]float32, len(vals))
		for i, v := range vals {
			perturbed[i] = v*float32(trial.Scale) + trialJitter(trial.Seed, i)
		}
		freshIn := compute.NewF32(c.Backend, input.Shape, perturbed)
		defer c.Backend.Free(freshIn)
		output := c.Backend.MatMul(weight, freshIn)
		defer c.Backend.Free(output)
		res := append([]float32(nil), c.Backend.Read(output)...)
		runtime.KeepAlive(decoy)
		return res, nil
	}
	output := c.Backend.MatMul(weight, input)
	defer c.Backend.Free(output)
	return append([]float32(nil), c.Backend.Read(output)...), nil
}

// RunScaled executes the GEMM with the activations multiplied by scale; the
// (possibly quantized) weights are used as-is.
func (c MatMulImplementation) RunScaled(_ context.Context, profile Profile, scale float64) ([]float32, error) {
	if profile.Operation != OpMatMul {
		return nil, errors.New("computetune: candidate only supports matmul")
	}
	if c.Backend == nil || c.Inputs == nil {
		return nil, errors.New("computetune: incomplete matmul candidate")
	}
	weight, input, err := c.Inputs(profile)
	if err != nil {
		return nil, err
	}
	vals := c.Backend.Read(input)
	scaled := make([]float32, len(vals))
	for i, v := range vals {
		scaled[i] = v * float32(scale)
	}
	in := compute.NewF32(c.Backend, input.Shape, scaled)
	output := c.Backend.MatMul(weight, in)
	defer c.Backend.Free(output)
	return c.Backend.Read(output), nil
}
