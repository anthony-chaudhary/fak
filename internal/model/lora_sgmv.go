package model

import (
	"fmt"

	"github.com/anthony-chaudhary/fak/internal/compute"
)

// BuildSGMVSegments groups contiguous token bundle assignments for target into
// SGMV segments and uploads the active adapter A/B matrices to backend.
// Callers must free the returned uploaded tensors when done.
func (s *LoRASet) BuildSGMVSegments(backend compute.Backend, target string, tokenBundles []string) ([]compute.SGMVSegment, []compute.Tensor, error) {
	if s == nil || backend == nil || len(tokenBundles) == 0 {
		return nil, nil, nil
	}
	active := s.activeFor(target)
	if len(active) == 0 {
		return nil, nil, nil
	}

	byBundle := make(map[string]*LoRAAdapter, len(active))
	for _, a := range active {
		if _, dup := byBundle[a.Adapter]; !dup {
			byBundle[a.Adapter] = a
		}
	}

	type uploadedPair struct {
		a, b compute.Tensor
	}
	uploadedMap := make(map[string]uploadedPair, len(byBundle))
	var uploaded []compute.Tensor
	var segments []compute.SGMVSegment

	i := 0
	for i < len(tokenBundles) {
		bundle := tokenBundles[i]
		j := i + 1
		for j < len(tokenBundles) && tokenBundles[j] == bundle {
			j++
		}
		a, ok := byBundle[bundle]
		if ok {
			pair, cached := uploadedMap[bundle]
			if !cached {
				tA := backend.Upload(compute.NewF32(backend, []int{a.Rank, a.In}, a.A), compute.F32)
				tB := backend.Upload(compute.NewF32(backend, []int{a.Out, a.Rank}, a.B), compute.F32)
				pair = uploadedPair{a: tA, b: tB}
				uploadedMap[bundle] = pair
				uploaded = append(uploaded, tA, tB)
			}
			segments = append(segments, compute.SGMVSegment{
				Start: i,
				Len:   j - i,
				A:     pair.a,
				B:     pair.b,
				Scale: a.Scaling(),
			})
		}
		i = j
	}
	return segments, uploaded, nil
}

// ApplyLoRADevice applies active LoRA adapters on device-resident tensors y and x
// when backend implements compute.LoRASGMVBackend, avoiding a host Read() fence.
// Returns (false, nil) when no active LoRA applies or backend lacks SGMV support.
func (m *Model) ApplyLoRADevice(backend compute.Backend, target string, y, x compute.Tensor, tokenBundles []string, in, out int) (bool, error) {
	if m == nil || m.lora == nil || backend == nil || len(tokenBundles) == 0 {
		return false, nil
	}
	sgmv, ok := backend.(compute.LoRASGMVBackend)
	if !ok {
		return false, nil
	}
	segments, uploaded, err := m.lora.BuildSGMVSegments(backend, target, tokenBundles)
	if err != nil {
		return false, err
	}
	defer func() {
		for _, t := range uploaded {
			backend.Free(t)
		}
	}()
	if len(segments) == 0 {
		return false, nil
	}
	if err := sgmv.ApplyLoRASGMV(y, x, segments, len(tokenBundles), in, out); err != nil {
		return false, fmt.Errorf("lora device sgmv (%s): %w", target, err)
	}
	return true, nil
}
