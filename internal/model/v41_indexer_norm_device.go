package model

import (
	"errors"
	"fmt"
	"math"

	"github.com/anthony-chaudhary/fak/internal/compute"
)

type v41IndexKeyNormFunc func(layer int, input, gain []float32, eps float32) ([]float32, error)

type v41IndexKeyNormBackend interface {
	SupportsV41IndexKeyNorm(width int, eps float32) bool
}

func (s *Session) v41ExactRMSNormFunc(width int, eps float32) v41RMSNormFunc {
	if s == nil || s.M == nil || s.Backend == nil || !s.Backend.Caps().DeviceMemory ||
		s.M.Cfg.LayerNorm || s.M.Cfg.NormGain1p || !compute.BackendSupportsDeviceWeightDtype(s.Backend, compute.F32) ||
		math.Float32bits(float32(s.M.Cfg.RMSNormEps)) != math.Float32bits(eps) {
		return nil
	}
	operation, ok := s.Backend.(compute.V41ExactRMSNormBackend)
	if !ok || !operation.SupportsV41ExactRMSNorm(width, eps) {
		return nil
	}
	return func(name string, input []float32, w int, path string, layer int) (result []float32, cause error) {
		s.ensureOpenBackendSession()
		stage := "payload"
		closeSelected := func(primary error) {
			if s.halFailure == nil {
				s.halFailure = primary
			}
			if s.halClosed {
				return
			}
			// Retirement must not replace the selected operation's failure.
			defer func() {
				s.halClosed = true
				_ = recover()
			}()
			s.closeBackendOwned()
		}
		closeFailure := func(err error) error {
			if s.halFailure != nil {
				closeSelected(s.halFailure)
				return s.halFailure
			}
			closed := &BackendForwardOperationError{Backend: s.Backend.Name(), Forward: ForwardPathKind("deepseek41"), Path: path, Layer: layer, Stage: stage, Cause: err}
			closeSelected(closed)
			return closed
		}
		convert := func(r any) {
			if err, ok := r.(error); ok {
				var closed *BackendForwardOperationError
				if errors.As(err, &closed) {
					closeSelected(err)
					panic(r)
				}
				var backend *compute.BackendError
				if errors.As(err, &backend) {
					result, cause = nil, closeFailure(err)
					return
				}
			}
			if err, ok := compute.ConvertCUDAPanic(r, "", ""); ok {
				if original, ok := r.(error); ok {
					err = original
				}
				result, cause = nil, closeFailure(err)
				return
			}
			err, ok := r.(error)
			if !ok {
				err = fmt.Errorf("unclassified backend panic: %v", r)
			}
			closeFailure(err)
			panic(r)
		}
		completed := false
		var primary any
		func() {
			defer func() { primary = recover() }()
			result, cause = func() ([]float32, error) {
				meta, present := s.M.manifest[name]
				if w != width || len(input) != width || !present || len(meta.Shape) != 1 || meta.Shape[0] != width {
					return nil, closeFailure(errV41ProjectionResult)
				}
				gain := s.M.tensor(name)
				if len(gain) != width {
					return nil, closeFailure(errV41ProjectionResult)
				}
				for i, v := range input {
					if !finite32(v) || !finite32(gain[i]) {
						return nil, closeFailure(errV41ProjectionResult)
					}
				}
				run := func() (result []float32, cause error) {
					var owned []compute.Tensor
					bodyCompleted := false
					defer func() {
						failed := !bodyCompleted || cause != nil
						var cleanupPanic any
						cleanupPresent := false
						for i := len(owned) - 1; i >= 0; i-- {
							returned := false
							func() {
								defer func() {
									r := recover()
									if !returned && !cleanupPresent {
										cleanupPanic, cleanupPresent = r, true
									}
								}()
								s.Backend.Free(owned[i])
								returned = true
							}()
						}
						if !failed && cleanupPresent {
							panic(cleanupPanic)
						}
					}()
					result, cause = func() ([]float32, error) {
						stage = "weight upload"
						weight := s.weightHAL(name)
						stage = "activation upload"
						x := s.uploadHostF32([]int{width}, input, compute.MemoryActivation, "V4.1 RMSNorm activation "+name)
						owned = append(owned, x)
						stage = "rmsnorm"
						y, err := operation.V41ExactRMSNorm(x, weight, eps)
						fresh := y.Buf() != nil && y.Backend() == s.Backend && y.Buf() != x.Buf() && y.Buf() != weight.Buf()
						if fresh {
							owned = append(owned, y)
						}
						if err != nil {
							return nil, err
						}
						if !fresh || y.Dtype != compute.F32 || y.Layout != compute.RowMajor || y.Quant != nil || len(y.Shape) != 1 || y.Shape[0] != width {
							return nil, errV41ProjectionResult
						}
						stage = "readback"
						values, valid := compute.ReadV41RMSNormOutput(s.Backend, y, width)
						if !valid {
							return nil, errV41ProjectionResult
						}
						for _, v := range values {
							if !finite32(v) {
								return nil, errV41ProjectionResult
							}
						}
						return values, nil
					}()
					bodyCompleted = true
					return result, cause
				}
				result, cause = run()
				if cause != nil {
					return nil, closeFailure(cause)
				}
				return result, nil
			}()
			completed = true
		}()
		if !completed {
			convert(primary)
		}
		return result, cause
	}
}

func v41IndexKeyNormOperationErr(layer int, cause error) error {
	if cause == nil {
		cause = errV41ProjectionResult
	}
	return &V41ProjectionOperationError{
		Layer: layer, Leaf: "indexer.k_norm.weight", Stage: string(v41StageIndexer),
		Cause: v41StageErr(v41StageIndexer, layer, cause),
	}
}

func (s *Session) v41IndexKeyNormFunc() v41IndexKeyNormFunc {
	if s == nil || s.M == nil {
		return nil
	}
	width := s.M.Cfg.IndexHeadDim
	eps := float32(s.M.Cfg.RMSNormEps)
	normalize := s.v41ExactRMSNormFunc(width, eps)
	if normalize == nil {
		qualified, ok := s.Backend.(v41IndexKeyNormBackend)
		if width <= 0 || !ok || !qualified.SupportsV41IndexKeyNorm(width, eps) {
			return nil
		}
		if normalize = s.v41RMSNormFunc(); normalize == nil {
			return nil
		}
	}
	return func(layer int, input, gain []float32, suppliedEps float32) (result []float32, cause error) {
		s.ensureOpenBackendSession()
		stage := "payload"
		closeFailure := func(err error) error {
			closed := &BackendForwardOperationError{
				Backend: s.Backend.Name(), Forward: ForwardPathKind("deepseek41"),
				Path: "v41-index-key-norm", Layer: layer, Stage: stage, Cause: err,
			}
			s.halFailure = closed
			s.closeBackendOwned()
			return v41IndexKeyNormOperationErr(layer, closed)
		}
		defer func() {
			if r := recover(); r != nil {
				if err, ok := r.(error); ok {
					var closed *BackendForwardOperationError
					if errors.As(err, &closed) {
						panic(r)
					}
					var backend *compute.BackendError
					if errors.As(err, &backend) {
						result, cause = nil, closeFailure(err)
						return
					}
				}
				if err, ok := compute.ConvertCUDAPanic(r, "", ""); ok {
					if original, ok := r.(error); ok {
						err = original
					}
					result, cause = nil, closeFailure(err)
					return
				}
				if !s.halClosed {
					err, ok := r.(error)
					if !ok {
						err = fmt.Errorf("unclassified backend panic: %v", r)
					}
					closeFailure(err)
				}
				panic(r)
			}
		}()
		if len(input) != width {
			return nil, closeFailure(errV41ProjectionResult)
		}
		for _, value := range input {
			if !finite32(value) {
				return nil, closeFailure(errV41ProjectionResult)
			}
		}

		stage = "canonical operands"
		name := layerName(layer, "indexer.k_norm.weight")
		meta, present := s.M.manifest[name]
		if s.M.Cfg.IndexHeadDim != width || s.M.Cfg.LayerNorm || s.M.Cfg.NormGain1p ||
			!finite32(suppliedEps) || suppliedEps <= 0 ||
			math.Float32bits(suppliedEps) != math.Float32bits(eps) ||
			math.Float32bits(float32(s.M.Cfg.RMSNormEps)) != math.Float32bits(eps) ||
			!present || len(meta.Shape) != 1 || meta.Shape[0] != width || len(gain) != width {
			return nil, closeFailure(errV41ProjectionResult)
		}
		canonical := s.M.tensor(name)
		if len(canonical) != width {
			return nil, closeFailure(errV41ProjectionResult)
		}
		for i, value := range gain {
			if !finite32(value) || !finite32(canonical[i]) || math.Float32bits(value) != math.Float32bits(canonical[i]) {
				return nil, closeFailure(errV41ProjectionResult)
			}
		}
		stage = "rmsnorm"
		values, err := normalize(name, input, width, "v41-index-key-norm", layer)
		if err != nil {
			return nil, v41IndexKeyNormOperationErr(layer, err)
		}
		return values, nil
	}
}

func (m *Model) v41IndexKeyNorm(layer int, input, gain []float32, eps float32, normalize v41IndexKeyNormFunc) ([]float32, error) {
	if normalize == nil {
		if len(gain) == m.Cfg.IndexHeadDim {
			return rmsnormCfg(input, gain, eps, m.Cfg), nil
		}
		return input, nil
	}
	values, err := normalize(layer, input, gain, eps)
	if err == nil && len(values) != m.Cfg.IndexHeadDim {
		err = errV41ProjectionResult
	}
	if err == nil {
		for _, value := range values {
			if !finite32(value) {
				err = errV41ProjectionResult
				break
			}
		}
	}
	if err != nil {
		return nil, v41IndexKeyNormOperationErr(layer, err)
	}
	return values, nil
}
