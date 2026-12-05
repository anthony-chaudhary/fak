package model

import (
	"errors"
	"fmt"

	"github.com/anthony-chaudhary/fak/internal/compute"
)

func (m *Model) v41AttentionInputNorm(layer int, collapsed []float32, eps float32) ([]float32, error) {
	return m.v41AttentionInputNormWithLeaf(layer, "attn_norm.weight", collapsed, eps)
}

func (m *Model) v41AttentionInputNormWithLeaf(layer int, leaf string, collapsed []float32, eps float32) ([]float32, error) {
	gain := m.tensor(layerName(layer, leaf))
	if len(collapsed) != m.Cfg.HiddenSize || len(collapsed) == 0 || len(gain) != len(collapsed) || !finite32(eps) || eps <= 0 {
		return nil, v41ProjectionOperationErr(layer, leaf, errV41ProjectionResult)
	}
	input := make([]float32, len(collapsed))
	for i, value := range collapsed {
		if !finite32(value) || !finite32(gain[i]) {
			return nil, v41ProjectionOperationErr(layer, leaf, errV41ProjectionResult)
		}
		input[i] = v41RoundBF16(value)
		if !finite32(input[i]) {
			return nil, v41ProjectionOperationErr(layer, leaf, errV41ProjectionResult)
		}
	}
	values := rmsnorm(input, gain, eps)
	for i, value := range values {
		if !finite32(value) {
			return nil, v41ProjectionOperationErr(layer, leaf, errV41ProjectionResult)
		}
		values[i] = v41RoundBF16(value)
		if !finite32(values[i]) {
			return nil, v41ProjectionOperationErr(layer, leaf, errV41ProjectionResult)
		}
	}
	return values, nil
}

type v41FinalNormFunc func([]float32) ([]float32, error)

func (s *Session) v41FinalNormFunc() v41FinalNormFunc {
	normalize := s.v41RMSNormFunc()
	if normalize == nil {
		return nil
	}
	return func(input []float32) ([]float32, error) {
		return normalize("model.norm.weight", input, s.M.Cfg.HiddenSize, "v41-final-norm", -1)
	}
}

type v41QueryNormFunc func(layer int, input []float32) ([]float32, error)

func (s *Session) v41QueryNormFunc() v41QueryNormFunc {
	normalize := s.v41RMSNormFunc()
	if normalize == nil {
		return nil
	}
	return func(layer int, input []float32) ([]float32, error) {
		return normalize(layerName(layer, "attn.wq_a_norm.weight"), input, s.M.Cfg.QLoraRank, "v41-query-norm", layer)
	}
}

func (m *Model) v41QueryNormInPlace(layer int, input []float32, eps float32, normalize v41QueryNormFunc) error {
	return m.v41QueryNormInPlaceWithPublish(layer, input, eps, normalize, nil)
}

func (m *Model) v41QueryNormInPlaceWithPublish(layer int, input []float32, eps float32, normalize v41QueryNormFunc, publish v41BF16BoundaryFunc) error {
	const leaf = "attn.wq_a_norm.weight"
	if m.Cfg.QLoraRank <= 0 || len(input) != m.Cfg.QLoraRank {
		return v41ProjectionOperationErr(layer, leaf, errV41ProjectionResult)
	}
	staged, err := v41LatentNormBF16Publish(layer, leaf, "projection", input, publish)
	if err != nil {
		return err
	}
	var values []float32
	if normalize == nil {
		gain := m.tensor(layerName(layer, leaf))
		if len(gain) != m.Cfg.QLoraRank {
			return v41StageErr(v41StageAttention, layer,
				fmt.Errorf("%w: q-lora norm has %d values, want %d", ErrV41ForwardStage, len(gain), m.Cfg.QLoraRank))
		}
		values = rmsnormCfg(staged, gain, eps, m.Cfg)
	} else {
		values, err = normalize(layer, staged)
	}
	if err == nil && len(values) != len(input) {
		err = errV41ProjectionResult
	}
	if err != nil {
		return v41ProjectionOperationErr(layer, leaf, err)
	}
	rounded, err := v41LatentNormBF16Publish(layer, leaf, "normalization", values, publish)
	if err != nil {
		return err
	}
	copy(input, rounded)
	return nil
}

type v41KVNormFunc func(layer int, input []float32) ([]float32, error)

func (s *Session) v41KVNormFunc() v41KVNormFunc {
	normalize := s.v41RMSNormFunc()
	if normalize == nil {
		return nil
	}
	return func(layer int, input []float32) ([]float32, error) {
		return normalize(layerName(layer, "attn.kv_norm.weight"), input, v41KVLoraRank, "v41-kv-norm", layer)
	}
}

func (m *Model) v41KVNormInPlace(layer int, input []float32, eps float32, normalize v41KVNormFunc) error {
	return m.v41KVNormInPlaceWithPublish(layer, input, eps, normalize, nil)
}

func (m *Model) v41KVNormInPlaceWithPublish(layer int, input []float32, eps float32, normalize v41KVNormFunc, publish v41BF16BoundaryFunc) error {
	const leaf = "attn.kv_norm.weight"
	if len(input) != v41KVLoraRank {
		return v41ProjectionOperationErr(layer, leaf, errV41ProjectionResult)
	}
	staged, err := v41LatentNormBF16Publish(layer, leaf, "projection", input, publish)
	if err != nil {
		return err
	}
	var values []float32
	if normalize == nil {
		gain := m.tensor(layerName(layer, leaf))
		if len(gain) != v41KVLoraRank {
			return v41StageErr(v41StageAttention, layer,
				fmt.Errorf("%w: kv norm has %d values, want %d", ErrV41ForwardStage, len(gain), v41KVLoraRank))
		}
		values = rmsnormCfg(staged, gain, eps, m.Cfg)
	} else {
		values, err = normalize(layer, staged)
	}
	if err == nil && len(values) != len(input) {
		err = errV41ProjectionResult
	}
	if err != nil {
		return v41ProjectionOperationErr(layer, leaf, err)
	}
	rounded, err := v41LatentNormBF16Publish(layer, leaf, "normalization", values, publish)
	if err != nil {
		return err
	}
	copy(input, rounded)
	return nil
}

func v41LatentNormBF16Copy(layer int, leaf, phase string, values []float32) ([]float32, error) {
	out := make([]float32, len(values))
	for i, value := range values {
		if finite32(value) {
			out[i] = v41RoundBF16(value)
			if finite32(out[i]) {
				continue
			}
		}
		return nil, v41ProjectionOperationErr(layer, leaf,
			fmt.Errorf("%w: BF16 %s value[%d] is non-finite or overflows", ErrV41ForwardStage, phase, i))
	}
	return out, nil
}

type v41RMSNormFunc func(name string, input []float32, width int, path string, layer int) ([]float32, error)

func (s *Session) v41RMSNormFunc() v41RMSNormFunc {
	if s == nil || s.M == nil || s.Backend == nil || !s.Backend.Caps().DeviceMemory ||
		s.M.Cfg.LayerNorm || s.M.Cfg.NormGain1p || !compute.BackendSupportsDeviceWeightDtype(s.Backend, compute.F32) {
		return nil
	}
	if eps := float32(s.M.Cfg.RMSNormEps); !finite32(eps) || eps <= 0 {
		return nil
	}
	return func(name string, input []float32, width int, path string, layer int) ([]float32, error) {
		return s.v41RMSNormRows(name, input, width, 1, path, layer, nil)
	}
}

func (s *Session) v41RMSNormRows(name string, input []float32, width, rows int, path string, layer int, finish func([]float32) ([]float32, error)) (result []float32, cause error) {
	return s.v41RMSNormPrepared(name, input, width, rows, path, layer, finish, nil, nil)
}

func (s *Session) v41RMSNormPrepared(name string, input []float32, width, rows int, path string, layer int, finish func([]float32) ([]float32, error), prepared *compute.Tensor, attempt func(compute.Tensor) ([]float32, bool, error)) (result []float32, cause error) {
	s.ensureOpenBackendSession()
	stage := "payload"
	panelComplete := false
	closeSelected := func(primary error) {
		if s.halFailure == nil {
			s.halFailure = primary
		}
		if s.halClosed {
			return
		}
		defer func() { s.halClosed = true; _ = recover() }()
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
	body := func() ([]float32, error) {
		eps := float32(s.M.Cfg.RMSNormEps)
		meta, present := s.M.manifest[name]
		count, countOK := checkedMulInt(rows, width)
		if rows <= 0 || rows > 64 || width <= 0 || !countOK || len(input) != count || !finite32(eps) || eps <= 0 ||
			!present || len(meta.Shape) != 1 || meta.Shape[0] != width {
			return nil, closeFailure(errV41ProjectionResult)
		}
		gain := s.M.tensor(name)
		if len(gain) != width {
			return nil, closeFailure(errV41ProjectionResult)
		}
		for row := 0; row < rows; row++ {
			for i, v := range input[row*width : (row+1)*width] {
				if !finite32(v) || !finite32(gain[i]) {
					return nil, closeFailure(errV41ProjectionResult)
				}
			}
		}
		run := func() (values []float32, err error) {
			var owned []compute.Tensor
			completed := false
			if finish != nil {
				defer v41ReleaseNormPanelTensors(s.Backend, &owned, &err, &completed)
			}
			body := func() (values []float32, err error) {
				stage = "weight upload"
				var weight compute.Tensor
				if prepared != nil && prepared.Buf() != nil {
					weight = *prepared
				} else {
					weight = s.weightHAL(name)
					if prepared != nil {
						*prepared = weight
					}
				}
				if attempt != nil {
					stage = "panel transport"
					if values, selected, err := attempt(weight); selected || err != nil {
						return values, err
					}
				}
				stage = "activation upload"
				shape := []int{width}
				if finish != nil {
					shape = []int{rows, width}
				}
				x := s.uploadHostF32(shape, input, compute.MemoryActivation, "V4.1 RMSNorm activation "+name)
				if finish == nil {
					defer s.Backend.Free(x)
				} else {
					if x.Buf() == nil || x.Backend() != s.Backend || x.Buf() == weight.Buf() {
						return nil, errV41ProjectionResult
					}
					owned = append(owned, x)
					if !v41MHCFreshOutput(s, x, shape, weight) {
						return nil, errV41ProjectionResult
					}
				}
				stage = "rmsnorm"
				y := s.Backend.RMSNorm(x, weight, eps)
				if finish == nil {
					defer s.Backend.Free(y)
				} else if y.Buf() != nil && y.Backend() == s.Backend && y.Buf() != x.Buf() && y.Buf() != weight.Buf() {
					owned = append(owned, y)
				}
				if finish == nil {
					if y.Buf() == nil || y.Dtype != compute.F32 || len(y.Shape) != 1 || y.Shape[0] != width {
						return nil, errV41ProjectionResult
					}
				} else if !v41MHCFreshOutput(s, y, shape, x, weight) {
					return nil, errV41ProjectionResult
				}
				stage = "readback"
				var valid bool
				values, valid = compute.ReadV41RMSNormOutput(s.Backend, y, count)
				if !valid {
					return nil, errV41ProjectionResult
				}
				if finish == nil {
					for _, v := range values {
						if !finite32(v) {
							return nil, errV41ProjectionResult
						}
					}
				}
				return values, nil
			}
			values, err = body()
			completed = true
			return values, err
		}
		result, cause = run()
		if cause != nil {
			return nil, closeFailure(cause)
		}
		if finish != nil {
			for row := 0; row < rows; row++ {
				current := result[row*width : (row+1)*width : (row+1)*width]
				for _, v := range current {
					if !finite32(v) {
						return nil, closeFailure(errV41ProjectionResult)
					}
				}
				published, err := finish(current)
				if err != nil {
					return nil, err
				}
				if len(published) != width {
					return nil, closeFailure(errV41ProjectionResult)
				}
				copy(current, published)
			}
		}
		panelComplete = true
		return result, nil
	}
	if finish != nil {
		defer func() {
			r := recover()
			if finish != nil && !panelComplete && r == nil {
				if cause == nil {
					cause = errV41ProjectionResult
				}
				result, cause = nil, closeFailure(cause)
				return
			}
			if r != nil {
				convert(r)
			}
		}()
		return body()
	}
	var primary any
	complete := false
	func() {
		defer func() { primary = recover() }()
		result, cause = body()
		complete = true
	}()
	if !complete {
		convert(primary)
	}
	return
}

func (s *Session) v41ExpertGateUpFunc() v41ExpertGateUpFunc {
	if s == nil || s.Backend == nil || s.M == nil || !s.Backend.Caps().DeviceMemory {
		return nil
	}
	cfg := s.M.Cfg
	full, geometryErr := v41ForwardGeometry(cfg)
	return func(layer int, stem string, xn []float32) (result []float32, outcome v41ExpertGateUpOutcome, cause error) {
		s.ensureOpenBackendSession()
		closeFailure := func(err error) error {
			closed := &BackendForwardOperationError{Backend: s.Backend.Name(), Forward: ForwardPathKind("deepseek41"), Path: "v41-routed-expert", Layer: layer, Stage: "gate/up", Cause: err}
			s.halFailure = closed
			s.closeBackendOwned()
			return closed
		}
		var primary any
		complete := false
		func() {
			defer func() { primary = recover() }()
			result, outcome, cause = func() ([]float32, v41ExpertGateUpOutcome, error) {
				if geometryErr != nil {
					return nil, v41GateUpError, geometryErr
				}
				gateName := layerName(layer, stem+".w1.weight")
				upName := layerName(layer, stem+".w3.weight")
				out, ok := q4kExpertInputHALWithLimitAndBF16(s, gateName, upName, xn, cfg.MoEIntermediateSize, cfg.HiddenSize, float32(cfg.SwigluLimit), full, layer)
				if !ok {
					return nil, v41GateUpDeclined, nil
				}
				return out, v41GateUpHandled, nil
			}()
			complete = true
		}()
		if !complete {
			r := primary
			if err, ok := r.(error); ok {
				var closed *BackendForwardOperationError
				if errors.As(err, &closed) {
					panic(r)
				}
				var backend *compute.BackendError
				if errors.As(err, &backend) {
					result, outcome, cause = nil, v41GateUpError, closeFailure(err)
					return
				}
			}
			if err, ok := compute.ConvertCUDAPanic(r, "", ""); ok {
				if original, ok := r.(error); ok {
					err = original
				}
				result, outcome, cause = nil, v41GateUpError, closeFailure(err)
				return
			}
			err, ok := r.(error)
			if !ok {
				err = fmt.Errorf("unclassified backend panic: %v", r)
			}
			closeFailure(err)
			panic(r)
		}
		return
	}
}

func (s *Session) v41ExpertDownFunc() v41ExpertDownFunc {
	if s == nil || s.Backend == nil || s.M == nil || !s.Backend.Caps().DeviceMemory {
		return nil
	}
	cfg := s.M.Cfg
	full, geometryErr := v41ForwardGeometry(cfg)
	return func(layer int, stem string, fused []float32) (result []float32, outcome v41ExpertDownOutcome, cause error) {
		s.ensureOpenBackendSession()
		closeFailure := func(err error) error {
			closed := &BackendForwardOperationError{Backend: s.Backend.Name(), Forward: ForwardPathKind("deepseek41"), Path: "v41-routed-expert", Layer: layer, Stage: "down", Cause: err}
			s.halFailure = closed
			s.closeBackendOwned()
			return closed
		}
		var primary any
		complete := false
		func() {
			defer func() { primary = recover() }()
			result, outcome, cause = func() ([]float32, v41ExpertDownOutcome, error) {
				if geometryErr != nil {
					return nil, v41DownError, geometryErr
				}
				downName := layerName(layer, stem+".w2.weight")
				out, ok := q4kExpertDownHALWithBF16(s, downName, fused, cfg.MoEIntermediateSize, cfg.HiddenSize, full, layer)
				if !ok {
					return nil, v41DownDeclined, nil
				}
				return out, v41DownHandled, nil
			}()
			complete = true
		}()
		if !complete {
			r := primary
			if err, ok := r.(error); ok {
				var closed *BackendForwardOperationError
				if errors.As(err, &closed) {
					panic(r)
				}
				var backend *compute.BackendError
				if errors.As(err, &backend) {
					result, outcome, cause = nil, v41DownError, closeFailure(err)
					return
				}
			}
			if err, ok := compute.ConvertCUDAPanic(r, "", ""); ok {
				if original, ok := r.(error); ok {
					err = original
				}
				result, outcome, cause = nil, v41DownError, closeFailure(err)
				return
			}
			err, ok := r.(error)
			if !ok {
				err = fmt.Errorf("unclassified backend panic: %v", r)
			}
			closeFailure(err)
			panic(r)
		}
		return
	}
}

func lastLogits(act *Activations) []float32 {
	if act == nil || len(act.Logits) == 0 {
		return nil
	}
	return act.Logits[len(act.Logits)-1]
}
