package model

import (
	"errors"
	"fmt"

	"github.com/anthony-chaudhary/fak/internal/compute"
	"github.com/anthony-chaudhary/fak/internal/model/ffn"
)

type v41ExpertPanelOutcome uint8

const (
	v41PanelDeclined v41ExpertPanelOutcome = iota
	v41PanelHandled
	// v41PanelError: a selected device execution failed; it must remain visible.
	v41PanelError
)

type v41ExpertPanelFunc func(layer int, stem string, rows []v41ExpertRow, inputs [][]float32, weights []float32) ([][]float32, v41ExpertPanelOutcome, error)

func v41PrefillExpertPanelQualified(backend compute.Backend) bool {
	if backend == nil {
		return false
	}
	if qualified, ok := backend.(interface{ V41PrefillExpertPanelQualified() bool }); ok {
		return qualified.V41PrefillExpertPanelQualified()
	}
	return backend.Name() != "cuda"
}

func v41NextPrefillExpertPanelChunk(rows []v41ExpertRow, first, maxRows int) (last int, done bool) {
	remaining := len(rows) - first
	if remaining < 2 {
		return len(rows), true
	}
	last = first + maxRows
	if last > len(rows) {
		last = len(rows)
	}
	if len(rows)-last == 1 && last-first >= 3 {
		last--
	}
	return last, false
}

func v41PlanPrefillExpertPanelChunks(rows []v41ExpertRow, maxRows int) [][]v41ExpertRow {
	if len(rows) < 2 || maxRows < 2 {
		return nil
	}
	var chunks [][]v41ExpertRow
	for first := 0; first < len(rows); {
		last, done := v41NextPrefillExpertPanelChunk(rows, first, maxRows)
		if done {
			break
		}
		chunks = append(chunks, rows[first:last])
		first = last
	}
	return chunks
}

func v41PrefillExpertPanelOracle(xnByToken [][]float32, perTokenPicks [][]routePick, cfg Config, triple func(expert int) ([]float32, []float32, []float32, error)) ([][]float32, error) {
	H, I := cfg.HiddenSize, cfg.MoEIntermediateSize
	seq := len(perTokenPicks)
	out := make([][]float32, seq)
	for t := range out {
		out[t] = make([]float32, H)
	}
	slots := 0
	for _, picks := range perTokenPicks {
		slots += len(picks)
	}
	unweighted := make([][][]float32, seq)
	outputs := make([][]float32, slots)
	at := 0
	for t, picks := range perTokenPicks {
		end := at + len(picks)
		unweighted[t] = outputs[at:end:end]
		at = end
	}
	contract := func(r v41ExpertRow, w1, w3, w2 []float32) {
		y := v41SwiGLUParallel(w1, w3, w2, xnByToken[r.Token], I, H, cfg)
		unweighted[r.Token][r.Slot] = y
	}
	for _, g := range v41PlanExpertGroups(perTokenPicks) {
		w1, w3, w2, err := triple(g.Expert)
		if err != nil {
			return nil, err
		}
		chunks := v41PlanPrefillExpertPanelChunks(g.Rows, compute.V41PrefillExpertPanelMaxRows)
		for _, chunk := range chunks {
			for _, r := range chunk {
				contract(r, w1, w3, w2)
			}
		}
		// Rows the chunker left behind (a group of one) keep the per-row stream.
		if len(chunks) == 0 {
			for _, r := range g.Rows {
				contract(r, w1, w3, w2)
			}
		}
	}
	for t, picks := range perTokenPicks {
		dst := out[t]
		for slot, pick := range picks {
			y := unweighted[t][slot]
			if y == nil {
				return nil, fmt.Errorf("v41 prefill expert panel oracle: pick (token=%d,slot=%d,expert=%d) was not materialized", t, slot, pick.expert)
			}
			if err := ffn.AddScaled(dst, y, pick.weight); err != nil {
				return nil, err
			}
		}
	}
	return out, nil
}

func (s *Session) v41ExpertPanelFunc() v41ExpertPanelFunc {
	if s == nil || s.Backend == nil || s.M == nil || !s.Backend.Caps().DeviceMemory {
		return nil
	}
	panel, ok := s.Backend.(compute.V41PrefillExpertPanelBackend)
	if !ok || !v41PrefillExpertPanelQualified(s.Backend) {
		return nil
	}
	cfg := s.M.Cfg
	full, geometryErr := v41ForwardGeometry(cfg)
	H, I := cfg.HiddenSize, cfg.MoEIntermediateSize
	limit := float32(cfg.SwigluLimit)
	return func(layer int, stem string, rows []v41ExpertRow, inputs [][]float32, weights []float32) (result [][]float32, outcome v41ExpertPanelOutcome, cause error) {
		s.ensureOpenBackendSession()
		stage := "admission"
		closeFailure := func(err error) error {
			closed := &BackendForwardOperationError{Backend: s.Backend.Name(), Forward: ForwardPathKind("deepseek41"), Path: "v41-routed-expert-panel", Layer: layer, Stage: stage, Cause: err}
			s.halFailure = closed
			s.closeBackendOwned()
			return closed
		}
		defer func() {
			if p := recover(); p != nil {
				if err, ok := p.(error); ok {
					var closed *BackendForwardOperationError
					var backend *compute.BackendError
					if errors.As(err, &closed) {
						panic(p)
					}
					if errors.As(err, &backend) {
						result, outcome, cause = nil, v41PanelError, closeFailure(err)
						return
					}
				}
				if converted, ok := compute.ConvertCUDAPanic(p, "", ""); ok {
					if original, ok := p.(error); ok {
						converted = original
					}
					result, outcome, cause = nil, v41PanelError, closeFailure(converted)
					return
				}
				err, ok := p.(error)
				if !ok {
					err = fmt.Errorf("unclassified backend panic: %v", p)
				}
				closeFailure(err)
				panic(p)
			}
		}()
		if geometryErr != nil {
			return nil, v41PanelError, geometryErr
		}
		n := len(rows)
		if !full || n < 2 || n > compute.V41PrefillExpertPanelMaxRows || len(inputs) != n || len(weights) != n {
			return nil, v41PanelDeclined, nil
		}
		for r := range rows {
			if len(inputs[r]) != H || !finite32(weights[r]) || !finite32(limit) {
				return nil, v41PanelError, v41ExpertOperationErr(layer, "gate/up", errV41ExpertResult)
			}
		}
		gateName := layerName(layer, stem+".w1.weight")
		upName := layerName(layer, stem+".w3.weight")
		downName := layerName(layer, stem+".w2.weight")
		if s.M.has(downName[:len(downName)-len("weight")] + "bias") {
			return nil, v41PanelDeclined, nil
		}
		gateW, releaseGate, upW, releaseUp, _, admitted := expertInputDeviceAdmitted(s, gateName, upName, inputs[0], H)
		if !admitted {
			return nil, v41PanelDeclined, nil
		}
		defer releaseGate()
		defer releaseUp()
		downW, releaseDown, admitted := s.q4kExpertDownDeviceWeight(downName)
		if !admitted {
			return nil, v41PanelDeclined, nil
		}
		defer releaseDown()
		if !panel.SupportsV41PrefillExpertPanel(gateW, n) || !panel.SupportsV41PrefillExpertPanel(upW, n) || !panel.SupportsV41PrefillExpertPanel(downW, n) {
			return nil, v41PanelDeclined, nil
		}
		publish := s.v41Forward.gatherOps.bf16PublishFunc()
		packed := make([]float32, n*H)
		for r, in := range inputs {
			published, err := v41RoutedBF16Publish(layer, "gate/up", in, H, publish)
			if err != nil {
				return nil, v41PanelError, closeFailure(err)
			}
			copy(packed[r*H:(r+1)*H], published)
		}
		xp := s.uploadHostF32([]int{n * H}, packed, compute.MemoryActivation, "V4.1 prefill expert panel activations")
		defer s.Backend.Free(xp)
		stage = "gate/up"
		gateT, err := panel.V41PrefillExpertPanel(gateW, xp, n)
		if err != nil {
			return nil, v41PanelError, closeFailure(err)
		}
		defer s.Backend.Free(gateT)
		upT, err := panel.V41PrefillExpertPanel(upW, xp, n)
		if err != nil {
			return nil, v41PanelError, closeFailure(err)
		}
		defer s.Backend.Free(upT)
		gateRaw := s.Backend.Read(gateT)
		if len(gateRaw) != n*I {
			return nil, v41PanelError, closeFailure(v41ExpertOperationErr(layer, "gate/up", errV41ExpertResult))
		}
		upRaw := s.Backend.Read(upT)
		if len(upRaw) != n*I {
			return nil, v41PanelError, closeFailure(v41ExpertOperationErr(layer, "gate/up", errV41ExpertResult))
		}
		operands := make([]float32, n*I)
		for r := 0; r < n; r++ {
			grow, urow := gateRaw[r*I:(r+1)*I], upRaw[r*I:(r+1)*I]
			gate, err := v41RoutedBF16PublishInput(layer, "gate/up", grow, I, publish, true)
			if err != nil {
				return nil, v41PanelError, closeFailure(err)
			}
			up, err := v41RoutedBF16PublishInput(layer, "gate/up", urow, I, publish, true)
			if err != nil {
				return nil, v41PanelError, closeFailure(err)
			}
			clampSwiGLUProjections(gate, up, limit)
			weighted := v41PrefillPanelWeightedRow(operands, r, I, publish)
			for i := range weighted {
				fused := silu(gate[i]) * up[i]
				if !finite32(fused) {
					return nil, v41PanelError, closeFailure(v41ExpertOperationErr(layer, "gate/up", errV41ExpertResult))
				}
				weighted[i] = float32(fused * weights[r])
			}
			operand, err := v41RoutedBF16PublishInput(layer, "down", weighted, I, publish, true)
			if err != nil {
				return nil, v41PanelError, closeFailure(err)
			}
			copy(operands[r*I:(r+1)*I], operand)
		}
		op := s.uploadHostF32([]int{n * I}, operands, compute.MemoryActivation, "V4.1 prefill expert panel down operands")
		defer s.Backend.Free(op)
		stage = "down"
		downT, err := panel.V41PrefillExpertPanel(downW, op, n)
		if err != nil {
			return nil, v41PanelError, closeFailure(err)
		}
		defer s.Backend.Free(downT)
		downRaw := s.Backend.Read(downT)
		if len(downRaw) != n*H {
			return nil, v41PanelError, closeFailure(v41ExpertOperationErr(layer, "down", errV41ExpertResult))
		}
		result = make([][]float32, n)
		for r := 0; r < n; r++ {
			row, err := v41RoutedBF16Publish(layer, "down", downRaw[r*H:(r+1)*H], H, publish)
			if err != nil {
				return nil, v41PanelError, closeFailure(err)
			}
			result[r] = row
		}
		return result, v41PanelHandled, nil
	}
}

func v41PrefillPanelWeightedRow(operands []float32, row, width int, publish v41BF16BoundaryFunc) []float32 {
	if publish != nil {
		return make([]float32, width)
	}
	first, last := row*width, (row+1)*width
	return operands[first:last:last]
}
