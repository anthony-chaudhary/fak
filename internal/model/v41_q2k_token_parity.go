package model

import "github.com/anthony-chaudhary/fak/internal/compute"

func v41Q2KTokenParityLeaf(leaf string) bool {
	return leaf == "attn.wkv.weight"
}

func v41Q2KTokenParityRoute(be compute.Backend, weight compute.Tensor, leaf string, rows int) (tile compute.V41Q2KTokenPanelBackend, perRow bool) {
	if rows <= 1 || weight.Dtype != compute.Q2_K || !v41Q2KTokenParityLeaf(leaf) {
		return nil, false
	}
	if op, ok := be.(compute.V41Q2KTokenPanelBackend); ok && op.SupportsV41Q2KTokenPanel(weight, rows) {
		return op, false
	}
	return nil, true
}

func (s *Session) v41Q2KMatMulRows(weight compute.Tensor, input []float32, rows, in, out int) compute.Tensor {
	values := make([]float32, 0, rows*out)
	for row := 0; row < rows; row++ {
		x := s.uploadHostF32([]int{in}, input[row*in:(row+1)*in], compute.MemoryActivation, "V4.1 dense projection parity row")
		y := s.Backend.MatMul(weight, x)
		values = append(values, s.Backend.Read(y)...)
		s.Backend.Free(y)
		s.Backend.Free(x)
	}
	return s.uploadHostF32([]int{len(values)}, values, compute.MemoryActivation, "V4.1 dense projection parity panel")
}
