package model

import (
	"fmt"
	"sync/atomic"
)

const v41ProjPanelRowChunk = 64

var v41PanelInvocationCount atomic.Int64

func (m *Model) v41ProjPanel(l int, leaf string, panel []float32, out, in, seq int) ([]float32, error) {
	return m.v41ProjPanelWithProjection(l, leaf, panel, out, in, seq, nil)
}
func (m *Model) v41ProjPanelWithProjection(l int, leaf string, panel []float32, out, in, seq int, project v41DenseProjectionFunc) ([]float32, error) {
	return m.v41ProjPanelWithInput(l, leaf, panel, out, in, seq, project, nil, nil)
}

func (m *Model) v41ProjPanelWithInput(l int, leaf string, panel []float32, out, in, seq int, project v41DenseProjectionFunc, loan *v41AttentionInputPanel, scratch *v41ProjScratch) ([]float32, error) {
	if seq <= 0 {
		return nil, nil
	}
	inputN, ok := checkedMulInt(seq, in)
	outputN, outputOK := checkedMulInt(seq, out)
	_, weightOK := checkedMulInt(out, in)
	inputOK := len(panel) == inputN
	if loan != nil {
		if !loan.valid(scratch) || loan.model != m || loan.layer != l || loan.width != in || loan.rows != seq ||
			(leaf != "attn.wq_a.weight" && leaf != "attn.wkv.weight") || len(loan.chunks) != 1+(seq-1)/v41ProjPanelRowChunk {
			return nil, v41ProjectionOperationErr(l, leaf, loan.fail())
		}
		inputOK = true
	}
	if in <= 0 || out <= 0 || !ok || !outputOK || !weightOK || !inputOK {
		return nil, v41StageErr(v41StageAttention, l, fmt.Errorf("%w: invalid projection panel dimensions", ErrV41ForwardStage))
	}
	name := layerName(l, leaf)
	wr, wc, present := m.residentShape(name)
	if !present || wr != out || wc != in {
		return nil, v41StageErr(v41StageAttention, l, fmt.Errorf("%w: invalid resident projection shape for %s", ErrV41ForwardStage, name))
	}
	chunkRows := v41ProjPanelRowChunk
	if loan == nil && leaf == "attn.wkv.weight" && m.v41PackedWKVPresent(name) {
		chunkRows = 128
	}
	y := make([]float32, outputN)
	for lo := 0; lo < seq; {
		n := seq - lo
		if n > chunkRows {
			n = chunkRows
		}
		hi := lo + n
		if n > 1 {
			v41PanelInvocationCount.Add(1)
		}
		var input []float32
		if loan == nil {
			input = panel[lo*in : hi*in]
		} else {
			if !loan.valid(scratch) || scratch.attentionInputPanel != loan || len(loan.chunks[lo/v41ProjPanelRowChunk]) != n*in {
				return nil, v41ProjectionOperationErr(l, leaf, loan.fail())
			}
			input = loan.chunks[lo/v41ProjPanelRowChunk]
		}
		batch, err := m.v41ProjectionRows(l, leaf, input, out, in, n, project)
		if err != nil {
			return nil, err
		}
		if loan != nil && (!loan.valid(scratch) || scratch.attentionInputPanel != loan) {
			return nil, v41ProjectionOperationErr(l, leaf, loan.fail())
		}
		copy(y[lo*out:hi*out], batch)
		lo = hi
	}
	return y, nil
}
