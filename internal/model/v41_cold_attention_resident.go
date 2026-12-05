package model

func v41ColdAttentionResidentOwner(owner *V41AttentionState, seq, window, compressedRows int, attend v41SharedAttentionFunc) *V41AttentionState {
	if owner == nil || attend == nil || v41ResidentKVDisabled || seq <= 1 || compressedRows < 0 ||
		owner.windowSize < 1 || window == 0 || window < -1 {
		return nil
	}
	width := seq
	if window > 0 {
		width = min(width, window)
	}
	if width-1 > owner.windowSize {
		return nil
	}
	a, b := width, width-1
	if a%2 == 0 {
		a /= 2
	} else {
		b /= 2
	}
	warm, ok := checkedMulInt(a, b)
	if !ok || compressedRows <= warm {
		return owner
	}
	need, perQuery := compressedRows-warm, width-1
	if perQuery == 0 || seq-width < (need-1)/perQuery+1 {
		return nil
	}
	return owner
}

func v41ColdAttentionResidentView(owner *V41AttentionState, layer, pos, windowRows, compressedRows int) *v41ResidentKVView {
	if owner == nil {
		return nil
	}
	return &v41ResidentKVView{
		owner: owner, pos: pos, ringRows: owner.windowSize, firstKey: pos - windowRows + 1,
		windowRows: windowRows, compressedRows: compressedRows, sinkKey: layerName(layer, "attn.sink"),
	}
}
