package model

import (
	"errors"
	"fmt"
	"math"
)

const dfly2AttentiveMaxBlockSlots = 16

type DFly2AttentiveCorrectionWeights struct {
	HiddenSize    int
	NumHeads      int
	QLoraRank     int
	KVLoraRank    int
	QKNopeHeadDim int
	QKRopeHeadDim int
	VHeadDim      int
	RMSNormEps    float64
	RopeTheta     float64

	// Optional input RMSNorm weights used when caller provides unnormalized inputs.
	HiddenNorm []float32 // optional [HiddenSize]
	EmbedNorm  []float32 // optional [HiddenSize]

	QIn           []float32 // [QLoraRank, 2*HiddenSize]
	QALayerNorm   []float32 // [QLoraRank]
	QBProj        []float32 // [NumHeads*(QKNopeHeadDim+QKRopeHeadDim), QLoraRank]
	KVBProj       []float32 // [NumHeads*(QKNopeHeadDim+VHeadDim), KVLoraRank]
	OProj         []float32 // [HiddenSize, NumHeads*VHeadDim] (zero-initialized by default)
	LearnableSink []float32 // optional [NumHeads]

	BlockKeys      bool
	BlockGated     bool
	BlockKVInEmbed bool
	KVIn           []float32 // [(KVLoraRank+QKRopeHeadDim), (2 if BlockKVInEmbed else 1)*HiddenSize]
	KVALayerNorm   []float32 // [KVLoraRank]
	BlockSink      []float32 // optional [NumHeads] for gated block read
	BlockRelBias   []float32 // [NumHeads, stride] with stride >= blockSize
	BlockGate      []float32 // [NumHeads, 2*HiddenSize] (zero-initialized by default)
	BlockGateBias  []float32 // [NumHeads, stride] with stride >= blockSize
	BlockKVBProj   []float32 // optional [NumHeads*(QKNopeHeadDim+VHeadDim), KVLoraRank]
}

// Validate checks geometry and finiteness of DFly2AttentiveCorrectionWeights.
func (w *DFly2AttentiveCorrectionWeights) Validate() error {
	if w == nil {
		return errors.New("dfly2 attentive correction: nil weights")
	}
	if w.HiddenSize <= 0 || w.NumHeads <= 0 || w.QLoraRank <= 0 || w.KVLoraRank <= 0 {
		return fmt.Errorf("dfly2 attentive correction: invalid dimensions hidden=%d heads=%d q_rank=%d kv_rank=%d",
			w.HiddenSize, w.NumHeads, w.QLoraRank, w.KVLoraRank)
	}
	if w.QKNopeHeadDim < 0 || w.QKRopeHeadDim < 0 || w.QKNopeHeadDim+w.QKRopeHeadDim <= 0 || w.VHeadDim <= 0 {
		return fmt.Errorf("dfly2 attentive correction: invalid head dims nope=%d rope=%d v=%d",
			w.QKNopeHeadDim, w.QKRopeHeadDim, w.VHeadDim)
	}
	qkHeadDim := w.QKNopeHeadDim + w.QKRopeHeadDim
	if len(w.QIn) != w.QLoraRank*2*w.HiddenSize {
		return fmt.Errorf("dfly2 attentive correction: q_in length %d, want %d", len(w.QIn), w.QLoraRank*2*w.HiddenSize)
	}
	if len(w.QALayerNorm) != w.QLoraRank {
		return fmt.Errorf("dfly2 attentive correction: q_a_layernorm length %d, want %d", len(w.QALayerNorm), w.QLoraRank)
	}
	if len(w.QBProj) != w.NumHeads*qkHeadDim*w.QLoraRank {
		return fmt.Errorf("dfly2 attentive correction: q_b_proj length %d, want %d", len(w.QBProj), w.NumHeads*qkHeadDim*w.QLoraRank)
	}
	wantKVB := w.NumHeads * (w.QKNopeHeadDim + w.VHeadDim) * w.KVLoraRank
	if len(w.KVBProj) != wantKVB {
		return fmt.Errorf("dfly2 attentive correction: kv_b_proj length %d, want %d", len(w.KVBProj), wantKVB)
	}
	if len(w.OProj) != w.HiddenSize*w.NumHeads*w.VHeadDim {
		return fmt.Errorf("dfly2 attentive correction: o_proj length %d, want %d", len(w.OProj), w.HiddenSize*w.NumHeads*w.VHeadDim)
	}
	if len(w.LearnableSink) > 0 && len(w.LearnableSink) != w.NumHeads {
		return fmt.Errorf("dfly2 attentive correction: learnable_sink length %d, want %d", len(w.LearnableSink), w.NumHeads)
	}
	if w.BlockKeys {
		kvInCols := w.HiddenSize
		if w.BlockKVInEmbed {
			kvInCols = 2 * w.HiddenSize
		}
		latentWidth := w.KVLoraRank + w.QKRopeHeadDim
		if len(w.KVIn) != latentWidth*kvInCols {
			return fmt.Errorf("dfly2 attentive correction: kv_in length %d, want %d", len(w.KVIn), latentWidth*kvInCols)
		}
		if len(w.KVALayerNorm) != w.KVLoraRank {
			return fmt.Errorf("dfly2 attentive correction: kv_a_layernorm length %d, want %d", len(w.KVALayerNorm), w.KVLoraRank)
		}
		if w.BlockGated {
			if len(w.BlockSink) > 0 && len(w.BlockSink) != w.NumHeads {
				return fmt.Errorf("dfly2 attentive correction: block_sink length %d, want %d", len(w.BlockSink), w.NumHeads)
			}
			if len(w.BlockRelBias) == 0 || len(w.BlockRelBias)%w.NumHeads != 0 {
				return fmt.Errorf("dfly2 attentive correction: invalid block_rel_bias length %d", len(w.BlockRelBias))
			}
			if len(w.BlockGate) != w.NumHeads*2*w.HiddenSize {
				return fmt.Errorf("dfly2 attentive correction: block_gate length %d, want %d", len(w.BlockGate), w.NumHeads*2*w.HiddenSize)
			}
			if len(w.BlockGateBias) == 0 || len(w.BlockGateBias)%w.NumHeads != 0 {
				return fmt.Errorf("dfly2 attentive correction: invalid block_gate_bias length %d", len(w.BlockGateBias))
			}
			if len(w.BlockKVBProj) > 0 && len(w.BlockKVBProj) != wantKVB {
				return fmt.Errorf("dfly2 attentive correction: block_kv_b_proj length %d, want %d", len(w.BlockKVBProj), wantKVB)
			}
		}
	}
	return nil
}

func ApplyDFly2AttentiveCorrection(
	hiddenNorm, embedNorm []float32,
	positionIDs []int,
	contextLatent []float32,
	ctxLen int,
	indices [][]int32,
	blockSize int,
	w *DFly2AttentiveCorrectionWeights,
) ([]float32, []bool, error) {
	slots, err := validateDFly2AttentiveCorrectionInputs(hiddenNorm, embedNorm, positionIDs, contextLatent, ctxLen, indices, blockSize, w)
	if err != nil {
		return nil, nil, err
	}
	h := w.HiddenSize
	latentWidth := w.KVLoraRank + w.QKRopeHeadDim

	eps := float32(w.RMSNormEps)
	if eps <= 0 {
		eps = 1e-6
	}
	theta := w.RopeTheta
	if theta <= 0 {
		theta = 10000.0
	}

	inputs := make([]float32, slots*2*h)
	for s := 0; s < slots; s++ {
		copy(inputs[s*2*h:s*2*h+h], hiddenNorm[s*h:(s+1)*h])
		copy(inputs[s*2*h+h:(s+1)*2*h], embedNorm[s*h:(s+1)*h])
	}

	qa, err := dfly2Linear(inputs, w.QIn, slots, 2*h, w.QLoraRank)
	if err != nil {
		return nil, nil, err
	}
	qaNorm, err := dfly2RMSNorm(qa, w.QALayerNorm, slots, w.QLoraRank, eps)
	if err != nil {
		return nil, nil, err
	}
	qkHeadDim := w.QKNopeHeadDim + w.QKRopeHeadDim
	qFull, err := dfly2Linear(qaNorm, w.QBProj, slots, w.QLoraRank, w.NumHeads*qkHeadDim)
	if err != nil {
		return nil, nil, err
	}

	// Split qFull [slots, NumHeads, qkHeadDim] into qNope and qPE, applying RoPE to qPE.
	qNope := make([]float32, slots*w.NumHeads*w.QKNopeHeadDim)
	qPE := make([]float32, slots*w.NumHeads*w.QKRopeHeadDim)
	for s := 0; s < slots; s++ {
		for hd := 0; hd < w.NumHeads; hd++ {
			src := (s*w.NumHeads + hd) * qkHeadDim
			dstN := (s*w.NumHeads + hd) * w.QKNopeHeadDim
			dstP := (s*w.NumHeads + hd) * w.QKRopeHeadDim
			copy(qNope[dstN:dstN+w.QKNopeHeadDim], qFull[src:src+w.QKNopeHeadDim])
			copy(qPE[dstP:dstP+w.QKRopeHeadDim], qFull[src+w.QKNopeHeadDim:src+qkHeadDim])
		}
	}
	if w.QKRopeHeadDim >= 2 {
		applyRoPEAtPositions(qPE, slots, w.NumHeads, w.QKRopeHeadDim, positionIDs, theta)
	}

	var blockLatent []float32
	if w.BlockKeys {
		var err error
		blockLatent, err = dfly2AttentiveCorrectionBlockLatent(hiddenNorm, inputs, positionIDs, slots, h, latentWidth, eps, theta, w)
		if err != nil {
			return nil, nil, err
		}
	}

	effLatent := contextLatent
	effLen := ctxLen
	effIndices := indices
	if w.BlockKeys && !w.BlockGated {
		effLatent = make([]float32, (ctxLen+slots)*latentWidth)
		copy(effLatent, contextLatent)
		copy(effLatent[ctxLen*latentWidth:], blockLatent)
		effLen = ctxLen + slots
		effIndices = make([][]int32, slots)
		for r := 0; r < slots; r++ {
			bStart := r - (r % blockSize)
			row := make([]int32, len(indices[r])+blockSize)
			copy(row, indices[r])
			for k := 0; k < blockSize; k++ {
				pos := bStart + k
				if pos <= r {
					row[len(indices[r])+k] = int32(ctxLen + pos)
				} else {
					row[len(indices[r])+k] = -1
				}
			}
			effIndices[r] = row
		}
	}

	query := buildAbsorbedMLAQuery(qNope, qPE, w.KVBProj, slots, w.NumHeads, w.QKNopeHeadDim, w.QKRopeHeadDim, w.VHeadDim, w.KVLoraRank)
	scale := float32(1.0 / math.Sqrt(float64(qkHeadDim)))

	read, alive, err := attendLatentSparse(query, effLatent, effLen, effIndices, slots, w.NumHeads, w.KVLoraRank, latentWidth, scale, w.LearnableSink)
	if err != nil {
		return nil, nil, err
	}

	var blockOut []float32
	if w.BlockGated {
		blockQuery := query
		if len(w.BlockKVBProj) > 0 {
			blockQuery = buildAbsorbedMLAQuery(qNope, qPE, w.BlockKVBProj, slots, w.NumHeads, w.QKNopeHeadDim, w.QKRopeHeadDim, w.VHeadDim, w.KVLoraRank)
		}
		blockRead := attendBlockGated(blockQuery, blockLatent, inputs, w, slots, blockSize, latentWidth, scale)
		for s := 0; s < slots; s++ {
			if !alive[s] {
				base := s * w.NumHeads * w.KVLoraRank
				for i := 0; i < w.NumHeads*w.KVLoraRank; i++ {
					read[base+i] = 0
				}
			}
		}
		if len(w.BlockKVBProj) > 0 {
			blockOut = projectLatentValues(blockRead, w.BlockKVBProj, slots, w.NumHeads, w.QKNopeHeadDim, w.VHeadDim, w.KVLoraRank)
		} else {
			for i := range read {
				read[i] += blockRead[i]
			}
		}
		for s := range alive {
			alive[s] = true
		}
	}

	out := projectLatentValues(read, w.KVBProj, slots, w.NumHeads, w.QKNopeHeadDim, w.VHeadDim, w.KVLoraRank)
	if blockOut != nil {
		for i := range out {
			out[i] += blockOut[i]
		}
	}
	for s := 0; s < slots; s++ {
		if !alive[s] {
			base := s * w.NumHeads * w.VHeadDim
			for i := 0; i < w.NumHeads*w.VHeadDim; i++ {
				out[base+i] = 0
			}
		}
	}

	finalOut, err := dfly2Linear(out, w.OProj, slots, w.NumHeads*w.VHeadDim, h)
	if err != nil {
		return nil, nil, err
	}
	return finalOut, alive, nil
}

func validateDFly2AttentiveCorrectionInputs(
	hiddenNorm, embedNorm []float32,
	positionIDs []int,
	contextLatent []float32,
	ctxLen int,
	indices [][]int32,
	blockSize int,
	w *DFly2AttentiveCorrectionWeights,
) (int, error) {
	if err := w.Validate(); err != nil {
		return 0, err
	}
	h := w.HiddenSize
	if len(hiddenNorm) == 0 || len(hiddenNorm)%h != 0 {
		return 0, fmt.Errorf("dfly2 attentive correction: invalid hiddenNorm length %d", len(hiddenNorm))
	}
	slots := len(hiddenNorm) / h
	if len(embedNorm) != slots*h {
		return 0, fmt.Errorf("dfly2 attentive correction: embedNorm length %d, want %d", len(embedNorm), slots*h)
	}
	if len(indices) != slots {
		return 0, fmt.Errorf("dfly2 attentive correction: indices rows %d, want %d", len(indices), slots)
	}
	if positionIDs != nil && len(positionIDs) != slots {
		return 0, fmt.Errorf("dfly2 attentive correction: positionIDs length %d, want %d", len(positionIDs), slots)
	}
	latentWidth := w.KVLoraRank + w.QKRopeHeadDim
	if ctxLen < 0 || len(contextLatent) != ctxLen*latentWidth {
		return 0, fmt.Errorf("dfly2 attentive correction: contextLatent length %d, want %d", len(contextLatent), ctxLen*latentWidth)
	}
	if w.BlockKeys {
		if blockSize < 1 || slots%blockSize != 0 {
			return 0, fmt.Errorf("dfly2 attentive correction: slots %d must be divisible by blockSize %d", slots, blockSize)
		}
		if w.BlockGated {
			if blockSize > dfly2AttentiveMaxBlockSlots {
				return 0, fmt.Errorf("dfly2 attentive correction: gated blockSize %d exceeds max %d", blockSize, dfly2AttentiveMaxBlockSlots)
			}
			if len(w.BlockRelBias)/w.NumHeads < blockSize || len(w.BlockGateBias)/w.NumHeads < blockSize {
				return 0, errors.New("dfly2 attentive correction: block bias table narrower than blockSize")
			}
		}
	}
	return slots, nil
}

func dfly2AttentiveCorrectionBlockLatent(
	hiddenNorm, inputs []float32,
	positionIDs []int,
	slots, h, latentWidth int,
	eps float32,
	theta float64,
	w *DFly2AttentiveCorrectionWeights,
) ([]float32, error) {
	kvCols := h
	kvInput := hiddenNorm
	if w.BlockKVInEmbed {
		kvCols = 2 * h
		kvInput = inputs
	}
	kvRaw, err := dfly2Linear(kvInput, w.KVIn, slots, kvCols, latentWidth)
	if err != nil {
		return nil, err
	}
	latentRaw := make([]float32, slots*w.KVLoraRank)
	kPE := make([]float32, slots*w.QKRopeHeadDim)
	for s := 0; s < slots; s++ {
		src := s * latentWidth
		copy(latentRaw[s*w.KVLoraRank:(s+1)*w.KVLoraRank], kvRaw[src:src+w.KVLoraRank])
		copy(kPE[s*w.QKRopeHeadDim:(s+1)*w.QKRopeHeadDim], kvRaw[src+w.KVLoraRank:src+latentWidth])
	}
	if w.QKRopeHeadDim >= 2 {
		applyRoPEAtPositions(kPE, slots, 1, w.QKRopeHeadDim, positionIDs, theta)
	}
	latentNorm, err := dfly2RMSNorm(latentRaw, w.KVALayerNorm, slots, w.KVLoraRank, eps)
	if err != nil {
		return nil, err
	}
	blockLatent := make([]float32, slots*latentWidth)
	for s := 0; s < slots; s++ {
		dst := s * latentWidth
		copy(blockLatent[dst:dst+w.KVLoraRank], latentNorm[s*w.KVLoraRank:(s+1)*w.KVLoraRank])
		copy(blockLatent[dst+w.KVLoraRank:dst+latentWidth], kPE[s*w.QKRopeHeadDim:(s+1)*w.QKRopeHeadDim])
	}
	return blockLatent, nil
}

func applyRoPEAtPositions(x []float32, rows, heads, dim int, positionIDs []int, theta float64) {
	stride, half := heads*dim, dim/2
	for r := 0; r < rows; r++ {
		pos := float64(r)
		if positionIDs != nil {
			pos = float64(positionIDs[r])
		}
		for h := 0; h < heads; h++ {
			base := r*stride + h*dim
			for j := 0; j < half; j++ {
				angle := pos / math.Pow(theta, float64(2*j)/float64(dim))
				c, s := float32(math.Cos(angle)), float32(math.Sin(angle))
				u, v := x[base+j], x[base+j+half]
				x[base+j] = u*c - v*s
				x[base+j+half] = u*s + v*c
			}
		}
	}
}

func buildAbsorbedMLAQuery(qNope, qPE, kvBProj []float32, slots, heads, nopeDim, ropeDim, vDim, kvRank int) []float32 {
	latentWidth := kvRank + ropeDim
	query := make([]float32, slots*heads*latentWidth)
	headRowStride := (nopeDim + vDim) * kvRank
	for s := 0; s < slots; s++ {
		for h := 0; h < heads; h++ {
			qN := qNope[(s*heads+h)*nopeDim : (s*heads+h+1)*nopeDim]
			qP := qPE[(s*heads+h)*ropeDim : (s*heads+h+1)*ropeDim]
			dst := query[(s*heads+h)*latentWidth : (s*heads+h+1)*latentWidth]
			wKcBase := h * headRowStride
			for m := 0; m < kvRank; m++ {
				var sum float32
				for d := 0; d < nopeDim; d++ {
					sum += qN[d] * kvBProj[wKcBase+d*kvRank+m]
				}
				dst[m] = sum
			}
			copy(dst[kvRank:], qP)
		}
	}
	return query
}

func projectLatentValues(read, kvBProj []float32, slots, heads, nopeDim, vDim, kvRank int) []float32 {
	out := make([]float32, slots*heads*vDim)
	headRowStride := (nopeDim + vDim) * kvRank
	for s := 0; s < slots; s++ {
		for h := 0; h < heads; h++ {
			rVec := read[(s*heads+h)*kvRank : (s*heads+h+1)*kvRank]
			dst := out[(s*heads+h)*vDim : (s*heads+h+1)*vDim]
			wVcBase := h*headRowStride + nopeDim*kvRank
			for v := 0; v < vDim; v++ {
				wRow := kvBProj[wVcBase+v*kvRank : wVcBase+(v+1)*kvRank]
				var sum float32
				for m := 0; m < kvRank; m++ {
					sum += rVec[m] * wRow[m]
				}
				dst[v] = sum
			}
		}
	}
	return out
}

func attendLatentSparse(
	query, latent []float32,
	ctxLen int,
	indices [][]int32,
	slots, heads, kvRank, latentWidth int,
	scale float32,
	sink []float32,
) ([]float32, []bool, error) {
	read := make([]float32, slots*heads*kvRank)
	alive := make([]bool, slots)
	for s := 0; s < slots; s++ {
		seen := make(map[int32]struct{}, len(indices[s]))
		validKeys := make([]int32, 0, len(indices[s]))
		for _, idx := range indices[s] {
			if idx < -1 || int(idx) >= ctxLen {
				return nil, nil, fmt.Errorf("dfly2 attentive correction: index %d out of range [0,%d) at slot %d", idx, ctxLen, s)
			}
			if idx < 0 {
				continue
			}
			if _, ok := seen[idx]; ok {
				continue
			}
			seen[idx] = struct{}{}
			validKeys = append(validKeys, idx)
		}
		if len(validKeys) == 0 {
			continue
		}
		alive[s] = true
		logits := make([]float64, len(validKeys))
		for h := 0; h < heads; h++ {
			qVec := query[(s*heads+h)*latentWidth : (s*heads+h+1)*latentWidth]
			maxLogit := math.Inf(-1)
			for ki, pos := range validKeys {
				kVec := latent[int(pos)*latentWidth : (int(pos)+1)*latentWidth]
				var dot float64
				for m := 0; m < latentWidth; m++ {
					dot += float64(qVec[m]) * float64(kVec[m])
				}
				l := dot * float64(scale)
				logits[ki] = l
				if l > maxLogit {
					maxLogit = l
				}
			}
			var expSum float64
			for _, l := range logits {
				expSum += math.Exp(l - maxLogit)
			}
			totalLog := maxLogit + math.Log(expSum)
			if len(sink) > 0 {
				totalLog = logAddExp64(totalLog, float64(sink[h]))
			}
			dst := read[(s*heads+h)*kvRank : (s*heads+h+1)*kvRank]
			for ki, pos := range validKeys {
				prob := math.Exp(logits[ki] - totalLog)
				vVec := latent[int(pos)*latentWidth : int(pos)*latentWidth+kvRank]
				for m := 0; m < kvRank; m++ {
					dst[m] += float32(prob * float64(vVec[m]))
				}
			}
		}
	}
	return read, alive, nil
}

func attendBlockGated(
	blockQuery, blockLatent, inputs []float32,
	w *DFly2AttentiveCorrectionWeights,
	slots, blockSize, latentWidth int,
	scale float32,
) []float32 {
	heads := w.NumHeads
	kvRank := w.KVLoraRank
	h := w.HiddenSize
	relStride := len(w.BlockRelBias) / heads
	gateBiasStride := len(w.BlockGateBias) / heads
	read := make([]float32, slots*heads*kvRank)

	for s := 0; s < slots; s++ {
		slotInBlock := s % blockSize
		blockStart := s - slotInBlock
		inRow := inputs[s*2*h : (s+1)*2*h]
		logits := make([]float64, slotInBlock+1)

		for hd := 0; hd < heads; hd++ {
			qVec := blockQuery[(s*heads+hd)*latentWidth : (s*heads+hd+1)*latentWidth]
			maxLogit := math.Inf(-1)
			for kOff := 0; kOff <= slotInBlock; kOff++ {
				kPos := blockStart + kOff
				kVec := blockLatent[kPos*latentWidth : (kPos+1)*latentWidth]
				var dot float64
				for m := 0; m < latentWidth; m++ {
					dot += float64(qVec[m]) * float64(kVec[m])
				}
				back := slotInBlock - kOff
				l := dot*float64(scale) + float64(w.BlockRelBias[hd*relStride+back])
				logits[kOff] = l
				if l > maxLogit {
					maxLogit = l
				}
			}
			var expSum float64
			for _, l := range logits {
				expSum += math.Exp(l - maxLogit)
			}
			totalLog := maxLogit + math.Log(expSum)
			if len(w.BlockSink) > 0 {
				totalLog = logAddExp64(totalLog, float64(w.BlockSink[hd]))
			}

			gateRow := w.BlockGate[hd*2*h : (hd+1)*2*h]
			var gateDot float64
			for d := 0; d < 2*h; d++ {
				gateDot += float64(gateRow[d]) * float64(inRow[d])
			}
			gate := math.Tanh(gateDot + float64(w.BlockGateBias[hd*gateBiasStride+slotInBlock]))

			dst := read[(s*heads+hd)*kvRank : (s*heads+hd+1)*kvRank]
			for kOff := 0; kOff <= slotInBlock; kOff++ {
				kPos := blockStart + kOff
				prob := math.Exp(logits[kOff]-totalLog) * gate
				vVec := blockLatent[kPos*latentWidth : kPos*latentWidth+kvRank]
				for m := 0; m < kvRank; m++ {
					dst[m] += float32(prob * float64(vVec[m]))
				}
			}
		}
	}
	return read
}

func logAddExp64(a, b float64) float64 {
	if a < b {
		a, b = b, a
	}
	if math.IsInf(a, -1) {
		return a
	}
	return a + math.Log1p(math.Exp(b-a))
}
