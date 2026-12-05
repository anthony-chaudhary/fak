package model

import "math"

const KVQuant4GroupSize = 32

type KVQuant4 struct {
	// N is the logical element count (Codes is packed, so len(Codes) is not N).
	N int
	// Scale and Min are per-group, indexed by element/KVQuant4GroupSize.
	Scale []float32
	Min   []float32
	Codes []byte
}

func QuantizeKV4(src []float32) KVQuant4 {
	q := KVQuant4{N: len(src)}
	if len(src) == 0 {
		return q
	}
	groups := (len(src) + KVQuant4GroupSize - 1) / KVQuant4GroupSize
	q.Scale = make([]float32, groups)
	q.Min = make([]float32, groups)
	q.Codes = make([]byte, (len(src)+1)/2)
	for g := 0; g < groups; g++ {
		lo := g * KVQuant4GroupSize
		hi := lo + KVQuant4GroupSize
		if hi > len(src) {
			hi = len(src)
		}
		mn, mx := src[lo], src[lo]
		for _, v := range src[lo:hi] {
			if v < mn {
				mn = v
			}
			if v > mx {
				mx = v
			}
		}
		scale := (mx - mn) / 15
		q.Min[g] = mn
		q.Scale[g] = scale
		for i := lo; i < hi; i++ {
			var code byte
			if scale > 0 {
				c := int((src[i]-mn)/scale + 0.5)
				if c < 0 {
					c = 0
				}
				if c > 15 {
					c = 15
				}
				code = byte(c)
			}
			if i%2 == 0 {
				q.Codes[i/2] = code
			} else {
				q.Codes[i/2] |= code << 4
			}
		}
	}
	return q
}

func (q KVQuant4) Dequantize() []float32 {
	out := make([]float32, q.N)
	for i := 0; i < q.N; i++ {
		b := q.Codes[i/2]
		if i%2 == 0 {
			b &= 0x0f
		} else {
			b >>= 4
		}
		g := i / KVQuant4GroupSize
		out[i] = q.Min[g] + float32(b)*q.Scale[g]
	}
	return out
}

func maxScaleHalf(scale []float32) float32 {
	var worst float32
	for _, s := range scale {
		if s > worst {
			worst = s
		}
	}
	return worst / 2
}

func packedKVBytes(codesLen, scaleLen, minLen int) int {
	return codesLen + 4*scaleLen + 4*minLen
}

func (q KVQuant4) ErrorBound() float32 {
	return maxScaleHalf(q.Scale)
}

func (q KVQuant4) Bytes() int {
	return packedKVBytes(len(q.Codes), len(q.Scale), len(q.Min))
}

const KVQuant8GroupSize = 32

type KVQuant8 struct {
	// N is the logical element count.
	N int
	// Scale and Min are per-group, indexed by element/KVQuant8GroupSize.
	Scale []float32
	Min   []float32
	// Codes holds one 8-bit code per element.
	Codes []byte
}

func QuantizeKV8(src []float32) KVQuant8 {
	q := KVQuant8{N: len(src)}
	if len(src) == 0 {
		return q
	}
	groups := (len(src) + KVQuant8GroupSize - 1) / KVQuant8GroupSize
	q.Scale = make([]float32, groups)
	q.Min = make([]float32, groups)
	q.Codes = make([]byte, len(src))
	for g := 0; g < groups; g++ {
		lo := g * KVQuant8GroupSize
		hi := lo + KVQuant8GroupSize
		if hi > len(src) {
			hi = len(src)
		}
		mn, mx := src[lo], src[lo]
		for _, v := range src[lo:hi] {
			if v < mn {
				mn = v
			}
			if v > mx {
				mx = v
			}
		}
		scale := (mx - mn) / 255
		q.Min[g] = mn
		q.Scale[g] = scale
		for i := lo; i < hi; i++ {
			var code byte
			if scale > 0 {
				c := int((src[i]-mn)/scale + 0.5)
				if c < 0 {
					c = 0
				}
				if c > 255 {
					c = 255
				}
				code = byte(c)
			}
			q.Codes[i] = code
		}
	}
	return q
}

// Dequantize reconstructs the f32 row-set from 8-bit codes.
func (q KVQuant8) Dequantize() []float32 {
	out := make([]float32, q.N)
	for i := 0; i < q.N; i++ {
		g := i / KVQuant8GroupSize
		out[i] = q.Min[g] + float32(q.Codes[i])*q.Scale[g]
	}
	return out
}

func (q KVQuant8) ErrorBound() float32 {
	return maxScaleHalf(q.Scale)
}

func (q KVQuant8) Bytes() int {
	return packedKVBytes(len(q.Codes), len(q.Scale), len(q.Min))
}

type KVQuantAsymmetric struct {
	K KVQuant8
	V KVQuant4
}

func QuantizeKVAsymmetric(k, v []float32) KVQuantAsymmetric {
	return KVQuantAsymmetric{
		K: QuantizeKV8(k),
		V: QuantizeKV4(v),
	}
}

// DequantizeKVAsymmetric reconstructs the f32 Key and Value row-sets.
func DequantizeKVAsymmetric(a KVQuantAsymmetric) ([]float32, []float32) {
	return a.K.Dequantize(), a.V.Dequantize()
}

// Bytes returns the combined packed byte footprint of the asymmetric K and V pair.
func (a KVQuantAsymmetric) Bytes() int {
	return a.K.Bytes() + a.V.Bytes()
}

func (c Config) KVQuantLayers() []int {
	if c.NumLayers <= 0 {
		return nil
	}
	out := make([]int, 0, c.NumLayers)
	for l := 0; l < c.NumLayers; l++ {
		if c.isLinearAttnLayer(l) {
			continue
		}
		out = append(out, l)
	}
	return out
}

func (c Config) KVCacheBytesAsymmetric(positions, kBits, vBits int) int64 {
	if positions <= 0 || kBits <= 0 || vBits <= 0 {
		return 0
	}
	layers := int64(len(c.KVQuantLayers()))
	if layers == 0 {
		return 0
	}
	vHeadDim := c.VHeadDim
	if vHeadDim == 0 {
		vHeadDim = c.HeadDim
	}
	perPos := kvBitsToBytes(c.NumKVHeads*c.HeadDim, kBits) + kvBitsToBytes(c.NumKVHeads*vHeadDim, vBits)
	return perPos * layers * int64(positions)
}

func (c Config) KVCacheBytesAtBits(positions, bits int) int64 {
	return c.KVCacheBytesAsymmetric(positions, bits, bits)
}

func kvBitsToBytes(elems, bits int) int64 {
	if elems <= 0 || bits <= 0 {
		return 0
	}
	n := (int64(elems)*int64(bits) + 7) / 8
	if bits == 4 {
		groups := int64((elems + KVQuant4GroupSize - 1) / KVQuant4GroupSize)
		n += groups * 8 // one f32 scale + one f32 min per group
	} else if bits == 8 {
		groups := int64((elems + KVQuant8GroupSize - 1) / KVQuant8GroupSize)
		n += groups * 8 // one f32 scale + one f32 min per group
	}
	return n
}

// Constants for block sizes in TurboQuant KV cache quantization.
const (
	KVQuantQ8_0BlockSize   = 32
	KVQuantTurbo4BlockSize = 32
)

var Turbo4LloydMaxCodebook = [16]float32{
	-1.0000, -0.7573, -0.5694, -0.4170, -0.2882, -0.1743, -0.0708, -0.0210,
	0.0210, 0.0708, 0.1743, 0.2882, 0.4170, 0.5694, 0.7573, 1.0000,
}

// Turbo4Thresholds defines 15 decision thresholds (midpoints between adjacent centroids).
var Turbo4Thresholds = [15]float32{
	-0.87865, -0.66335, -0.49320, -0.35260, -0.23125, -0.12255, -0.04590, 0.00000,
	0.04590, 0.12255, 0.23125, 0.35260, 0.49320, 0.66335, 0.87865,
}

type KVQuantQ8_0 struct {
	N     int
	Scale []float32
	Codes []int8
}

// QuantizeKVQ8_0 quantizes src into symmetric zero-offset int8 codes per block of 32 elements.
func QuantizeKVQ8_0(src []float32) KVQuantQ8_0 {
	return quantizeKVQ8_0(src, false)
}

func quantizeKVQ8_0Bulk(src []float32) KVQuantQ8_0 {
	return quantizeKVQ8_0(src, true)
}

func quantizeKVQ8_0(src []float32, bulk bool) KVQuantQ8_0 {
	q := KVQuantQ8_0{N: len(src)}
	if len(src) == 0 {
		return q
	}
	blocks := (len(src) + KVQuantQ8_0BlockSize - 1) / KVQuantQ8_0BlockSize
	q.Scale = make([]float32, blocks)
	q.Codes = make([]int8, len(src))
	if bulk {
		parForRange(blocks, len(src), func(lo, hi int) {
			quantizeKVQ8_0Blocks(src, q, lo, hi, false)
		})
	} else {
		quantizeKVQ8_0Blocks(src, q, 0, blocks, false)
	}
	return q
}

func quantizeKVQ8_0ReservedBulk(src []float32, q KVQuantQ8_0) {
	parForRange(len(q.Scale), len(src), func(lo, hi int) {
		quantizeKVQ8_0Blocks(src, q, lo, hi, true)
	})
}

func quantizeKVQ8_0Blocks(src []float32, q KVQuantQ8_0, first, end int, clearZeroCodes bool) {
	for b := first; b < end; b++ {
		lo := b * KVQuantQ8_0BlockSize
		hi := lo + KVQuantQ8_0BlockSize
		if hi > len(src) {
			hi = len(src)
		}
		var maxAbs float32
		for _, v := range src[lo:hi] {
			abs := v
			if abs < 0 {
				abs = -abs
			}
			if abs > maxAbs {
				maxAbs = abs
			}
		}
		if maxAbs == 0 {
			q.Scale[b] = 0
			if clearZeroCodes {
				clear(q.Codes[lo:hi])
			}
			continue
		}
		scale := maxAbs / 127.0
		q.Scale[b] = scale
		invScale := 1.0 / float64(scale)
		for i := lo; i < hi; i++ {
			c := int(math.Round(float64(src[i]) * invScale))
			if c < -128 {
				c = -128
			} else if c > 127 {
				c = 127
			}
			q.Codes[i] = int8(c)
		}
	}
}

// Dequantize reconstructs the f32 row-set from symmetric int8 codes.
func (q KVQuantQ8_0) Dequantize() []float32 {
	out := make([]float32, q.N)
	for i := 0; i < q.N; i++ {
		b := i / KVQuantQ8_0BlockSize
		out[i] = float32(q.Codes[i]) * q.Scale[b]
	}
	return out
}

func (q KVQuantQ8_0) ErrorBound() float32 {
	return maxScaleHalf(q.Scale)
}

// Bytes returns the packed byte footprint: 1 byte per int8 code plus 4 bytes per f32 scale.
func (q KVQuantQ8_0) Bytes() int {
	return len(q.Codes) + 4*len(q.Scale)
}

// AngularCosineSimilarity computes the cosine similarity between orig and the dequantized vector.
func (q KVQuantQ8_0) AngularCosineSimilarity(orig []float32) float64 {
	if len(orig) != q.N || q.N == 0 {
		return 0
	}
	dq := q.Dequantize()
	var dot, normOrig, normDq float64
	for i := 0; i < q.N; i++ {
		o := float64(orig[i])
		d := float64(dq[i])
		dot += o * d
		normOrig += o * o
		normDq += d * d
	}
	denom := math.Sqrt(normOrig) * math.Sqrt(normDq)
	if denom == 0 {
		if normOrig == 0 && normDq == 0 {
			return 1.0
		}
		return 0
	}
	sim := dot / denom
	if sim > 1.0 {
		sim = 1.0
	} else if sim < -1.0 {
		sim = -1.0
	}
	return sim
}

type KVQuantTurbo4 struct {
	N     int
	Scale []float32
	Codes []byte
}

// QuantizeKVTurbo4 packs src into 4-bit Lloyd-Max codes.
func QuantizeKVTurbo4(src []float32) KVQuantTurbo4 {
	q := KVQuantTurbo4{N: len(src)}
	if len(src) == 0 {
		return q
	}
	blocks := (len(src) + KVQuantTurbo4BlockSize - 1) / KVQuantTurbo4BlockSize
	q.Scale = make([]float32, blocks)
	q.Codes = make([]byte, (len(src)+1)/2)
	for b := 0; b < blocks; b++ {
		lo := b * KVQuantTurbo4BlockSize
		hi := lo + KVQuantTurbo4BlockSize
		if hi > len(src) {
			hi = len(src)
		}
		var maxAbs float32
		for _, v := range src[lo:hi] {
			abs := v
			if abs < 0 {
				abs = -abs
			}
			if abs > maxAbs {
				maxAbs = abs
			}
		}
		if maxAbs == 0 {
			q.Scale[b] = 0
			continue
		}
		scale := maxAbs
		q.Scale[b] = scale
		invScale := 1.0 / float64(scale)
		for i := lo; i < hi; i++ {
			normX := float32(float64(src[i]) * invScale)
			if normX < -1.0 {
				normX = -1.0
			} else if normX > 1.0 {
				normX = 1.0
			}
			var code byte
			for code < 15 && normX >= Turbo4Thresholds[code] {
				code++
			}
			if i%2 == 0 {
				q.Codes[i/2] = code
			} else {
				q.Codes[i/2] |= code << 4
			}
		}
	}
	return q
}

// Dequantize reconstructs the f32 row-set from 4-bit Lloyd-Max codes.
func (q KVQuantTurbo4) Dequantize() []float32 {
	out := make([]float32, q.N)
	for i := 0; i < q.N; i++ {
		b := q.Codes[i/2]
		if i%2 == 0 {
			b &= 0x0f
		} else {
			b >>= 4
		}
		g := i / KVQuantTurbo4BlockSize
		out[i] = q.Scale[g] * Turbo4LloydMaxCodebook[b]
	}
	return out
}

func (q KVQuantTurbo4) ErrorBound() float32 {
	var maxScale float32
	for _, s := range q.Scale {
		if s > maxScale {
			maxScale = s
		}
	}
	return maxScale * 0.12135
}

// Bytes returns the packed footprint: nibbles payload plus per-block f32 scale.
func (q KVQuantTurbo4) Bytes() int {
	return len(q.Codes) + 4*len(q.Scale)
}

// TurboQuantAsymmetricKV pairs K (KVQuantQ8_0) and V (KVQuantTurbo4).
type TurboQuantAsymmetricKV struct {
	K KVQuantQ8_0
	V KVQuantTurbo4
}

// QuantizeTurboQuantAsymmetric quantizes Key vector k to KVQuantQ8_0 and Value vector v to KVQuantTurbo4.
func QuantizeTurboQuantAsymmetric(k, v []float32) TurboQuantAsymmetricKV {
	return TurboQuantAsymmetricKV{
		K: QuantizeKVQ8_0(k),
		V: QuantizeKVTurbo4(v),
	}
}

// DequantizeTurboQuantAsymmetric reconstructs float32 Key and Value row-sets.
func DequantizeTurboQuantAsymmetric(tq TurboQuantAsymmetricKV) ([]float32, []float32) {
	return tq.K.Dequantize(), tq.V.Dequantize()
}

// Bytes returns the combined packed byte footprint of the asymmetric TurboQuant pair.
func (tq TurboQuantAsymmetricKV) Bytes() int {
	return tq.K.Bytes() + tq.V.Bytes()
}

// AngularCosineSimilarity computes the cosine similarity for Key vectors against the original Key.
func (tq TurboQuantAsymmetricKV) AngularCosineSimilarity(kOrig []float32) float64 {
	return tq.K.AngularCosineSimilarity(kOrig)
}

type TurboQuantFootprintReport struct {
	ContextTokens       int     `json:"context_tokens"`
	ElementsPerToken    int64   `json:"elements_per_token"`
	BaselineBytes       int64   `json:"baseline_bytes"`
	BaselineFP16Bytes   int64   `json:"baseline_fp16_bytes"`
	TurboQuantBytes     int64   `json:"turboquant_bytes"`
	BaselineGiB         float64 `json:"baseline_gib"`
	BaselineFP16GiB     float64 `json:"baseline_fp16_gib"`
	TurboQuantGiB       float64 `json:"turboquant_gib"`
	ReductionPercentage float64 `json:"reduction_percentage"`
	SavingsPercentage   float64 `json:"savings_percentage"`
}

func TurboQuantVRAMFootprint(contextTokens int, elementsPerToken int64) TurboQuantFootprintReport {
	if contextTokens <= 0 || elementsPerToken <= 0 {
		return TurboQuantFootprintReport{}
	}
	baseline := int64(contextTokens) * elementsPerToken * 4
	tq := int64(contextTokens) * (elementsPerToken * 3 / 2)
	baseGiB := float64(baseline) / (1024 * 1024 * 1024)
	tqGiB := float64(tq) / (1024 * 1024 * 1024)
	reduction := float64(baseline-tq) / float64(baseline) * 100.0

	return TurboQuantFootprintReport{
		ContextTokens:       contextTokens,
		ElementsPerToken:    elementsPerToken,
		BaselineBytes:       baseline,
		BaselineFP16Bytes:   baseline,
		TurboQuantBytes:     tq,
		BaselineGiB:         baseGiB,
		BaselineFP16GiB:     baseGiB,
		TurboQuantGiB:       tqGiB,
		ReductionPercentage: reduction,
		SavingsPercentage:   reduction,
	}
}

func (c Config) KVCacheBytesTurboQuant(positions int) int64 {
	if positions <= 0 {
		return 0
	}
	layers := int64(len(c.KVQuantLayers()))
	if layers == 0 {
		return 0
	}
	vHeadDim := c.VHeadDim
	if vHeadDim == 0 {
		vHeadDim = c.HeadDim
	}
	kElems := c.NumKVHeads * c.HeadDim
	vElems := c.NumKVHeads * vHeadDim
	if kElems <= 0 || vElems <= 0 {
		return 0
	}
	kGroups := int64((kElems + KVQuantQ8_0BlockSize - 1) / KVQuantQ8_0BlockSize)
	kBytes := int64(kElems) + kGroups*4 // 1 byte/element + 4 bytes scale per block of 32

	vGroups := int64((vElems + KVQuantTurbo4BlockSize - 1) / KVQuantTurbo4BlockSize)
	vBytes := int64((vElems+1)/2) + vGroups*4 // 0.5 byte/element + 4 bytes scale per block of 32

	perPos := kBytes + vBytes
	return perPos * layers * int64(positions)
}

type AttentionCosineEntropyLoss struct {
	CosineDistanceLoss  float64 `json:"cosine_distance_loss"`
	OrigEntropy         float64 `json:"orig_entropy"`
	OriginalEntropy     float64 `json:"original_entropy"`
	DequantEntropy      float64 `json:"dequant_entropy"`
	DequantizedEntropy  float64 `json:"dequantized_entropy"`
	RelativeEntropyLoss float64 `json:"relative_entropy_loss"`
	CombinedLoss        float64 `json:"combined_loss"`
}

func ComputeAttentionCosineEntropyLoss(query []float32, keysOrig, valsOrig, keysDq, valsDq [][]float32) AttentionCosineEntropyLoss {
	T := len(keysOrig)
	if T == 0 || len(query) == 0 || len(valsOrig) != T || len(keysDq) != T || len(valsDq) != T {
		return AttentionCosineEntropyLoss{}
	}

	d := len(query)
	scale := 1.0 / math.Sqrt(float64(d))

	// 1. Scaled dot-product attention scores
	scoresOrig := make([]float64, T)
	scoresDq := make([]float64, T)
	var maxOrig, maxDq float64
	for i := 0; i < T; i++ {
		var dotO, dotD float64
		kO := keysOrig[i]
		kD := keysDq[i]
		for j := 0; j < d && j < len(kO) && j < len(kD); j++ {
			qj := float64(query[j])
			dotO += qj * float64(kO[j])
			dotD += qj * float64(kD[j])
		}
		sO := dotO * scale
		sD := dotD * scale
		scoresOrig[i] = sO
		scoresDq[i] = sD
		if i == 0 || sO > maxOrig {
			maxOrig = sO
		}
		if i == 0 || sD > maxDq {
			maxDq = sD
		}
	}

	// 2. Softmax attention probabilities
	probsOrig := make([]float64, T)
	probsDq := make([]float64, T)
	var sumOrig, sumDq float64
	for i := 0; i < T; i++ {
		pO := math.Exp(scoresOrig[i] - maxOrig)
		pD := math.Exp(scoresDq[i] - maxDq)
		probsOrig[i] = pO
		probsDq[i] = pD
		sumOrig += pO
		sumDq += pD
	}
	for i := 0; i < T; i++ {
		probsOrig[i] /= sumOrig
		probsDq[i] /= sumDq
	}

	// 3. Shannon Entropy
	var hOrig, hDq float64
	for i := 0; i < T; i++ {
		if probsOrig[i] > 1e-15 {
			hOrig -= probsOrig[i] * math.Log(probsOrig[i])
		}
		if probsDq[i] > 1e-15 {
			hDq -= probsDq[i] * math.Log(probsDq[i])
		}
	}

	// 4. Relative Entropy Loss (Kullback-Leibler divergence D_KL(P_orig || P_dq))
	var relEntropy float64
	for i := 0; i < T; i++ {
		pO := probsOrig[i]
		pD := probsDq[i]
		if pO > 1e-15 && pD > 1e-15 {
			relEntropy += pO * math.Log(pO/pD)
		}
	}
	if relEntropy < 0 {
		relEntropy = 0
	}

	// 5. Context Vectors
	valDim := len(valsOrig[0])
	ctxOrig := make([]float64, valDim)
	ctxDq := make([]float64, valDim)
	for i := 0; i < T; i++ {
		pO := probsOrig[i]
		pD := probsDq[i]
		vO := valsOrig[i]
		vD := valsDq[i]
		for j := 0; j < valDim && j < len(vO) && j < len(vD); j++ {
			ctxOrig[j] += pO * float64(vO[j])
			ctxDq[j] += pD * float64(vD[j])
		}
	}

	// 6. Context vector cosine similarity & distance loss
	var dotCtx, normOrig, normDq float64
	for j := 0; j < valDim; j++ {
		dotCtx += ctxOrig[j] * ctxDq[j]
		normOrig += ctxOrig[j] * ctxOrig[j]
		normDq += ctxDq[j] * ctxDq[j]
	}
	cosSim := 1.0
	denom := math.Sqrt(normOrig) * math.Sqrt(normDq)
	if denom > 0 {
		cosSim = dotCtx / denom
		if cosSim > 1.0 {
			cosSim = 1.0
		} else if cosSim < -1.0 {
			cosSim = -1.0
		}
	}
	cosDistLoss := 1.0 - cosSim
	if cosDistLoss < 0 {
		cosDistLoss = 0
	}

	combined := cosDistLoss + relEntropy

	return AttentionCosineEntropyLoss{
		CosineDistanceLoss:  cosDistLoss,
		OrigEntropy:         hOrig,
		OriginalEntropy:     hOrig,
		DequantEntropy:      hDq,
		DequantizedEntropy:  hDq,
		RelativeEntropyLoss: relEntropy,
		CombinedLoss:        combined,
	}
}
