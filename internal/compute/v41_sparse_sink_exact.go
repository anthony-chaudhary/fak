package compute

import (
	"math"
	"os"
)

// V41DeviceSparseAttentionEnv opts the default CUDA build into its exact
// V41SharedAttentionBackend implementation (ds41-g4-device-sparse-attn).
// Default off: absent or any value other than "1" keeps the host sink
// contraction. The FlashMLA-class candidate build tag
// fak_cuda_v41_shared_attention supersedes this path entirely.
const V41DeviceSparseAttentionEnv = "FAK_V41_DEVICE_SPARSE_ATTN"

// V41DeviceSparseAttentionEnabled reads the opt-in on every call. Session
// binding asks once per bind, so a test or operator flip takes effect at the
// next bind without a process restart.
func V41DeviceSparseAttentionEnabled() bool {
	return os.Getenv(V41DeviceSparseAttentionEnv) == "1"
}

// V41SparseSinkExactReference is the Go mirror of the CUDA exact sink kernel
// decomposition in cuda/v41_sparse_sink_exact.cuh. It is a test oracle and is
// never selected as an implementation or a fallback.
//
// The decomposition is chosen so every output bit equals the serial three-pass
// contraction of the V41SharedAttentionBackend contract:
//   - score[h,r]: one sequential dot over d with separately rounded products
//     and sums, then one rounded multiply by scale;
//   - max: order-free (finite inputs; a ±0 tie only flips the sign of a zero
//     shift, and exp(±0)=1);
//   - term[h,r] = float32(exp(float64(score-max))), computed independently;
//   - denominator: one sequential F32 sum, sink term first, in slot order;
//   - weight[h,r] = term/denominator, independently rounded;
//   - out[h,d]: one sequential F32 accumulation over r per element.
//
// Fault attribution follows the serial order: the first non-finite score, then
// the sink exp term, then the first exp term, then the denominator, then
// whichever of the first value-accumulator fault (lowest r, then d) or the
// first weight fault comes first, with the weight winning a tie at the same r.
// words are the decodeV41SharedAttentionStatus records, four per head.
func V41SparseSinkExactReference(q, kv, sink []float32, heads, dim int, scale float32, mode V41SharedAttentionMode) (out []float32, words []uint32) {
	rows := 0
	if dim > 0 {
		rows = len(kv) / dim
	}
	out = make([]float32, heads*dim)
	words = make([]uint32, heads*v41SharedAttentionStatusWords)
	finite := func(v float32) bool { return math.Float32bits(v)&0x7f800000 != 0x7f800000 }
	exp := func(v float32) float32 { return float32(math.Exp(float64(v))) }
	seed := float32(math.Inf(-1))
	if mode == V41SharedAttentionCompressed {
		seed = -math.MaxFloat32
	}
	terms := make([]float32, rows)
	for h := 0; h < heads; h++ {
		st := words[h*v41SharedAttentionStatusWords : (h+1)*v41SharedAttentionStatusWords]
		fault := func(stage V41SharedAttentionStage, slot, element int, value float32) {
			st[0], st[1], st[2], st[3] = uint32(stage), uint32(slot+1), uint32(element+1), math.Float32bits(value)
		}
		qh := q[h*dim : (h+1)*dim]
		scoreFault := -1
		for r := 0; r < rows; r++ {
			var dot float32
			kr := kv[r*dim : (r+1)*dim]
			for d := range qh {
				dot = float32(dot + float32(qh[d]*kr[d]))
			}
			terms[r] = float32(dot * scale)
			if scoreFault < 0 && !finite(terms[r]) {
				scoreFault = r
			}
		}
		if scoreFault >= 0 {
			fault(V41SharedAttentionStageScore, scoreFault, -1, terms[scoreFault])
			continue
		}
		maximum := seed
		if sink != nil {
			maximum = sink[h]
		}
		for _, s := range terms {
			if s > maximum {
				maximum = s
			}
		}
		if maximum == seed {
			continue
		}
		var denominator float32
		if sink != nil {
			denominator = exp(float32(sink[h] - maximum))
			if !finite(denominator) {
				fault(V41SharedAttentionStageExp, -1, -1, denominator)
				continue
			}
		}
		expFault := -1
		for r := range terms {
			terms[r] = exp(float32(terms[r] - maximum))
			if expFault < 0 && !finite(terms[r]) {
				expFault = r
			}
		}
		if expFault >= 0 {
			fault(V41SharedAttentionStageExp, expFault, -1, terms[expFault])
			continue
		}
		for _, t := range terms {
			denominator = float32(denominator + t)
		}
		if !finite(denominator) {
			fault(V41SharedAttentionStageDenominator, -1, -1, denominator)
			continue
		}
		if denominator == 0 {
			continue
		}
		limit, weightBits := rows, uint32(0)
		for r := range terms {
			terms[r] = float32(terms[r] / denominator)
			if limit == rows && !finite(terms[r]) {
				limit, weightBits = r, math.Float32bits(terms[r])
			}
		}
		valueR, valueD, valueBits := rows, 0, uint32(0)
		for d := 0; d < dim; d++ {
			var acc float32
			for r := 0; r < limit; r++ {
				acc = float32(acc + float32(terms[r]*kv[r*dim+d]))
				if !finite(acc) {
					if r < valueR {
						valueR, valueD, valueBits = r, d, math.Float32bits(acc)
					}
					break
				}
			}
			out[h*dim+d] = acc
		}
		switch {
		case valueR < rows:
			st[0], st[1], st[2], st[3] = uint32(V41SharedAttentionStageValue), uint32(valueR+1), uint32(valueD+1), valueBits
		case limit < rows:
			st[0], st[1], st[2], st[3] = uint32(V41SharedAttentionStageWeight), uint32(limit+1), 0, weightBits
		}
	}
	return out, words
}
