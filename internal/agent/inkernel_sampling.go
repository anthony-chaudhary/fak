package agent

import (
	"errors"
	"math"
	"math/rand"
	"sort"

	"github.com/anthony-chaudhary/fak/internal/model"
)

// SampleLogits returns the next token id: argmax when temp<=0, else a
// temperature-scaled softmax draw.
func SampleLogits(logits []float32, temp float64, rng *rand.Rand) int {
	return sampleLogits(logits, temp, 0, 0, rng)
}

const clusterSamplingMinVocabulary = 1 << 16

type samplingTruncationPath uint8

const (
	samplingTruncationCPU samplingTruncationPath = iota
	samplingTruncationCluster
)

// samplingTruncationEnvelope records the capabilities that a future device-side
// sampler must prove before it may keep a very wide vocabulary resident and launch
// truncation across a thread-block cluster. Zero values deliberately select the CPU
// oracle/fallback used by the current host sampler.
type samplingTruncationEnvelope struct {
	clusterCapable bool
	deviceResident bool
}

// selectSamplingTruncationPath is the fail-closed dispatch seam for the
// cluster-launched top-k/top-p mechanism. It selects the cluster path only when a
// truncation is requested, the vocabulary is wide enough to justify partitioning,
// and the backend explicitly proves both cluster launch support and device
// residency. Selection is not execution: callers without a device implementation
// continue through applyCPUSamplingTruncation as the correctness oracle/fallback.
func selectSamplingTruncationPath(vocabSize int, topP float64, topK int, env samplingTruncationEnvelope) samplingTruncationPath {
	truncatesTopK := topK > 0 && topK < vocabSize
	truncatesTopP := topP > 0 && topP < 1
	if vocabSize >= clusterSamplingMinVocabulary && (truncatesTopK || truncatesTopP) && env.clusterCapable && env.deviceResident {
		return samplingTruncationCluster
	}
	return samplingTruncationCPU
}

// samplerWorkspace is the per-session scratch the in-kernel sampler reuses so a
// served token never allocates: the size-V probability row, the index permutation the
// truncation sorts consume, the concrete sort.Interface that sorts that permutation
// without the closure allocation sort.Slice pays, the top-k heap scratch and its key
// backup, and the float32 effective-logits row the bias/penalty paths build on. One
// workspace is owned per decode lane; it grows monotonically to the widest vocabulary
// it has seen and is then reused allocation-free for every subsequent token.
type samplerWorkspace struct {
	probs  []float64
	order  []int
	heap   []int
	vals   []float64
	eff    []float32
	sorter probSorter
	// mass is the exact post-truncation denominator passed to the most recent
	// stochastic draw. Keep it rather than re-summing or re-normalizing the row.
	mass float64
	// nonFinite reports that the last sampled row held NaN or +Inf, or had no
	// finite logit, so the drawn token is not a sample of the model output.
	nonFinite bool
}

// ErrNonFiniteLogits refuses a token drawn from a row with NaN or +Inf logits or
// no finite logit. DeepInfer's fused sampler asserts the same condition before
// sampling (Apache-2.0, deepseek-ai/DeepInfer
// deepinfer/model_executor/layers/tilelang_ops/cuda/fused_sample.py at
var ErrNonFiniteLogits = errors.New("native sampler: logits contain NaN or +Inf, or no finite entry")

func (w *samplerWorkspace) resize(vocab int) {
	if cap(w.probs) < vocab {
		w.probs = make([]float64, vocab)
	}
	w.probs = w.probs[:vocab]
}

func (w *samplerWorkspace) orderBuf(n int) []int {
	if cap(w.order) < n {
		w.order = make([]int, n)
	}
	return w.order[:n]
}

func (w *samplerWorkspace) heapBuf(k int) []int {
	if cap(w.heap) < k {
		w.heap = make([]int, k)
	}
	return w.heap[:k]
}

func (w *samplerWorkspace) valBuf(k int) []float64 {
	if cap(w.vals) < k {
		w.vals = make([]float64, k)
	}
	return w.vals[:k]
}

func (w *samplerWorkspace) effBuf(n int) []float32 {
	if cap(w.eff) < n {
		w.eff = make([]float32, n)
	}
	return w.eff[:n]
}

// effectiveLogits borrows the processed row after the matching sampler call.
func (w *samplerWorkspace) effectiveLogits(logits []float32, bias model.LogitBias, freqPenalty, presPenalty float64) []float32 {
	if len(bias) > 0 || freqPenalty != 0 || presPenalty != 0 {
		return w.eff[:len(logits)]
	}
	return logits
}

// probSorter is the concrete sort.Interface over an index permutation. Unlike the
// sort.Slice closure it replaces, constructing and sorting it allocates nothing once
// its probs/idx slices are wired to a workspace buffer. tieByIndex makes equal
// probability deterministic by keeping the lower token index. The nucleus path
// enables it because sort.Sort is not stable; relying on input order would leave the
// exact kept set unspecified when top-p cuts through a tie.
type probSorter struct {
	probs      []float64
	idx        []int
	tieByIndex bool
}

func (s *probSorter) Len() int { return len(s.idx) }
func (s *probSorter) Less(a, b int) bool {
	ia, ib := s.idx[a], s.idx[b]
	pa, pb := s.probs[ia], s.probs[ib]
	if pa != pb {
		return pa > pb
	}
	if s.tieByIndex {
		return ia < ib
	}
	return false
}
func (s *probSorter) Swap(a, b int) { s.idx[a], s.idx[b] = s.idx[b], s.idx[a] }

// applyCPUSamplingTruncation is the explicit host oracle/fallback. The current
// sampler always uses it because its probability row is host-resident; a future
// device caller may use selectSamplingTruncationPath before choosing a device
// implementation without weakening this fallback.
func applyCPUSamplingTruncation(probs []float64, sum, topP float64, topK int) float64 {
	return (&samplerWorkspace{}).applyCPUSamplingTruncation(probs, sum, topP, topK)
}

func (w *samplerWorkspace) applyCPUSamplingTruncation(probs []float64, sum, topP float64, topK int) float64 {
	// Host softmax materializes probs here, so the zero capability envelope must
	// fail closed to the existing CPU oracle/fallback.
	_ = selectSamplingTruncationPath(len(probs), topP, topK, samplingTruncationEnvelope{})
	if topK > 0 && topK < len(probs) {
		sum = w.topKTruncate(probs, sum, topK)
	}
	if topP > 0 && topP < 1 {
		sum = w.nucleusTruncate(probs, sum, topP)
	}
	return sum
}

// sampleLogits is the in-kernel sampler. topK then topP truncate the stochastic
// path, in that order (the standard top-k → top-p pipeline): top-k keeps only the k
// highest-probability tokens, then nucleus (top-p) keeps the smallest set whose
// cumulative mass reaches topP. The tail each step excludes is zeroed before the
// draw. A topK<=0 or topK>=len(logits) disables top-k; a topP<=0 or topP>=1 disables
// nucleus — with both off the draw is the full softmax, byte-for-byte the pre-seam
// behavior. The single most-probable token is always kept so neither cutoff can
// empty the candidate set. Both shape only the stochastic path: temp<=0 stays pure
// argmax (top-k/top-p never change the argmax winner).
//
// The package-level entry point allocates a one-shot workspace; a caller that samples
// every token (the served decode lane) holds a samplerWorkspace and calls
// sampleLogitsWS instead, reusing its buffers allocation-free.
func sampleLogits(logits []float32, temp, topP float64, topK int, rng *rand.Rand) int {
	return sampleLogitsWS(logits, temp, topP, topK, rng, &samplerWorkspace{})
}

// sampleLogitsWS is sampleLogits over a caller-owned reusable workspace. After the
// first call sizes the workspace to the vocabulary, repeated calls allocate nothing.
func sampleLogitsWS(logits []float32, temp, topP float64, topK int, rng *rand.Rand, w *samplerWorkspace) int {
	return sampleLogitsCoreWS(logits, temp, topP, topK, rng, 0, false, w)
}

func sampleLogitsCoinWS(logits []float32, temp, topP float64, topK int, coin float64, w *samplerWorkspace) int {
	return sampleLogitsCoreWS(logits, temp, topP, topK, nil, coin, true, w)
}

func sampleLogitsCoreWS(logits []float32, temp, topP float64, topK int, rng *rand.Rand, coin float64, hasCoin bool, w *samplerWorkspace) int {
	if samplerArgmaxPredicateEnabled && greedyArgmaxSuffices(topK, false, false, false, 0, false) {
		temp = 0
	}
	return sampleLogitsMinPCoreWS(logits, temp, topP, topK, 0, rng, coin, hasCoin, w)
}

// samplerArgmaxPredicateEnabled gates the greedy-argmax shortcut for temp>0 rows
// whose top_k is 1. Default off: behavior is unchanged until a caller opts in.
var samplerArgmaxPredicateEnabled = false

// greedyArgmaxSuffices is the closed host predicate adapted from modular/modular
// 88ab8913af sampling_logits_processor.py:66 (Apache-2.0 WITH LLVM-exception). It is
// true only when constrained decoding is off, top_k==1, and no logits processor,
// penalty, min_new_tokens floor, or logprob scoring is active. Then a plain argmax
// over raw logits picks every token: temperature preserves argmax, top-k=1 keeps
// only argmax, and min-p always retains the maximum.
func greedyArgmaxSuffices(topK int, constrained, hasProcessors, hasPenalty bool, minNewTokens int, scoring bool) bool {
	return topK == 1 && !constrained && !hasProcessors && !hasPenalty && minNewTokens <= 0 && !scoring
}

func samplerUsesArgmax(temp float64, topK, vocab int) bool {
	return temp <= 0 || (samplerArgmaxPredicateEnabled && topK == 1 && vocab > 1)
}

// sampleLogitsMinPCoreWS is the sampler core with a min-p cutoff. A positive minP
// drops every token whose temperature-scaled probability is below minP times the
// most probable token's; top-k and then top-p truncate the survivors. That is
// vLLM v1's order (v0.11.0 vllm/v1/sample/sampler.py: temperature, the
// argmax-invariant min-p processor, then top-k/top-p); llama.cpp's default chain
// instead runs min_p after top-k/top-p and before temperature, and DeepInfer's
// SamplingParams has no min_p. temp<=0 returns the argmax before the cutoff, so
// min_p never changes a greedy pick. minP<=0 or NaN skips the stage, so the draw
// is bit-identical to the path without it.
func sampleLogitsMinPCoreWS(logits []float32, temp, topP float64, topK int, minP float64, rng *rand.Rand, coin float64, hasCoin bool, w *samplerWorkspace) int {
	nonFinite, finite := false, false
	if samplerUsesArgmax(temp, topK, len(logits)) {
		best, bi := float32(math.Inf(-1)), 0
		for i, x := range logits {
			if x != x || x > math.MaxFloat32 {
				nonFinite = true
			} else if x >= -math.MaxFloat32 {
				finite = true
			}
			if x > best {
				best, bi = x, i
			}
		}
		w.nonFinite = nonFinite || !finite
		return bi
	}
	maxL := float32(-math.MaxFloat32)
	for _, x := range logits {
		if x != x || x > math.MaxFloat32 {
			nonFinite = true
		} else if x >= -math.MaxFloat32 {
			finite = true
		}
		if x > maxL {
			maxL = x
		}
	}
	w.nonFinite = nonFinite || !finite
	w.resize(len(logits))
	probs := w.probs
	sum, selected := w.smallTopKSoftmax(logits, maxL, temp, topK)
	if !selected {
		sum = 0
		for i, x := range logits {
			p := math.Exp(float64(x-maxL) / temp)
			probs[i] = p
			sum += p
		}
	}
	if minP > 0 {
		sum = minPTruncate(probs, sum, minP)
	}
	sum = w.applyCPUSamplingTruncation(probs, sum, topP, topK)
	w.mass = sum
	if !hasCoin {
		coin = rng.Float64()
	}
	return sampleProbabilityRow(probs, sum, coin)
}

// smallTopKSoftmax preselects a bounded explicit top-k before Exp. It accepts
// only a strict gap between the canonical kth and (k+1)th weights: float32
// subtraction and Exp can collapse distinct logits, in which case the original
// full-softmax path must resolve probability ties by token id instead.
// The caller has already checked the entire row for invalid logits. Masked -Inf
// remains legal. On refusal, the caller overwrites the scratch probability row.
func (w *samplerWorkspace) smallTopKSoftmax(logits []float32, maxL float32, temp float64, k int) (float64, bool) {
	if w.nonFinite || !(temp > 0) || math.IsInf(temp, 0) || k <= 0 || k > topKSmallKThreshold || k >= len(logits) {
		return 0, false
	}
	// A prefix of k+1 global maxima proves the cutoff is tied without a heap
	// sweep. This makes common flat rows decline cheaply. For ordinary rows
	// the check stops at the first nonmaximum, usually the first entry.
	maxPrefix := 0
	for _, x := range logits[:k+1] {
		if x != maxL {
			break
		}
		maxPrefix++
	}
	if maxPrefix > k {
		return 0, false
	}
	for i, x := range logits {
		w.probs[i] = float64(x)
	}
	var indices [topKSmallKThreshold + 1]int
	head := indices[:k+1]
	topKSelectHeap(head, w.probs)
	topKRankSort(head, w.probs)
	weight := func(id int) float64 { return math.Exp(float64(logits[id]-maxL) / temp) }
	if !(weight(head[k-1]) > weight(head[k])) {
		return 0, false
	}
	clear(w.probs)
	for _, id := range head[:k] {
		w.probs[id] = weight(id)
	}
	// Match the existing top-k renormalization in ascending token-id order.
	var sum float64
	for _, p := range w.probs {
		sum += p
	}
	return sum, true
}

// minPTruncate zeroes, in place, every probability below minP times the row
// maximum and returns the surviving mass. Comparing the unnormalized
// temperature-scaled weights is the normalized rule p_i >= minP*p_max without a
// division. The maximum always survives, even for minP > 1.
func minPTruncate(probs []float64, sum, minP float64) float64 {
	var pmax float64
	for _, p := range probs {
		if p > pmax {
			pmax = p
		}
	}
	threshold := min(minP*pmax, pmax)
	if !(threshold > 0) {
		return sum
	}
	var kept float64
	for i, p := range probs {
		if p < threshold {
			probs[i] = 0
			continue
		}
		kept += p
	}
	return kept
}

// nativeTopP resolves a request top_p for the host sampler, where topP<=0 means
// no nucleus. An omitted top_p keeps that meaning. An explicit 0 asks for the
// narrowest nucleus, so it becomes the smallest positive cutoff; the nucleus
// always keeps its first token, so the draw is the most probable token (the
// top_p -> 0+ limit, which llama.cpp and Hugging Face also give top_p=0).
func nativeTopP(topP *float64) float64 {
	switch {
	case topP == nil:
		return 0
	case *topP == 0:
		return math.SmallestNonzeroFloat64
	default:
		return *topP
	}
}

// sampleProbabilityRow inverts one probability row with a coin in [0,1). It uses
// the strict CDF boundary from DeepInfer's reference sampler: a zero-mass token is
// never selected, including when coin is exactly zero, and a coin exactly on a CDF
// boundary belongs to the next positive interval. The input row remains unchanged.
// Adapted from DeepInfer at 774ce244; see third_party/deepinfer-sampling/NOTICE.
func sampleProbabilityRow(probs []float64, sum, coin float64) int {
	target := coin * sum
	var cumulative float64
	for i, p := range probs {
		if p <= 0 {
			continue
		}
		cumulative += p
		if cumulative > target {
			return i
		}
	}
	// Fall back to the last token with nonzero mass (nucleus zeroed the tail).
	for i := len(probs) - 1; i >= 0; i-- {
		if probs[i] > 0 {
			return i
		}
	}
	// Preserve the historical last-index sentinel for an invalid row with no
	// positive mass. Sampling callers are responsible for supplying sum > 0.
	return len(probs) - 1
}

// sampleLogitsWithBias applies the OpenAI logit_bias map before the existing in-kernel
// sampler. The nil/empty map is a strict no-op, preserving the historical argmax /
// stochastic path byte-for-byte. Biases are clamped to the same [-100, 100] bound the
// native model constraint sink uses.
func sampleLogitsWithBias(logits []float32, temp, topP float64, topK int, bias model.LogitBias, rng *rand.Rand) int {
	return sampleLogitsWithBiasWS(logits, temp, topP, topK, bias, rng, &samplerWorkspace{})
}

func sampleLogitsWithBiasWS(logits []float32, temp, topP float64, topK int, bias model.LogitBias, rng *rand.Rand, w *samplerWorkspace) int {
	return sampleLogitsWithBiasCoreWS(logits, temp, topP, topK, 0, bias, rng, 0, false, w)
}

func sampleLogitsWithBiasCoreWS(logits []float32, temp, topP float64, topK int, minP float64, bias model.LogitBias, rng *rand.Rand, coin float64, hasCoin bool, w *samplerWorkspace) int {
	if len(bias) == 0 {
		return sampleLogitsMinPCoreWS(logits, temp, topP, topK, minP, rng, coin, hasCoin, w)
	}
	eff := w.effBuf(len(logits))
	copy(eff, logits)
	applyLogitBias(eff, bias)
	return sampleLogitsMinPCoreWS(eff, temp, topP, topK, minP, rng, coin, hasCoin, w)
}

// applyLogitBias adds the OpenAI logit_bias map into logits IN PLACE. Out-of-range
// token ids are skipped; biases are clamped to the same [-100, 100] bound the native
// model constraint sink uses. Factored out of sampleLogitsWithBias so
// sampleLogitsWithPenalty can share the exact same clamp/add behavior.
func applyLogitBias(logits []float32, bias model.LogitBias) {
	for tok, b := range bias {
		if tok < 0 || tok >= len(logits) {
			continue
		}
		logits[tok] += float32(clampLogitBias(b))
	}
}

func clampLogitBias(bias float64) float64 {
	return min(max(bias, -model.LogitBiasClamp), model.LogitBiasClamp)
}

// sampleLogitsWithPenalty applies the OpenAI logit_bias map AND the OpenAI
// frequency/presence repetition penalties before the existing in-kernel sampler:
//
//	logit[t] -= frequency_penalty*count[t] + presence_penalty*(1 if count[t]>0 else 0)
//
// counts is indexed by token id and holds how many times each token has already been
// generated in this response (the caller's running per-token histogram); a nil/short
// counts slice treats every token as count 0. Both a zero frequencyPenalty AND a zero
// presencePenalty make this a byte-for-byte no-op versus sampleLogitsWithBias (the
// penalty term is skipped entirely, not just multiplied by zero), so an
// unset/zero-valued request reproduces the exact pre-penalty output.
func sampleLogitsWithPenalty(logits []float32, temp, topP float64, topK int, bias model.LogitBias, frequencyPenalty, presencePenalty float64, counts []int32, rng *rand.Rand) int {
	return sampleLogitsWithPenaltyWS(logits, temp, topP, topK, bias, frequencyPenalty, presencePenalty, counts, rng, &samplerWorkspace{})
}

func sampleLogitsWithPenaltyWS(logits []float32, temp, topP float64, topK int, bias model.LogitBias, frequencyPenalty, presencePenalty float64, counts []int32, rng *rand.Rand, w *samplerWorkspace) int {
	return sampleLogitsWithPenaltyCoreWS(logits, temp, topP, topK, 0, bias, frequencyPenalty, presencePenalty, counts, rng, 0, false, w)
}

func sampleLogitsWithPenaltyCoinWS(logits []float32, temp, topP float64, topK int, bias model.LogitBias, frequencyPenalty, presencePenalty float64, counts []int32, coin float64, w *samplerWorkspace) int {
	return sampleLogitsWithPenaltyCoreWS(logits, temp, topP, topK, 0, bias, frequencyPenalty, presencePenalty, counts, nil, coin, true, w)
}

// sampleLogitsWithPenaltyDistributionWS exposes the served sampler's target row
// without advancing any RNG. It runs the actual sampler with an explicit zero
// coin, discards that draw, and retains its float64 weights and exact returned
// truncation mass. No log/exp round trip, probability conversion, or second
// normalization is performed. Sampling Weights with Mass via sampleProbabilityRow
// therefore uses the same strict CDF boundaries as the ordinary sampler.
//
// Temperature, min-p, top-k, top-p, bias and penalty behavior stays with the
// existing core. Greedy rows become a point mass at its existing greedy winner;
// malformed rows are refused rather than exposing the sampler's invalid sentinel.
// Weights is token-indexed scratch borrowed until the next use of w. A consumer
// retaining multiple target positions must copy it before processing another row.
// This row-only helper cannot advance grammar state or hypothetical prefix counts:
// a speculative serving caller must separately admit those stateful transforms.
func sampleLogitsWithPenaltyDistributionWS(logits []float32, temp, topP float64, topK int, minP float64, bias model.LogitBias, frequencyPenalty, presencePenalty float64, counts []int32, w *samplerWorkspace) (model.SpecProbabilityRow, error) {
	token := sampleLogitsWithPenaltyCoreWS(logits, temp, topP, topK, minP, bias, frequencyPenalty, presencePenalty, counts, nil, 0, true, w)
	if w.nonFinite {
		return model.SpecProbabilityRow{}, ErrNonFiniteLogits
	}
	if samplerUsesArgmax(temp, topK, len(logits)) {
		w.resize(len(logits))
		clear(w.probs)
		w.probs[token] = 1
		w.mass = 1
	}
	if !(w.mass > 0) || math.IsInf(w.mass, 0) {
		return model.SpecProbabilityRow{}, model.ErrSpecRejectionProbability
	}
	return model.SpecProbabilityRow{Weights: w.probs, Mass: w.mass}, nil
}

// sampleLogitsWithPenaltyCoreWS is the served decode lane's sampler: logit_bias and
// the repetition penalties shape the logits, then sampleLogitsMinPCoreWS applies
// temperature, min_p, top-k and top-p in that order. minP 0 is the historical draw.
func sampleLogitsWithPenaltyCoreWS(logits []float32, temp, topP float64, topK int, minP float64, bias model.LogitBias, frequencyPenalty, presencePenalty float64, counts []int32, rng *rand.Rand, coin float64, hasCoin bool, w *samplerWorkspace) int {
	if frequencyPenalty == 0 && presencePenalty == 0 {
		return sampleLogitsWithBiasCoreWS(logits, temp, topP, topK, minP, bias, rng, coin, hasCoin, w)
	}
	eff := w.effBuf(len(logits))
	copy(eff, logits)
	if len(bias) > 0 {
		applyLogitBias(eff, bias)
	}
	for tok, c := range counts {
		if tok >= len(eff) || c <= 0 {
			continue
		}
		penalty := frequencyPenalty*float64(c) + presencePenalty
		if b := bias[tok]; b != 0 {
			eff[tok] = float32(float64(logits[tok]) + (clampLogitBias(b) - penalty))
			continue
		}
		eff[tok] -= float32(penalty)
	}
	return sampleLogitsMinPCoreWS(eff, temp, topP, topK, minP, rng, coin, hasCoin, w)
}

// nucleusTruncate zeroes every probability outside the top-p nucleus in place and
// returns the surviving mass (the new normalization sum). The nucleus is the
// smallest set of highest-probability tokens whose cumulative mass reaches topP;
// the single most-probable token is always kept so the nucleus is never empty.
// probs is unsorted on entry and stays index-aligned to the caller's logits.
func nucleusTruncate(probs []float64, sum, topP float64) float64 {
	return (&samplerWorkspace{}).nucleusTruncate(probs, sum, topP)
}

func (w *samplerWorkspace) nucleusTruncate(probs []float64, sum, topP float64) float64 {
	if len(probs) == 0 {
		return 0
	}
	if newSum, ok := w.nucleusTruncatePrefix(probs, topP*sum); ok {
		return newSum
	}
	return w.nucleusTruncateFull(probs, sum, topP)
}

// nucleusTruncatePrefix sorts only the tokens at or above a probability threshold
// whose mass reaches target. Every other token is strictly less probable, so those
// candidates are exactly the head of the full descending order and the cutoff walk
// over them matches the full sort bit for bit. It declines (ok=false) when no
// threshold isolates a small head or when the walk would continue past the head.
// The threshold search adapts DeepInfer's sort-free top-p selection (Apache-2.0,
// deepseek-ai/DeepInfer deepinfer/model_executor/layers/tilelang_ops/fused_sample.py
func (w *samplerWorkspace) nucleusTruncatePrefix(probs []float64, target float64) (float64, bool) {
	var pmax float64
	for _, p := range probs {
		if p != p {
			return 0, false
		}
		if p > pmax {
			pmax = p
		}
	}
	if pmax <= 0 {
		return 0, false
	}
	threshold := 0.0
	for scale := 1.0 / 16; scale >= 1.0/(1<<20); scale /= 16 {
		t := pmax * scale
		var mass float64
		n := 0
		for _, p := range probs {
			if p >= t {
				mass += p
				n++
			}
		}
		if 2*n > len(probs) {
			return 0, false
		}
		if mass >= target {
			threshold = t
			break
		}
	}
	if threshold == 0 {
		return 0, false
	}
	order := w.orderBuf(len(probs))[:0]
	for i, p := range probs {
		if p >= threshold {
			order = append(order, i)
		}
	}
	w.sorter.probs = probs
	w.sorter.idx = order
	w.sorter.tieByIndex = true
	sort.Sort(&w.sorter)
	var cum float64
	cutoff := -1
	for rank, idx := range order {
		if rank > 0 && cum >= target {
			cutoff = rank
			break
		}
		cum += probs[idx]
	}
	if cutoff < 0 {
		if cum < target {
			return 0, false
		}
		cutoff = len(order)
	}
	for _, idx := range order[cutoff:] {
		probs[idx] = 0
	}
	for i, p := range probs {
		if p < threshold {
			probs[i] = 0
		}
	}
	var newSum float64
	for _, p := range probs {
		newSum += p
	}
	return newSum, true
}

func (w *samplerWorkspace) nucleusTruncateFull(probs []float64, sum, topP float64) float64 {
	order := w.orderBuf(len(probs))
	for i := range order {
		order[i] = i
	}
	w.sorter.probs = probs
	w.sorter.idx = order
	// DeepInfer's reference uses a stable descending sort. Since order starts as
	// token-id order, lower token id wins equal-probability ties.
	w.sorter.tieByIndex = true
	sort.Sort(&w.sorter)
	target := topP * sum
	var cum float64
	cutoff := len(order)
	for rank, idx := range order {
		// Stop BEFORE adding this token once the nucleus already reached the target —
		// the kept set is the minimal prefix whose mass >= target. Rank 0 is always
		// kept (the head token) so the nucleus is never empty.
		if rank > 0 && cum >= target {
			cutoff = rank
			break
		}
		cum += probs[idx]
	}
	for _, idx := range order[cutoff:] {
		probs[idx] = 0
	}
	var newSum float64
	for _, p := range probs {
		newSum += p
	}
	return newSum
}

// descProbOrder returns the indices of probs ordered by the caller's less comparator, which
// ranks two ELEMENT indices (not positions in the returned slice). It is the shared
// highest-probability-first index permutation the correctness references sort on. The
// sampler hot path no longer calls it (it drives probSorter directly to stay
// allocation-free); it remains the golden oracle in the parity tests.
func descProbOrder(probs []float64, less func(i, j int) bool) []int {
	order := make([]int, len(probs))
	for i := range order {
		order[i] = i
	}
	sort.Slice(order, func(a, b int) bool { return less(order[a], order[b]) })
	return order
}

// maskKept zeroes every probability whose index is not in kept (in place) and returns the
// surviving mass (the new normalization sum) — the renormalization oracle for topKTruncate.
func maskKept(probs []float64, kept map[int]bool) float64 {
	var newSum float64
	for i := range probs {
		if kept[i] {
			newSum += probs[i]
		} else {
			probs[i] = 0
		}
	}
	return newSum
}

const topKSmallKThreshold = 64

// topKRankWorse is the top-k candidate relation: position ia is worse than ib
// when its probability is lower, or equal and its input position higher. It is
// the single value-desc / id-asc order the whole bounded-selection seam ranks by,
// so the greedy pick, the heap admission test, and the final rank sort all agree.
func topKRankWorse(probs []float64, ia, ib int) bool {
	pa, pb := probs[ia], probs[ib]
	if pa != pb {
		return pa < pb
	}
	return ia > ib
}

// topKHeapLess returns true if heap index a is worse than heap index b under
// topKRankWorse (lower probability, or equal probability and higher index).
func topKHeapLess(heap []int, probs []float64, a, b int) bool {
	return topKRankWorse(probs, heap[a], heap[b])
}

func topKSiftDown(heap []int, probs []float64, root, n int) {
	for {
		child := 2*root + 1
		if child >= n {
			break
		}
		if right := child + 1; right < n && topKHeapLess(heap, probs, right, child) {
			child = right
		}
		if !topKHeapLess(heap, probs, child, root) {
			break
		}
		heap[root], heap[child] = heap[child], heap[root]
		root = child
	}
}

// topKSelectHeap fills heap (len k, caller-owned, k >= 1) with the k best
// positions of probs under topKRankWorse, leaving them in heap (unsorted) order.
// It is the shared O(V log k) bounded-selection sweep of the top-k seam: seed
// the first k positions, build the min-heap, then admit each later position only
// while it beats the current worst (the root). No allocation.
func topKSelectHeap(heap []int, probs []float64) {
	k := len(heap)
	for i := 0; i < k; i++ {
		heap[i] = i
	}
	for i := k/2 - 1; i >= 0; i-- {
		topKSiftDown(heap, probs, i, k)
	}

	rootProb := probs[heap[0]]
	for i := k; i < len(probs); i++ {
		if p := probs[i]; p > rootProb {
			heap[0] = i
			topKSiftDown(heap, probs, 0, k)
			rootProb = probs[heap[0]]
		}
	}
}

// topKRankSort orders idx (the kept set from topKSelectHeap) into deterministic
// rank order: probability descending, ties by ascending input position. Insertion
// sort over the bounded k keeps the pass allocation-free.
func topKRankSort(idx []int, probs []float64) {
	for i := 1; i < len(idx); i++ {
		key := idx[i]
		j := i - 1
		for j >= 0 && topKRankWorse(probs, idx[j], key) {
			idx[j+1] = idx[j]
			j--
		}
		idx[j+1] = key
	}
}

// topKRankOrder returns the k highest-probability positions of probs in
// deterministic rank order — probability descending, ties by ascending input
// position — allocating exactly k indices. It is the bounded-selection face of
// the top-k seam: the returned set is the top-k under that order, so a full sort
// of the row begins with exactly these k. A NaN or infinite probability anywhere
// in the row rejects the whole row with ErrNonFiniteLogits (the host twin of the
// upstream null-on-non-finite-row contract); no partial selection is ever
// returned. The caller owns the returned slice.
//
// Adapted from ashhart/TensorFold zig/src/core/lanes/sampling_selection.zig:7
func topKRankOrder(probs []float64, k int) ([]int, error) {
	if k <= 0 || len(probs) == 0 {
		return nil, nil
	}
	if k > len(probs) {
		k = len(probs)
	}
	for _, p := range probs {
		if math.IsNaN(p) || math.IsInf(p, 0) {
			return nil, ErrNonFiniteLogits
		}
	}
	heap := make([]int, k)
	topKSelectHeap(heap, probs)
	topKRankSort(heap, probs)
	return heap, nil
}

// topKTruncateSmallK implements sort-free bounded selection for k <= 64 via a
// bounded min-heap in O(V log k) time with zero heap allocations on the hot path.
func topKTruncateSmallK(probs []float64, k int) float64 {
	var heapBuf [topKSmallKThreshold]int
	heap := heapBuf[:k]
	topKSelectHeap(heap, probs)

	// Sort kept indices in ascending order (insertion sort over <= 64 elements,
	// zero allocations, ensures deterministic summation order matching maskKept).
	for i := 1; i < k; i++ {
		key := heap[i]
		j := i - 1
		for j >= 0 && heap[j] > key {
			heap[j+1] = heap[j]
			j--
		}
		heap[j+1] = key
	}

	var topVals [topKSmallKThreshold]float64
	var newSum float64
	for j := 0; j < k; j++ {
		idx := heap[j]
		val := probs[idx]
		topVals[j] = val
		newSum += val
	}
	clear(probs)
	for j := 0; j < k; j++ {
		probs[heap[j]] = topVals[j]
	}
	return newSum
}

// topKTruncate zeroes every probability outside the top-k highest-probability
// tokens in place and returns the surviving mass (the new normalization sum). Ties
// at the k-th rank are broken by index order (equal probability breaks by lower index),
// so the kept set is deterministic. probs is unsorted on entry and stays index-aligned
// to the caller's logits. The caller guarantees 0 < k < len(probs); k>=len(probs) is
// a no-op handled before the call so the full distribution stays byte-for-byte the
// pre-seam draw.
func topKTruncate(probs []float64, sum float64, k int) float64 {
	return (&samplerWorkspace{}).topKTruncate(probs, sum, k)
}

func (w *samplerWorkspace) topKTruncate(probs []float64, sum float64, k int) float64 {
	if k <= 0 || len(probs) == 0 {
		clear(probs)
		return 0
	}
	if k >= len(probs) {
		return sum
	}
	if k <= topKSmallKThreshold {
		return topKTruncateSmallK(probs, k)
	}
	return w.topKHeap(probs, k)
}

// topKHeap is the >64 generalization of topKTruncateSmallK over a workspace-backed
// bounded min-heap: O(V log k) time, no full sort and no map. It preserves the exact
// kept-set tie-break (lower index wins) and the ascending-index renormalization order
// of the small-k path and of the reference full-sort oracle.
func (w *samplerWorkspace) topKHeap(probs []float64, k int) float64 {
	heap := w.heapBuf(k)
	topKSelectHeap(heap, probs)

	for i := 1; i < k; i++ {
		key := heap[i]
		j := i - 1
		for j >= 0 && heap[j] > key {
			heap[j+1] = heap[j]
			j--
		}
		heap[j+1] = key
	}

	vals := w.valBuf(k)
	var newSum float64
	for j := 0; j < k; j++ {
		idx := heap[j]
		vals[j] = probs[idx]
		newSum += vals[j]
	}
	clear(probs)
	for j := 0; j < k; j++ {
		probs[heap[j]] = vals[j]
	}
	return newSum
}
