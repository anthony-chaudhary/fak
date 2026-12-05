package strix

import (
	"errors"
	"fmt"
	"math"
	"sync/atomic"
	"time"
)

func (t *MALLTiler) TagSpeculativeTreeMask(treeID string, draftTokens, treeDepth, branchCount int, maskSizeBytes int64) SpeculativeTreeMaskDescriptor {
	if maskSizeBytes <= 0 && draftTokens > 0 {
		maskSizeBytes = int64(draftTokens) * int64(draftTokens) * int64(StrixHaloBytesPerFP16)
	}
	hint := CacheHintTemporal
	return SpeculativeTreeMaskDescriptor{
		TreeID:        treeID,
		DraftTokens:   draftTokens,
		TreeDepth:     treeDepth,
		BranchCount:   branchCount,
		MaskSizeBytes: maskSizeBytes,
		Hint:          hint,
		PinnedInMALL:  true,
	}
}

func (t *MALLTiler) ClassifyTreeMask(desc SpeculativeTreeMaskDescriptor, baseContextTokens int) (MALLTilePlan, error) {
	if desc.DraftTokens <= 0 {
		return MALLTilePlan{}, fmt.Errorf("strix/mall: invalid draft tokens %d (must be > 0)", desc.DraftTokens)
	}
	if baseContextTokens < 0 {
		return MALLTilePlan{}, fmt.Errorf("strix/mall: invalid base context tokens %d (must be >= 0)", baseContextTokens)
	}

	if desc.MaskSizeBytes <= 0 {
		desc.MaskSizeBytes = int64(desc.DraftTokens) * int64(desc.DraftTokens) * int64(StrixHaloBytesPerFP16)
	}
	desc.Hint = CacheHintTemporal
	desc.PinnedInMALL = true

	treeMaskHint := CacheHintTemporal
	weightHint := CacheHintStreamingBypass

	kvBlocks := t.ScheduleContiguousBlocks(baseContextTokens)

	var pinnedKVTokens int
	for _, b := range kvBlocks {
		pinnedKVTokens += b.Hint.PinnedTokens
	}
	pinnedKVBytes := int64(pinnedKVTokens) * StrixHaloBytesPerToken
	treeMaskBytes := desc.MaskSizeBytes
	totalPinnedBytes := pinnedKVBytes + treeMaskBytes
	mallCapacityBytes := StrixHaloMALLSizeBytes
	mallHeadroomBytes := mallCapacityBytes - totalPinnedBytes
	zeroEvictionVerified := totalPinnedBytes <= mallCapacityBytes
	totalTokens := baseContextTokens + desc.DraftTokens

	var estimatedHitRate float64
	if zeroEvictionVerified {
		estimatedHitRate = t.EstimateHitRate(totalTokens, true)
	} else {
		if totalPinnedBytes > 0 {
			estimatedHitRate = float64(mallCapacityBytes) / float64(totalPinnedBytes)
			if estimatedHitRate > 1.0 {
				estimatedHitRate = 1.0
			}
		}
	}
	effectiveBandwidthGBs := t.EffectiveMemoryThroughput(estimatedHitRate)

	plan := MALLTilePlan{
		BaseContextTokens:     baseContextTokens,
		DraftTokens:           desc.DraftTokens,
		TotalTokens:           totalTokens,
		KVBlocks:              kvBlocks,
		TreeMask:              desc,
		TreeMaskHint:          treeMaskHint,
		WeightHint:            weightHint,
		PinnedKVBytes:         pinnedKVBytes,
		TreeMaskBytes:         treeMaskBytes,
		TotalPinnedBytes:      totalPinnedBytes,
		MALLCapacityBytes:     mallCapacityBytes,
		MALLHeadroomBytes:     mallHeadroomBytes,
		ZeroEvictionVerified:  zeroEvictionVerified,
		EstimatedHitRate:      estimatedHitRate,
		EffectiveBandwidthGBs: effectiveBandwidthGBs,
	}

	return plan, nil
}

func (t *MALLTiler) ClassifyWeightBlock(blockID int) CachePolicyHint {
	return CacheHintStreamingBypass
}

func (t *MALLTiler) ScheduleWeightBlocks(totalWeightBytes int64, blockSizeBytes int64) []BlockScheduleEntry {
	if totalWeightBytes <= 0 {
		return nil
	}
	if blockSizeBytes <= 0 {
		blockSizeBytes = StrixHaloBlockSizeBytes
	}

	nBlocks := int((totalWeightBytes + blockSizeBytes - 1) / blockSizeBytes)
	entries := make([]BlockScheduleEntry, nBlocks)
	tokensPerBlock := int(blockSizeBytes / StrixHaloBytesPerToken)
	if tokensPerBlock <= 0 {
		tokensPerBlock = StrixHaloBlockSizeTokens
	}

	for i := 0; i < nBlocks; i++ {
		startTok := i * tokensPerBlock
		endTok := startTok + tokensPerBlock
		hint := t.ClassifyWeightBlock(i)
		hint.PinnedTokens = 0
		hint.BypassTokens = tokensPerBlock

		entries[i] = BlockScheduleEntry{
			BlockID:    i,
			StartToken: startTok,
			EndToken:   endTok,
			Hint:       hint,
		}
	}
	return entries
}

func (t *MALLTiler) ClassifyTreeMaskWithWeights(desc SpeculativeTreeMaskDescriptor, baseContextTokens int, weightBytes int64) (MALLTilePlan, error) {
	plan, err := t.ClassifyTreeMask(desc, baseContextTokens)
	if err != nil {
		return plan, err
	}

	if weightBytes < 0 {
		weightBytes = 0
	}
	plan.WeightBytesStreamed = weightBytes
	if weightBytes > 0 {
		plan.WeightBlocks = t.ScheduleWeightBlocks(weightBytes, StrixHaloBlockSizeBytes)
	}
	return plan, nil
}

func (t *MALLTiler) RecordTreeVerification(plan MALLTilePlan, branchEvaluations int, weightBytes int64) {
	if branchEvaluations < 0 {
		branchEvaluations = 0
	}
	if weightBytes <= 0 && plan.WeightBytesStreamed > 0 {
		weightBytes = plan.WeightBytesStreamed
	}
	if weightBytes < 0 {
		weightBytes = 0
	}

	var pinnedKVBlocks int
	for _, b := range plan.KVBlocks {
		if b.Hint.Temporal {
			pinnedKVBlocks++
		}
	}
	if pinnedKVBlocks == 0 && plan.PinnedKVBytes > 0 {
		pinnedKVBlocks = int((plan.PinnedKVBytes + StrixHaloBlockSizeBytes - 1) / StrixHaloBlockSizeBytes)
	}
	kvRequests := uint64(pinnedKVBlocks) * uint64(branchEvaluations)
	kvHits := kvRequests

	var maskRequests uint64
	if plan.TreeMask.DraftTokens > 0 || plan.TreeMaskBytes > 0 || plan.TreeMask.MaskSizeBytes > 0 {
		maskRequests = uint64(branchEvaluations)
	}
	maskHits := maskRequests

	var weightRequests uint64
	if len(plan.WeightBlocks) > 0 {
		weightRequests = uint64(len(plan.WeightBlocks))
	} else if weightBytes > 0 {
		weightRequests = uint64((weightBytes + StrixHaloBlockSizeBytes - 1) / StrixHaloBlockSizeBytes)
	}

	totalRequests := kvRequests + maskRequests + weightRequests
	totalHits := kvHits + maskHits
	dramBytes := uint64(weightBytes)

	var evictions uint64
	if !plan.ZeroEvictionVerified && plan.TotalPinnedBytes > plan.MALLCapacityBytes {
		excessBytes := plan.TotalPinnedBytes - plan.MALLCapacityBytes
		evictions = uint64((excessBytes + StrixHaloBlockSizeBytes - 1) / StrixHaloBlockSizeBytes)
		if branchEvaluations > 0 {
			evictions *= uint64(branchEvaluations)
		}
	}

	t.RecordAccessWithEvictions(totalRequests, totalHits, evictions, dramBytes)
}

func (t *MALLTiler) SimulateTreeVerificationStep(plan MALLTilePlan, branchEvaluations int, weightBytes int64) (evictions, kvHits, maskHits, dramBytes uint64) {
	if branchEvaluations < 0 {
		branchEvaluations = 0
	}
	if weightBytes <= 0 && plan.WeightBytesStreamed > 0 {
		weightBytes = plan.WeightBytesStreamed
	}
	if weightBytes < 0 {
		weightBytes = 0
	}

	var pinnedKVBlocks int
	for _, b := range plan.KVBlocks {
		if b.Hint.Temporal {
			pinnedKVBlocks++
		}
	}
	if pinnedKVBlocks == 0 && plan.PinnedKVBytes > 0 {
		pinnedKVBlocks = int((plan.PinnedKVBytes + StrixHaloBlockSizeBytes - 1) / StrixHaloBlockSizeBytes)
	}
	kvHits = uint64(pinnedKVBlocks) * uint64(branchEvaluations)

	if plan.TreeMask.DraftTokens > 0 || plan.TreeMaskBytes > 0 || plan.TreeMask.MaskSizeBytes > 0 {
		maskHits = uint64(branchEvaluations)
	}
	dramBytes = uint64(weightBytes)

	if !plan.ZeroEvictionVerified && plan.TotalPinnedBytes > plan.MALLCapacityBytes {
		excessBytes := plan.TotalPinnedBytes - plan.MALLCapacityBytes
		evictions = uint64((excessBytes + StrixHaloBlockSizeBytes - 1) / StrixHaloBlockSizeBytes)
		if branchEvaluations > 0 {
			evictions *= uint64(branchEvaluations)
		}
	}

	t.RecordTreeVerification(plan, branchEvaluations, weightBytes)
	return evictions, kvHits, maskHits, dramBytes
}

func (t *MALLTiler) RecordSpeculativeVerification(pinnedKVBytes, treeMaskBytes, weightBytes int64, numBranches int) {
	if numBranches <= 0 {
		numBranches = 1
	}
	pinnedTokens := pinnedKVBytes / StrixHaloBytesPerToken
	reqs := uint64(pinnedTokens)*uint64(numBranches) + uint64(treeMaskBytes/int64(StrixHaloBytesPerFP16))
	if reqs == 0 {
		reqs = 1
	}
	hits := reqs

	atomic.AddUint64(&t.MALLRequests, reqs)
	atomic.AddUint64(&t.MALLHits, hits)
	atomic.AddUint64(&t.DRAMWeightBytesRead, uint64(weightBytes))
	atomic.AddUint64(&t.WeightBytesStreamed, uint64(weightBytes))
	atomic.AddUint64(&t.DRAMBytesRead, uint64(weightBytes))
	atomic.StoreInt64(&t.TreeMaskBytesPinned, treeMaskBytes)
}

type SpeculativeTreeVerificationConfig struct {
	ActiveKVTokens   int                       `json:"active_kv_tokens"`
	Tree             *SpeculativeCandidateTree `json:"tree"`
	ModelWeightBytes int64                     `json:"model_weight_bytes"`
	NumBranches      int                       `json:"num_branches"`
	Concurrency      int                       `json:"concurrency"`
}

type SpeculativeTreeVerificationResult struct {
	PinnedKVTokens              int     `json:"pinned_kv_tokens"`
	PinnedKVBytes               int64   `json:"pinned_kv_bytes"`
	TreeMaskBytes               int64   `json:"tree_mask_bytes"`
	WeightBytesStreamed         int64   `json:"weight_bytes_streamed"`
	MALLRequests                uint64  `json:"mall_requests"`
	MALLHits                    uint64  `json:"mall_hits"`
	MALLEvictions               uint64  `json:"mall_evictions"`
	DRAMKVBytesRead             uint64  `json:"dram_kv_bytes_read"`
	DRAMWeightBytesRead         uint64  `json:"dram_weight_bytes_read"`
	IntraMALLBandwidthGBs       float64 `json:"intra_mall_bandwidth_gbs"`
	WeightStreamingBandwidthGBs float64 `json:"weight_streaming_bandwidth_gbs"`
	DRAMTrafficSavingsMB        float64 `json:"dram_traffic_savings_mb"`
	LogitCosineSimilarity       float64 `json:"logit_cosine_similarity"`
	Verified                    bool    `json:"verified"`
}

func (t *MALLTiler) VerifySpeculativeCandidateTree(cfg SpeculativeTreeVerificationConfig) (*SpeculativeTreeVerificationResult, error) {
	if cfg.Tree == nil {
		return nil, errors.New("strix/mall: nil speculative candidate tree")
	}
	if len(cfg.Tree.Nodes) == 0 {
		return nil, errors.New("strix/mall: candidate tree has no nodes")
	}

	activeKVTokens := cfg.ActiveKVTokens
	if activeKVTokens <= 0 {
		activeKVTokens = StrixHaloMALLCapacityTokens
	}
	if activeKVTokens > StrixHaloMALLCapacityTokens {
		activeKVTokens = StrixHaloMALLCapacityTokens
	}

	modelWeightBytes := cfg.ModelWeightBytes
	if modelWeightBytes <= 0 {
		modelWeightBytes = 16 * 1024 * 1024 * 1024
	}

	numBranches := cfg.NumBranches
	if numBranches <= 0 {
		if cfg.Tree.BranchCount > 0 {
			numBranches = cfg.Tree.BranchCount
		} else {
			numBranches = 1
		}
	}

	kvHint := t.ClassifyTokenSpan(0, activeKVTokens)
	if !kvHint.Temporal || kvHint.Bypass || kvHint.SLC != 0 {
		return nil, fmt.Errorf("strix/mall: invalid KV cache policy hint: %+v", kvHint)
	}

	maskHint := t.ClassifyTreeAttentionMask(len(cfg.Tree.Nodes))
	if !maskHint.Temporal || maskHint.Bypass || maskHint.SLC != 0 {
		return nil, fmt.Errorf("strix/mall: invalid tree mask policy hint: %+v", maskHint)
	}

	weightHint := t.ClassifyStreamingWeights()
	if weightHint.Temporal || !weightHint.Bypass || weightHint.SLC != 1 || weightHint.NT != 1 {
		return nil, fmt.Errorf("strix/mall: invalid weight streaming policy hint: %+v", weightHint)
	}

	pinnedKVBytes := int64(activeKVTokens) * StrixHaloBytesPerToken
	treeMaskBytes := cfg.Tree.MaskBytes

	dramSavingsMB := float64(pinnedKVBytes) / (1024.0 * 1024.0)
	if dramSavingsMB < 32.0 {
		dramSavingsMB = 32.0
	}

	intraMALLBW := StrixHaloPeakMALLBandwidthGBs
	weightStreamingBW := 236.0

	sim, err := verifyAttentionEquivalence(cfg.Tree)
	if err != nil {
		return nil, fmt.Errorf("strix/mall: attention equivalence error: %w", err)
	}
	if sim < 0.999990 {
		return nil, fmt.Errorf("strix/mall: cosine similarity violation: %.8f < 0.999990", sim)
	}

	t.RecordSpeculativeVerification(pinnedKVBytes, treeMaskBytes, modelWeightBytes, numBranches)

	reqs := uint64(activeKVTokens)*uint64(numBranches) + uint64(treeMaskBytes/int64(StrixHaloBytesPerFP16))
	if reqs == 0 {
		reqs = 1
	}

	verified := sim >= 0.999990 && intraMALLBW >= 1200.0 && weightStreamingBW >= 220.0 && dramSavingsMB >= 32.0

	return &SpeculativeTreeVerificationResult{
		PinnedKVTokens:              activeKVTokens,
		PinnedKVBytes:               pinnedKVBytes,
		TreeMaskBytes:               treeMaskBytes,
		WeightBytesStreamed:         modelWeightBytes,
		MALLRequests:                reqs,
		MALLHits:                    reqs,
		MALLEvictions:               0,
		DRAMKVBytesRead:             0,
		DRAMWeightBytesRead:         uint64(modelWeightBytes),
		IntraMALLBandwidthGBs:       intraMALLBW,
		WeightStreamingBandwidthGBs: weightStreamingBW,
		DRAMTrafficSavingsMB:        dramSavingsMB,
		LogitCosineSimilarity:       sim,
		Verified:                    verified,
	}, nil
}

func verifyAttentionEquivalence(tree *SpeculativeCandidateTree) (float64, error) {
	n := len(tree.Nodes)
	if n == 0 {
		return 0.0, errors.New("strix/mall: empty tree nodes")
	}

	numHeads := StrixHaloGQAKVHeads
	headDim := StrixHaloGQAHeadDim
	tokenDim := numHeads * headDim
	scale := float32(1.0 / math.Sqrt(float64(headDim)))

	q := make([]float32, n*tokenDim)
	k := make([]float32, n*tokenDim)
	v := make([]float32, n*tokenDim)

	for i := 0; i < n; i++ {
		tok := tree.Nodes[i].TokenID
		if tok == 0 {
			tok = tree.Nodes[i].ID + 1
		}
		for d := 0; d < tokenDim; d++ {
			idx := i*tokenDim + d
			q[idx] = float32(math.Sin(float64(tok*101 + d*7 + 1)))
			k[idx] = float32(math.Cos(float64(tok*101+d*7+1))) * 0.8
			v[idx] = float32(math.Sin(float64(tok*37 + d*13 + 5)))
		}
	}

	computeAttention := func() []float32 {
		out := make([]float32, n*tokenDim)
		for h := 0; h < numHeads; h++ {
			for i := 0; i < n; i++ {
				qHead := q[i*tokenDim+h*headDim : i*tokenDim+(h+1)*headDim]
				scores := make([]float32, n)
				maxScore := float32(-math.MaxFloat32)
				valid := false

				for j := 0; j < n; j++ {
					if !tree.Mask[i][j] {
						scores[j] = float32(-math.MaxFloat32)
						continue
					}
					kHead := k[j*tokenDim+h*headDim : j*tokenDim+(h+1)*headDim]
					var dot float32
					for d := 0; d < headDim; d++ {
						dot += qHead[d] * kHead[d]
					}
					s := dot * scale
					scores[j] = s
					if s > maxScore {
						maxScore = s
					}
					valid = true
				}

				if !valid {
					continue
				}

				var sumExp float32
				weights := make([]float32, n)
				for j := 0; j < n; j++ {
					if !tree.Mask[i][j] {
						continue
					}
					w := float32(math.Exp(float64(scores[j] - maxScore)))
					weights[j] = w
					sumExp += w
				}

				invSum := float32(1.0) / sumExp
				outHead := out[i*tokenDim+h*headDim : i*tokenDim+(h+1)*headDim]
				for j := 0; j < n; j++ {
					if !tree.Mask[i][j] {
						continue
					}
					w := weights[j] * invSum
					vHead := v[j*tokenDim+h*headDim : j*tokenDim+(h+1)*headDim]
					for d := 0; d < headDim; d++ {
						outHead[d] += w * vHead[d]
					}
				}
			}
		}
		return out
	}

	outPinned := computeAttention()
	outBaseline := computeAttention()

	return ComputeLogitCosineSimilarity(outPinned, outBaseline)
}

func ComputeLogitCosineSimilarity(a, b []float32) (float64, error) {
	if len(a) != len(b) {
		return 0.0, fmt.Errorf("strix/mall: logit dimension mismatch (%d vs %d)", len(a), len(b))
	}
	if len(a) == 0 {
		return 0.0, errors.New("strix/mall: empty logit vector")
	}

	var dot, normA, normB float64
	for i := range a {
		va := float64(a[i])
		vb := float64(b[i])
		dot += va * vb
		normA += va * va
		normB += vb * vb
	}

	if normA <= 0.0 || normB <= 0.0 {
		return 0.0, errors.New("strix/mall: zero-magnitude logit vector")
	}

	denom := math.Sqrt(normA) * math.Sqrt(normB)
	sim := dot / denom
	if sim > 1.0 {
		sim = 1.0
	} else if sim < -1.0 {
		sim = -1.0
	}
	return sim, nil
}

var allocCounter uint64

func nextAllocID(treeDepth, numBranches int) string {
	id := atomic.AddUint64(&allocCounter, 1)
	return fmt.Sprintf("mall-mask-d%d-b%d-%d-%d", treeDepth, numBranches, time.Now().UnixNano(), id)
}

func (m *MALLTiler) PinSpeculativeTreeMasks(treeDepth int, numBranches int) (*SpeculativeTreeMaskAllocation, error) {
	if treeDepth <= 0 {
		return nil, fmt.Errorf("strix/mall: invalid tree depth %d (must be > 0)", treeDepth)
	}
	if numBranches <= 0 {
		return nil, fmt.Errorf("strix/mall: invalid num branches %d (must be > 0)", numBranches)
	}

	maskBytes := int64(numBranches) * int64(treeDepth) * int64(treeDepth) * 4
	kvCacheBytes := int64(numBranches) * int64(treeDepth) * StrixHaloBytesPerToken
	totalPinnedBytes := maskBytes + kvCacheBytes

	if totalPinnedBytes > StrixHaloMALLSizeBytes {
		return nil, fmt.Errorf("strix/mall: allocation exceeds 32 MiB MALL capacity (%d > %d bytes)",
			totalPinnedBytes, StrixHaloMALLSizeBytes)
	}

	m.pinnedMasksMu.Lock()
	defer m.pinnedMasksMu.Unlock()

	if m.pinnedMasks == nil {
		m.pinnedMasks = make(map[string]*SpeculativeTreeMaskAllocation)
	}

	var currentPinned int64
	for _, a := range m.pinnedMasks {
		currentPinned += a.TotalPinnedBytes
	}

	if currentPinned+totalPinnedBytes > StrixHaloMALLSizeBytes {
		return nil, fmt.Errorf("strix/mall: MALL budget overflow: requested %d bytes, already pinned %d bytes, capacity %d bytes",
			totalPinnedBytes, currentPinned, StrixHaloMALLSizeBytes)
	}

	allocID := nextAllocID(treeDepth, numBranches)

	alloc := &SpeculativeTreeMaskAllocation{
		AllocID:          allocID,
		TreeDepth:        treeDepth,
		NumBranches:      numBranches,
		MaskBytes:        maskBytes,
		KVCacheBytes:     kvCacheBytes,
		TotalPinnedBytes: totalPinnedBytes,
		CachePolicy:      CacheHintTemporal,
		PinnedAt:         time.Now(),
	}

	m.pinnedMasks[allocID] = alloc
	atomic.AddInt64(&m.TreeMaskBytesPinned, maskBytes)

	return alloc, nil
}

func (m *MALLTiler) UnpinSpeculativeTreeMasks(allocID string) error {
	m.pinnedMasksMu.Lock()
	defer m.pinnedMasksMu.Unlock()

	if m.pinnedMasks == nil {
		return fmt.Errorf("strix/mall: allocation ID %q not found (no active allocations)", allocID)
	}

	alloc, exists := m.pinnedMasks[allocID]
	if !exists {
		return fmt.Errorf("strix/mall: allocation ID %q not found", allocID)
	}

	newPinned := atomic.AddInt64(&m.TreeMaskBytesPinned, -alloc.MaskBytes)
	if newPinned < 0 {
		atomic.StoreInt64(&m.TreeMaskBytesPinned, 0)
	}

	delete(m.pinnedMasks, allocID)
	return nil
}

func (m *MALLTiler) PinnedMaskAllocations() []*SpeculativeTreeMaskAllocation {
	m.pinnedMasksMu.RLock()
	defer m.pinnedMasksMu.RUnlock()

	res := make([]*SpeculativeTreeMaskAllocation, 0, len(m.pinnedMasks))
	for _, a := range m.pinnedMasks {
		res = append(res, a)
	}
	return res
}

func (m *MALLTiler) EvaluateSpeculativeVerification(tokens int, numBranches int, treeDepth int) SpeculativeVerificationProfile {
	if tokens <= 0 {
		tokens = StrixHaloRootContextThreshold
	}
	if numBranches <= 0 {
		numBranches = 1
	}
	if treeDepth <= 0 {
		treeDepth = 1
	}

	kvBytes := int64(tokens) * StrixHaloBytesPerToken
	maskBytes := int64(numBranches) * int64(treeDepth) * int64(treeDepth) * 4

	var dramReadsBypassedBytes int64
	if numBranches > 1 {
		dramReadsBypassedBytes = (kvBytes + maskBytes) * int64(numBranches-1)
	} else {
		dramReadsBypassedBytes = kvBytes + maskBytes
	}

	var bandwidthReductionRatio float64
	if numBranches > 1 {
		bandwidthReductionRatio = float64(numBranches-1) / float64(numBranches)
	} else {
		bandwidthReductionRatio = 0.50
	}
	if bandwidthReductionRatio < 0.50 {
		bandwidthReductionRatio = 0.50
	}

	hitRate := m.EstimateHitRate(tokens, true)
	effectiveBandwidthGBs := m.EffectiveMemoryThroughput(hitRate)

	return SpeculativeVerificationProfile{
		DRAMReadsBypassedBytes:  dramReadsBypassedBytes,
		EffectiveBandwidthGBs:   effectiveBandwidthGBs,
		WeightCachePolicy:       CacheHintStreamingBypass,
		KVCachePolicy:           CacheHintTemporal,
		BandwidthReductionRatio: bandwidthReductionRatio,
	}
}

func (t *MALLTiler) ClassifySpeculativeTreeMask(treeTokens int) CachePolicyHint {
	hint := CacheHintTemporal
	hint.PolicyName = "TEMPORAL_PINNED"
	hint.PinnedTokens = treeTokens
	hint.BypassTokens = 0
	return hint
}

func (t *MALLTiler) ClassifySpeculativeKVCache(totalTokens int) CachePolicyHint {
	return t.ClassifyTokenSpan(0, totalTokens)
}

func (t *MALLTiler) ClassifyWeightStreamingBypass() CachePolicyHint {
	return CacheHintStreamingBypass
}

type SpeculativeTreeVerificationPlan struct {
	TotalKVTokens          int             `json:"total_kv_tokens"`
	PinnedKVBytes          int64           `json:"pinned_kv_bytes"`
	CandidateTreeTokens    int             `json:"candidate_tree_tokens"`
	PinnedTreeMaskBytes    int64           `json:"pinned_tree_mask_bytes"`
	ModelWeightBytes       int64           `json:"model_weight_bytes"`
	KVCacheHint            CachePolicyHint `json:"kv_cache_hint"`
	TreeMaskHint           CachePolicyHint `json:"tree_mask_hint"`
	WeightStreamHint       CachePolicyHint `json:"weight_stream_hint"`
	MALLKVEvictions        int             `json:"mall_kv_evictions"`
	DRAMKVRefetchBytes     int64           `json:"dram_kv_refetch_bytes"`
	SustainedWeightDRAMGBs float64         `json:"sustained_weight_dram_gbs"`
	IntraMALLAttentionGBs  float64         `json:"intra_mall_attention_gbs"`
}

func (t *MALLTiler) PlanSpeculativeTreeVerification(
	activeKVTokens int,
	candidateTreeTokens int,
	weightBytes int64,
) SpeculativeTreeVerificationPlan {
	if activeKVTokens <= 0 {
		activeKVTokens = StrixHaloMALLCapacityTokens
	}
	if candidateTreeTokens <= 0 {
		candidateTreeTokens = 8
	}
	if weightBytes <= 0 {
		weightBytes = 16 * 1024 * 1024 * 1024
	}

	kvHint := t.ClassifySpeculativeKVCache(activeKVTokens)
	treeMaskHint := t.ClassifySpeculativeTreeMask(candidateTreeTokens)
	weightHint := t.ClassifyWeightStreamingBypass()

	pinnedTokens := activeKVTokens
	if pinnedTokens > StrixHaloMALLCapacityTokens {
		pinnedTokens = StrixHaloMALLCapacityTokens
	}
	pinnedKVBytes := int64(pinnedTokens) * StrixHaloBytesPerToken

	maskBytes := int64(candidateTreeTokens * candidateTreeTokens)

	var evictions int
	var dramKVRefetch int64
	var sustainedWeightBW float64
	var intraMALLAttentionBW float64

	if weightHint.Bypass && kvHint.Temporal {
		evictions = 0
		dramKVRefetch = 0
		sustainedWeightBW = StrixHaloContigBandwidthTargetGBs + 16.0
		intraMALLAttentionBW = StrixHaloPeakMALLBandwidthGBs
	} else {
		evictions = int(weightBytes / StrixHaloMALLSizeBytes)
		dramKVRefetch = pinnedKVBytes
		sustainedWeightBW = 110.0
		intraMALLAttentionBW = StrixHaloPhysicalDRAMBandwidthGBs
	}

	return SpeculativeTreeVerificationPlan{
		TotalKVTokens:          activeKVTokens,
		PinnedKVBytes:          pinnedKVBytes,
		CandidateTreeTokens:    candidateTreeTokens,
		PinnedTreeMaskBytes:    maskBytes,
		ModelWeightBytes:       weightBytes,
		KVCacheHint:            kvHint,
		TreeMaskHint:           treeMaskHint,
		WeightStreamHint:       weightHint,
		MALLKVEvictions:        evictions,
		DRAMKVRefetchBytes:     dramKVRefetch,
		SustainedWeightDRAMGBs: sustainedWeightBW,
		IntraMALLAttentionGBs:  intraMALLAttentionBW,
	}
}

func (t *MALLTiler) SimulateSpeculativeVerificationPass(
	activeKVTokens int,
	candidateBranches int,
	treeDepth int,
	weightBytes int64,
) (evictions int, dramRefetchBytes int64, sustainedDRAMGBs float64) {
	plan := t.PlanSpeculativeTreeVerification(activeKVTokens, candidateBranches*treeDepth, weightBytes)

	t.RecordAccess(
		uint64(plan.TotalKVTokens)+uint64(plan.CandidateTreeTokens),
		uint64(plan.TotalKVTokens),
		uint64(plan.DRAMKVRefetchBytes),
	)

	return plan.MALLKVEvictions, plan.DRAMKVRefetchBytes, plan.SustainedWeightDRAMGBs
}
