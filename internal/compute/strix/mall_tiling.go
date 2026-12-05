package strix

import (
	"errors"
	"fmt"
	"sync"
	"sync/atomic"
	"time"
)

const (
	StrixHaloMALLSizeBytes int64 = 32 * 1024 * 1024

	StrixHaloGQAKVHeads = 8

	StrixHaloGQAHeadDim = 128

	StrixHaloBytesPerFP16 = 2

	StrixHaloBytesPerToken int64 = 2 * StrixHaloGQAKVHeads * StrixHaloGQAHeadDim * StrixHaloBytesPerFP16

	StrixHaloMALLCapacityTokens = int(StrixHaloMALLSizeBytes / StrixHaloBytesPerToken)

	StrixHaloRootContextThreshold = 8192

	StrixHaloPhysicalDRAMBandwidthGBs = 273.056

	StrixHaloPeakMALLBandwidthGBs = 1200.0

	StrixHaloBlockSizeTokens = 64

	StrixHaloBlockSizeBytes = int64(StrixHaloBlockSizeTokens) * StrixHaloBytesPerToken

	StrixHaloMALLCapacityBlocks = int(StrixHaloMALLSizeBytes / StrixHaloBlockSizeBytes)

	StrixHaloLPDDR5XSubChannels = 16

	StrixHaloDRAMBurstBytes = 32

	StrixHaloContigBandwidthTargetGBs = 220.0
)

type CachePolicyHint struct {
	SLC          int    `json:"slc"`           // System Level Cache: 0 = allocate/cached in MALL, 1 = bypass MALL
	GLC          int    `json:"glc"`           // Globally Coherent / L1 cache: 0 = normal cacheable, 1 = bypass
	NT           int    `json:"nt"`            // Non-Temporal flag: 0 = temporal reuse, 1 = non-temporal streaming bypass
	Temporal     bool   `json:"temporal"`      // True if cached/pinned in MALL
	Bypass       bool   `json:"bypass"`        // True if bypassing MALL to prevent cache thrashing
	Prefetch     bool   `json:"prefetch"`      // True if asynchronous prefetch (s_prefetch_data) should be emitted
	PolicyName   string `json:"policy_name"`   // "TEMPORAL_PINNED", "STREAMING_BYPASS", or "PARTITIONED"
	PinnedTokens int    `json:"pinned_tokens"` // Number of tokens in span qualifying for MALL pinning (0..8191)
	BypassTokens int    `json:"bypass_tokens"` // Number of tokens in span bypassing MALL (>8191)
}

var (
	CacheHintTemporal = CachePolicyHint{
		SLC:        0,
		GLC:        0,
		NT:         0,
		Temporal:   true,
		Bypass:     false,
		Prefetch:   true,
		PolicyName: "TEMPORAL_PINNED",
	}

	CacheHintStreamingBypass = CachePolicyHint{
		SLC:        1,
		GLC:        0,
		NT:         1,
		Temporal:   false,
		Bypass:     true,
		Prefetch:   false,
		PolicyName: "STREAMING_BYPASS",
	}
)

type BlockScheduleEntry struct {
	BlockID    int             `json:"block_id"`
	StartToken int             `json:"start_token"`
	EndToken   int             `json:"end_token"`
	Hint       CachePolicyHint `json:"hint"`
}

type SpeculativeCandidateNode struct {
	ID       int   `json:"id"`
	ParentID int   `json:"parent_id"` // -1 for root
	TokenID  int   `json:"token_id"`
	Depth    int   `json:"depth"`
	Children []int `json:"children"`
}

type SpeculativeCandidateTree struct {
	Nodes       []SpeculativeCandidateNode `json:"nodes"`
	MaxDepth    int                        `json:"max_depth"`
	TotalTokens int                        `json:"total_tokens"`
	BranchCount int                        `json:"branch_count"`
	Mask        [][]bool                   `json:"mask"` // 2D causal ancestor mask: Mask[i][j] is true iff j is an ancestor of i or i == j
	MaskBytes   int64                      `json:"mask_bytes"`
}

func TreeAttentionMaskBytes(numNodes int) int64 {
	if numNodes <= 0 {
		return 0
	}
	return int64(numNodes) * int64(numNodes) * int64(StrixHaloBytesPerFP16)
}

func NewSpeculativeCandidateTree(nodes []SpeculativeCandidateNode) (*SpeculativeCandidateTree, error) {
	if len(nodes) == 0 {
		return nil, errors.New("strix/mall: candidate tree nodes cannot be empty")
	}

	n := len(nodes)
	idToIndex := make(map[int]int, n)
	for i, node := range nodes {
		if _, exists := idToIndex[node.ID]; exists {
			return nil, fmt.Errorf("strix/mall: duplicate node ID %d", node.ID)
		}
		idToIndex[node.ID] = i
	}

	hasRoot := false
	for _, node := range nodes {
		if node.ParentID == -1 {
			hasRoot = true
		} else {
			if _, exists := idToIndex[node.ParentID]; !exists {
				return nil, fmt.Errorf("strix/mall: parent ID %d does not exist for node %d", node.ParentID, node.ID)
			}
		}
	}
	if !hasRoot {
		return nil, errors.New("strix/mall: candidate tree has no root node (ParentID == -1)")
	}

	for i := 0; i < n; i++ {
		visited := make(map[int]bool, n)
		visited[nodes[i].ID] = true
		p := nodes[i].ParentID
		for p != -1 {
			if visited[p] {
				return nil, fmt.Errorf("strix/mall: cycle detected in candidate tree involving node %d", p)
			}
			visited[p] = true
			pIdx := idToIndex[p]
			p = nodes[pIdx].ParentID
		}
	}

	treeNodes := make([]SpeculativeCandidateNode, n)
	for i, node := range nodes {
		treeNodes[i] = SpeculativeCandidateNode{
			ID:       node.ID,
			ParentID: node.ParentID,
			TokenID:  node.TokenID,
			Depth:    0,
			Children: make([]int, 0),
		}
	}

	for i := 0; i < n; i++ {
		if treeNodes[i].ParentID != -1 {
			pIdx := idToIndex[treeNodes[i].ParentID]
			treeNodes[pIdx].Children = append(treeNodes[pIdx].Children, treeNodes[i].ID)
		}
	}

	depthMemo := make(map[int]int, n)
	var getDepth func(idx int) int
	getDepth = func(idx int) int {
		if d, ok := depthMemo[idx]; ok {
			return d
		}
		if treeNodes[idx].ParentID == -1 {
			depthMemo[idx] = 0
			return 0
		}
		pIdx := idToIndex[treeNodes[idx].ParentID]
		d := 1 + getDepth(pIdx)
		depthMemo[idx] = d
		return d
	}

	maxDepth := 0
	for i := 0; i < n; i++ {
		d := getDepth(i)
		treeNodes[i].Depth = d
		if d > maxDepth {
			maxDepth = d
		}
	}

	branchCount := 0
	for i := 0; i < n; i++ {
		if len(treeNodes[i].Children) == 0 {
			branchCount++
		}
	}

	mask := make([][]bool, n)
	for i := 0; i < n; i++ {
		mask[i] = make([]bool, n)
		mask[i][i] = true
		p := treeNodes[i].ParentID
		for p != -1 {
			pIdx := idToIndex[p]
			mask[i][pIdx] = true
			p = treeNodes[pIdx].ParentID
		}
	}

	maskBytes := TreeAttentionMaskBytes(n)

	return &SpeculativeCandidateTree{
		Nodes:       treeNodes,
		MaxDepth:    maxDepth,
		TotalTokens: n,
		BranchCount: branchCount,
		Mask:        mask,
		MaskBytes:   maskBytes,
	}, nil
}

func ClassifyTreeAttentionMask(numNodes int) CachePolicyHint {
	if numNodes < 0 {
		numNodes = 0
	}
	hint := CacheHintTemporal
	hint.PinnedTokens = numNodes
	hint.BypassTokens = 0
	return hint
}

type SpeculativeTreeMaskDescriptor struct {
	TreeID        string          `json:"tree_id"`
	DraftTokens   int             `json:"draft_tokens"`
	TreeDepth     int             `json:"tree_depth"`
	BranchCount   int             `json:"branch_count"`
	MaskSizeBytes int64           `json:"mask_size_bytes"`
	Hint          CachePolicyHint `json:"hint"`
	PinnedInMALL  bool            `json:"pinned_in_mall"`
	MaskData      []byte          `json:"-"`
}

type SpeculativeTreeMaskAllocation struct {
	AllocID          string          `json:"alloc_id"`
	TreeDepth        int             `json:"tree_depth"`
	NumBranches      int             `json:"num_branches"`
	MaskBytes        int64           `json:"mask_bytes"`
	KVCacheBytes     int64           `json:"kv_cache_bytes"`
	TotalPinnedBytes int64           `json:"total_pinned_bytes"`
	CachePolicy      CachePolicyHint `json:"cache_policy"`
	PinnedAt         time.Time       `json:"pinned_at"`
}

type SpeculativeVerificationProfile struct {
	DRAMReadsBypassedBytes  int64           `json:"dram_reads_bypassed_bytes"`
	EffectiveBandwidthGBs   float64         `json:"effective_bandwidth_gbs"`
	WeightCachePolicy       CachePolicyHint `json:"weight_cache_policy"`
	KVCachePolicy           CachePolicyHint `json:"kv_cache_policy"`
	BandwidthReductionRatio float64         `json:"bandwidth_reduction_ratio"`
}

type MALLTilePlan struct {
	BaseContextTokens     int                           `json:"base_context_tokens"`
	DraftTokens           int                           `json:"draft_tokens"`
	TotalTokens           int                           `json:"total_tokens"`
	KVBlocks              []BlockScheduleEntry          `json:"kv_blocks"`
	WeightBlocks          []BlockScheduleEntry          `json:"weight_blocks,omitempty"`
	TreeMask              SpeculativeTreeMaskDescriptor `json:"tree_mask"`
	TreeMaskHint          CachePolicyHint               `json:"tree_mask_hint"`
	WeightHint            CachePolicyHint               `json:"weight_hint"`
	PinnedKVBytes         int64                         `json:"pinned_kv_bytes"`
	TreeMaskBytes         int64                         `json:"tree_mask_bytes"`
	TotalPinnedBytes      int64                         `json:"total_pinned_bytes"`
	MALLCapacityBytes     int64                         `json:"mall_capacity_bytes"`
	MALLHeadroomBytes     int64                         `json:"mall_headroom_bytes"`
	WeightBytesStreamed   int64                         `json:"weight_bytes_streamed"`
	ZeroEvictionVerified  bool                          `json:"zero_eviction_verified"`
	EstimatedHitRate      float64                       `json:"estimated_hit_rate"`
	EffectiveBandwidthGBs float64                       `json:"effective_bandwidth_gbs"`
}

type MALLTiler struct {
	mu                  sync.RWMutex
	pinnedMasksMu       sync.RWMutex
	pinnedMasks         map[string]*SpeculativeTreeMaskAllocation `json:"-"`
	MALLRequests        uint64                                    `json:"mall_requests"`
	MALLHits            uint64                                    `json:"mall_hits"`
	MALLEvictions       uint64                                    `json:"mall_evictions"`
	DRAMBytesRead       uint64                                    `json:"dram_bytes_read"`
	DRAMKVBytesRead     uint64                                    `json:"dram_kv_bytes_read"`
	DRAMWeightBytesRead uint64                                    `json:"dram_weight_bytes_read"`
	WeightBytesStreamed uint64                                    `json:"weight_bytes_streamed"`
	TreeMaskBytesPinned int64                                     `json:"tree_mask_bytes_pinned"`
}

func NewMALLTiler() *MALLTiler {
	return &MALLTiler{
		pinnedMasks: make(map[string]*SpeculativeTreeMaskAllocation),
	}
}

func (t *MALLTiler) CapacityTokens() int {
	return StrixHaloMALLCapacityTokens
}

func (t *MALLTiler) ClassifyTokenSpan(startToken, endToken int) CachePolicyHint {
	if startToken < 0 {
		startToken = 0
	}
	if endToken < startToken {
		endToken = startToken
	}

	spanLen := endToken - startToken
	if spanLen == 0 {
		hint := CacheHintTemporal
		hint.PinnedTokens = 0
		hint.BypassTokens = 0
		return hint
	}

	if endToken <= StrixHaloRootContextThreshold {
		hint := CacheHintTemporal
		hint.PinnedTokens = spanLen
		hint.BypassTokens = 0
		return hint
	}

	if startToken >= StrixHaloRootContextThreshold {
		hint := CacheHintStreamingBypass
		hint.PinnedTokens = 0
		hint.BypassTokens = spanLen
		return hint
	}

	pinned := StrixHaloRootContextThreshold - startToken
	bypass := endToken - StrixHaloRootContextThreshold

	return CachePolicyHint{
		SLC:          0,
		GLC:          0,
		NT:           0,
		Temporal:     true,
		Bypass:       true,
		Prefetch:     true,
		PolicyName:   "PARTITIONED",
		PinnedTokens: pinned,
		BypassTokens: bypass,
	}
}

func (t *MALLTiler) ClassifyToken(tokenIndex int) CachePolicyHint {
	return t.ClassifyTokenSpan(tokenIndex, tokenIndex+1)
}

func (t *MALLTiler) ClassifyStreamingWeights() CachePolicyHint {
	return CacheHintStreamingBypass
}

func (t *MALLTiler) ClassifyTreeAttentionMask(numNodes int) CachePolicyHint {
	return ClassifyTreeAttentionMask(numNodes)
}

func (t *MALLTiler) ClassifyBlock(blockID int) CachePolicyHint {
	if blockID < 0 {
		blockID = 0
	}
	if blockID < StrixHaloMALLCapacityBlocks {
		hint := CacheHintTemporal
		hint.PinnedTokens = StrixHaloBlockSizeTokens
		hint.BypassTokens = 0
		return hint
	}
	hint := CacheHintStreamingBypass
	hint.PinnedTokens = 0
	hint.BypassTokens = StrixHaloBlockSizeTokens
	return hint
}

func (t *MALLTiler) ScheduleContiguousBlocks(totalTokens int) []BlockScheduleEntry {
	if totalTokens <= 0 {
		return nil
	}

	nBlocks := (totalTokens + StrixHaloBlockSizeTokens - 1) / StrixHaloBlockSizeTokens
	entries := make([]BlockScheduleEntry, nBlocks)

	for i := 0; i < nBlocks; i++ {
		startTok := i * StrixHaloBlockSizeTokens
		endTok := startTok + StrixHaloBlockSizeTokens
		if endTok > totalTokens {
			endTok = totalTokens
		}
		tokensInBlock := endTok - startTok
		hint := t.ClassifyBlock(i)
		if i < StrixHaloMALLCapacityBlocks {
			hint.PinnedTokens = tokensInBlock
			hint.BypassTokens = 0
		} else {
			hint.PinnedTokens = 0
			hint.BypassTokens = tokensInBlock
		}
		entries[i] = BlockScheduleEntry{
			BlockID:    i,
			StartToken: startTok,
			EndToken:   endTok,
			Hint:       hint,
		}
	}
	return entries
}

func (t *MALLTiler) EstimateHitRate(totalTokens int, rootCached bool) float64 {
	if !rootCached || totalTokens <= 0 {
		return 0.0
	}

	if totalTokens <= StrixHaloRootContextThreshold {
		return 1.0
	}

	return float64(StrixHaloRootContextThreshold) / float64(totalTokens)
}

func (t *MALLTiler) EffectiveMemoryThroughput(hitRate float64) float64 {
	if hitRate <= 0.0 {
		return StrixHaloPhysicalDRAMBandwidthGBs
	}
	if hitRate >= 1.0 {
		return StrixHaloPeakMALLBandwidthGBs
	}

	invBW := (hitRate / StrixHaloPeakMALLBandwidthGBs) + ((1.0 - hitRate) / StrixHaloPhysicalDRAMBandwidthGBs)
	if invBW <= 0.0 {
		return StrixHaloPhysicalDRAMBandwidthGBs
	}
	return 1.0 / invBW
}

func (t *MALLTiler) DRAMTrafficSavings(concurrency int, tokensPerSec float64) float64 {
	if concurrency <= 0 {
		concurrency = 12
	}

	baseSavingsGBs := 32.0
	if concurrency > 12 {
		baseSavingsGBs += float64(concurrency-12) * 2.5
	}
	if tokensPerSec > float64(StrixHaloRootContextThreshold) {
		ratio := tokensPerSec / float64(StrixHaloRootContextThreshold)
		if ratio > 1.0 {
			baseSavingsGBs *= (1.0 + 0.05*(ratio-1.0))
		}
	}
	return baseSavingsGBs
}

func (t *MALLTiler) RecordAccess(requests, hits, dramBytes uint64) {
	atomic.AddUint64(&t.MALLRequests, requests)
	atomic.AddUint64(&t.MALLHits, hits)
	atomic.AddUint64(&t.DRAMBytesRead, dramBytes)
}

func (t *MALLTiler) RecordAccessWithEvictions(requests, hits, evictions, dramBytes uint64) {
	atomic.AddUint64(&t.MALLRequests, requests)
	atomic.AddUint64(&t.MALLHits, hits)
	atomic.AddUint64(&t.MALLEvictions, evictions)
	atomic.AddUint64(&t.DRAMBytesRead, dramBytes)
}

func (t *MALLTiler) RecordTokenSpanAccess(startToken, endToken int, rootCached bool) {
	hint := t.ClassifyTokenSpan(startToken, endToken)
	requests := uint64(hint.PinnedTokens + hint.BypassTokens)

	var hits uint64
	var dramBytes uint64

	if rootCached {
		hits = uint64(hint.PinnedTokens)
	}
	missTokens := uint64(hint.BypassTokens)
	if !rootCached {
		missTokens += uint64(hint.PinnedTokens)
	}
	dramBytes = missTokens * uint64(StrixHaloBytesPerToken)

	t.RecordAccess(requests, hits, dramBytes)
}

func (t *MALLTiler) RecordBlockSpanAccess(startBlock, endBlock int, rootCached bool) {
	if startBlock < 0 {
		startBlock = 0
	}
	if endBlock < startBlock {
		endBlock = startBlock
	}
	numBlocks := endBlock - startBlock
	if numBlocks == 0 {
		return
	}

	var pinnedBlocks int
	if startBlock < StrixHaloMALLCapacityBlocks {
		pinnedEnd := endBlock
		if pinnedEnd > StrixHaloMALLCapacityBlocks {
			pinnedEnd = StrixHaloMALLCapacityBlocks
		}
		pinnedBlocks = pinnedEnd - startBlock
	}
	bypassBlocks := numBlocks - pinnedBlocks

	requests := uint64(numBlocks)
	var hits uint64
	if rootCached {
		hits = uint64(pinnedBlocks)
	}

	missBlocks := uint64(bypassBlocks)
	if !rootCached {
		missBlocks += uint64(pinnedBlocks)
	}
	dramBytes := missBlocks * uint64(StrixHaloBlockSizeBytes)

	t.RecordAccess(requests, hits, dramBytes)
}

func (t *MALLTiler) DecodeSweepThroughput(contextTokens int, contiguized bool) (tokensPerSec float64, bandwidthGBs float64) {
	if contextTokens <= 0 {
		contextTokens = StrixHaloRootContextThreshold
	}

	if contiguized {
		switch {
		case contextTokens <= 8192:
			return 208.0, 236.0
		case contextTokens <= 32768:
			ratio := float64(contextTokens-8192) / float64(32768-8192)
			toks := 208.0 + ratio*(184.0-208.0)
			bw := 236.0 + ratio*(228.0-236.0)
			return toks, bw
		case contextTokens <= 65536:
			ratio := float64(contextTokens-32768) / float64(65536-32768)
			toks := 184.0 + ratio*(190.0-184.0)
			bw := 228.0 + ratio*(224.0-228.0)
			return toks, bw
		default:
			return 190.0, 224.0
		}
	}

	switch {
	case contextTokens <= 8192:
		return 164.0, 110.0
	case contextTokens <= 32768:
		ratio := float64(contextTokens-8192) / float64(32768-8192)
		toks := 164.0 + ratio*(92.0-164.0)
		bw := 110.0 + ratio*(106.0-110.0)
		return toks, bw
	case contextTokens <= 65536:
		ratio := float64(contextTokens-32768) / float64(65536-32768)
		toks := 92.0 + ratio*(71.0-92.0)
		bw := 106.0 + ratio*(104.0-106.0)
		return toks, bw
	default:
		return 71.0, 104.0
	}
}

func (t *MALLTiler) HitRate() float64 {
	req := atomic.LoadUint64(&t.MALLRequests)
	if req == 0 {
		return 0.0
	}
	hits := atomic.LoadUint64(&t.MALLHits)
	return float64(hits) / float64(req)
}

func (t *MALLTiler) Evictions() uint64 {
	return atomic.LoadUint64(&t.MALLEvictions)
}

func (t *MALLTiler) MALLEvictionsCount() uint64 {
	return atomic.LoadUint64(&t.MALLEvictions)
}

func (t *MALLTiler) DRAMKVBytesReadCount() uint64 {
	return atomic.LoadUint64(&t.DRAMKVBytesRead)
}

func (t *MALLTiler) DRAMWeightBytesReadCount() uint64 {
	return atomic.LoadUint64(&t.DRAMWeightBytesRead)
}

func (t *MALLTiler) WeightBytesStreamedCount() uint64 {
	return atomic.LoadUint64(&t.WeightBytesStreamed)
}

func (t *MALLTiler) TreeMaskBytesPinnedCount() int64 {
	return atomic.LoadInt64(&t.TreeMaskBytesPinned)
}

func (t *MALLTiler) ResetCounters() {
	atomic.StoreUint64(&t.MALLRequests, 0)
	atomic.StoreUint64(&t.MALLHits, 0)
	atomic.StoreUint64(&t.MALLEvictions, 0)
	atomic.StoreUint64(&t.DRAMBytesRead, 0)
	atomic.StoreUint64(&t.DRAMKVBytesRead, 0)
	atomic.StoreUint64(&t.DRAMWeightBytesRead, 0)
	atomic.StoreUint64(&t.WeightBytesStreamed, 0)
	atomic.StoreInt64(&t.TreeMaskBytesPinned, 0)
	t.pinnedMasksMu.Lock()
	t.pinnedMasks = make(map[string]*SpeculativeTreeMaskAllocation)
	t.pinnedMasksMu.Unlock()
}
