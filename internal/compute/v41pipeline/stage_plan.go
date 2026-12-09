package v41pipeline

import (
	"crypto/sha256"
	"encoding/binary"
	"errors"
	"fmt"
	"sort"
)

const (
	DefaultV41NumLayers   = 40
	DefaultV41HiddenDim   = 5120
	DefaultV41MHCStreams  = 4
	DefaultV41PPStages    = 3
	GiB                   = int64(1) << 30
	MiB                   = int64(1) << 20
	DefaultAegisVRAMBytes = 16 * GiB
	DefaultAegisRAMBytes  = 30 * GiB
)

var (
	ErrInvalidStageConfig = errors.New("v41pipeline: invalid stage partition config")
	ErrMissingEngramShard = errors.New("v41pipeline: missing required engram shard")
	ErrStageMemoryUnfit   = errors.New("v41pipeline: stage mandatory residency exceeds node budget")
	ErrUnsupportedDType   = errors.New("v41pipeline: unsupported activation wire dtype")
)

type NodeBudget struct {
	Name      string
	VRAMBytes int64
	RAMBytes  int64
}

type StagePartitionConfig struct {
	ModelSHA256               [32]byte
	QuantID                   string
	WireDType                 WireDType
	NumLayers                 int
	HiddenDim                 int
	MHCStreams                int
	EngramLayers              []int
	EngramShardBytes          map[int]int64
	RequireEngramShards       bool
	Nodes                     []NodeBudget
	EmbedVRAMBytes            int64
	HeadVRAMBytes             int64
	NonRoutedLayerVRAMBytes   int64
	KVReservePerLayerVRAM     int64
	WorkspaceVRAMBytesPerNode int64
	RoutedExpertBytesPerLayer int64
}

type StageSlice struct {
	StageIndex             int
	NodeName               string
	StartLayer             int
	EndLayer               int
	HasEmbed               bool
	HasHead                bool
	EngramLayers           []int
	VRAMBudgetBytes        int64
	RAMBudgetBytes         int64
	MandatoryVRAMBytes     int64
	MandatoryRAMBytes      int64
	L1ExpertCacheBytes     int64
	L2ExpertCacheBytes     int64
	RoutedExpertTotalBytes int64
	StreamedExpertBytes    int64
	ExpertFitRatio         float64
}

type PipelineStagePlan struct {
	ModelSHA256             [32]byte
	QuantID                 string
	WireDType               WireDType
	NumLayers               int
	HiddenDim               int
	MHCStreams              int
	Stages                  []StageSlice
	TotalVRAMBytes          int64
	TotalRAMBytes           int64
	TotalRoutedExpertBytes  int64
	AggregateL1ExpertBytes  int64
	AggregateL2ExpertBytes  int64
	AggregateExpertFitRatio float64
	EngramDigest            [32]byte
	PlanDigest              [32]byte
}

func DefaultAegisPP3Config(modelSHA [32]byte, quantID string) StagePartitionConfig {
	if quantID == "" {
		quantID = "IQ2_XXS"
	}
	return StagePartitionConfig{
		ModelSHA256:  modelSHA,
		QuantID:      quantID,
		WireDType:    DTypeBF16,
		NumLayers:    DefaultV41NumLayers,
		HiddenDim:    DefaultV41HiddenDim,
		MHCStreams:   DefaultV41MHCStreams,
		EngramLayers: []int{1, 15},
		EngramShardBytes: map[int]int64{
			1:  10 * GiB,
			15: 10 * GiB,
		},
		RequireEngramShards: true,
		Nodes: []NodeBudget{
			{Name: "aegis", VRAMBytes: DefaultAegisVRAMBytes, RAMBytes: DefaultAegisRAMBytes},
			{Name: "aegis2", VRAMBytes: DefaultAegisVRAMBytes, RAMBytes: DefaultAegisRAMBytes},
			{Name: "aegis3", VRAMBytes: DefaultAegisVRAMBytes, RAMBytes: DefaultAegisRAMBytes},
		},
		EmbedVRAMBytes:            1200 * MiB,
		HeadVRAMBytes:             1200 * MiB,
		NonRoutedLayerVRAMBytes:   150 * MiB,
		KVReservePerLayerVRAM:     50 * MiB,
		WorkspaceVRAMBytesPerNode: 1536 * MiB,
		RoutedExpertBytesPerLayer: 3584 * MiB,
	}
}

func PlanV41PipelineStages(cfg StagePartitionConfig) (PipelineStagePlan, error) {
	if err := validateStageConfig(cfg); err != nil {
		return PipelineStagePlan{}, err
	}
	numStages := len(cfg.Nodes)
	engramSorted := append([]int(nil), cfg.EngramLayers...)
	sort.Ints(engramSorted)
	engramSet := make(map[int]int64, len(engramSorted))
	for _, layer := range engramSorted {
		engramSet[layer] = cfg.EngramShardBytes[layer]
	}

	cuts, err := chooseBalancedCuts(cfg, engramSet)
	if err != nil {
		return PipelineStagePlan{}, err
	}

	plan := PipelineStagePlan{
		ModelSHA256:  cfg.ModelSHA256,
		QuantID:      cfg.QuantID,
		WireDType:    cfg.WireDType,
		NumLayers:    cfg.NumLayers,
		HiddenDim:    cfg.HiddenDim,
		MHCStreams:   cfg.MHCStreams,
		Stages:       make([]StageSlice, numStages),
		EngramDigest: computeEngramDigest(engramSorted, engramSet),
	}

	for s := 0; s < numStages; s++ {
		sl, err := evaluateStageSlice(cfg, engramSet, s, cuts[s], cuts[s+1])
		if err != nil {
			return PipelineStagePlan{}, err
		}
		plan.Stages[s] = sl
		plan.TotalVRAMBytes += sl.VRAMBudgetBytes
		plan.TotalRAMBytes += sl.RAMBudgetBytes
		plan.TotalRoutedExpertBytes += sl.RoutedExpertTotalBytes
		plan.AggregateL1ExpertBytes += sl.L1ExpertCacheBytes
		plan.AggregateL2ExpertBytes += sl.L2ExpertCacheBytes
	}
	if plan.TotalRoutedExpertBytes > 0 {
		plan.AggregateExpertFitRatio = float64(plan.AggregateL1ExpertBytes+plan.AggregateL2ExpertBytes) / float64(plan.TotalRoutedExpertBytes)
	} else {
		plan.AggregateExpertFitRatio = 1.0
	}
	plan.PlanDigest = computePlanDigest(plan)
	return plan, nil
}

func validateStageConfig(cfg StagePartitionConfig) error {
	if !cfg.WireDType.Valid() {
		return fmt.Errorf("%w: %d", ErrUnsupportedDType, cfg.WireDType)
	}
	if cfg.NumLayers < 1 {
		return fmt.Errorf("%w: num_layers=%d", ErrInvalidStageConfig, cfg.NumLayers)
	}
	if cfg.HiddenDim < 1 || cfg.MHCStreams < 1 {
		return fmt.Errorf("%w: hidden_dim=%d mhc_streams=%d", ErrInvalidStageConfig, cfg.HiddenDim, cfg.MHCStreams)
	}
	if len(cfg.Nodes) < 1 || len(cfg.Nodes) > cfg.NumLayers {
		return fmt.Errorf("%w: stages=%d num_layers=%d", ErrInvalidStageConfig, len(cfg.Nodes), cfg.NumLayers)
	}
	for i, n := range cfg.Nodes {
		if n.VRAMBytes <= 0 || n.RAMBytes < 0 {
			return fmt.Errorf("%w: node %d invalid memory vram=%d ram=%d", ErrInvalidStageConfig, i, n.VRAMBytes, n.RAMBytes)
		}
	}
	if cfg.EmbedVRAMBytes < 0 || cfg.HeadVRAMBytes < 0 || cfg.NonRoutedLayerVRAMBytes < 0 ||
		cfg.KVReservePerLayerVRAM < 0 || cfg.WorkspaceVRAMBytesPerNode < 0 || cfg.RoutedExpertBytesPerLayer < 0 {
		return fmt.Errorf("%w: negative byte parameter", ErrInvalidStageConfig)
	}
	seenEngram := make(map[int]struct{}, len(cfg.EngramLayers))
	for _, layer := range cfg.EngramLayers {
		if layer < 0 || layer >= cfg.NumLayers {
			return fmt.Errorf("%w: engram layer %d out of [0,%d)", ErrInvalidStageConfig, layer, cfg.NumLayers)
		}
		if _, dup := seenEngram[layer]; dup {
			return fmt.Errorf("%w: duplicate engram layer %d", ErrInvalidStageConfig, layer)
		}
		seenEngram[layer] = struct{}{}
		sz, ok := cfg.EngramShardBytes[layer]
		if cfg.RequireEngramShards && (!ok || sz <= 0) {
			return fmt.Errorf("%w: layer %d shard bytes=%d", ErrMissingEngramShard, layer, sz)
		}
		if sz < 0 {
			return fmt.Errorf("%w: layer %d negative shard bytes=%d", ErrMissingEngramShard, layer, sz)
		}
	}
	return nil
}

func evaluateStageSlice(cfg StagePartitionConfig, engramSet map[int]int64, stageIdx, startLayer, endLayer int) (StageSlice, error) {
	node := cfg.Nodes[stageIdx]
	numStages := len(cfg.Nodes)
	nLayers := endLayer - startLayer
	if nLayers < 1 {
		return StageSlice{}, fmt.Errorf("%w: stage %d empty range [%d,%d)", ErrInvalidStageConfig, stageIdx, startLayer, endLayer)
	}
	hasEmbed := stageIdx == 0
	hasHead := stageIdx == numStages-1

	mandatoryVRAM := cfg.WorkspaceVRAMBytesPerNode + int64(nLayers)*(cfg.NonRoutedLayerVRAMBytes+cfg.KVReservePerLayerVRAM)
	if hasEmbed {
		mandatoryVRAM += cfg.EmbedVRAMBytes
	}
	if hasHead {
		mandatoryVRAM += cfg.HeadVRAMBytes
	}

	var mandatoryRAM int64
	var stageEngrams []int
	for l := startLayer; l < endLayer; l++ {
		if sz, ok := engramSet[l]; ok {
			stageEngrams = append(stageEngrams, l)
			mandatoryRAM += sz
		}
	}

	if mandatoryVRAM > node.VRAMBytes {
		return StageSlice{}, fmt.Errorf("%w: stage %d mandatory vram %d > budget %d", ErrStageMemoryUnfit, stageIdx, mandatoryVRAM, node.VRAMBytes)
	}
	if mandatoryRAM > node.RAMBytes {
		return StageSlice{}, fmt.Errorf("%w: stage %d mandatory ram %d > budget %d", ErrStageMemoryUnfit, stageIdx, mandatoryRAM, node.RAMBytes)
	}

	routedTotal := int64(nLayers) * cfg.RoutedExpertBytesPerLayer
	freeVRAM := node.VRAMBytes - mandatoryVRAM
	freeRAM := node.RAMBytes - mandatoryRAM

	l1 := routedTotal
	if l1 > freeVRAM {
		l1 = freeVRAM
	}
	rem := routedTotal - l1
	l2 := rem
	if l2 > freeRAM {
		l2 = freeRAM
	}
	streamed := rem - l2

	fitRatio := 1.0
	if routedTotal > 0 {
		fitRatio = float64(l1+l2) / float64(routedTotal)
	}

	return StageSlice{
		StageIndex:             stageIdx,
		NodeName:               node.Name,
		StartLayer:             startLayer,
		EndLayer:               endLayer,
		HasEmbed:               hasEmbed,
		HasHead:                hasHead,
		EngramLayers:           stageEngrams,
		VRAMBudgetBytes:        node.VRAMBytes,
		RAMBudgetBytes:         node.RAMBytes,
		MandatoryVRAMBytes:     mandatoryVRAM,
		MandatoryRAMBytes:      mandatoryRAM,
		L1ExpertCacheBytes:     l1,
		L2ExpertCacheBytes:     l2,
		RoutedExpertTotalBytes: routedTotal,
		StreamedExpertBytes:    streamed,
		ExpertFitRatio:         fitRatio,
	}, nil
}

type stageDPState struct {
	valid        bool
	minFit       float64
	totalCached  int64
	maxLayerDiff int
	prevEnd      int
}

func chooseBalancedCuts(cfg StagePartitionConfig, engramSet map[int]int64) ([]int, error) {
	S := len(cfg.Nodes)
	L := cfg.NumLayers
	if S == 1 {
		if _, err := evaluateStageSlice(cfg, engramSet, 0, 0, L); err != nil {
			return nil, err
		}
		return []int{0, L}, nil
	}

	dp := make([][]stageDPState, S)
	for s := 0; s < S; s++ {
		dp[s] = make([]stageDPState, L+1)
	}

	idealLayers := float64(L) / float64(S)
	for end := 1; end <= L-(S-1); end++ {
		sl, err := evaluateStageSlice(cfg, engramSet, 0, 0, end)
		if err != nil {
			continue
		}
		diff := int(float64(end) - idealLayers + 0.5)
		if diff < 0 {
			diff = -diff
		}
		dp[0][end] = stageDPState{
			valid:        true,
			minFit:       sl.ExpertFitRatio,
			totalCached:  sl.L1ExpertCacheBytes + sl.L2ExpertCacheBytes,
			maxLayerDiff: diff,
			prevEnd:      0,
		}
	}

	for s := 1; s < S; s++ {
		minEnd := s + 1
		maxEnd := L - (S - 1 - s)
		if s == S-1 {
			minEnd = L
			maxEnd = L
		}
		for end := minEnd; end <= maxEnd; end++ {
			var best stageDPState
			for prev := s; prev < end; prev++ {
				if !dp[s-1][prev].valid {
					continue
				}
				sl, err := evaluateStageSlice(cfg, engramSet, s, prev, end)
				if err != nil {
					continue
				}
				minFit := dp[s-1][prev].minFit
				if sl.ExpertFitRatio < minFit {
					minFit = sl.ExpertFitRatio
				}
				totalCached := dp[s-1][prev].totalCached + sl.L1ExpertCacheBytes + sl.L2ExpertCacheBytes
				diff := int(float64(end-prev) - idealLayers + 0.5)
				if diff < 0 {
					diff = -diff
				}
				maxDiff := dp[s-1][prev].maxLayerDiff
				if diff > maxDiff {
					maxDiff = diff
				}
				cand := stageDPState{
					valid:        true,
					minFit:       minFit,
					totalCached:  totalCached,
					maxLayerDiff: maxDiff,
					prevEnd:      prev,
				}
				if !best.valid || isBetterStageDP(cand, best) {
					best = cand
				}
			}
			dp[s][end] = best
		}
	}

	if !dp[S-1][L].valid {
		return nil, fmt.Errorf("%w: no feasible %d-stage partition for %d layers", ErrStageMemoryUnfit, S, L)
	}

	cuts := make([]int, S+1)
	cuts[S] = L
	cur := L
	for s := S - 1; s >= 1; s-- {
		cur = dp[s][cur].prevEnd
		cuts[s] = cur
	}
	cuts[0] = 0
	return cuts, nil
}

func isBetterStageDP(a, b stageDPState) bool {
	if a.minFit > b.minFit+1e-6 {
		return true
	}
	if b.minFit > a.minFit+1e-6 {
		return false
	}
	if a.totalCached != b.totalCached {
		return a.totalCached > b.totalCached
	}
	return a.maxLayerDiff < b.maxLayerDiff
}

func computeEngramDigest(sortedLayers []int, engramSet map[int]int64) [32]byte {
	h := sha256.New()
	var buf [12]byte
	for _, l := range sortedLayers {
		binary.LittleEndian.PutUint32(buf[0:4], uint32(l))
		binary.LittleEndian.PutUint64(buf[4:12], uint64(engramSet[l]))
		h.Write(buf[:])
	}
	var out [32]byte
	copy(out[:], h.Sum(nil))
	return out
}

func computePlanDigest(p PipelineStagePlan) [32]byte {
	h := sha256.New()
	h.Write(p.ModelSHA256[:])
	h.Write([]byte(p.QuantID))
	h.Write([]byte{0, byte(p.WireDType)})
	var buf [16]byte
	binary.LittleEndian.PutUint32(buf[0:4], uint32(p.NumLayers))
	binary.LittleEndian.PutUint32(buf[4:8], uint32(p.HiddenDim))
	binary.LittleEndian.PutUint32(buf[8:12], uint32(p.MHCStreams))
	binary.LittleEndian.PutUint32(buf[12:16], uint32(len(p.Stages)))
	h.Write(buf[:])
	h.Write(p.EngramDigest[:])
	for _, st := range p.Stages {
		binary.LittleEndian.PutUint32(buf[0:4], uint32(st.StageIndex))
		binary.LittleEndian.PutUint32(buf[4:8], uint32(st.StartLayer))
		binary.LittleEndian.PutUint32(buf[8:12], uint32(st.EndLayer))
		var flags uint32
		if st.HasEmbed {
			flags |= 1
		}
		if st.HasHead {
			flags |= 2
		}
		binary.LittleEndian.PutUint32(buf[12:16], flags)
		h.Write(buf[:])
	}
	var out [32]byte
	copy(out[:], h.Sum(nil))
	return out
}
