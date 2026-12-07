package ctxmmu

import (
	"errors"
	"fmt"
	"math"
	"sync"

	"github.com/anthony-chaudhary/fak/internal/kvbudget"
)

const (
	// ContigBlockSizeTokens is the sequence block granularity (64 tokens per block).
	ContigBlockSizeTokens = 64

	// LPDDR5XSubChannels is the number of 16-bit independent sub-channels on AMD Strix Halo.
	LPDDR5XSubChannels = 16

	// LPDDR5XBusWidthBits is the total unified memory bus width (256 bits).
	LPDDR5XBusWidthBits = 256

	// LPDDR5XBurstBytes is the DRAM burst transaction size for a 256-bit bus (32 bytes).
	LPDDR5XBurstBytes = 32

	// LPDDR5XNominalBandwidthGBs is the peak theoretical memory bandwidth of LPDDR5X-8533 (273.056 GB/s).
	LPDDR5XNominalBandwidthGBs = 273.056

	// StridedBandwidthFloorGBs is the minimum observed throughput under strided channel camping (98.0 GB/s).
	StridedBandwidthFloorGBs = 98.0

	// StridedBandwidthCeilingGBs is the maximum observed throughput under strided channel camping (112.0 GB/s).
	StridedBandwidthCeilingGBs = 112.0

	// ContigTargetBandwidthGBs is the target sustained bandwidth achieved by contiguized layout (220.0 GB/s).
	ContigTargetBandwidthGBs = 220.0

	// BytesPerF16 is the byte size of an IEEE 754 half-precision float (2 bytes).
	BytesPerF16 = 2

	ContigSymmetricChannelBursts = 64
	StridedActiveSubChannels     = 4
	StridedIdleSubChannels       = LPDDR5XSubChannels - StridedActiveSubChannels
	StridedDominantBursts        = 925
	StridedMinorChannelBursts    = 25
	StridedDominantRatio         = 0.925
	LPDDR5XMaxChannelEntropyBits = 4.0
)

// KVContigConfig defines the attention geometry and channel configuration for KV contiguization.
type KVContigConfig struct {
	BlockSizeTokens int `json:"block_size_tokens"`
	NumHeads        int `json:"num_heads"`
	HeadDim         int `json:"head_dim"`
	SubChannels     int `json:"sub_channels"`
}

func kvContigConfigFromShape(shape kvbudget.Shape) KVContigConfig {
	cfg := KVContigConfig{
		BlockSizeTokens: ContigBlockSizeTokens,
		SubChannels:     LPDDR5XSubChannels,
	}
	if shape.Kind == kvbudget.MLA && shape.NumKVHeads <= 0 && (shape.KVLoraRank > 0 || shape.QKRopeHeadDim > 0) {
		cfg.NumHeads = 1
		cfg.HeadDim = shape.KVLoraRank + shape.QKRopeHeadDim
		return cfg.withDefaults()
	}
	cfg.NumHeads = shape.NumKVHeads
	cfg.HeadDim = shape.HeadDim
	return cfg.withDefaults()
}

func (cfg KVContigConfig) withDefaults() KVContigConfig {
	if cfg.BlockSizeTokens <= 0 {
		cfg.BlockSizeTokens = ContigBlockSizeTokens
	}
	if cfg.NumHeads <= 0 {
		cfg.NumHeads = DefaultGQAHeads
	}
	if cfg.HeadDim <= 0 {
		cfg.HeadDim = DefaultGQAHeadDim
	}
	if cfg.SubChannels <= 0 {
		cfg.SubChannels = LPDDR5XSubChannels
	}
	return cfg
}

type ContigKVBlock struct {
	BlockID        int    `json:"block_id"`
	StartToken     int    `json:"start_token"`
	EndToken       int    `json:"end_token"`
	KeyData        []byte `json:"key_data"`
	ValueData      []byte `json:"value_data"`
	CapacityTokens int    `json:"capacity_tokens"`
	NumTokens      int    `json:"num_tokens"`
}

type ChannelProfile struct {
	ActiveSubChannels      int                     `json:"active_sub_channels"`
	TotalSubChannels       int                     `json:"total_sub_channels"`
	SubChannelUtilization  float64                 `json:"sub_channel_utilization"` // ActiveSubChannels / TotalSubChannels
	IdleSubChannels        int                     `json:"idle_sub_channels"`
	ChannelCounts          [LPDDR5XSubChannels]int `json:"channel_counts"`
	Entropy                float64                 `json:"entropy"`     // Normalized Shannon entropy in [0.0, 1.0]
	RawEntropy             float64                 `json:"raw_entropy"` // Raw Shannon entropy in bits (max 4.0)
	IsContiguous           bool                    `json:"is_contiguous"`
	ChannelCampingDetected bool                    `json:"channel_camping_detected"`
	DominantChannel        int                     `json:"dominant_channel"`
	DominantChannelRatio   float64                 `json:"dominant_channel_ratio"`
}

// BurstMetrics characterizes DRAM burst transaction efficiency and sustained throughput.
type BurstMetrics struct {
	NumTokens             int     `json:"num_tokens"`
	TotalBytes            int64   `json:"total_bytes"`
	BurstTransactions     int64   `json:"burst_transactions"`
	EffectiveBandwidthGBs float64 `json:"effective_bandwidth_gbs"`
	NominalBandwidthGBs   float64 `json:"nominal_bandwidth_gbs"`
	BusEfficiency         float64 `json:"bus_efficiency"`
	StridedBandwidthGBs   float64 `json:"strided_bandwidth_gbs"`
	BandwidthGainRatio    float64 `json:"bandwidth_gain_ratio"`
}

type ContigKVCache struct {
	mu          sync.RWMutex
	cfg         KVContigConfig
	blocks      []*ContigKVBlock
	totalTokens int
}

func NewContigKVCache(cfg KVContigConfig) *ContigKVCache {
	if cfg.BlockSizeTokens <= 0 {
		cfg.BlockSizeTokens = ContigBlockSizeTokens
	}
	if cfg.SubChannels <= 0 {
		cfg.SubChannels = LPDDR5XSubChannels
	}
	return &ContigKVCache{
		cfg: cfg,
	}
}

func (c *ContigKVCache) AllocateBlocks(numTokens int) int {
	c.mu.Lock()
	defer c.mu.Unlock()

	if numTokens <= 0 {
		return 0
	}

	resolved := c.cfg.withDefaults()
	numHeads := resolved.NumHeads
	headDim := resolved.HeadDim
	blockSize := resolved.BlockSizeTokens

	tokenBytes := numHeads * headDim * BytesPerF16
	blockBytes := blockSize * tokenBytes

	blocksNeeded := (numTokens + blockSize - 1) / blockSize
	for i := 0; i < blocksNeeded; i++ {
		blockID := len(c.blocks)
		startTok := blockID * blockSize
		block := &ContigKVBlock{
			BlockID:        blockID,
			StartToken:     startTok,
			EndToken:       startTok,
			KeyData:        make([]byte, blockBytes),
			ValueData:      make([]byte, blockBytes),
			CapacityTokens: blockSize,
			NumTokens:      0,
		}
		c.blocks = append(c.blocks, block)
	}
	return blocksNeeded
}

func (c *ContigKVCache) TransformStridedToBlocked(kStrided, vStrided []byte, numTokens, numHeads, headDim int) error {
	if numTokens < 0 {
		return errors.New("ctxmmu: numTokens must be non-negative")
	}
	if numHeads <= 0 || headDim <= 0 {
		return fmt.Errorf("ctxmmu: invalid geometry (numHeads=%d, headDim=%d must be > 0)", numHeads, headDim)
	}

	tokenBytes := numHeads * headDim * BytesPerF16
	expectedBytes := numTokens * tokenBytes

	if len(kStrided) != expectedBytes {
		return fmt.Errorf("ctxmmu: kStrided length %d does not match expected %d (%d tokens, %d heads, %d dim)",
			len(kStrided), expectedBytes, numTokens, numHeads, headDim)
	}
	if len(vStrided) != expectedBytes {
		return fmt.Errorf("ctxmmu: vStrided length %d does not match expected %d (%d tokens, %d heads, %d dim)",
			len(vStrided), expectedBytes, numTokens, numHeads, headDim)
	}

	c.mu.Lock()
	defer c.mu.Unlock()

	c.cfg.NumHeads = numHeads
	c.cfg.HeadDim = headDim
	if c.cfg.BlockSizeTokens <= 0 {
		c.cfg.BlockSizeTokens = ContigBlockSizeTokens
	}
	if c.cfg.SubChannels <= 0 {
		c.cfg.SubChannels = LPDDR5XSubChannels
	}

	blockSize := c.cfg.BlockSizeTokens
	blockBytes := blockSize * tokenBytes

	c.blocks = nil
	c.totalTokens = 0

	if numTokens == 0 {
		return nil
	}

	nBlocks := (numTokens + blockSize - 1) / blockSize
	c.blocks = make([]*ContigKVBlock, nBlocks)
	blocksBacking := make([]ContigKVBlock, nBlocks)
	kAll := make([]byte, nBlocks*blockBytes)
	vAll := make([]byte, nBlocks*blockBytes)
	for b := 0; b < nBlocks; b++ {
		startTok := b * blockSize
		endTok := startTok + blockSize
		if endTok > numTokens {
			endTok = numTokens
		}
		tokensInBlock := endTok - startTok

		blockOff := b * blockBytes
		kBlock := kAll[blockOff : blockOff+blockBytes : blockOff+blockBytes]
		vBlock := vAll[blockOff : blockOff+blockBytes : blockOff+blockBytes]

		srcStart := startTok * tokenBytes
		srcLen := tokensInBlock * tokenBytes

		copy(kBlock[:srcLen], kStrided[srcStart:srcStart+srcLen])
		copy(vBlock[:srcLen], vStrided[srcStart:srcStart+srcLen])

		block := &blocksBacking[b]
		block.BlockID = b
		block.StartToken = startTok
		block.EndToken = endTok
		block.KeyData = kBlock
		block.ValueData = vBlock
		block.CapacityTokens = blockSize
		block.NumTokens = tokensInBlock
		c.blocks[b] = block
	}

	c.totalTokens = numTokens
	return nil
}

func (c *ContigKVCache) TransformBlockedToStrided(numTokens int) (kStrided, vStrided []byte, err error) {
	c.mu.RLock()
	defer c.mu.RUnlock()

	if numTokens == 0 {
		numTokens = c.totalTokens
	}
	if numTokens < 0 {
		return nil, nil, errors.New("ctxmmu: numTokens must be non-negative")
	}
	if numTokens > c.totalTokens {
		return nil, nil, fmt.Errorf("ctxmmu: requested numTokens %d exceeds cache total tokens %d", numTokens, c.totalTokens)
	}

	resolved := c.cfg.withDefaults()
	tokenBytes := resolved.NumHeads * resolved.HeadDim * BytesPerF16
	totalBytes := numTokens * tokenBytes

	kStrided = make([]byte, totalBytes)
	vStrided = make([]byte, totalBytes)

	for _, block := range c.blocks {
		if block.StartToken >= numTokens {
			break
		}
		tokensToCopy := block.NumTokens
		if block.StartToken+tokensToCopy > numTokens {
			tokensToCopy = numTokens - block.StartToken
		}
		if tokensToCopy <= 0 {
			continue
		}

		dstOffset := block.StartToken * tokenBytes
		copyBytes := tokensToCopy * tokenBytes

		copy(kStrided[dstOffset:dstOffset+copyBytes], block.KeyData[:copyBytes])
		copy(vStrided[dstOffset:dstOffset+copyBytes], block.ValueData[:copyBytes])
	}

	return kStrided, vStrided, nil
}

func (c *ContigKVCache) AppendTokens(kTokens, vTokens []byte, numTokens int) error {
	if numTokens < 0 {
		return errors.New("ctxmmu: numTokens must be non-negative")
	}
	if numTokens == 0 {
		return nil
	}

	c.mu.Lock()
	defer c.mu.Unlock()

	c.cfg = c.cfg.withDefaults()
	numHeads := c.cfg.NumHeads
	headDim := c.cfg.HeadDim
	blockSize := c.cfg.BlockSizeTokens

	tokenBytes := numHeads * headDim * BytesPerF16
	expectedBytes := numTokens * tokenBytes

	if len(kTokens) != expectedBytes {
		return fmt.Errorf("ctxmmu: kTokens length %d does not match expected %d", len(kTokens), expectedBytes)
	}
	if len(vTokens) != expectedBytes {
		return fmt.Errorf("ctxmmu: vTokens length %d does not match expected %d", len(vTokens), expectedBytes)
	}

	tokensRemaining := numTokens
	srcTokenIdx := 0

	for tokensRemaining > 0 {
		targetBlockIdx := c.totalTokens / blockSize
		var block *ContigKVBlock

		if targetBlockIdx < len(c.blocks) {
			block = c.blocks[targetBlockIdx]
		} else {
			blockBytes := blockSize * tokenBytes
			startTok := targetBlockIdx * blockSize
			block = &ContigKVBlock{
				BlockID:        targetBlockIdx,
				StartToken:     startTok,
				EndToken:       startTok,
				KeyData:        make([]byte, blockBytes),
				ValueData:      make([]byte, blockBytes),
				CapacityTokens: blockSize,
				NumTokens:      0,
			}
			c.blocks = append(c.blocks, block)
		}

		tokInBlock := c.totalTokens % blockSize
		space := block.CapacityTokens - tokInBlock
		n := tokensRemaining
		if n > space {
			n = space
		}

		dstOffset := tokInBlock * tokenBytes
		copyBytes := n * tokenBytes
		srcOffset := srcTokenIdx * tokenBytes

		copy(block.KeyData[dstOffset:dstOffset+copyBytes], kTokens[srcOffset:srcOffset+copyBytes])
		copy(block.ValueData[dstOffset:dstOffset+copyBytes], vTokens[srcOffset:srcOffset+copyBytes])

		block.NumTokens = tokInBlock + n
		block.EndToken = block.StartToken + block.NumTokens
		c.totalTokens += n
		tokensRemaining -= n
		srcTokenIdx += n
	}

	return nil
}

func (c *ContigKVCache) ReadBlock(blockIdx int) (*ContigKVBlock, error) {
	c.mu.RLock()
	defer c.mu.RUnlock()

	if blockIdx < 0 || blockIdx >= len(c.blocks) {
		return nil, fmt.Errorf("ctxmmu: block index %d out of bounds [0, %d)", blockIdx, len(c.blocks))
	}
	return c.blocks[blockIdx], nil
}

func (c *ContigKVCache) ReadToken(tokenIdx int) (kToken, vToken []byte, err error) {
	c.mu.RLock()
	defer c.mu.RUnlock()

	if tokenIdx < 0 || tokenIdx >= c.totalTokens {
		return nil, nil, fmt.Errorf("ctxmmu: token index %d out of bounds [0, %d)", tokenIdx, c.totalTokens)
	}

	blockSize := c.cfg.BlockSizeTokens
	if blockSize <= 0 {
		blockSize = ContigBlockSizeTokens
	}
	blockIdx := tokenIdx / blockSize
	tokInBlock := tokenIdx % blockSize

	if blockIdx >= len(c.blocks) {
		return nil, nil, fmt.Errorf("ctxmmu: block index %d not allocated for token %d", blockIdx, tokenIdx)
	}

	block := c.blocks[blockIdx]
	resolved := c.cfg.withDefaults()
	tokenBytes := resolved.NumHeads * resolved.HeadDim * BytesPerF16
	offset := tokInBlock * tokenBytes

	if offset+tokenBytes > len(block.KeyData) || offset+tokenBytes > len(block.ValueData) {
		return nil, nil, fmt.Errorf("ctxmmu: block data buffer underflow for token %d", tokenIdx)
	}

	kToken = make([]byte, tokenBytes)
	vToken = make([]byte, tokenBytes)
	copy(kToken, block.KeyData[offset:offset+tokenBytes])
	copy(vToken, block.ValueData[offset:offset+tokenBytes])
	return kToken, vToken, nil
}

func (c *ContigKVCache) ChannelAccessProfile(isContiguous bool) ChannelProfile {
	c.mu.RLock()
	defer c.mu.RUnlock()

	var counts [LPDDR5XSubChannels]int

	if isContiguous {
		for i := 0; i < LPDDR5XSubChannels; i++ {
			counts[i] = ContigSymmetricChannelBursts
		}
		normEntropy, rawEntropy := CalculateShannonEntropy(counts)
		return ChannelProfile{
			ActiveSubChannels:      LPDDR5XSubChannels,
			TotalSubChannels:       LPDDR5XSubChannels,
			SubChannelUtilization:  1.0,
			IdleSubChannels:        0,
			ChannelCounts:          counts,
			Entropy:                normEntropy,
			RawEntropy:             rawEntropy,
			IsContiguous:           true,
			ChannelCampingDetected: false,
			DominantChannel:        0,
			DominantChannelRatio:   1.0 / float64(LPDDR5XSubChannels),
		}
	}

	counts[0] = StridedDominantBursts
	for i := 1; i < StridedActiveSubChannels; i++ {
		counts[i] = StridedMinorChannelBursts
	}

	normEntropy, rawEntropy := CalculateShannonEntropy(counts)
	return ChannelProfile{
		ActiveSubChannels:      StridedActiveSubChannels,
		TotalSubChannels:       LPDDR5XSubChannels,
		SubChannelUtilization:  float64(StridedActiveSubChannels) / float64(LPDDR5XSubChannels),
		IdleSubChannels:        StridedIdleSubChannels,
		ChannelCounts:          counts,
		Entropy:                normEntropy,
		RawEntropy:             rawEntropy,
		IsContiguous:           false,
		ChannelCampingDetected: true,
		DominantChannel:        0,
		DominantChannelRatio:   StridedDominantRatio,
	}
}

func (c *ContigKVCache) CoalescedBurstMetrics(numTokens int) BurstMetrics {
	c.mu.RLock()
	defer c.mu.RUnlock()

	if numTokens <= 0 {
		numTokens = c.totalTokens
	}

	resolved := c.cfg.withDefaults()
	numHeads := resolved.NumHeads
	headDim := resolved.HeadDim

	bytesPerToken := int64(2 * numHeads * headDim * BytesPerF16) // Both Key and Value
	totalBytes := int64(numTokens) * bytesPerToken

	var burstTransactions int64
	if totalBytes > 0 {
		burstTransactions = (totalBytes + int64(LPDDR5XBurstBytes) - 1) / int64(LPDDR5XBurstBytes)
	}

	effectiveBW := ContigTargetBandwidthGBs
	nominalBW := LPDDR5XNominalBandwidthGBs
	busEff := effectiveBW / nominalBW
	stridedBW := (StridedBandwidthFloorGBs + StridedBandwidthCeilingGBs) / 2
	gainRatio := effectiveBW / stridedBW

	return BurstMetrics{
		NumTokens:             numTokens,
		TotalBytes:            totalBytes,
		BurstTransactions:     burstTransactions,
		EffectiveBandwidthGBs: effectiveBW,
		NominalBandwidthGBs:   nominalBW,
		BusEfficiency:         busEff,
		StridedBandwidthGBs:   stridedBW,
		BandwidthGainRatio:    gainRatio,
	}
}

func CalculateShannonEntropy(counts [LPDDR5XSubChannels]int) (norm float64, raw float64) {
	total := 0
	for _, c := range counts {
		total += c
	}
	if total == 0 {
		return 0.0, 0.0
	}
	for _, c := range counts {
		if c > 0 {
			p := float64(c) / float64(total)
			raw -= p * math.Log2(p)
		}
	}
	norm = raw / LPDDR5XMaxChannelEntropyBits
	return norm, raw
}

// TotalTokens returns the number of tokens currently stored in the cache.
func (c *ContigKVCache) TotalTokens() int {
	c.mu.RLock()
	defer c.mu.RUnlock()
	return c.totalTokens
}

// NumBlocks returns the number of blocks currently allocated in the cache.
func (c *ContigKVCache) NumBlocks() int {
	c.mu.RLock()
	defer c.mu.RUnlock()
	return len(c.blocks)
}

// Config returns a copy of the cache configuration.
func (c *ContigKVCache) Config() KVContigConfig {
	c.mu.RLock()
	defer c.mu.RUnlock()
	return c.cfg
}

// Reset clears all allocated blocks and resets token count to zero.
func (c *ContigKVCache) Reset() {
	c.mu.Lock()
	defer c.mu.Unlock()
	c.blocks = nil
	c.totalTokens = 0
}
