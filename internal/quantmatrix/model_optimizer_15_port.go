package quantmatrix

import (
	"fmt"
	"math"
)

// DMSHeadEvictionAdapter holds the inference-time linear projection for one (layer, head).
type DMSHeadEvictionAdapter struct {
	Weight []float64
	Bias   float64
}

// DMSEvictionConfig configures inference-time learned KV eviction.
type DMSEvictionConfig struct {
	NumLayers      int
	NumHeads       int
	HeadDim        int
	Threshold      float64
	UseSigmoid     bool
	PreserveSink   int
	PreserveRecent int
	Adapters       [][]DMSHeadEvictionAdapter // [layer][head]
}

// DMSEvictionController evaluates per-layer/per-head eviction decisions at inference.
type DMSEvictionController struct {
	cfg DMSEvictionConfig
}

// NewDMSEvictionController validates and constructs a DMSEvictionController.
func NewDMSEvictionController(cfg DMSEvictionConfig) (*DMSEvictionController, error) {
	if cfg.NumLayers < 1 {
		return nil, fmt.Errorf("quantmatrix: numLayers must be >= 1, got %d", cfg.NumLayers)
	}
	if cfg.NumHeads < 1 {
		return nil, fmt.Errorf("quantmatrix: numHeads must be >= 1, got %d", cfg.NumHeads)
	}
	if cfg.HeadDim < 1 {
		return nil, fmt.Errorf("quantmatrix: headDim must be >= 1, got %d", cfg.HeadDim)
	}
	if len(cfg.Adapters) != cfg.NumLayers {
		return nil, fmt.Errorf("quantmatrix: adapters layer count %d != %d", len(cfg.Adapters), cfg.NumLayers)
	}
	copied := make([][]DMSHeadEvictionAdapter, cfg.NumLayers)
	for l := 0; l < cfg.NumLayers; l++ {
		if len(cfg.Adapters[l]) != cfg.NumHeads {
			return nil, fmt.Errorf("quantmatrix: layer %d head count %d != %d", l, len(cfg.Adapters[l]), cfg.NumHeads)
		}
		copied[l] = make([]DMSHeadEvictionAdapter, cfg.NumHeads)
		for h := 0; h < cfg.NumHeads; h++ {
			if len(cfg.Adapters[l][h].Weight) != cfg.HeadDim {
				return nil, fmt.Errorf("quantmatrix: layer %d head %d weight dim %d != %d", l, h, len(cfg.Adapters[l][h].Weight), cfg.HeadDim)
			}
			copied[l][h] = DMSHeadEvictionAdapter{
				Weight: append([]float64(nil), cfg.Adapters[l][h].Weight...),
				Bias:   cfg.Adapters[l][h].Bias,
			}
		}
	}
	cfg.Adapters = copied
	return &DMSEvictionController{cfg: cfg}, nil
}

// ScoreToken computes the keep score for a single token representation on (layer, head).
func (c *DMSEvictionController) ScoreToken(layer, head int, hidden []float64) (float64, error) {
	if layer < 0 || layer >= c.cfg.NumLayers {
		return 0, fmt.Errorf("quantmatrix: layer %d out of range [0,%d)", layer, c.cfg.NumLayers)
	}
	if head < 0 || head >= c.cfg.NumHeads {
		return 0, fmt.Errorf("quantmatrix: head %d out of range [0,%d)", head, c.cfg.NumHeads)
	}
	if len(hidden) != c.cfg.HeadDim {
		return 0, fmt.Errorf("quantmatrix: hidden dim %d != %d", len(hidden), c.cfg.HeadDim)
	}
	ad := c.cfg.Adapters[layer][head]
	logit := ad.Bias
	for d := 0; d < c.cfg.HeadDim; d++ {
		logit += ad.Weight[d] * hidden[d]
	}
	if c.cfg.UseSigmoid {
		return 1.0 / (1.0 + math.Exp(-logit)), nil
	}
	return logit, nil
}

// DecideKeepMask applies the hard inference threshold to emit a per-token keepMask
// (true = keep, false = evict) and raw/sigmoid scores for (layer, head).
func (c *DMSEvictionController) DecideKeepMask(layer, head int, hiddenSeq [][]float64) (keepMask []bool, scores []float64, err error) {
	n := len(hiddenSeq)
	keepMask = make([]bool, n)
	scores = make([]float64, n)
	for i := 0; i < n; i++ {
		s, err := c.ScoreToken(layer, head, hiddenSeq[i])
		if err != nil {
			return nil, nil, err
		}
		scores[i] = s
		keepMask[i] = s >= c.cfg.Threshold
	}
	if c.cfg.PreserveSink > 0 {
		limit := c.cfg.PreserveSink
		if limit > n {
			limit = n
		}
		for i := 0; i < limit; i++ {
			keepMask[i] = true
		}
	}
	if c.cfg.PreserveRecent > 0 {
		start := n - c.cfg.PreserveRecent
		if start < 0 {
			start = 0
		}
		for i := start; i < n; i++ {
			keepMask[i] = true
		}
	}
	return keepMask, scores, nil
}

// EvaluateAndEvictLayer aggregates per-head keep decisions (keep if any head keeps)
// and applies the resulting mask to tbl via FastUpdateEvict.
func (c *DMSEvictionController) EvaluateAndEvictLayer(tbl *DMSPagedBlockTable, seqID, layer int, perHeadHidden [][][]float64) (evictedTokens, freedBlocks int, err error) {
	if tbl == nil {
		return 0, 0, fmt.Errorf("quantmatrix: block table is nil")
	}
	if len(perHeadHidden) != c.cfg.NumHeads {
		return 0, 0, fmt.Errorf("quantmatrix: perHeadHidden len %d != numHeads %d", len(perHeadHidden), c.cfg.NumHeads)
	}
	seqLen := len(perHeadHidden[0])
	merged := make([]bool, seqLen)
	for h := 0; h < c.cfg.NumHeads; h++ {
		if len(perHeadHidden[h]) != seqLen {
			return 0, 0, fmt.Errorf("quantmatrix: head %d seqLen %d != %d", h, len(perHeadHidden[h]), seqLen)
		}
		mask, _, err := c.DecideKeepMask(layer, h, perHeadHidden[h])
		if err != nil {
			return 0, 0, err
		}
		for i := 0; i < seqLen; i++ {
			if mask[i] {
				merged[i] = true
			}
		}
	}
	return tbl.FastUpdateEvict(seqID, layer, merged)
}
