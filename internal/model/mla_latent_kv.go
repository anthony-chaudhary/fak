package model

import "fmt"

type LatentMLAKVCache struct {
	m    *Model      // borrowed: carries Cfg (head geometry + RoPE theta) and MLA (projection weights)
	rows [][]float32 // rows[t] = [c_KV (KVLatentDim) | k_R_raw (RopeDim)] — the ONLY per-token bytes kept
	pos  []int       // pos[t] = absolute RoPE position of token t
}

func NewLatentMLAKVCache(m *Model) *LatentMLAKVCache {
	if m == nil || m.MLA == nil {
		panic("model: NewLatentMLAKVCache requires an MLA model (m.MLA != nil)")
	}
	return &LatentMLAKVCache{m: m}
}

// rowWidth is the resident per-token row width: latent + decoupled-key.
func (c *LatentMLAKVCache) rowWidth() int { return c.m.MLA.KVLatentDim + c.m.MLA.RopeDim }

func (c *LatentMLAKVCache) AppendHidden(xn []float32, pos int) int {
	return c.AppendRow(c.m.mlaProject(xn, pos), pos)
}

func (c *LatentMLAKVCache) AppendRow(row []float32, pos int) int {
	if w := c.rowWidth(); len(row) != w {
		panic(fmt.Sprintf("model: LatentMLAKVCache row width %d, want %d (KVLatentDim+RopeDim)", len(row), w))
	}
	t := len(c.rows)
	c.rows = append(c.rows, append([]float32(nil), row...))
	c.pos = append(c.pos, pos)
	return t
}

// Len is the number of tokens resident in the cache.
func (c *LatentMLAKVCache) Len() int { return len(c.rows) }

// Position returns token t's absolute RoPE position.
func (c *LatentMLAKVCache) Position(t int) int { return c.pos[t] }

func (c *LatentMLAKVCache) Row(t int) []float32 {
	return append([]float32(nil), c.rows[t]...)
}

func (c *LatentMLAKVCache) Rows() (rows [][]float32, positions []int) {
	rows = make([][]float32, len(c.rows))
	for t := range c.rows {
		rows[t] = append([]float32(nil), c.rows[t]...)
	}
	positions = append([]int(nil), c.pos...)
	return rows, positions
}

func (c *LatentMLAKVCache) ReconstructKV(t int) (k, v []float32) {
	return mlaKVLayout{}.reconstructKV(c.m, 0, c.rows[t], c.pos[t])
}

func (c *LatentMLAKVCache) ResidentFloatsPerToken() int { return c.rowWidth() }

func (c *LatentMLAKVCache) MaterializedFloatsPerToken() int {
	return 2 * c.m.Cfg.NumKVHeads * c.m.Cfg.HeadDim
}

// ResidentFloats is the total resident f32 footprint across every stored token.
func (c *LatentMLAKVCache) ResidentFloats() int { return c.Len() * c.ResidentFloatsPerToken() }

func (c *LatentMLAKVCache) MaterializedFloats() int { return c.Len() * c.MaterializedFloatsPerToken() }

func (c *LatentMLAKVCache) CompressionRatio() float64 {
	return float64(c.MaterializedFloatsPerToken()) / float64(c.ResidentFloatsPerToken())
}
