package model

import (
	"os"
	"strconv"
	"time"
)

const batchRectPrefillMaxTokens = 512

var attnGQAFuse = initAttnGQAFuse()

func initAttnGQAFuse() bool {
	switch os.Getenv("FAK_QATTN_GQA") {
	case "0", "false", "False", "FALSE", "off", "OFF":
		return false
	default:
		return true
	}
}

func envIntMin(name string, min, def int) int {
	if s := os.Getenv(name); s != "" {
		if n, err := strconv.Atoi(s); err == nil && n >= min {
			return n
		}
	}
	return def
}

var attnSaxpy3SIMDMinPos = envIntMin("FAK_SAXPY3_SIMD_MINPOS", 0, 1)

var attnSaxpy3SIMDMinBatch = envIntMin("FAK_SAXPY3_SIMD_MINB", 1, 1)

var attnFdot3SIMD = initAttnFdot3SIMD()

func initAttnFdot3SIMD() bool {
	switch os.Getenv("FAK_FDOT3_SIMD") {
	case "0", "false", "False", "FALSE", "off", "OFF":
		return false
	default:
		return true
	}
}

var attnFdot3SIMDMinBatch = envIntMin("FAK_FDOT3_SIMD_MINB", 1, 64)

func batchRectFastPathOK(cfg Config, quant bool) bool {
	return batchPreNormFastPathOK(cfg, quant)
}

func batchDecodeFastPathOK(cfg Config, quant bool) bool {
	return batchPreNormFastPathOK(cfg, quant)
}

func BatchDecodeFastPathOK(cfg Config, quant bool) bool {
	return batchDecodeFastPathOK(cfg, quant)
}

func batchPreNormFastPathOK(cfg Config, quant bool) bool {
	if cfg.BlockTopology != PreNorm ||
		cfg.IsMoE() ||
		cfg.usesMLAMoELayout() ||
		cfg.IsDeepSeekV41() ||
		cfg.DenseMLP ||
		cfg.Alibi ||
		cfg.IsQwen35Hybrid() ||
		cfg.AttnOutputGate ||
		cfg.AttnSoftcap != 0 ||
		cfg.hasLayerSpecificRopeTheta() {
		return false
	}
	if quant {
		return q8FastPreNormOK(cfg)
	}
	return true
}

type BatchSession struct {
	M    *Model
	Seqs []*Session // B per-user sessions, each owns its KVCache and absolute position

	Quant bool

	scratch *q8Panel

	dbuf *batchDecodeBuf

	pbuf *batchRectPrefillBuf

	// lastStepSharedPanels counts operations where one weight served at least two lanes.
	lastStepSharedPanels int

	greedy     []bool
	greedyNext []int

	ObserveSerialStep func(reason string, d time.Duration)

	lastStepMACs int64
}

type batchDecodeBuf struct {
	X, Xn, Q, K, V, attn, O, Xn2, G, U, Down, Xnorm, Logits []float32
	scores                                                  [][]float32
	pos                                                     []int
	cos, sin                                                [][]float32
	caches                                                  []*KVCache
	out                                                     [][]float32
}

type batchRectPrefillBuf struct {
	X, Xn, Q, K, V, attn, O, Xn2, G, U, Down, Xnorm []float32
	base                                            []int
	caches                                          []*KVCache
	cos, sin                                        [][]float32
	scores                                          [][]float32
}

func grow(b []float32, n int) []float32 {
	if cap(b) < n {
		return make([]float32, n, growCap(n))
	}
	return b[:n]
}

func growCap(n int) int {
	return n + n/8 + 64
}

func grow2D(b [][]float32, rows, cols int) [][]float32 {
	if cap(b) < rows {
		b = make([][]float32, rows)
	} else {
		b = b[:rows]
	}
	for i := range b {
		b[i] = grow(b[i], cols)
	}
	return b
}

func growInts(b []int, n int) []int {
	if cap(b) < n {
		return make([]int, n)
	}
	return b[:n]
}

func growCaches(b []*KVCache, n int) []*KVCache {
	if cap(b) < n {
		return make([]*KVCache, n)
	}
	return b[:n]
}

func growLogitRows(b [][]float32, n int) [][]float32 {
	if cap(b) < n {
		return make([][]float32, n)
	}
	return b[:n]
}

// NewBatchSession starts a B-user batch, each user with a fresh KV cache.
func (m *Model) NewBatchSession(n int) *BatchSession {
	bs := &BatchSession{M: m, Seqs: make([]*Session, n)}
	for i := range bs.Seqs {
		bs.Seqs[i] = m.NewSession()
	}
	return bs
}

func (m *Model) NewBatchFromPrefix(prefix *KVCache, n int) *BatchSession {
	return m.NewBatchFromPrefixReserve(prefix, n, 0)
}

func (m *Model) NewBatchFromPrefixReserve(prefix *KVCache, n, extraPositions int) *BatchSession {
	if !m.Cfg.KVPrefixReuseSupported() {
		panic("model: NewBatchFromPrefix is not available for architecture " + m.Cfg.archFamilyKey() +
			": its session state is the token history, not the KV cache, so a cache clone carries no prefix")
	}
	bs := &BatchSession{M: m, Seqs: make([]*Session, n)}
	for i := range bs.Seqs {
		bs.Seqs[i] = &Session{M: m, Cache: prefix.CloneWithReserve(extraPositions)}
	}
	return bs
}

// SetQuant turns on the Q8_0 lane for every user in the batch (call after Model.Quantize()).
func (bs *BatchSession) SetQuant(q bool) {
	bs.Quant = q
	for _, s := range bs.Seqs {
		s.Quant = q
	}
}

// Reserve grows every user's KV cache for extra future positions without changing contents.
func (bs *BatchSession) Reserve(extraPositions int) {
	for _, s := range bs.Seqs {
		s.Cache.Reserve(extraPositions)
	}
}

// N is the number of users in the batch.
func (bs *BatchSession) N() int { return len(bs.Seqs) }
