package model

import (
	"fmt"
	"math"
	"os"
	"sync"
)

// MFlashKVStats reports page-aligned SSD KV offload activity for MiniMax-M4.
type MFlashKVStats struct {
	BlockBytes int
	Hits       uint64
	Misses     uint64
	SSDReads   uint64
	BytesRead  uint64
}

type MFlashKVStore struct {
	mu         sync.Mutex
	file       *os.File
	blockBytes int
	numLayers  int
	slots      map[uint64]int64
	hot        map[uint64][]byte
	nextOffset int64
	stats      MFlashKVStats
}

// NewMFlashKVStore creates a block-aligned file-backed KV store for MSA2.
func NewMFlashKVStore(path string, numLayers, blockTokens, headDim, elemBytes int) (*MFlashKVStore, error) {
	if numLayers <= 0 || blockTokens <= 0 || headDim <= 0 || elemBytes <= 0 {
		return nil, fmt.Errorf("mflashkv: invalid geometry layers=%d block=%d dim=%d elem=%d", numLayers, blockTokens, headDim, elemBytes)
	}
	f, err := os.Create(path)
	if err != nil {
		return nil, err
	}
	bb := blockTokens * headDim * elemBytes
	return &MFlashKVStore{
		file:       f,
		blockBytes: bb,
		numLayers:  numLayers,
		slots:      make(map[uint64]int64),
		hot:        make(map[uint64][]byte),
		stats:      MFlashKVStats{BlockBytes: bb},
	}, nil
}

func mflashKey(layer, blockID int) uint64 {
	return (uint64(uint32(layer)) << 32) | uint64(uint32(blockID))
}

// BlockBytes returns the fixed byte size of one MSA2 KV block.
func (s *MFlashKVStore) BlockBytes() int { return s.blockBytes }

func (s *MFlashKVStore) PutBlock(layer, blockID int, data []byte) error {
	if len(data) != s.blockBytes {
		return fmt.Errorf("mflashkv: block len=%d, want %d", len(data), s.blockBytes)
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	k := mflashKey(layer, blockID)
	off, ok := s.slots[k]
	if !ok {
		off = s.nextOffset
		s.nextOffset += int64(s.blockBytes)
		s.slots[k] = off
	}
	if _, err := s.file.WriteAt(data, off); err != nil {
		return err
	}
	delete(s.hot, k)
	return nil
}

// EvictHot drops a block from the in-memory hot buffer while keeping it on SSD.
func (s *MFlashKVStore) EvictHot(layer, blockID int) {
	s.mu.Lock()
	defer s.mu.Unlock()
	delete(s.hot, mflashKey(layer, blockID))
}

// Prefetch loads selected block IDs from the backing file into the hot cache.
func (s *MFlashKVStore) Prefetch(layer int, blockIDs []int) error {
	s.mu.Lock()
	defer s.mu.Unlock()
	for _, b := range blockIDs {
		k := mflashKey(layer, b)
		if _, ok := s.hot[k]; ok {
			continue
		}
		off, exists := s.slots[k]
		if !exists {
			continue
		}
		buf := make([]byte, s.blockBytes)
		if _, err := s.file.ReadAt(buf, off); err != nil {
			return err
		}
		s.hot[k] = buf
		s.stats.SSDReads++
		s.stats.BytesRead += uint64(s.blockBytes)
	}
	return nil
}

// GetBlock returns the block payload from hot cache or reads it from the file.
func (s *MFlashKVStore) GetBlock(layer, blockID int) ([]byte, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	k := mflashKey(layer, blockID)
	if buf, ok := s.hot[k]; ok {
		s.stats.Hits++
		return buf, nil
	}
	s.stats.Misses++
	off, exists := s.slots[k]
	if !exists {
		return nil, fmt.Errorf("mflashkv: missing block layer=%d block=%d", layer, blockID)
	}
	buf := make([]byte, s.blockBytes)
	if _, err := s.file.ReadAt(buf, off); err != nil {
		return nil, err
	}
	s.hot[k] = buf
	s.stats.SSDReads++
	s.stats.BytesRead += uint64(s.blockBytes)
	return buf, nil
}

// Stats returns a snapshot of MFlashKV read and hit counters.
func (s *MFlashKVStore) Stats() MFlashKVStats {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.stats
}

// Close closes the backing file.
func (s *MFlashKVStore) Close() error {
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.file == nil {
		return nil
	}
	err := s.file.Close()
	s.file = nil
	return err
}

type msa2KVCache struct {
	C            [][]float32
	Craw         [][]float32
	IndexK       [][]float32
	IndexKraw    [][]float32
	IndexKComp   [][]float32
	Lookahead    [][]float32
	FlashKV      *MFlashKVStore
	AsyncFlashKV *AsyncMFlashKV
}

func (c *msa2KVCache) prefetchSelectedBlocks(layer int, blocks []int) {
	if c == nil || len(blocks) == 0 {
		return
	}
	if c.AsyncFlashKV != nil {
		c.AsyncFlashKV.PrefetchAsync(layer, blocks)
		return
	}
	if c.FlashKV != nil {
		_ = c.FlashKV.Prefetch(layer, blocks)
	}
}

func newMSA2KVCache(cfg Config) *msa2KVCache {
	if !cfg.isMiniMaxM4() {
		return nil
	}
	return &msa2KVCache{
		C:          make([][]float32, cfg.NumLayers),
		Craw:       make([][]float32, cfg.NumLayers),
		IndexK:     make([][]float32, cfg.NumLayers),
		IndexKraw:  make([][]float32, cfg.NumLayers),
		IndexKComp: make([][]float32, cfg.NumLayers),
		Lookahead:  make([][]float32, cfg.NumLayers),
	}
}

func (c *msa2KVCache) cloneWithReserve(cfg Config, extraPositions int) *msa2KVCache {
	if c == nil {
		return nil
	}
	if extraPositions < 0 {
		extraPositions = 0
	}
	kvExtra := extraPositions * cfg.HeadDim
	idxExtra := extraPositions * cfg.IndexHeadDim
	compExtra := ((extraPositions + cfg.msa2CompressFactor() - 1) / cfg.msa2CompressFactor()) * cfg.IndexHeadDim
	out := &msa2KVCache{
		C:          make([][]float32, len(c.C)),
		Craw:       make([][]float32, len(c.Craw)),
		IndexK:     make([][]float32, len(c.IndexK)),
		IndexKraw:  make([][]float32, len(c.IndexKraw)),
		IndexKComp: make([][]float32, len(c.IndexKComp)),
		Lookahead:  make([][]float32, len(c.Lookahead)),
	}
	for l := range c.C {
		out.C[l] = cloneFloat32WithReserve(c.C[l], kvExtra)
		out.Craw[l] = cloneFloat32WithReserve(c.Craw[l], kvExtra)
		out.IndexK[l] = cloneFloat32WithReserve(c.IndexK[l], idxExtra)
		out.IndexKraw[l] = cloneFloat32WithReserve(c.IndexKraw[l], idxExtra)
		out.IndexKComp[l] = cloneFloat32WithReserve(c.IndexKComp[l], compExtra)
		if len(c.Lookahead[l]) > 0 {
			out.Lookahead[l] = append([]float32(nil), c.Lookahead[l]...)
		}
	}
	return out
}

func (c *msa2KVCache) reserve(cfg Config, extraPositions int) {
	if c == nil || extraPositions <= 0 {
		return
	}
	kvExtra := extraPositions * cfg.HeadDim
	idxExtra := extraPositions * cfg.IndexHeadDim
	for l := range c.C {
		c.C[l] = reserveFloat32(c.C[l], kvExtra)
		c.Craw[l] = reserveFloat32(c.Craw[l], kvExtra)
		c.IndexK[l] = reserveFloat32(c.IndexK[l], idxExtra)
		c.IndexKraw[l] = reserveFloat32(c.IndexKraw[l], idxExtra)
	}
}

func (c *msa2KVCache) truncate(cfg Config, targetLen int) {
	if c == nil || targetLen < 0 {
		return
	}
	hd := cfg.HeadDim
	idxStride := cfg.IndexHeadDim
	for l := range c.C {
		if l < len(c.C) && len(c.C[l]) >= targetLen*hd {
			c.C[l] = c.C[l][:targetLen*hd]
		}
		if l < len(c.Craw) && len(c.Craw[l]) >= targetLen*hd {
			c.Craw[l] = c.Craw[l][:targetLen*hd]
		}
		if l < len(c.IndexK) && len(c.IndexK[l]) >= targetLen*idxStride {
			c.IndexK[l] = c.IndexK[l][:targetLen*idxStride]
		}
		if l < len(c.IndexKraw) && len(c.IndexKraw[l]) >= targetLen*idxStride {
			c.IndexKraw[l] = c.IndexKraw[l][:targetLen*idxStride]
		}
		if l < len(c.IndexKComp) {
			c.IndexKComp[l] = nil
		}
	}
}

func (c *msa2KVCache) evict(cfg Config, from, end int) {
	if c == nil {
		return
	}
	hd := cfg.HeadDim
	idxStride := cfg.IndexHeadDim
	for l := range c.C {
		c.C[l] = evictRows(c.C[l], from, end, hd)
		c.Craw[l] = evictRows(c.Craw[l], from, end, hd)
		c.IndexK[l] = evictRows(c.IndexK[l], from, end, idxStride)
		c.IndexKraw[l] = evictRows(c.IndexKraw[l], from, end, idxStride)
		c.IndexKComp[l] = nil
	}
}

func (c *msa2KVCache) rerotateSurvivor(cfg Config, pos int) {
	if c == nil {
		return
	}
	rot := cfg.rotaryDim()
	hd := cfg.HeadDim
	idxStride := cfg.IndexHeadDim
	for l := range c.C {
		if len(c.Craw[l]) == 0 {
			continue
		}
		cos, sin := ropeRowForLayer(cfg, l, pos)
		off := pos * hd
		dst := c.C[l][off : off+hd]
		copy(dst, c.Craw[l][off:off+hd])
		applyRopeRow(dst[:rot], cos, sin)

		if len(c.IndexKraw[l]) > 0 {
			ioff := pos * idxStride
			idst := c.IndexK[l][ioff : ioff+idxStride]
			copy(idst, c.IndexKraw[l][ioff:ioff+idxStride])
			applyRopeRow(idst[:rot], cos, sin)
		}
	}
}

func (s *Session) requireMiniMaxM4Session() {
	if s.Quant || s.Q4 || s.Q4K || s.Metal || s.MetalQ4K || s.PrecisionPolicy != nil {
		panic("model: MiniMax-M4 MSA2 Session: unsupported resident-quant/Metal mode")
	}
	if s.Cache.msa2 == nil {
		s.Cache.msa2 = newMSA2KVCache(s.M.Cfg)
	}
}

func (s *Session) tokenHiddenMiniMaxM4(id, pos int) []float32 {
	m, cfg := s.M, s.M.Cfg
	H := cfg.HiddenSize
	eps := float32(cfg.RMSNormEps)
	lookahead := cfg.msa2LookaheadLayers()
	embed := m.embedRows()
	x := append([]float32(nil), embed[id*H:(id+1)*H]...)
	scaleEmbedInPlace(x, cfg)
	mat := residentKernel{m}

	for l := 0; l < cfg.NumLayers; l++ {
		layer := l
		cos, sin := ropeRowForLayer(cfg, l, pos)
		attnNorm := m.attentionNorms(layer)
		xn := normCfg(x, attnNorm.pre, attnNorm.preBias, eps, cfg)

		idxInput := xn
		if lookahead > 0 && layer >= lookahead && len(s.Cache.msa2.Lookahead[layer-lookahead]) == H {
			idxInput = normCfg(s.Cache.msa2.Lookahead[layer-lookahead], attnNorm.pre, attnNorm.preBias, eps, cfg)
		}

		attnOut, ok := m.minimaxM4Step(s.Cache.msa2, layer, pos, xn, idxInput, cos, sin, s.Backend)
		if !ok {
			panic("model: minimax_m4 MSA2 session step failed")
		}
		for i := 0; i < H; i++ {
			x[i] += attnOut[i]
		}
		s.Cache.msa2.Lookahead[layer] = append(s.Cache.msa2.Lookahead[layer][:0], x...)

		mlpBody := func(mn []float32) []float32 {
			return m.ffnForLayer(layer).apply(m, layer, mat.prep(mn), mat)
		}
		composeSublayer(cfg.BlockTopology, x, m.mlpNorms(layer), eps, cfg, mlpBody)
	}
	s.Cache.appendPosition(pos, id)
	return m.finalNorm(x)
}

func (m *Model) minimaxM4Step(msa2 *msa2KVCache, layer, pos int, xn, idxInput, cos, sin []float32, backend any) ([]float32, bool) {
	cfg := m.Cfg
	H, hd := cfg.HiddenSize, cfg.HeadDim
	nH := cfg.NumHeads
	rot := cfg.rotaryDim()
	vDim := cfg.msa2ValueDim()
	if msa2 == nil || len(xn) != H || len(idxInput) != H {
		return nil, false
	}
	p := func(s string) string { return layerName(layer, s) }
	kvWeight := m.minimaxM4KVProjName(layer)

	q := m.residentMatRows(p("self_attn.q_proj.weight"), xn, nH*hd, H)
	c := m.residentMatRows(kvWeight, xn, hd, H)
	m.applyLayerQKNorm(layer, q, c)
	craw := append([]float32(nil), c...)
	ropeRowQKInto(q, c, cos, sin, hd, nH, 1)
	msa2.C[layer] = append(msa2.C[layer], c...)
	msa2.Craw[layer] = append(msa2.Craw[layer], craw...)

	if !m.minimaxM4IndexerAppendKey(msa2, layer, pos, idxInput, cos, sin) {
		return nil, false
	}
	admitted, ok := m.minimaxM4SelectCachedKeys(msa2, layer, pos, idxInput, cos, sin, backend)
	if !ok {
		return nil, false
	}

	scale := cfg.attnScale()
	attnOut := make([]float32, nH*vDim)
	if cudaBackend, isCUDA := backend.(msa2CUDABackend); isCUDA && cudaBackend != nil {
		if cudaOut, err := cudaBackend.MSA2SparseMQAAttn(q, msa2.C[layer], admitted, nH, hd, rot, vDim, scale); err == nil {
			out := m.residentMatRows(p("self_attn.o_proj.weight"), cudaOut, H, nH*vDim)
			m.addBiasIfPresent(out, p("self_attn.o_proj.bias"))
			return out, true
		}
	}

	for h := 0; h < nH; h++ {
		qh := q[h*hd : (h+1)*hd]
		scores := make([]float32, len(admitted))
		for i, kp := range admitted {
			kh := msa2.C[layer][kp*hd : (kp+1)*hd]
			scores[i] = dot(qh, kh) * scale
		}
		softmaxInPlace(scores)
		o := attnOut[h*vDim : (h+1)*vDim]
		for i, kp := range admitted {
			vh := msa2.C[layer][kp*hd+rot : kp*hd+rot+vDim]
			saxpy(o, vh, scores[i])
		}
	}
	out := m.residentMatRows(p("self_attn.o_proj.weight"), attnOut, H, nH*vDim)
	m.addBiasIfPresent(out, p("self_attn.o_proj.bias"))
	return out, true
}

type msa2CUDABackend interface {
	MSA2SparseMQAAttn(q, sharedKV []float32, admitted []int, nHeads, headDim, rotaryDim, vDim int, scale float32) ([]float32, error)
}

func (m *Model) minimaxM4IndexerAppendKey(msa2 *msa2KVCache, layer, pos int, idxInput, cos, sin []float32) bool {
	cfg := m.Cfg
	H := cfg.HiddenSize
	idxDim := cfg.IndexHeadDim
	rot := cfg.rotaryDim()
	eps := float32(cfg.RMSNormEps)
	compress := cfg.msa2CompressFactor()
	ip := func(s string) string { return layerName(layer, "self_attn.indexer."+s) }
	kf := m.residentMatRows(ip("k_proj.weight"), idxInput, idxDim, H)
	applyRMSNormInPlaceCfg(kf, m.tensor(ip("k_norm.weight")), eps, cfg)
	kraw := append([]float32(nil), kf...)
	applyRopeRow(kf[:rot], cos, sin)
	msa2.IndexK[layer] = append(msa2.IndexK[layer], kf...)
	msa2.IndexKraw[layer] = append(msa2.IndexKraw[layer], kraw...)
	if len(msa2.IndexK[layer]) != (pos+1)*idxDim || len(msa2.IndexKraw[layer]) != (pos+1)*idxDim {
		return false
	}
	if (pos+1)%compress == 0 {
		qHat := m.minimaxM4PoolQuery(layer)
		start := pos + 1 - compress
		winKeys := make([][]float32, compress)
		for i := 0; i < compress; i++ {
			off := (start + i) * idxDim
			winKeys[i] = msa2.IndexK[layer][off : off+idxDim]
		}
		comp := msa2CompressWindow(winKeys, qHat, idxDim)
		msa2.IndexKComp[layer] = append(msa2.IndexKComp[layer], comp...)
	}
	return true
}

func (m *Model) minimaxM4SelectCachedKeys(msa2 *msa2KVCache, layer, pos int, idxInput, cos, sin []float32, _ any) ([]int, bool) {
	cfg := m.Cfg
	H := cfg.HiddenSize
	nIdx := cfg.IndexNHeads
	idxDim := cfg.IndexHeadDim
	rot := cfg.rotaryDim()
	eps := float32(cfg.RMSNormEps)
	blockSize := cfg.IndexBlockSize
	compress := cfg.msa2CompressFactor()
	ip := func(s string) string { return layerName(layer, "self_attn.indexer."+s) }
	qNorm := m.tensor(ip("q_norm.weight"))
	qHat := m.minimaxM4PoolQuery(layer)

	qf := m.residentMatRows(ip("q_proj.weight"), idxInput, nIdx*idxDim, H)
	idxQ := make([][]float32, nIdx)
	for h := 0; h < nIdx; h++ {
		head := qf[h*idxDim : (h+1)*idxDim]
		applyRMSNormInPlaceCfg(head, qNorm, eps, cfg)
		applyRopeRow(head[:rot], cos, sin)
		idxQ[h] = head
	}

	nKeys := pos + 1
	nFullWin := nKeys / compress
	nWin := (nKeys + compress - 1) / compress
	// Rebuild completed windows if IndexKComp was cleared (e.g. after Evict).
	if len(msa2.IndexKComp[layer]) < nFullWin*idxDim {
		msa2.IndexKComp[layer] = msa2.IndexKComp[layer][:0]
		for w := 0; w < nFullWin; w++ {
			winKeys := make([][]float32, compress)
			for i := 0; i < compress; i++ {
				off := (w*compress + i) * idxDim
				winKeys[i] = msa2.IndexK[layer][off : off+idxDim]
			}
			msa2.IndexKComp[layer] = append(msa2.IndexKComp[layer], msa2CompressWindow(winKeys, qHat, idxDim)...)
		}
	}

	scale := float64(1.0 / math.Sqrt(float64(idxDim)))
	blockScores := make(map[int]float64, nKeys/blockSize+1)
	for w := 0; w < nWin; w++ {
		var ck []float32
		if w < nFullWin {
			ck = msa2.IndexKComp[layer][w*idxDim : (w+1)*idxDim]
		} else {
			start := w * compress
			rem := nKeys - start
			winKeys := make([][]float32, rem)
			for i := 0; i < rem; i++ {
				off := (start + i) * idxDim
				winKeys[i] = msa2.IndexK[layer][off : off+idxDim]
			}
			ck = msa2CompressWindow(winKeys, qHat, idxDim)
		}
		b := (w * compress) / blockSize
		for h := 0; h < nIdx; h++ {
			sc := float64(dot(idxQ[h], ck)) * scale
			if cur, ok := blockScores[b]; !ok || sc > cur {
				blockScores[b] = sc
			}
		}
	}

	blocks := msa2SelectBlocks(blockScores, pos, blockSize, cfg.IndexTopKBlocks, cfg.IndexLocalBlocks, cfg.IndexInitBlocks)
	msa2.prefetchSelectedBlocks(layer, blocks)
	keyPos := iotaInts(nKeys)
	return msaSelectedKeyPositions(keyPos, pos, blockSize, blocks)
}
