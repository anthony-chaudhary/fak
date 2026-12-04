package model

// KVCache is the first-class, kernel-OWNED attention state. This is the object the
// whole fusion is about: because it lives in the Go kernel's address space (not
// behind an HTTP boundary in a vLLM process), the context-MMU can EVICT a poisoned
// token span from it (so the model physically cannot attend to that span), and the
// vDSO can reuse a cached prefix — real operations on real K/V tensors, not
// metaphors. Each layer holds K and V as flat row-major [pos * (NumKVHeads*HeadDim)]
// slices; pos[] records each entry's absolute RoPE position so eviction can compact
// the cache and relabel subsequent positions to equal a run that never saw the span.
type KVCache struct {
	cfg     Config
	K       [][]float32 // [layer] -> flat, NumKVHeads*HeadDim per cached position (post-RoPE)
	Kraw    [][]float32 // [layer] -> the SAME entries pre-RoPE, so a span can be repositioned
	V       [][]float32
	pos     []int // absolute position of each cached entry (shared across layers)
	lineage tokenLineage
	linear  *linearAttnCache
	glm     *glmDsaKVCache
	msa     *minimaxKVCache // MiniMax-M3 lightning-indexer key cache (sparse layers only)
	msa2    *msa2KVCache    // MiniMax-M4 MSA2 shared-KV + compressed indexer key cache

	// prec is the realized storage tier of the two ATTENDED rows (post-RoPE K, V).
	// Its zero value is KVPrecisionFP32, which keeps K/V as the f32 [][]float32 above
	// and is byte-for-byte the historical cache. KVPrecisionQ8_0 instead stores K and
	// V packed in kQ8/vQ8 (int8 codes + f32 per-32-block scale) and leaves Kraw f32,
	// matching the compute.KVPrecisionQ8 planner tier and keeping Evict's pre-RoPE
	// re-positioning exact. It is fixed at construction and never mutated, so no
	// append/evict path can observe a half-converted cache.
	prec KVPrecision
	// kQ8/vQ8 are the packed K (post-RoPE) and V row-sets when prec is KVPrecisionQ8_0.
	// They are nil on the f32 path; kQ8... fields are indexed by layer.
	kQ8 []kvPackedRow
	vQ8 []kvPackedRow

	// mutGen counts every NON-append mutation of the token rows: Truncate, Evict's
	// compaction and survivor re-RoPE, tree compaction, RestoreSpan and precision
	// conversion. Appends never bump it, so a device mirror keyed on (this cache's
	// identity, mutGen, mirrored row count) stays valid across appends and is
	// invalidated in O(1) by anything that rewrites or removes rows it already holds.
	mutGen uint64
}

// bumpMutation records a non-append row mutation (see mutGen).
func (c *KVCache) bumpMutation() {
	if c != nil {
		c.mutGen++
	}
}

// mutationGeneration reports the non-append mutation counter; 0 for a nil cache.
func (c *KVCache) mutationGeneration() uint64 {
	if c == nil {
		return 0
	}
	return c.mutGen
}

// NewKVCache allocates an empty cache for a model. Kraw (pre-RoPE K) is kept so that
// eviction can re-derive a survivor's post-RoPE K at its new position in a SINGLE
// rotation (bit-exact to a fresh prefill), rather than composing two rotations
// (which is mathematically equal but drifts ~1e-6 — enough to flip a greedy token).
func NewKVCache(cfg Config) *KVCache {
	return NewKVCacheWithPrecision(cfg, KVPrecisionFP32)
}

// NewKVCacheWithPrecision allocates an empty cache whose attended K/V rows are stored
// at prec. KVPrecisionFP32 (and the empty string, the caller-facing "unset") is the
// historical f32 layout, byte-for-byte. KVPrecisionQ8_0 realizes the dense mixed
// layout the compute.KVPrecisionQ8 planner tier charges: Kraw stays f32, post-RoPE K
// and V are packed q8_0. See kvcache_q8.go for why.
func NewKVCacheWithPrecision(cfg Config, prec KVPrecision) *KVCache {
	return newKVCacheWithLinearInitializer(cfg, prec, newLinearAttnCache)
}

// newKVCacheWithLinearInitializer keeps precision and auxiliary cache construction
// canonical while allowing validated host restore to defer recurrent payloads.
// The initializer receives the unchanged model geometry at the original field order.
func newKVCacheWithLinearInitializer(cfg Config, prec KVPrecision, initLinear func(Config) *linearAttnCache) *KVCache {
	if prec == "" {
		prec = KVPrecisionFP32
	}
	c := &KVCache{
		cfg:    cfg,
		K:      make([][]float32, cfg.NumLayers),
		Kraw:   make([][]float32, cfg.NumLayers),
		V:      make([][]float32, cfg.NumLayers),
		prec:   prec,
		linear: initLinear(cfg),
		glm:    newGLMDsaKVCache(cfg),
		msa:    newMinimaxKVCache(cfg),
		msa2:   newMSA2KVCache(cfg),
	}
	if c.quantized() {
		c.kQ8 = make([]kvPackedRow, cfg.NumLayers)
		c.vQ8 = make([]kvPackedRow, cfg.NumLayers)
		for l := 0; l < cfg.NumLayers; l++ {
			c.kQ8[l].width = c.kvStride()
			c.vQ8[l].width = c.kvStride()
		}
	}
	return c
}

// Precision reports this cache's realized KV storage tier.
func (c *KVCache) Precision() KVPrecision {
	if c == nil {
		return KVPrecisionFP32
	}
	return c.prec
}

// quantized reports whether this cache stores the attended K/V rows as packed q8_0.
// False (the default, and for the nil cache) means the historical f32 rows.
func (c *KVCache) quantized() bool {
	return c != nil && c.prec == KVPrecisionQ8_0
}

// Len is the number of cached positions.
func (c *KVCache) Len() int { return len(c.pos) }

// kvStride is the per-position width of one layer's K (and V) row.
func (c *KVCache) kvStride() int { return c.cfg.NumKVHeads * c.cfg.HeadDim }

// RecurrentEvictUnsupportedError is the typed verdict KVCache.Evict / TryEvict / CanEvict
// return for a hybrid Gated-DeltaNet (Qwen3.5/3.6) cache. The linear-attention layers hold
// an ACCUMULATED recurrent state (and a short-conv window), not a per-token K/V row, so a
// middle span has no rows to compact and no checkpoint/journal to replay the deletion from.
// Quarantining a span out of such a state is therefore a formally UNSUPPORTED operation
// under the current cache. The verdict fails CLOSED — the cache is left byte-for-byte
// unchanged — rather than silently dropping the softmax-KV rows of the full-attention
// layers while leaving the poison fused into the recurrence (a quarantine that did not
// quarantine). A caller that must quarantine a hybrid session rebuilds from a clean prefix
// (re-prefill the survivor span) instead of evicting in place.
type RecurrentEvictUnsupportedError struct {
	// Layers are the linear-attention (recurrent) layer indices whose state blocks eviction.
	Layers []int
}

// Error reports that KVCache.Evict cannot quarantine a hybrid Gated-DeltaNet cache, naming the recurrent layers and advising a rebuild from a clean prefix.
func (e *RecurrentEvictUnsupportedError) Error() string {
	return "model: KVCache.Evict does not support Gated-DeltaNet recurrent state " +
		"(hybrid linear-attention layers " + itoaSlice(e.Layers) + " hold an accumulated " +
		"recurrence with no per-token journal); rebuild from a clean prefix instead"
}

// CanEvict reports whether this cache supports span eviction. It returns nil for an
// ordinary softmax-KV cache (and for the GLM-MoE-DSA cache, which compacts its DSA state)
// and a typed *RecurrentEvictUnsupportedError for a hybrid Gated-DeltaNet cache. It is the
// witnessable verdict callers consult BEFORE Evict so a recurrent model surfaces a typed
// limitation at the boundary instead of crashing inside the package.
func (c *KVCache) CanEvict() error {
	if c.linear != nil {
		return &RecurrentEvictUnsupportedError{Layers: c.linear.recurrentLayers()}
	}
	return nil
}

// Evict removes a contiguous span [from, from+n) of cached positions from EVERY
// layer and compacts the survivors so the cache is byte-for-byte what it would be
// if the span had NEVER been seen. This is the KV-level quarantine primitive.
//
// The subtlety the adversarial review caught: a survivor that came AFTER the evicted
// span had its K rotated by RoPE at its ORIGINAL absolute position; after compaction
// it sits at a lower position, so its cached K must be RE-ROTATED by the position
// delta. RoPE is linear in position (angle = pos·inv_freq), so re-rotating a K vector
// from old position p to new position p' is exactly applying RoPE of (p'-p). Without
// this, end-span eviction passes by luck but MIDDLE-span eviction is silently wrong.
// (V is not rotated, so it never needs fixing.) Returns positions removed.
//
// Evict is the convenience form for the softmax-KV / GLM-DSA paths whose eviction is
// always supported. For a hybrid Gated-DeltaNet cache it panics the typed
// *RecurrentEvictUnsupportedError (a loud boundary for an unchecked caller); a caller that
// can encounter a hybrid cache uses TryEvict (or CanEvict) to handle the verdict instead.
func (c *KVCache) Evict(from, n int) int {
	removed, err := c.TryEvict(from, n)
	if err != nil {
		panic(err)
	}
	return removed
}

// TryEvict is Evict with the unsupported verdict surfaced as a typed error rather than
// panicked. It returns (0, *RecurrentEvictUnsupportedError) for a hybrid recurrent cache,
// leaving the cache unchanged (fail-closed), and (removed, nil) otherwise.
func (c *KVCache) TryEvict(from, n int) (int, error) {
	if err := c.CanEvict(); err != nil {
		return 0, err
	}
	return c.evictSupported(from, n), nil
}

// evictSupported performs the actual span compaction for caches whose eviction is
// supported (ordinary softmax-KV and GLM-MoE-DSA). CanEvict has already cleared the
// hybrid-recurrent boundary by the time this runs.
func (c *KVCache) evictSupported(from, n int) int {
	if from < 0 || n <= 0 || from >= len(c.pos) {
		return 0
	}
	end := len(c.pos)
	if n < len(c.pos)-from {
		end = from + n
	}
	if c.cfg.usesMLAMoELayout() {
		return c.evictGLMDsa(from, end)
	}
	if c.cfg.isMiniMaxM4() {
		return c.evictMSA2(from, end)
	}
	w := c.kvStride()
	hd, nKV := c.cfg.HeadDim, c.cfg.NumKVHeads
	for l := 0; l < c.cfg.NumLayers; l++ {
		c.Kraw[l] = append(c.Kraw[l][:from*w], c.Kraw[l][end*w:]...)
		if c.quantized() {
			c.kQ8[l].dropSpan(from, end)
			c.vQ8[l].dropSpan(from, end)
			continue
		}
		c.K[l] = append(c.K[l][:from*w], c.K[l][end*w:]...)
		c.V[l] = append(c.V[l][:from*w], c.V[l][end*w:]...)
	}
	// MiniMax-M3 MSA keeps its main K/V in the rows just compacted; the per-layer
	// lightning-indexer key cache is compacted in lock-step and re-RoPEd below.
	if c.msa != nil {
		c.msa.evict(c.cfg, from, end)
	}
	// c.pos still holds each survivor's ORIGINAL absolute position; its new position
	// is its new index i. Where they differ, re-derive K[i] from the PRE-RoPE Kraw[i]
	// in one rotation at position i — bit-exact to a prefill that never saw the span.
	return c.compactPositions(from, end, func(i int) {
		for l := 0; l < c.cfg.NumLayers; l++ {
			if c.cfg.Alibi {
				c.rewriteKRow(l, i, c.Kraw[l][i*w:(i+1)*w])
				continue
			}
			cos, sin := ropeRowForLayer(c.cfg, l, i)
			row := make([]float32, w)
			for h := 0; h < nKV; h++ {
				dst := row[h*hd : (h+1)*hd]
				copy(dst, c.Kraw[l][i*w+h*hd:i*w+(h+1)*hd]) // raw (pre-RoPE)
				applyRopeRow(dst, cos, sin)                 // single rotation at new pos
			}
			c.rewriteKRow(l, i, row)
		}
		c.msa.rerotateSurvivor(c.cfg, i) // nil-safe: re-RoPE the survivor's index key
	})
}

func (c *KVCache) evictGLMDsa(from, end int) int {
	if c.glm != nil {
		c.glm.evict(c.cfg, from, end)
	}
	return c.compactPositions(from, end, func(i int) {
		if c.glm != nil {
			c.glm.rerotateSurvivor(c.cfg, i)
		}
	})
}

func (c *KVCache) evictMSA2(from, end int) int {
	if c.msa2 != nil {
		c.msa2.evict(c.cfg, from, end)
	}
	return c.compactPositions(from, end, func(i int) {
		if c.msa2 != nil {
			c.msa2.rerotateSurvivor(c.cfg, i)
		}
	})
}

// compactPositions removes the evicted [from,end) span from c.pos and renumbers every
// surviving position to its new index i, calling onMoved(i) for each survivor whose
// index actually changed (so its RoPE/position-dependent state can be re-derived at
// its new index) before stamping c.pos[i] = i. Shared by evictSupported and
// evictGLMDsa so the position-compaction bookkeeping can never drift between the two
// eviction paths; onMoved carries the one part that legitimately differs (the
// per-cache-family re-derivation). Returns the count removed (end - from).
func (c *KVCache) compactPositions(from, end int, onMoved func(i int)) int {
	c.bumpMutation()
	residentLen := len(c.pos)
	c.lineage.evict(from, end, residentLen)
	c.pos = append(c.pos[:from], c.pos[end:]...)
	for i := range c.pos {
		if c.pos[i] != i {
			onMoved(i)
		}
		c.pos[i] = i
	}
	return end - from
}

// Clone deep-copies the cache so a computed prefix can be REUSED across sessions —
// the vDSO payoff: a shared system-prompt / tool-result prefix's K/V is computed once
// and spliced into the next session, skipping its prefill entirely. Because the copy
// is exact, the reusing session is bit-identical to one that prefilled the prefix.
func (c *KVCache) Clone() *KVCache {
	return c.CloneWithReserve(0)
}

// CloneWithReserve is Clone plus spare per-layer capacity for extra future positions.
// Fleet serving knows the planned decode/result tail length; reserving it here avoids
// re-copying the already-cloned prefix on the first append and on later growth steps.
func (c *KVCache) CloneWithReserve(extraPositions int) *KVCache {
	if extraPositions < 0 {
		extraPositions = 0
	}
	extraFloats := extraPositions * c.kvStride()
	n := &KVCache{
		cfg:     c.cfg,
		K:       make([][]float32, len(c.K)),
		Kraw:    make([][]float32, len(c.Kraw)),
		V:       make([][]float32, len(c.V)),
		prec:    c.prec,
		pos:     cloneIntsWithReserve(c.pos, extraPositions),
		lineage: c.lineage.clone(extraPositions),
		linear:  c.linear.clone(),
		mutGen:  c.mutGen,
	}
	if c.quantized() {
		n.kQ8 = make([]kvPackedRow, len(c.kQ8))
		n.vQ8 = make([]kvPackedRow, len(c.vQ8))
		for l := range c.kQ8 {
			reserve := extraPositions
			if !c.reserveTokenKVLayer(l) {
				reserve = 0
			}
			n.kQ8[l] = *clonePacked(&c.kQ8[l], reserve)
			n.vQ8[l] = *clonePacked(&c.vQ8[l], reserve)
		}
	}
	if c.glm != nil {
		n.glm = c.glm.cloneWithReserve(c.cfg, extraPositions)
	}
	if c.msa != nil {
		n.msa = c.msa.cloneWithReserve(c.cfg, extraPositions)
	}
	if c.msa2 != nil {
		n.msa2 = c.msa2.cloneWithReserve(c.cfg, extraPositions)
	}
	for l := range c.K {
		reserve := extraFloats
		if !c.reserveTokenKVLayer(l) {
			reserve = 0
		}
		n.Kraw[l] = cloneFloat32WithReserve(c.Kraw[l], reserve)
		if c.quantized() {
			continue
		}
		n.K[l] = cloneFloat32WithReserve(c.K[l], reserve)
		n.V[l] = cloneFloat32WithReserve(c.V[l], reserve)
	}
	return n
}

// Reserve grows this cache's spare capacity for extra future positions while preserving
// its exact current contents. It does not change Len().
func (c *KVCache) Reserve(extraPositions int) {
	if extraPositions <= 0 {
		return
	}
	extraFloats := extraPositions * c.kvStride()
	c.pos = reserveInts(c.pos, extraPositions)
	c.lineage.reserve(extraPositions)
	for l := range c.K {
		if !c.reserveTokenKVLayer(l) {
			continue
		}
		c.Kraw[l] = reserveFloat32(c.Kraw[l], extraFloats)
		if c.quantized() {
			c.kQ8[l].reserve(extraPositions)
			c.vQ8[l].reserve(extraPositions)
			continue
		}
		c.K[l] = reserveFloat32(c.K[l], extraFloats)
		c.V[l] = reserveFloat32(c.V[l], extraFloats)
	}
	if c.glm != nil {
		c.glm.reserve(c.cfg, extraPositions)
	}
	if c.msa != nil {
		c.msa.reserve(c.cfg, extraPositions)
	}
	if c.msa2 != nil {
		c.msa2.reserve(c.cfg, extraPositions)
	}
}

// reserveTokenKVLayer reports whether future token-indexed K/Kraw/V rows can be
// appended at layer. Hybrid recurrent layers hold fixed state instead, so empty
// token-KV planes stay empty. Pre-existing rows are conservatively preserved and
// reserved as an impossible-state fallback rather than silently dropping data.
func (c *KVCache) reserveTokenKVLayer(layer int) bool {
	if !c.cfg.IsQwen35Hybrid() || !c.cfg.isLinearAttnLayer(layer) {
		return true
	}
	return len(c.K[layer]) > 0 || len(c.Kraw[layer]) > 0 || len(c.V[layer]) > 0
}

func cloneFloat32WithReserve(src []float32, extra int) []float32 {
	// Preserve absent planes when no capacity was requested. Snapshots must not
	// turn a hybrid layer's nil token-KV state into a present empty slice.
	if src == nil && extra == 0 {
		return nil
	}
	dst := make([]float32, len(src), len(src)+extra)
	copy(dst, src)
	return dst
}

func cloneIntsWithReserve(src []int, extra int) []int {
	dst := make([]int, len(src), len(src)+extra)
	copy(dst, src)
	return dst
}

func reserveFloat32(src []float32, extra int) []float32 {
	if cap(src) >= len(src)+extra {
		return src
	}
	dst := make([]float32, len(src), len(src)+extra)
	copy(dst, src)
	return dst
}

func reserveInts(src []int, extra int) []int {
	if cap(src) >= len(src)+extra {
		return src
	}
	dst := make([]int, len(src), len(src)+extra)
	copy(dst, src)
	return dst
}

func cloneFloat64WithReserve(src []float64, extra int) []float64 {
	dst := make([]float64, len(src), len(src)+extra)
	copy(dst, src)
	return dst
}

func reserveFloat64(src []float64, extra int) []float64 {
	if cap(src) >= len(src)+extra {
		return src
	}
	dst := make([]float64, len(src), len(src)+extra)
	copy(dst, src)
	return dst
}

// Truncate rolls back the KV cache to keep at most targetLen tokens.
// This is an O(1) slice-header pointer adjustment without memory copying,
// used by speculative decoding / Context MMU to roll back uncommitted speculative branches.
func (c *KVCache) Truncate(targetLen int) {
	if c == nil || targetLen >= len(c.pos) || targetLen < 0 {
		return
	}
	c.bumpMutation()
	w := c.kvStride()
	for l := 0; l < c.cfg.NumLayers; l++ {
		if c.quantized() {
			if l < len(c.kQ8) {
				c.kQ8[l].truncate(targetLen)
			}
			if l < len(c.vQ8) {
				c.vQ8[l].truncate(targetLen)
			}
		} else {
			if l < len(c.K) && len(c.K[l]) >= targetLen*w {
				c.K[l] = c.K[l][:targetLen*w]
			}
			if l < len(c.V) && len(c.V[l]) >= targetLen*w {
				c.V[l] = c.V[l][:targetLen*w]
			}
		}
		if l < len(c.Kraw) && len(c.Kraw[l]) >= targetLen*w {
			c.Kraw[l] = c.Kraw[l][:targetLen*w]
		}
	}
	c.glm.truncate(c.cfg, targetLen)
	c.msa.truncate(c.cfg, targetLen)
	c.msa2.truncate(c.cfg, targetLen)
	c.lineage.evict(targetLen, len(c.pos), len(c.pos))
	c.pos = c.pos[:targetLen]
}
