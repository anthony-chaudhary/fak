package model

import (
	"fmt"
	"strings"
	"sync"

	"github.com/anthony-chaudhary/fak/internal/compute"
)

// MoEFamily identifies the MoE model family bound by MoEExpertBinder.
type MoEFamily string

const (
	MoEFamilyUnknown  MoEFamily = ""
	MoEFamilyQwen3    MoEFamily = "qwen3-moe"
	MoEFamilyDeepSeek MoEFamily = "deepseek"
	MoEFamilyGLM      MoEFamily = "glm-moe"
	MoEFamilyMixtral  MoEFamily = "mixtral"
	MoEFamilyInkling2 MoEFamily = "inkling2"
)

// DetectMoEFamily infers the MoE family from Config metadata.
func DetectMoEFamily(cfg Config) MoEFamily {
	if cfg.GLM5Next {
		return MoEFamilyGLM
	}
	if cfg.DeepSeekV41 != nil {
		return MoEFamilyDeepSeek
	}
	if cfg.Qwen4Exp != nil {
		return MoEFamilyQwen3
	}

	var parts []string
	if cfg.ModelType != "" {
		parts = append(parts, strings.ToLower(cfg.ModelType))
	}
	if cfg.Name != "" {
		parts = append(parts, strings.ToLower(cfg.Name))
	}
	for _, arch := range cfg.Architectures {
		if arch != "" {
			parts = append(parts, strings.ToLower(arch))
		}
	}
	joined := strings.Join(parts, " ")

	switch {
	case strings.Contains(joined, "qwen3") || strings.Contains(joined, "qwen4"):
		return MoEFamilyQwen3
	case strings.Contains(joined, "deepseek"):
		return MoEFamilyDeepSeek
	case strings.Contains(joined, "glm"):
		return MoEFamilyGLM
	case strings.Contains(joined, "mixtral"):
		return MoEFamilyMixtral
	case strings.Contains(joined, "inkling"):
		return MoEFamilyInkling2
	default:
		return MoEFamilyUnknown
	}
}

// MoELayerIndices returns the ascending transformer layer indices that carry
// routed MoE experts for cfg.
func MoELayerIndices(cfg Config) []int {
	if !cfg.IsMoE() || cfg.NumLayers <= 0 {
		return nil
	}
	if len(cfg.MoELayerSchedule) == cfg.NumLayers {
		var out []int
		for l, active := range cfg.MoELayerSchedule {
			if active != 0 {
				out = append(out, l)
			}
		}
		return out
	}

	firstMoE := cfg.FirstKDenseReplace
	if firstMoE < 0 {
		firstMoE = 0
	}
	freq := cfg.MoELayerFreq
	if freq <= 0 {
		freq = 1
	}

	out := make([]int, 0, cfg.NumLayers)
	for l := firstMoE; l < cfg.NumLayers; l++ {
		if (l-firstMoE)%freq == 0 {
			out = append(out, l)
		}
	}
	return out
}

// MoEExpertBinderConfig configures a model-agnostic MoEExpertBinder over a
// compute.ExpertPtrHAL and dynamic VRAM/HostRAM sizing budget.
type MoEExpertBinderConfig struct {
	Model               Config
	Family              MoEFamily
	HAL                 compute.ExpertPtrHAL
	TotalVRAMBytes      int64
	DenseBytes          int64
	ReserveBytes        int64
	HeadroomRatio       float64
	ExpertBytes         int64
	FullLayers          int
	AdmitThreshold      int
	EnableTier3Overflow bool
	Tier3RAMSlots       int
}

// MoEExpertBinderSizing reports the computed VRAM and mapped-host memory
// breakdown for an MoEExpertBinder.
type MoEExpertBinderSizing struct {
	Family               MoEFamily
	NumMoELayers         int
	NumExperts           int
	ExpertBytes          int64
	AvailableVRAMBytes   int64
	FullLayers           int
	LRULayers            int
	ResidentPerLayer     int
	FullLayerBytes       int64
	TotalFullVRAMBytes   int64
	TotalLRUVRAMBytes    int64
	TotalMappedHostBytes int64
	AllResident          bool
}

// MoEExpertBinderStats holds cumulative hit, miss, refill, and blocked-eviction
// counters for an MoEExpertBinder or a single layer.
type MoEExpertBinderStats struct {
	Hits            int64
	Misses          int64
	Refills         int64
	EvictionBlocked int64
}

type moeLayerBinding struct {
	mu          sync.Mutex
	modelLayer  int
	moeOrdinal  int
	pool        *compute.ExpertSlotPool
	mirror      *moePoolMirror
	pins        *compute.ExpertSlotPinTable
	tier3       *compute.ExpertTier3Coordinator
	tbl         *compute.ExpertPtrHALTable
	mappedAddrs []compute.ExpertSlotAddr
	vramAddrs   []compute.ExpertSlotAddr
	entries     []compute.ExpertSlotAddr
	bound       bool
}

// MoEExpertBinder wires model-level MoE topology (Qwen3-MoE, DeepSeek, GLM-MoE,
// Mixtral) to compute.MultiLayerExpertSlotPool and compute.ExpertPtrHAL,
// performing pre-GEMV LRU refills and indirect pointer-table patches before
// expert MatVec dispatch.
type MoEExpertBinder struct {
	family      MoEFamily
	cfg         Config
	hal         compute.ExpertPtrHAL
	mp          *compute.MultiLayerExpertSlotPool
	sizing      MoEExpertBinderSizing
	expertBytes int64

	refillMu     sync.RWMutex
	refillSource compute.ExpertRefillSource

	moeLayers    []int
	layerToMoE   map[int]int
	layerBinding []*moeLayerBinding

	closeMu sync.RWMutex
	closed  bool
}

// NewMoEExpertBinder validates cfg, computes dynamic VRAM/HostRAM sizing, and
// initializes per-layer LRU tracking over compute.MultiLayerExpertSlotPool.
func NewMoEExpertBinder(cfg MoEExpertBinderConfig) (*MoEExpertBinder, error) {
	if !cfg.Model.IsMoE() {
		return nil, fmt.Errorf("moe_expert_binder: model is not MoE (NumExperts=%d)", cfg.Model.NumExperts)
	}
	if cfg.HAL == nil {
		return nil, fmt.Errorf("moe_expert_binder: nil ExpertPtrHAL")
	}

	family := cfg.Family
	if family == MoEFamilyUnknown {
		family = DetectMoEFamily(cfg.Model)
	}

	moeLayers := MoELayerIndices(cfg.Model)
	if len(moeLayers) == 0 {
		return nil, fmt.Errorf("moe_expert_binder: no MoE layers resolved for NumLayers=%d FirstKDenseReplace=%d", cfg.Model.NumLayers, cfg.Model.FirstKDenseReplace)
	}

	admit := cfg.AdmitThreshold
	if admit <= 0 {
		admit = 1
	}

	sizingCfg := compute.ExpertPoolSizingConfig{
		TotalVRAMBytes: cfg.TotalVRAMBytes,
		DenseBytes:     cfg.DenseBytes,
		ReserveBytes:   cfg.ReserveBytes,
		HeadroomRatio:  cfg.HeadroomRatio,
		NumMoELayers:   len(moeLayers),
		NumExperts:     cfg.Model.NumExperts,
		ExpertBytes:    cfg.ExpertBytes,
		FullLayers:     cfg.FullLayers,
	}
	mp, err := compute.NewMultiLayerExpertSlotPool(sizingCfg, admit)
	if err != nil {
		return nil, fmt.Errorf("moe_expert_binder: %w", err)
	}

	rawSizing := mp.Sizing()
	sizing := MoEExpertBinderSizing{
		Family:               family,
		NumMoELayers:         len(moeLayers),
		NumExperts:           cfg.Model.NumExperts,
		ExpertBytes:          cfg.ExpertBytes,
		AvailableVRAMBytes:   rawSizing.AvailableVRAMBytes,
		FullLayers:           rawSizing.FullLayers,
		LRULayers:            rawSizing.LRULayers,
		ResidentPerLayer:     rawSizing.SlotsPerLayer,
		FullLayerBytes:       rawSizing.FullLayerBytes,
		TotalFullVRAMBytes:   rawSizing.TotalFullVRAMBytes,
		TotalLRUVRAMBytes:    rawSizing.TotalLRUVRAMBytes,
		TotalMappedHostBytes: rawSizing.TotalMappedHostBytes,
		AllResident:          rawSizing.AllResident,
	}

	layerToMoE := make(map[int]int, len(moeLayers))
	bindings := make([]*moeLayerBinding, len(moeLayers))
	for ord, modelLayer := range moeLayers {
		layerToMoE[modelLayer] = ord
		pool := mp.Layer(ord)
		var tier3 *compute.ExpertTier3Coordinator
		if cfg.EnableTier3Overflow || cfg.Tier3RAMSlots > 0 {
			tier3, err = compute.NewExpertTier3Coordinator(cfg.Model.NumExperts, pool.ExpertLimit(), cfg.Tier3RAMSlots, admit)
			if err != nil {
				return nil, fmt.Errorf("moe_expert_binder: layer %d tier3 coordinator: %w", modelLayer, err)
			}
		}
		bindings[ord] = &moeLayerBinding{
			modelLayer: modelLayer,
			moeOrdinal: ord,
			pool:       pool,
			mirror:     newMoePoolMirror(cfg.Model.NumExperts, pool.ExpertLimit(), admit),
			pins:       compute.NewExpertSlotPinTable(pool.ExpertLimit()),
			tier3:      tier3,
		}
	}

	return &MoEExpertBinder{
		family:       family,
		cfg:          cfg.Model,
		hal:          cfg.HAL,
		mp:           mp,
		sizing:       sizing,
		expertBytes:  cfg.ExpertBytes,
		moeLayers:    moeLayers,
		layerToMoE:   layerToMoE,
		layerBinding: bindings,
	}, nil
}

// SetRefillSource configures an optional pluggable compute.ExpertRefillSource
// (UVA/H2D, PCIe P2P, GPUDirect RDMA, or GPUDirect Storage cuFile). Passing nil
// reverts refills to the default ExpertPtrHAL copy path.
func (b *MoEExpertBinder) SetRefillSource(src compute.ExpertRefillSource) {
	b.refillMu.Lock()
	defer b.refillMu.Unlock()
	b.refillSource = src
}

// RefillSource returns the currently configured ExpertRefillSource, or nil if
// the default ExpertPtrHAL copy path is active.
func (b *MoEExpertBinder) RefillSource() compute.ExpertRefillSource {
	b.refillMu.RLock()
	defer b.refillMu.RUnlock()
	return b.refillSource
}

func (b *MoEExpertBinder) copySlotAsync(layer int, dst, src compute.ExpertSlotAddr, nbytes int, stream compute.ExpertRefillStream) error {
	if rs := b.RefillSource(); rs != nil {
		return rs.RefillSlotAsync(layer, dst, src, nbytes, stream)
	}
	return b.hal.CopyExpertSlotAsync(dst, src, nbytes)
}

func (b *MoEExpertBinder) syncStream(stream compute.ExpertRefillStream) error {
	if rs := b.RefillSource(); rs != nil {
		return rs.SyncStream(stream)
	}
	return b.hal.SyncExpertStream()
}

// Family returns the resolved MoEFamily for this binder.
func (b *MoEExpertBinder) Family() MoEFamily {
	return b.family
}

// Sizing returns the computed VRAM and mapped-host sizing breakdown.
func (b *MoEExpertBinder) Sizing() MoEExpertBinderSizing {
	return b.sizing
}

// IsMoELayer reports whether transformer layer is bound as a routed MoE layer.
func (b *MoEExpertBinder) IsMoELayer(layer int) bool {
	_, ok := b.layerToMoE[layer]
	return ok
}

// MoELayers returns a copy of the ascending transformer layer indices managed
// by this binder.
func (b *MoEExpertBinder) MoELayers() []int {
	out := make([]int, len(b.moeLayers))
	copy(out, b.moeLayers)
	return out
}

// LayerResidentCapacity returns the number of VRAM-resident expert slots
// allocated for transformer layer, or 0 if layer is not an MoE layer.
func (b *MoEExpertBinder) LayerResidentCapacity(layer int) int {
	ord, ok := b.layerToMoE[layer]
	if !ok {
		return 0
	}
	return b.layerBinding[ord].pool.ExpertLimit()
}

// BindLayer registers the mapped-host fallback addresses (len == NumExperts)
// and VRAM slot addresses (len >= LayerResidentCapacity(layer)) for layer,
// warm-fills the initial resident experts, and writes the HAL pointer table.
func (b *MoEExpertBinder) BindLayer(layer int, mappedAddrs, vramAddrs []compute.ExpertSlotAddr) error {
	b.closeMu.RLock()
	defer b.closeMu.RUnlock()
	if b.closed {
		return fmt.Errorf("moe_expert_binder: binder is closed")
	}

	lb, err := b.bindingFor(layer)
	if err != nil {
		return err
	}

	numExperts := b.cfg.NumExperts
	if len(mappedAddrs) != numExperts {
		return fmt.Errorf("moe_expert_binder: layer %d mappedAddrs len %d != NumExperts %d", layer, len(mappedAddrs), numExperts)
	}
	limit := lb.pool.ExpertLimit()
	if len(vramAddrs) < limit {
		return fmt.Errorf("moe_expert_binder: layer %d vramAddrs len %d < resident capacity %d", layer, len(vramAddrs), limit)
	}

	lb.mu.Lock()
	defer lb.mu.Unlock()

	if lb.tbl != nil {
		b.hal.FreePtrTable(lb.tbl)
		lb.tbl = nil
	}

	tbl, err := b.hal.AllocPtrTable(numExperts)
	if err != nil {
		return fmt.Errorf("moe_expert_binder: layer %d alloc ptr table: %w", layer, err)
	}

	mCopy := make([]compute.ExpertSlotAddr, numExperts)
	for i := range mappedAddrs {
		mCopy[i] = mappedAddrs[i]
		mCopy[i].Resident = false
	}
	vCopy := make([]compute.ExpertSlotAddr, limit)
	for s := 0; s < limit; s++ {
		vCopy[s] = vramAddrs[s]
		vCopy[s].Resident = true
	}

	entries := make([]compute.ExpertSlotAddr, numExperts)
	copy(entries, mCopy)

	for s := 0; s < limit; s++ {
		if err := b.copySlotAsync(layer, vCopy[s], mCopy[s], int(b.expertBytes), compute.ExpertStreamCompute); err != nil {
			b.hal.FreePtrTable(tbl)
			return fmt.Errorf("moe_expert_binder: layer %d warm-fill slot %d: %w", layer, s, err)
		}
		entries[s] = vCopy[s]
	}
	if limit > 0 {
		if err := b.syncStream(compute.ExpertStreamCompute); err != nil {
			b.hal.FreePtrTable(tbl)
			return fmt.Errorf("moe_expert_binder: layer %d warm-fill sync: %w", layer, err)
		}
	}
	if err := b.hal.WritePtrTable(tbl, entries); err != nil {
		b.hal.FreePtrTable(tbl)
		return fmt.Errorf("moe_expert_binder: layer %d write ptr table: %w", layer, err)
	}

	lb.tbl = tbl
	lb.mappedAddrs = mCopy
	lb.vramAddrs = vCopy
	lb.entries = entries
	lb.bound = true
	return nil
}

// BindLayerTensors is a convenience wrapper around BindLayer that derives
// strided ExpertSlotAddr views from contiguous mapped-host and VRAM tensors.
func (b *MoEExpertBinder) BindLayerTensors(layer int, mappedBacking, vramBacking compute.Tensor) error {
	lb, err := b.bindingFor(layer)
	if err != nil {
		return err
	}
	numExperts := b.cfg.NumExperts
	limit := lb.pool.ExpertLimit()
	eb := int(b.expertBytes)

	mappedAddrs := make([]compute.ExpertSlotAddr, numExperts)
	for e := 0; e < numExperts; e++ {
		mappedAddrs[e] = compute.ExpertSlotAddr{
			Addr:        uint64(0x100000 + e*eb),
			Backing:     mappedBacking,
			OffsetBytes: e * eb,
			Resident:    false,
		}
	}
	vramAddrs := make([]compute.ExpertSlotAddr, limit)
	for s := 0; s < limit; s++ {
		vramAddrs[s] = compute.ExpertSlotAddr{
			Addr:        uint64(0x80000000 + s*eb),
			Backing:     vramBacking,
			OffsetBytes: s * eb,
			Resident:    true,
		}
	}
	return b.BindLayer(layer, mappedAddrs, vramAddrs)
}

// PrepareExpertPtrs records routed expert accesses for layer, copies any
// admitted misses from mapped-host to their evicted VRAM slots, syncs the
// expert stream, and patches the HAL pointer table. It returns the number of
// refills applied.
func (b *MoEExpertBinder) PrepareExpertPtrs(layer int, ids []int32) (int, error) {
	b.closeMu.RLock()
	defer b.closeMu.RUnlock()
	if b.closed {
		return 0, fmt.Errorf("moe_expert_binder: binder is closed")
	}

	lb, err := b.bindingFor(layer)
	if err != nil {
		return 0, err
	}

	lb.mu.Lock()
	defer lb.mu.Unlock()
	return b.prepareLocked(lb, ids, compute.ExpertStreamCompute)
}

// PrefetchNextLayer schedules L+1 expert refills on compute.ExpertStreamPrefetch
// while enforcing the 2-stream slot-pinning contract so in-flight pinned slots
// cannot be evicted.
func (b *MoEExpertBinder) PrefetchNextLayer(layer int, ids []int32) (int, error) {
	b.closeMu.RLock()
	defer b.closeMu.RUnlock()
	if b.closed {
		return 0, fmt.Errorf("moe_expert_binder: binder is closed")
	}

	lb, err := b.bindingFor(layer)
	if err != nil {
		return 0, err
	}

	lb.mu.Lock()
	defer lb.mu.Unlock()
	return b.prepareLocked(lb, ids, compute.ExpertStreamPrefetch)
}

// PinLayerExperts pins the currently resident VRAM slots for ids on
// compute.ExpertStreamCompute and returns the deduplicated pinned slot indices.
func (b *MoEExpertBinder) PinLayerExperts(layer int, ids []int32) ([]int, error) {
	b.closeMu.RLock()
	defer b.closeMu.RUnlock()
	if b.closed {
		return nil, fmt.Errorf("moe_expert_binder: binder is closed")
	}
	lb, err := b.bindingFor(layer)
	if err != nil {
		return nil, err
	}
	lb.mu.Lock()
	defer lb.mu.Unlock()
	if !lb.bound {
		return nil, fmt.Errorf("moe_expert_binder: layer %d is not bound", layer)
	}

	seen := make(map[int]struct{}, len(ids))
	pinned := make([]int, 0, len(ids))
	for _, id := range ids {
		slot := lb.pool.SlotOf(int(id))
		if slot < 0 {
			continue
		}
		if _, ok := seen[slot]; ok {
			continue
		}
		if _, err := lb.pins.Pin(slot, compute.ExpertStreamCompute); err != nil {
			for _, s := range pinned {
				_, _ = lb.pins.Unpin(s, compute.ExpertStreamCompute)
			}
			return nil, err
		}
		seen[slot] = struct{}{}
		pinned = append(pinned, slot)
	}
	return pinned, nil
}

// UnpinLayerSlots releases compute-stream pins acquired by PinLayerExperts.
func (b *MoEExpertBinder) UnpinLayerSlots(layer int, slots []int) error {
	lb, err := b.bindingFor(layer)
	if err != nil {
		return err
	}
	lb.mu.Lock()
	defer lb.mu.Unlock()
	for _, slot := range slots {
		if _, err := lb.pins.Unpin(slot, compute.ExpertStreamCompute); err != nil {
			return err
		}
	}
	return nil
}

// LayerSlotPinRefCount returns the current pin ref-count for slot on layer.
func (b *MoEExpertBinder) LayerSlotPinRefCount(layer, slot int) (int, error) {
	lb, err := b.bindingFor(layer)
	if err != nil {
		return 0, err
	}
	lb.mu.Lock()
	defer lb.mu.Unlock()
	return lb.pins.RefCount(slot), nil
}

// LayerTier3Coordinator returns the optional compute.ExpertTier3Coordinator
// attached to transformer layer, or nil if Tier-3 overflow is disabled.
func (b *MoEExpertBinder) LayerTier3Coordinator(layer int) (*compute.ExpertTier3Coordinator, error) {
	lb, err := b.bindingFor(layer)
	if err != nil {
		return nil, err
	}
	return lb.tier3, nil
}

type moePoolMirror struct {
	numExperts     int
	expertLimit    int
	admitThreshold int
	order          []int
	expertIdx      []int
	slotOwner      []int
	missSeen       []int
}

func newMoePoolMirror(numExperts, expertLimit, admitThreshold int) *moePoolMirror {
	if numExperts < 0 {
		numExperts = 0
	}
	if expertLimit > numExperts {
		expertLimit = numExperts
	}
	if expertLimit < 0 {
		expertLimit = 0
	}
	if admitThreshold < 1 {
		admitThreshold = 1
	}
	m := &moePoolMirror{
		numExperts:     numExperts,
		expertLimit:    expertLimit,
		admitThreshold: admitThreshold,
		order:          make([]int, expertLimit),
		expertIdx:      make([]int, numExperts),
		slotOwner:      make([]int, expertLimit),
		missSeen:       make([]int, numExperts),
	}
	for i := range m.expertIdx {
		m.expertIdx[i] = -1
	}
	for s := 0; s < expertLimit; s++ {
		m.expertIdx[s] = s
		m.slotOwner[s] = s
		m.order[expertLimit-1-s] = s
	}
	return m
}

func syncMoePoolMirrorFromPool(p *compute.ExpertSlotPool) *moePoolMirror {
	m := newMoePoolMirror(p.NumExperts(), p.ExpertLimit(), p.AdmitThreshold())
	for i := range m.expertIdx {
		m.expertIdx[i] = -1
	}
	m.order = m.order[:0]
	for s := m.expertLimit - 1; s >= 0; s-- {
		owner := p.SlotOwner(s)
		m.slotOwner[s] = owner
		if owner >= 0 && owner < m.numExperts {
			m.expertIdx[owner] = s
			m.order = append(m.order, owner)
		}
	}
	return m
}

func (m *moePoolMirror) matchesPool(p *compute.ExpertSlotPool) bool {
	if m == nil || p == nil {
		return false
	}
	if m.numExperts != p.NumExperts() || m.expertLimit != p.ExpertLimit() || m.admitThreshold != p.AdmitThreshold() {
		return false
	}
	for s := 0; s < m.expertLimit; s++ {
		if m.slotOwner[s] != p.SlotOwner(s) {
			return false
		}
	}
	return true
}

func (m *moePoolMirror) clone() *moePoolMirror {
	c := &moePoolMirror{
		numExperts:     m.numExperts,
		expertLimit:    m.expertLimit,
		admitThreshold: m.admitThreshold,
		order:          make([]int, len(m.order)),
		expertIdx:      make([]int, len(m.expertIdx)),
		slotOwner:      make([]int, len(m.slotOwner)),
		missSeen:       make([]int, len(m.missSeen)),
	}
	copy(c.order, m.order)
	copy(c.expertIdx, m.expertIdx)
	copy(c.slotOwner, m.slotOwner)
	copy(c.missSeen, m.missSeen)
	return c
}

func (m *moePoolMirror) moveToFront(eid int) {
	for i, v := range m.order {
		if v == eid {
			copy(m.order[1:i+1], m.order[0:i])
			m.order[0] = eid
			return
		}
	}
}

func (m *moePoolMirror) access(ids []int32) []compute.ExpertSlotRefill {
	if m == nil || m.expertLimit <= 0 || len(ids) == 0 {
		return nil
	}
	inBatch := make([]bool, m.numExperts)
	for _, rawID := range ids {
		eid := int(rawID)
		if eid >= 0 && eid < m.numExperts {
			inBatch[eid] = true
		}
	}
	var refills []compute.ExpertSlotRefill
	for _, rawID := range ids {
		eid := int(rawID)
		if eid < 0 || eid >= m.numExperts {
			continue
		}
		if m.expertIdx[eid] >= 0 {
			m.moveToFront(eid)
			continue
		}
		m.missSeen[eid]++
		if m.missSeen[eid] < m.admitThreshold {
			continue
		}
		victimPos := -1
		for i := len(m.order) - 1; i >= 0; i-- {
			if !inBatch[m.order[i]] {
				victimPos = i
				break
			}
		}
		if victimPos < 0 {
			continue
		}
		m.missSeen[eid] = 0
		victim := m.order[victimPos]
		slot := m.expertIdx[victim]
		m.expertIdx[victim] = -1
		m.expertIdx[eid] = slot
		m.slotOwner[slot] = eid
		copy(m.order[1:victimPos+1], m.order[0:victimPos])
		m.order[0] = eid
		refills = append(refills, compute.ExpertSlotRefill{
			ExpertID:        eid,
			Slot:            slot,
			EvictedExpertID: victim,
		})
	}
	return refills
}

func (b *MoEExpertBinder) prepareLocked(lb *moeLayerBinding, ids []int32, stream compute.ExpertRefillStream) (int, error) {
	if !lb.bound || lb.tbl == nil {
		return 0, fmt.Errorf("moe_expert_binder: layer %d is not bound", lb.modelLayer)
	}
	if len(ids) == 0 {
		return 0, nil
	}

	if !lb.mirror.matchesPool(lb.pool) {
		lb.mirror = syncMoePoolMirrorFromPool(lb.pool)
	}
	stage := lb.mirror.clone()
	refills := stage.access(ids)
	if len(refills) == 0 {
		if lb.tier3 != nil {
			lb.tier3.Access(ids)
			lb.tier3.DrainPromotions(len(ids))
		}
		lb.pool.Access(ids)
		lb.mirror = stage
		return 0, nil
	}

	var prefetchPinned []int
	defer func() {
		for _, slot := range prefetchPinned {
			_, _ = lb.pins.Unpin(slot, compute.ExpertStreamPrefetch)
		}
	}()

	for _, r := range refills {
		if r.Slot < 0 || r.Slot >= len(lb.vramAddrs) || r.ExpertID < 0 || r.ExpertID >= len(lb.mappedAddrs) {
			continue
		}
		if lb.pins != nil {
			if stream == compute.ExpertStreamPrefetch {
				if err := lb.pins.TryPinForPrefetch(r.Slot); err != nil {
					return 0, fmt.Errorf("moe_expert_binder: layer %d prefetch expert %d -> slot %d: %w", lb.modelLayer, r.ExpertID, r.Slot, err)
				}
				prefetchPinned = append(prefetchPinned, r.Slot)
			} else if !lb.pins.CanEvict(r.Slot) {
				return 0, fmt.Errorf("moe_expert_binder: layer %d refill expert %d -> slot %d: %w", lb.modelLayer, r.ExpertID, r.Slot, compute.ErrSlotPinnedInFlight)
			}
		}
	}

	eb := int(b.expertBytes)
	nextEntries := make([]compute.ExpertSlotAddr, len(lb.entries))
	copy(nextEntries, lb.entries)
	copied := make([]compute.ExpertSlotRefill, 0, len(refills))
	rollbackCopies := func() {
		if len(copied) == 0 {
			return
		}
		restored := false
		for _, r := range copied {
			if r.EvictedExpertID >= 0 && r.EvictedExpertID < len(lb.mappedAddrs) {
				if err := b.copySlotAsync(lb.modelLayer, lb.vramAddrs[r.Slot], lb.mappedAddrs[r.EvictedExpertID], eb, stream); err == nil {
					restored = true
				}
			}
		}
		if restored {
			_ = b.syncStream(stream)
		}
	}

	for _, r := range refills {
		if r.Slot < 0 || r.Slot >= len(lb.vramAddrs) || r.ExpertID < 0 || r.ExpertID >= len(lb.mappedAddrs) {
			continue
		}
		dst := lb.vramAddrs[r.Slot]
		src := lb.mappedAddrs[r.ExpertID]
		if err := b.copySlotAsync(lb.modelLayer, dst, src, eb, stream); err != nil {
			rollbackCopies()
			return 0, fmt.Errorf("moe_expert_binder: layer %d refill expert %d -> slot %d: %w", lb.modelLayer, r.ExpertID, r.Slot, err)
		}
		copied = append(copied, r)
		if r.EvictedExpertID >= 0 && r.EvictedExpertID < len(nextEntries) {
			nextEntries[r.EvictedExpertID] = lb.mappedAddrs[r.EvictedExpertID]
		}
		nextEntries[r.ExpertID] = dst
	}

	if err := b.syncStream(stream); err != nil {
		rollbackCopies()
		return 0, fmt.Errorf("moe_expert_binder: layer %d sync refill stream: %w", lb.modelLayer, err)
	}
	if err := b.hal.WritePtrTable(lb.tbl, nextEntries); err != nil {
		rollbackCopies()
		return 0, fmt.Errorf("moe_expert_binder: layer %d patch ptr table: %w", lb.modelLayer, err)
	}

	lb.entries = nextEntries
	if lb.tier3 != nil {
		lb.tier3.Access(ids)
		lb.tier3.DrainPromotions(len(ids))
	}
	lb.pool.Access(ids)
	lb.mirror = stage
	return len(refills), nil
}

// ExpertMatVec runs pre-GEMV LRU refill and pointer-table patching for ids[:k]
// and dispatches ExpertMatVecIndirect through the bound ExpertPtrHAL.
func (b *MoEExpertBinder) ExpertMatVec(
	layer int,
	expertRows, inCols int,
	dtype compute.Dtype,
	ids []int32,
	x []float32,
	xStride int,
	y []float32,
	k int,
	scale []float32,
	situ *compute.Ink2Situ,
) error {
	b.closeMu.RLock()
	defer b.closeMu.RUnlock()
	if b.closed {
		return fmt.Errorf("moe_expert_binder: binder is closed")
	}
	if k < 0 {
		return fmt.Errorf("moe_expert_binder: negative k=%d", k)
	}
	if k == 0 {
		return nil
	}
	if len(ids) < k {
		return fmt.Errorf("moe_expert_binder: ids len %d < k %d", len(ids), k)
	}

	lb, err := b.bindingFor(layer)
	if err != nil {
		return err
	}

	lb.mu.Lock()
	defer lb.mu.Unlock()

	if _, err := b.prepareLocked(lb, ids[:k], compute.ExpertStreamCompute); err != nil {
		return err
	}
	return b.hal.ExpertMatVecIndirect(lb.tbl, expertRows, inCols, dtype, ids, x, xStride, y, k, scale, situ)
}

// LayerEntries returns a snapshot of the current indirect pointer entries for layer.
func (b *MoEExpertBinder) LayerEntries(layer int) ([]compute.ExpertSlotAddr, error) {
	lb, err := b.bindingFor(layer)
	if err != nil {
		return nil, err
	}
	lb.mu.Lock()
	defer lb.mu.Unlock()
	if !lb.bound {
		return nil, fmt.Errorf("moe_expert_binder: layer %d is not bound", layer)
	}
	out := make([]compute.ExpertSlotAddr, len(lb.entries))
	copy(out, lb.entries)
	return out, nil
}

// Stats returns cumulative hit, miss, refill, and blocked-eviction counters
// across all MoE layers managed by this binder.
func (b *MoEExpertBinder) Stats() MoEExpertBinderStats {
	st := b.mp.TotalStats()
	return MoEExpertBinderStats{
		Hits:            st.Hits,
		Misses:          st.Misses,
		Refills:         st.Refills,
		EvictionBlocked: st.EvictionBlocked,
	}
}

// LayerStats returns the hit, miss, refill, and blocked-eviction counters for
// transformer layer.
func (b *MoEExpertBinder) LayerStats(layer int) (MoEExpertBinderStats, error) {
	lb, err := b.bindingFor(layer)
	if err != nil {
		return MoEExpertBinderStats{}, err
	}
	st := lb.pool.Stats()
	return MoEExpertBinderStats{
		Hits:            st.Hits,
		Misses:          st.Misses,
		Refills:         st.Refills,
		EvictionBlocked: st.EvictionBlocked,
	}, nil
}

// ResetStats zeroes hit, miss, refill, and blocked-eviction counters across
// all MoE layers without altering expert residency.
func (b *MoEExpertBinder) ResetStats() {
	for _, lb := range b.layerBinding {
		lb.pool.ResetStats()
	}
}

// Close frees all HAL pointer tables owned by this binder.
func (b *MoEExpertBinder) Close() {
	b.closeMu.Lock()
	defer b.closeMu.Unlock()
	if b.closed {
		return
	}
	b.closed = true
	for _, lb := range b.layerBinding {
		lb.mu.Lock()
		if lb.tbl != nil {
			b.hal.FreePtrTable(lb.tbl)
			lb.tbl = nil
		}
		lb.bound = false
		lb.mu.Unlock()
	}
}

func (b *MoEExpertBinder) bindingFor(layer int) (*moeLayerBinding, error) {
	ord, ok := b.layerToMoE[layer]
	if !ok {
		return nil, fmt.Errorf("moe_expert_binder: layer %d is not a routed MoE layer", layer)
	}
	return b.layerBinding[ord], nil
}
