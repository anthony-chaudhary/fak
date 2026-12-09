package model

import (
	"fmt"
	"os"
	"strconv"
	"strings"

	"github.com/anthony-chaudhary/fak/internal/compute"
	"github.com/anthony-chaudhary/fak/internal/model/ffn"
)

// Ergo routed experts on MoEExpertBinder/compute.ExpertSlotPool, the arch-neutral form of the Inkling-2 bulk-DMA LRU.
const (
	ErgoExpertLRUEnv     = "FAK_ERGO_EXPERT_LRU"
	ErgoExpertLRUHostEnv = "FAK_ERGO_EXPERT_LRU_HOST"

	ergoLRUDefaultReserve = int64(6) << 30
	ergoLRUMinReserve     = int64(512) << 20
)

type ErgoExpertLRUConfig struct {
	HAL           compute.ExpertPtrHAL
	SlotsPerLayer int
	MappedHost    bool
}

type ErgoExpertLRUStats struct {
	Enabled            bool    `json:"enabled"`
	SlotsPerLayer      int     `json:"slots_per_layer"`
	MoELayers          int     `json:"moe_layers"`
	VRAMSlotBytes      int64   `json:"vram_slot_bytes"`
	Tokens             int64   `json:"tokens"`
	Hits               int64   `json:"hits"`
	Misses             int64   `json:"misses"`
	Refills            int64   `json:"refills"`
	MissBytes          int64   `json:"miss_bytes"`
	LastTokenMissBytes int64   `json:"last_token_miss_bytes"`
	MissBytesPerToken  float64 `json:"miss_bytes_per_token"`

	MappedSourceBytes   int64  `json:"mapped_source_bytes"`
	ResidentSourceBytes int64  `json:"resident_source_bytes"`
	PinnedCopyBytes     int64  `json:"pinned_copy_bytes"`
	Fallbacks           int64  `json:"fallbacks"`
	LastFallback        string `json:"last_fallback,omitempty"`
	DeviceScratchAllocs int    `json:"device_scratch_allocs"`
	FusedReLU2MLPs      int64  `json:"fused_relu2_mlps"`
}

type ergoExpertSource int

const (
	ergoSourceResident ergoExpertSource = iota
	ergoSourceMapped
)

type ergoExpertLRU struct {
	up, down                *ergoExpertProj
	slots, moeLayers        int
	tokens                  int64
	missBytes, curTokenMiss int64
	lastTokenMiss           int64
	keep                    []compute.Tensor

	mappedBytes, residentBytes, pinnedBytes int64
	fallbacks, fusedMLPs                    int64
	lastFallback                            string
	loggedFallback                          map[string]bool
	cudaHAL                                 *compute.CUDAExpertPtrHALAdapter
	ownedHAL                                *compute.CUDAExpertPtrHALAdapter
	up32, down32                            []float32
}

type ergoProjGroup struct {
	b      *MoEExpertBinder
	dt     compute.Dtype
	eb     int64
	layers int
}

type ergoExpertProj struct {
	groups  []*ergoProjGroup
	byLayer map[int]*ergoProjGroup
}

func (p *ergoExpertProj) group(layer int) *ergoProjGroup {
	g := p.byLayer[layer]
	if g == nil {
		panic(fmt.Sprintf("model: ergo expert-lru layer %d has no bound expert group", layer))
	}
	return g
}

func (p *ergoExpertProj) refillBytes() int64 {
	var n int64
	for _, g := range p.groups {
		n += g.b.Stats().Refills * g.eb
	}
	return n
}

func (p *ergoExpertProj) slotBytes(slots int) int64 {
	var n int64
	for _, g := range p.groups {
		n += int64(g.layers) * int64(slots) * g.eb
	}
	return n
}

func (p *ergoExpertProj) stats() MoEExpertBinderStats {
	var st MoEExpertBinderStats
	for _, g := range p.groups {
		gs := g.b.Stats()
		st.Hits += gs.Hits
		st.Misses += gs.Misses
		st.Refills += gs.Refills
	}
	return st
}

func (p *ergoExpertProj) resetStats() {
	for _, g := range p.groups {
		g.b.ResetStats()
	}
}

func (p *ergoExpertProj) Close() {
	if p == nil {
		return
	}
	for _, g := range p.groups {
		g.b.Close()
	}
}

func ergoExpertLRUSlots(v string, ringBytes, freeVRAM, pairBytes int64, moeLayers int) (slots int, auto, ok bool, err error) {
	v = strings.ToLower(strings.TrimSpace(v))
	switch v {
	case "", "0", "off", "false", "no":
		return 0, false, false, nil
	case "auto", "on", "true", "1":
		if pairBytes <= 0 || moeLayers <= 0 {
			return 0, true, false, fmt.Errorf("%s=auto: no routed expert bytes to size", ErgoExpertLRUEnv)
		}
		budget := ringBytes
		if budget <= 0 && freeVRAM > 0 {
			reserve := min(max(freeVRAM/4, ergoLRUMinReserve), ergoLRUDefaultReserve)
			budget = freeVRAM - reserve
		}
		if budget <= 0 {
			return 0, true, false, fmt.Errorf("%s=auto: set --expert-ring-bytes (no VRAM size known)", ErgoExpertLRUEnv)
		}
		return int(budget / (int64(moeLayers) * pairBytes)), true, true, nil
	}
	n, perr := strconv.Atoi(v)
	if perr != nil || n < 0 {
		return 0, false, false, fmt.Errorf("%s=%q: want off, auto, or a slot count", ErgoExpertLRUEnv, v)
	}
	return n, false, n > 0, nil
}

func ergoQuantDescriptorForDtype(dt compute.Dtype) (QuantDescriptor, bool) {
	globalQuantRegistry.mu.RLock()
	defer globalQuantRegistry.mu.RUnlock()
	for _, desc := range globalQuantRegistry.byKind {
		if desc.Dtype() == dt {
			return desc, true
		}
	}
	return nil, false
}

func ergoKernelSession(mat matKernel) *Session {
	switch k := mat.(type) {
	case backendKernel:
		return k.s
	case sessionResidentKernel:
		return k.s
	case sessionQ4KKernel:
		return k.s
	case sessionQ8Kernel:
		return k.s
	}
	return nil
}

func (s *Session) ergoExpertLRU() *ergoExpertLRU {
	if s == nil || s.M == nil || !s.M.Cfg.IsErgo() {
		return nil
	}
	if s.ergoLRU != nil || s.ergoLRUEnvChecked {
		return s.ergoLRU
	}
	s.ergoLRUEnvChecked = true
	v, set := os.LookupEnv(ErgoExpertLRUEnv)
	if !set {
		return nil
	}
	var free int64
	if s.Backend != nil {
		if _, f, known := compute.DeviceMemoryInfo(s.Backend); known && f > 0 && f != compute.FreeUnknown {
			free = f
		}
	}
	pair, sizeErr := s.ergoExpertSlabBytes()
	slots, auto, ok, err := ergoExpertLRUSlots(v, s.ExpertRingBytes, free, pair, len(MoELayerIndices(s.M.Cfg)))
	if err == nil && ok && sizeErr != nil {
		err = sizeErr
	}
	if err == nil && ok {
		mapped := strings.EqualFold(strings.TrimSpace(os.Getenv(ErgoExpertLRUHostEnv)), "mapped")
		err = s.AttachErgoExpertLRU(ErgoExpertLRUConfig{SlotsPerLayer: slots, MappedHost: mapped})
	}
	if err != nil {
		if !auto {
			panic(fmt.Sprintf("model: %s: %v", ErgoExpertLRUEnv, err))
		}
		fmt.Fprintf(os.Stderr, "ergo expert-lru: disabled (%v)\n", err)
		return nil
	}
	if st, on := s.ErgoExpertLRU(); on {
		fmt.Fprintf(os.Stderr, "ergo expert-lru: %d MoE layers x %d/%d slots (%.2f GiB slot pool)\n",
			st.MoELayers, st.SlotsPerLayer, s.M.Cfg.NumExperts, float64(st.VRAMSlotBytes)/(1<<30))
	}
	return s.ergoLRU
}

func (s *Session) ergoExpertSlab(name string) (compute.Tensor, compute.Dtype, int64, ergoExpertSource, error) {
	m := s.M
	if qt := m.kqw[name]; qt != nil {
		desc, ok := LookupQuantDescriptor(qt.kind)
		if !ok || desc.Dtype() == 0 {
			return compute.Tensor{}, 0, 0, 0, fmt.Errorf("%s: quant kind %v has no device dtype", name, qt.kind)
		}
		raw, src := qt.raw, ergoSourceResident
		if qt.lazy != nil {
			span, off, mapped := mappedLazyRaw(qt.lazy)
			if !mapped {
				return compute.Tensor{}, 0, 0, 0, fmt.Errorf("%s is lazily streamed without a file mapping; the LRU refuses to materialize it", name)
			}
			raw, src = span[off:off+qt.lazy.Bytes:off+qt.lazy.Bytes], ergoSourceMapped
		}
		return desc.NewHostTensor(qt.out, qt.in, raw), desc.Dtype(), int64(len(raw)), src, nil
	}
	if qt := m.q4kw[name]; qt != nil {
		raw, src := qt.raw, ergoSourceResident
		if qt.lazy != nil {
			span, off, mapped := qt.mappedRaw()
			if !mapped {
				return compute.Tensor{}, 0, 0, 0, fmt.Errorf("%s is lazily streamed without a file mapping; the LRU refuses to materialize it", name)
			}
			raw, src = span[off:off+qt.lazy.Bytes:off+qt.lazy.Bytes], ergoSourceMapped
		}
		return compute.NewQ4K(compute.Default(), []int{qt.out, qt.in}, raw), compute.Q4_K, int64(len(raw)), src, nil
	}
	if m.expertCheckpoint.Has(name) {
		raw, entry, err := m.expertCheckpoint.mappedExpertRaw(name)
		if err != nil {
			return compute.Tensor{}, 0, 0, 0, err
		}
		dt := entry.dtype()
		t, ok := compute.NewPackedHostTensor(compute.Default(), dt, []int{entry.rows, entry.cols}, raw)
		if !ok {
			return compute.Tensor{}, 0, 0, 0, fmt.Errorf("%s: no host tensor for streamed %v", name, dt)
		}
		return t, dt, int64(len(raw)), ergoSourceMapped, nil
	}
	if m.q8w[name] != nil {
		return compute.Tensor{}, 0, 0, 0, fmt.Errorf("%s: Q8 resident experts are not wired to the Ergo LRU", name)
	}
	w := m.tensorOptional(name)
	if w == nil {
		return compute.Tensor{}, 0, 0, 0, fmt.Errorf("%s: missing", name)
	}
	meta, ok := m.manifest[name]
	if !ok || len(meta.Shape) != 2 {
		return compute.Tensor{}, 0, 0, 0, fmt.Errorf("%s: no 2-D shape", name)
	}
	return compute.NewF32(compute.Default(), []int{meta.Shape[0], meta.Shape[1]}, w), compute.F32, int64(len(w)) * 4, ergoSourceResident, nil
}

func (s *Session) ergoExpertSlabBytes() (int64, error) {
	layers := MoELayerIndices(s.M.Cfg)
	if len(layers) == 0 {
		return 0, fmt.Errorf("no MoE layers")
	}
	var maxPair int64
	for _, layer := range layers {
		var pair int64
		for _, suffix := range []string{"up_proj.weight", "down_proj.weight"} {
			_, _, eb, _, err := s.ergoExpertSlab(expertName(layer, 0, suffix))
			if err != nil {
				return 0, err
			}
			pair += eb
		}
		maxPair = max(maxPair, pair)
	}
	return maxPair, nil
}

func (s *Session) AttachErgoExpertLRU(cfg ErgoExpertLRUConfig) error {
	if s == nil || s.M == nil || !s.M.Cfg.IsErgo() {
		return fmt.Errorf("ergo expert-lru: not an Ergo session")
	}
	mc := s.M.Cfg
	if s.ergoLRU != nil {
		return fmt.Errorf("ergo expert-lru: already attached")
	}
	hal := cfg.HAL
	var owned *compute.CUDAExpertPtrHALAdapter
	if hal == nil {
		switch be := s.Backend.(type) {
		case nil:
			hal = compute.NewCPUExpertPtrOracle()
		case compute.Inkling2ExpertPtrDevice:
			cudaHAL := compute.NewCUDAExpertPtrHALAdapter(be)
			cudaHAL.UsePersistentScratch()
			hal, owned = cudaHAL, cudaHAL
		default:
			return fmt.Errorf("ergo expert-lru: backend %s has no expert-pointer HAL", s.Backend.Name())
		}
	}
	layers := MoELayerIndices(mc)
	if len(layers) == 0 {
		return fmt.Errorf("ergo expert-lru: no MoE layers")
	}
	slots := min(max(cfg.SlotsPerLayer, mc.NumExpertsPerTok), mc.NumExperts)
	l := &ergoExpertLRU{slots: slots, moeLayers: len(layers), ownedHAL: owned}
	l.cudaHAL, _ = hal.(*compute.CUDAExpertPtrHALAdapter)
	var err error
	if l.up, err = s.bindErgoExpertProj(hal, cfg, layers, slots, "up_proj.weight", l); err != nil {
		l.Close()
		return err
	}
	if l.down, err = s.bindErgoExpertProj(hal, cfg, layers, slots, "down_proj.weight", l); err != nil {
		l.Close()
		return err
	}
	l.up.resetStats()
	l.down.resetStats()
	s.ergoLRU = l
	s.ergoLRUEnvChecked = true
	return nil
}

type ergoProjKey struct {
	dt         compute.Dtype
	eb         int64
	rows, cols int
}

func (s *Session) bindErgoExpertProj(hal compute.ExpertPtrHAL, cfg ErgoExpertLRUConfig, layers []int, slots int, suffix string, l *ergoExpertLRU) (proj *ergoExpertProj, err error) {
	mc := s.M.Cfg
	E := mc.NumExperts
	keep := &l.keep
	uploader, canMap := s.Backend.(compute.MappedHostWeightUploader)
	if cfg.MappedHost && !canMap {
		return nil, fmt.Errorf("ergo expert-lru: %s=mapped needs a mapped-host backend", ErgoExpertLRUHostEnv)
	}
	proj = &ergoExpertProj{byLayer: make(map[int]*ergoProjGroup, len(layers))}
	defer func() {
		if err != nil {
			proj.Close()
			proj = nil
		}
	}()
	byKey := map[ergoProjKey]*ergoProjGroup{}
	for _, layer := range layers {
		first, dt, eb, _, ferr := s.ergoExpertSlab(expertName(layer, 0, suffix))
		if ferr != nil {
			return proj, fmt.Errorf("ergo expert-lru: %w", ferr)
		}
		rows, cols := first.Shape[0], first.Shape[1]
		key := ergoProjKey{dt: dt, eb: eb, rows: rows, cols: cols}
		g := byKey[key]
		if g == nil {
			b, berr := NewMoEExpertBinder(MoEExpertBinderConfig{
				Model: mc, Family: MoEFamilyErgo, HAL: hal,
				TotalVRAMBytes: int64(len(layers)) * int64(slots) * eb,
				ExpertBytes:    eb, AdmitThreshold: 1,
			})
			if berr != nil {
				return proj, berr
			}
			g = &ergoProjGroup{b: b, dt: dt, eb: eb}
			byKey[key] = g
			proj.groups = append(proj.groups, g)
		}
		g.layers++
		proj.byLayer[layer] = g
		mapped := make([]compute.ExpertSlotAddr, E)
		for e := 0; e < E; e++ {
			src, edt, ebytes, kind, serr := s.ergoExpertSlab(expertName(layer, e, suffix))
			if serr == nil && (edt != dt || ebytes != eb || src.Shape[0] != rows || src.Shape[1] != cols) {
				serr = fmt.Errorf("%s: %v %d B %v, want %v %d B [%d %d] like expert 0 of its layer", expertName(layer, e, suffix), edt, ebytes, src.Shape, dt, eb, rows, cols)
			}
			if serr == nil && cfg.MappedHost && kind == ergoSourceMapped {
				serr = fmt.Errorf("%s: %s=mapped would pin a host copy of file-mapped routed experts; use demand", expertName(layer, e, suffix), ErgoExpertLRUHostEnv)
			}
			switch {
			case serr != nil:
			case cfg.MappedHost:
				l.pinnedBytes += ebytes
			case kind == ergoSourceMapped:
				l.mappedBytes += ebytes
			default:
				l.residentBytes += ebytes
			}
			if serr == nil && cfg.MappedHost {
				var ok bool
				src, ok, serr = uploader.UploadMappedHostWeight(src, dt, eb)
				if serr == nil && !ok {
					serr = fmt.Errorf("mapped-host allocation declined %s (%d B)", expertName(layer, e, suffix), eb)
				}
				*keep = append(*keep, src)
			}
			if serr != nil {
				return proj, fmt.Errorf("ergo expert-lru: %w", serr)
			}
			mapped[e] = compute.ExpertSlotAddr{Backing: src}
		}
		pool, perr := s.ergoSlotPool(dt, slots*rows, cols, int64(slots)*eb)
		if perr != nil {
			return proj, perr
		}
		*keep = append(*keep, pool)
		vram := make([]compute.ExpertSlotAddr, slots)
		for sl := range vram {
			vram[sl] = compute.ExpertSlotAddr{Backing: pool, OffsetBytes: sl * int(eb)}
		}
		if berr := g.b.BindLayer(layer, mapped, vram); berr != nil {
			return proj, berr
		}
	}
	return proj, nil
}

func (s *Session) ergoSlotPool(dt compute.Dtype, rows, cols int, nbytes int64) (compute.Tensor, error) {
	if dt == compute.F32 {
		host := compute.NewF32(compute.Default(), []int{rows, cols}, make([]float32, rows*cols))
		if s.Backend == nil {
			return host, nil
		}
		return s.Backend.Upload(host, dt), nil
	}
	host, ok := compute.NewPackedHostTensor(compute.Default(), dt, []int{rows, cols}, make([]byte, nbytes))
	if !ok {
		desc, found := ergoQuantDescriptorForDtype(dt)
		if !found {
			return compute.Tensor{}, fmt.Errorf("ergo expert-lru: no host tensor constructor for %v", dt)
		}
		host = desc.NewHostTensor(rows, cols, make([]byte, nbytes))
	}
	if s.Backend == nil {
		return host, nil
	}
	return s.Backend.Upload(host, dt), nil
}

func ergoAccumulateExpertOutputs(m *Model, layer int, picks []routePick, down []float32) []float32 {
	cfg := m.Cfg
	H := cfg.HiddenSize
	eps := float32(cfg.RMSNormEps)
	norms := m.tensorOptional(layerName(layer, ErgoExpertOutputNormSuffix))
	delta := make([]float32, H)
	for i, pk := range picks {
		out := down[i*H : (i+1)*H]
		if norms != nil {
			out = rmsnorm(out, norms[pk.expert*H:(pk.expert+1)*H], eps)
		}
		_ = ffn.AddScaled(delta, out, pk.weight)
	}
	return delta
}

func (l *ergoExpertLRU) routedDelta(m *Model, layer int, picks []routePick, x []float32) []float32 {
	cfg := m.Cfg
	H, I, k := cfg.HiddenSize, cfg.expertIntermediate(), len(picks)
	ids := make([]int32, k)
	for i, pk := range picks {
		ids[i] = int32(pk.expert)
	}
	before := l.refillBytes()
	ug, dg := l.up.group(layer), l.down.group(layer)
	down := growF32(&l.down32, k*H)
	fused, err := ug.b.ExpertReLU2MLP(dg.b, layer, I, H, ug.dt, dg.dt, ids, x, down, k)
	if err != nil {
		panic(fmt.Sprintf("model: ergo expert-lru layer %d fused relu2 mlp: %v", layer, err))
	}
	if fused {
		l.fusedMLPs++
		l.requireResident(ug.b, layer, ids)
		l.requireResident(dg.b, layer, ids)
	} else {
		l.routedTwoStep(layer, I, H, ug, dg, ids, x, down)
	}
	l.curTokenMiss += l.refillBytes() - before

	return ergoAccumulateExpertOutputs(m, layer, picks, down)
}

func (l *ergoExpertLRU) routedTwoStep(layer, I, H int, ug, dg *ergoProjGroup, ids []int32, x, down []float32) {
	k := len(ids)
	up := growF32(&l.up32, k*I)
	if err := ug.b.ExpertMatVec(layer, I, H, ug.dt, ids, x, compute.ExpertXShared, up, k, nil, nil); err != nil {
		panic(fmt.Sprintf("model: ergo expert-lru layer %d up: %v", layer, err))
	}
	l.requireResident(ug.b, layer, ids)
	if err := ffn.ReLU2InPlace(up); err != nil {
		panic(err)
	}
	if err := dg.b.ExpertMatVec(layer, H, I, dg.dt, ids, up, I, down, k, nil, nil); err != nil {
		panic(fmt.Sprintf("model: ergo expert-lru layer %d down: %v", layer, err))
	}
	l.requireResident(dg.b, layer, ids)
}

func growF32(buf *[]float32, n int) []float32 {
	if cap(*buf) < n {
		*buf = make([]float32, n)
	}
	*buf = (*buf)[:n]
	return *buf
}

func (l *ergoExpertLRU) noteFallback(reason string) {
	l.fallbacks++
	if !l.loggedFallback[reason] {
		if l.loggedFallback == nil {
			l.loggedFallback = map[string]bool{}
		}
		l.loggedFallback[reason] = true
		fmt.Fprintf(os.Stderr, "ergo expert-lru: routed experts fell back to the per-expert kernel (%s); counted in fallbacks\n", reason)
	}
	l.lastFallback = reason
}

func (l *ergoExpertLRU) requireResident(b *MoEExpertBinder, layer int, ids []int32) {
	entries, err := b.LayerEntries(layer)
	if err != nil {
		panic(err)
	}
	for _, id := range ids {
		if !entries[id].Resident {
			panic(fmt.Sprintf("model: ergo expert-lru layer %d expert %d ran from host memory (slots %d < routed set?)", layer, id, l.slots))
		}
	}
}

func (l *ergoExpertLRU) Close() {
	if l == nil {
		return
	}
	l.up.Close()
	l.down.Close()
	l.ownedHAL.Close()
	l.ownedHAL = nil
}

func (s *Session) closeErgoExpertLRU() {
	if s == nil || s.ergoLRU == nil {
		return
	}
	if os.Getenv(ErgoExpertLRUEnv) != "" && s.ergoLRU.tokens > 0 {
		if st, ok := s.ErgoExpertLRU(); ok {
			fmt.Fprintf(os.Stderr, "ergo expert-lru stats: tokens=%d slots=%d hits=%d misses=%d refills=%d miss_bytes=%d miss_bytes_per_token=%.0f fallbacks=%d fused_mlp=%d\n",
				st.Tokens, st.SlotsPerLayer, st.Hits, st.Misses, st.Refills, st.MissBytes, st.MissBytesPerToken, st.Fallbacks, st.FusedReLU2MLPs)
		}
	}
	s.ergoLRU.Close()
	s.ergoLRU = nil
}

func (l *ergoExpertLRU) refillBytes() int64 {
	return l.up.refillBytes() + l.down.refillBytes()
}

func (l *ergoExpertLRU) endToken() {
	l.tokens++
	l.missBytes += l.curTokenMiss
	l.lastTokenMiss = l.curTokenMiss
	l.curTokenMiss = 0
}

func (s *Session) ErgoExpertLRU() (ErgoExpertLRUStats, bool) {
	if s == nil || s.ergoLRU == nil {
		return ErgoExpertLRUStats{}, false
	}
	l := s.ergoLRU
	up, down := l.up.stats(), l.down.stats()
	st := ErgoExpertLRUStats{
		Enabled:            true,
		SlotsPerLayer:      l.slots,
		MoELayers:          l.moeLayers,
		VRAMSlotBytes:      l.up.slotBytes(l.slots) + l.down.slotBytes(l.slots),
		Tokens:             l.tokens,
		Hits:               up.Hits + down.Hits,
		Misses:             up.Misses + down.Misses,
		Refills:            up.Refills + down.Refills,
		MissBytes:          l.missBytes,
		LastTokenMissBytes: l.lastTokenMiss,

		MappedSourceBytes:   l.mappedBytes,
		ResidentSourceBytes: l.residentBytes,
		PinnedCopyBytes:     l.pinnedBytes,
		Fallbacks:           l.fallbacks,
		LastFallback:        l.lastFallback,
		FusedReLU2MLPs:      l.fusedMLPs,
	}
	if l.cudaHAL != nil {
		st.DeviceScratchAllocs = l.cudaHAL.ScratchAllocs()
	}
	if l.tokens > 0 {
		st.MissBytesPerToken = float64(l.missBytes) / float64(l.tokens)
	}
	return st, true
}
