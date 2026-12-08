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
}

type ergoExpertSource int

const (
	ergoSourceResident ergoExpertSource = iota
	ergoSourceMapped
)

type ergoExpertLRU struct {
	up, down                *MoEExpertBinder
	upDtype, downDtype      compute.Dtype
	upBytes, downBytes      int64
	slots, moeLayers        int
	tokens                  int64
	missBytes, curTokenMiss int64
	lastTokenMiss           int64
	keep                    []compute.Tensor

	mappedBytes, residentBytes, pinnedBytes int64
	fallbacks                               int64
	lastFallback                            string
	cudaHAL                                 *compute.CUDAExpertPtrHALAdapter
	up32, down32                            []float32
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
	up, down, sizeErr := s.ergoExpertSlabBytes()
	slots, auto, ok, err := ergoExpertLRUSlots(v, s.ExpertRingBytes, free, up+down, len(MoELayerIndices(s.M.Cfg)))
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

func (s *Session) ergoExpertSlabBytes() (up, down int64, err error) {
	layers := MoELayerIndices(s.M.Cfg)
	if len(layers) == 0 {
		return 0, 0, fmt.Errorf("no MoE layers")
	}
	if _, _, up, _, err = s.ergoExpertSlab(expertName(layers[0], 0, "up_proj.weight")); err != nil {
		return 0, 0, err
	}
	_, _, down, _, err = s.ergoExpertSlab(expertName(layers[0], 0, "down_proj.weight"))
	return up, down, err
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
	if hal == nil {
		switch be := s.Backend.(type) {
		case nil:
			hal = compute.NewCPUExpertPtrOracle()
		case compute.Inkling2ExpertPtrDevice:
			cudaHAL := compute.NewCUDAExpertPtrHALAdapter(be)
			cudaHAL.UsePersistentScratch()
			hal = cudaHAL
		default:
			return fmt.Errorf("ergo expert-lru: backend %s has no expert-pointer HAL", s.Backend.Name())
		}
	}
	layers := MoELayerIndices(mc)
	if len(layers) == 0 {
		return fmt.Errorf("ergo expert-lru: no MoE layers")
	}
	slots := min(max(cfg.SlotsPerLayer, mc.NumExpertsPerTok), mc.NumExperts)
	l := &ergoExpertLRU{slots: slots, moeLayers: len(layers)}
	l.cudaHAL, _ = hal.(*compute.CUDAExpertPtrHALAdapter)
	var err error
	if l.up, l.upDtype, l.upBytes, err = s.bindErgoExpertProj(hal, cfg, layers, slots, "up_proj.weight", l); err != nil {
		return err
	}
	if l.down, l.downDtype, l.downBytes, err = s.bindErgoExpertProj(hal, cfg, layers, slots, "down_proj.weight", l); err != nil {
		l.up.Close()
		return err
	}
	l.up.ResetStats()
	l.down.ResetStats()
	s.ergoLRU = l
	s.ergoLRUEnvChecked = true
	return nil
}

func (s *Session) bindErgoExpertProj(hal compute.ExpertPtrHAL, cfg ErgoExpertLRUConfig, layers []int, slots int, suffix string, l *ergoExpertLRU) (*MoEExpertBinder, compute.Dtype, int64, error) {
	mc := s.M.Cfg
	E := mc.NumExperts
	keep := &l.keep
	first, dt, eb, _, err := s.ergoExpertSlab(expertName(layers[0], 0, suffix))
	if err != nil {
		return nil, 0, 0, fmt.Errorf("ergo expert-lru: %w", err)
	}
	rows, cols := first.Shape[0], first.Shape[1]
	b, err := NewMoEExpertBinder(MoEExpertBinderConfig{
		Model: mc, Family: MoEFamilyErgo, HAL: hal,
		TotalVRAMBytes: int64(len(layers)) * int64(slots) * eb,
		ExpertBytes:    eb, AdmitThreshold: 1,
	})
	if err != nil {
		return nil, 0, 0, err
	}
	uploader, canMap := s.Backend.(compute.MappedHostWeightUploader)
	if cfg.MappedHost && !canMap {
		b.Close()
		return nil, 0, 0, fmt.Errorf("ergo expert-lru: %s=mapped needs a mapped-host backend", ErgoExpertLRUHostEnv)
	}
	for _, layer := range layers {
		mapped := make([]compute.ExpertSlotAddr, E)
		for e := 0; e < E; e++ {
			src, edt, ebytes, kind, err := s.ergoExpertSlab(expertName(layer, e, suffix))
			if err == nil && (edt != dt || ebytes != eb || src.Shape[0] != rows || src.Shape[1] != cols) {
				err = fmt.Errorf("%s: %v %d B %v, want %v %d B [%d %d]", expertName(layer, e, suffix), edt, ebytes, src.Shape, dt, eb, rows, cols)
			}
			if err == nil && cfg.MappedHost && kind == ergoSourceMapped {
				err = fmt.Errorf("%s: %s=mapped would pin a host copy of file-mapped routed experts; use demand", expertName(layer, e, suffix), ErgoExpertLRUHostEnv)
			}
			switch {
			case err != nil:
			case cfg.MappedHost:
				l.pinnedBytes += ebytes
			case kind == ergoSourceMapped:
				l.mappedBytes += ebytes
			default:
				l.residentBytes += ebytes
			}
			if err == nil && cfg.MappedHost {
				var ok bool
				src, ok, err = uploader.UploadMappedHostWeight(src, dt, eb)
				if err == nil && !ok {
					err = fmt.Errorf("mapped-host allocation declined %s (%d B)", expertName(layer, e, suffix), eb)
				}
				*keep = append(*keep, src)
			}
			if err != nil {
				b.Close()
				return nil, 0, 0, fmt.Errorf("ergo expert-lru: %w", err)
			}
			mapped[e] = compute.ExpertSlotAddr{Backing: src}
		}
		pool, err := s.ergoSlotPool(first, slots*rows, cols, int64(slots)*eb)
		if err != nil {
			b.Close()
			return nil, 0, 0, err
		}
		*keep = append(*keep, pool)
		vram := make([]compute.ExpertSlotAddr, slots)
		for sl := range vram {
			vram[sl] = compute.ExpertSlotAddr{Backing: pool, OffsetBytes: sl * int(eb)}
		}
		if err := b.BindLayer(layer, mapped, vram); err != nil {
			b.Close()
			return nil, 0, 0, err
		}
	}
	return b, dt, eb, nil
}

func (s *Session) ergoSlotPool(proto compute.Tensor, rows, cols int, nbytes int64) (compute.Tensor, error) {
	dt := proto.Dtype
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

func (l *ergoExpertLRU) routedDelta(m *Model, layer int, picks []routePick, x []float32) []float32 {
	cfg := m.Cfg
	H, I, k := cfg.HiddenSize, cfg.expertIntermediate(), len(picks)
	ids := make([]int32, k)
	for i, pk := range picks {
		ids[i] = int32(pk.expert)
	}
	before := l.refillBytes()
	up := growF32(&l.up32, k*I)
	if err := l.up.ExpertMatVec(layer, I, H, l.upDtype, ids, x, compute.ExpertXShared, up, k, nil, nil); err != nil {
		panic(fmt.Sprintf("model: ergo expert-lru layer %d up: %v", layer, err))
	}
	l.requireResident(l.up, layer, ids)
	if err := ffn.ReLU2InPlace(up); err != nil {
		panic(err)
	}
	down := growF32(&l.down32, k*H)
	if err := l.down.ExpertMatVec(layer, H, I, l.downDtype, ids, up, I, down, k, nil, nil); err != nil {
		panic(fmt.Sprintf("model: ergo expert-lru layer %d down: %v", layer, err))
	}
	l.requireResident(l.down, layer, ids)
	l.curTokenMiss += l.refillBytes() - before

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

func growF32(buf *[]float32, n int) []float32 {
	if cap(*buf) < n {
		*buf = make([]float32, n)
	}
	*buf = (*buf)[:n]
	return *buf
}

func (l *ergoExpertLRU) noteFallback(reason string) {
	l.fallbacks++
	if l.lastFallback != reason {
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

func (l *ergoExpertLRU) refillBytes() int64 {
	return l.up.Stats().Refills*l.upBytes + l.down.Stats().Refills*l.downBytes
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
	up, down := l.up.Stats(), l.down.Stats()
	st := ErgoExpertLRUStats{
		Enabled:            true,
		SlotsPerLayer:      l.slots,
		MoELayers:          l.moeLayers,
		VRAMSlotBytes:      int64(l.moeLayers) * int64(l.slots) * (l.upBytes + l.downBytes),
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
	}
	if l.cudaHAL != nil {
		st.DeviceScratchAllocs = l.cudaHAL.ScratchAllocs()
	}
	if l.tokens > 0 {
		st.MissBytesPerToken = float64(l.missBytes) / float64(l.tokens)
	}
	return st, true
}
