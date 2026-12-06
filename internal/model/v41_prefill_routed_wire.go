package model

import (
	"fmt"
	"log"
	"sort"
	"sync"

	"github.com/anthony-chaudhary/fak/internal/compute"
)

const v41PrefillRoutedSlots = 2

const v41PrefillWholeLayerPrefetchRows = 512

type v41PrefillRoutedPreparer interface {
	V41PrefillRoutedPrepare(maxTokens, E, H, I, maxBlobBytes, slabBytes int) error
}

func v41PrefillDtypeOfKind(k kQuantKind) (compute.Dtype, bool) {
	switch k {
	case kindIQ2XXS:
		return compute.IQ2_XXS, true
	case kindIQ2XS:
		return compute.IQ2_XS, true
	case kindIQ1M:
		return compute.IQ1_M, true
	}
	return 0, false
}

func (m *Model) v41PrefillRawProjection(name string) (compute.Dtype, []byte, bool) {
	if qt := m.kqw[name]; qt != nil && len(qt.raw) > 0 {
		dt, ok := v41PrefillDtypeOfKind(qt.kind)
		return dt, qt.raw, ok
	}
	return m.v41PrefillTierRaw(name)
}

// v41PrefillSizeLookup returns one projection's dtype and byte size without reading its payload.
type v41PrefillSizeLookup func(name string) (compute.Dtype, int, bool)

// v41PrefillExpertNames returns one expert's gate, up and down projection names in blob order.
func v41PrefillExpertNames(layer, expert int) [3]string {
	stem := "ffn.experts." + itoa(expert)
	return [3]string{layerName(layer, stem+".w1.weight"), layerName(layer, stem+".w3.weight"), layerName(layer, stem+".w2.weight")}
}

// v41PrefillExpertRaw returns one expert's dtype and its three raw projections in blob order.
func v41PrefillExpertRaw(layer, expert int, lookup func(string) (compute.Dtype, []byte, bool)) (compute.Dtype, [3][]byte, error) {
	var raws [3][]byte
	var dt compute.Dtype
	for p, name := range v41PrefillExpertNames(layer, expert) {
		d, raw, ok := lookup(name)
		if !ok {
			return 0, raws, fmt.Errorf("layer %d expert %d: %s is not resident as raw quantized bytes", layer, expert, name)
		}
		if p == 0 {
			dt = d
		} else if d != dt {
			return 0, raws, fmt.Errorf("layer %d expert %d: mixed projection dtypes", layer, expert)
		}
		raws[p] = raw
	}
	return dt, raws, nil
}

func v41PrefillLayerBytes(layer, E int, size v41PrefillSizeLookup) (compute.Dtype, int, error) {
	var dt compute.Dtype
	var sizes [3]int
	total := 0
	for e := 0; e < E; e++ {
		var edt compute.Dtype
		var esz [3]int
		for p, name := range v41PrefillExpertNames(layer, e) {
			d, n, ok := size(name)
			if !ok {
				return 0, 0, fmt.Errorf("layer %d expert %d: %s is not resident or indexed as raw quantized bytes", layer, e, name)
			}
			if p == 0 {
				edt = d
			} else if d != edt {
				return 0, 0, fmt.Errorf("layer %d expert %d: mixed projection dtypes", layer, e)
			}
			esz[p] = n
		}
		if e == 0 {
			dt, sizes = edt, esz
		} else if edt != dt || esz != sizes {
			return 0, 0, fmt.Errorf("layer %d expert %d: dtype or projection size differs from expert 0", layer, e)
		}
		total += sizes[0] + sizes[1] + sizes[2]
	}
	return dt, total, nil
}

func v41PrefillBuildLayerBlob(layer int, experts []int, lookup func(string) (compute.Dtype, []byte, bool)) (compute.Dtype, []byte, error) {
	var dt compute.Dtype
	var sizes [3]int
	var blob []byte
	for i, e := range experts {
		d, raws, err := v41PrefillExpertRaw(layer, e, lookup)
		if err != nil {
			return 0, nil, err
		}
		if i == 0 {
			dt = d
			for p := range raws {
				sizes[p] = len(raws[p])
			}
			blob = make([]byte, 0, (sizes[0]+sizes[1]+sizes[2])*len(experts))
		} else if d != dt || len(raws[0]) != sizes[0] || len(raws[1]) != sizes[1] || len(raws[2]) != sizes[2] {
			return 0, nil, fmt.Errorf("layer %d expert %d: dtype or projection size differs from the first expert", layer, e)
		}
		for p := range raws {
			blob = append(blob, raws[p]...)
		}
	}
	return dt, blob, nil
}

// v41PrefillAllExperts returns the expert ids 0..E-1 in ascending order: the whole-layer expert list.
func v41PrefillAllExperts(E int) []int {
	all := make([]int, E)
	for e := range all {
		all[e] = e
	}
	return all
}

// v41PrefillIsAllExperts reports whether experts is exactly 0..E-1 in ascending order.
func v41PrefillIsAllExperts(experts []int, E int) bool {
	if len(experts) != E {
		return false
	}
	for i, e := range experts {
		if e != i {
			return false
		}
	}
	return true
}

func v41PrefillExpandGroups(g compute.V41RoutedGroups, E int) compute.V41RoutedGroups {
	pos := make(map[int]int, len(g.Experts))
	for u, e := range g.Experts {
		pos[e] = u
	}
	out := compute.V41RoutedGroups{Experts: make([]int, E), GroupOff: make([]int32, 0, E+1)}
	out.GroupOff = append(out.GroupOff, 0)
	for e := 0; e < E; e++ {
		out.Experts[e] = e
		if u, ok := pos[e]; ok {
			for i := int(g.GroupOff[u]); i < int(g.GroupOff[u+1]); i++ {
				out.Rows = append(out.Rows, g.Rows[i])
				out.Weights = append(out.Weights, g.Weights[i])
			}
		}
		out.GroupOff = append(out.GroupOff, int32(len(out.Rows)))
	}
	return out
}

type v41PrefillBlobCache struct {
	mu    sync.Mutex
	blobs map[int][]byte
}

func (c *v41PrefillBlobCache) get(layer int, build func() ([]byte, error)) ([]byte, error) {
	c.mu.Lock()
	defer c.mu.Unlock()
	if b, ok := c.blobs[layer]; ok {
		return b, nil
	}
	b, err := build()
	if err != nil {
		return nil, err
	}
	if c.blobs == nil {
		c.blobs = map[int][]byte{}
	}
	for len(c.blobs) >= v41PrefillRoutedSlots {
		victim, far := -1, -1
		for k := range c.blobs {
			d := k - layer
			if d < 0 {
				d = -d
			}
			if d > far {
				victim, far = k, d
			}
		}
		delete(c.blobs, victim)
	}
	c.blobs[layer] = b
	return b, nil
}

func (p *v41PrefillRoutedPipeline) advance(layer, seq int, next func() ([]byte, error)) error {
	stale := make([]int, 0, len(p.inFlight))
	for l := range p.inFlight {
		if l != layer {
			stale = append(stale, l)
		}
	}
	sort.Ints(stale)
	for _, l := range stale {
		h := p.inFlight[l]
		delete(p.inFlight, l)
		if err := p.ops.V41PrefillRoutedRelease(h); err != nil {
			return fmt.Errorf("v41 prefill routed release stale layer %d: %w", l, err)
		}
	}
	if seq < v41PrefillWholeLayerPrefetchRows || next == nil {
		return nil
	}
	blob, err := next()
	if err != nil {
		p.stats.fallback(v41PrefillReasonBlobError)
		return nil
	}
	if len(blob) == 0 {
		return nil
	}
	return p.prefetch(layer+1, blob)
}

func (s *v41ForwardState) prefillRoutedPipeline(ops compute.V41PrefillRoutedBackend, stats *v41PrefillRoutedStats, ubatch int) *v41PrefillRoutedPipeline {
	if s.prefillPipe == nil {
		s.prefillPipe = newV41PrefillRoutedPipeline(ops, stats, ubatch)
	}
	return s.prefillPipe
}

func (s *v41ForwardState) drainPrefillRouted() error {
	if s == nil || s.prefillPipe == nil {
		return nil
	}
	p := s.prefillPipe
	s.prefillPipe = nil
	return p.drain()
}

func (s *Session) v41InstallPrefillRouted(st *v41ForwardState) {
	if s == nil || s.M == nil || st == nil || !v41PrefillRoutedOptedIn() {
		return
	}
	ops, ok := s.Backend.(compute.V41PrefillRoutedBackend)
	if !ok || !ops.V41PrefillRoutedQualified() {
		return
	}
	prep, ok := s.Backend.(v41PrefillRoutedPreparer)
	if !ok {
		return
	}
	m := s.M
	cfg := m.Cfg
	E, H, I := cfg.NumExperts, cfg.HiddenSize, cfg.MoEIntermediateSize
	var firstDtype compute.Dtype
	layerDtype := make(map[int]compute.Dtype, cfg.NumLayers)
	maxBlob := 0
	var firstErr error
	skipped := 0
	for l := 0; l < cfg.NumLayers; l++ {
		d, n, err := v41PrefillLayerBytes(l, E, m.v41PrefillProjectionSize)
		if err != nil {
			if firstErr == nil {
				firstErr = err
			}
			skipped++
			continue
		}
		if len(layerDtype) == 0 {
			firstDtype = d
		}
		layerDtype[l] = d
		if n > maxBlob {
			maxBlob = n
		}
	}
	if len(layerDtype) == 0 {
		log.Printf("v41 prefill routed: not installed, fallback to historical path: %v", firstErr)
		return
	}
	// Refuse before Prepare reserves the slots, so a too-large model never reaches the kernel stage.
	if !v41PrefillCheckStagingBudget(st, s.Backend, m.expertCheckpoint.DeviceRingBudget(), int64(maxBlob), int64(H)*int64(I)*2) {
		return
	}
	ubatch := v41PrefillUbatch()
	if err := prep.V41PrefillRoutedPrepare(ubatch, E, H, I, maxBlob, 0); err != nil {
		log.Printf("v41 prefill routed: prepare refused, fallback to historical path: %v", err)
		return
	}
	cache := &v41PrefillBlobCache{}
	build := func(layer int, experts []int) ([]byte, error) {
		_, b, err := v41PrefillBuildLayerBlob(layer, experts, m.v41PrefillRawProjection)
		return b, err
	}
	st.prefillRoutedSource = &v41PrefillRoutedSource{
		Dtype:      firstDtype,
		LayerDtype: layerDtype,
		Blob: func(layer int, experts []int) ([]byte, error) {
			if _, ok := layerDtype[layer]; !ok {
				return nil, fmt.Errorf("layer %d: not eligible for batched routed prefill", layer)
			}
			if !v41PrefillIsAllExperts(experts, E) {
				return build(layer, experts)
			}
			return cache.get(layer, func() ([]byte, error) { return build(layer, v41PrefillAllExperts(E)) })
		},
	}
	log.Printf("v41 prefill routed: prepared ubatch=%d blob_bytes=%d slots=%d layers=%d/%d skipped=%d", ubatch, maxBlob, v41PrefillRoutedSlots, len(layerDtype), cfg.NumLayers, skipped)
}
