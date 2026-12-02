package model

// v41_prefill_routed_wire.go -- production wiring of the fused routed MoE prefill (v41_prefill_routed_fused.go,
// v41_prefill_routed_hook.go). Default-off: nothing here runs unless FAK_V41_PREFILL_EXPERT_PANEL=1 and the
// backend qualifies the fused operation set. The installer binds the raw expert blob source from the
// resident kQuant store or, for tier-served routed experts, from the expert checkpoint tier
// (v41_prefill_blob_source.go). It checks the staging budget against free device memory, reserves the device
// scratch once per session, and fails closed: any refusal leaves prefillRoutedSource nil, so the hook counts
// no_raw_blob and the historical contraction runs.
//
// Blob contract (compute.V41PrefillRoutedBackend): one layer's blob is its experts in ascending id order,
// each as gate [I,H], up [I,H], down [H,I] raw bytes. The fused path always stages the WHOLE layer (all E
// experts, empty groups where no token picked the expert). That makes a layer's staged blob identical for
// its own compute and for its prefetch while the previous layer computes. Packing copies the three
// per-projection slices into one buffer; the resident store keeps them separate, so the copy is the cost.

import (
	"fmt"
	"log"
	"sort"
	"sync"

	"github.com/anthony-chaudhary/fak/internal/compute"
)

// v41PrefillRoutedSlots is the stage-ring depth the installer reserves: the layer in compute and the next
// layer's whole-layer prefetch.
const v41PrefillRoutedSlots = 2

// v41PrefillWholeLayerPrefetchRows is the smallest window, in rows, for which layer L+1 is prefetched during
// layer L. Shorter prefills do not pay for a whole-layer upload.
const v41PrefillWholeLayerPrefetchRows = 512

// v41PrefillRoutedPreparer is the reservation seam of the CUDA backend. It is not part of the
// V41PrefillRoutedBackend set, so only the installer reaches it.
type v41PrefillRoutedPreparer interface {
	V41PrefillRoutedPrepare(maxTokens, E, H, I, maxBlobBytes, slabBytes int) error
}

// v41PrefillDtypeOfKind maps a resident kQuant kind to its fused dtype arm. Kinds outside the DS4.1 routed
// slate are not admitted.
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

// v41PrefillRawProjection returns one projection's dtype and raw bytes. The resident kQuant store is tried
// first; a projection served by the expert checkpoint tier (v41_prefill_blob_source.go) is the second source.
// A projection in neither (another format, or not loaded) is not available, so the installer refuses the whole
// model rather than packing a partial layer.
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

// v41PrefillLayerBytes checks that every expert of layer has one dtype and the same per-projection sizes,
// and returns that dtype and the layer's blob size. It asks only for sizes, so a tier-served layer is sized
// from the tier index and no payload is read.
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

// v41PrefillBuildLayerBlob packs the given experts of one layer, in the given order, as gate, up, down raw
// bytes per expert. It is the blob the fused stage consumes.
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

// v41PrefillExpandGroups widens a layer's grouped list to every expert 0..E-1 in ascending id order, so the
// staged blob is the whole layer. An expert no token picked gets an empty group. Rows and weights keep their
// order within each group.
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

// v41PrefillBlobCache keeps at most v41PrefillRoutedSlots whole-layer blobs: the layer in compute and the
// prefetched next layer. A blob stays referenced while a staged handle may still read it. Eviction drops the
// layer farthest from the one being built, which is always an already computed layer.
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

// advance runs once per layer before its compute. It releases every staged handle that is not this layer (a
// prefetch whose layer never computed). For a window of at least v41PrefillWholeLayerPrefetchRows rows it
// stages the next layer's whole blob, so that upload overlaps this layer's compute. next is nil on the last
// layer. A failing next-blob source is a counted fallback and never blocks this layer.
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

// prefillRoutedPipeline returns the forward's persistent pipeline, creating it on first use. The pipeline
// lives for one forward call so a prefetch can cross layers; drainPrefillRouted releases what is left.
func (s *v41ForwardState) prefillRoutedPipeline(ops compute.V41PrefillRoutedBackend, stats *v41PrefillRoutedStats, ubatch int) *v41PrefillRoutedPipeline {
	if s.prefillPipe == nil {
		s.prefillPipe = newV41PrefillRoutedPipeline(ops, stats, ubatch)
	}
	return s.prefillPipe
}

// drainPrefillRouted releases every staged handle the forward still holds. It runs when the forward returns,
// on success and on error, so no staging slot outlives its forward call.
func (s *v41ForwardState) drainPrefillRouted() error {
	if s == nil || s.prefillPipe == nil {
		return nil
	}
	p := s.prefillPipe
	s.prefillPipe = nil
	return p.drain()
}

// v41InstallPrefillRouted binds the fused routed prefill to one session's forward state. It runs when the
// state is bound (Session.v41State). Each refusal logs once and returns with the source unset, so the
// historical contraction runs.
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
	var dt compute.Dtype
	maxBlob := 0
	for l := 0; l < cfg.NumLayers; l++ {
		d, n, err := v41PrefillLayerBytes(l, E, m.v41PrefillProjectionSize)
		if err != nil {
			log.Printf("v41 prefill routed: not installed, fallback to historical path: %v", err)
			return
		}
		if l == 0 {
			dt = d
		} else if d != dt {
			log.Printf("v41 prefill routed: not installed, layer %d dtype differs from layer 0", l)
			return
		}
		if n > maxBlob {
			maxBlob = n
		}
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
	st.prefillRoutedSource = &v41PrefillRoutedSource{Dtype: dt, Blob: func(layer int, experts []int) ([]byte, error) {
		if !v41PrefillIsAllExperts(experts, E) {
			return build(layer, experts)
		}
		return cache.get(layer, func() ([]byte, error) { return build(layer, v41PrefillAllExperts(E)) })
	}}
	log.Printf("v41 prefill routed: prepared ubatch=%d blob_bytes=%d slots=%d", ubatch, maxBlob, v41PrefillRoutedSlots)
}
