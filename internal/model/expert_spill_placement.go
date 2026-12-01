package model

import (
	"errors"
	"fmt"
	"sort"
	"strings"
)

// expert_spill_placement.go — R1 of the activated-expert offload ladder (#5612, epic #5606):
// give the graded-spill sizing math a CALLER, and give the split kernel a GRADE.
//
// Two halves of one knob had shipped separately and never met: expert_spill_fit.go (#5281) computed
// N — how many MoE layers' experts to move to host RAM so the device-resident remainder fits a
// measured byte budget — with no caller outside its tests, while splitKernel (moe_offload.go) only
// ever received isExpertWeight, a layer-blind name test, so live placement was all-or-nothing.
// This file joins them: it reads the layer ordinal back out of a canonical tensor name, orders the
// model's MoE layers, and turns "spill the first N" into a predicate splitKernel can run. It also
// builds the ExpertSpillBudget from a LOADED model's actual resident bytes (measured, not
// estimated) and derives the byte budget for R0's routed-expert ring (#5611) from the same
// arithmetic.
//
// Prior art: the graded host/device expert split borrows llama.cpp's `--n-cpu-moe N` semantics
// verbatim, including "first N layers", so an operator carrying a working llama.cpp number gets the
// same placement here. The distinct axis is DeepEP / TensorRT-LLM expert-parallel dispatch, which
// spreads experts ACROSS ranks (#971, #3886) rather than choosing a host-vs-device home within one
// rank; the two compose and neither substitutes for the other.
//
// The three placements compose: the first N layers' ROUTED experts run on the HOST kernel (spill),
// the remaining layers' ROUTED experts are DEVICE-resident but BOUNDED by the ring, and the dense
// base plus the always-on shared expert are device-resident and permanent. Default is unchanged:
// with ExpertSpillLayers <= 0 the predicate is exactly hostOffloadWeight, and with
// ExpertRingBytes == 0 there is no ring.

// expertLayerIndex reads the layer ordinal out of a canonical tensor name — "model.layers.<L>."
// (layerPrefix, weights.go) — which is what makes a layer-GRADED placement predicate possible from
// the name alone. ok is false for any name with no layer segment (embeddings, lm_head, the final
// norm) or a non-numeric one: a caller must decide what an unnumbered weight means rather than be
// handed a silent 0, because layer 0 is the FIRST thing a graded spill moves.
func expertLayerIndex(name string) (int, bool) {
	const seg = "model.layers."
	i := strings.Index(name, seg)
	if i < 0 {
		return 0, false
	}
	rest := name[i+len(seg):]
	j := strings.IndexByte(rest, '.')
	if j <= 0 || j > 9 { // >9 digits is not a layer ordinal; refuse rather than overflow
		return 0, false
	}
	n := 0
	for k := 0; k < j; k++ {
		c := rest[k]
		if c < '0' || c > '9' {
			return 0, false
		}
		n = n*10 + int(c-'0')
	}
	return n, true
}

// MoEExpertLayers returns the ASCENDING layer ordinals that actually carry routed expert weights in
// this loaded model. It is the spill ORDER: `--n-cpu-moe N` moves the first N of these, so the list
// must be the real MoE layer set and not 0..NumLayers — a hybrid checkpoint's first
// FirstKDenseReplace layers are dense (moe.go), and counting them would silently spill N-k layers
// when the operator asked for N.
//
// It walks the same resident stores MoEResidentWeightBytes tallies, so the layer set and the byte
// accounting share one source of truth: a layer appears here iff its expert bytes are in that
// partition's expert term.
func (m *Model) MoEExpertLayers() []int {
	if m == nil {
		return nil
	}
	seen := map[int]bool{}
	note := func(name string) {
		if !isRoutedExpertTensor(name) {
			return
		}
		if l, ok := expertLayerIndex(name); ok {
			seen[l] = true
		}
	}
	for name := range m.q4kw {
		note(name)
	}
	for name := range m.q2w {
		note(name)
	}
	for name := range m.q8w {
		note(name)
	}
	for name := range m.kqw {
		note(name)
	}
	for name := range m.manifest {
		note(name)
	}
	if len(seen) == 0 {
		return nil
	}
	out := make([]int, 0, len(seen))
	for l := range seen {
		out = append(out, l)
	}
	sort.Ints(out)
	return out
}

// ExpertSpillBudgetFor builds the sizing input (ExpertSpillBudget) for THIS loaded model against a
// measured device byte budget — the bridge that #5281's math was missing. The three byte terms come
// from the model's real residency:
//
//	MoELayers           = len(MoEExpertLayers())          — the layers a spill can actually move
//	ExpertBytesPerLayer = routed expert bytes / MoELayers  — rounded UP, see below
//	DeviceBaseBytes     = the replicated remainder         — dense + attention + router + lm_head
//	                                                          + the always-on shared expert
//
// The per-layer cost is rounded UP so an uneven checkpoint is never UNDER-counted: over-counting
// spills one layer too many (costs throughput); under-counting admits a model that then OOMs on the
// device (costs the serve). Fail-closed in the direction that keeps the serve alive.
//
// ok is false when nothing is resident or the model has no routed-expert layers at all — the caller
// then leaves placement untouched rather than sizing against a zero footprint.
func (m *Model) ExpertSpillBudgetFor(deviceBudgetBytes int64) (ExpertSpillBudget, bool) {
	replicated, expert, ok := m.MoEResidentWeightBytes()
	if !ok {
		return ExpertSpillBudget{}, false
	}
	layers := m.MoEExpertLayers()
	if len(layers) == 0 || expert <= 0 {
		return ExpertSpillBudget{}, false
	}
	n := int64(len(layers))

	layerCosts := make([]int64, len(layers))
	layerIdx := make(map[int]int, len(layers))
	for idx, l := range layers {
		layerIdx[l] = idx
	}
	addLayer := func(name string, b int64) {
		if b <= 0 || !isRoutedExpertTensor(name) {
			return
		}
		if l, ok := expertLayerIndex(name); ok {
			if idx, found := layerIdx[l]; found {
				layerCosts[idx] += b
			}
		}
	}
	for name, qt := range m.q4kw {
		addLayer(name, int64(len(qt.raw)))
	}
	for name, qt := range m.q2w {
		addLayer(name, int64(len(qt.raw))+int64(len(qt.q))+int64(len(qt.d))*4)
	}
	q8Mu.RLock()
	for name, qt := range m.q8w {
		addLayer(name, int64(len(qt.q))+int64(len(qt.d))*4)
	}
	q8Mu.RUnlock()
	tiedQ6K := m.tiedQ6KHead()
	for name, qt := range m.kqw {
		if qt == tiedQ6K {
			continue
		}
		addLayer(name, int64(len(qt.residentRawSnapshot())))
	}
	for name, meta := range m.manifest {
		addLayer(name, int64(meta.Nbytes))
	}

	return ExpertSpillBudget{
		MoELayers:           len(layers),
		ExpertBytesPerLayer: (expert + n - 1) / n,
		ExpertBytesByLayer:  layerCosts,
		DeviceBaseBytes:     replicated,
		BudgetBytes:         deviceBudgetBytes,
	}, true
}

// RingBytesAt reports the byte budget to hand R0's routed-expert ring (Session.ExpertRingBytes)
// when N layers spill to host: the device bytes left over after the always-resident dense base,
// capped at what the non-spilled expert layers would occupy if they were ALL resident.
//
// The cap is the point: below it the ring is a genuine bound (only the activated working set is
// resident and the coldest pages out); at or above it every non-spilled expert fits and the ring
// never evicts — a bound that is never reached costs nothing. A budget smaller than the dense base
// yields 0, which disables the ring, so a device that cannot even hold the base falls back to the
// unchanged path — the refusal belongs to preflight, not to the residency policy.
func (b ExpertSpillBudget) RingBytesAt(n int) int64 {
	if n < 0 {
		n = 0
	}
	if n > b.MoELayers {
		n = b.MoELayers
	}
	avail := b.BudgetBytes - b.DeviceBaseBytes
	if avail <= 0 {
		return 0
	}
	var want int64
	if b.ExpertBytesByLayer != nil {
		for i := n; i < b.MoELayers; i++ {
			want += b.ExpertBytesByLayer[i]
		}
	} else {
		want = int64(b.MoELayers-n) * b.ExpertBytesPerLayer
	}
	if want < avail {
		return want
	}
	return avail
}

// ExpertSpillPlacement is one resolved placement decision for a loaded model on a measured device:
// how many MoE layers spill to host, what that leaves device-resident, and how many bytes the routed
// expert ring gets. It is the single object a serve applies (ApplyExpertSpillPlacement) so the three
// coupled knobs — the split predicate's grade, the ring budget, and whether the split runs at all —
// can never drift out of agreement with each other.
type ExpertSpillPlacement struct {
	// Budget is the sizing input this plan was resolved against (measured, per ExpertSpillBudgetFor).
	Budget ExpertSpillBudget
	// Fit is the sizing result: SpillLayers is N, and Fits reports whether the device-resident
	// remainder is within the budget. Fits=false spilled everything it could and still does not fit
	// the dense base — the caller refuses, it does not silently serve.
	Fit ExpertSpillFit
	// RingBytes is the routed-expert ring budget (Session.ExpertRingBytes) implied by this spill; 0
	// leaves the ring off and the device-side experts on the unbounded permanent path.
	RingBytes int64
	// spilled is Fit.SpillLayers resolved into the layer-ordinal SET the split predicate tests,
	// computed ONCE here rather than per session: resolving it walks every resident tensor name
	// (~70k on a 753B checkpoint), a per-session cost on a path that builds a session per request.
	// nil means ungraded (see spilledExpertLayers).
	spilled map[int]bool
	// graded is true only for a placement presolved by NewGradedExpertSpillPlacement (the streamed
	// cpu-offload arm). The resident --n-cpu-moe path also yields a non-nil spilled set for a partial
	// N, but it must keep its historical ring path, so the graded-only device bypass keys off this.
	graded bool
}

// ResolveExpertSpillPlacement resolves the graded placement for this model against a measured
// device byte budget. userN < 0 selects AUTO (AutoFitExpertSpill: the smallest N that fits,
// fail-closed to the maximal spill when even that cannot); userN >= 0 is an explicit operator N and
// is REFUSED with *ExpertSpillRangeError when out of [0, MoELayers] — a typo must never silently
// clamp into a residency nobody asked for.
//
// ok=false (with a nil error) means this model has no gradeable expert residency — dense, unloaded,
// or no routed experts in any resident store — and the caller must leave placement untouched.
func (m *Model) ResolveExpertSpillPlacement(deviceBudgetBytes int64, userN int) (ExpertSpillPlacement, bool, error) {
	if m != nil && m.presolvedExpertSpill != nil {
		// A graded plan was presolved before the load (SetExpertSpillPlacement). Its budget was
		// measured then and its tier is already bounded by it, so re-sizing here could only disagree.
		p := *m.presolvedExpertSpill
		if userN >= 0 && userN != p.Fit.SpillLayers {
			return ExpertSpillPlacement{}, false, fmt.Errorf("model: expert spill N = %d, but this model was loaded with a graded placement of N = %d; restart the serve with the matching grade", userN, p.Fit.SpillLayers)
		}
		return p, true, nil
	}
	b, ok := m.ExpertSpillBudgetFor(deviceBudgetBytes)
	if !ok {
		return ExpertSpillPlacement{}, false, nil
	}
	var (
		fit ExpertSpillFit
		err error
	)
	if userN < 0 {
		fit, err = AutoFitExpertSpill(b)
	} else {
		fit, err = ResolveExpertSpill(b, userN)
	}
	if err != nil {
		return ExpertSpillPlacement{}, false, err
	}
	return ExpertSpillPlacement{
		Budget:    b,
		Fit:       fit,
		RingBytes: b.RingBytesAt(fit.SpillLayers),
		spilled:   m.spilledExpertLayers(fit.SpillLayers),
	}, true, nil
}

// spilledExpertLayers resolves "spill the first n MoE layers" into the layer-ordinal SET a
// placement predicate can test in O(1). nil is the UNGRADED answer and covers both endpoints —
// n <= 0 and n >= the MoE layer count (spilling every layer IS the layer-blind hostOffloadWeight) —
// so the caller has one nil check rather than two range checks, and the default path allocates
// nothing.
func (m *Model) spilledExpertLayers(n int) map[int]bool {
	if n <= 0 {
		return nil
	}
	layers := m.MoEExpertLayers()
	if n >= len(layers) {
		return nil
	}
	spilled := make(map[int]bool, n)
	for _, l := range layers[:n] {
		spilled[l] = true
	}
	return spilled
}

// gradedExpertSpillPredicate turns a resolved spill set into the predicate splitKernel runs.
//
// An empty set returns hostOffloadWeight itself — byte-for-byte the ungraded pre-#5612 predicate
// over ROUTED experts, not a wrapper that reproduces it — so the default path keeps its exact
// identity and cost. Otherwise a ROUTED expert weight goes to host only when its layer is in the
// set; a NON-routed weight never does, and a routed expert weight whose name carries no parseable
// layer ordinal spills — the memory-safe direction, since the device is the scarce side and an
// unplaceable name must not silently consume VRAM the plan did not budget.
//
// The shared expert is pinned to the device on BOTH arms (#1304): it is active on every token
// (hit rate 1.0), so spilling it would pay a miss on every token. isSharedExpertWeight is an
// explicit early-false before the routed test, keeping the property regardless of how
// expertLayerIndex would classify it.
func gradedExpertSpillPredicate(spilled map[int]bool) func(string) bool {
	if len(spilled) == 0 {
		return hostOffloadWeight
	}
	return func(name string) bool {
		if isSharedExpertWeight(name) {
			return false
		}
		if !isRoutedExpertWeight(name) {
			return false
		}
		l, ok := expertLayerIndex(name)
		if !ok {
			return true
		}
		return spilled[l]
	}
}

// ApplyExpertSpillPlacement installs a resolved plan on this session: the spill count grades the
// split predicate, and the ring budget bounds what the non-spilled experts may hold on the device.
// It enables the split exactly when the plan moves layers. A zero-layer spill restores all-device
// placement, including when an earlier plan or the legacy offload flag enabled the split.
//
// Applying a plan REPLACES any earlier one, so a session re-planned mid-life cannot keep running the
// previous grade. It installs the predicate the plan already resolved rather than clearing it for a
// lazy rebuild: a served session is built per REQUEST, and rebuilding would re-walk every resident
// tensor name each time for an answer that cannot change.
func (s *Session) ApplyExpertSpillPlacement(p ExpertSpillPlacement) {
	if s == nil {
		return
	}
	s.ExpertSpillLayers = p.Fit.SpillLayers
	s.ExpertRingBytes = p.RingBytes
	s.CPUOffloadExperts = p.Fit.SpillLayers > 0
	s.spillOnHost = gradedExpertSpillPredicate(p.spilled)
	// A graded plan that spills nothing (N=0) is not a grade: nothing is routed around the ring.
	s.expertSpillGraded = p.graded && p.spilled != nil
	s.armPrefillExpertWarmFromEnv()
}

// expertSpillOnHost is the placement predicate splitKernel runs — hostOffloadWeight GRADED by layer:
//
//	ExpertSpillLayers <= 0      -> hostOffloadWeight, byte-for-byte the ungraded pre-#5612 predicate
//	ExpertSpillLayers >= MoELayers -> also hostOffloadWeight (spilling every layer IS the ungraded case)
//	0 < N < MoELayers           -> only the FIRST N MoE layers' ROUTED experts go to host
//
// "First N" is over the model's real MoE layer ordinals (MoEExpertLayers), matching llama.cpp's
// `--n-cpu-moe N`. A routed expert weight whose name carries no parseable layer ordinal spills —
// the memory-safe direction. The always-on shared expert is pinned DEVICE-resident on every arm
// (#1304), so it is never streamed as a miss.
//
// The predicate is built once per session and memoized: it is consulted per GEMM, and rebuilding it
// would re-walk every resident tensor name on a 753B checkpoint each time. A session configured by
// ApplyExpertSpillPlacement already carries the resolved predicate; this lazy arm serves a session
// whose grade was assigned to the field directly.
func (s *Session) expertSpillOnHost() func(string) bool {
	if s.spillOnHost == nil {
		s.spillOnHost = gradedExpertSpillPredicate(s.M.spilledExpertLayers(s.ExpertSpillLayers))
	}
	return s.spillOnHost
}

// ErrExpertSpillUnfit reports that a graded placement cannot make the device-resident remainder fit
// the measured budget, so the serve must refuse rather than load a residency that will not fit.
var ErrExpertSpillUnfit = errors.New("model: graded expert spill does not fit the device budget")

// NewGradedExpertSpillPlacement resolves a graded placement from the checkpoint's own layer
// geometry BEFORE the model is loaded (#ds41 ncpumoe). A streamed checkpoint keeps its routed
// experts off the resident stores, so ResolveExpertSpillPlacement has nothing to walk; the caller
// instead passes the MoE layer ordinals (ascending) and their indexed expert bytes, which
// ExpertCheckpointTier.ExpertLayerBytes reports without payload IO.
//
// userN < 0 is AUTO (the smallest N that fits). userN >= 0 is an explicit count, honored exactly or
// refused by *ExpertSpillRangeError. The spilled set is the first N ordinals of layers, the same
// `--n-cpu-moe` order the resident path uses; N == len(layers) spills every layer.
//
// It REFUSES, wrapping ErrExpertSpillUnfit, when the remainder does not fit the budget, and when
// fewer than all layers are device-resident but the ring cannot hold one expert group (RingBytes
// is 0): a non-spilled expert with no bounded ring would fall back to the unbounded permanent path.
func NewGradedExpertSpillPlacement(layers []int, layerBytes []int64, deviceBaseBytes, deviceBudgetBytes int64, userN int) (ExpertSpillPlacement, error) {
	if len(layers) == 0 || len(layers) != len(layerBytes) {
		return ExpertSpillPlacement{}, fmt.Errorf("model: graded expert spill needs one byte count per MoE layer (layers=%d bytes=%d)", len(layers), len(layerBytes))
	}
	var total int64
	for _, c := range layerBytes {
		if c < 0 || total > (1<<62)-c {
			return ExpertSpillPlacement{}, fmt.Errorf("model: graded expert spill: per-layer expert bytes out of range")
		}
		total += c
	}
	n := int64(len(layers))
	b := ExpertSpillBudget{
		MoELayers:           len(layers),
		ExpertBytesPerLayer: (total + n - 1) / n,
		ExpertBytesByLayer:  append([]int64(nil), layerBytes...),
		DeviceBaseBytes:     deviceBaseBytes,
		BudgetBytes:         deviceBudgetBytes,
	}
	var (
		fit ExpertSpillFit
		err error
	)
	if userN < 0 {
		fit, err = AutoFitExpertSpill(b)
	} else {
		fit, err = ResolveExpertSpill(b, userN)
	}
	if err != nil {
		return ExpertSpillPlacement{}, err
	}
	if !fit.Fits {
		return ExpertSpillPlacement{}, fmt.Errorf("%w: base %d + resident experts exceed budget %d at N = %d", ErrExpertSpillUnfit, deviceBaseBytes, deviceBudgetBytes, fit.SpillLayers)
	}
	ring := b.RingBytesAt(fit.SpillLayers)
	if fit.SpillLayers < len(layers) && ring <= 0 {
		return ExpertSpillPlacement{}, fmt.Errorf("%w: no device ring budget remains for the %d resident expert layer(s) at N = %d", ErrExpertSpillUnfit, len(layers)-fit.SpillLayers, fit.SpillLayers)
	}
	var spilled map[int]bool
	if fit.SpillLayers > 0 {
		spilled = make(map[int]bool, fit.SpillLayers)
		for _, l := range layers[:fit.SpillLayers] {
			spilled[l] = true
		}
	}
	return ExpertSpillPlacement{Budget: b, Fit: fit, RingBytes: ring, spilled: spilled, graded: true}, nil
}

// SetExpertSpillPlacement installs a placement presolved before the load (NewGradedExpertSpillPlacement)
// on this model. ResolveExpertSpillPlacement then returns it for AUTO or for the same N, and refuses
// any other explicit N, so the planner cannot re-grade a tier that was already loaded under one grade.
func (m *Model) SetExpertSpillPlacement(p ExpertSpillPlacement) {
	if m == nil {
		return
	}
	m.presolvedExpertSpill = &p
}

// expertSpilledTransient reports whether a routed-expert pick on the device seam belongs to a SPILLED
// layer of a graded placement. Such a pick must not be staged into the bounded device ring: its layer
// is host-resident by plan, so it takes the transient one-pick upload instead, which keeps live
// device bytes bounded by the in-flight picks rather than by the spill count.
func (s *Session) expertSpilledTransient(name string) bool {
	return s != nil && s.expertSpillGraded && s.CPUOffloadExperts && s.Backend != nil &&
		isRoutedExpertWeight(name) && s.expertSpillOnHost()(name)
}

// expertSpilledHostCompute reports whether a graded spilled pick is computed on the HOST instead of
// uploaded transiently. It is true only when all three hold:
//   - the model opted into the packed host GEMV (SetHostExpertPackedGEMV);
//   - the session is inside stepV41's single-token decode (expertHostDecodeStep), the only route
//     whose host fallback is the packed decode triple (v41DecodeHostTriple);
//   - the pick's layer has a bit-exact device-order host kernel
//     (ExpertCheckpointTier.deviceOrderHostExpert: IQ2_XXS today).
//
// The device seams then decline the pick, and the V4.1 host triple runs the packed multithreaded
// projection over the tier's host-retained bytes, as llama.cpp's --n-cpu-moe computes its spilled
// experts on the CPU. Everything else keeps the transient upload, so host compute never changes
// the greedy output.
func (s *Session) expertSpilledHostCompute(name string) bool {
	return s.expertSpilledTransient(name) && s.expertHostDecodeStep && s.M != nil &&
		s.M.HostExpertPackedWorkers() > 0 && s.M.hostPackedTierOnly(name) && s.M.expertCheckpoint.deviceOrderHostExpert(name)
}

// hostPackedTierOnly mirrors the packed decode plan's per-name admission for all three
// projections of name's expert: a manifest or resident hit on any of them makes the packed plan
// decline, so neither seam may decline either.
func (m *Model) hostPackedTierOnly(name string) bool {
	for _, n := range expertProjectionSiblings(name) {
		if _, present := m.manifest[n]; present {
			return false
		}
		if _, _, resident := m.residentShape(n); resident {
			return false
		}
		if !m.expertCheckpoint.Has(n) {
			return false
		}
	}
	return true
}

// expertProjectionSiblings returns the gate, up and down names of the expert that name belongs to,
// for both the V4.1 spelling (w1/w3/w2) and the gate_proj/up_proj/down_proj spelling. An
// unrecognized name returns just itself.
func expertProjectionSiblings(name string) []string {
	for _, set := range [...][3]string{
		{".w1.weight", ".w3.weight", ".w2.weight"},
		{".gate_proj.weight", ".up_proj.weight", ".down_proj.weight"},
	} {
		for _, suffix := range set {
			if strings.HasSuffix(name, suffix) {
				stem := name[:len(name)-len(suffix)]
				return []string{stem + set[0], stem + set[1], stem + set[2]}
			}
		}
	}
	return []string{name}
}

// SpilledLayerOrdinals returns the MoE layer ordinals this placement moves to host RAM, ascending.
// It is the set a streamed load passes to the checkpoint tier (ggufload.WithSpilledExpertLayers), so
// the tier's retention and the session's placement grade come from one resolved source. nil means
// nothing spilled.
func (p ExpertSpillPlacement) SpilledLayerOrdinals() []int {
	if len(p.spilled) == 0 {
		return nil
	}
	out := make([]int, 0, len(p.spilled))
	for l := range p.spilled {
		out = append(out, l)
	}
	sort.Ints(out)
	return out
}
