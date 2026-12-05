package model

import (
	"errors"
	"fmt"
	"os"
	"sort"
	"strconv"

	"github.com/anthony-chaudhary/fak/internal/compute"
)

const (
	v41PrefillRoutedGateEnv = "FAK_V41_PREFILL_EXPERT_PANEL"
	v41PrefillUbatchEnv     = "FAK_V41_PREFILL_UBATCH"
	// v41PrefillUbatchDefault is the default token window of one fused routed call.
	v41PrefillUbatchDefault = 2048
)

// Fallback reasons. Each refused layer is counted under exactly one of these.
const (
	v41PrefillReasonDisabled       = "disabled"
	v41PrefillReasonSingleToken    = "single_token"
	v41PrefillReasonBackendMissing = "backend_not_fused"
	v41PrefillReasonUnqualified    = "backend_unqualified"
	v41PrefillReasonDtype          = "unsupported_dtype"
	v41PrefillReasonBadRoutes      = "bad_routes"
	v41PrefillReasonFP16Guard      = "fp16_fallback"
	v41PrefillReasonNoExperts      = "no_routed_experts"
	v41PrefillReasonCapacity       = "capacity"
)

func v41PrefillRoutedOptedIn() bool { return os.Getenv(v41PrefillRoutedGateEnv) == "1" }

func v41PrefillUbatch() int {
	v, err := strconv.Atoi(os.Getenv(v41PrefillUbatchEnv))
	if err != nil || v <= 0 {
		return v41PrefillUbatchDefault
	}
	return v
}

func v41PrefillUbatchWindows(seq, ubatch int) [][2]int {
	if seq <= 0 || ubatch <= 0 {
		return nil
	}
	var windows [][2]int
	for first := 0; first < seq; first += ubatch {
		last := first + ubatch
		if last > seq {
			last = seq
		}
		windows = append(windows, [2]int{first, last})
	}
	return windows
}

func v41PrefillRoutedDtypeOK(dt compute.Dtype) bool {
	switch dt {
	case compute.IQ1_M, compute.IQ2_XXS, compute.IQ2_XS:
		return true
	}
	return false
}

func v41PrefillRoutedGroups(perTokenPicks [][]routePick, E int) (compute.V41RoutedGroups, error) {
	T := len(perTokenPicks)
	picks := make([][]compute.V41RoutedPick, T)
	for t, row := range perTokenPicks {
		picks[t] = make([]compute.V41RoutedPick, len(row))
		for s, p := range row {
			picks[t][s] = compute.V41RoutedPick{Expert: p.expert, Weight: p.weight}
		}
	}
	return compute.V41BuildRoutedGroupsBounded(picks, T, E)
}

func v41PrefillWindowGroups(full compute.V41RoutedGroups, first, last int) compute.V41RoutedGroups {
	out := compute.V41RoutedGroups{
		Experts:  full.Experts,
		GroupOff: make([]int32, 0, len(full.GroupOff)),
	}
	out.GroupOff = append(out.GroupOff, 0)
	for u := 0; u+1 < len(full.GroupOff); u++ {
		for i := int(full.GroupOff[u]); i < int(full.GroupOff[u+1]); i++ {
			row := int(full.Rows[i])
			if row >= first && row < last {
				out.Rows = append(out.Rows, float32(row-first))
				out.Weights = append(out.Weights, full.Weights[i])
			}
		}
		out.GroupOff = append(out.GroupOff, int32(len(out.Rows)))
	}
	return out
}

// v41PrefillRoutedStats counts fused-path activity. Fallbacks is keyed by the refusal reason.
type v41PrefillRoutedStats struct {
	Layers     uint64
	Stages     uint64
	Prefetches uint64
	Runs       uint64
	Fallbacks  map[string]uint64
}

func (s *v41PrefillRoutedStats) fallback(reason string) {
	if s == nil {
		return
	}
	if s.Fallbacks == nil {
		s.Fallbacks = map[string]uint64{}
	}
	s.Fallbacks[reason]++
}

func v41PrefillRoutedAdmit(backend compute.Backend, seq int, dt compute.Dtype) (compute.V41PrefillRoutedBackend, string) {
	if !v41PrefillRoutedOptedIn() {
		return nil, v41PrefillReasonDisabled
	}
	if seq < 2 {
		return nil, v41PrefillReasonSingleToken
	}
	ops, ok := backend.(compute.V41PrefillRoutedBackend)
	if !ok {
		return nil, v41PrefillReasonBackendMissing
	}
	if !ops.V41PrefillRoutedQualified() {
		return nil, v41PrefillReasonUnqualified
	}
	if !v41PrefillRoutedDtypeOK(dt) {
		return nil, v41PrefillReasonDtype
	}
	return ops, ""
}

type v41PrefillRoutedLayerPlan struct {
	Layer  int
	Dtype  compute.Dtype
	H, I   int
	E      int
	Limit  float32
	Groups compute.V41RoutedGroups
	Blob   []byte
	X      [][]float32
}

// v41PrefillRoutedPipeline owns the staging handles of one prefill. It is not safe for concurrent use.
type v41PrefillRoutedPipeline struct {
	ops      compute.V41PrefillRoutedBackend
	stats    *v41PrefillRoutedStats
	ubatch   int
	inFlight map[int]any
}

func newV41PrefillRoutedPipeline(ops compute.V41PrefillRoutedBackend, stats *v41PrefillRoutedStats, ubatch int) *v41PrefillRoutedPipeline {
	if ubatch <= 0 {
		ubatch = v41PrefillUbatchDefault
	}
	return &v41PrefillRoutedPipeline{ops: ops, stats: stats, ubatch: ubatch, inFlight: map[int]any{}}
}

func (p *v41PrefillRoutedPipeline) prefetch(layer int, blob []byte) error {
	if _, ok := p.inFlight[layer]; ok || blob == nil {
		return nil
	}
	if err := p.ensure(layer, blob); err != nil {
		if errors.Is(err, compute.ErrV41PrefillCapacity) {
			p.stats.fallback(v41PrefillReasonCapacity)
			return nil
		}
		return err
	}
	p.stats.Prefetches++
	return nil
}

func (p *v41PrefillRoutedPipeline) drain() error {
	layers := make([]int, 0, len(p.inFlight))
	for layer := range p.inFlight {
		layers = append(layers, layer)
	}
	sort.Ints(layers)
	var first error
	for _, layer := range layers {
		handle := p.inFlight[layer]
		delete(p.inFlight, layer)
		if err := p.ops.V41PrefillRoutedRelease(handle); err != nil && first == nil {
			first = fmt.Errorf("v41 prefill routed drain layer %d: %w", layer, err)
		}
	}
	return first
}

func (p *v41PrefillRoutedPipeline) ensure(layer int, blob []byte) error {
	if _, ok := p.inFlight[layer]; ok || blob == nil {
		return nil
	}
	h, err := p.ops.V41PrefillRoutedStage(blob)
	if err != nil {
		return fmt.Errorf("v41 prefill routed stage layer %d: %w", layer, err)
	}
	p.inFlight[layer] = h
	p.stats.Stages++
	return nil
}

func (p *v41PrefillRoutedPipeline) compute(plan v41PrefillRoutedLayerPlan) (out [][]float32, handled bool, err error) {
	seq := len(plan.X)
	if seq == 0 || len(plan.Groups.Experts) == 0 {
		p.stats.fallback(v41PrefillReasonNoExperts)
		return nil, false, nil
	}
	if err := p.ensure(plan.Layer, plan.Blob); err != nil {
		if errors.Is(err, compute.ErrV41PrefillCapacity) {
			p.stats.fallback(v41PrefillReasonCapacity)
			return nil, false, nil
		}
		return nil, false, err
	}
	handle := p.inFlight[plan.Layer]
	defer func() {
		delete(p.inFlight, plan.Layer)
		if rerr := p.ops.V41PrefillRoutedRelease(handle); rerr != nil && err == nil {
			out, handled, err = nil, false, fmt.Errorf("v41 prefill routed release layer %d: %w", plan.Layer, rerr)
		}
	}()
	H := plan.H
	out = make([][]float32, seq)
	for _, w := range v41PrefillUbatchWindows(seq, p.ubatch) {
		first, last := w[0], w[1]
		groups := v41PrefillWindowGroups(plan.Groups, first, last)
		if len(groups.Rows) == 0 {
			for t := first; t < last; t++ {
				out[t] = make([]float32, H)
			}
			continue
		}
		flat := make([]float32, 0, (last-first)*H)
		for t := first; t < last; t++ {
			if len(plan.X[t]) != H {
				return nil, false, fmt.Errorf("v41 prefill routed layer %d: token %d has %d lanes, want %d", plan.Layer, t, len(plan.X[t]), H)
			}
			flat = append(flat, plan.X[t]...)
		}
		y, rerr := p.ops.V41PrefillRoutedRun(handle, plan.Dtype, H, plan.I, last-first, plan.E, flat, groups, plan.Limit)
		if errors.Is(rerr, compute.ErrV41PrefillFP16Fallback) {
			p.stats.fallback(v41PrefillReasonFP16Guard)
			return nil, false, nil
		}
		if errors.Is(rerr, compute.ErrV41PrefillCapacity) {
			p.stats.fallback(v41PrefillReasonCapacity)
			return nil, false, nil
		}
		if rerr != nil {
			return nil, false, fmt.Errorf("v41 prefill routed layer %d window [%d,%d): %w", plan.Layer, first, last, rerr)
		}
		if len(y) != (last-first)*H {
			return nil, false, fmt.Errorf("v41 prefill routed layer %d: output %d != %d", plan.Layer, len(y), (last-first)*H)
		}
		for t := first; t < last; t++ {
			off := (t - first) * H
			out[t] = append([]float32(nil), y[off:off+H]...)
		}
		p.stats.Runs++
	}
	p.stats.Layers++
	return out, true, nil
}
