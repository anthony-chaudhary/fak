package model

import (
	"fmt"
	"os"
)

// v41SpillOverlapEnv opts a graded --n-cpu-moe decode into overlapping a
// spilled layer's host routed experts with its device shared expert
// (ds41-g4-cpu-gpu-expert-overlap-20261201). Default off; only "1" selects it.
const v41SpillOverlapEnv = "FAK_V41_SPILL_OVERLAP"

// v41SpillOverlapOptedIn reads the opt-in at call time, like the other V4.1
// decode A/B switches, so one process can flip arms between sessions.
var v41SpillOverlapOptedIn = func() bool { return os.Getenv(v41SpillOverlapEnv) == "1" }

// v41SpillOverlap is one spilled layer's host routed sum, computed on its own
// goroutine while the caller runs the device shared expert. The goroutine
// touches no backend, scratch buffer or session field: it reads the packed
// tier entries (tier.mu guards their faults) and notes into the mutex-guarded
// fault ledger. A panic there is carried to the joiner and re-raised, so the
// serial path's panic semantics hold.
type v41SpillOverlap struct {
	done      chan struct{}
	sum       []float32
	err       error
	recovered any
	panicked  bool
	joined    bool
}

// settle only waits for the goroutine, raising nothing. A finish that unwinds
// before its join defers it, so the host work never outlives the layer.
func (o *v41SpillOverlap) settle() {
	if o != nil {
		<-o.done
	}
}

// join waits for the host routed sum. It is idempotent; a second call returns
// the first result and never re-raises a panic.
func (o *v41SpillOverlap) join() ([]float32, error) {
	<-o.done
	if o.joined {
		if o.panicked {
			return nil, fmt.Errorf("%w: spilled routed experts panicked", ErrV41ForwardStage)
		}
		return o.sum, o.err
	}
	o.joined = true
	if o.panicked {
		panic(o.recovered)
	}
	return o.sum, o.err
}

// v41StartSpillOverlap starts the host routed work for one decode layer, or
// returns nil to keep the serial per-pick path. It selects only when every
// pick is a graded spilled pick the device seams would decline
// (Session.expertSpilledHostCompute) and the packed host GEMV admits all three
// projections. Those picks run the same v41FullRoutedExpertProjected
// arithmetic with host BF16 rounding (the device publication is RNE too) and
// the host v41FullRoutedSum in v41RoutedSumOrder, which is the order the
// device routed sum accumulates in, so the sum is bit-identical.
//
// Admission runs here on the caller's goroutine: it reads the scratch layer
// store, manifest and tier index. ffnX and picks are copied.
func (m *Model) v41StartSpillOverlap(l int, picks []routePick, ffnX []float32, scratch *v41ProjScratch) *v41SpillOverlap {
	// Structural refusals run before the opt-in read: an environment lookup
	// allocates on some platforms, and the default decode path must not pay it.
	if m == nil || scratch == nil || scratch.gatherOps == nil || len(picks) == 0 {
		return nil
	}
	s := scratch.gatherOps.owner
	if s == nil || s.M != m || s.v41DeviceOnlyPolicy() || s.hostPathBypass != "" {
		return nil
	}
	if !v41SpillOverlapOptedIn() {
		return nil
	}
	cfg := m.Cfg
	H := cfg.HiddenSize
	if full, err := v41ForwardGeometry(cfg); err != nil || !full || H <= 0 || len(ffnX) != H {
		return nil
	}
	packed := make([]*v41HostPackedExpert, len(picks))
	stems := make([]string, len(picks))
	for slot, pick := range picks {
		if !finite32(pick.weight) {
			return nil
		}
		stem := "ffn.experts." + itoa(pick.expert)
		for _, name := range m.v41ExpertStemNames(l, stem) {
			if !s.expertSpilledHostCompute(name) {
				return nil
			}
		}
		// v41DecodeHostTriple admits the packed projection or falls back to
		// the f32 triple, whose scratch buffers must stay on this goroutine.
		_, projection := m.v41DecodeHostTriple(l, stem, scratch)
		p, ok := projection.(*v41HostPackedExpert)
		if !ok || p == nil {
			return nil
		}
		packed[slot] = p
		stems[slot] = stem
	}
	o := &v41SpillOverlap{done: make(chan struct{})}
	x := append([]float32(nil), ffnX...)
	own := append([]routePick(nil), picks...)
	go func() {
		defer close(o.done)
		defer func() {
			if r := recover(); r != nil {
				o.recovered, o.panicked = r, true
			}
		}()
		o.sum, o.err = m.v41SpillOverlapRows(l, own, stems, packed, x)
	}()
	return o
}

// v41SpillOverlapRows is the per-pick sequence the serial path runs for spilled
// picks once every device seam declined, in slot order, stopping at the first
// failing pick, then the host routed sum.
func (m *Model) v41SpillOverlapRows(l int, picks []routePick, stems []string, packed []*v41HostPackedExpert, x []float32) ([]float32, error) {
	cfg := m.Cfg
	rows := make([][]float32, len(picks))
	for slot, pick := range picks {
		p := packed[slot]
		triple := func() ([]float32, []float32, []float32, error) { return p.load(l) }
		// The packed triple sets tripleLoaded, so the down loader is never read.
		down := func() ([]float32, error) {
			return nil, v41ExpertOperationErr(l, "down", errV41ExpertResult)
		}
		y, err := m.v41FullRoutedExpertProjected(l, stems[slot], x, pick.weight, cfg, nil, nil, nil, triple, down, false, nil, p)
		if err != nil {
			return nil, err
		}
		rows[slot] = y
	}
	return v41FullRoutedSum(l, picks, rows, cfg.HiddenSize)
}

// v41SpillOverlapSharedAdd runs the device shared expert while the host routed
// sum completes, joins, then adds routed + shared with the same F32 add the
// serial path uses. The join always runs, and a routed failure outranks a
// shared one because the serial path computes routed first. On a routed
// failure the shared expert has already run; the step fails either way.
// The host GEMV keeps the model's packed worker budget: the main goroutine
// only issues device work meanwhile, and idle matmul workers park on CUDA serve.
func (m *Model) v41SpillOverlapSharedAdd(o *v41SpillOverlap, layer int, input []float32, cfg Config, routeCfg v41RouterConfig, scratch *v41ProjScratch) ([]float32, error) {
	shared, sharedErr := func() (shared []float32, err error) {
		defer func() {
			if r := recover(); r != nil {
				_, _ = o.join()
				panic(r)
			}
		}()
		return m.v41SharedExpertForStep(layer, input, cfg, scratch)
	}()
	routed, err := o.join()
	if err != nil {
		return nil, err
	}
	if sharedErr != nil {
		return nil, sharedErr
	}
	output, err := v41SharedExpertAddWith(layer, routed, shared, routeCfg, scratch.sharedAdd)
	if err != nil {
		return nil, v41StageErr(v41StageMoE, layer, err)
	}
	return output, nil
}
