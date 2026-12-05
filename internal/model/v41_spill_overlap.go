package model

import (
	"fmt"
	"os"
)

const v41SpillOverlapEnv = "FAK_V41_SPILL_OVERLAP"

var v41SpillOverlapOptedIn = func() bool { return os.Getenv(v41SpillOverlapEnv) == "1" }

type v41SpillOverlap struct {
	done      chan struct{}
	sum       []float32
	err       error
	recovered any
	panicked  bool
	joined    bool
}

func (o *v41SpillOverlap) settle() {
	if o != nil {
		<-o.done
	}
}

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

func (m *Model) v41StartSpillOverlap(l int, picks []routePick, ffnX []float32, scratch *v41ProjScratch) *v41SpillOverlap {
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
