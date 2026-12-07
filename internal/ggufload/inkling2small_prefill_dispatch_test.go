package ggufload

import (
	"testing"

	"github.com/anthony-chaudhary/fak/internal/compute"
	"github.com/anthony-chaudhary/fak/internal/model"
)

type ink2SmallAttendCall struct {
	ap      compute.Ink2AttnParams
	extent  int
	window  int
	cap     int
	pos0, T int
}

type ink2SmallExpertCall struct {
	grouped bool
	dtype   compute.Dtype
	rows    int
	nexp    int
	npairs  int
	filled  bool
}

// ink2SmallPrefillDev records GQA attention params and IQ4_XS expert prefill
// dispatches without requiring CUDA/Metal hardware.
type ink2SmallPrefillDev struct {
	compute.Inkling2Device
	compute.Inkling2PrefillDevice
	groupedOK   bool
	qkvCalls    []ink2SmallAttendCall
	attendCalls []ink2SmallAttendCall
	expertCalls []ink2SmallExpertCall
}

func (d *ink2SmallPrefillDev) Ink2SigmoidMul(x, gate ink2Ref, n int) error              { return nil }
func (d *ink2SmallPrefillDev) Ink2PRMS(x, w, y ink2Ref, rows, n int, eps float32) error { return nil }
func (d *ink2SmallPrefillDev) Ink2PMix(states []ink2Ref, queries ink2Ref, nq int, out ink2Ref, h, T int) error {
	return nil
}
func (d *ink2SmallPrefillDev) Ink2PMatMul(w compute.Tensor, x, y ink2Ref, rows int) error {
	return nil
}
func (d *ink2SmallPrefillDev) Ink2PMatMulGated(w compute.Tensor, x, gate, y ink2Ref, rows int) error {
	return nil
}
func (d *ink2SmallPrefillDev) Ink2PConv(x, w, dyn, hist, y, resid ink2Ref, dim, heads, kernel int, norm float32, T int) error {
	return nil
}
func (d *ink2SmallPrefillDev) Ink2PQKVPost(q, r, k, v, qclip, relClip, kc, vc ink2Ref, ap compute.Ink2AttnParams, cap, pos0, T int) error {
	d.qkvCalls = append(d.qkvCalls, ink2SmallAttendCall{ap: ap, cap: cap, pos0: pos0, T: T})
	return nil
}
func (d *ink2SmallPrefillDev) Ink2PAttend(q, r, sinks, relBias, kc, vc, out ink2Ref, ap compute.Ink2AttnParams, extent, window, cap, pos0, T int) error {
	d.attendCalls = append(d.attendCalls, ink2SmallAttendCall{ap: ap, extent: extent, window: window, cap: cap, pos0: pos0, T: T})
	return nil
}
func (d *ink2SmallPrefillDev) Ink2PRoute(logits, bias, ids, wts ink2Ref, nexp, k int, scale float32, T int) error {
	return nil
}
func (d *ink2SmallPrefillDev) Ink2PSitu(gu, out ink2Ref, npairs, width, padK int, beta, linearBeta float64) error {
	return nil
}
func (d *ink2SmallPrefillDev) Ink2PCombine(down, wts, out ink2Ref, k, hidden, T int) error {
	return nil
}
func (d *ink2SmallPrefillDev) Ink2PExpertGrouped(w compute.Tensor, rows, nexp int, ids, x ink2Ref, xDiv, xStride int, y ink2Ref, npairs int, scale, scratch ink2Ref, filled bool) (bool, error) {
	d.expertCalls = append(d.expertCalls, ink2SmallExpertCall{
		grouped: true, dtype: w.Dtype, rows: rows, nexp: nexp, npairs: npairs, filled: filled,
	})
	if !d.groupedOK {
		return false, nil
	}
	return true, nil
}
func (d *ink2SmallPrefillDev) Ink2PExpertSorted(w compute.Tensor, rows, nexp int, ids, x ink2Ref, xDiv, xStride int, y ink2Ref, npairs int, scale, scratch, idx, xBuf, yBuf ink2Ref) (bool, error) {
	d.expertCalls = append(d.expertCalls, ink2SmallExpertCall{
		grouped: false, dtype: w.Dtype, rows: rows, nexp: nexp, npairs: npairs,
	})
	return true, nil
}

func ink2SmallPrefillFixture(t *testing.T, groupedOK, groupedFlag bool) (*ink2Prefill, *ink2SmallPrefillDev) {
	t.Helper()
	const (
		hidden      = 256
		heads       = 24
		kvHeads     = 4 // Inkling-2-Small GQA ratio = 24 / 4 = 6
		headDim     = 128
		experts     = 8
		expertsUsed = 2
		expertWidth = 256
		convK       = 3
		T           = 8
	)
	hp := model.Inkling2LoopHParams{
		Layers:        2,
		Hidden:        hidden,
		Heads:         heads,
		KVHeads:       kvHeads,
		HeadDim:       headDim,
		Experts:       experts,
		ExpertsUsed:   expertsUsed,
		ExpertWidth:   expertWidth,
		AttnResBlock:  6,
		SlidingWindow: 1024,
		RelLength:     4,
		RelExtent:     8,
		ConvKernel:    convK,
		LocalLayer:    []bool{false, true},
	}
	mkExpert := func(rows int) ink2Experts {
		return ink2Experts{
			stack: compute.Tensor{Dtype: compute.IQ4_XS, Shape: []int{experts * rows, hidden}},
			padK:  expertWidth,
		}
	}
	mkLayer := func() ink2Layer {
		return ink2Layer{
			wq:     ink2Mat{rows: heads * headDim},
			wk:     ink2Mat{rows: kvHeads * headDim},
			wv:     ink2Mat{rows: kvHeads * headDim},
			wo:     ink2Mat{rows: hidden},
			rel:    ink2Mat{rows: heads * hp.RelLength},
			sink:   ink2Mat{rows: heads},
			gate:   ink2Mat{rows: heads * headDim},
			kconv:  ink2Mat{rows: kvHeads * headDim * convK},
			vconv:  ink2Mat{rows: kvHeads * headDim * convK},
			router: ink2Mat{rows: experts},
			gateUp: mkExpert(2 * expertWidth),
			down:   mkExpert(hidden),
		}
	}
	dev := &ink2SmallPrefillDev{groupedOK: groupedOK}
	s := &inkling2Resident{
		dev:    dev,
		hp:     hp,
		layers: []ink2Layer{mkLayer(), mkLayer()},
		caps:   []int{64, 64},
		kc:     make([]ink2Ref, 2),
		vc:     make([]ink2Ref, 2),
		hist:   make([]ink2Ref, 2),
	}
	p := &ink2Prefill{
		s:          s,
		pd:         dev,
		T:          T,
		keepFloats: 1 << 20,
		scrFloats:  1 << 20,
		grouped:    groupedFlag,
	}
	return p, dev
}

// TestInkling2SmallGQA6AndIQ4XSPrefillDispatch locks Inkling-2-Small's GQA
// ratio (24/4 = 6) and IQ4_XS expert stack prefill dispatch across both global
// and local SWA layers so decode-only blindspots cannot recur.
// fak-test:runtime fast est=10ms lane=default
func TestInkling2SmallGQA6AndIQ4XSPrefillDispatch(t *testing.T) {
	t.Run("grouped_fallback_to_sorted_IQ4_XS", func(t *testing.T) {
		p, dev := ink2SmallPrefillFixture(t, false, true)
		var blocks []ink2Ref
		cur := p.hold(p.T * p.s.hp.Hidden)
		cur = p.layer(0, 0, cur, &blocks, nil, nil)
		cur = p.layer(1, 1, cur, &blocks, nil, nil)
		if p.s.err != nil {
			t.Fatalf("prefill layer failed: %v", p.s.err)
		}
		if len(dev.qkvCalls) != 2 || len(dev.attendCalls) != 2 {
			t.Fatalf("qkvCalls=%d attendCalls=%d, want 2/2", len(dev.qkvCalls), len(dev.attendCalls))
		}
		for i, c := range dev.attendCalls {
			if c.ap.Heads != 24 || c.ap.KVHeads != 4 || c.ap.Heads/c.ap.KVHeads != 6 {
				t.Fatalf("layer %d attend GQA = %d/%d, want 24/4 (ratio 6)", i, c.ap.Heads, c.ap.KVHeads)
			}
			if c.T != 8 {
				t.Fatalf("layer %d attend T = %d, want 8", i, c.T)
			}
			wantGlobal := i == 0
			if c.ap.Global != wantGlobal {
				t.Fatalf("layer %d Global = %v, want %v", i, c.ap.Global, wantGlobal)
			}
		}
		// Each layer tries grouped gateUp -> falls back to sorted, then grouped down -> falls back to sorted.
		if len(dev.expertCalls) != 8 { //boundarylint:ignore CHANGE_DETECTOR_TEST the prefill fixture makes a fixed 8 grouped expert calls
			t.Fatalf("expertCalls = %d, want 8", len(dev.expertCalls))
		}
		for i, ec := range dev.expertCalls {
			if ec.dtype != compute.IQ4_XS {
				t.Fatalf("expert call %d dtype = %s, want IQ4_XS", i, ec.dtype)
			}
			wantGrouped := i%2 == 0
			if ec.grouped != wantGrouped {
				t.Fatalf("expert call %d grouped = %v, want %v", i, ec.grouped, wantGrouped)
			}
		}
	})

	t.Run("grouped_supported_and_opt_out", func(t *testing.T) {
		p, dev := ink2SmallPrefillFixture(t, true, true)
		var blocks []ink2Ref
		p.layer(0, 0, p.hold(p.T*p.s.hp.Hidden), &blocks, nil, nil)
		if p.s.err != nil {
			t.Fatalf("grouped IQ4_XS prefill failed: %v", p.s.err)
		}
		if len(dev.expertCalls) != 2 || !dev.expertCalls[0].grouped || !dev.expertCalls[1].grouped || !dev.expertCalls[1].filled {
			t.Fatalf("unexpected grouped expert calls: %+v", dev.expertCalls)
		}

		p2, dev2 := ink2SmallPrefillFixture(t, true, false)
		var blocks2 []ink2Ref
		p2.layer(0, 0, p2.hold(p2.T*p2.s.hp.Hidden), &blocks2, nil, nil)
		if p2.s.err != nil {
			t.Fatalf("sorted-only IQ4_XS prefill failed: %v", p2.s.err)
		}
		if len(dev2.expertCalls) != 2 || dev2.expertCalls[0].grouped || dev2.expertCalls[1].grouped {
			t.Fatalf("expected sorted-only IQ4_XS calls when grouped=false, got %+v", dev2.expertCalls)
		}
	})
}
