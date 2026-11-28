package ggufload

import (
	"testing"

	"github.com/anthony-chaudhary/fak/internal/compute"
)

type fakeQ8MMQCall struct {
	rows     int
	quantize bool
	qOff     int
}

type fakeQ8MMQDevice struct {
	compute.Inkling2VerifyDevice
	calls       []fakeQ8MMQCall
	legacyCalls int
}

func (f *fakeQ8MMQDevice) Ink2VQ8MMQ(w compute.Tensor, x, q, y compute.Ink2Ref, rows int, quantize bool) (bool, error) {
	f.calls = append(f.calls, fakeQ8MMQCall{rows: rows, quantize: quantize, qOff: q.Off})
	return true, nil
}

func (f *fakeQ8MMQDevice) Ink2VQ8Rows(w compute.Tensor, x, gate, q, y compute.Ink2Ref, rows int, quantize bool) (bool, error) {
	f.legacyCalls++
	return true, nil
}

// fak-test:runtime fast est=50ms lane=default
func TestInk2PrefillQ8MMQDispatchAndCache(t *testing.T) {
	be := compute.Pick("cpu-ref")
	if be == nil {
		t.Fatalf("pick cpu-ref returned nil")
	}
	scrT := compute.NewF32(be, []int{1 << 20}, make([]float32, 1<<20))
	wT := compute.NewQ8(be, []int{256, 256}, make([]int8, 256*256), make([]float32, 256*(256/32)), 32)

	scr := compute.Ink2At(scrT, 0)
	m := ink2Mat{t: wT, rows: 256, cols: 256}

	t.Run("default_off_without_opt_in_env", func(t *testing.T) {
		t.Setenv("FAK_MATCHED_VERIFY_Q8_MMQ", "")
		t.Setenv("FAK_MATCHED_ORDINARY_Q8_MMQ", "")
		dev := &fakeQ8MMQDevice{}
		p := &ink2Prefill{
			s:         &inkling2Resident{},
			vd:        dev,
			T:         8,
			verify:    true,
			scr:       scr,
			scrFloats: 1 << 20,
		}
		x := p.tmp(8 * 256)
		p.mm(m, x)
		if len(dev.calls) != 0 || dev.legacyCalls != 1 {
			t.Fatalf("expected legacy fallback only when env unset, got mmq=%d legacy=%d", len(dev.calls), dev.legacyCalls)
		}
	})

	t.Run("verify_threshold_and_cache", func(t *testing.T) {
		t.Setenv("FAK_MATCHED_VERIFY_Q8_MMQ", "1")
		t.Setenv("FAK_MATCHED_ORDINARY_Q8_MMQ", "")
		dev := &fakeQ8MMQDevice{}
		p := &ink2Prefill{
			s:         &inkling2Resident{},
			vd:        dev,
			T:         8,
			verify:    true,
			scr:       scr,
			scrFloats: 1 << 20,
		}
		x := p.tmp(8 * 256)
		p.mm(m, x)
		p.mm(m, x)
		if len(dev.calls) != 2 {
			t.Fatalf("got %d Ink2VQ8MMQ calls, want 2", len(dev.calls))
		}
		if !dev.calls[0].quantize || dev.calls[1].quantize {
			t.Fatalf("expected quantize=[true,false], got [%v,%v]", dev.calls[0].quantize, dev.calls[1].quantize)
		}
		if dev.calls[0].qOff != dev.calls[1].qOff {
			t.Fatalf("expected cached qOff %d == %d", dev.calls[0].qOff, dev.calls[1].qOff)
		}
		clear(p.q8MMQ)
		p.mm(m, x)
		if len(dev.calls) != 3 || !dev.calls[2].quantize {
			t.Fatalf("expected fresh quantize after clear(p.q8MMQ), got %+v", dev.calls)
		}
	})

	t.Run("verify_wide_56", func(t *testing.T) {
		t.Setenv("FAK_MATCHED_VERIFY_Q8_MMQ", "1")
		dev := &fakeQ8MMQDevice{}
		p := &ink2Prefill{
			s:         &inkling2Resident{},
			vd:        dev,
			T:         56,
			verify:    true,
			scr:       scr,
			scrFloats: 1 << 20,
		}
		x := p.tmp(56 * 256)
		p.mm(m, x)
		if len(dev.calls) != 1 || dev.calls[0].rows != 56 || !dev.calls[0].quantize {
			t.Fatalf("verify T=56 opt-in failed: calls=%+v", dev.calls)
		}
	})

	t.Run("ordinary_c8_opt_in", func(t *testing.T) {
		t.Setenv("FAK_MATCHED_VERIFY_Q8_MMQ", "")
		t.Setenv("FAK_MATCHED_ORDINARY_Q8_MMQ", "1")
		dev := &fakeQ8MMQDevice{}
		p := &ink2Prefill{
			s:         &inkling2Resident{},
			vd:        dev,
			T:         8,
			fewRows:   true,
			scr:       scr,
			scrFloats: 1 << 20,
		}
		x := p.tmp(8 * 256)
		p.mm(m, x)
		if len(dev.calls) != 1 || dev.calls[0].rows != 8 || !dev.calls[0].quantize {
			t.Fatalf("ordinary C8 opt-in failed: calls=%+v", dev.calls)
		}
	})

	t.Run("below_threshold_not_dispatched", func(t *testing.T) {
		t.Setenv("FAK_MATCHED_VERIFY_Q8_MMQ", "1")
		dev := &fakeQ8MMQDevice{}
		p := &ink2Prefill{
			s:         &inkling2Resident{},
			vd:        dev,
			T:         7,
			verify:    true,
			scr:       scr,
			scrFloats: 1 << 20,
		}
		x := p.tmp(7 * 256)
		y := p.tmp(7 * 256)
		if p.mmQ8MMQ(m, x, y, 7) {
			t.Fatalf("expected rows=7 to decline Q8 MMQ")
		}
		if len(dev.calls) != 0 {
			t.Fatalf("expected 0 calls for rows=7, got %d", len(dev.calls))
		}
	})
}
