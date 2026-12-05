package model

import (
	"encoding/binary"
	"errors"
	"math"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/compute/slotstream"
)

type reproBug89Source struct {
	fail  bool
	short bool
	reads int
}

func (s *reproBug89Source) ExpertBytes(layer, expert int) ([]byte, error) {
	s.reads++
	if s.fail {
		return nil, errors.New("injected expert read error")
	}
	if s.short {
		return []byte{1, 2, 3}, nil
	}
	buf := make([]byte, slotstream.ExpertChunkBytes)
	seed := float32(expert+1) * 0.05
	for i := 0; i < 48 && i*4+4 <= len(buf); i++ {
		binary.LittleEndian.PutUint32(buf[i*4:], math.Float32bits(seed))
	}
	return buf, nil
}

func TestHotPathNext100Bug89_ExecuteGLM5NextStreamedMoERollback(t *testing.T) {
	const inDim = 4
	const interDim = 4
	const layer = 3

	x := []float32{1, 1, 1, 1}
	route := GLM5NextMoERouteResult{
		ExpertIndices: []int{5},
		Weights:       []float32{1.0},
	}

	refPlan, err := NewGLM5NextSlotStreamPlan(42)
	if err != nil {
		t.Fatalf("ref plan: %v", err)
	}
	refSrc := &reproBug89Source{}
	wantRes, err := ExecuteGLM5NextStreamedMoE(layer, x, route, GLM5NextExpertWeight{}, inDim, interDim, refPlan, refSrc, headerCodec{}, 100)
	if err != nil {
		t.Fatalf("ref forward: %v", err)
	}

	t.Run("source_error", func(t *testing.T) {
		plan, err := NewGLM5NextSlotStreamPlan(42)
		if err != nil {
			t.Fatalf("plan: %v", err)
		}
		src := &reproBug89Source{fail: true}
		if _, err := ExecuteGLM5NextStreamedMoE(layer, x, route, GLM5NextExpertWeight{}, inDim, interDim, plan, src, headerCodec{}, 100); err == nil {
			t.Fatal("expected error from failing source")
		}
		for _, s := range plan.Pool.Slots[layer] {
			if s.Resident || s.ExpertID == 5 {
				t.Fatalf("failed ExpertBytes left dirty pool slot: expert=%d resident=%v", s.ExpertID, s.Resident)
			}
		}

		src.fail = false
		src.reads = 0
		got, err := ExecuteGLM5NextStreamedMoE(layer, x, route, GLM5NextExpertWeight{}, inDim, interDim, plan, src, headerCodec{}, 200)
		if err != nil {
			t.Fatalf("retry forward: %v", err)
		}
		if got.Hits != 0 || got.Misses != 1 || src.reads != 1 {
			t.Fatalf("retry hits=%d misses=%d reads=%d, want 0/1/1", got.Hits, got.Misses, src.reads)
		}
		for i := range wantRes.Out {
			if math.Abs(float64(got.Out[i]-wantRes.Out[i])) > 1e-6 {
				t.Fatalf("retry out[%d] = %v, want %v", i, got.Out[i], wantRes.Out[i])
			}
		}

		hitRes, err := ExecuteGLM5NextStreamedMoE(layer, x, route, GLM5NextExpertWeight{}, inDim, interDim, plan, src, headerCodec{}, 300)
		if err != nil {
			t.Fatalf("warm forward: %v", err)
		}
		if hitRes.Hits != 1 || hitRes.Misses != 0 || src.reads != 1 {
			t.Fatalf("warm hits=%d misses=%d reads=%d, want 1/0/1", hitRes.Hits, hitRes.Misses, src.reads)
		}
	})

	t.Run("short_bytes", func(t *testing.T) {
		plan, err := NewGLM5NextSlotStreamPlan(42)
		if err != nil {
			t.Fatalf("plan: %v", err)
		}
		src := &reproBug89Source{short: true}
		if _, err := ExecuteGLM5NextStreamedMoE(layer, x, route, GLM5NextExpertWeight{}, inDim, interDim, plan, src, headerCodec{}, 100); err == nil {
			t.Fatal("expected error from short ExpertBytes")
		}
		for _, s := range plan.Pool.Slots[layer] {
			if s.Resident || s.ExpertID == 5 {
				t.Fatalf("short ExpertBytes left dirty pool slot: expert=%d resident=%v", s.ExpertID, s.Resident)
			}
		}

		src.short = false
		src.reads = 0
		got, err := ExecuteGLM5NextStreamedMoE(layer, x, route, GLM5NextExpertWeight{}, inDim, interDim, plan, src, headerCodec{}, 200)
		if err != nil {
			t.Fatalf("retry forward: %v", err)
		}
		if got.Hits != 0 || got.Misses != 1 || src.reads != 1 {
			t.Fatalf("retry hits=%d misses=%d reads=%d, want 0/1/1", got.Hits, got.Misses, src.reads)
		}
		for i := range wantRes.Out {
			if math.Abs(float64(got.Out[i]-wantRes.Out[i])) > 1e-6 {
				t.Fatalf("retry out[%d] = %v, want %v", i, got.Out[i], wantRes.Out[i])
			}
		}
	})

	t.Run("eviction_past_slot_cap", func(t *testing.T) {
		plan, err := NewGLM5NextSlotStreamPlan(42)
		if err != nil {
			t.Fatalf("plan: %v", err)
		}
		src := &reproBug89Source{}
		for exp := 0; exp < slotstream.DefaultGLM5NextSlotsPerLayer+6; exp++ {
			r := GLM5NextMoERouteResult{ExpertIndices: []int{exp}, Weights: []float32{1.0}}
			if _, err := ExecuteGLM5NextStreamedMoE(layer, x, r, GLM5NextExpertWeight{}, inDim, interDim, plan, src, headerCodec{}, int64(exp+1)); err != nil {
				t.Fatalf("expert %d forward: %v", exp, err)
			}
		}
	})
}

func TestHotPathNext100Bug90_Inkling2LoopConvolveKernel1(t *testing.T) {
	t.Run("convolve_static_and_dynamic", func(t *testing.T) {
		h := &Inkling2LoopHost{
			HP:   Inkling2LoopHParams{ConvKernel: 1},
			conv: [][]float32{{}},
		}
		got := h.convolve(0, []float32{4, -5}, []float32{2, 3}, nil, 0, 0)
		want0 := float32((4.0 + 4.0*2.0) / math.Sqrt(2))
		want1 := float32((-5.0 + -5.0*3.0) / math.Sqrt(2))
		if math.Abs(float64(got[0]-want0)) > 1e-5 || math.Abs(float64(got[1]-want1)) > 1e-5 {
			t.Fatalf("static convolve kernel=1 = %v, want [%v %v]", got, want0, want1)
		}

		dynGot := h.convolve(0, []float32{4, -2}, []float32{1, 1}, []float32{0.5}, 1, 0)
		wantDyn0 := float32((4.0 + 4.0*1.0 + 0.5*4.0) / math.Sqrt(3))
		wantDyn1 := float32((-2.0 + -2.0*1.0 + 0.5*(-2.0)) / math.Sqrt(3))
		if math.Abs(float64(dynGot[0]-wantDyn0)) > 1e-5 || math.Abs(float64(dynGot[1]-wantDyn1)) > 1e-5 {
			t.Fatalf("dynamic convolve kernel=1 = %v, want [%v %v]", dynGot, wantDyn0, wantDyn1)
		}
	})

	t.Run("host_step", func(t *testing.T) {
		hp, w := inkling2TinyModel()
		hp.ConvKernel = 1
		kv := hp.KVHeads * hp.HeadDim
		for il := range w.Layers {
			w.Layers[il].KConv = w.Layers[il].KConv[:kv]
			w.Layers[il].VConv = w.Layers[il].VConv[:kv]
			w.Layers[il].AttnPostConv = w.Layers[il].AttnPostConv[:hp.Hidden]
			w.Layers[il].FFNPostConv = w.Layers[il].FFNPostConv[:hp.Hidden]
		}
		h, err := NewInkling2LoopHost(hp, w)
		if err != nil {
			t.Fatalf("NewInkling2LoopHost: %v", err)
		}
		for _, tok := range []int{1, 2} {
			logits := h.Step(tok)
			if len(logits) != hp.VocabUnpadded {
				t.Fatalf("logits len = %d, want %d", len(logits), hp.VocabUnpadded)
			}
			for i, v := range logits {
				if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
					t.Fatalf("tok %d logit[%d] = %v, want finite", tok, i, v)
				}
			}
		}
	})
}
