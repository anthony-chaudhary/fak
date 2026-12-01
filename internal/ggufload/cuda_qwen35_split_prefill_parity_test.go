//go:build cuda && cgo

// fak-test:runtime slow est=900s

package ggufload

import (
	"math"
	"os"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/compute"
	"github.com/anthony-chaudhary/fak/internal/model"
)

// splitPrefillParityGPULayers is the split placement the parity rung exercises: a 4-aligned
// device band [0,36) with the remainder on host, so the route's device band is a real
// batched sequence op and the host band runs the rest of the stack.
const splitPrefillParityGPULayers = 36

// splitPrefillParityHead is the first prefill chunk; the rest of the prompt is a continuation
// prefill on the non-empty session, so both bands must resume at the same position.
const splitPrefillParityHead = 8

// splitPrefillParityTieMargin is the top-1 minus top-2 logit gap below which the reference
// step counts as a near tie. Batched and per-token prefill sum in different orders, so a
// near-tied step may legitimately flip; every other step must agree on argmax.
const splitPrefillParityTieMargin = 0.1

// splitPrefillParityRun is one arm: the prefill logits and, per teacher-forced decode step,
// the argmax and its top-1/top-2 margin.
type splitPrefillParityRun struct {
	prefill []float32
	argmax  []int
	margin  []float64
}

// top2Margin returns the argmax of logits and its gap to the runner-up.
func top2Margin(logits []float32) (int, float64) {
	best, second := -1, -1
	for i, v := range logits {
		if best < 0 || v > logits[best] {
			best, second = i, best
		} else if second < 0 || v > logits[second] {
			second = i
		}
	}
	return best, float64(logits[best] - logits[second])
}

// splitPrefillParityArm prefills prompt on a split CUDA session (as one chunk or as head plus
// continuation tail) and then takes steps decode steps, recording argmax and margin before each.
// It steps forced[i] when forced is non-nil (teacher forcing) and its own argmax otherwise. on
// selects the split-placement route; the on arm must report it as effective.
func splitPrefillParityArm(t *testing.T, m *model.Model, be compute.Backend, prompt, forced []int, steps int, on, chunked bool) splitPrefillParityRun {
	t.Helper()
	model.SetQwen35SplitPrefill(on)
	defer model.SetQwen35SplitPrefill(false)
	s, err := m.NewBackendSessionChecked(be)
	if err != nil {
		t.Fatalf("NewBackendSessionChecked: %v", err)
	}
	defer s.Close()
	s.Quant, s.Q4K = true, true
	s.DenseGPULayers = splitPrefillParityGPULayers
	var logits []float32
	if chunked {
		// The shape of a served request that restores a reused prefix and then prefills the tail.
		s.Prefill(prompt[:splitPrefillParityHead])
		logits = s.Prefill(prompt[splitPrefillParityHead:])
	} else {
		logits = s.Prefill(prompt)
	}
	if on {
		status, ok := s.Qwen35SequencePrefillRouteStatus()
		if !ok || status.EffectivePath != model.Qwen35SplitSequencePrefillPath || status.FallbackActive {
			t.Fatalf("switch on: split route not taken: status=%+v ok=%v", status, ok)
		}
	}
	run := splitPrefillParityRun{prefill: append([]float32(nil), logits...)}
	for i := 0; ; i++ {
		top, gap := top2Margin(logits)
		run.argmax, run.margin = append(run.argmax, top), append(run.margin, gap)
		if i == steps {
			return run
		}
		next := top
		if forced != nil {
			next = forced[i]
		}
		logits = s.Step(next)
	}
}

// logitsDiff reports the max absolute difference and cosine similarity of two logit vectors.
func logitsDiff(a, b []float32) (maxAbs, cos float64) {
	var dot, na, nb float64
	for i := range a {
		maxAbs = math.Max(maxAbs, math.Abs(float64(a[i]-b[i])))
		dot += float64(a[i]) * float64(b[i])
		na += float64(a[i]) * float64(a[i])
		nb += float64(b[i]) * float64(b[i])
	}
	return maxAbs, dot / math.Sqrt(na*nb)
}

// TestCUDAQwen35SplitPrefillGreedyParity proves that split-placement prefill with the
// --qwen35-split-prefill switch on matches the per-token split loop with the switch off, on a
// real qwen35 GGUF at --gpu-layers 36. The reference arm (token loop, chunked) prefills a
// 200-token prompt as an 8-token head plus a continuation tail and greedy-decodes 8 tokens. Each
// split arm (fresh single chunk, and head plus continuation) is teacher-forced on the reference
// tokens and must agree on argmax at every step whose reference top-2 margin is at least
// splitPrefillParityTieMargin; near ties are logged. It needs an NVIDIA GPU and
// FAK_QWEN35_SPLIT_GGUF pointing at a qwen35 hybrid GGUF with more than 36 layers, and it skips
// when either is missing.
//
// Run it on the Linux RTX 5080 node with:
//
//	FAK_QWEN35_SPLIT_GGUF=/path/to/qwen35.gguf go test -tags cuda -run TestCUDAQwen35SplitPrefillGreedyParity -count=1 ./internal/ggufload/
func TestCUDAQwen35SplitPrefillGreedyParity(t *testing.T) {
	path := os.Getenv("FAK_QWEN35_SPLIT_GGUF")
	if path == "" {
		t.Skip("set FAK_QWEN35_SPLIT_GGUF to a qwen35 hybrid GGUF to run the split-prefill parity rung")
	}
	be := compute.Pick("cuda")
	if be == nil || be.Name() != "cuda" {
		t.Skip("no CUDA device")
	}
	m, err := LoadModelQ4K(path)
	if err != nil {
		t.Fatal(err)
	}
	if !m.Cfg.IsQwen35Hybrid() {
		t.Skipf("want a Qwen3.5-family hybrid, got model_type=%q", m.Cfg.ModelType)
	}
	if m.Cfg.NumLayers <= splitPrefillParityGPULayers {
		t.Skipf("want more than %d layers for a split placement, got %d", splitPrefillParityGPULayers, m.Cfg.NumLayers)
	}
	const promptLen, steps = 200, 8
	prompt := make([]int, promptLen)
	for i := range prompt {
		prompt[i] = 1000 + (i*37)%20000
	}
	// Reference: the token loop, greedy; its argmax chain is the forced sequence.
	refRun := splitPrefillParityArm(t, m, be, prompt, nil, steps, false, true)
	forced := refRun.argmax[:steps]
	for _, arm := range []struct {
		name    string
		chunked bool
	}{{"split fresh", false}, {"split continuation", true}} {
		got := splitPrefillParityArm(t, m, be, prompt, forced, steps, true, arm.chunked)
		maxAbs, cos := logitsDiff(refRun.prefill, got.prefill)
		t.Logf("%s: prefill logits max_abs_diff=%.4f cosine=%.6f", arm.name, maxAbs, cos)
		for i := range got.argmax {
			t.Logf("%s step %d: ref argmax=%d margin=%.4f got argmax=%d margin=%.4f", arm.name, i, refRun.argmax[i], refRun.margin[i], got.argmax[i], got.margin[i])
			if got.argmax[i] != refRun.argmax[i] && refRun.margin[i] >= splitPrefillParityTieMargin {
				t.Errorf("%s step %d: argmax %d, token loop %d with margin %.4f (not a near tie)", arm.name, i, got.argmax[i], refRun.argmax[i], refRun.margin[i])
			}
		}
	}
}
