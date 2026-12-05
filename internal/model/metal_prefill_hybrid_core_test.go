package model

import (
	"io"
	"os"
	"strings"
	"testing"
)

func TestQwen35HybridViaMMMatchesCPUTemplate(t *testing.T) {
	m := NewSynthetic(qwen35HybridTestCfg())
	m.Quantize()
	prompt := []int{3, 7, 11, 5, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59, 61}

	ref := m.NewSession()
	ref.Quant = true
	want := ref.headQ(ref.prefillQwen35HybridQHidden(prompt))

	got := m.NewSession()
	got.Quant = true
	P := len(prompt)
	cpuMM := func(name string, X []float32, out int) []float32 {
		width := len(X) / P
		var panel q8Panel
		quantizeBatchPanelInto(&panel, X, P, width)
		Y := make([]float32, P*out)
		qGemm8Into(got.M.q8(name), &panel, Y)
		return Y
	}
	gotLogits := got.headQ(got.prefillQwen35HybridViaMM(prompt, cpuMM))

	assertQuantLogitsClose(t, "hybrid via-mm core vs CPU template logits", want, gotLogits)
	assertKVCacheQuantClose(t, "hybrid via-mm core vs CPU template", ref.Cache, got.Cache)
	assertLinearAttnCacheQuantClose(t, "hybrid via-mm core vs CPU template", ref.Cache.linear, got.Cache.linear)
}

func TestQwen35HybridViaMMProfilePrintsHybridSplit(t *testing.T) {
	t.Setenv("FAK_QPROFILE", "1")

	oldStderr := os.Stderr
	r, w, err := os.Pipe()
	if err != nil {
		t.Fatal(err)
	}
	defer r.Close()
	os.Stderr = w
	writerClosed := false
	defer func() {
		os.Stderr = oldStderr
		if !writerClosed {
			_ = w.Close()
		}
	}()

	out := make(chan string, 1)
	go func() {
		var b strings.Builder
		_, _ = io.Copy(&b, r)
		out <- b.String()
	}()

	cfg := qwen35HybridTestCfg()
	m := NewSynthetic(cfg)
	s := m.NewSession()
	prompt := []int{3, 7, 11}
	P := len(prompt)
	zeroMM := func(name string, X []float32, out int) []float32 {
		return make([]float32, P*out)
	}
	s.prefillQwen35HybridViaMM(prompt, zeroMM)

	if err := w.Close(); err != nil {
		t.Fatal(err)
	}
	writerClosed = true
	got := <-out
	for _, want := range []string{
		"[metalprof-hybrid P=3]",
		"total=",
		"gemm+roundtrip=",
		"gdn-recurrence=",
		"full-attn=",
		"qk-norm=",
		"norm+act=",
	} {
		if !strings.Contains(got, want) {
			t.Fatalf("profile output %q missing %q", got, want)
		}
	}
}

func TestQwen35HybridPrefillIsolationGatesZeroTheStage(t *testing.T) {
	m := NewSynthetic(qwen35HybridTestCfg())
	m.Quantize()
	prompt := []int{3, 7, 11, 5, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59, 61}
	P := len(prompt)
	cpuMM := func(name string, X []float32, out int) []float32 {
		width := len(X) / P
		var panel q8Panel
		quantizeBatchPanelInto(&panel, X, P, width)
		Y := make([]float32, P*out)
		qGemm8Into(m.q8(name), &panel, Y)
		return Y
	}

	base := func() []float32 {
		s := m.NewSession()
		s.Quant = true
		return s.prefillQwen35HybridViaMM(prompt, cpuMM)
	}()

	t.Setenv("FAK_QPROFILE", "1")
	t.Setenv("FAK_PREFILL_NO_GDN", "1")
	out := captureStderr(t, func() {
		gs := m.NewSession()
		gs.Quant = true
		gated := gs.prefillQwen35HybridViaMM(prompt, cpuMM)
		if len(gated) != len(base) {
			t.Fatalf("gated hidden len %d != baseline %d", len(gated), len(base))
		}
		same := true
		for i := range base {
			if base[i] != gated[i] {
				same = false
				break
			}
		}
		if same {
			t.Fatal("FAK_PREFILL_NO_GDN did not change the forward — the isolation gate is not wired to the GDN body")
		}
	})
	if !strings.Contains(out, "gdn-recurrence=0.0") {
		t.Fatalf("profile %q missing zeroed stage %q under FAK_PREFILL_NO_GDN", out, "gdn-recurrence=0.0")
	}
}

func captureStderr(t *testing.T, fn func()) string {
	t.Helper()
	oldStderr := os.Stderr
	r, w, err := os.Pipe()
	if err != nil {
		t.Fatal(err)
	}
	defer r.Close()
	os.Stderr = w
	out := make(chan string, 1)
	go func() {
		var b strings.Builder
		_, _ = io.Copy(&b, r)
		out <- b.String()
	}()
	fn()
	if err := w.Close(); err != nil {
		os.Stderr = oldStderr
		t.Fatal(err)
	}
	os.Stderr = oldStderr
	return <-out
}
