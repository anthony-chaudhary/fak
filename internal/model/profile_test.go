package model

import "testing"

func TestProfileMatchesProven(t *testing.T) {
	m, _ := loadFixture(t)
	vocab := m.Cfg.VocabSize

	prompt := make([]int, 16)
	for i := range prompt {
		prompt[i] = (i*97 + 13) % vocab
	}

	sP := m.NewSession()
	sP.Prefill(prompt)
	sT := m.NewSession()
	p := newProfiler()
	for i, id := range prompt {
		sT.profToken(p, id, sT.Cache.Len(), i == len(prompt)-1)
	}

	id := 7
	for step := 0; step < 24; step++ {
		want := sP.Step(id)
		got := sT.profToken(p, id, sT.Cache.Len(), true)
		if len(want) != len(got) {
			t.Fatalf("step %d: len %d != %d", step, len(want), len(got))
		}
		if argmax(want) != argmax(got) {
			t.Fatalf("step %d: twin argmax %d != proven argmax %d (profiler diverged at the token level)",
				step, argmax(got), argmax(want))
		}
		for j := range want {
			d := want[j] - got[j]
			if d < 0 {
				d = -d
			}
			if float64(d) > fmaCrossPathTol {
				t.Fatalf("step %d pos %d: proven %v != twin %v (|Δ|=%.3e > %.0e — profiler drifted from proven path)",
					step, j, want[j], got[j], d, fmaCrossPathTol)
			}
		}
		id = (id*48271 + 1) % vocab
	}
}

func TestMeasureCleanDecodeReportsSessionStepLatency(t *testing.T) {
	m, _ := loadFixture(t)
	c := m.MeasureCleanDecode(4, 2)
	if c.Mode != "clean_decode" {
		t.Fatalf("mode = %q, want clean_decode", c.Mode)
	}
	if c.PromptTokens != 4 || c.Steps != 2 {
		t.Fatalf("shape = prompt %d steps %d, want prompt 4 steps 2", c.PromptTokens, c.Steps)
	}
	if c.TotalNanos <= 0 || c.PerTokenMS <= 0 {
		t.Fatalf("expected positive timing, got total_nanos=%d per_token_ms=%f", c.TotalNanos, c.PerTokenMS)
	}
}

func TestProfileDecodeAgreesWithCleanDecode(t *testing.T) {
	m, _ := loadFixture(t)
	const prompt, steps = 16, 24

	best := func(f func() float64) float64 {
		b := f()
		for i := 0; i < 2; i++ {
			if v := f(); v < b {
				b = v
			}
		}
		return b
	}
	clean := best(func() float64 { return m.MeasureCleanDecode(prompt, steps).PerTokenMS })
	prof := best(func() float64 { return m.ProfileDecode(prompt, steps).PerTokenMS })

	if clean <= 0 || prof <= 0 {
		t.Fatalf("non-positive timing: clean=%.3f prof=%.3f ms/tok", clean, prof)
	}
	if prof < 0.70*clean {
		t.Fatalf("instrumented profiler (%.2f ms/tok) implausibly faster than clean decode (%.2f ms/tok)", prof, clean)
	}
	if prof > 2.0*clean {
		t.Fatalf("instrumented profiler (%.2f ms/tok) disagrees >2x with clean Session.Step decode (%.2f ms/tok); "+
			"profToken likely regressed to the serial matmul kernel (issue #31)", prof, clean)
	}
}
