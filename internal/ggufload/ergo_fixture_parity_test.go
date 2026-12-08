package ggufload

import (
	"bytes"
	"compress/gzip"
	"crypto/sha256"
	"encoding/hex"
	"io"
	"math"
	"os"
	"path/filepath"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/model"
)

const (
	ergoTinyFixture       = "ergo_tiny_random_f32.gguf"
	ergoTinyFixtureSHA256 = "7e570c9e67a0d09d5d3cb7d95be6a5419b86fdee00d2bf18d47883c0cba90706"
)

type ergoGreedyRef struct {
	prompt []int
	ids    []int
	logit  []float32
}

var ergoTinyLlamaCPPRefs = []ergoGreedyRef{
	{
		prompt: []int{2, 300, 301, 302},
		ids:    []int{1554, 159, 2527, 744, 2753, 3490, 3037, 3650, 2509, 1554, 834, 744, 3552, 2753, 496, 168, 2753, 2264, 571, 2765, 1554, 2836, 571, 2765},
		logit: []float32{0.870770, 0.843379, 0.854510, 0.801521, 0.844145, 0.815849, 0.757676, 0.876485, 0.854808, 0.872824, 0.860285, 0.903922,
			0.813170, 0.861307, 0.796332, 0.810024, 0.750581, 0.760093, 0.823754, 0.780779, 0.797433, 0.766312, 0.759198, 0.894352},
	},
	{
		prompt: []int{2, 1000, 17, 2048, 999, 3, 4000, 512, 77},
		ids:    []int{357, 2245, 1119, 1433, 1971, 3762, 2245, 2245, 2245, 1433, 122, 3383, 1551, 3762, 3383, 3440, 3440, 1385, 2996, 2415, 3938, 3148, 24, 3440},
		logit: []float32{0.805001, 0.743045, 0.767857, 0.897281, 0.963365, 0.794242, 0.756068, 0.891757, 0.838046, 0.805622, 0.776468, 0.834618,
			0.740821, 0.865015, 0.735451, 0.791926, 0.688760, 0.735838, 0.728325, 0.790587, 0.767368, 0.733903, 0.720886, 0.806731},
	},
}

func ergoArgmax(v []float32) int {
	best := 0
	for i, x := range v {
		if x > v[best] {
			best = i
		}
	}
	return best
}

func loadErgoTinyFixture(t *testing.T) *model.Model {
	t.Helper()
	src := os.Getenv("FAK_ERGO_TINY_GGUF_GZ")
	if src == "" {
		t.Skip("FAK_ERGO_TINY_GGUF_GZ unset: the fixture carries Amazon Ergo tokenizer entries and is kept out of the public tree; regenerate per testdata/ergo_tiny_random_provenance.json")
	}
	gz, err := os.ReadFile(src)
	if err != nil {
		t.Fatal(err)
	}
	zr, err := gzip.NewReader(bytes.NewReader(gz))
	if err != nil {
		t.Fatal(err)
	}
	raw, err := io.ReadAll(io.LimitReader(zr, 32<<20))
	if err != nil {
		t.Fatal(err)
	}
	if sum := sha256.Sum256(raw); hex.EncodeToString(sum[:]) != ergoTinyFixtureSHA256 {
		t.Fatalf("%s sha256 %x, want %s (the llama.cpp references were taken on that file)", ergoTinyFixture, sum, ergoTinyFixtureSHA256)
	}
	path := filepath.Join(t.TempDir(), ergoTinyFixture)
	if err := os.WriteFile(path, raw, 0o600); err != nil {
		t.Fatal(err)
	}
	m, err := LoadModel(path)
	if err != nil {
		t.Fatal(err)
	}
	return m
}

// fak-test:runtime fast est=3s
func TestErgoTinyGGUFGreedyMatchesLlamaCPP(t *testing.T) {
	m := loadErgoTinyFixture(t)
	if got := m.Cfg.NoPELayers; len(got) != 4 || got[0] || got[1] || got[2] || !got[3] {
		t.Fatalf("NoPE layers %v, want only layer 3", got)
	}
	for _, ref := range ergoTinyLlamaCPPRefs {
		s := m.NewSession()
		logits := s.Prefill(ref.prompt)
		got := make([]int, 0, len(ref.ids))
		for i, want := range ref.ids {
			id := ergoArgmax(logits)
			got = append(got, id)
			if d := math.Abs(float64(logits[want] - ref.logit[i])); d > 2e-3 {
				t.Errorf("prompt %v step %d: logit[%d] = %.6f, llama.cpp %.6f (|d|=%.2g)", ref.prompt, i, want, logits[want], ref.logit[i], d)
			}
			logits = s.Step(id)
		}
		for i := range got {
			if got[i] != ref.ids[i] {
				t.Fatalf("prompt %v: fak greedy %v\nllama.cpp            %v (first diff at step %d)", ref.prompt, got, ref.ids, i)
			}
		}
	}
}

// fak-test:runtime fast est=2s
func TestErgoTinyGGUFForwardMatchesLlamaCPPTeacherForced(t *testing.T) {
	m := loadErgoTinyFixture(t)
	ref := ergoTinyLlamaCPPRefs[0]
	ids := append(append([]int(nil), ref.prompt...), ref.ids[:len(ref.ids)-1]...)
	act := m.Forward(ids)
	for i, want := range ref.ids {
		lg := act.Logits[len(ref.prompt)-1+i]
		if got := ergoArgmax(lg); got != want {
			t.Fatalf("teacher-forced position %d: argmax %d, llama.cpp %d", i, got, want)
		}
		if d := math.Abs(float64(lg[want] - ref.logit[i])); d > 2e-3 {
			t.Errorf("teacher-forced step %d: logit %.6f, llama.cpp %.6f", i, lg[want], ref.logit[i])
		}
	}
}

// fak-test:runtime fast est=4s
func TestErgoTinyGGUFExpertLRUMatchesLlamaCPP(t *testing.T) {
	m := loadErgoTinyFixture(t)
	const pairBytes = 2 * 128 * 128 * 4
	for _, slots := range []int{8, 12, 16} {
		var lastStats model.ErgoExpertLRUStats
		for _, ref := range ergoTinyLlamaCPPRefs {
			s := m.NewSession()
			if err := s.AttachErgoExpertLRU(model.ErgoExpertLRUConfig{SlotsPerLayer: slots}); err != nil {
				t.Fatal(err)
			}
			logits := s.Prefill(ref.prompt)
			for i, want := range ref.ids {
				if got := ergoArgmax(logits); got != want {
					t.Fatalf("slots %d prompt %v step %d: LRU greedy %d, llama.cpp %d", slots, ref.prompt, i, got, want)
				}
				if d := math.Abs(float64(logits[want] - ref.logit[i])); d > 2e-3 {
					t.Errorf("slots %d step %d: logit %.6f, llama.cpp %.6f", slots, i, logits[want], ref.logit[i])
				}
				logits = s.Step(want)
			}
			st, ok := s.ErgoExpertLRU()
			if !ok || st.SlotsPerLayer != slots || st.MoELayers != 3 {
				t.Fatalf("slots %d: stats %+v ok=%v", slots, st, ok)
			}
			if want := int64(len(ref.prompt) + len(ref.ids)); st.Tokens != want {
				t.Fatalf("slots %d: tokens %d, want %d", slots, st.Tokens, want)
			}
			if st.MissBytes != st.Refills*pairBytes/2 {
				t.Fatalf("slots %d: miss bytes %d != refills %d x slab %d", slots, st.MissBytes, st.Refills, pairBytes/2)
			}
			if max := int64(3 * 8 * pairBytes); st.LastTokenMissBytes > max {
				t.Fatalf("slots %d: last-token miss bytes %d exceed the routed set %d", slots, st.LastTokenMissBytes, max)
			}
			lastStats = st
		}
		switch {
		case slots == 16 && lastStats.MissBytes != 0:
			t.Fatalf("all experts resident but %d miss bytes", lastStats.MissBytes)
		case slots < 16 && lastStats.MissBytes == 0:
			t.Fatalf("slots %d of 16: no refills, so the LRU never exercised eviction", slots)
		}
		t.Logf("slots %d/16: %d tokens, %d refills, %.0f miss B/token", slots, lastStats.Tokens, lastStats.Refills, lastStats.MissBytesPerToken)
	}
}

// fak-test:runtime fast est=2s
func TestErgoExpertLRUEnvKnobAttachesLazily(t *testing.T) {
	t.Setenv(model.ErgoExpertLRUEnv, "8")
	m := loadErgoTinyFixture(t)
	ref := ergoTinyLlamaCPPRefs[0]
	s := m.NewSession()
	logits := s.Prefill(ref.prompt)
	if got := ergoArgmax(logits); got != ref.ids[0] {
		t.Fatalf("env LRU greedy %d, llama.cpp %d", got, ref.ids[0])
	}
	st, ok := s.ErgoExpertLRU()
	if !ok || st.SlotsPerLayer != 8 || st.Tokens != int64(len(ref.prompt)) {
		t.Fatalf("env knob did not attach the LRU: %+v ok=%v", st, ok)
	}
	if ring := s.ExpertRing(); ring.ErgoLRU == nil || ring.ErgoLRU.MissBytes != st.MissBytes {
		t.Fatalf("decode stats ExpertRing().ErgoLRU = %+v, want %+v", ring.ErgoLRU, st)
	}
}
