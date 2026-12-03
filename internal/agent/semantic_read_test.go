package agent

import (
	"context"
	"errors"
	"math"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/compute"
	"github.com/anthony-chaudhary/fak/internal/model"
)

type semFakeEnc struct{ vocab int }

func (e semFakeEnc) Encode(s string) ([]int, error) {
	switch s {
	case "a":
		return []int{3}, nil
	case "b":
		return []int{4}, nil
	case "c":
		return []int{5}, nil
	case "yes":
		return []int{6}, nil
	case "no":
		return []int{7}, nil
	case "dup":
		return []int{3}, nil
	case "ab":
		return []int{3, 4}, nil
	}
	ids := make([]int, 0, len(s))
	for i := 0; i < len(s); i++ {
		ids = append(ids, 8+int(s[i])%(e.vocab-8))
	}
	return ids, nil
}

func semPlanner() (*InKernelPlanner, model.Config) {
	cfg := tinyCfg()
	p := NewInKernelPlanner(model.NewSynthetic(cfg), nil, "sem-test", false, compute.Default(), false)
	p.quant = false
	return p, cfg
}

func semReq(qs ...SemanticReadQuestion) SemanticReadRequest {
	return SemanticReadRequest{
		State:      "the build is green and two reviewers approved",
		Questions:  qs,
		Provenance: SemanticReadProvenance{Tokenizer: "fake-v1", SourceRevision: "rev-1"},
	}
}

func semOracle(logits []float32, toks []int) []float64 {
	ps := make([]float64, len(toks))
	var z float64
	for i, t := range toks {
		ps[i] = math.Exp(float64(logits[t]))
		z += ps[i]
	}
	for i := range ps {
		ps[i] /= z
	}
	return ps
}

func TestSemanticRead_MatchesPlannerLogitsOracle(t *testing.T) {
	p, cfg := semPlanner()
	enc := semFakeEnc{vocab: cfg.VocabSize}
	req := semReq(
		SemanticReadQuestion{ID: "q1", Kind: SemanticReadChoice, Text: "which?", Candidates: []SemanticReadCandidate{{"A", "a"}, {"B", "b"}, {"C", "c"}}},
		SemanticReadQuestion{ID: "q2", Kind: SemanticReadBinary, Text: "ship it?"},
		SemanticReadQuestion{ID: "q3", Kind: SemanticReadOrdinal, Text: "risk?", Candidates: []SemanticReadCandidate{{"low", "a"}, {"mid", "b"}, {"high", "c"}}},
	)
	res, err := p.semanticReadWith(context.Background(), enc, req)
	if err != nil {
		t.Fatal(err)
	}
	if len(res.Answers) != 3 || res.Receipt.GeneratedTokens != 0 || res.Receipt.ModelID != "sem-test" ||
		res.Receipt.Tokenizer != "fake-v1" || res.Receipt.SourceRevision != "rev-1" || res.Receipt.StateDigest == "" {
		t.Fatalf("receipt/answers: %+v", res.Receipt)
	}
	for i, q := range req.Questions {
		prompt := req.State + "\n\n" + q.Text + "\nAnswer:"
		ids, _ := enc.Encode(prompt)
		ref := p.m.NewSession()
		ref.Quant, ref.Q4K = p.quant, p.q4k
		logits := ref.Prefill(ids)
		a := res.Answers[i]
		toks := make([]int, len(a.Candidates))
		var sum float64
		for j, c := range a.Candidates {
			toks[j] = c.Token
			sum += c.P
		}
		if math.Abs(sum-1) > SemanticReadSumTolerance {
			t.Fatalf("%s sum=%v", q.ID, sum)
		}
		want := semOracle(logits, toks)
		for j, c := range a.Candidates {
			if math.Abs(c.P-want[j]) > 1e-9 {
				t.Fatalf("%s cand %s p=%v oracle=%v", q.ID, c.ID, c.P, want[j])
			}
		}
		if a.PromptTokens != len(ids) || a.PromptDigest == "" || a.DeclaredMass <= 0 || a.DeclaredMass > 1 {
			t.Fatalf("%s answer meta %+v", q.ID, a)
		}
		ref.Close()
	}
	if got := res.Answers[1].Candidates[0].ID; got != "yes" {
		t.Fatalf("binary default first candidate %q", got)
	}
	// Deterministic.
	again, err := p.semanticReadWith(context.Background(), enc, req)
	if err != nil {
		t.Fatal(err)
	}
	for i := range res.Answers {
		for j := range res.Answers[i].Candidates {
			if res.Answers[i].Candidates[j] != again.Answers[i].Candidates[j] {
				t.Fatalf("nondeterministic q%d c%d", i, j)
			}
		}
	}
}

func TestSemanticRead_FailsClosedOnUnsupportedEncodings(t *testing.T) {
	p, cfg := semPlanner()
	enc := semFakeEnc{vocab: cfg.VocabSize}
	cands := func(l ...string) []SemanticReadCandidate {
		var out []SemanticReadCandidate
		for i, s := range l {
			out = append(out, SemanticReadCandidate{ID: string(rune('A' + i)), Label: s})
		}
		return out
	}
	cases := []struct {
		name string
		req  SemanticReadRequest
		want SemanticReadReason
	}{
		{"multi-token", semReq(SemanticReadQuestion{ID: "q", Kind: SemanticReadChoice, Text: "x", Candidates: cands("a", "ab")}), SemanticReadMultiTokenLabel},
		{"duplicate-token", semReq(SemanticReadQuestion{ID: "q", Kind: SemanticReadChoice, Text: "x", Candidates: cands("a", "dup")}), SemanticReadDuplicateEncoding},
		{"one-candidate", semReq(SemanticReadQuestion{ID: "q", Kind: SemanticReadChoice, Text: "x", Candidates: cands("a")}), SemanticReadBadRequest},
		{"binary-three", semReq(SemanticReadQuestion{ID: "q", Kind: SemanticReadBinary, Text: "x", Candidates: cands("a", "b", "c")}), SemanticReadBadRequest},
		{"dup-question", semReq(SemanticReadQuestion{ID: "q", Kind: SemanticReadBinary, Text: "x"}, SemanticReadQuestion{ID: "q", Kind: SemanticReadBinary, Text: "y"}), SemanticReadBadRequest},
		{"no-questions", semReq(), SemanticReadBadRequest},
		{"no-provenance", SemanticReadRequest{Questions: []SemanticReadQuestion{{ID: "q", Kind: SemanticReadBinary, Text: "x"}}}, SemanticReadMissingProvenance},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			_, err := p.semanticReadWith(context.Background(), enc, tc.req)
			var se *SemanticReadError
			if !errors.As(err, &se) || se.Reason != tc.want {
				t.Fatalf("err=%v want reason %s", err, tc.want)
			}
		})
	}
	if _, err := (*InKernelPlanner)(nil).SemanticRead(context.Background(), semReq()); err == nil {
		t.Fatal("nil planner must fail closed")
	}
}

func TestSemanticRead_CancellationAndNonFinite(t *testing.T) {
	p, cfg := semPlanner()
	enc := semFakeEnc{vocab: cfg.VocabSize}
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	_, err := p.semanticReadWith(ctx, enc, semReq(SemanticReadQuestion{ID: "q", Kind: SemanticReadBinary, Text: "x"}))
	var se *SemanticReadError
	if !errors.As(err, &se) || se.Reason != SemanticReadCancelled || !errors.Is(err, context.Canceled) {
		t.Fatalf("cancel err=%v", err)
	}

	plan, err := planSemanticRead(enc, semReq(SemanticReadQuestion{ID: "q", Kind: SemanticReadBinary, Text: "x"}))
	if err != nil {
		t.Fatal(err)
	}
	for name, bad := range map[string]float32{"nan": float32(math.NaN()), "inf": float32(math.Inf(1)), "-inf": float32(math.Inf(-1))} {
		logits := make([]float32, cfg.VocabSize)
		logits[plan[0].tokens[1]] = bad
		if _, err := plan[0].answer(logits); !errors.As(err, &se) || se.Reason != SemanticReadNonFiniteLogit {
			t.Fatalf("%s: err=%v", name, err)
		}
	}
	if _, err := plan[0].answer(nil); !errors.As(err, &se) || se.Reason != SemanticReadUnsupportedBackend {
		t.Fatalf("empty logits err=%v", err)
	}
	// Large logits stay finite (max-shifted softmax).
	logits := make([]float32, cfg.VocabSize)
	logits[plan[0].tokens[0]], logits[plan[0].tokens[1]] = 1000, 998
	a, err := plan[0].answer(logits)
	if err != nil || a.Best != "yes" || math.Abs(a.Candidates[0].P-1/(1+math.Exp(-2))) > 1e-12 {
		t.Fatalf("large logits: %+v %v", a, err)
	}
}
