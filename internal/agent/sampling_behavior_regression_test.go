package agent

import (
	"context"
	"encoding/json"
	"math"
	"strings"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/ggufload"
	"github.com/anthony-chaudhary/fak/internal/model"
	"github.com/anthony-chaudhary/fak/internal/tokenizer"
)

type samplingAuditConstantEmbedding struct{}

func (samplingAuditConstantEmbedding) Row(_ int, dst []float32) {
	dst[0] = 1
}

// fak-test:runtime fast est=100ms lane=default
func TestInkling2RunHonorsMinP(t *testing.T) {
	tok := loadProbeTok(t)
	a, err := tok.Encode("a")
	if err != nil || len(a) != 1 {
		t.Fatalf("encode a: %v %v", a, err)
	}
	b, err := tok.Encode("b")
	if err != nil || len(b) != 1 {
		t.Fatalf("encode b: %v %v", b, err)
	}
	output := make([]float32, 259)
	for i := range output {
		output[i] = -100
	}
	output[a[0]], output[b[0]] = 0, -0.1
	m := &ggufload.Inkling2LoopModel{
		HP: model.Inkling2LoopHParams{Hidden: 1, Passes: 1, VocabUnpadded: len(output), NormEps: 1e-6},
		Weights: &model.Inkling2LoopWeights{
			TokEmbd: samplingAuditConstantEmbedding{}, TokNorm: []float32{1},
			OutputNorm: []float32{1}, OutputResQuery: []float32{0},
			Output: &model.Inkling2LoopDenseMatrix{R: len(output), C: 1, Data: output},
		},
	}
	p := NewInkling2RunPlanner("min-p-test", m, tok, 0)
	temperature, seed := 1.0, int64(1)
	for _, tc := range []struct {
		minP float64
		want string
	}{{0, "b"}, {1, "a"}} {
		comp, err := p.Complete(context.Background(), []Message{{Role: RoleUser, Content: "a"}}, nil,
			WithRawPrompt(), WithMaxTokens(1), WithTemperature(&temperature), WithSeed(&seed), WithMinP(&tc.minP))
		if err != nil {
			t.Fatal(err)
		}
		if comp.Message.Content != tc.want {
			t.Fatalf("min_p=%g got %q, want %q", tc.minP, comp.Message.Content, tc.want)
		}
	}
}

// fak-test:runtime fast est=150ms lane=default
func TestNativeStructuredCompletesWithMaskedTopLogprobs(t *testing.T) {
	p := nativeStructuredTestPlanner(t)
	comp, err := p.Complete(context.Background(), []Message{{Role: RoleUser, Content: "Answer."}}, nil,
		WithResponseFormat(nativeStructuredTestFormat), WithNativeDecodeTopLogprobs(5))
	if err != nil {
		t.Fatal(err)
	}
	nativeStructuredCheckAnswer(t, comp.Message.Content)
	receipt := comp.NativeDecodeTopLogprobs
	if receipt == nil || len(receipt.Chosen) == 0 || len(receipt.Rows) != len(receipt.Chosen) {
		t.Fatalf("invalid receipt: %+v", receipt)
	}
	for i, row := range receipt.Rows {
		if len(row) == 0 || row[0].TokenID != receipt.Chosen[i].TokenID {
			t.Fatalf("row %d does not rank the greedy winner first: %+v", i, row)
		}
		for _, token := range row {
			if math.IsInf(token.Logprob, 0) || math.IsNaN(token.Logprob) {
				t.Fatalf("row %d contains a masked token: %+v", i, token)
			}
		}
	}
}

// fak-test:runtime fast est=150ms lane=default
func TestNativeStructuredStreamWithholdsStopBytes(t *testing.T) {
	p := nativeStructuredTestPlanner(t)
	var streamed strings.Builder
	comp, err := p.CompleteStream(context.Background(), func(delta string) error {
		streamed.WriteString(delta)
		return nil
	}, []Message{{Role: RoleUser, Content: "Answer."}}, nil, WithResponseFormat(nativeStructuredTestFormat),
		WithPerTokenStream(true), WithStop([]string{"{"}))
	if err != nil {
		t.Fatal(err)
	}
	if comp.FinishReason != "stop" || comp.Message.Content != "" || streamed.Len() != 0 {
		t.Fatalf("finish=%q body=%q streamed=%q", comp.FinishReason, comp.Message.Content, streamed.String())
	}
}

// fak-test:runtime fast est=150ms lane=default
func TestNativeStopInsideTokenCutsBufferedAndStreamedOutput(t *testing.T) {
	var doc map[string]any
	if err := json.Unmarshal([]byte(buildByteVocab()), &doc); err != nil {
		t.Fatal(err)
	}
	vocab := doc["model"].(map[string]any)["vocab"].(map[string]any)
	id := len(vocab)
	vocab["preSTOPtail"] = id
	wire, err := json.Marshal(doc)
	if err != nil {
		t.Fatal(err)
	}
	tok, err := tokenizer.ParseJSON(wire)
	if err != nil {
		t.Fatal(err)
	}
	piece, err := tok.Decode([]int{id})
	if err != nil || piece != "preSTOPtail" {
		t.Fatalf("token piece=%q err=%v", piece, err)
	}
	cfg := tinyConcurrencyConfig()
	cfg.VocabSize = max(cfg.VocabSize, id+1)
	m := model.NewSynthetic(cfg)
	m.Quantize()
	p := NewInKernelPlanner(m, tok, "internal-stop-test", false, nil, false)
	messages := []Message{{Role: RoleUser, Content: "Answer."}}
	opts := []SampleOpt{WithMaxTokens(2), WithLogitBias(map[int]float64{id: 100}), WithStop([]string{"STOP"}), WithPerTokenStream(true)}
	comp, err := p.Complete(context.Background(), messages, nil, opts...)
	if err != nil {
		t.Fatal(err)
	}
	if comp.FinishReason != "stop" || comp.Message.Content != "pre" || comp.Usage.CompletionTokens != 1 {
		t.Fatalf("buffered completion: %+v", comp)
	}
	var streamed strings.Builder
	comp, err = p.CompleteStream(context.Background(), func(delta string) error {
		streamed.WriteString(delta)
		return nil
	}, messages, nil, opts...)
	if err != nil {
		t.Fatal(err)
	}
	if comp.Message.Content != "pre" || streamed.String() != "pre" {
		t.Fatalf("buffered=%q streamed=%q", comp.Message.Content, streamed.String())
	}
}

// fak-test:runtime fast est=20ms lane=default
func TestDFlash2StopPreviewCutsInsideToken(t *testing.T) {
	scanner := newIncrementalStopScanner(4, []string{"STOP"})
	pieces := map[int]string{1: "preST", 2: "OPsuffixLongerThanStop", 3: "ignored"}
	result, err := previewDFlash2Stop([]int{1, 2, 3}, nil, scanner, func(ids []int) (string, error) {
		return pieces[ids[0]], nil
	})
	if err != nil {
		t.Fatal(err)
	}
	if !result.stopped || len(result.tokens) != 2 || result.trim != len("STOPsuffixLongerThanStop") {
		t.Fatalf("preview=%+v", result)
	}
	if scanner.total != 0 || len(scanner.tail) != 0 {
		t.Fatalf("preview mutated source scanner: %+v", scanner)
	}
}

func TestNativeTopLogprobsNormalizesEqualLargeLogits(t *testing.T) {
	chosen, row, err := nativeTopLogprobs([]float32{1e30, 1e30}, 0, 2)
	if err != nil || len(row) != 2 {
		t.Fatalf("log probability row = %v, err = %v", row, err)
	}
	for _, result := range append(row, chosen) {
		if math.Abs(result.Logprob+math.Ln2) > 1e-10 {
			t.Fatalf("equal logit probability = %g, want 0.5", math.Exp(result.Logprob))
		}
	}
}
