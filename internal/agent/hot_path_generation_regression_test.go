package agent

import (
	"context"
	"encoding/json"
	"math"
	"strings"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/model"
	"github.com/anthony-chaudhary/fak/internal/tokenizer"
)

// fak-test:runtime fast est=30ms lane=default
func TestHotPathGenerationExplicitEOS(t *testing.T) {
	zeroVocab := strings.ReplaceAll(buildByteVocab(), `\u003c|endoftext|\u003e`, `\u003czero\u003e`)
	tok, err := tokenizer.ParseJSON([]byte(zeroVocab))
	if err != nil {
		t.Fatal(err)
	}
	if piece, err := tok.Decode([]int{0}); err != nil || piece != "<zero>" {
		t.Fatalf("EOS fixture token 0 decoded as %q, error %v", piece, err)
	}
	for _, tc := range []struct {
		name, config, content, finish string
		completionTokens              int
	}{
		{"missing", `{}`, "<zero>", "length", 1},
		{"explicit_zero", `{"eos_token_id":0}`, "", "stop", 0},
	} {
		t.Run(tc.name, func(t *testing.T) {
			cfg := tinyConcurrencyConfig()
			if err := json.Unmarshal([]byte(tc.config), &cfg); err != nil {
				t.Fatal(err)
			}
			m := model.NewSynthetic(cfg)
			m.Quantize()
			p := NewInKernelPlanner(m, tok, "generation-eos", false, nil, false)
			greedy := 0.0
			ctx := WithRequestTraceID(context.Background(), tc.name)
			comp, err := p.Complete(ctx, []Message{{Role: RoleUser, Content: "a"}}, nil,
				WithTemperature(&greedy), WithLogitBias(map[int]float64{0: 100}), WithMaxTokens(1))
			if err != nil {
				t.Fatal(err)
			}
			obs, ok := p.NativePhaseObservation(tc.name)
			if !ok || obs.FirstDraw == nil || obs.FirstDraw.TokenID == nil || *obs.FirstDraw.TokenID != 0 {
				t.Fatalf("expected forced first draw of token 0, got %+v", obs.FirstDraw)
			}
			if comp.Message.Content != tc.content || comp.FinishReason != tc.finish || comp.Usage.CompletionTokens != tc.completionTokens {
				t.Fatalf("content/finish/usage=%q/%q/%d, want %q/%q/%d", comp.Message.Content, comp.FinishReason, comp.Usage.CompletionTokens, tc.content, tc.finish, tc.completionTokens)
			}
		})
	}
}

// fak-test:runtime fast est=50ms lane=default
func TestHotPathGenerationSeededReasoningCutoff(t *testing.T) {
	for _, tc := range []struct {
		name, parser, suffix, content, reasoning string
		seeded                                   bool
	}{
		{"qwen_seeded", ReasoningParserQwen3, "<think>\n\n", "", "a", true},
		{"qwen_unseeded", ReasoningParserQwen3, "answer:", "a", "", false},
		{"ergo_qwen_marker", ReasoningParserErgo, "<think>\n\n", "a", "", true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			t.Setenv(reasoningParserEnv, tc.parser)
			p := nativeJinjaPlanner(t, "{% for m in messages %}{{m.content}}\n{% endfor %}"+tc.suffix)
			ids, err := p.tok.Encode("a")
			if err != nil || len(ids) != 1 {
				t.Fatalf("reasoning fixture token: %v %v", ids, err)
			}
			greedy := 0.0
			opts := []SampleOpt{WithTemperature(&greedy), WithLogitBias(map[int]float64{ids[0]: 100}), WithMaxTokens(1)}
			messages := []Message{{Role: RoleUser, Content: "think"}}
			ctx := context.Background()
			prepared, err := p.preparePrompt(ctx, messages, nil, applySampleOpts(opts...))
			if err != nil || strings.HasSuffix(prepared.rendered, qwenThinkAssistantSeed) != tc.seeded {
				t.Fatalf("prepared fixture %q, error %v, want Qwen seed=%t", prepared.rendered, err, tc.seeded)
			}
			for _, perToken := range []bool{false, true} {
				var streamed strings.Builder
				comp, err := p.CompleteStream(ctx, func(piece string) error {
					streamed.WriteString(piece)
					return nil
				}, messages, nil, append(opts, WithPerTokenStream(perToken))...)
				if err != nil {
					t.Fatal(err)
				}
				if comp.Message.Content != tc.content || comp.Message.ReasoningContent != tc.reasoning || streamed.String() != tc.content || comp.FinishReason != "length" {
					t.Fatalf("per-token=%v content=%q reasoning=%q streamed=%q finish=%q, want %q content and %q reasoning", perToken, comp.Message.Content, comp.Message.ReasoningContent, streamed.String(), comp.FinishReason, tc.content, tc.reasoning)
				}
			}
		})
	}
}

// fak-test:runtime fast est=250ms lane=default
func TestHotPathGenerationConstrainedCycle(t *testing.T) {
	p := nativeStructuredTestPlanner(t)
	greedy := 0.0
	comp, err := p.Complete(context.Background(), []Message{{Role: RoleUser, Content: "Return the required string."}}, nil,
		WithGuidedDecode(nativeRegexGuided(t, "guided_regex", `a{70}b`)), WithTemperature(&greedy), WithMaxTokens(72))
	if err != nil {
		t.Fatal(err)
	}
	want := strings.Repeat("a", 70) + "b"
	if comp.Message.Content != want || comp.FinishReason != "stop" || comp.Usage.CompletionTokens != len(want) {
		t.Fatalf("content=%q finish=%q tokens=%d, want %q stop %d", comp.Message.Content, comp.FinishReason, comp.Usage.CompletionTokens, want, len(want))
	}
}

// fak-test:runtime fast est=10ms lane=default
func TestHotPathGenerationProcessedLogprobs(t *testing.T) {
	measurement := &nativeInferenceMeasurement{inferenceDisabled: true, topLogprobsK: 2}
	lane := &decodeLane{
		logits: []float32{2, 1, 0}, maxNew: 1, measurement: measurement,
		logitBias: model.LogitBias{1: 3}, freqPenalty: 1, presPenalty: 0.5, counts: []int32{2, 0, 0},
	}
	lane.decodeOne(context.Background())
	if lane.err != nil {
		t.Fatal(lane.err)
	}
	if len(measurement.topChosen) != 1 || len(measurement.topRows) != 1 || len(measurement.topRows[0]) != 2 {
		t.Fatalf("chosen=%+v rows=%+v", measurement.topChosen, measurement.topRows)
	}
	chosen, row := measurement.topChosen[0], measurement.topRows[0]
	wantLogprob := -math.Log1p(math.Exp(-4.5) + math.Exp(-4))
	if chosen.TokenID != 1 || row[0] != chosen || row[1].TokenID != 2 || math.Abs(chosen.Logprob-wantLogprob) > 1e-12 {
		t.Fatalf("chosen=%+v row=%+v, want ids 1 and 2 with chosen logprob %g", chosen, row, wantLogprob)
	}
	if lane.logits[0] != 2 || lane.logits[1] != 1 {
		t.Fatalf("sampler changed source logits %v", lane.logits)
	}
}

func TestHotPathGenerationSeededReasoningHonorsSelectedParser(t *testing.T) {
	t.Setenv(reasoningParserEnv, ReasoningParserErgo)
	p := nativeJinjaPlanner(t, "{% for m in messages %}{{m.content}}\n{% endfor %}<think>\n")
	ids, err := p.tok.Encode("a")
	if err != nil || len(ids) != 1 {
		t.Fatalf("reasoning fixture token: %v %v", ids, err)
	}
	greedy := 0.0
	comp, err := p.Complete(t.Context(), []Message{{Role: RoleUser, Content: "respond"}}, nil,
		WithTemperature(&greedy), WithLogitBias(map[int]float64{ids[0]: 100}), WithMaxTokens(1))
	if err != nil {
		t.Fatal(err)
	}
	if comp.Message.Content != "a" || comp.Message.ReasoningContent != "" {
		t.Fatalf("content=%q reasoning=%q, want visible a with the selected parser", comp.Message.Content, comp.Message.ReasoningContent)
	}
}

func TestHotPathGenerationProcessedLogprobsAfterVocabularyShrinks(t *testing.T) {
	measurement := &nativeInferenceMeasurement{inferenceDisabled: true, topLogprobsK: 3}
	lane := &decodeLane{
		logits: []float32{0, 0, 30}, maxNew: 2, measurement: measurement,
		logitBias: model.LogitBias{1: 4},
	}
	if _, advance := lane.decodeOne(t.Context()); !advance || lane.err != nil {
		t.Fatalf("initial sample advance=%t err=%v", advance, lane.err)
	}
	lane.logits = []float32{-2, 0}
	lane.decodeOne(t.Context())
	if lane.err != nil || len(measurement.topRows) != 2 {
		t.Fatalf("rows=%v err=%v", measurement.topRows, lane.err)
	}
	row := measurement.topRows[1]
	want := -math.Log1p(math.Exp(-6))
	if len(row) != 2 || row[0].TokenID != 1 || math.Abs(row[0].Logprob-want) > 1e-12 {
		t.Fatalf("got %v, want only current vocabulary with token 1 at logprob %g", row, want)
	}
}

func TestHotPathGenerationReceiptAllowsRepeatingTokens(t *testing.T) {
	const maxNew = 70
	measurement := &nativeInferenceMeasurement{}
	lane := &decodeLane{logits: []float32{0, 2}, maxNew: maxNew, measurement: measurement}
	for !lane.done {
		if _, advance := lane.decodeOne(t.Context()); !advance {
			break
		}
	}
	if lane.err != nil || lane.stopped || lane.gen != maxNew || len(measurement.tokenIDs) != maxNew {
		t.Fatalf("err=%v stopped=%t generated=%d recorded=%d, want %d tokens", lane.err, lane.stopped, lane.gen, len(measurement.tokenIDs), maxNew)
	}
}
