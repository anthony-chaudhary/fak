package agent

import (
	"context"
	"encoding/json"
	"os"
	"path/filepath"
	"slices"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/model"
	"github.com/anthony-chaudhary/fak/internal/tokenizer"
)

// fak-test:runtime fast est=1ms
func TestRawPromptHonoredForDeepSeekV41AndQwen(t *testing.T) {
	v41 := model.Config{ModelType: "deepseek41"}
	v41NoBOS := model.Config{ModelType: "deepseek41", AddBOSToken: boolPointer(false)}
	qwen := model.Config{ModelType: "qwen3"}
	qwenAddBOS := model.Config{ModelType: "qwen3", AddBOSToken: boolPointer(true)}
	qwen35 := model.Config{ModelType: "qwen3_5", LayerTypes: []string{"linear_attention", "full_attention"}}
	for _, c := range []struct {
		cfg          model.Config
		sp           SampleParams
		wantRenderer string
		wantRawText  bool
	}{
		{v41, SampleParams{RawPrompt: true}, "deepseek41-raw-bos-v1", true},
		{v41NoBOS, SampleParams{RawPrompt: true}, "deepseek41-raw-v1", true},
		{v41, SampleParams{}, deepSeekV41ChatRendererID, false},
		{qwen, SampleParams{RawPrompt: true}, "raw-v1", true},
		{qwenAddBOS, SampleParams{RawPrompt: true}, "raw-bos-v1", true},
		{qwen35, SampleParams{RawPrompt: true}, "raw-v1", true},
		{qwen, SampleParams{}, "qwen-chatml-v1:thinking", false},
	} {
		if got := inKernelPromptRendererID(c.cfg, c.sp); got != c.wantRenderer {
			t.Errorf("%s raw=%v: renderer=%q want %q", c.cfg.ModelType, c.sp.RawPrompt, got, c.wantRenderer)
		}
		rendered := inKernelRenderPrompt([]Message{{Role: RoleUser, Content: "hello"}}, nil, c.cfg, c.sp)
		if (rendered == "hello") != c.wantRawText {
			t.Errorf("%s raw=%v: rendered=%q wantRaw=%v", c.cfg.ModelType, c.sp.RawPrompt, rendered, c.wantRawText)
		}
	}
}

// fak-test:runtime fast est=1ms
func TestV41RawBOSPolicyTriStateAndDedup(t *testing.T) {
	bos := 0
	for _, tc := range []struct {
		name string
		add  *bool
		ids  []int
		want []int
	}{
		{name: "undeclared_legacy", ids: []int{671}, want: []int{0, 671}},
		{name: "explicit_true", add: boolPointer(true), ids: []int{671}, want: []int{0, 671}},
		{name: "explicit_false", add: boolPointer(false), ids: []int{671}, want: []int{671}},
		{name: "already_explicit", add: boolPointer(true), ids: []int{0, 671}, want: []int{0, 671}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			m := model.NewSynthetic(model.Config{ModelType: "deepseek41", HiddenSize: 4, NumLayers: 1, NumHeads: 1, NumKVHeads: 1, HeadDim: 4, IntermediateSize: 8, VocabSize: 16, RMSNormEps: 1e-5, RopeTheta: 10000, BOSTokenID: &bos, AddBOSToken: tc.add, EOSTokenID: -1})
			p := &InKernelPlanner{m: m}
			got := p.applyInKernelBOS(append([]int(nil), tc.ids...), SampleParams{RawPrompt: true})
			if !slices.Equal(got, tc.want) {
				t.Fatalf("ids=%v want=%v", got, tc.want)
			}
		})
	}
}

// fak-test:runtime fast est=1ms
func TestQwenRawBOSPolicyRespectsAddBOSToken(t *testing.T) {
	bos := 151643
	for _, tc := range []struct {
		name string
		add  *bool
		ids  []int
		want []int
	}{
		{name: "undeclared_no_stray_bos", ids: []int{760, 369}, want: []int{760, 369}},
		{name: "explicit_false", add: boolPointer(false), ids: []int{760, 369}, want: []int{760, 369}},
		{name: "explicit_true", add: boolPointer(true), ids: []int{760, 369}, want: []int{bos, 760, 369}},
		{name: "already_explicit", add: boolPointer(true), ids: []int{bos, 760, 369}, want: []int{bos, 760, 369}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			m := model.NewSynthetic(model.Config{ModelType: "qwen3_5", HiddenSize: 4, NumLayers: 1, NumHeads: 1, NumKVHeads: 1, HeadDim: 4, IntermediateSize: 8, VocabSize: 16, RMSNormEps: 1e-5, RopeTheta: 10000, BOSTokenID: &bos, AddBOSToken: tc.add, EOSTokenID: -1})
			p := &InKernelPlanner{m: m}
			got := p.applyInKernelBOS(append([]int(nil), tc.ids...), SampleParams{RawPrompt: true})
			if !slices.Equal(got, tc.want) {
				t.Fatalf("ids=%v want=%v", got, tc.want)
			}
		})
	}
}

// fak-test:runtime fast est=500ms
func TestQwen38RawPromptEncodeParity(t *testing.T) {
	rawRef, err := os.ReadFile(filepath.Join("..", "ggufload", "testdata", "qwen4exp_reference_token_ids.json"))
	if err != nil {
		t.Fatal(err)
	}
	var ref struct {
		Prompts []struct {
			ID       string `json:"id"`
			Text     string `json:"text"`
			Rendered string `json:"rendered"`
			IDs      []int  `json:"input_token_ids"`
		} `json:"prompts"`
	}
	if err := json.Unmarshal(rawRef, &ref); err != nil {
		t.Fatal(err)
	}
	f := loadQwen4ExpHeader(t)
	cfg, err := f.Config()
	if err != nil {
		t.Fatal(err)
	}
	bos := 248044
	cfg.BOSTokenID = &bos
	gt, ok := f.GGMLTokenizer()
	if !ok {
		t.Fatal("no tokenizer in header")
	}
	tok, err := tokenizer.FromGGML(gt.Tokens, gt.Merges, gt.TokenTypes, gt.Pre)
	if err != nil {
		t.Fatal(err)
	}
	p := NewInKernelPlannerWithConfig(&model.Model{Cfg: cfg}, tok, "qwen3.8-raw", false, nil, false, InKernelPlannerConfig{
		ContextTokens:        8192,
		CompactHistoryBudget: 8,
		ElideStaleReads:      true,
		DeferColdTools:       true,
	})
	p.SetContextLayerMemo(NewContextLayerMemo())
	for _, tc := range ref.Prompts {
		prompt := tc.Text
		if prompt == "" {
			prompt = tc.Rendered
		}
		t.Run(tc.ID, func(t *testing.T) {
			got, err := p.EncodePrompt(context.Background(), []Message{{Role: RoleUser, Content: prompt}}, nil, WithRawPrompt())
			if err != nil {
				t.Fatal(err)
			}
			if got.RendererID != "raw-v1" {
				t.Fatalf("renderer=%q want raw-v1", got.RendererID)
			}
			if !slices.Equal(got.TokenIDs, tc.IDs) {
				t.Fatalf("%s: got %d tokens %v, want %d tokens %v", tc.ID, len(got.TokenIDs), got.TokenIDs[:min(20, len(got.TokenIDs))], len(tc.IDs), tc.IDs[:min(20, len(tc.IDs))])
			}
		})
	}
}

func boolPointer(v bool) *bool { return &v }

// fak-test:runtime fast est=1ms
func TestRenderDeepSeekV41ChatMultiTurn(t *testing.T) {
	got := renderDeepSeekV41Chat([]Message{
		{Role: RoleSystem, Content: "S"},
		{Role: RoleUser, Content: "U1"},
		{Role: RoleAssistant, Content: "A1"},
		{Role: RoleUser, Content: "U2"},
	}, nil, nil)
	want := deepSeekV41BOS + "S" + deepSeekV41User + "U1" + deepSeekV41Assistant + "</think>A1" + deepSeekV41EOS +
		deepSeekV41User + "U2" + deepSeekV41Assistant + "</think>"
	if got != want {
		t.Fatalf("render = %q, want %q", got, want)
	}
	if id := inKernelPromptRendererID(model.Config{ModelType: "deepseek41"}, SampleParams{}); id != deepSeekV41ChatRendererID {
		t.Fatalf("V4.1 chat renderer = %q", id)
	}
	if id := inKernelPromptRendererID(model.Config{ModelType: "qwen3"}, SampleParams{}); id == deepSeekV41ChatRendererID {
		t.Fatal("non-V4.1 config took the V4.1 chat renderer")
	}
}
