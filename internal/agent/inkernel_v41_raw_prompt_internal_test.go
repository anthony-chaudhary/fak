package agent

import (
	"slices"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/model"
)

// Only a raw-marked request on DeepSeek V4.1 skips the chat template; every other
// family, and V4.1 chat, keep their renderer.
// fak-test:runtime fast est=1ms
func TestV41RawPromptOnlyForRawDeepSeekV41(t *testing.T) {
	v41, qwen := model.Config{ModelType: "deepseek41"}, model.Config{ModelType: "qwen3"}
	for _, c := range []struct {
		cfg  model.Config
		sp   SampleParams
		want bool
	}{
		{v41, SampleParams{RawPrompt: true}, true},
		{v41, SampleParams{}, false},
		{qwen, SampleParams{RawPrompt: true}, false},
	} {
		if got := inKernelRawV41Prompt(c.cfg, c.sp); got != c.want {
			t.Errorf("%s raw=%v: raw path %v, want %v", c.cfg.ModelType, c.sp.RawPrompt, got, c.want)
		}
		if raw := inKernelPromptRendererID(c.cfg, c.sp) == "deepseek41-raw-bos-v1"; raw != c.want {
			t.Errorf("%s raw=%v: renderer raw=%v, want %v", c.cfg.ModelType, c.sp.RawPrompt, raw, c.want)
		}
	}
}

// Explicit add_bos_token controls raw V4.1 input construction, while an absent
// key keeps the historical prepend and an already explicit BOS is never doubled.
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

func boolPointer(v bool) *bool { return &v }

// The V4.1 template closes each assistant reply with EOS and opens the next
// generation as a non-thinking assistant turn.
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
