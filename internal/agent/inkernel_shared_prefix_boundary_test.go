package agent

import (
	"context"
	"errors"
	"reflect"
	"strings"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/compute"
	"github.com/anthony-chaudhary/fak/internal/model"
)

// fak-test:runtime fast est=1s
func TestInKernelPrefillCheckpointsOrdersAndDedupes(t *testing.T) {
	for _, tc := range []struct {
		name                                  string
		matched, cacheable, boundary, prompts int
		want                                  []int
	}{
		{"cold no boundary falls back to grid", 0, 0, 0, 150, []int{128}},
		{"boundary before grid", 0, 0, 40, 150, []int{40, 128}},
		{"boundary after divergence", 0, 80, 100, 150, []int{80, 100}},
		{"boundary equals divergence", 0, 80, 80, 150, []int{80}},
		{"near-grid divergence defers to grid", 0, 30, 40, 150, []int{40, 128}},
		{"boundary already restored", 40, 40, 40, 150, []int{128}},
		{"boundary at prompt end left to full admission", 0, 0, 150, 150, []int{128}},
		{"short prompt boundary only", 0, 0, 20, 50, []int{20}},
	} {
		if got := inKernelPrefillCheckpoints(tc.matched, tc.cacheable, tc.boundary, tc.prompts); !reflect.DeepEqual(got, tc.want) {
			t.Errorf("%s: checkpoints(%d,%d,%d,%d)=%v, want %v", tc.name, tc.matched, tc.cacheable, tc.boundary, tc.prompts, got, tc.want)
		}
	}
}

// fak-test:runtime fast est=1s
func TestInKernelSharedPrefixTextEndsAtSystemBlock(t *testing.T) {
	msgs := []Message{{Role: RoleSystem, Content: "be terse"}, {Role: RoleUser, Content: "hi"}}
	tools := []ToolDef{{Type: "function", Function: ToolDefFunction{Name: "Read", Description: "read a file"}}}
	for name, rendered := range map[string]string{
		"chatml": renderChatMLTools(msgs, tools),
		"ornith": renderOrnithQwen35ChatMLTools(msgs, tools, false),
	} {
		shared := inKernelSharedPrefixText(rendered)
		if !strings.HasPrefix(shared, inKernelSharedBlockOpen) || !strings.HasSuffix(shared, inKernelSharedBlockEnd) ||
			!strings.Contains(shared, "be terse") || !strings.Contains(shared, "read a file") ||
			!strings.HasPrefix(rendered[len(shared):], "<|im_start|>user\n") {
			t.Errorf("%s: shared block %q does not end exactly at the system/tools block", name, shared)
		}
	}
	if got := inKernelSharedPrefixText(renderChatMLTools([]Message{{Role: RoleUser, Content: "hi"}}, nil)); got != "" {
		t.Errorf("no system block: shared=%q, want empty", got)
	}

	for _, tc := range []struct {
		name     string
		rendered string
		want     string
	}{
		{
			name:     "chatml without trailing newline",
			rendered: "<|im_start|>system\nbe terse<|im_end|><|im_start|>user\nhi<|im_end|>\n",
			want:     "<|im_start|>system\nbe terse<|im_end|>",
		},
		{
			name:     "llama3",
			rendered: "<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\nbe terse<|eot_id|><|start_header_id|>user<|end_header_id|>\n\nhi<|eot_id|>",
			want:     "<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\nbe terse<|eot_id|>",
		},
		{
			name:     "llama3 without bos",
			rendered: "<|start_header_id|>system<|end_header_id|>\n\nbe terse<|eot_id|><|start_header_id|>user<|end_header_id|>\n\nhi<|eot_id|>",
			want:     "<|start_header_id|>system<|end_header_id|>\n\nbe terse<|eot_id|>",
		},
		{
			name:     "gemma",
			rendered: "<bos><start_of_turn>system\nbe terse<end_of_turn>\n<start_of_turn>user\nhi<end_of_turn>\n",
			want:     "<bos><start_of_turn>system\nbe terse<end_of_turn>\n",
		},
		{
			name:     "mistral system block",
			rendered: "<s>[SYSTEM_PROMPT]be terse[/SYSTEM_PROMPT][INST]hi[/INST]",
			want:     "<s>[SYSTEM_PROMPT]be terse[/SYSTEM_PROMPT]",
		},
		{
			name:     "deepseek v41 with system",
			rendered: "<｜begin▁of▁sentence｜>be terse<｜User｜>hi<｜Assistant｜>",
			want:     "<｜begin▁of▁sentence｜>be terse",
		},
		{
			name:     "deepseek v41 without system",
			rendered: "<｜begin▁of▁sentence｜><｜User｜>hi<｜Assistant｜>",
			want:     "",
		},
		{
			name:     "unrecognized template",
			rendered: "System: be terse\nUser: hi\nAssistant:",
			want:     "",
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			if got := inKernelSharedPrefixText(tc.rendered); got != tc.want {
				t.Errorf("inKernelSharedPrefixText(%q)=%q, want %q", tc.rendered, got, tc.want)
			}
			if tc.want == "" {
				if boundary := inKernelSharedPrefixBoundaryTokens(func(string) ([]int, error) {
					t.Fatal("encode must not run for unrecognized template")
					return nil, nil
				}, tc.rendered, []int{1, 2, 3}); boundary != 0 {
					t.Errorf("boundary=%d, want 0", boundary)
				}
			}
		})
	}
}

// Subagent fan-out witness: a parent (system S + user A) and its FIRST child
// (system S + user B) on a recurrent hybrid. Recurrent state cannot be truncated,
// so before the shared-boundary snapshot the first child restored 0 tokens; it must
// now restore at least the rendered system/tools block, and its output must equal a
// cold reference.
// fak-test:runtime fast est=4s lane=default
func TestInKernelFirstFanOutChildRestoresSharedSystemBoundary(t *testing.T) {
	t.Setenv("FAK_INKERNEL_RADIX", "on")
	system := "You are a subagent of a coding harness. Follow the plan, cite files, and keep answers short. " +
		"Never invent tool output; report blockers with the exact command that failed."
	tools := []ToolDef{
		{Type: "function", Function: ToolDefFunction{Name: "Read", Description: "read a file from the workspace"}},
		{Type: "function", Function: ToolDefFunction{Name: "Grep", Description: "search file contents"}},
	}
	parent := []Message{{Role: RoleSystem, Content: system}, {Role: RoleUser, Content: "Summarize the parent task in one line."}}
	child := []Message{{Role: RoleSystem, Content: system}, {Role: RoleUser, Content: "Child B: list the files you would read first."}}
	opts := []SampleOpt{WithMaxTokens(3)}

	for _, tc := range []struct {
		name      string
		modelType string
		device    bool
	}{
		{"chatml/device", "", true},
		{"ornith-qwen35/device", "qwen3_5", true},
		{"chatml/host", "", false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			cfg := tinyHybridCfg()
			cfg.VocabSize = 320 // covers the probe tokenizer's byte vocab + ChatML specials
			cfg.ModelType = tc.modelType
			newPlanner := func(reuse bool) *InKernelPlanner {
				var backend compute.Backend
				if tc.device {
					backend = &countingBackend{Backend: compute.Default(), deviceMemory: true}
				}
				p := NewInKernelPlanner(model.NewSynthetic(cfg), loadProbeTok(t), "shared-boundary-hybrid", false, backend, false)
				p.quant = false
				if !reuse {
					p.tree, p.scopedTree = nil, nil
				}
				return p
			}
			p := newPlanner(true)
			if p.tree == nil {
				t.Fatal("precondition: prefix reuse tree disabled")
			}
			preparedTools, err := p.preparePrompt(context.Background(), child, tools, applySampleOpts(opts...), opts...)
			if err != nil {
				t.Fatal(err)
			}
			boundary := preparedTools.sharedBoundary
			if boundary <= 0 || boundary >= len(preparedTools.ids) {
				t.Fatalf("shared boundary=%d of %d prompt tokens, want inside the prompt", boundary, len(preparedTools.ids))
			}

			parentComp, err := p.Complete(context.Background(), parent, tools, opts...)
			if err != nil {
				t.Fatalf("parent: %v", err)
			}
			if got := parentComp.Usage.PromptTokensDetails.CachedTokens; got != 0 {
				t.Fatalf("cold parent restored %d tokens, want 0", got)
			}
			childComp, err := p.Complete(context.Background(), child, tools, opts...)
			if err != nil {
				t.Fatalf("first child: %v", err)
			}
			restored := childComp.Usage.PromptTokensDetails.CachedTokens
			if restored < boundary {
				t.Fatalf("first child restored %d tokens, want >= shared system/tools boundary %d", restored, boundary)
			}
			coldComp, err := newPlanner(false).Complete(context.Background(), child, tools, opts...)
			if err != nil {
				t.Fatalf("cold child reference: %v", err)
			}
			if childComp.Message.Content != coldComp.Message.Content {
				t.Fatalf("warm child content %q != cold reference %q", childComp.Message.Content, coldComp.Message.Content)
			}
			t.Logf("SW-VERIFIED first child restored %d/%d prompt tokens (boundary %d); no hardware-performance claim",
				restored, childComp.Usage.PromptTokens, boundary)
		})
	}
}

// The speculative/MTP generation path admits the same shared-boundary checkpoint, so
// the first fan-out child restores the parent's shared prefix there too. The prompts
// are shorter than one 64-token grid block, so the historical grid checkpoint alone
// left the first child at 0 restored tokens.
// fak-test:runtime fast est=2s lane=default
func TestInKernelSpeculativeFirstFanOutChildRestoresSharedBoundary(t *testing.T) {
	cfg := speculativeHybridConfig()
	m := model.NewSynthetic(cfg)
	m.Quantize()
	backend := &prefixReuseQwenBackend{Backend: compute.Default()}
	shared := synthIDs(cfg.VocabSize, 40, 77001)
	parent := append(append([]int(nil), shared...), synthIDs(cfg.VocabSize, 20, 77002)...)
	child := append(append([]int(nil), shared...), synthIDs(cfg.VocabSize, 20, 77003)...)
	ctx := withInKernelSharedPrefixBoundary(context.Background(), len(shared))
	run := func(p *InKernelPlanner, ids []int) ([]int, inKernelGenerateResult) {
		t.Helper()
		var out []int
		res, err := p.generateReusedRecovering(ctx, ids, 4, 0, 0, 0, nil, 0, 0, nil, func(token int) bool {
			out = append(out, token)
			return false
		})
		if err != nil {
			t.Fatalf("speculative decode len=%d: %v", len(ids), err)
		}
		return out, res
	}

	cold := NewInKernelPlanner(m, nil, "spec-boundary-cold", false, backend, false)
	cold.EnableSpeculativeDecoding(&speculativeRequestProbe{err: errors.New("draft unavailable")}, 4)
	cold.tree, cold.scopedTree = nil, nil
	want, _ := run(cold, child)

	probe := &speculativeRequestProbe{err: errors.New("draft unavailable")}
	p := NewInKernelPlanner(m, nil, "spec-boundary-reuse", false, backend, false)
	p.EnableSpeculativeDecoding(probe, 4)
	if p.tree == nil {
		t.Fatal("precondition: eligible hybrid backend did not initialize prefix reuse")
	}
	if _, res := run(p, parent); res.matched != 0 {
		t.Fatalf("cold parent matched=%d, want 0", res.matched)
	}
	got, res := run(p, child)
	if probe.calls == 0 {
		t.Fatal("precondition: speculative path was not exercised")
	}
	if res.matched < len(shared) {
		t.Fatalf("first speculative child matched=%d, want >= shared boundary %d", res.matched, len(shared))
	}
	if !reflect.DeepEqual(got, want) {
		t.Fatalf("warm child output=%v, want cold output=%v", got, want)
	}
}

// Cross-session single-turn prefix reuse witness for Jinja-templated models
// (nativeChatTemplate != nil, e.g. Qwen/Inkling2 ChatML): Session 1 admits a
// sharedBoundary snapshot and Session 2 (different user prompt, same system+tools
// head) achieves CachedTokens == sharedBoundary on its very first turn.
// fak-test:runtime fast est=3s lane=default
func TestNativeChatTemplateCrossSessionSharedPrefixReuse(t *testing.T) {
	t.Setenv("FAK_INKERNEL_RADIX", "on")
	const chatMLSource = "{% if tools %}<|im_start|>system\n{% for m in messages %}{% if m.role == 'system' %}{{ m.content }}\n{% endif %}{% endfor %}# Tools\n{% for t in tools %}{{ t.function.name }}: {{ t.function.description }}\n{% endfor %}<|im_end|>\n{% endif %}{% for m in messages %}{% if m.role != 'system' or not tools %}<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n{% endif %}{% endfor %}{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}"
	system := "You are a subagent of a coding harness. Follow the plan, cite files, and keep answers short."
	tools := []ToolDef{
		{Type: "function", Function: ToolDefFunction{Name: "Read", Description: "read a file from the workspace"}},
		{Type: "function", Function: ToolDefFunction{Name: "Grep", Description: "search file contents"}},
	}
	session1 := []Message{{Role: RoleSystem, Content: system}, {Role: RoleUser, Content: "Session 1: inspect the repo root."}}
	session2 := []Message{{Role: RoleSystem, Content: system}, {Role: RoleUser, Content: "Session 2: list the package files."}}
	opts := []SampleOpt{WithMaxTokens(3)}

	cfg := tinyHybridCfg()
	cfg.VocabSize = 320
	selected := nativeJinjaBound(t, chatMLSource, "shared-boundary-jinja")
	newPlanner := func(reuse bool) *InKernelPlanner {
		backend := &countingBackend{Backend: compute.Default(), deviceMemory: true}
		p := NewInKernelPlannerWithConfig(model.NewSynthetic(cfg), loadProbeTok(t), "shared-boundary-jinja", false, backend, false, InKernelPlannerConfig{ChatTemplate: selected})
		p.quant = false
		if !reuse {
			p.tree, p.scopedTree = nil, nil
		}
		return p
	}
	p := newPlanner(true)
	if p.tree == nil {
		t.Fatal("precondition: prefix reuse tree disabled")
	}
	prepared, err := p.preparePrompt(context.Background(), session2, tools, applySampleOpts(opts...), opts...)
	if err != nil {
		t.Fatal(err)
	}
	boundary := prepared.sharedBoundary
	if boundary <= 0 || boundary >= len(prepared.ids) {
		t.Fatalf("shared boundary=%d of %d prompt tokens, want inside the prompt", boundary, len(prepared.ids))
	}

	s1Comp, err := p.Complete(context.Background(), session1, tools, opts...)
	if err != nil {
		t.Fatalf("session 1: %v", err)
	}
	if got := s1Comp.Usage.PromptTokensDetails.CachedTokens; got != 0 {
		t.Fatalf("cold session 1 restored %d tokens, want 0", got)
	}
	s2Comp, err := p.Complete(context.Background(), session2, tools, opts...)
	if err != nil {
		t.Fatalf("session 2: %v", err)
	}
	restored := s2Comp.Usage.PromptTokensDetails.CachedTokens
	if restored != boundary {
		t.Fatalf("session 2 first turn restored %d tokens, want exact sharedBoundary %d", restored, boundary)
	}
	coldComp, err := newPlanner(false).Complete(context.Background(), session2, tools, opts...)
	if err != nil {
		t.Fatalf("cold session 2 reference: %v", err)
	}
	if s2Comp.Message.Content != coldComp.Message.Content {
		t.Fatalf("warm session 2 content %q != cold reference %q", s2Comp.Message.Content, coldComp.Message.Content)
	}
}
