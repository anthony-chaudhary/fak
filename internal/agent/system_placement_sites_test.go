package agent

import (
	"context"
	"strings"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/tokenizer"
)

// nativeRoleTemplate echoes every message role. The leading-only variant carries the
// Qwen-family refusal text, which is the template's per-backend declaration.
const (
	nativeRoleTemplateBody   = "{% for m in messages %}<|im_start|>{{ m.role }}\n{{m.content}}<|im_end|>\n{% endfor %}"
	nativeLeadingOnlySource  = nativeLeadingSystemRefusal + "\n" + nativeRoleTemplateBody
	nativeUnrestrictedSource = nativeRoleTemplateBody
)

func segmentText(segs []tokenizer.Segment) string {
	var b strings.Builder
	for _, s := range segs {
		b.WriteString(s.Text)
	}
	return b.String()
}

// fak-test:runtime fast est=1s lane=default
func TestSystemPlacementJinjaSiteFoldsLateSystemForLeadingOnlyTemplate(t *testing.T) {
	p := nativeJinjaPlanner(t, nativeLeadingOnlySource)
	if got := p.nativeChatTemplate.SystemPlacement(); got != SystemPlacementLeadingOnly {
		t.Fatalf("declared placement = %s, want leading_only", got)
	}
	messages := []Message{{Role: RoleUser, Content: "hi"}, {Role: RoleSystem, Content: "late steer"}}
	segs, err := p.renderNativeChatTemplate(context.Background(), messages, nil, SampleParams{})
	if err != nil {
		t.Fatal(err)
	}
	text := segmentText(segs)
	if strings.Contains(text, "<|im_start|>system") {
		t.Fatalf("late system reached the wire on a leading-only template:\n%s", text)
	}
	if !strings.Contains(text, "[system]\nlate steer") {
		t.Fatalf("late system was not folded into a user turn:\n%s", text)
	}
}

// fak-test:runtime fast est=1s lane=default
func TestSystemPlacementJinjaSiteNonStrictTranscriptByteIdentical(t *testing.T) {
	p := nativeJinjaPlanner(t, nativeUnrestrictedSource)
	if got := p.nativeChatTemplate.SystemPlacement(); got != SystemPlacementAny {
		t.Fatalf("unrestricted template declared %s, want any", got)
	}
	messages := []Message{
		{Role: RoleSystem, Content: "s"},
		{Role: RoleUser, Content: "u"},
		{Role: RoleSystem, Content: "late"},
	}
	segs, err := p.renderNativeChatTemplate(context.Background(), messages, nil, SampleParams{})
	if err != nil {
		t.Fatal(err)
	}
	want := "<|im_start|>system\ns<|im_end|>\n<|im_start|>user\nu<|im_end|>\n<|im_start|>system\nlate<|im_end|>\n"
	if got := segmentText(segs); got != want {
		t.Fatalf("non-strict render changed bytes:\n got %q\nwant %q", got, want)
	}
}

// fak-test:runtime fast est=10ms lane=default
func TestSystemPlacementDeclarationFromTemplateSource(t *testing.T) {
	if got := nativeJinjaBound(t, nativeLeadingOnlySource, "m").SystemPlacement(); got != SystemPlacementLeadingOnly {
		t.Fatalf("leading-only source declared %s", got)
	}
	if got := nativeJinjaBound(t, nativeUnrestrictedSource, "m").SystemPlacement(); got != SystemPlacementAny {
		t.Fatalf("unrestricted source declared %s", got)
	}
	var nilTemplate *NativeChatTemplate
	if got := nilTemplate.SystemPlacement(); got != SystemPlacementAny {
		t.Fatalf("nil template declared %s, want any", got)
	}
}

// fak-test:runtime fast est=10ms lane=default
func TestSystemPlacementInklingSiteFoldsOnlyWhenDeclared(t *testing.T) {
	messages := []Message{{Role: RoleUser, Content: "hi"}, {Role: RoleSystem, Content: "late"}}
	folded, err := inkling2RunPromptPlaced(messages, SampleParams{}, SystemPlacementLeadingOnly)
	if err != nil {
		t.Fatal(err)
	}
	text := segmentText(folded)
	if strings.Contains(text, "<|message_system|><|content_text|>late") {
		t.Fatalf("late system stayed a system message on a leading-only declaration:\n%s", text)
	}
	if !strings.Contains(text, "[system]\nlate") {
		t.Fatalf("late system was not folded:\n%s", text)
	}
	plain, err := inkling2RunPrompt(messages, SampleParams{})
	if err != nil {
		t.Fatal(err)
	}
	if got := segmentText(plain); !strings.Contains(got, "<|message_system|><|content_text|>late") || strings.Contains(got, "[system]") {
		t.Fatalf("default placement altered the transcript:\n%s", got)
	}
	leadingOnly := []Message{{Role: RoleSystem, Content: "s"}, {Role: RoleUser, Content: "u"}}
	a, err := inkling2RunPromptPlaced(leadingOnly, SampleParams{}, SystemPlacementLeadingOnly)
	if err != nil {
		t.Fatal(err)
	}
	b, err := inkling2RunPrompt(leadingOnly, SampleParams{})
	if err != nil {
		t.Fatal(err)
	}
	if segmentText(a) != segmentText(b) {
		t.Fatal("leading-only transcript changed under a leading-only declaration")
	}
}

// fak-test:runtime fast est=10ms lane=default
func TestSystemPlacementGoalSiteFoldsWorldStateOnlyWhenDeclared(t *testing.T) {
	env := map[string]string{"branch": "main"}
	folded := &GoalContinuationSession{GoalID: "g1", GoalStatement: "ship", Placement: SystemPlacementLeadingOnly}
	_, msg := folded.FormatWorldState(env, true)
	if msg.Role != RoleUser || !strings.HasPrefix(msg.Content, "[system]\n<codex_internal_context") {
		t.Fatalf("world state not folded for leading-only: role=%q content=%q", msg.Role, msg.Content)
	}

	plain := &GoalContinuationSession{GoalID: "g1", GoalStatement: "ship"}
	_, plainMsg := plain.FormatWorldState(env, true)
	bare := &GoalContinuationSession{GoalID: "g1", GoalStatement: "ship"}
	_, bareMsg := bare.formatWorldState(env, true)
	if plainMsg.Role != bareMsg.Role || plainMsg.Role != RoleSystem || plainMsg.Content != bareMsg.Content {
		t.Fatalf("default placement changed the world-state message: got %+v want %+v", plainMsg, bareMsg)
	}
}

// fak-test:runtime fast est=1s lane=default
// The Responses adapter is the documented no-fold site (adapters.go): its input items carry
// a typed system role that the Responses backend accepts mid-stream, so a late system
// message must reach the wire as a system item and never be rewritten into a user turn.
func TestSystemPlacementResponsesAdapterKeepsLateSystemTyped(t *testing.T) {
	body, err := openAIResponsesAdapter{}.MarshalRequest(adapterRequest{
		Model: "m",
		Messages: []Message{
			{Role: RoleUser, Content: "hi"},
			{Role: RoleSystem, Content: "late steer"},
		},
	})
	if err != nil {
		t.Fatal(err)
	}
	text := string(body)
	if strings.Contains(text, "[system]\nlate steer") {
		t.Fatalf("Responses adapter folded a late system message into a user turn:\n%s", text)
	}
	if !strings.Contains(text, "late steer") {
		t.Fatalf("late system message dropped from the Responses wire:\n%s", text)
	}
}
