package agent

import (
	"context"
	"errors"
	"os"
	"reflect"
	"strings"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/model"
)

// This file is the adversarial companion to reasoning_test.go. reasoning_test.go pins the
// registry's PURE surface (lookup/select/valid-list parity with splitReasoning). This file
// pins the parts that file does not reach:
//
//   - the operator surface FAK_INKERNEL_REASONING_PARSER and its resolution semantics
//     (unset vs blank vs registered vs unknown, case/whitespace folding, near-misses);
//   - the TYPED refusal (*UnknownReasoningParserError) and its Name/Valid payload;
//   - that the refusal fires on BOTH planner entry points, before any model work;
//   - that resolution is ONCE per planner and reused for the planner's life;
//   - the anti-dead-code property: the parser the selector names is the one the in-kernel
//     split path actually applies (see TestReasoningParserRegistryWiredIntoPlannerSplitPath).
//
// Tag literals are built from the package constants thinkOpen/thinkClose rather than
// spelled inline, so the shapes below cannot drift from the tags the split path matches.

// reasoningParserEnvName mirrors the operator surface. It is spelled literally here rather
// than referencing the unexported const so a rename of the const cannot silently make these
// tests vacuous (they would fail loudly instead).
const reasoningParserEnvName = "FAK_INKERNEL_REASONING_PARSER"

// unsetReasoningParserEnv makes the selector genuinely UNSET for the duration of the test
// and restores the ambient value afterwards. t.Setenv alone cannot express "unset": it
// always leaves the variable present. Setting then unsetting keeps t.Setenv's restore
// cleanup, so the ambient environment cannot leak in or out.
func unsetReasoningParserEnv(t *testing.T) {
	t.Helper()
	t.Setenv(reasoningParserEnvName, "sentinel-for-unset")
	if err := os.Unsetenv(reasoningParserEnvName); err != nil {
		t.Fatalf("os.Unsetenv(%s): %v", reasoningParserEnvName, err)
	}
	if _, present := os.LookupEnv(reasoningParserEnvName); present {
		t.Fatalf("%s still present after Unsetenv", reasoningParserEnvName)
	}
}

// reasoningParserFuncPointer identifies a function value by its code pointer. Two
// ReasoningParser values that name the same function share a pointer; a distinct
// implementation does not. This is how the tests below distinguish "the registry handed
// back the default" from "the registry handed back some other function that happens to
// agree on today's inputs".
func reasoningParserFuncPointer(p ReasoningParser) uintptr {
	return reflect.ValueOf(p).Pointer()
}

// reasoningParserSpecShapes are the four tag shapes the spec names, with the segmentation
// the DEFAULT parser must produce for each. They are the byte-identity contract the
// default path must not drift from.
var reasoningParserSpecShapes = []struct {
	name          string
	in            string
	wantReasoning string
	wantContent   string
}{
	{
		name:          "open_and_close",
		in:            thinkOpen + "reasoning" + thinkClose + "answer",
		wantReasoning: "reasoning",
		wantContent:   "answer",
	},
	{
		name:          "close_only_preseeded",
		in:            "reasoning here" + thinkClose + "the answer",
		wantReasoning: "reasoning here",
		wantContent:   "the answer",
	},
	{
		name:          "no_tags_byte_identical",
		in:            "  plain answer, no tags  ",
		wantReasoning: "",
		wantContent:   "  plain answer, no tags  ",
	},
	{
		name:          "unclosed_open_is_all_reasoning",
		in:            thinkOpen + "still going",
		wantReasoning: "still going",
		wantContent:   "",
	},
}

// newReasoningParserTestPlanner builds a real (synthetic-model) planner. The refusal tests
// do not need it — they use a bare &InKernelPlanner{} because the refusal must fire before
// any model work — but the tests that must reach a SUCCESSFUL Complete do.
func newReasoningParserTestPlanner(t *testing.T) *InKernelPlanner {
	t.Helper()
	m := model.NewSynthetic(tinyConcurrencyConfig())
	// The planner's served path runs the Q8_0 forward (quant=true), so the synthetic model
	// must carry its q8 layer cache or the first decode panics.
	m.Quantize()
	return NewInKernelPlanner(m, loadProbeTok(t), "tiny-reasoning-parser", false, nil, false)
}

// TestReasoningParserRegistryUnsetAndBlankResolveToDefault pins the UNSET and
// blank/whitespace-only arms: both are the DEFAULT parser, both are NOT an error, and the
// default reproduces the four spec shapes byte-for-byte.
func TestReasoningParserRegistryUnsetAndBlankResolveToDefault(t *testing.T) {
	unsetReasoningParserEnv(t)

	// The env var is genuinely absent, so the planner's read of it is the unset arm.
	if v, present := os.LookupEnv(reasoningParserEnvName); present {
		t.Fatalf("%s present (%q) after unset", reasoningParserEnvName, v)
	}

	blank := []string{"", " ", "\t", "\n", "  \t\n  ", "\r\n"}
	for _, name := range blank {
		p, ok := LookupReasoningParser(name)
		if !ok {
			t.Errorf("LookupReasoningParser(%q) ok=false, want true (blank is the default, not an error)", name)
			continue
		}
		if p == nil {
			t.Errorf("LookupReasoningParser(%q) returned a nil parser", name)
			continue
		}
		for _, shape := range reasoningParserSpecShapes {
			gotR, gotC := p(shape.in)
			if gotR != shape.wantReasoning || gotC != shape.wantContent {
				t.Errorf("LookupReasoningParser(%q)(%q) = (%q,%q), want (%q,%q)",
					name, shape.in, gotR, gotC, shape.wantReasoning, shape.wantContent)
			}
		}
	}

	// SelectReasoningParser must agree with LookupReasoningParser on the blank arm, and
	// must hand back the SAME function value (not a re-implementation).
	lookupDefault, _ := LookupReasoningParser("")
	for _, name := range blank {
		sel := SelectReasoningParser(name)
		if reasoningParserFuncPointer(sel) != reasoningParserFuncPointer(lookupDefault) {
			t.Errorf("SelectReasoningParser(%q) is a different function than LookupReasoningParser(\"\")", name)
		}
	}
}

// TestReasoningParserRegistryRegisteredNameFoldsCaseAndWhitespace pins that the registered
// name resolves under case folding and surrounding-whitespace trimming, and that every
// spelling lands on the SAME function value as the canonical constant.
func TestReasoningParserRegistryRegisteredNameFoldsCaseAndWhitespace(t *testing.T) {
	unsetReasoningParserEnv(t)

	canonical, ok := LookupReasoningParser(ReasoningParserQwen3)
	if !ok {
		t.Fatalf("LookupReasoningParser(%q) ok=false, want true", ReasoningParserQwen3)
	}
	wantPtr := reasoningParserFuncPointer(canonical)

	spellings := []string{
		ReasoningParserQwen3,
		"QWEN3",
		"Qwen3",
		"qWeN3",
		"  qwen3  ",
		"\tqwen3\n",
		"\n  QWEN3 \t",
	}
	for _, name := range spellings {
		p, ok := LookupReasoningParser(name)
		if !ok {
			t.Errorf("LookupReasoningParser(%q) ok=false, want true", name)
			continue
		}
		if reasoningParserFuncPointer(p) != wantPtr {
			t.Errorf("LookupReasoningParser(%q) resolved to a different function than %q", name, ReasoningParserQwen3)
		}
		if sel := SelectReasoningParser(name); reasoningParserFuncPointer(sel) != wantPtr {
			t.Errorf("SelectReasoningParser(%q) resolved to a different function than %q", name, ReasoningParserQwen3)
		}
		for _, shape := range reasoningParserSpecShapes {
			gotR, gotC := p(shape.in)
			if gotR != shape.wantReasoning || gotC != shape.wantContent {
				t.Errorf("LookupReasoningParser(%q)(%q) = (%q,%q), want (%q,%q)",
					name, shape.in, gotR, gotC, shape.wantReasoning, shape.wantContent)
			}
		}
	}
}

// TestReasoningParserRegistryUnknownIsNotLookupFound pins the lookup half of the
// unset-vs-unknown distinction: an unknown name reports not-found, while blank reports
// found. This is the contract LookupReasoningParser exists to carry.
func TestReasoningParserRegistryUnknownIsNotLookupFound(t *testing.T) {
	unsetReasoningParserEnv(t)

	unknown := []string{
		"no-such-parser", "kimi_k3", "deepseek_r1",
		"qwen", "qwen2", "qwen3.5", "qwen33", "qwen-3", "qwen3x", "qwen3s", "qwen3_",
		"qwen3  extra", // interior whitespace is NOT trimmed away
		"qwen3\nx",
	}
	for _, name := range unknown {
		if _, ok := LookupReasoningParser(name); ok {
			t.Errorf("LookupReasoningParser(%q) ok=true, want false (unknown must not be found)", name)
		}
	}
	// The blank arm is the contrast: found, and it is the default.
	if _, ok := LookupReasoningParser("   "); !ok {
		t.Error("LookupReasoningParser(blank) ok=false, want true")
	}
	// Surrounding whitespace IS trimmed, so these are the registered name, not unknown.
	for _, name := range []string{"qwen3 ", "qwen3\t", "qwen3\n", " qwen3 "} {
		if _, ok := LookupReasoningParser(name); !ok {
			t.Errorf("LookupReasoningParser(%q) ok=false, want true (surrounding whitespace is trimmed)", name)
		}
	}
}

// TestReasoningParserRegistryNearMissIsRefusedByPlanner pins that a near-miss of a
// registered name is a REFUSAL, not a fuzzy match. A typo must not be silently served
// qwen3 behavior.
func TestReasoningParserRegistryNearMissIsRefusedByPlanner(t *testing.T) {
	nearMisses := []string{"qwen", "qwen2", "qwen3.5", "qwen33", "qwen-3", "qwen3x", "qwen3  extra", "qwen3_", "qwen3s"}
	for _, name := range nearMisses {
		t.Run(name, func(t *testing.T) {
			t.Setenv(reasoningParserEnvName, name)
			p := &InKernelPlanner{}
			_, err := p.Complete(context.Background(), []Message{{Role: RoleUser, Content: "hi"}}, nil)
			var unknownErr *UnknownReasoningParserError
			if !errors.As(err, &unknownErr) {
				t.Fatalf("Complete with selector %q: err=%v, want *UnknownReasoningParserError", name, err)
			}
			if unknownErr.Name != name {
				t.Errorf("refusal Name = %q, want the offending selector %q", unknownErr.Name, name)
			}
		})
	}
}

// TestReasoningParserRegistryUnknownRefusalIsTyped pins the refusal's TYPE and its
// Name/Valid payload. A bare non-nil error is not enough: the operator needs the offending
// selector and the supported set.
func TestReasoningParserRegistryUnknownRefusalIsTyped(t *testing.T) {
	const offending = "kimi_k3"
	t.Setenv(reasoningParserEnvName, offending)

	p := &InKernelPlanner{}
	_, err := p.Complete(context.Background(), []Message{{Role: RoleUser, Content: "hi"}}, nil)
	if err == nil {
		t.Fatal("Complete with an unknown selector returned nil error, want a refusal")
	}

	var unknownErr *UnknownReasoningParserError
	if !errors.As(err, &unknownErr) {
		t.Fatalf("err = %v (%T), want *UnknownReasoningParserError", err, err)
	}
	if unknownErr.Name != offending {
		t.Errorf("Name = %q, want %q", unknownErr.Name, offending)
	}
	if len(unknownErr.Valid) == 0 {
		t.Error("Valid is empty, want the supported selector list")
	}
	foundQwen3 := false
	for _, v := range unknownErr.Valid {
		if v == ReasoningParserQwen3 {
			foundQwen3 = true
		}
	}
	if !foundQwen3 {
		t.Errorf("Valid = %v, want it to contain %q", unknownErr.Valid, ReasoningParserQwen3)
	}
	// The message must name the offending selector and the operator surface, so an
	// operator reading a serve log can act on it.
	msg := unknownErr.Error()
	if !strings.Contains(msg, offending) {
		t.Errorf("Error() = %q, want it to name the offending selector %q", msg, offending)
	}
	if !strings.Contains(msg, reasoningParserEnvName) {
		t.Errorf("Error() = %q, want it to name the operator surface %s", msg, reasoningParserEnvName)
	}
}

// TestReasoningParserRegistryRefusalFiresOnBothEntryPoints pins that BOTH public entry
// points refuse an unknown selector, and that neither returns a Completion alongside the
// refusal.
func TestReasoningParserRegistryRefusalFiresOnBothEntryPoints(t *testing.T) {
	t.Setenv(reasoningParserEnvName, "not-a-dialect")

	t.Run("Complete", func(t *testing.T) {
		p := &InKernelPlanner{}
		comp, err := p.Complete(context.Background(), []Message{{Role: RoleUser, Content: "hi"}}, nil)
		var unknownErr *UnknownReasoningParserError
		if !errors.As(err, &unknownErr) {
			t.Fatalf("Complete err = %v (%T), want *UnknownReasoningParserError", err, err)
		}
		if comp != nil {
			t.Errorf("Complete returned a non-nil Completion alongside the refusal: %+v", comp)
		}
	})

	t.Run("CompleteStream", func(t *testing.T) {
		p := &InKernelPlanner{}
		var sinkCalls int
		comp, err := p.CompleteStream(context.Background(), func(string) error {
			sinkCalls++
			return nil
		}, []Message{{Role: RoleUser, Content: "hi"}}, nil)
		var unknownErr *UnknownReasoningParserError
		if !errors.As(err, &unknownErr) {
			t.Fatalf("CompleteStream err = %v (%T), want *UnknownReasoningParserError", err, err)
		}
		if comp != nil {
			t.Errorf("CompleteStream returned a non-nil Completion alongside the refusal: %+v", comp)
		}
		if sinkCalls != 0 {
			t.Errorf("CompleteStream wrote %d sink fragment(s) before refusing, want 0", sinkCalls)
		}
	})
}

// TestReasoningParserRegistryRefusalPrecedesModelWork pins the "before any model work"
// clause. The planner here carries a nil model and nil tokenizer: if the refusal did not
// fire first, the call would panic or fail with a model/tokenizer error. Observing the
// TYPED parser error (and no panic) is the witness that the gate is upstream.
func TestReasoningParserRegistryRefusalPrecedesModelWork(t *testing.T) {
	t.Setenv(reasoningParserEnvName, "definitely-not-registered")

	p := &InKernelPlanner{} // nil model, nil tokenizer, nil backend
	if p.m != nil || p.tok != nil {
		t.Fatal("test precondition: planner must carry no model/tokenizer")
	}

	comp, err := p.Complete(context.Background(), []Message{{Role: RoleUser, Content: "hi"}}, nil)
	var unknownErr *UnknownReasoningParserError
	if !errors.As(err, &unknownErr) {
		t.Fatalf("err = %v (%T), want the typed parser refusal before any model work", err, err)
	}
	if comp != nil {
		t.Errorf("comp = %+v, want nil", comp)
	}
}

// TestReasoningParserRegistryResolutionIsOncePerPlanner pins the once-per-planner clause:
// a planner that resolved an unknown selector keeps refusing even after the environment
// changes, and a FRESH planner built after the change resolves the new value. This is the
// specified contract, not a bug — the test exists so a future "re-read the env every call"
// change is caught as a behavior change.
func TestReasoningParserRegistryResolutionIsOncePerPlanner(t *testing.T) {
	t.Setenv(reasoningParserEnvName, "unknown-at-construction")

	stale := &InKernelPlanner{}
	if _, err := stale.Complete(context.Background(), []Message{{Role: RoleUser, Content: "hi"}}, nil); err == nil {
		t.Fatal("first Complete with an unknown selector returned nil error")
	}

	// Change the environment AFTER the stale planner has already resolved.
	t.Setenv(reasoningParserEnvName, ReasoningParserQwen3)

	var unknownErr *UnknownReasoningParserError
	_, err := stale.Complete(context.Background(), []Message{{Role: RoleUser, Content: "hi"}}, nil)
	if !errors.As(err, &unknownErr) {
		t.Fatalf("stale planner err = %v (%T), want it to keep refusing (resolution is once per planner)", err, err)
	}

	// A FRESH planner built after the change must resolve the new value and NOT refuse.
	// It needs a real model because it must get past the gate to a successful Complete.
	fresh := newReasoningParserTestPlanner(t)
	comp, err := fresh.Complete(context.Background(), []Message{{Role: RoleUser, Content: "hi"}}, nil, WithMaxTokens(1))
	if errors.As(err, &unknownErr) {
		t.Fatalf("fresh planner err = %v, want no parser refusal after the selector became valid", err)
	}
	if err != nil {
		t.Fatalf("fresh planner Complete: %v", err)
	}
	if comp == nil {
		t.Fatal("fresh planner returned a nil Completion")
	}
}

// TestReasoningParserRegistryValidSelectorsDoNotRefuse pins the negative arm of the gate:
// unset, blank and the registered name (in any spelling) must NOT produce the typed
// refusal. A real planner is used because the call must get PAST the gate; the assertion
// is specifically that no parser refusal is produced.
func TestReasoningParserRegistryValidSelectorsDoNotRefuse(t *testing.T) {
	for _, tc := range []struct {
		name  string
		value string
		unset bool
	}{
		{name: "unset", unset: true},
		{name: "empty", value: ""},
		{name: "spaces", value: "   "},
		{name: "tab_newline", value: "\t\n"},
		{name: "registered", value: ReasoningParserQwen3},
		{name: "registered_upper", value: "QWEN3"},
		{name: "registered_padded", value: "  qwen3  "},
	} {
		t.Run(tc.name, func(t *testing.T) {
			if tc.unset {
				unsetReasoningParserEnv(t)
			} else {
				t.Setenv(reasoningParserEnvName, tc.value)
			}
			p := newReasoningParserTestPlanner(t)
			_, err := p.Complete(context.Background(), []Message{{Role: RoleUser, Content: "hi"}}, nil, WithMaxTokens(1))
			var unknownErr *UnknownReasoningParserError
			if errors.As(err, &unknownErr) {
				t.Fatalf("selector %q refused as unknown: %v", tc.value, err)
			}
		})
	}
}

// TestReasoningParserRegistryValidListIsStableAndNonEmpty pins that the advertised valid
// set is non-empty, contains the registered constant, and is stable across calls (a
// caller may hold the slice).
func TestReasoningParserRegistryValidListIsStableAndNonEmpty(t *testing.T) {
	first := ValidReasoningParsers()
	if len(first) == 0 {
		t.Fatal("ValidReasoningParsers() is empty, want at least the registered dialect")
	}
	second := ValidReasoningParsers()
	if !reflect.DeepEqual(first, second) {
		t.Errorf("ValidReasoningParsers() is not stable: %v then %v", first, second)
	}
	for _, name := range first {
		if _, ok := LookupReasoningParser(name); !ok {
			t.Errorf("ValidReasoningParsers() advertises %q but LookupReasoningParser(%q) is not found", name, name)
		}
	}
}

// TestReasoningParserRegistryWiredIntoPlannerSplitPath is the anti-dead-code witness. The
// registry is only HONEST if the name an operator selects is the segmentation the in-kernel
// split path actually applies. A test that only compares outputs cannot see this, because
// the registered parser and the default are the same function value today.
//
// So this test makes the wiring OBSERVABLE: it installs a sentinel parser under a
// test-only name in the registry, points the operator env var at that name, and drives a
// real Complete over a synthetic model whose decode is forced (by logit bias) to emit the
// open tag twice then the close tag. The sentinel returns a segmentation no real parser
// would produce. If the split path consults the resolved selector, the Completion carries
// the sentinel text; if it calls splitReasoning directly (the dead-code failure), the
// Completion carries the real segmentation instead. The control arm runs the identical
// decode with the selector unset and asserts the real segmentation, so the two arms differ
// ONLY in the selector.
func TestReasoningParserRegistryWiredIntoPlannerSplitPath(t *testing.T) {
	const sentinelName = "test-sentinel-reasoning-parser"
	const sentinelReasoning = "SENTINEL-REASONING-SEGMENT"
	const sentinelContent = "SENTINEL-CONTENT-SEGMENT"

	// Install the sentinel under a name no production selector uses, and remove it after.
	// The registry is package state; the cleanup keeps this test from leaking into peers.
	if _, exists := reasoningParsers[sentinelName]; exists {
		t.Fatalf("registry already carries %q; refusing to clobber", sentinelName)
	}
	reasoningParsers[sentinelName] = func(string) (string, string) {
		return sentinelReasoning, sentinelContent
	}
	t.Cleanup(func() { delete(reasoningParsers, sentinelName) })

	// drive forces the decode to emit the open tag twice then the close tag, so the raw
	// decoded text is thinkOpen+thinkOpen+thinkClose — a shape the default parser segments
	// as reasoning=thinkOpen, content="".
	drive := func(t *testing.T) *Completion {
		t.Helper()
		tok := atomicThinkingTokenizer(t)
		cfg := tinyConcurrencyConfig()
		cfg.VocabSize = tok.Vocab()
		m := model.NewSynthetic(cfg)
		m.Quantize()
		p := NewInKernelPlanner(m, tok, "tiny-reasoning-parser-wired", false, nil, false)
		open, err := tok.Encode(thinkOpen)
		if err != nil {
			t.Fatalf("encode %q: %v", thinkOpen, err)
		}
		closeIDs, err := tok.Encode(thinkClose)
		if err != nil {
			t.Fatalf("encode %q: %v", thinkClose, err)
		}
		zero := 0.0
		comp, err := p.Complete(context.Background(), []Message{{Role: RoleUser, Content: "wire"}}, nil,
			WithMaxTokens(3),
			WithThinkingBudget(1),
			WithTemperature(&zero),
			WithLogitBias(map[int]float64{open[0]: 100, closeIDs[0]: -100}),
		)
		if err != nil {
			t.Fatalf("Complete: %v", err)
		}
		if comp == nil {
			t.Fatal("Complete returned a nil Completion")
		}
		return comp
	}

	t.Run("sentinel_selector_is_applied", func(t *testing.T) {
		t.Setenv(reasoningParserEnvName, sentinelName)
		comp := drive(t)
		if comp.Message.ReasoningContent != sentinelReasoning {
			t.Errorf("ReasoningContent = %q, want the sentinel %q — the split path did not apply the resolved selector",
				comp.Message.ReasoningContent, sentinelReasoning)
		}
		if comp.Message.Content != sentinelContent {
			t.Errorf("Content = %q, want the sentinel %q — the split path did not apply the resolved selector",
				comp.Message.Content, sentinelContent)
		}
	})

	t.Run("unset_selector_is_default", func(t *testing.T) {
		unsetReasoningParserEnv(t)
		comp := drive(t)
		// The default parser on thinkOpen+thinkOpen+thinkClose: the open tag precedes the
		// close tag, so everything between them is reasoning and nothing follows.
		if comp.Message.ReasoningContent != thinkOpen {
			t.Errorf("ReasoningContent = %q, want %q (the default segmentation)", comp.Message.ReasoningContent, thinkOpen)
		}
		if comp.Message.Content != "" {
			t.Errorf("Content = %q, want empty (the default segmentation)", comp.Message.Content)
		}
		if comp.Message.ReasoningContent == sentinelReasoning || comp.Message.Content == sentinelContent {
			t.Error("the unset arm produced sentinel output; the sentinel leaked across arms")
		}
	})
}
