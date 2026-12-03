package model

import (
	"errors"
	"slices"
	"testing"
)

type stubGrammarSource struct {
	forced  map[int][]uint32
	allowed map[int][]uint32
}

func (s *stubGrammarSource) ForcedPrefix(history []uint32) ([]uint32, bool) {
	toks, ok := s.forced[len(history)]
	return toks, ok
}

func (s *stubGrammarSource) AllowedTokens(history []uint32) ([]uint32, error) {
	return s.allowed[len(history)], nil
}

func TestGrammarDraftForcedTextToolCallDrafterForcedAndSampled(t *testing.T) {
	src := &stubGrammarSource{
		forced: map[int][]uint32{
			0: {10, 11, 12},
			4: {20, 21},
		},
		allowed: map[int][]uint32{
			3: {30, 31},
			6: {40},
		},
	}

	// Forced-only mode stops at the branch point after emitting {10, 11, 12}.
	forcedOnly, err := NewGrammarForcedTextToolCallDrafter(GrammarDraftConfig{
		Enabled:        true,
		Sampled:        false,
		MaxDraftTokens: 8,
	}, src, nil)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	prop1, err := forcedOnly.Draft(nil)
	if err != nil {
		t.Fatalf("Draft failed: %v", err)
	}
	if !slices.Equal(prop1.Tokens, []uint32{10, 11, 12}) || prop1.ForcedCount != 3 || prop1.SampledCount != 0 {
		t.Fatalf("unexpected forced-only proposal: %+v", prop1)
	}

	// Sampled mode crosses the branch at len=3 (picks 31), continues forced {20, 21}, then single-allowed {40}.
	sampled, err := NewGrammarForcedTextToolCallDrafter(GrammarDraftConfig{
		Enabled:        true,
		Sampled:        true,
		MaxDraftTokens: 8,
	}, src, func(allowed []uint32) (uint32, bool) {
		return allowed[1], true
	})
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	prop2, err := sampled.Draft(nil)
	if err != nil {
		t.Fatalf("Draft failed: %v", err)
	}
	want := []uint32{10, 11, 12, 31, 20, 21, 40}
	if !slices.Equal(prop2.Tokens, want) {
		t.Fatalf("got %v, want %v", prop2.Tokens, want)
	}
	if prop2.ForcedCount != 6 || prop2.SampledCount != 1 {
		t.Fatalf("unexpected counts: %+v", prop2)
	}

	sampled.RecordAccepted(5)
	tm := sampled.Timings()
	if tm.Rounds != 1 || tm.DraftedTokens != 7 || tm.ForcedTokens != 6 || tm.SampledTokens != 1 || tm.AcceptedTokens != 5 {
		t.Fatalf("unexpected timings: %+v", tm)
	}
}

func TestGrammarDraftForcedTextToolCallDrafterDisabledAndNilSource(t *testing.T) {
	if _, err := NewGrammarForcedTextToolCallDrafter(GrammarDraftConfig{Enabled: true}, nil, nil); !errors.Is(err, ErrGrammarDraftConfig) {
		t.Fatalf("expected ErrGrammarDraftConfig, got %v", err)
	}

	d, err := NewGrammarForcedTextToolCallDrafter(GrammarDraftConfig{Enabled: false}, &stubGrammarSource{}, nil)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	prop, err := d.Draft([]uint32{1, 2})
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if len(prop.Tokens) != 0 {
		t.Fatalf("expected empty proposal when disabled, got %v", prop.Tokens)
	}
}
