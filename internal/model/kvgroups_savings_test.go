package model

import (
	"strings"
	"testing"
)

func TestKVGroupSavingsBeatsUniformPastWindow(t *testing.T) {
	cfg := hybridKVGroupCfg()
	const ctx = 1024
	s := cfg.KVGroupSavingsAt(ctx)

	if want := cfg.KVGroupBudgetAt(ctx).TotalFloats(); s.GroupedFloats != want {
		t.Fatalf("GroupedFloats = %d, want budget total %d", s.GroupedFloats, want)
	}
	if want := cfg.UniformKVFloats(ctx); s.UniformFloats != want {
		t.Fatalf("UniformFloats = %d, want %d", s.UniformFloats, want)
	}
	if s.SavedFloats != s.UniformFloats-s.GroupedFloats {
		t.Fatalf("SavedFloats = %d, want %d", s.SavedFloats, s.UniformFloats-s.GroupedFloats)
	}
	if s.SavedFloats <= 0 {
		t.Fatalf("expected a positive saving past the window, got %d", s.SavedFloats)
	}
	if s.SavedBytes() != s.SavedFloats*4 {
		t.Fatalf("SavedBytes = %d, want %d", s.SavedBytes(), s.SavedFloats*4)
	}
	if want := float64(s.SavedFloats) / float64(s.UniformFloats); s.SavedFraction != want {
		t.Fatalf("SavedFraction = %v, want %v", s.SavedFraction, want)
	}
	if r := s.Readout(); !strings.Contains(r, "ctx=1024") || !strings.Contains(r, "recurrent") {
		t.Fatalf("Readout missing expected fields: %q", r)
	}
}

func TestKVGroupSavingsSignedBelowBreakEven(t *testing.T) {
	cfg := hybridKVGroupCfg()
	s := cfg.KVGroupSavingsAt(1)
	if s.SavedFloats != s.UniformFloats-s.GroupedFloats {
		t.Fatalf("SavedFloats = %d, want %d", s.SavedFloats, s.UniformFloats-s.GroupedFloats)
	}
	if s.SavedFloats >= 0 {
		t.Fatalf("expected a negative saving at ctx=1 (recurrent state exceeds uniform share), got %d", s.SavedFloats)
	}
	if s.SavedFraction >= 0 {
		t.Fatalf("expected a negative saved fraction at ctx=1, got %v", s.SavedFraction)
	}
}

func TestKVGroupSavingsUniformOnPlainModel(t *testing.T) {
	plain := Config{NumLayers: 4, NumHeads: 4, NumKVHeads: 2, HeadDim: 8}
	s := plain.KVGroupSavingsAt(256)
	if s.SavedFloats != 0 {
		t.Fatalf("plain-model saving = %d, want 0", s.SavedFloats)
	}
	if s.SavedFraction != 0 {
		t.Fatalf("plain-model fraction = %v, want 0", s.SavedFraction)
	}
}
