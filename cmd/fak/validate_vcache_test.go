package main

import (
	"path/filepath"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/vcacheobserve"
	"github.com/anthony-chaudhary/fak/internal/vcachescore"
	"github.com/anthony-chaudhary/fak/internal/vcachesnapshot"
)

func TestBuildValidateVCacheScorecardDeterministicAndSnapshotAware(t *testing.T) {
	cardOff := buildValidateVCacheScorecardFromPath("", false)
	if cardOff.Schema == "" || cardOff.Score <= 0 || cardOff.SnapshotLoaded {
		t.Fatalf("unexpected forecast card: %+v", cardOff)
	}
	if cardOff.ActiveSource != vcachescore.ActiveSourceForecast {
		t.Fatalf("ActiveSource = %q, want %q", cardOff.ActiveSource, vcachescore.ActiveSourceForecast)
	}
	if cardOff.ParityRegressed {
		t.Fatalf("default forecast card must not report parity regression: %+v", cardOff)
	}

	cardOff2 := buildValidateVCacheScorecardFromPath("", false)
	if cardOff.Score != cardOff2.Score || cardOff.ActiveMultiplier != cardOff2.ActiveMultiplier {
		t.Fatalf("non-deterministic scorecard: %+v vs %+v", cardOff, cardOff2)
	}

	snapPath := filepath.Join(t.TempDir(), "vcache-turns.jsonl")
	turns := []vcacheobserve.Turn{
		{Family: "anthropic", UnixMillis: 1000, InputTokens: 1000, CacheRead: 800, CacheCreation: 200},
		{Family: "anthropic", UnixMillis: 2000, InputTokens: 1000, CacheRead: 900, CacheCreation: 100},
	}
	if err := vcachesnapshot.Write(snapPath, turns); err != nil {
		t.Fatalf("vcachesnapshot.Write: %v", err)
	}
	cardSnap := buildValidateVCacheScorecardFromPath(snapPath, true)
	if !cardSnap.SnapshotLoaded || cardSnap.TurnsObserved != 2 {
		t.Fatalf("expected snapshot loaded with 2 turns, got %+v", cardSnap)
	}
	if cardSnap.AnchorSource != vcachescore.AnchorSourceMeasured {
		t.Fatalf("AnchorSource = %q, want %q", cardSnap.AnchorSource, vcachescore.AnchorSourceMeasured)
	}
}
