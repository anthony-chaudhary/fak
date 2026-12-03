package main

import (
	"fmt"
	"io"

	"github.com/anthony-chaudhary/fak/internal/vcacheobserve"
	"github.com/anthony-chaudhary/fak/internal/vcachescore"
	"github.com/anthony-chaudhary/fak/internal/vcachesnapshot"
)

type validateVCacheScorecardSummary struct {
	Schema           string   `json:"schema"`
	Status           string   `json:"status"`
	Grade            string   `json:"grade"`
	Score            int      `json:"score"`
	ActiveSource     string   `json:"active_source"`
	AnchorSource     string   `json:"anchor_source"`
	TurnsObserved    int      `json:"turns_observed"`
	ActiveMultiplier float64  `json:"active_multiplier"`
	TwoXBetter       bool     `json:"two_x_better"`
	ColdPathCorrect  bool     `json:"cold_path_correct"`
	SnapshotPath     string   `json:"snapshot_path,omitempty"`
	SnapshotLoaded   bool     `json:"snapshot_loaded"`
	ParityRegressed  bool     `json:"parity_regressed"`
	Risks            []string `json:"risks,omitempty"`
}

func buildValidateVCacheScorecardFromPath(snapshotPath string, snapshotEnabled bool) *validateVCacheScorecardSummary {
	in := vcachescore.DefaultInput()
	loaded := false
	if snapshotEnabled && snapshotPath != "" {
		if turns, ok, err := vcachesnapshot.Read(snapshotPath); err == nil && ok && len(turns) > 0 {
			in.TelemetryRows = vcacheobserve.Rows(turns)
			in.Ranked = vcacheobserve.RankedWorkload(turns)
			in.AnchorSource = vcachescore.AnchorSourceMeasured
			in.TurnsObserved = len(turns)
			loaded = true
		}
	}
	rep := vcachescore.Score(in)
	regressed := !rep.ColdPathCorrect || rep.Score < 60
	return &validateVCacheScorecardSummary{
		Schema:           rep.Schema,
		Status:           rep.Status,
		Grade:            rep.Grade,
		Score:            rep.Score,
		ActiveSource:     rep.ActiveSource,
		AnchorSource:     rep.AnchorSource,
		TurnsObserved:    rep.TurnsObserved,
		ActiveMultiplier: rep.ActiveMultiplier,
		TwoXBetter:       rep.TwoXBetter,
		ColdPathCorrect:  rep.ColdPathCorrect,
		SnapshotPath:     snapshotPath,
		SnapshotLoaded:   loaded,
		ParityRegressed:  regressed,
		Risks:            rep.Risks,
	}
}

func publishValidateVCacheScorecard(stderr io.Writer, argv []string) {
	if stderr == nil {
		return
	}
	for _, a := range argv {
		if a == "--json" || a == "-json" {
			return
		}
	}
	path, enabled := vcachesnapshot.ConfiguredPath()
	card := buildValidateVCacheScorecardFromPath(path, enabled)
	fmt.Fprintf(stderr, "fak validate vcache: score=%d grade=%s mult=%.2fx source=%s turns=%d regressed=%v\n",
		card.Score, card.Grade, card.ActiveMultiplier, card.ActiveSource, card.TurnsObserved, card.ParityRegressed)
}
