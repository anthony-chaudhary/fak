package readmenext

import (
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestSyncHeadlinesMaterialAndDryRun(t *testing.T) {
	tmp := t.TempDir()
	if err := os.MkdirAll(filepath.Join(tmp, "tools"), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.MkdirAll(filepath.Join(tmp, "docs", "benchmarks", "published"), 0o755); err != nil {
		t.Fatal(err)
	}

	sweep := HeroSweepFile{
		Meta:   HeroSweepMeta{Title: "fak sweep", AsOf: "2026-11-26"},
		Kicker: "BENCHMARK SWEEP · 2026-11-26",
		Panels: []HeroSweepPanel{
			{
				Name:       "Greedy spec decode (C1)",
				HeadlineID: "spec.d4.coding_http.tok_s",
				Pillar:     "SERVING",
				Commit:     "oldcommit",
				YMax:       145,
				Bars: []HeroSweepBar{
					{Who: "fak", Badge: "f", V: 120.0, Label: "120.0 tok/s", Subject: true},
					{Who: "fork", Badge: "F", V: 115.0, Label: "115.0"},
				},
			},
			{
				Name:       "Unchanged panel",
				HeadlineID: "other.row",
				Pillar:     "INFERENCE",
				Commit:     "keepcommit",
				YMax:       100,
				Bars: []HeroSweepBar{
					{Who: "fak", Badge: "f", V: 50.0, Label: "50.0 tok/s", Subject: true},
				},
			},
		},
	}
	b, _ := json.MarshalIndent(sweep, "", "  ")
	if err := os.WriteFile(filepath.Join(tmp, DefaultHeroSweepDataPath), b, 0o644); err != nil {
		t.Fatal(err)
	}

	comp := 116.2
	headlines := HeadlinesFile{
		Schema: "fak.benchpub.headlines.v1",
		Rows: []HeadlineRow{
			{
				ID:              "spec.d4.coding_http.tok_s",
				Kind:            "win",
				Unit:            "tok/s",
				HigherIsBetter:  true,
				Value:           140.4,
				DisplayDecimals: 1,
				ComparatorValue: &comp,
				FakCommit:       "newcommit1",
			},
			{
				ID:             "other.row",
				Kind:           "win",
				Unit:           "tok/s",
				HigherIsBetter: true,
				Value:          51.0, // +2% < 5% materiality floor
				FakCommit:      "ignored",
			},
		},
	}
	hb, _ := json.MarshalIndent(headlines, "", "  ")
	if err := os.WriteFile(filepath.Join(tmp, DefaultHeadlinesPath), hb, 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(tmp, DefaultReadmePath), []byte("<!-- readme-verified: 2026-11-26 vs VERSION 0.60.0 -->\n"), 0o644); err != nil {
		t.Fatal(err)
	}

	// Dry-run reports 1 updated, 1 skipped, and writes nothing.
	dry, err := SyncHeadlines(tmp, SyncHeadlinesOptions{Date: "2026-11-28", Apply: false})
	if err != nil {
		t.Fatalf("dry SyncHeadlines: %v", err)
	}
	if dry.BoundPanels != 2 || len(dry.UpdatedPanels) != 1 || len(dry.SkippedPanels) != 1 {
		t.Fatalf("unexpected dry outcome: %+v", dry)
	}
	if len(dry.UpdatedFiles) != 0 {
		t.Fatalf("dry run should not write files: %+v", dry.UpdatedFiles)
	}

	// Apply writes hero_sweep.data.json and README.md stamp.
	res, err := SyncHeadlines(tmp, SyncHeadlinesOptions{Date: "2026-11-28", Apply: true})
	if err != nil {
		t.Fatalf("apply SyncHeadlines: %v", err)
	}
	if len(res.UpdatedPanels) != 1 || res.UpdatedPanels[0].NewValue != 140.4 {
		t.Fatalf("unexpected apply outcome: %+v", res)
	}
	gotHeroBytes, _ := os.ReadFile(filepath.Join(tmp, DefaultHeroSweepDataPath))
	var gotHero HeroSweepFile
	if err := json.Unmarshal(gotHeroBytes, &gotHero); err != nil {
		t.Fatal(err)
	}
	if gotHero.Meta.AsOf != "2026-11-28" || !strings.HasSuffix(gotHero.Kicker, "2026-11-28") {
		t.Fatalf("hero date not updated: meta=%q kicker=%q", gotHero.Meta.AsOf, gotHero.Kicker)
	}
	if gotHero.Panels[0].Commit != "newcommit1" || gotHero.Panels[0].Bars[0].Label != "140.4 tok/s" {
		t.Fatalf("panel 0 not updated: %+v", gotHero.Panels[0])
	}
	if gotHero.Panels[0].Bars[1].V != 116.2 || gotHero.Panels[0].Bars[1].Label != "116.2" {
		t.Fatalf("comparator bar not updated: %+v", gotHero.Panels[0].Bars[1])
	}
	if gotHero.Panels[1].Commit != "keepcommit" {
		t.Fatalf("non-material panel should stay untouched: %+v", gotHero.Panels[1])
	}
	readmeBytes, _ := os.ReadFile(filepath.Join(tmp, DefaultReadmePath))
	if !strings.Contains(string(readmeBytes), "readme-verified: 2026-11-28") {
		t.Fatalf("README stamp not updated: %q", string(readmeBytes))
	}
}
