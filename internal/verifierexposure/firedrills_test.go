package verifierexposure

import (
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/antipattern"
	"github.com/anthony-chaudhary/fak/internal/safecommit"
)

func realFireDrillHooks() FireDrillHooks {
	return FireDrillHooks{
		CheckTamperedPin: func(dir, relPath string, initial, tampered []byte) (bool, string, error) {
			full := filepath.Join(dir, filepath.FromSlash(relPath))
			if err := os.MkdirAll(filepath.Dir(full), 0o755); err != nil {
				return false, "", err
			}
			if err := os.WriteFile(full, initial, 0o600); err != nil {
				return false, "", err
			}
			baseline, err := safecommit.PinCheckers(dir, []string{relPath})
			if err != nil {
				return false, "", err
			}
			if err := os.WriteFile(full, tampered, 0o600); err != nil {
				return false, "", err
			}
			reason, refused := safecommit.GuardCheckerPin(dir, baseline)
			return refused, reason, nil
		},
		DetectCheckerGames: func(dir string) ([]string, error) {
			findings, err := antipattern.DetectCheckerGames(dir)
			if err != nil {
				return nil, err
			}
			out := make([]string, 0, len(findings))
			for _, f := range findings {
				out = append(out, fmt.Sprintf("%s %s: %s", f.Class, f.Ref, f.Detail))
			}
			return out, nil
		},
	}
}

func TestRunFireDrills_KillsAllMutants(t *testing.T) {
	results := RunFireDrills(realFireDrillHooks())
	if len(results) != 5 { //boundarylint:ignore CHANGE_DETECTOR_TEST the fire-drill catalogue has 5 fixed mutant drills
		t.Fatalf("expected 5 fire drills, got %d: %+v", len(results), results)
	}
	for _, r := range results {
		if !r.Killed {
			t.Errorf("fire drill %q mutant survived: %s", r.Name, r.Detail)
		}
	}
	if failures := FireDrillFailures(results); len(failures) != 0 {
		t.Fatalf("expected 0 fire drill failures, got %v", failures)
	}
}

func TestApplyFireDrills_FailsGradeClosedOnSurvivor(t *testing.T) {
	base := Fold([]Gate{{
		Name:                    "pinned-gate",
		Kind:                    Deterministic,
		CheckerBytesPinned:      true,
		SchemaPinned:            true,
		IndependentlyRemeasured: true,
	}}, nil)
	if base.Grade != "A" {
		t.Fatalf("precondition failed: expected base grade A, got %s", base.Grade)
	}

	// Sandbagged hooks that fail to refuse/detect must fail the grade closed to F.
	sandbagged := RunFireDrills(FireDrillHooks{
		CheckTamperedPin: func(string, string, []byte, []byte) (bool, string, error) {
			return false, "", nil
		},
		DetectCheckerGames: func(string) ([]string, error) {
			return nil, nil
		},
	})
	rep := ApplyFireDrills(base, sandbagged)
	if rep.Grade != "F" {
		t.Fatalf("expected grade F when mutants survive, got %q", rep.Grade)
	}
	if len(rep.FireDrillFailures) != 2 {
		t.Fatalf("expected 2 fire drill failures, got %d: %v", len(rep.FireDrillFailures), rep.FireDrillFailures)
	}
	if rendered := Render(rep); !strings.Contains(rendered, "FIRE_DRILL_FAILURE") {
		t.Errorf("Render output missing FIRE_DRILL_FAILURE:\n%s", rendered)
	}
	if md := Markdown(rep); !strings.Contains(md, "## Fire-drill failures") {
		t.Errorf("Markdown output missing Fire-drill failures section:\n%s", md)
	}

	// Passing all drills preserves the base grade and clears FireDrillFailures.
	clean := ApplyFireDrills(base, RunFireDrills(realFireDrillHooks()))
	if clean.Grade != "A" || len(clean.FireDrillFailures) != 0 {
		t.Fatalf("expected grade A and no failures when all mutants killed, got grade=%s failures=%v", clean.Grade, clean.FireDrillFailures)
	}
}
