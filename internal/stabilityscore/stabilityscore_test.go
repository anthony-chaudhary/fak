package stabilityscore

import (
	"context"
	"path/filepath"
	"testing"
)

func TestStabilityScoreLiveRepoZeroDebt(t *testing.T) {
	root := filepath.Join("..", "..")
	rep, err := Score(context.Background(), root)
	if err != nil {
		t.Fatalf("Score: %v", err)
	}
	if rep.Schema != Schema {
		t.Fatalf("Schema = %q, want %q", rep.Schema, Schema)
	}
	if rep.Corpus.StabilityDebt != 0 {
		for _, k := range rep.KPIs {
			if len(k.Defects) > 0 {
				t.Errorf("KPI %s defects: %v", k.KPI, k.Defects)
			}
		}
		t.Fatalf("StabilityDebt = %d, want 0 (reason: %s)", rep.Corpus.StabilityDebt, rep.Reason)
	}
	if !rep.OK || rep.Corpus.Grade != "A" {
		t.Fatalf("expected OK grade A, got ok=%v grade=%s score=%.1f", rep.OK, rep.Corpus.Grade, rep.Corpus.Score)
	}
}

func TestStabilityScoreSentinelAndInvariantDefects(t *testing.T) {
	gates := kpiRegressionGatesWired([]string{"race detector"})
	if len(gates.Defects) != 1 || gates.Score >= 100 {
		t.Fatalf("expected 1 regression gate defect, got %+v", gates)
	}
	baselines := kpiRatchetBaselinesCommitted([]string{"tools/scorecard_baseline.json"})
	if len(baselines.Defects) != 1 || baselines.Score >= 100 {
		t.Fatalf("expected 1 baseline defect, got %+v", baselines)
	}
	inv := kpiInvariantTestsPresent([]string{"TestABIGoldenFreeze"})
	if len(inv.Defects) != 1 || inv.Score >= 100 {
		t.Fatalf("expected 1 invariant defect, got %+v", inv)
	}
	det := kpiDeterminismWitness(0)
	if len(det.Defects) != 1 || det.Score != 0 {
		t.Fatalf("expected 1 determinism defect with score 0, got %+v", det)
	}
}
