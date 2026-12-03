package trajctl

import "testing"

func TestHighWaterMarkMonotonicAndCollapse(t *testing.T) {
	s := Fold([]Row{
		ObjectiveRecord(Objective{ID: "obj-ok", Status: StatusActive, Statement: "ok"}),
		ScoreRecord(ScoreRow{
			ObjectiveID: "obj-ok", Value: 0.5, Method: CommitScorerMethod, Witness: W3,
			Evidence: []EvidenceRef{{Kind: "commit", Ref: "aaa111"}}, UnixMillis: 100,
		}),
		ScoreRecord(ScoreRow{
			ObjectiveID: "obj-ok", Value: 1.0, Method: CommitScorerMethod, Witness: W3,
			Evidence: []EvidenceRef{{Kind: "commit", Ref: "bbb222"}}, UnixMillis: 200,
		}),
		ObjectiveRecord(Objective{ID: "obj-collapse", Status: StatusActive, Statement: "collapse"}),
		ScoreRecord(ScoreRow{
			ObjectiveID: "obj-collapse", Value: 0.96, Method: CommitScorerMethod, Witness: W3,
			Evidence: []EvidenceRef{{Kind: "commit", Ref: "peak96sha"}}, UnixMillis: 100,
		}),
		ScoreRecord(ScoreRow{
			ObjectiveID: "obj-collapse", Value: 0.34, Method: CommitScorerMethod, Witness: W3,
			Evidence: []EvidenceRef{{Kind: "commit", Ref: "bad34sha"}}, UnixMillis: 200,
		}),
	})

	okHWM, ok := s.HighWaterMark("obj-ok")
	if !ok {
		t.Fatal("expected obj-ok to be found")
	}
	if okHWM.Regressed || okHWM.RollbackRecommended || okHWM.TransientDips != 0 || okHWM.PeakCommitSHA != "bbb222" {
		t.Fatalf("unexpected okHWM: %+v", okHWM)
	}

	badHWM, ok := s.HighWaterMark("obj-collapse")
	if !ok {
		t.Fatal("expected obj-collapse to be found")
	}
	if !badHWM.Regressed || !badHWM.RollbackRecommended || badHWM.PeakCommitSHA != "peak96sha" {
		t.Fatalf("expected regressed rollback recommendation on peak96sha, got %+v", badHWM)
	}
	if badHWM.Regression < 0.61 || badHWM.Regression > 0.63 {
		t.Fatalf("expected regression ~0.62, got %v", badHWM.Regression)
	}

	rep := s.HighWaterMarks()
	if rep.Schema != WatermarkSchema || len(rep.Objectives) != 2 || rep.Objectives[0].ObjectiveID != "obj-collapse" {
		t.Fatalf("expected worst-first report with obj-collapse first, got %+v", rep)
	}
}

func TestHighWaterMarkTransientDipForgivenAndBenchFallback(t *testing.T) {
	s := Fold([]Row{
		ObjectiveRecord(Objective{ID: "obj-dip", Status: StatusPaused, Statement: "dip"}),
		ScoreRecord(ScoreRow{
			ObjectiveID: "obj-dip", Value: 0.50, Method: BenchScorerMethod, Witness: W3, UnixMillis: 100,
		}),
		ScoreRecord(ScoreRow{
			ObjectiveID: "obj-dip", Value: 0.25, Method: BenchScorerMethod, Witness: W3, UnixMillis: 200,
		}),
		ScoreRecord(ScoreRow{
			ObjectiveID: "obj-dip", Value: 0.75, Method: BenchScorerMethod, Witness: W3, UnixMillis: 300,
		}),
	})

	hwm, ok := s.HighWaterMark("obj-dip")
	if !ok {
		t.Fatal("expected obj-dip to be found")
	}
	if hwm.Method != BenchScorerMethod || hwm.TransientDips != 1 || hwm.Regressed || hwm.RollbackRecommended {
		t.Fatalf("expected forgiven transient dip on bench scorer, got %+v", hwm)
	}
	if _, ok := s.HighWaterMark("missing"); ok {
		t.Fatal("expected missing objective to return false")
	}
}
