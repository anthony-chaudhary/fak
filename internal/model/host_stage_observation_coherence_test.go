package model

import "testing"

func TestSessionHostStageObservationCoherence(t *testing.T) {
	s := &Session{}
	var observed []string
	s.hostStageObserver = func(stage string) { observed = append(observed, stage) }

	s.noteV41DenseHostSuccess()
	if got := s.HostStages(); len(got) != 1 || got[0] != v41DenseHostStage {
		t.Fatalf("HostStages()=%v, want [%s]", got, v41DenseHostStage)
	}

	s.observeHostArm("embedding-panel")
	if len(observed) != 1 || observed[0] != "embedding-panel" {
		t.Fatalf("observer stages=%v, want [embedding-panel]", observed)
	}
	if got := s.HostStages(); len(got) != 1 || got[0] != v41DenseHostStage {
		t.Fatalf("observer callback leaked into HostStages(): %v", got)
	}

	s.noteV41DenseHostSuccess()
	if got := s.HostStages(); len(got) != 1 {
		t.Fatalf("HostStages() after repeat note=%v, want single entry", got)
	}
}
