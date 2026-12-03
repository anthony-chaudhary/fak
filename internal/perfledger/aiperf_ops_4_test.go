package perfledger

import "testing"

func TestAIPerfOps4FourWayTerminalPhaseRollup(t *testing.T) {
	cases := []struct {
		name     string
		outcomes []SweepRunOutcome
		policy   SweepRollupPolicy
		want     SweepTerminalPhase
		abort    bool
		failed   int
		cancel   int
	}{
		{
			name:     "all succeeded",
			outcomes: []SweepRunOutcome{SweepRunSucceeded, SweepRunSucceeded},
			policy:   SweepRollupPolicy{MaxFailures: 1, AbortOnBudgetExceeded: true},
			want:     SweepPhaseSucceeded,
		},
		{
			name:     "all cancelled",
			outcomes: []SweepRunOutcome{SweepRunCancelled, SweepRunCancelled},
			policy:   SweepRollupPolicy{MaxFailures: 0, AbortOnBudgetExceeded: true},
			want:     SweepPhaseCancelled,
			cancel:   2,
		},
		{
			name:     "cancelled excluded from failed budget",
			outcomes: []SweepRunOutcome{SweepRunSucceeded, SweepRunCancelled, SweepRunFailed},
			policy:   SweepRollupPolicy{MaxFailures: 1, AbortOnBudgetExceeded: true},
			want:     SweepPhasePartiallyFailed,
			failed:   1,
			cancel:   1,
		},
		{
			name:     "budget exceeded triggers abort and Failed",
			outcomes: []SweepRunOutcome{SweepRunSucceeded, SweepRunFailed, SweepRunFailed},
			policy:   SweepRollupPolicy{MaxFailures: 1, AbortOnBudgetExceeded: true},
			want:     SweepPhaseFailed,
			abort:    true,
			failed:   2,
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			res := RollupSweepTerminalPhase(tc.outcomes, tc.policy)
			if res.Phase != tc.want {
				t.Fatalf("got phase %s, want %s", res.Phase, tc.want)
			}
			if res.ShouldAbort != tc.abort {
				t.Fatalf("got ShouldAbort=%v, want %v", res.ShouldAbort, tc.abort)
			}
			if res.Failed != tc.failed {
				t.Fatalf("got Failed=%d, want %d", res.Failed, tc.failed)
			}
			if res.Cancelled != tc.cancel {
				t.Fatalf("got Cancelled=%d, want %d", res.Cancelled, tc.cancel)
			}
		})
	}
}

func TestAIPerfOps4IncrementalTracker(t *testing.T) {
	tr := NewSweepRollupTracker(SweepRollupPolicy{MaxFailures: 1, AbortOnBudgetExceeded: true})
	if r := tr.Record(SweepRunCancelled); r.ShouldAbort || r.Phase != SweepPhaseCancelled {
		t.Fatalf("unexpected after cancel: %+v", r)
	}
	if r := tr.Record(SweepRunFailed); r.ShouldAbort || r.Failed != 1 {
		t.Fatalf("unexpected after 1st fail: %+v", r)
	}
	if r := tr.Record(SweepRunFailed); !r.ShouldAbort || r.Phase != SweepPhaseFailed {
		t.Fatalf("expected abort after 2nd fail: %+v", r)
	}
}
