package spec

import "testing"

func TestDepthSchedulerMonotonicMidMarket(t *testing.T) {
	sched := NewDepthScheduler(DefaultDepthScheduleConfig())
	table := sched.ScheduleTable(1, 32)
	if len(table) != 32 {
		t.Fatalf("ScheduleTable(1,32) len = %d, want 32", len(table))
	}

	if table[0].Depth != 8 {
		t.Fatalf("C=1 depth = %d, want 8", table[0].Depth)
	}
	if table[31].Depth != 1 {
		t.Fatalf("C=32 depth = %d, want 1", table[31].Depth)
	}

	for i := 1; i < len(table); i++ {
		if table[i].Depth > table[i-1].Depth {
			t.Fatalf("non-monotonic taper at C=%d: K(%d)=%d > K(%d)=%d",
				table[i].BatchSize, table[i].BatchSize, table[i].Depth, table[i-1].BatchSize, table[i-1].Depth)
		}
	}

	// Above mid-market cap C=32 should disable speculation by default.
	over := sched.Schedule(BatchLoadState{BatchSize: 33})
	if over.Depth != 0 {
		t.Fatalf("C=33 depth = %d, want 0", over.Depth)
	}
}

func TestDepthSchedulerLoadAndAcceptanceAware(t *testing.T) {
	sched := NewDepthScheduler(DefaultDepthScheduleConfig())

	// High compute load should throttle K below baseline for C=4.
	base := sched.Schedule(BatchLoadState{BatchSize: 4, ComputeLoad: 0.2})
	highLoad := sched.Schedule(BatchLoadState{BatchSize: 4, ComputeLoad: 0.95})
	if highLoad.Depth >= base.Depth {
		t.Fatalf("expected high compute load to reduce K: base=%d highLoad=%d", base.Depth, highLoad.Depth)
	}
	if highLoad.Depth < 1 {
		t.Fatalf("highLoad depth = %d, want >= MinDepth (1)", highLoad.Depth)
	}

	// Acceptance below floor disables speculation.
	lowAcc := sched.Schedule(BatchLoadState{
		BatchSize:      2,
		HasAcceptance:  true,
		AcceptanceRate: 0.15,
	})
	if lowAcc.Depth != 0 {
		t.Fatalf("low acceptance depth = %d, want 0", lowAcc.Depth)
	}

	// Moderate acceptance (between 0.25 and 0.5) halves depth without disabling.
	modAcc := sched.Schedule(BatchLoadState{
		BatchSize:      1,
		HasAcceptance:  true,
		AcceptanceRate: 0.40,
	})
	if modAcc.Depth <= 0 || modAcc.Depth >= base.BaseDepth+4 {
		t.Fatalf("moderate acceptance depth = %d, expected tapered > 0 and < 8", modAcc.Depth)
	}
}
