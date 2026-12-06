package sessiondiag

import (
	"testing"
	"time"
)

func TestAttributeStallReplayFixtures(t *testing.T) {
	base := time.Date(2026, 12, 6, 12, 0, 0, 0, time.UTC)
	exitOne := 1

	cases := []struct {
		name           string
		now            time.Time
		events         []StallEvent
		wantVerdict    StallVerdict
		wantKeepalives int
		checkClocks    func(t *testing.T, c StallClocks)
	}{
		{
			name: "provider_no_first_byte_despite_keepalives",
			now:  base.Add(45 * time.Second),
			events: []StallEvent{
				{Seq: 2, At: base.Add(2 * time.Second), Kind: EventProviderRequestOpen, Source: "openai"},
				{Seq: 1, At: base, Kind: EventFakAdmission, Source: "guard"},
				{Seq: 3, At: base.Add(20 * time.Second), Kind: EventProviderKeepalive},
				{Seq: 4, At: base.Add(40 * time.Second), Kind: EventProviderKeepalive},
			},
			wantVerdict:    VerdictProviderNoFirstByte,
			wantKeepalives: 2,
			checkClocks: func(t *testing.T, c StallClocks) {
				if c.TransportActivityAt == nil || !c.TransportActivityAt.Equal(base.Add(40*time.Second)) {
					t.Fatalf("transport clock = %v, want +40s", c.TransportActivityAt)
				}
				if c.TranscriptAdvancementAt != nil {
					t.Fatalf("keepalive must not advance transcript clock, got %v", c.TranscriptAdvancementAt)
				}
			},
		},
		{
			name: "provider_content_stalled_after_first_byte_with_keepalive",
			now:  base.Add(90 * time.Second),
			events: []StallEvent{
				{Seq: 1, At: base, Kind: EventFakAdmission},
				{Seq: 2, At: base.Add(1 * time.Second), Kind: EventProviderRequestOpen},
				{Seq: 3, At: base.Add(3 * time.Second), Kind: EventProviderFirstByte},
				{Seq: 4, At: base.Add(10 * time.Second), Kind: EventProviderContentDelta},
				{Seq: 5, At: base.Add(75 * time.Second), Kind: EventProviderKeepalive},
			},
			wantVerdict:    VerdictProviderContentStalled,
			wantKeepalives: 1,
			checkClocks: func(t *testing.T, c StallClocks) {
				if c.TranscriptAdvancementAt == nil || !c.TranscriptAdvancementAt.Equal(base.Add(10*time.Second)) {
					t.Fatalf("transcript clock = %v, want +10s", c.TranscriptAdvancementAt)
				}
				if c.TransportActivityAt == nil || !c.TransportActivityAt.Equal(base.Add(75*time.Second)) {
					t.Fatalf("transport clock = %v, want +75s", c.TransportActivityAt)
				}
			},
		},
		{
			name: "verified_tool_wait_never_misclassified_as_provider_or_fak_stall",
			now:  base.Add(120 * time.Second),
			events: []StallEvent{
				{Seq: 1, At: base, Kind: EventFakAdmission},
				{Seq: 2, At: base.Add(1 * time.Second), Kind: EventProviderRequestOpen},
				{Seq: 3, At: base.Add(2 * time.Second), Kind: EventProviderFirstByte},
				{Seq: 4, At: base.Add(3 * time.Second), Kind: EventToolCall, ToolID: "call-1", HandleID: "proc-42"},
				{Seq: 5, At: base.Add(5 * time.Second), Kind: EventToolHandleVerified, ToolID: "call-1", HandleID: "proc-42", HandleLive: true},
				{Seq: 6, At: base.Add(30 * time.Second), Kind: EventContinuationNudge, Source: "watchdog"},
				{Seq: 7, At: base.Add(60 * time.Second), Kind: EventContinuationNudge, Source: "watchdog"},
				{Seq: 8, At: base.Add(90 * time.Second), Kind: EventContinuationNudge, Source: "watchdog"},
			},
			wantVerdict: VerdictVerifiedToolWait,
			checkClocks: func(t *testing.T, c StallClocks) {
				if c.VerifiedToolExecutionAt == nil || !c.VerifiedToolExecutionAt.Equal(base.Add(5*time.Second)) {
					t.Fatalf("verified tool clock = %v, want +5s", c.VerifiedToolExecutionAt)
				}
			},
		},
		{
			name: "fak_gate_wait",
			now:  base.Add(30 * time.Second),
			events: []StallEvent{
				{Seq: 1, At: base, Kind: EventFakAdmission},
				{Seq: 2, At: base.Add(5 * time.Second), Kind: EventSessionGateDecision, Decision: "WAIT", Source: "lane-gate"},
			},
			wantVerdict: VerdictFakGateWait,
		},
		{
			name: "fak_continuation_spin",
			now:  base.Add(40 * time.Second),
			events: []StallEvent{
				{Seq: 1, At: base, Kind: EventFakAdmission},
				{Seq: 2, At: base.Add(10 * time.Second), Kind: EventContinuationNudge, Source: "resume-watchdog"},
				{Seq: 3, At: base.Add(20 * time.Second), Kind: EventContinuationNudge, Source: "resume-watchdog"},
				{Seq: 4, At: base.Add(30 * time.Second), Kind: EventContinuationNudge, Source: "resume-watchdog"},
			},
			wantVerdict: VerdictFakContinuationSpin,
		},
		{
			name: "host_tool_receipt_loop",
			now:  base.Add(30 * time.Second),
			events: []StallEvent{
				{Seq: 1, At: base, Kind: EventToolCall, ToolID: "call-9", HandleID: "h-9"},
				{Seq: 2, At: base.Add(5 * time.Second), Kind: EventHostToolReceipt, ToolID: "call-9", HandleID: "h-9"},
				{Seq: 3, At: base.Add(10 * time.Second), Kind: EventHostToolReceipt, ToolID: "call-9", HandleID: "h-9"},
				{Seq: 4, At: base.Add(15 * time.Second), Kind: EventHostToolReceipt, ToolID: "call-9", HandleID: "h-9"},
			},
			wantVerdict: VerdictHostToolReceiptLoop,
		},
		{
			name: "process_lost_without_completion_witness",
			now:  base.Add(25 * time.Second),
			events: []StallEvent{
				{Seq: 1, At: base, Kind: EventFakAdmission},
				{Seq: 2, At: base.Add(10 * time.Second), Kind: EventProcessStderrClass, StderrClass: "SIGKILL"},
				{Seq: 3, At: base.Add(11 * time.Second), Kind: EventProcessExit, ExitCode: &exitOne},
			},
			wantVerdict: VerdictProcessLost,
		},
		{
			name:        "empty_evidence_fails_closed_to_status_unknown",
			now:         base.Add(10 * time.Second),
			events:      nil,
			wantVerdict: VerdictStatusUnknown,
		},
		{
			name: "missing_timestamp_fails_closed_to_status_unknown",
			now:  base.Add(60 * time.Second),
			events: []StallEvent{
				{Seq: 1, Kind: EventProviderRequestOpen},
			},
			wantVerdict: VerdictStatusUnknown,
		},
		{
			name: "within_budget_ambiguous_wait_fails_closed_to_status_unknown",
			now:  base.Add(10 * time.Second),
			events: []StallEvent{
				{Seq: 1, At: base, Kind: EventFakAdmission},
				{Seq: 2, At: base.Add(2 * time.Second), Kind: EventProviderRequestOpen},
			},
			wantVerdict: VerdictStatusUnknown,
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			got := AttributeStall(StallTimelineInput{
				SessionID: "sess-10636",
				TurnID:    "turn-1",
				Now:       tc.now,
				Events:    tc.events,
			})
			if got.Schema != StallTimelineSchema {
				t.Fatalf("schema = %q, want %q", got.Schema, StallTimelineSchema)
			}
			if got.Verdict != tc.wantVerdict {
				t.Fatalf("verdict = %q (reason=%q), want %q", got.Verdict, got.Reason, tc.wantVerdict)
			}
			if tc.wantKeepalives > 0 && got.KeepaliveCount != tc.wantKeepalives {
				t.Fatalf("keepalive_count = %d, want %d", got.KeepaliveCount, tc.wantKeepalives)
			}
			for i := 1; i < len(got.Events); i++ {
				if got.Events[i].At.Before(got.Events[i-1].At) {
					t.Fatalf("events not ordered at index %d: %v before %v", i, got.Events[i].At, got.Events[i-1].At)
				}
			}
			if tc.checkClocks != nil {
				tc.checkClocks(t, got.Clocks)
			}
		})
	}
}
