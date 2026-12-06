package sessiondiag

import (
	"fmt"
	"sort"
	"strings"
	"time"
)

const StallTimelineSchema = "fak.sessiondiag.stall_timeline.v1"

type StallEventKind string

const (
	EventFakAdmission         StallEventKind = "fak_admission"
	EventProviderRequestOpen  StallEventKind = "provider_request_open"
	EventProviderFirstByte    StallEventKind = "provider_first_byte"
	EventProviderContentDelta StallEventKind = "provider_content_delta"
	EventProviderKeepalive    StallEventKind = "provider_keepalive"
	EventToolCall             StallEventKind = "tool_call"
	EventToolHandleVerified   StallEventKind = "tool_handle_verified"
	EventToolResult           StallEventKind = "tool_result"
	EventHostToolReceipt      StallEventKind = "host_tool_receipt"
	EventSessionGateDecision  StallEventKind = "session_gate_decision"
	EventContinuationNudge    StallEventKind = "continuation_nudge"
	EventProviderFinish       StallEventKind = "provider_finish"
	EventProviderError        StallEventKind = "provider_error"
	EventProviderClose        StallEventKind = "provider_close"
	EventProcessExit          StallEventKind = "process_exit"
	EventProcessStderrClass   StallEventKind = "process_stderr_class"
	EventTaskChange           StallEventKind = "task_change"
	EventCompletionWitness    StallEventKind = "completion_witness"
)

type StallVerdict string

const (
	VerdictProviderNoFirstByte    StallVerdict = "PROVIDER_NO_FIRST_BYTE"
	VerdictProviderContentStalled StallVerdict = "PROVIDER_CONTENT_STALLED"
	VerdictVerifiedToolWait       StallVerdict = "VERIFIED_TOOL_WAIT"
	VerdictFakGateWait            StallVerdict = "FAK_GATE_WAIT"
	VerdictFakContinuationSpin    StallVerdict = "FAK_CONTINUATION_SPIN"
	VerdictHostToolReceiptLoop    StallVerdict = "HOST_TOOL_RECEIPT_LOOP"
	VerdictProcessLost            StallVerdict = "PROCESS_LOST"
	VerdictStatusUnknown          StallVerdict = "STATUS_UNKNOWN"
)

type StallEvent struct {
	Seq         int64          `json:"seq"`
	At          time.Time      `json:"at"`
	Kind        StallEventKind `json:"kind"`
	SessionID   string         `json:"session_id,omitempty"`
	TurnID      string         `json:"turn_id,omitempty"`
	Source      string         `json:"source,omitempty"`
	ToolID      string         `json:"tool_id,omitempty"`
	HandleID    string         `json:"handle_id,omitempty"`
	HandleLive  bool           `json:"handle_live,omitempty"`
	Decision    string         `json:"decision,omitempty"`
	StderrClass string         `json:"stderr_class,omitempty"`
	ExitCode    *int           `json:"exit_code,omitempty"`
	Detail      string         `json:"detail,omitempty"`
}

type StallClocks struct {
	ProcessLivenessAt         *time.Time `json:"process_liveness_at,omitempty"`
	TransportActivityAt       *time.Time `json:"transport_activity_at,omitempty"`
	TranscriptAdvancementAt   *time.Time `json:"transcript_advancement_at,omitempty"`
	VerifiedToolExecutionAt   *time.Time `json:"verified_tool_execution_at,omitempty"`
	AuthoritativeTaskChangeAt *time.Time `json:"authoritative_task_change_at,omitempty"`
	CompletionWitnessAt       *time.Time `json:"completion_witness_at,omitempty"`
}

type StallThresholds struct {
	FirstByteBudget     time.Duration
	ContentStallBudget  time.Duration
	GateWaitBudget      time.Duration
	ContinuationSpinMin int
	ReceiptLoopMin      int
}

type StallTimelineInput struct {
	SessionID  string
	TurnID     string
	Now        time.Time
	Events     []StallEvent
	Thresholds StallThresholds
}

type StallTimeline struct {
	Schema         string       `json:"schema"`
	SessionID      string       `json:"session_id,omitempty"`
	TurnID         string       `json:"turn_id,omitempty"`
	ObservedAt     time.Time    `json:"observed_at"`
	Verdict        StallVerdict `json:"verdict"`
	Reason         string       `json:"reason"`
	Clocks         StallClocks  `json:"clocks"`
	KeepaliveCount int          `json:"keepalive_count"`
	Events         []StallEvent `json:"events"`
}

func defaultStallThresholds(t StallThresholds) StallThresholds {
	if t.FirstByteBudget <= 0 {
		t.FirstByteBudget = 30 * time.Second
	}
	if t.ContentStallBudget <= 0 {
		t.ContentStallBudget = 60 * time.Second
	}
	if t.GateWaitBudget <= 0 {
		t.GateWaitBudget = 15 * time.Second
	}
	if t.ContinuationSpinMin <= 0 {
		t.ContinuationSpinMin = 3
	}
	if t.ReceiptLoopMin <= 0 {
		t.ReceiptLoopMin = 3
	}
	return t
}

func setClock(dst **time.Time, at time.Time) {
	if at.IsZero() {
		return
	}
	u := at.UTC()
	if *dst == nil || u.After(**dst) {
		*dst = &u
	}
}

func AttributeStall(in StallTimelineInput) StallTimeline {
	th := defaultStallThresholds(in.Thresholds)
	out := StallTimeline{
		Schema:     StallTimelineSchema,
		SessionID:  strings.TrimSpace(in.SessionID),
		TurnID:     strings.TrimSpace(in.TurnID),
		ObservedAt: in.Now.UTC(),
		Verdict:    VerdictStatusUnknown,
		Reason:     "insufficient or ambiguous causal evidence",
	}
	if in.Now.IsZero() || len(in.Events) == 0 {
		return out
	}

	events := make([]StallEvent, len(in.Events))
	copy(events, in.Events)
	for i := range events {
		if events[i].At.IsZero() {
			out.Events = events
			out.Reason = "event missing timestamp; failing closed"
			return out
		}
		events[i].At = events[i].At.UTC()
	}
	sort.SliceStable(events, func(i, j int) bool {
		if !events[i].At.Equal(events[j].At) {
			return events[i].At.Before(events[j].At)
		}
		if events[i].Seq != events[j].Seq {
			return events[i].Seq < events[j].Seq
		}
		return events[i].Kind < events[j].Kind
	})
	out.Events = events

	type toolState struct {
		openAt   time.Time
		handleID string
		verified bool
		live     bool
	}

	var (
		providerOpen        bool
		providerOpenAt      time.Time
		providerFirstByte   bool
		providerFirstByteAt time.Time
		lastContentDeltaAt  time.Time
		gateWaiting         bool
		gateWaitAt          time.Time
		gateDecision        string
		continuationStreak  int
		receiptStreak       int
		lastReceiptKey      string
		processExited       bool
		processExitAt       time.Time
		lastStderrClass     string
		completionWitnessed bool
		openTools           = map[string]*toolState{}
	)

	for _, ev := range events {
		switch ev.Kind {
		case EventFakAdmission:
			setClock(&out.Clocks.ProcessLivenessAt, ev.At)
			gateWaiting = false
		case EventProviderRequestOpen:
			providerOpen = true
			providerOpenAt = ev.At
			providerFirstByte = false
			providerFirstByteAt = time.Time{}
			lastContentDeltaAt = time.Time{}
			gateWaiting = false
			setClock(&out.Clocks.TransportActivityAt, ev.At)
			setClock(&out.Clocks.ProcessLivenessAt, ev.At)
		case EventProviderFirstByte:
			if providerOpen {
				providerFirstByte = true
				providerFirstByteAt = ev.At
			}
			setClock(&out.Clocks.TransportActivityAt, ev.At)
			setClock(&out.Clocks.TranscriptAdvancementAt, ev.At)
		case EventProviderContentDelta:
			lastContentDeltaAt = ev.At
			continuationStreak = 0
			setClock(&out.Clocks.TransportActivityAt, ev.At)
			setClock(&out.Clocks.TranscriptAdvancementAt, ev.At)
		case EventProviderKeepalive:
			out.KeepaliveCount++
			setClock(&out.Clocks.TransportActivityAt, ev.At)
		case EventProviderFinish, EventProviderError, EventProviderClose:
			providerOpen = false
			setClock(&out.Clocks.TransportActivityAt, ev.At)
		case EventToolCall:
			key := toolKey(ev)
			openTools[key] = &toolState{
				openAt:   ev.At,
				handleID: ev.HandleID,
				verified: ev.HandleID != "" && ev.HandleLive,
				live:     ev.HandleLive,
			}
			gateWaiting = false
			setClock(&out.Clocks.TranscriptAdvancementAt, ev.At)
			setClock(&out.Clocks.ProcessLivenessAt, ev.At)
			if ev.HandleID != "" && ev.HandleLive {
				setClock(&out.Clocks.VerifiedToolExecutionAt, ev.At)
			}
		case EventToolHandleVerified:
			key := toolKey(ev)
			ts, ok := openTools[key]
			if !ok {
				ts = &toolState{openAt: ev.At, handleID: ev.HandleID}
				openTools[key] = ts
			}
			ts.handleID = ev.HandleID
			ts.verified = true
			ts.live = ev.HandleLive
			if ev.HandleLive {
				setClock(&out.Clocks.VerifiedToolExecutionAt, ev.At)
				setClock(&out.Clocks.ProcessLivenessAt, ev.At)
			}
		case EventToolResult:
			key := toolKey(ev)
			delete(openTools, key)
			receiptStreak = 0
			lastReceiptKey = ""
			setClock(&out.Clocks.TranscriptAdvancementAt, ev.At)
			setClock(&out.Clocks.ProcessLivenessAt, ev.At)
		case EventHostToolReceipt:
			key := toolKey(ev)
			if key == lastReceiptKey || lastReceiptKey == "" {
				receiptStreak++
			} else {
				receiptStreak = 1
			}
			lastReceiptKey = key
			setClock(&out.Clocks.ProcessLivenessAt, ev.At)
		case EventSessionGateDecision:
			dec := strings.ToUpper(strings.TrimSpace(ev.Decision))
			gateDecision = dec
			if dec == "WAIT" || dec == "DEFER" || dec == "HOLD" || dec == "PENDING" {
				gateWaiting = true
				gateWaitAt = ev.At
			} else {
				gateWaiting = false
			}
			setClock(&out.Clocks.ProcessLivenessAt, ev.At)
		case EventContinuationNudge:
			continuationStreak++
			setClock(&out.Clocks.ProcessLivenessAt, ev.At)
		case EventProcessExit:
			processExited = true
			processExitAt = ev.At
		case EventProcessStderrClass:
			lastStderrClass = strings.TrimSpace(ev.StderrClass)
		case EventTaskChange:
			continuationStreak = 0
			receiptStreak = 0
			setClock(&out.Clocks.AuthoritativeTaskChangeAt, ev.At)
			setClock(&out.Clocks.TranscriptAdvancementAt, ev.At)
		case EventCompletionWitness:
			completionWitnessed = true
			continuationStreak = 0
			setClock(&out.Clocks.CompletionWitnessAt, ev.At)
		}
	}

	if processExited && !completionWitnessed {
		out.Verdict = VerdictProcessLost
		if lastStderrClass != "" {
			out.Reason = fmt.Sprintf("process exited at %s without completion witness (stderr_class=%s)", processExitAt.Format(time.RFC3339), lastStderrClass)
		} else {
			out.Reason = fmt.Sprintf("process exited at %s without completion witness", processExitAt.Format(time.RFC3339))
		}
		return out
	}

	if receiptStreak >= th.ReceiptLoopMin {
		out.Verdict = VerdictHostToolReceiptLoop
		out.Reason = fmt.Sprintf("%d consecutive host tool receipts on %q without tool result or task advancement", receiptStreak, lastReceiptKey)
		return out
	}

	for key, ts := range openTools {
		if ts.verified && ts.live {
			out.Verdict = VerdictVerifiedToolWait
			out.Reason = fmt.Sprintf("live verified tool handle %q (%s) in progress since %s", ts.handleID, key, ts.openAt.Format(time.RFC3339))
			return out
		}
	}

	if continuationStreak >= th.ContinuationSpinMin {
		out.Verdict = VerdictFakContinuationSpin
		out.Reason = fmt.Sprintf("%d consecutive continuation nudges without content delta, task change, or completion witness", continuationStreak)
		return out
	}

	if gateWaiting && !gateWaitAt.IsZero() && in.Now.Sub(gateWaitAt) >= th.GateWaitBudget {
		out.Verdict = VerdictFakGateWait
		out.Reason = fmt.Sprintf("session gate decision %s waiting %s (>= %s)", gateDecision, in.Now.Sub(gateWaitAt).Round(time.Millisecond), th.GateWaitBudget)
		return out
	}

	if providerOpen {
		if !providerFirstByte {
			elapsed := in.Now.Sub(providerOpenAt)
			if elapsed >= th.FirstByteBudget {
				out.Verdict = VerdictProviderNoFirstByte
				out.Reason = fmt.Sprintf("provider request open %s with no first byte (keepalives=%d)", elapsed.Round(time.Millisecond), out.KeepaliveCount)
				return out
			}
		} else {
			ref := providerFirstByteAt
			if !lastContentDeltaAt.IsZero() && lastContentDeltaAt.After(ref) {
				ref = lastContentDeltaAt
			}
			elapsed := in.Now.Sub(ref)
			if elapsed >= th.ContentStallBudget {
				out.Verdict = VerdictProviderContentStalled
				out.Reason = fmt.Sprintf("provider content stalled %s after last content delta (keepalives=%d)", elapsed.Round(time.Millisecond), out.KeepaliveCount)
				return out
			}
		}
	}

	return out
}

func toolKey(ev StallEvent) string {
	if s := strings.TrimSpace(ev.ToolID); s != "" {
		return s
	}
	if s := strings.TrimSpace(ev.HandleID); s != "" {
		return s
	}
	return "default"
}
