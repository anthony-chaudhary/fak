package guard

import (
	"errors"
	"fmt"
	"slices"
	"sort"
	"sync"
)

// SteerClass classifies live operator/agent input relative to an in-flight turn.
type SteerClass string

const (
	SteerNow         SteerClass = "now"
	SteerNext        SteerClass = "next"
	SteerNonQuerying SteerClass = "non_querying"
)

// SteerMessage is one queued input item with a monotonic sequence number.
type SteerMessage struct {
	Seq   uint64
	Class SteerClass
	Body  string
}

// SteerInbox claims admitted inputs before asynchronous prompt assembly so
// messages arriving after Claim cannot leak into the in-flight assembly.
type SteerInbox struct {
	mu      sync.Mutex
	nextSeq uint64
	pending []SteerMessage
}

// Enqueue appends a classified message and assigns its monotonic sequence number.
func (in *SteerInbox) Enqueue(class SteerClass, body string) uint64 {
	in.mu.Lock()
	defer in.mu.Unlock()
	in.nextSeq++
	in.pending = append(in.pending, SteerMessage{Seq: in.nextSeq, Class: class, Body: body})
	return in.nextSeq
}

// ClaimForAssembly atomically claims all messages eligible before assembly starts:
// SteerNow and SteerNonQuerying are claimed into the current turn, while SteerNext
// remains queued for the subsequent turn.
func (in *SteerInbox) ClaimForAssembly() (claimed []SteerMessage, deferred int) {
	in.mu.Lock()
	defer in.mu.Unlock()
	var keep []SteerMessage
	for _, m := range in.pending {
		if m.Class == SteerNext {
			keep = append(keep, m)
			continue
		}
		claimed = append(claimed, m)
	}
	in.pending = keep
	return claimed, len(keep)
}

// CompactionReplacement binds a compaction summary to the exact sorted set of
// source event sequences it shadows.
type CompactionReplacement struct {
	ReplacementSeq uint64
	ShadowedSeqs   []uint64
	Summary        string
}

// ValidateCompactionProvenance verifies that a compaction replacement cites the
// exact set of dropped source event sequences (no missing, extra, or duplicate IDs).
func ValidateCompactionProvenance(droppedSeqs []uint64, rep CompactionReplacement) error {
	if len(droppedSeqs) == 0 {
		return errors.New("guard: compaction replacement requires non-empty dropped sequence set")
	}
	want := slices.Clone(droppedSeqs)
	sort.Slice(want, func(i, j int) bool { return want[i] < want[j] })
	got := slices.Clone(rep.ShadowedSeqs)
	sort.Slice(got, func(i, j int) bool { return got[i] < got[j] })
	if len(want) != len(got) {
		return fmt.Errorf("guard: compaction provenance mismatch: dropped=%d cited=%d", len(want), len(got))
	}
	for i := range want {
		if i > 0 && got[i] == got[i-1] {
			return fmt.Errorf("guard: duplicate cited sequence %d", got[i])
		}
		if want[i] != got[i] {
			return fmt.Errorf("guard: compaction provenance mismatch at index %d: want %d, got %d", i, want[i], got[i])
		}
	}
	return nil
}

// ToolRepairOutcome classifies an interrupted tool call at the durable call boundary.
type ToolRepairOutcome string

const (
	ToolOutcomeCompleted    ToolRepairOutcome = "completed"
	ToolOutcomeNeverStarted ToolRepairOutcome = "never_started"
	ToolOutcomeUnknown      ToolRepairOutcome = "outcome_unknown"
)

// ToolCallRecord captures durable start/finish markers for crash repair.
type ToolCallRecord struct {
	CallID       string
	HasCallEvent bool
	HasResult    bool
}

// RepairToolCall classifies an incomplete tool call: calls without a durable start
// marker are never_started (safe to retry), while unclosed calls with a durable start
// marker have outcome_unknown and must not be blindly replayed.
func RepairToolCall(rec ToolCallRecord) ToolRepairOutcome {
	if rec.HasResult {
		return ToolOutcomeCompleted
	}
	if rec.HasCallEvent {
		return ToolOutcomeUnknown
	}
	return ToolOutcomeNeverStarted
}

// OrderedToolSlot represents one tool call in model order.
type OrderedToolSlot struct {
	Index      int
	CallID     string
	EffectSafe bool
	Done       bool
	Cancelled  bool
	Result     string
}

// CommitOrderedToolResults returns durable results in contiguous model order
// starting at index 0, stopping before the first unfinished slot. Cancelled
// unstarted slots emit a typed never_started result.
func CommitOrderedToolResults(slots []OrderedToolSlot) []OrderedToolSlot {
	ordered := slices.Clone(slots)
	sort.Slice(ordered, func(i, j int) bool { return ordered[i].Index < ordered[j].Index })
	var committed []OrderedToolSlot
	for _, s := range ordered {
		if s.Cancelled && !s.Done {
			s.Result = string(ToolOutcomeNeverStarted)
			s.Done = true
		}
		if !s.Done {
			break
		}
		committed = append(committed, s)
	}
	return committed
}
