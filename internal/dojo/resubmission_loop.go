package dojo

import (
	"fmt"
	"strings"
)

// DefaultProposalMaxOpenTicks is the maximum number of ticks a dojo-rsi
// proposal scaffold may remain open without emitting KEEP or REVERT.
const DefaultProposalMaxOpenTicks = 2

// ProposalScaffold tracks a dojo-rsi proposal's lifecycle across ticks.
type ProposalScaffold struct {
	ProposalID string
	OpenedTick int
	ClosedTick int
	Decision   string // "KEEP", "REVERT", or "" if unclosed
}

// UnclosedProposalFlag records a proposal scaffold that failed to emit a KEEP
// or REVERT ledger row within the allowed tick bound.
type UnclosedProposalFlag struct {
	ProposalID string `json:"proposal_id"`
	OpenedTick int    `json:"opened_tick"`
	TicksOpen  int    `json:"ticks_open"`
	Reason     string `json:"reason"`
}

// DetectUnclosedProposalScaffolds flags dojo-rsi proposal scaffolds that fail
// to emit a KEEP or REVERT ledger row within maxTicks (default 2) ticks.
func DetectUnclosedProposalScaffolds(proposals []ProposalScaffold, currentTick int, maxTicks int) []UnclosedProposalFlag {
	if maxTicks <= 0 {
		maxTicks = DefaultProposalMaxOpenTicks
	}
	var flags []UnclosedProposalFlag
	for _, p := range proposals {
		dec := strings.ToUpper(strings.TrimSpace(p.Decision))
		if dec == "KEEP" || dec == "REVERT" {
			if p.ClosedTick > 0 && p.ClosedTick-p.OpenedTick > maxTicks {
				flags = append(flags, UnclosedProposalFlag{
					ProposalID: p.ProposalID,
					OpenedTick: p.OpenedTick,
					TicksOpen:  p.ClosedTick - p.OpenedTick,
					Reason:     fmt.Sprintf("proposal %s closed late (%d ticks > %d) with %s", p.ProposalID, p.ClosedTick-p.OpenedTick, maxTicks, dec),
				})
			}
			continue
		}
		ticksOpen := currentTick - p.OpenedTick
		if ticksOpen >= maxTicks {
			flags = append(flags, UnclosedProposalFlag{
				ProposalID: p.ProposalID,
				OpenedTick: p.OpenedTick,
				TicksOpen:  ticksOpen,
				Reason:     fmt.Sprintf("proposal %s unclosed after %d ticks (>= %d) without KEEP or REVERT", p.ProposalID, ticksOpen, maxTicks),
			})
		}
	}
	return flags
}

// ResubmissionLoopSample captures an observation slice for loop detection.
type ResubmissionLoopSample struct {
	SessionID     string
	Turn          int
	ToolName      string
	ArgumentsHash string
	WasElided     bool
	PromptTokens  int
	YieldIssued   bool
}

// DetectResubmissionLoops inspects a trace of session samples and returns counts of:
// 1. toolCallLoops: occurrences where an agent calls the identical tool + arguments >= 3 consecutive times after an elided result.
// 2. uncompactedYieldLoops: occurrences where a subturn yield was issued but the subsequent turn resubmitted with >= pre-yield tokens.
func DetectResubmissionLoops(samples []ResubmissionLoopSample) (toolCallLoops int, uncompactedYieldLoops int) {
	if len(samples) == 0 {
		return 0, 0
	}

	lastToolSig := ""
	toolStreak := 0
	elisionActive := false

	var pendingYieldTokens int
	awaitingYieldContinuation := false

	lastSessionID := ""
	for i, s := range samples {
		if i > 0 && s.SessionID != lastSessionID {
			lastToolSig = ""
			toolStreak = 0
			elisionActive = false
			awaitingYieldContinuation = false
			pendingYieldTokens = 0
		}
		lastSessionID = s.SessionID

		// 1. Tool-call resubmission loop detection
		if s.WasElided {
			elisionActive = true
		}

		sig := s.ToolName + ":" + s.ArgumentsHash
		if s.ToolName != "" {
			if sig == lastToolSig {
				toolStreak++
				if elisionActive && toolStreak == 3 {
					toolCallLoops++
				}
			} else {
				lastToolSig = sig
				toolStreak = 1
				elisionActive = s.WasElided
			}
		} else {
			lastToolSig = ""
			toolStreak = 0
		}

		// 2. Yield echo / uncompacted continuation detection
		if awaitingYieldContinuation {
			if s.PromptTokens >= pendingYieldTokens && pendingYieldTokens > 0 {
				uncompactedYieldLoops++
			}
			awaitingYieldContinuation = false
			pendingYieldTokens = 0
		}

		if s.YieldIssued {
			awaitingYieldContinuation = true
			pendingYieldTokens = s.PromptTokens
		}
	}

	return toolCallLoops, uncompactedYieldLoops
}
