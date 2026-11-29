package agent

import (
	"errors"
	"fmt"
)

// UnrealNthFaultInjector fails on the Nth call (1-indexed) to a named site.
type UnrealNthFaultInjector struct {
	TargetSite string
	FailAt     int
	Err        error
	counts     map[string]int
}

func (f *UnrealNthFaultInjector) Hit(site string) error {
	if f.counts == nil {
		f.counts = make(map[string]int)
	}
	f.counts[site]++
	if site == f.TargetSite && f.counts[site] == f.FailAt {
		if f.Err != nil {
			return f.Err
		}
		return errors.New("injected fault")
	}
	return nil
}

// UnrealTraceEvent represents an ordered coordinator lifecycle event.
type UnrealTraceEvent struct {
	Kind string // "op_start", "op_cancel", "fatal_fail"
	OpID string
}

// VerifyUnrealTraceInvariants checks coordinator trace invariants:
// 1. No op_start or op_cancel occurs after fatal_fail.
// 2. Each OpID starts at most once.
// 3. op_cancel only occurs after op_start for the same OpID.
func VerifyUnrealTraceInvariants(events []UnrealTraceEvent) error {
	started := make(map[string]bool)
	failed := false
	for i, ev := range events {
		if failed && (ev.Kind == "op_start" || ev.Kind == "op_cancel") {
			return fmt.Errorf("event %d (%s %s) occurred after fatal_fail", i, ev.Kind, ev.OpID)
		}
		switch ev.Kind {
		case "fatal_fail":
			failed = true
		case "op_start":
			if started[ev.OpID] {
				return fmt.Errorf("op %q started more than once at event %d", ev.OpID, i)
			}
			started[ev.OpID] = true
		case "op_cancel":
			if !started[ev.OpID] {
				return fmt.Errorf("op %q cancelled before start at event %d", ev.OpID, i)
			}
		}
	}
	return nil
}
