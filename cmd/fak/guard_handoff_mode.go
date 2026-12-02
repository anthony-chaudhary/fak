package main

import (
	"context"
	"path/filepath"
	"strings"
)

// guard_handoff_mode.go — the attended-interactive default for the Stop-hook task-handoff gate.
//
// The task-handoff gate (--task-handoff, ENFORCE by default) demands a valid fak.task-handoff.v1
// JSON on EVERY clean Stop and BLOCKS the stop until one is written. That structured-handoff
// discipline is right for an UNATTENDED headless/fleet worker (`fak guard -- claude -p …`), where
// the dispatched run must leave a witnessed handoff for the next worker. But on an ATTENDED
// interactive `fak guard -- claude` — a human at Claude Code's full-screen TUI — the SAME gate
// fires every time the agent yields a turn: it prints the multi-line "task handoff required"
// message onto the shared terminal (spam in the agent's UI) and refuses to let the turn end, so
// the agent cannot hand control back to the operator. That is friction the interactive operator
// never asked for, and the dominant reason a plain `fak guard -- claude` feels noisy and slow to
// settle into a usable state. The same friction appears in a local one-shot smoke (`fak guard
// --probe -- claude -p "say pong"`): the operator wants to see the guarded wire work, not prove
// fleet continuity. The explicit --probe flag gets that smoke path out of the handoff gate without
// changing the default for real headless workers.

// guardTaskHandoffEffectiveMode resolves the effective task-handoff gate mode for a session.
//
// When the operator did NOT set --task-handoff explicitly AND either (a) the wrapped child is an
// interactive agent (a TUI session, i.e. NOT a `-p`/--print one-shot) or (b) guard is in explicit
// --probe mode, the gate defaults OFF. An explicit --task-handoff value always wins (the operator
// opted in), and ordinary headless children keep the configured mode (enforce by default), so fleet
// continuity is unchanged.
//
// This mirrors the attended-interactive auto-suppression already used for the `fak info` split
// pane (guardSplitEnabled) and the per-turn debug line (guardDebugStatsToSharedStderr). It leans on
// childInteractive ALONE — not the stdin-terminal probe those two also use — because the gate is
// inappropriate for ANY interactive TUI child regardless of how the host launched it (a wrapper
// that redirects only stdin must not silently re-arm a per-turn handoff demand); the headless
// fleet path is distinguished cleanly by its `-p` flag, which makes childInteractive false unless
// the operator opted into the local smoke path with --probe.
func guardTaskHandoffEffectiveMode(configured string, explicitlySet, childInteractive, probeMode bool) string {
	if !explicitlySet && (childInteractive || probeMode) {
		return guardPreCompactModeOff
	}
	return configured
}

// cmdManageTaskHandoffConfig resolves the effective task-handoff gate config for one guard launch.
func cmdManageTaskHandoffConfig(cancel context.CancelFunc, launchPlan guardLaunchPlan, setFlags map[string]bool, taskHandoffMode, taskHandoffFile, taskHandoffRepo string, taskHandoffLive, probeMode bool) guardTaskHandoffConfig {
	// The task-handoff gate (ENFORCE by default) demands a fak.task-handoff.v1 JSON on every clean
	// Stop and blocks the stop until one is written — right for an unattended `-p` fleet worker,
	// but on an ATTENDED interactive `fak guard -- claude` it spams the TUI and refuses to hand
	// control back every turn. So auto-OFF it for an interactive child the operator did not gate
	// explicitly, while keeping enforce for headless/fleet runs. See guard_handoff_mode.go.
	handoffMode, err := normalizeGuardTaskHandoffMode(
		guardTaskHandoffEffectiveMode(taskHandoffMode, setFlags["task-handoff"], launchPlan.interactive(), probeMode),
	)
	if err != nil {
		abortChildWiring(cancel, "task handoff setup", err, 2)
	}
	handoffFile := strings.TrimSpace(taskHandoffFile)
	if handoffMode != guardPreCompactModeOff && handoffFile == "" {
		// Allocate through the shared creation seam so the dir carries this guard's PID
		// (#5527). "handoff" was already listed in guardTempDirHooks, but this call site
		// used a raw os.MkdirTemp whose name had no <pid> segment, so guardTempDirOwner
		// refused to claim it and the reaper buried none of them. Lifetime is unchanged:
		// the child reads this file for its whole run, so there is no setup-time defer to
		// remove it — a LATER guard's dead-owner sweep is what reclaims it.
		dir, err := guardSessionTempDir("handoff")
		if err != nil {
			abortChildWiring(cancel, "task handoff setup", err, 1)
		}
		handoffFile = filepath.Join(dir, "task-handoff.json")
	}
	return guardTaskHandoffConfig{Mode: handoffMode, File: handoffFile, Repo: taskHandoffRepo, Live: taskHandoffLive}
}
