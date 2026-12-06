package main

import (
	"encoding/json"
	"flag"
	"fmt"
	"io"
	"strings"

	"github.com/anthony-chaudhary/fak/internal/agent"
)

func runAgentStatusCLI(stdout, stderr io.Writer, argv []string) int {
	fs := flag.NewFlagSet("agent status", flag.ContinueOnError)
	fs.SetOutput(stderr)
	sessionID := fs.String("session", "", "logical session ID to inspect (defaults to active or latest session)")
	sessionDir := fs.String("session-dir", agent.DefaultSessionCheckpointDir, "session checkpoint directory")
	staleAfter := fs.Duration("stale-after", agent.DefaultStatusHeartbeatStale, "heartbeat staleness threshold")
	compact := fs.Bool("compact", false, "emit single-line JSON")
	if err := fs.Parse(argv); err != nil {
		if err == flag.ErrHelp {
			return 0
		}
		return 2
	}
	if fs.NArg() > 1 {
		fmt.Fprintln(stderr, "fak agent status: at most one positional session ID is allowed")
		return 2
	}
	if *staleAfter <= 0 {
		fmt.Fprintln(stderr, "fak agent status: --stale-after must be positive")
		return 2
	}
	targetSession := strings.TrimSpace(*sessionID)
	if targetSession == "" && fs.NArg() == 1 {
		targetSession = strings.TrimSpace(fs.Arg(0))
	}
	rep, err := agent.InspectAgentStatus(agent.AgentStatusOptions{
		SessionID:      targetSession,
		SessionDir:     *sessionDir,
		StaleThreshold: *staleAfter,
	})
	if err != nil {
		fmt.Fprintf(stderr, "fak agent status: %v\n", err)
		return 1
	}
	var data []byte
	if *compact {
		data, err = json.Marshal(rep)
	} else {
		data, err = json.MarshalIndent(rep, "", "  ")
	}
	if err != nil {
		fmt.Fprintf(stderr, "fak agent status: encode: %v\n", err)
		return 1
	}
	fmt.Fprintln(stdout, string(data))
	return 0
}
