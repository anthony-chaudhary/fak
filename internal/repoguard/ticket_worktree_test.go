package repoguard

import (
	"strings"
	"testing"
)

// TestInTicketWorktree pins the origin test: only a `.worktrees/ticket-<id>` root
// (either slash style) counts as a fleet lane, never the shared root or a bare
// `.worktrees` directory.
func TestInTicketWorktree(t *testing.T) {
	cases := map[string]bool{
		"C:/work/fak/.worktrees/ticket-20261201-x":    true,
		`C:\work\fak\.worktrees\ticket-20261201-x`:    true,
		"/c/work/fak/.worktrees/ticket-abc":           true,
		"C:/work/fak":                                 false,
		"C:/work/fak/.worktrees":                      false,
		"C:/work/fak/.worktrees/ticket-":              false,
		"C:/work/fak/.worktrees/other-thing/ticket-x": false,
	}
	for ws, want := range cases {
		if got := InTicketWorktree(ws); got != want {
			t.Errorf("InTicketWorktree(%q) = %v, want %v", ws, got, want)
		}
	}
}

// TestResolveSeverityForTicketLaneOutOfTree: an OUT_OF_TREE_WRITE from inside a
// ticket worktree is enforce-mode by default; from the shared root it keeps the
// permissive silent-record default; explicit overrides and the master switch win.
func TestResolveSeverityForTicketLaneOutOfTree(t *testing.T) {
	lane := "C:/work/fak/.worktrees/ticket-20261201-x"
	root := "C:/work/fak"
	cases := []struct {
		name      string
		reason    string
		ws        string
		overrides map[string]Severity
		mode      string
		want      Severity
	}{
		{"lane enforces by default", guardReason, lane, nil, "", SeverityDeny},
		{"lane explicit mode enforce", guardReason, lane, nil, "enforce", SeverityDeny},
		{"lane warn master switch caps", guardReason, lane, nil, "warn", SeverityWarn},
		{"lane master switch off", guardReason, lane, nil, "off", SeverityOff},
		{"lane explicit record override wins", guardReason, lane, map[string]Severity{guardReason: SeverityRecord}, "", SeverityRecord},
		{"lane explicit off override wins", guardReason, lane, map[string]Severity{guardReason: SeverityOff}, "", SeverityOff},
		{"shared root stays record", guardReason, root, nil, "", SeverityRecord},
		{"lane leaves other reasons alone", ReasonInteractiveHang, lane, nil, "", SeverityWarn},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			if got := ResolveSeverityFor(c.reason, c.ws, c.overrides, c.mode); got != c.want {
				t.Errorf("ResolveSeverityFor = %v, want %v", got, c.want)
			}
		})
	}
}

// TestSummaryReportsWarnModeVolume: warn-mode findings are counted and rendered as
// an ops vital next to the deny count, so a zero-deny summary still shows volume.
func TestSummaryReportsWarnModeVolume(t *testing.T) {
	journal := strings.Join([]string{
		`{"schema":"repoguard.decision/v1","decision":"record","mode":"warn","reason":"OUT_OF_TREE_WRITE"}`,
		`{"schema":"repoguard.decision/v1","decision":"record","mode":"warn","reason":"OUT_OF_TREE_WRITE"}`,
		`{"schema":"repoguard.decision/v1","decision":"record","mode":"enforce","reason":"OUT_OF_TREE_WRITE"}`,
	}, "\n")
	sum, err := SummarizeDecisions(strings.NewReader(journal), 0)
	if err != nil {
		t.Fatalf("SummarizeDecisions: %v", err)
	}
	if sum.WarnMode != 2 || sum.Denies != 0 || sum.Recorded != 3 {
		t.Fatalf("summary = warn_mode %d denies %d recorded %d, want 2/0/3", sum.WarnMode, sum.Denies, sum.Recorded)
	}
	out := RenderSummary(sum)
	if !strings.Contains(out, "warn-mode volume: 2") || !strings.Contains(out, "denies: 0") {
		t.Errorf("RenderSummary missing warn-mode vital:\n%s", out)
	}
}
