package procctl

import (
	"strings"
	"testing"
	"time"
)

func TestStaleSubtoolAndDaemonExclusions(t *testing.T) {
	procs := []ProcessInfo{
		{PID: 10, PPID: 1, Name: "fak", Cmdline: "fak serve --port 8080", AgeSec: 3600, CPUSec: 0.1, Start: "2026-12-01T00:00:00Z"},
		{PID: 11, PPID: 1, Name: "fak", Cmdline: "fak up", AgeSec: 3600, CPUSec: 0.1, Start: "2026-12-01T00:00:00Z"},
		{PID: 12, PPID: 1, Name: "fak-server", Cmdline: "fak-server", AgeSec: 3600, CPUSec: 0.1, Start: "2026-12-01T00:00:00Z"},
		{PID: 13, PPID: 1, Name: "fak-router", Cmdline: "fak-router", AgeSec: 3600, CPUSec: 0.1, Start: "2026-12-01T00:00:00Z"},
		{PID: 14, PPID: 1, Name: "fak-ops", Cmdline: "fak-ops", AgeSec: 3600, CPUSec: 0.1, Start: "2026-12-01T00:00:00Z"},
		{PID: 15, PPID: 1, Name: "sshd", Cmdline: "/usr/sbin/sshd -D", AgeSec: 3600, CPUSec: 0.1, Start: "2026-12-01T00:00:00Z"},
		{PID: 16, PPID: 1, Name: "ssh-agent", Cmdline: "ssh-agent", AgeSec: 3600, CPUSec: 0.1, Start: "2026-12-01T00:00:00Z"},
		{PID: 17, PPID: 10, Name: "ssh", Cmdline: "ssh -N -L 8000:localhost:8000 host", AgeSec: 3600, CPUSec: 0.5, Start: "2026-12-01T00:01:00Z"},
		{PID: 18, PPID: 10, Name: "node", Cmdline: "node server.js", AgeSec: 3600, CPUSec: 0.5, Start: "2026-12-01T00:01:00Z"},
		{PID: 19, PPID: 10, Name: "python", Cmdline: "python worker.py", AgeSec: 3600, CPUSec: 0.5, Start: "2026-12-01T00:01:00Z"},
		{PID: 20, PPID: 10, Name: "procctl.test.exe", Cmdline: `C:\tmp\go-build123\b001\procctl.test.exe -test.timeout=10m`, AgeSec: 600, CPUSec: 40.0, Start: "2026-12-01T00:01:00Z"},
		{PID: 21, PPID: 10, Name: "rg.exe", Cmdline: "rg pattern .", AgeSec: 400, CPUSec: 25.0, Start: "2026-12-01T00:01:00Z"},
		{PID: 22, PPID: 10, Name: "git.exe", Cmdline: "git status", AgeSec: 600, CPUSec: 0.2, Start: "2026-12-01T00:01:00Z"},
		{PID: 23, PPID: 10, Name: "go.exe", Cmdline: "go build ./...", AgeSec: 600, CPUSec: 120.0, Start: "2026-12-01T00:01:00Z"},
		{PID: 24, PPID: 9999, Name: "conhost.exe", Cmdline: "conhost.exe", AgeSec: 600, CPUSec: 0.0, Start: "2026-12-01T00:01:00Z"},
		{PID: 25, PPID: 9999, Name: "conhost.exe", Cmdline: "conhost.exe", AgeSec: 600, CPUSec: 0.0, Start: "2026-12-01T00:01:00Z"},
		{PID: 26, PPID: 25, Name: "worker.exe", Cmdline: "worker.exe", AgeSec: 600, CPUSec: 10.0, Start: "2026-12-01T00:02:00Z"},
		{PID: 27, PPID: 10, Name: "rg.exe", Cmdline: "rg fast .", AgeSec: 30, CPUSec: 0.1, Start: "2026-12-01T00:09:00Z"},
		{PID: 100, PPID: 1, Name: "fak", Cmdline: "fak process-guard triage", AgeSec: 5, Start: "2026-12-01T00:09:30Z"},
	}

	got := Classify(procs, ClassifyOptions{CallerPID: 100, MinAgeSec: 300, HasMinAgeSec: true, Platform: "windows"})
	by := indexByPID(got)

	for _, pid := range []int{10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 23, 25, 27} {
		if hasAnyFlag(by[pid].Flags, FlagStaleSubtool) {
			t.Fatalf("pid %d (%s) must NOT have STALE_SUBTOOL: flags=%v", pid, by[pid].Name, by[pid].Flags)
		}
	}

	if !hasAnyFlag(by[20].Flags, FlagHungBuildOrTest) || !hasAnyFlag(by[20].Flags, FlagStaleSubtool) {
		t.Fatalf("compiled test binary pid 20 must have both HUNG_BUILD_OR_TEST and STALE_SUBTOOL: %v", by[20].Flags)
	}
	for _, pid := range []int{21, 22, 24} {
		if !hasAnyFlag(by[pid].Flags, FlagStaleSubtool) {
			t.Fatalf("pid %d (%s) must have STALE_SUBTOOL: flags=%v", pid, by[pid].Name, by[pid].Flags)
		}
	}
}

func TestApplyCPUStallProbe(t *testing.T) {
	first := []ProcessInfo{
		{PID: 10, Name: "rg", AgeSec: 500, CPUSec: 1.000, Start: "s1", Flags: []string{FlagStaleSubtool}},
		{PID: 11, Name: "go", AgeSec: 500, CPUSec: 10.000, Start: "s1", Flags: []string{FlagHungBuildOrTest}},
		{PID: 12, Name: "rg", AgeSec: 500, CPUSec: 1.000, Start: "s1", Flags: []string{FlagStaleSubtool}},
		{PID: 13, Name: "rg", AgeSec: 60, CPUSec: 1.000, Start: "s1", Flags: []string{FlagStaleSubtool}},
		{PID: 14, Name: "fak", AgeSec: 500, CPUSec: 1.000, Start: "s1", Protected: true, Flags: []string{FlagStaleSubtool}},
		{PID: 15, Name: "worker", AgeSec: 500, CPUSec: 1.000, Start: "s1", Flags: []string{}},
	}
	second := []ProcessInfo{
		{PID: 10, CPUSec: 1.002, Start: "s1"},
		{PID: 11, CPUSec: 10.500, Start: "s1"},
		{PID: 12, CPUSec: 1.000, Start: "s2-reused"},
		{PID: 13, CPUSec: 1.000, Start: "s1"},
		{PID: 14, CPUSec: 1.000, Start: "s1"},
		{PID: 15, CPUSec: 1.000, Start: "s1"},
	}

	got := ApplyCPUStallProbe(first, second, 500*time.Millisecond, 300)
	by := indexByPID(got)

	if !hasAnyFlag(by[10].Flags, FlagStalledCPU) {
		t.Fatalf("pid 10 with delta <= 0.005 must get STALLED_CPU: %v", by[10].Flags)
	}
	for _, pid := range []int{11, 12, 13, 14, 15} {
		if hasAnyFlag(by[pid].Flags, FlagStalledCPU) {
			t.Fatalf("pid %d must NOT get STALLED_CPU: %v", pid, by[pid].Flags)
		}
	}
}

func TestBuildSuspectsTreeCollapseAndScope(t *testing.T) {
	procs := []ProcessInfo{
		{PID: 100, PPID: 1, Name: "fak", AgeSec: 100, Start: "2026-12-01T00:00:00Z"},
		{PID: 200, PPID: 9999, Name: "pwsh", Cmdline: "pwsh -NoProfile", AgeSec: 1200, CPUSec: 0.5, WSMB: 100, Start: "2026-12-01T00:01:00Z", Flags: []string{FlagOrphan, FlagStalledCPU}},
		{PID: 201, PPID: 200, Name: "rg", Cmdline: "rg needle C:\\work\\ticket-42", AgeSec: 1100, CPUSec: 0.1, WSMB: 200, Start: "2026-12-01T00:02:00Z", Flags: []string{FlagStaleSubtool}},
		{PID: 202, PPID: 200, Name: "conhost", Cmdline: "conhost.exe", AgeSec: 1100, CPUSec: 0.0, WSMB: 50, Start: "2026-12-01T00:02:00Z", Protected: true, ProtectedReason: RefusalProtectedSystem},
		{PID: 300, PPID: 9999, Name: "bash", Cmdline: "bash -c idle", AgeSec: 400, CPUSec: 0.1, WSMB: 40, Flags: []string{FlagIdleShell}},
	}
	// Classify first so protection/flags/relations are realistic, then preserve pre-marked STALLED_CPU.
	classified := Classify(procs, ClassifyOptions{CallerPID: 100, MinAgeSec: 300, HasMinAgeSec: true, Platform: "linux"})
	// Mark 202 protected manually to verify protected descendants are excluded from TreeCount/TreeWSMB.
	for i := range classified {
		if classified[i].PID == 202 {
			classified[i].Protected = true
			classified[i].ProtectedReason = RefusalProtectedSystem
		}
	}

	suspects := BuildSuspects(classified, SuspectOptions{Match: "ticket-42"})
	if len(suspects) != 2 {
		t.Fatalf("expected 2 root suspects (201 collapsed under 200), got %d: %+v", len(suspects), suspects)
	}
	top := suspects[0]
	if top.Process.PID != 200 {
		t.Fatalf("expected pid 200 as top suspect, got %d", top.Process.PID)
	}
	if top.TreeCount != 2 || top.TreeWSMB != 300 {
		t.Fatalf("unexpected tree stats for pid 200: count=%d ws=%d, want 2/300", top.TreeCount, top.TreeWSMB)
	}
	if !top.ScopeMatched || top.Severity != "high" {
		t.Fatalf("expected scope_matched=true and severity=high, got %+v", top)
	}
	if !strings.Contains(top.ReapCommand, "--pid 200 --expected-start 2026-12-01T00:01:00Z") {
		t.Fatalf("unexpected ReapCommand: %q", top.ReapCommand)
	}

	// Verify MatchOnly filters out unmatched pid 300.
	only := BuildSuspects(classified, SuspectOptions{Match: "ticket-42", MatchOnly: true})
	if len(only) != 1 || only[0].Process.PID != 200 {
		t.Fatalf("MatchOnly unexpected: %+v", only)
	}

	// Verify TriageReport.SuggestedActions preserves --match.
	rep := BuildTriage(classified, EvaluateHostPressure(64*1024, 48*1024, 0, 0), TriageOptions{
		Classify: ClassifyOptions{CallerPID: 100, MinAgeSec: 300, HasMinAgeSec: true, Platform: "linux"},
		Match:    "ticket-42",
	})
	if len(rep.Suspects) == 0 {
		t.Fatalf("expected non-empty Suspects in TriageReport")
	}
	var sawStop, sawAllSafe bool
	for _, a := range rep.SuggestedActions {
		if a.Verb == "stop" && strings.Contains(a.Command, "--expected-start 2026-12-01T00:01:00Z") {
			sawStop = true
		}
		if a.Verb == "reap" && strings.Contains(a.Command, "--class all-safe --apply") && strings.Contains(a.Command, `--match "ticket-42"`) {
			sawAllSafe = true
		}
	}
	if !sawStop || !sawAllSafe {
		t.Fatalf("missing expected SuggestedActions: %+v", rep.SuggestedActions)
	}
}

func TestReapStaleSubtoolsStalledMatchProbeAndTreeDedup(t *testing.T) {
	firstProcs := []ProcessInfo{
		{PID: 100, PPID: 1, Name: "fak", AgeSec: 10, Start: "s0"},
		{PID: 200, PPID: 9999, Name: "git", Cmdline: "git fetch ticket-99", AgeSec: 600, CPUSec: 0.1, WSMB: 100, Start: "s1"},
		{PID: 201, PPID: 200, Name: "rg", Cmdline: "rg foo", AgeSec: 600, CPUSec: 0.1, WSMB: 400, Start: "s2"},
		{PID: 300, PPID: 9999, Name: "rg", Cmdline: "rg other-work", AgeSec: 600, CPUSec: 0.1, WSMB: 250, Start: "s3"},
	}
	secondProcs := []ProcessInfo{
		{PID: 200, CPUSec: 0.1, Start: "s1"},
		{PID: 201, CPUSec: 0.1, Start: "s2"},
		{PID: 300, CPUSec: 0.1, Start: "s3"},
	}
	alive := map[int]bool{100: true, 200: true, 201: true, 300: true}
	snapCount := 0
	var terminated []int
	ops := Ops{
		Snapshot: func(SnapshotOptions) ([]ProcessInfo, HostPressure, error) {
			snapCount++
			if snapCount == 1 {
				return firstProcs, HostPressure{}, nil
			}
			return secondProcs, HostPressure{}, nil
		},
		Alive:     func(pid int) bool { return alive[pid] },
		Interrupt: func(int) error { return nil },
		Terminate: func(pid int) error { terminated = append(terminated, pid); alive[pid] = false; return nil },
		Sleep:     func(time.Duration) {},
	}

	rep, err := ops.Reap(ReapOptions{
		CallerPID:     100,
		Classes:       []string{"stalled"},
		Match:         "ticket-99",
		ProbeInterval: 100 * time.Millisecond,
		MinAge:        5 * time.Minute,
		Apply:         true,
		Grace:         time.Millisecond,
	})
	if err != nil || !rep.OK {
		t.Fatalf("Reap failed: err=%v rep=%+v", err, rep)
	}
	if len(rep.Outcomes) != 1 || rep.Outcomes[0].PID != 200 {
		t.Fatalf("expected single tree-deduped outcome for root pid 200, got %+v", rep.Outcomes)
	}
	if rep.TotalReclaimedWSMB != 500 {
		t.Fatalf("expected TotalReclaimedWSMB=500 (no double count), got %d", rep.TotalReclaimedWSMB)
	}
	if len(terminated) != 2 || terminated[0] != 201 || terminated[1] != 200 {
		t.Fatalf("expected post-order kill [201 200], got %v", terminated)
	}
	if !alive[300] {
		t.Fatalf("unmatched pid 300 must remain alive")
	}
}
