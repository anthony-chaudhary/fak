package main

import (
	"bytes"
	"encoding/json"
	"strings"
	"testing"
	"time"

	"github.com/anthony-chaudhary/fak/pkg/procctl"
)

func withProcctlSeams(t *testing.T, procs []procctl.ProcessInfo) (*[]int, *[]int, *[]int) {
	t.Helper()
	prevTriage, prevTree, prevOps := procctlTriageFn, procctlTreeFn, procctlOpsFn
	t.Cleanup(func() {
		procctlTriageFn = prevTriage
		procctlTreeFn = prevTree
		procctlOpsFn = prevOps
	})

	alive := map[int]bool{}
	for _, p := range procs {
		alive[p.PID] = true
	}
	var terminated, suspended, resumed []int
	host := procctl.EvaluateHostPressure(64*1024, 24*1024, 30*1024, 80*1024)

	procctlTriageFn = func(opts procctl.TriageOptions) (procctl.TriageReport, error) {
		if opts.Classify.CallerPID <= 0 {
			opts.Classify.CallerPID = 100
		}
		return procctl.BuildTriage(procs, host, opts), nil
	}
	procctlTreeFn = func(opts procctl.TreeOptions) (procctl.TreeReport, error) {
		caller := opts.CallerPID
		if caller <= 0 {
			caller = 100
		}
		return procctl.BuildTree(procs, opts.RootPID, caller), nil
	}
	procctlOpsFn = func() procctl.Ops {
		return procctl.Ops{
			Snapshot: func(procctl.SnapshotOptions) ([]procctl.ProcessInfo, procctl.HostPressure, error) {
				return procs, host, nil
			},
			Alive:       func(pid int) bool { return alive[pid] },
			Interrupt:   func(int) error { return nil },
			Terminate:   func(pid int) error { terminated = append(terminated, pid); alive[pid] = false; return nil },
			Suspend:     func(pid int) error { suspended = append(suspended, pid); return nil },
			Resume:      func(pid int) error { resumed = append(resumed, pid); return nil },
			YieldMemory: func(int) error { return nil },
			Sleep:       func(time.Duration) {},
		}
	}
	return &terminated, &suspended, &resumed
}

func TestProcessGuardTriageAndTreeCLI(t *testing.T) {
	procs := []procctl.ProcessInfo{
		{PID: 100, PPID: 1, Name: "fak", Start: "2026-12-01T00:00:00Z"},
		{PID: 200, PPID: 100, Name: "worker", WSMB: 5000, Threads: 2500, Start: "2026-12-01T00:01:00Z"},
	}
	withProcctlSeams(t, procs)

	var stdout, stderr bytes.Buffer
	rc := runProcessGuard(&stdout, &stderr, []string{"triage", "--json"})
	if rc != 0 {
		t.Fatalf("triage --json rc=%d stderr=%s", rc, stderr.String())
	}
	var tri procctl.TriageReport
	if err := json.Unmarshal(stdout.Bytes(), &tri); err != nil {
		t.Fatalf("unmarshal triage: %v\n%s", err, stdout.String())
	}
	if tri.Schema != procctl.SchemaTriage || len(tri.Runaways) != 1 || tri.Runaways[0].PID != 200 {
		t.Fatalf("unexpected triage report: %+v", tri)
	}

	stdout.Reset()
	stderr.Reset()
	rc = runProcessGuard(&stdout, &stderr, []string{"tree", "--pid", "100", "--json"})
	if rc != 0 {
		t.Fatalf("tree --json rc=%d stderr=%s", rc, stderr.String())
	}
	var tr procctl.TreeReport
	if err := json.Unmarshal(stdout.Bytes(), &tr); err != nil {
		t.Fatalf("unmarshal tree: %v\n%s", err, stdout.String())
	}
	if tr.Schema != procctl.SchemaTree || tr.TotalNodes != 2 {
		t.Fatalf("unexpected tree report: %+v", tr)
	}
}

func TestProcessGuardStopFreezeThawReapCLI(t *testing.T) {
	procs := []procctl.ProcessInfo{
		{PID: 100, PPID: 1, Name: "fak", AgeSec: 1000, Start: "2026-12-01T00:00:00Z"},
		{PID: 201, PPID: 9999, Name: "orphan", AgeSec: 900, WSMB: 512, Start: "2026-12-01T00:01:00Z"},
		{PID: 202, PPID: 1, Name: "worker", AgeSec: 900, WSMB: 1024, Start: "2026-12-01T00:01:00Z"},
	}
	terminated, suspended, resumed := withProcctlSeams(t, procs)

	var stdout, stderr bytes.Buffer
	rc := runProcessGuard(&stdout, &stderr, []string{"freeze", "--json", "202"})
	if rc != 0 || len(*suspended) != 1 || (*suspended)[0] != 202 {
		t.Fatalf("freeze rc=%d susp=%v stderr=%s", rc, *suspended, stderr.String())
	}

	stdout.Reset()
	rc = runProcessGuard(&stdout, &stderr, []string{"thaw", "--pid", "202", "--json"})
	if rc != 0 || len(*resumed) != 1 || (*resumed)[0] != 202 {
		t.Fatalf("thaw rc=%d res=%v stderr=%s", rc, *resumed, stderr.String())
	}

	stdout.Reset()
	rc = runProcessGuard(&stdout, &stderr, []string{"reap", "--class", "orphans", "--json"})
	if rc != 0 || len(*terminated) != 0 {
		t.Fatalf("reap without --apply must dry-run: rc=%d term=%v", rc, *terminated)
	}

	stdout.Reset()
	rc = runProcessGuard(&stdout, &stderr, []string{"stop", "202", "--pid", "201", "--grace", "1ms", "--json"})
	if rc != 0 || len(*terminated) != 2 {
		t.Fatalf("stop positional+--pid rc=%d term=%v out=%s err=%s", rc, *terminated, stdout.String(), stderr.String())
	}

	stdout.Reset()
	stderr.Reset()
	if rc := runProcessGuard(&stdout, &stderr, []string{"stop"}); rc != 2 {
		t.Fatalf("stop without pids must exit 2, got %d", rc)
	}
	if rc := runProcessGuard(&stdout, &stderr, []string{"bogus"}); rc != 2 {
		t.Fatalf("unknown mode must exit 2, got %d", rc)
	}
}

func TestProcessGuardSuspectsAndTriageOptionsCLI(t *testing.T) {
	procs := []procctl.ProcessInfo{
		{PID: 100, PPID: 1, Name: "fak", AgeSec: 1000, Start: "2026-12-01T00:00:00Z"},
		{PID: 201, PPID: 9999, Name: "go.exe", Cmdline: "go test ./...", AgeSec: 900, WSMB: 512, Start: "2026-12-01T00:01:00Z"},
		{PID: 202, PPID: 9999, Name: "python.exe", Cmdline: "python worker.py", AgeSec: 900, WSMB: 128, Start: "2026-12-01T00:01:00Z"},
	}
	withProcctlSeams(t, procs)

	origTriage := procctlTriageFn
	var gotOpts []procctl.TriageOptions
	procctlTriageFn = func(opts procctl.TriageOptions) (procctl.TriageReport, error) {
		gotOpts = append(gotOpts, opts)
		return origTriage(opts)
	}

	var stdout, stderr bytes.Buffer
	rc := runProcessGuard(&stdout, &stderr, []string{"suspects", "--match", "go test", "--min-age", "2m", "--probe", "50ms", "--top", "5", "--json"})
	if rc != 0 {
		t.Fatalf("suspects --json rc=%d stderr=%s", rc, stderr.String())
	}
	var tri procctl.TriageReport
	if err := json.Unmarshal(stdout.Bytes(), &tri); err != nil {
		t.Fatalf("unmarshal suspects: %v", err)
	}
	if len(tri.Suspects) != 1 || tri.Suspects[0].Process.PID != 201 {
		t.Fatalf("expected only pid 201 in matched suspects, got %+v", tri.Suspects)
	}
	if len(gotOpts) != 1 || !gotOpts[0].MatchOnly || gotOpts[0].Match != "go test" ||
		gotOpts[0].ProbeInterval != 50*time.Millisecond || gotOpts[0].TopN != 5 ||
		!gotOpts[0].Classify.HasMinAgeSec || gotOpts[0].Classify.MinAgeSec != 120 {
		t.Fatalf("unexpected triage opts: %+v", gotOpts)
	}

	stdout.Reset()
	stderr.Reset()
	rc = runProcessGuard(&stdout, &stderr, []string{"bad"})
	if rc != 0 || !strings.Contains(stdout.String(), "proc-suspects:") {
		t.Fatalf("bad mode rc=%d out=%s stderr=%s", rc, stdout.String(), stderr.String())
	}

	stdout.Reset()
	stderr.Reset()
	rc = runProcessGuard(&stdout, &stderr, []string{"triage", "--bad-only", "--min-age", "0s"})
	if rc != 0 || !strings.Contains(stdout.String(), "proc-suspects:") {
		t.Fatalf("triage --bad-only rc=%d out=%s stderr=%s", rc, stdout.String(), stderr.String())
	}

	stdout.Reset()
	stderr.Reset()
	rc = runProcessGuard(&stdout, &stderr, []string{"triage"})
	if rc != 0 {
		t.Fatalf("triage text rc=%d stderr=%s", rc, stderr.String())
	}
	out := stdout.String()
	hostIdx := strings.Index(out, "proc-triage: host=")
	suspIdx := strings.Index(out, "suspects:")
	if hostIdx < 0 || suspIdx < 0 || suspIdx < hostIdx {
		t.Fatalf("expected suspects section after host pressure in triage output:\n%s", out)
	}
}

func TestProcessGuardReapMatchAndProbeCLI(t *testing.T) {
	procs := []procctl.ProcessInfo{
		{PID: 100, PPID: 1, Name: "fak", AgeSec: 1000, Start: "2026-12-01T00:00:00Z"},
		{PID: 201, PPID: 9999, Name: "go.exe", Cmdline: "go test ./...", AgeSec: 900, WSMB: 512, Start: "2026-12-01T00:01:00Z"},
		{PID: 202, PPID: 9999, Name: "python.exe", Cmdline: "python worker.py", AgeSec: 900, WSMB: 128, Start: "2026-12-01T00:01:00Z"},
	}
	terminated, _, _ := withProcctlSeams(t, procs)

	var stdout, stderr bytes.Buffer
	rc := runProcessGuard(&stdout, &stderr, []string{"reap", "--class", "orphans", "--match", "go test", "--probe", "1ms", "--apply", "--grace", "1ms", "--json"})
	if rc != 0 {
		t.Fatalf("reap --match --apply rc=%d stderr=%s", rc, stderr.String())
	}
	if len(*terminated) != 1 || (*terminated)[0] != 201 {
		t.Fatalf("expected only matched pid 201 terminated, got %v", *terminated)
	}
}
