package gateway

import (
	"context"
	"encoding/json"
	"strings"
	"testing"
	"time"

	"github.com/anthony-chaudhary/fak/pkg/procctl"
)

func installProcHooks(t *testing.T, srv *Server, procs []procctl.ProcessInfo) (*[]int, *[]int, *[]int, *[]procctl.TriageOptions) {
	t.Helper()
	alive := make(map[int]bool, len(procs))
	for _, p := range procs {
		alive[p.PID] = true
	}
	var terminated, suspended, resumed []int
	var triageOpts []procctl.TriageOptions
	host := procctl.EvaluateHostPressure(64*1024, 24*1024, 30*1024, 80*1024)

	srv.setProcHooksForTest(
		func() procctl.Ops {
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
		},
		func(opts procctl.TriageOptions) (procctl.TriageReport, error) {
			triageOpts = append(triageOpts, opts)
			if opts.Classify.CallerPID <= 0 {
				opts.Classify.CallerPID = 100
			}
			return procctl.BuildTriage(procs, host, opts), nil
		},
		func(opts procctl.TreeOptions) (procctl.TreeReport, error) {
			caller := opts.CallerPID
			if caller <= 0 {
				caller = 100
			}
			return procctl.BuildTree(procs, opts.RootPID, caller), nil
		},
	)
	t.Cleanup(srv.clearProcHooksForTest)
	return &terminated, &suspended, &resumed, &triageOpts
}

func TestMCPProcToolsRegisteredAndDiscoverable(t *testing.T) {
	if bootstrapToolNames["fak_proc_triage"] || bootstrapToolNames["fak_proc_reap"] {
		t.Fatal("proc tools must stay out of bootstrapToolNames")
	}

	var triageDesc, reapDesc map[string]any
	for _, d := range toolDescriptors() {
		switch d["name"] {
		case "fak_proc_triage":
			triageDesc = d
		case "fak_proc_reap":
			reapDesc = d
		}
	}
	if triageDesc == nil || reapDesc == nil {
		t.Fatalf("missing proc tool descriptors: triage=%v reap=%v", triageDesc != nil, reapDesc != nil)
	}

	descText, _ := triageDesc["description"].(string)
	for _, kw := range []string{"process", "pid", "stale", "hung", "orphan", "zombie", "subtool", "runaway", "suspects", "triage", "tree"} {
		if !strings.Contains(strings.ToLower(descText), kw) {
			t.Errorf("fak_proc_triage description missing keyword %q", kw)
		}
	}

	triageAnn, _ := triageDesc["annotations"].(map[string]any)
	if triageAnn["readOnlyHint"] != true || triageAnn["idempotentHint"] != true || triageAnn["openWorldHint"] != false {
		t.Errorf("unexpected fak_proc_triage annotations: %+v", triageAnn)
	}

	reapAnn, _ := reapDesc["annotations"].(map[string]any)
	if reapAnn["readOnlyHint"] != false || reapAnn["destructiveHint"] != true || reapAnn["idempotentHint"] != false || reapAnn["openWorldHint"] != false {
		t.Errorf("unexpected fak_proc_reap annotations: %+v", reapAnn)
	}

	srv := newTestServer(t)
	search := callMCPTool[ToolsSearchResponse](t, srv, "fak_tools_search", map[string]any{
		"query":        "stale",
		"detail_level": "name",
	})
	found := false
	for _, tool := range search.Tools {
		if tool["name"] == "fak_proc_triage" {
			found = true
			break
		}
	}
	if !found {
		t.Fatalf("fak_tools_search(stale) did not return fak_proc_triage: %+v", search.Tools)
	}
}

func TestMCPProcTriageModes(t *testing.T) {
	srv := newTestServer(t)
	procs := []procctl.ProcessInfo{
		{PID: 100, PPID: 1, Name: "fak", AgeSec: 1000, Start: "2026-12-01T00:00:00Z"},
		{PID: 201, PPID: 9999, Name: "go.exe", Cmdline: "go test ./...", AgeSec: 900, WSMB: 512, Start: "2026-12-01T00:01:00Z"},
		{PID: 202, PPID: 9999, Name: "python.exe", Cmdline: "python worker.py", AgeSec: 900, WSMB: 128, Start: "2026-12-01T00:01:00Z"},
	}
	_, _, _, triageOpts := installProcHooks(t, srv, procs)

	suspects := callMCPTool[ProcSuspectsResponse](t, srv, "fak_proc_triage", map[string]any{
		"match":       "go test",
		"min_age_sec": 0,
		"probe_ms":    50,
		"top":         5,
	})
	if suspects.Schema != procSuspectsSchemaBrief || suspects.SuspectCount != 1 || suspects.Suspects[0].Process.PID != 201 {
		t.Fatalf("unexpected suspects response: %+v", suspects)
	}
	if len(*triageOpts) != 1 || !(*triageOpts)[0].MatchOnly || (*triageOpts)[0].ProbeInterval != 50*time.Millisecond || (*triageOpts)[0].TopN != 5 {
		t.Fatalf("unexpected triage opts: %+v", *triageOpts)
	}

	full := callMCPTool[procctl.TriageReport](t, srv, "fak_proc_triage", map[string]any{
		"mode": "triage",
	})
	if full.Schema != procctl.SchemaTriage || full.TotalProcesses != 3 {
		t.Fatalf("unexpected full triage report: %+v", full)
	}

	tree := callMCPTool[procctl.TreeReport](t, srv, "fak_proc_triage", map[string]any{
		"mode": "tree",
		"pid":  100,
	})
	if tree.Schema != procctl.SchemaTree || tree.RootPID != 100 || tree.TotalNodes != 1 {
		t.Fatalf("unexpected tree report: %+v", tree)
	}
}

func TestMCPProcReapDryRunDefaultAndApply(t *testing.T) {
	srv := newTestServer(t)
	procs := []procctl.ProcessInfo{
		{PID: 100, PPID: 1, Name: "fak", AgeSec: 1000, Start: "2026-12-01T00:00:00Z"},
		{PID: 201, PPID: 9999, Name: "go.exe", Cmdline: "go test ./...", AgeSec: 900, WSMB: 512, Start: "2026-12-01T00:01:00Z"},
		{PID: 202, PPID: 1, Name: "worker", AgeSec: 900, WSMB: 1024, Start: "2026-12-01T00:01:00Z"},
	}
	terminated, suspended, resumed, _ := installProcHooks(t, srv, procs)

	for _, args := range []map[string]any{
		{"action": "reap", "classes": []string{"orphans"}},
		{"action": "stop", "pids": []int{201}},
		{"action": "freeze", "pids": []int{202}},
		{"action": "thaw", "pids": []int{202}},
	} {
		rep := callMCPTool[procctl.ActionReport](t, srv, "fak_proc_reap", args)
		if !rep.DryRun {
			t.Fatalf("action %v must default to DryRun=true", args["action"])
		}
	}
	if len(*terminated) != 0 || len(*suspended) != 0 || len(*resumed) != 0 {
		t.Fatalf("dry-run enacted side effects: term=%v susp=%v res=%v", *terminated, *suspended, *resumed)
	}

	freezeRep := callMCPTool[procctl.ActionReport](t, srv, "fak_proc_reap", map[string]any{
		"action": "freeze",
		"pids":   []int{202},
		"apply":  true,
	})
	if freezeRep.DryRun || !freezeRep.OK || len(*suspended) != 1 || (*suspended)[0] != 202 {
		t.Fatalf("freeze apply failed: rep=%+v susp=%v", freezeRep, *suspended)
	}

	thawRep := callMCPTool[procctl.ActionReport](t, srv, "fak_proc_reap", map[string]any{
		"action": "thaw",
		"pids":   []int{202},
		"apply":  true,
	})
	if thawRep.DryRun || !thawRep.OK || len(*resumed) != 1 || (*resumed)[0] != 202 {
		t.Fatalf("thaw apply failed: rep=%+v res=%v", thawRep, *resumed)
	}

	reapRep := callMCPTool[procctl.ActionReport](t, srv, "fak_proc_reap", map[string]any{
		"action":      "reap",
		"classes":     []string{"orphans"},
		"match":       "go test",
		"min_age_sec": 0,
		"grace_ms":    0,
		"probe_ms":    1,
		"apply":       true,
	})
	if reapRep.DryRun || !reapRep.OK || len(*terminated) != 1 || (*terminated)[0] != 201 {
		t.Fatalf("reap apply failed: rep=%+v term=%v", reapRep, *terminated)
	}

	params, _ := json.Marshal(map[string]any{
		"name":      "fak_proc_reap",
		"arguments": map[string]any{"action": "stop"},
	})
	if _, rerr := srv.callTool(context.Background(), params); rerr == nil {
		t.Fatal("stop without pids/targets must return rpc error")
	}
}
