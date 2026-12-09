package agent

import (
	"context"
	"encoding/json"
	"os"
	"testing"
	"time"

	"github.com/anthony-chaudhary/fak/internal/abi"
	"github.com/anthony-chaudhary/fak/internal/kernel"
	"github.com/anthony-chaudhary/fak/internal/refutil"
	"github.com/anthony-chaudhary/fak/pkg/procctl"
)

func TestProcToolsArmDisarm(t *testing.T) {
	DisarmProcTools()
	if cat := ProcToolCatalog(); cat != nil {
		t.Fatalf("expected nil catalog when unarmed, got %v", cat)
	}
	if allow := procToolAllow(); allow != nil {
		t.Fatalf("expected nil allow when unarmed, got %v", allow)
	}
	if _, ok := procToolMeta(ToolFakProcTriage); ok {
		t.Fatalf("expected procToolMeta ok=false when unarmed")
	}

	gate := procToolGate{}
	if v := gate.Adjudicate(context.Background(), &abi.ToolCall{Tool: ToolFakProcTriage}); v.Kind != abi.VerdictDefer {
		t.Fatalf("expected VerdictDefer when unarmed, got %v", v.Kind)
	}

	cat, err := ArmProcTools(ProcToolsOptions{WorkspaceRoot: t.TempDir()})
	if err != nil {
		t.Fatalf("ArmProcTools: %v", err)
	}
	t.Cleanup(DisarmProcTools)

	if len(cat) != 2 || cat[0].Function.Name != ToolFakProcTriage || cat[1].Function.Name != ToolFakProcReap {
		t.Fatalf("unexpected catalog: %+v", cat)
	}
	allow := procToolAllow()
	if len(allow) != 2 || allow[0] != ToolFakProcTriage || allow[1] != ToolFakProcReap {
		t.Fatalf("unexpected allow: %v", allow)
	}

	triageMeta, ok := procToolMeta(ToolFakProcTriage)
	if !ok || triageMeta["readOnlyHint"] != "true" {
		t.Fatalf("unexpected triage meta: %v (ok=%v)", triageMeta, ok)
	}
	reapMeta, ok := procToolMeta(ToolFakProcReap)
	if !ok || reapMeta["readOnlyHint"] != "false" || reapMeta["destructive"] != "true" {
		t.Fatalf("unexpected reap meta: %v (ok=%v)", reapMeta, ok)
	}

	tc := &abi.ToolCall{Tool: ToolFakProcTriage}
	v := gate.Adjudicate(context.Background(), tc)
	if v.Kind != abi.VerdictAllow || v.By != RungNameProc || tc.Engine != EngineProc {
		t.Fatalf("gate = (%v, %q, engine=%q)", v.Kind, v.By, tc.Engine)
	}

	pol := configuredAgentPolicy()
	if !pol.Allow[ToolFakProcTriage] || !pol.Allow[ToolFakProcReap] {
		t.Fatalf("configuredAgentPolicy() missing proc tools in Allow: %+v", pol.Allow)
	}
}

func TestProcToolsKernelDispatchTriageAndReapDryRun(t *testing.T) {
	selfPID := os.Getpid()
	var terminated []int
	alive4242 := true
	mockOps := procctl.Ops{
		Snapshot: func(procctl.SnapshotOptions) ([]procctl.ProcessInfo, procctl.HostPressure, error) {
			return []procctl.ProcessInfo{
				{PID: selfPID, PPID: 1, Name: "fak.test", Start: "2026-12-08T00:00:00Z", AgeSec: 100},
				{PID: 4242, PPID: 999999, Name: "stale-worker", Cmdline: "go test ./...", Start: "2026-12-08T00:00:00Z", AgeSec: 600, WSMB: 120},
			}, procctl.HostPressure{Level: procctl.PressureOK}, nil
		},
		Alive:     func(pid int) bool { return pid == 4242 && alive4242 },
		Interrupt: func(pid int) error { return nil },
		Terminate: func(pid int) error {
			terminated = append(terminated, pid)
			if pid == 4242 {
				alive4242 = false
			}
			return nil
		},
		Suspend: func(pid int) error { return nil },
		Resume:  func(pid int) error { return nil },
		Sleep:   func(d time.Duration) {},
	}

	_, err := ArmProcTools(ProcToolsOptions{
		WorkspaceRoot: t.TempDir(),
		Ops:           &mockOps,
		TriageFn: func(opts procctl.TriageOptions) (procctl.TriageReport, error) {
			return procctl.TriageReport{
				Schema:         procctl.SchemaTriage,
				CallerPID:      selfPID,
				TotalProcesses: 2,
				Suspects: []procctl.Suspect{
					{
						Process:    procctl.ProcessInfo{PID: 4242, Name: "stale-worker"},
						Score:      90,
						Severity:   "high",
						Class:      "orphans",
						SafeToReap: true,
					},
				},
			}, nil
		},
		TreeFn: func(opts procctl.TreeOptions) (procctl.TreeReport, error) {
			return procctl.TreeReport{
				Schema:     procctl.SchemaTree,
				CallerPID:  selfPID,
				RootPID:    opts.RootPID,
				TotalNodes: 1,
			}, nil
		},
	})
	if err != nil {
		t.Fatalf("ArmProcTools: %v", err)
	}
	t.Cleanup(DisarmProcTools)

	Configure()
	t.Cleanup(func() {
		DisarmProcTools()
		Configure()
	})

	ctx := context.Background()
	k := kernel.New("localtools")

	callTool := func(tool string, args map[string]any) (*abi.Result, map[string]any) {
		t.Helper()
		raw, _ := json.Marshal(args)
		res, _ := k.Syscall(ctx, &abi.ToolCall{Tool: tool, Args: putBytes(ctx, raw)})
		var out map[string]any
		if err := json.Unmarshal(refutil.Bytes(ctx, res.Payload), &out); err != nil {
			t.Fatalf("unmarshal(%s): %v", tool, err)
		}
		return res, out
	}

	res, out := callTool(ToolFakProcTriage, map[string]any{"mode": "suspects"})
	if res.Status != abi.StatusOK {
		t.Fatalf("suspects status = %v, out=%v", res.Status, out)
	}
	if suspects, ok := out["suspects"].([]any); !ok || len(suspects) != 1 {
		t.Fatalf("expected 1 suspect, got %v", out["suspects"])
	}

	res, out = callTool(ToolFakProcTriage, map[string]any{"mode": "tree", "pid": 4242})
	if res.Status != abi.StatusOK || out["root_pid"] != float64(4242) {
		t.Fatalf("tree = (%v, %v)", res.Status, out)
	}

	res, out = callTool(ToolFakProcReap, map[string]any{"action": "reap", "classes": []string{"orphans"}, "min_age_sec": 0})
	if res.Status != abi.StatusOK || out["dry_run"] != true {
		t.Fatalf("default reap must dry-run: status=%v out=%v", res.Status, out)
	}
	if len(terminated) != 0 {
		t.Fatalf("dry-run must not terminate processes, got %v", terminated)
	}

	res, out = callTool(ToolFakProcReap, map[string]any{"action": "reap", "classes": []string{"orphans"}, "min_age_sec": 0, "grace_ms": 0, "apply": true})
	if res.Status != abi.StatusOK || out["dry_run"] != false {
		t.Fatalf("apply reap status=%v out=%v", res.Status, out)
	}
	if len(terminated) != 1 || terminated[0] != 4242 {
		t.Fatalf("expected pid 4242 terminated, got %v", terminated)
	}

	res, out = callTool(ToolFakProcReap, map[string]any{"action": "stop", "pids": []int{selfPID}, "apply": true})
	if res.Status != abi.StatusOK {
		t.Fatalf("stop protected status=%v out=%v", res.Status, out)
	}
	outcomes, _ := out["outcomes"].([]any)
	if len(outcomes) != 1 {
		t.Fatalf("expected 1 outcome, got %v", outcomes)
	}
	first, _ := outcomes[0].(map[string]any)
	if first["refusal"] != procctl.RefusalProtectedAncestor {
		t.Fatalf("expected %s refusal, got %v", procctl.RefusalProtectedAncestor, first)
	}

	res, out = callTool(ToolFakProcReap, map[string]any{"action": "stop"})
	if res.Status != abi.StatusError || out["error"] == nil {
		t.Fatalf("expected error for stop without pids/targets, got status=%v out=%v", res.Status, out)
	}
}

func TestShouldAutoPromoteProcTools(t *testing.T) {
	cases := []struct {
		name    string
		tool    string
		content string
		want    bool
	}{
		{"non_bash_ignored", "Read", "fatal: Unable to create .git/index.lock", false},
		{"bash_timed_out", "Bash", `{"ok":false,"timed_out":true}`, true},
		{"bash_lower_lingering", "bash", `{"ok":true,"lingering_pids":[1234]}`, true},
		{"bash_empty_lingering", "Bash", `{"ok":true,"lingering_pids":[]}`, false},
		{"bash_index_lock", "Bash", `fatal: Unable to create 'c:/repo/.git/index.lock': File exists.`, true},
		{"bash_file_in_use", "Bash", `The process cannot access the file because it is being used by another process.`, true},
		{"bash_addr_in_use", "Bash", `listen tcp :8080: bind: address already in use`, true},
		{"bash_eaddrinuse", "Bash", `Error: listen EADDRINUSE: address already in use :::3000`, true},
		{"bash_etxtbsy", "Bash", `fork/exec ./bin: ETXTBSY`, true},
		{"bash_normal", "Bash", `{"ok":true,"stdout":"all tests passed"}`, false},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			if got := shouldAutoPromoteProcTools(tc.tool, tc.content); got != tc.want {
				t.Fatalf("shouldAutoPromoteProcTools(%q, %q) = %v, want %v", tc.tool, tc.content, got, tc.want)
			}
		})
	}
}

func TestSettleToolResultContentForToolAutoPromotes(t *testing.T) {
	DisarmToolOutputBound()
	surface := NewProgressiveToolSurface([]ToolEntry{
		{Def: ToolDef{Type: "function", Function: ToolDefFunction{Name: "Bash"}}, Tier: TierHot},
		{Def: ToolDef{Type: "function", Function: ToolDefFunction{Name: ToolFakProcTriage}}, Tier: TierCold},
		{Def: ToolDef{Type: "function", Function: ToolDefFunction{Name: ToolFakProcReap}}, Tier: TierCold},
	}, map[string]bool{"Bash": true})

	r := &armRunner{progressive: surface}
	if len(r.activeTools()) != 1 {
		t.Fatalf("expected 1 hot tool before distress, got %d", len(r.activeTools()))
	}

	_ = r.settleToolResultContentForTool("Bash", `{"timed_out":true,"lingering_pids":[9876]}`)
	if !r.hasTool(ToolFakProcTriage) || !r.hasTool(ToolFakProcReap) {
		t.Fatalf("expected proc tools promoted after Bash distress, active=%v", r.activeTools())
	}
}
