package procctl

import (
	"bufio"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"os/exec"
	"strconv"
	"strings"
	"testing"
	"time"

	"github.com/anthony-chaudhary/fak/pkg/procalive"
)

const helperRoleEnv = "FAK_PROCCTL_HELPER_ROLE"

func TestHelperSleepProcess(t *testing.T) {
	role := os.Getenv(helperRoleEnv)
	if role == "" {
		return
	}
	switch role {
	case "child":
		fmt.Println("CHILD_READY")
		<-time.After(5 * time.Minute)
	case "parent":
		cmd := exec.Command(os.Args[0], "-test.run=^TestHelperSleepProcess$")
		cmd.Env = append(os.Environ(), helperRoleEnv+"=child")
		stdout, err := cmd.StdoutPipe()
		if err != nil {
			os.Exit(2)
		}
		if err := cmd.Start(); err != nil {
			os.Exit(3)
		}
		sc := bufio.NewScanner(stdout)
		if !sc.Scan() || sc.Text() != "CHILD_READY" {
			_ = cmd.Process.Kill()
			os.Exit(4)
		}
		fmt.Printf("GRANDCHILD_PID:%d\n", cmd.Process.Pid)
		<-time.After(5 * time.Minute)
	}
}

func TestTruncateCmdline(t *testing.T) {
	long := strings.Repeat("a", 600)
	got := TruncateCmdline("  " + long + "  ")
	if len(got) != MaxCmdlineLen {
		t.Fatalf("len(got) = %d, want %d", len(got), MaxCmdlineLen)
	}
	utf := strings.Repeat("é", 300)
	gotUTF := TruncateCmdline(utf)
	if len(gotUTF) > MaxCmdlineLen {
		t.Fatalf("len(gotUTF) = %d > %d", len(gotUTF), MaxCmdlineLen)
	}
}

func TestEvaluateHostPressure(t *testing.T) {
	if hp := EvaluateHostPressure(0, 0, 0, 0); hp.Level != PressureUnknown {
		t.Fatalf("zero total = %q, want %q", hp.Level, PressureUnknown)
	}
	if hp := EvaluateHostPressure(64*1024, 15*1024, 0, 0); hp.Level != PressureCritical {
		t.Fatalf("<16GB avail = %q, want %q", hp.Level, PressureCritical)
	}
	if hp := EvaluateHostPressure(256*1024, 20*1024, 0, 0); hp.Level != PressureCritical {
		t.Fatalf(">90%% used = %q, want %q", hp.Level, PressureCritical)
	}
	if hp := EvaluateHostPressure(64*1024, 24*1024, 0, 0); hp.Level != PressureWarning {
		t.Fatalf("<32GB avail = %q, want %q", hp.Level, PressureWarning)
	}
	if hp := EvaluateHostPressure(256*1024, 40*1024, 0, 0); hp.Level != PressureWarning {
		t.Fatalf(">80%% used = %q, want %q", hp.Level, PressureWarning)
	}
	if hp := EvaluateHostPressure(128*1024, 80*1024, 0, 0); hp.Level != PressureOK {
		t.Fatalf("healthy = %q, want %q", hp.Level, PressureOK)
	}
}

func TestAncestorChainCycleAndStartTimeFence(t *testing.T) {
	byPID := map[int]ProcessInfo{
		10: {PID: 10, PPID: 9, Start: "2026-12-01T10:00:00Z"},
		9:  {PID: 9, PPID: 8, Start: "2026-12-01T09:00:00Z"},
		8:  {PID: 8, PPID: 7, Start: "2026-12-01T11:00:00Z"},
		7:  {PID: 7, PPID: 10, Start: "2026-12-01T08:00:00Z"},
	}
	got := AncestorChain(10, byPID)
	if len(got) != 2 || got[0] != 10 || got[1] != 9 {
		t.Fatalf("AncestorChain(10) = %v, want [10 9]", got)
	}

	cyclic := map[int]ProcessInfo{
		100: {PID: 100, PPID: 101},
		101: {PID: 101, PPID: 100},
	}
	gotCycle := AncestorChain(100, cyclic)
	if len(gotCycle) != 2 || gotCycle[0] != 100 || gotCycle[1] != 101 {
		t.Fatalf("AncestorChain(cyclic) = %v, want [100 101]", gotCycle)
	}
}

func TestClassifyProtectionAndFlags(t *testing.T) {
	procs := []ProcessInfo{
		{PID: 1, PPID: 0, Name: "systemd", Start: "2026-12-01T00:00:00Z"},
		{PID: 2, PPID: 0, Name: "kthreadd", Start: "2026-12-01T00:00:00Z"},
		{PID: 50, PPID: 1, Name: "pwsh", Start: "2026-12-01T01:00:00Z"},
		{PID: 100, PPID: 50, Name: "fak", Start: "2026-12-01T02:00:00Z"},
		{PID: 101, PPID: 100, Name: "go", Cmdline: "go test ./...", AgeSec: 600, Start: "2026-12-01T02:05:00Z"},
		{PID: 102, PPID: 100, Name: "stale-reused", Start: "2026-12-01T01:30:00Z"},
		{PID: 200, PPID: 1, Name: "language_server_windows_x64", Start: "2026-12-01T01:00:00Z"},
		{PID: 201, PPID: 1, Name: "antigravity", Start: "2026-12-01T01:00:00Z"},
		{PID: 300, PPID: 9999, Name: "claude", Cmdline: "claude -p task", WSMB: 5000, Threads: 2500, Handles: 12000, AgeSec: 700, Start: "2026-12-01T03:00:00Z"},
		{PID: 301, PPID: 1, Name: "bash", AgeSec: 600, Start: "2026-12-01T03:00:00Z"},
	}

	got := Classify(procs, ClassifyOptions{CallerPID: 100, Platform: "linux"})
	by := indexByPID(got)

	if by[100].Relation != RelationSelf || !by[100].Protected || by[100].ProtectedReason != RefusalProtectedAncestor {
		t.Fatalf("self wrong: %+v", by[100])
	}
	if by[50].Relation != RelationAncestor || !by[50].Protected || by[50].ProtectedReason != RefusalProtectedAncestor {
		t.Fatalf("ancestor wrong: %+v", by[50])
	}
	if by[1].Relation != RelationAncestor || !by[1].Protected || by[1].ProtectedReason != RefusalProtectedAncestor {
		t.Fatalf("root ancestor wrong: %+v", by[1])
	}
	if by[101].Relation != RelationDescendant || !hasAnyFlag(by[101].Flags, FlagHungBuildOrTest) {
		t.Fatalf("descendant build/test wrong: %+v", by[101])
	}
	if by[102].Relation == RelationDescendant {
		t.Fatalf("predating child 102 must not be descendant: %+v", by[102])
	}
	if !by[200].Protected || by[200].ProtectedReason != RefusalProtectedHostUI {
		t.Fatalf("language_server_ must be PROTECTED_HOST_UI: %+v", by[200])
	}
	if !by[201].Protected || by[201].ProtectedReason != RefusalProtectedHostUI {
		t.Fatalf("antigravity must be PROTECTED_HOST_UI: %+v", by[201])
	}
	p300 := by[300]
	for _, wantFlag := range []string{FlagHighRAM, FlagHighThreads, FlagHighHandles, FlagOrphan, FlagAgentProcess} {
		if !hasAnyFlag(p300.Flags, wantFlag) {
			t.Fatalf("pid 300 missing flag %s: %+v", wantFlag, p300.Flags)
		}
	}
	if p300.Relation != RelationRunaway {
		t.Fatalf("pid 300 relation = %q, want %q", p300.Relation, RelationRunaway)
	}
	if !hasAnyFlag(by[301].Flags, FlagIdleShell) || !hasAnyFlag(by[301].Flags, FlagOrphan) {
		t.Fatalf("pid 301 idle shell/orphan wrong: %+v", by[301])
	}
}

func TestBuildTriageAndTreeNonNilSlices(t *testing.T) {
	rep := BuildTriage(nil, EvaluateHostPressure(64*1024, 10*1024, 0, 0), TriageOptions{})
	raw, err := json.Marshal(rep)
	if err != nil {
		t.Fatal(err)
	}
	for _, field := range []string{`"protected_pids":[]`, `"top_by_ram":[]`, `"top_by_threads":[]`, `"descendants":[]`, `"orphans":[]`, `"runaways":[]`, `"suspects":[]`, `"suggested_actions":[]`} {
		if !strings.Contains(string(raw), field) {
			t.Fatalf("JSON missing non-nil empty slice %s:\n%s", field, raw)
		}
	}

	tree := BuildTree([]ProcessInfo{
		{PID: 10, PPID: 0, Name: "root", Start: "2026-12-01T00:00:00Z"},
		{PID: 11, PPID: 10, Name: "child", Start: "2026-12-01T00:01:00Z"},
		{PID: 12, PPID: 10, Name: "stale", Start: "2026-12-01T00:00:00Z"},
		{PID: 13, PPID: 11, Name: "grandchild", Start: "2026-12-01T00:02:00Z"},
	}, 10, 999)
	if tree.Schema != SchemaTree || tree.TotalNodes != 4 || len(tree.Roots) != 1 {
		t.Fatalf("unexpected tree: %+v", tree)
	}
	if len(tree.Roots[0].Children) != 2 || len(tree.Roots[0].Children[0].Children) != 1 {
		t.Fatalf("unexpected children: %+v", tree.Roots[0])
	}
}

func TestStopSafetyFencesAndPostOrder(t *testing.T) {
	procs := []ProcessInfo{
		{PID: 1, PPID: 0, Name: "systemd", Start: "2026-12-01T00:00:00Z"},
		{PID: 2, PPID: 0, Name: "kthreadd", Start: "2026-12-01T00:00:00Z"},
		{PID: 50, PPID: 1, Name: "pwsh", Start: "2026-12-01T01:00:00Z"},
		{PID: 100, PPID: 50, Name: "fak", Start: "2026-12-01T02:00:00Z"},
		{PID: 200, PPID: 1, Name: "antigravity", Start: "2026-12-01T01:00:00Z"},
		{PID: 300, PPID: 1, Name: "worker", WSMB: 600, Start: "2026-12-01T03:00:00Z"},
		{PID: 301, PPID: 300, Name: "subworker", WSMB: 400, Start: "2026-12-01T03:01:00Z"},
		{PID: 302, PPID: 300, Name: "stale-reused", WSMB: 100, Start: "2026-12-01T02:00:00Z"},
	}

	alive := map[int]bool{1: true, 2: true, 50: true, 100: true, 200: true, 300: true, 301: true, 302: true}
	var interrupted, terminated []int
	ops := Ops{
		Snapshot: func(SnapshotOptions) ([]ProcessInfo, HostPressure, error) {
			return procs, EvaluateHostPressure(64*1024, 32*1024, 0, 0), nil
		},
		Alive: func(pid int) bool { return alive[pid] },
		Interrupt: func(pid int) error {
			interrupted = append(interrupted, pid)
			return nil
		},
		Terminate: func(pid int) error {
			terminated = append(terminated, pid)
			alive[pid] = false
			return nil
		},
		Sleep: func(time.Duration) {},
	}

	rep, err := ops.Stop([]TargetSpec{
		{PID: 100},
		{PID: 50},
		{PID: 2},
		{PID: 200},
		{PID: 300, ExpectedStart: "wrong-start"},
		{PID: 9999},
	}, StopOptions{CallerPID: 100, Tree: true, Grace: 10 * time.Millisecond})
	if err != nil {
		t.Fatal(err)
	}
	if rep.OK {
		t.Fatalf("expected OK=false when targets refused")
	}
	wantRefusals := []string{
		RefusalProtectedAncestor,
		RefusalProtectedAncestor,
		RefusalProtectedSystem,
		RefusalProtectedHostUI,
		RefusalStartTimeMismatch,
		RefusalNotFound,
	}
	for i, want := range wantRefusals {
		if rep.Outcomes[i].Refusal != want {
			t.Fatalf("outcome[%d] refusal = %q, want %q", i, rep.Outcomes[i].Refusal, want)
		}
	}
	if len(terminated) != 0 {
		t.Fatalf("refused targets must never terminate: %v", terminated)
	}

	repKill, err := ops.Stop([]TargetSpec{
		{PID: 300, ExpectedStart: "2026-12-01T03:00:00Z"},
	}, StopOptions{CallerPID: 100, Tree: true, Grace: 10 * time.Millisecond})
	if err != nil {
		t.Fatal(err)
	}
	if !repKill.OK || !repKill.Outcomes[0].VerifiedDead || repKill.TotalReclaimedWSMB != 1000 {
		t.Fatalf("unexpected tree stop outcome: %+v", repKill)
	}
	if len(terminated) != 2 || terminated[0] != 301 || terminated[1] != 300 {
		t.Fatalf("post-order termination = %v, want [301 300]", terminated)
	}
	if alive[302] != true {
		t.Fatalf("stale predating pid 302 should not be killed")
	}
}

func TestStopStillAliveAndAllowHostUI(t *testing.T) {
	procs := []ProcessInfo{
		{PID: 100, PPID: 1, Name: "fak", Start: "2026-12-01T02:00:00Z"},
		{PID: 200, PPID: 1, Name: "code", Start: "2026-12-01T02:00:00Z"},
		{PID: 300, PPID: 1, Name: "immortal", Start: "2026-12-01T02:00:00Z"},
	}
	alive := map[int]bool{100: true, 200: true, 300: true}
	ops := Ops{
		Snapshot:  func(SnapshotOptions) ([]ProcessInfo, HostPressure, error) { return procs, HostPressure{}, nil },
		Alive:     func(pid int) bool { return alive[pid] },
		Interrupt: func(int) error { return nil },
		Terminate: func(pid int) error {
			if pid == 200 {
				alive[200] = false
				return nil
			}
			return errors.New("access denied")
		},
		Sleep: func(time.Duration) {},
	}
	repUI, err := ops.Stop([]TargetSpec{{PID: 200}}, StopOptions{CallerPID: 100, AllowHostUI: true})
	if err != nil || !repUI.OK {
		t.Fatalf("AllowHostUI stop failed: err=%v rep=%+v", err, repUI)
	}
	repImmortal, err := ops.Stop([]TargetSpec{{PID: 300}}, StopOptions{CallerPID: 100})
	if err != nil || repImmortal.OK || repImmortal.Outcomes[0].Refusal != RefusalStillAlive {
		t.Fatalf("expected STILL_ALIVE refusal: err=%v rep=%+v", err, repImmortal)
	}
}

func TestFreezeThawAndReap(t *testing.T) {
	procs := []ProcessInfo{
		{PID: 100, PPID: 1, Name: "fak", AgeSec: 1000, Start: "2026-12-01T00:00:00Z"},
		{PID: 101, PPID: 100, Name: "child-worker", AgeSec: 1000, WSMB: 200, Start: "2026-12-01T00:01:00Z"},
		{PID: 200, PPID: 9999, Name: "orphan-old", AgeSec: 600, WSMB: 300, Start: "2026-12-01T00:01:00Z"},
		{PID: 201, PPID: 9999, Name: "orphan-young", AgeSec: 60, WSMB: 100, Start: "2026-12-01T00:09:00Z"},
		{PID: 202, PPID: 1, Name: "runaway-old", AgeSec: 600, WSMB: 5000, Start: "2026-12-01T00:01:00Z"},
	}
	alive := map[int]bool{100: true, 101: true, 200: true, 201: true, 202: true}
	var suspended, yielded, resumed, terminated []int
	ops := Ops{
		Snapshot:    func(SnapshotOptions) ([]ProcessInfo, HostPressure, error) { return procs, HostPressure{}, nil },
		Alive:       func(pid int) bool { return alive[pid] },
		Interrupt:   func(int) error { return nil },
		Terminate:   func(pid int) error { terminated = append(terminated, pid); alive[pid] = false; return nil },
		Suspend:     func(pid int) error { suspended = append(suspended, pid); return nil },
		Resume:      func(pid int) error { resumed = append(resumed, pid); return nil },
		YieldMemory: func(pid int) error { yielded = append(yielded, pid); return nil },
		Sleep:       func(time.Duration) {},
	}

	fRep, err := ops.Freeze([]TargetSpec{{PID: 202}}, FreezeOptions{CallerPID: 100, Yield: true})
	if err != nil || !fRep.OK || len(suspended) != 1 || suspended[0] != 202 || len(yielded) != 1 || yielded[0] != 202 {
		t.Fatalf("Freeze unexpected: err=%v rep=%+v susp=%v yield=%v", err, fRep, suspended, yielded)
	}
	tRep, err := ops.Thaw([]TargetSpec{{PID: 202}}, ThawOptions{CallerPID: 100})
	if err != nil || !tRep.OK || len(resumed) != 1 || resumed[0] != 202 {
		t.Fatalf("Thaw unexpected: err=%v rep=%+v res=%v", err, tRep, resumed)
	}

	dryRep, err := ops.Reap(ReapOptions{CallerPID: 100, Classes: []string{"all-safe"}, MinAge: 5 * time.Minute})
	if err != nil || !dryRep.DryRun || !dryRep.OK || len(terminated) != 0 {
		t.Fatalf("Reap default must be dry-run: err=%v rep=%+v term=%v", err, dryRep, terminated)
	}
	for _, o := range dryRep.Outcomes {
		if o.PID == 101 || o.PID == 201 {
			t.Fatalf("all-safe/MinAge must exclude descendant 101 and young 201: %+v", dryRep.Outcomes)
		}
	}

	budgetRep, err := ops.Reap(ReapOptions{
		CallerPID: 100,
		Classes:   []string{"all-safe"},
		Budget:    1,
		MinAge:    5 * time.Minute,
		Apply:     true,
		Grace:     time.Millisecond,
	})
	if err != nil || budgetRep.OK {
		t.Fatalf("Reap with budget=1 over 2 candidates must report BUDGET_EXCEEDED: err=%v rep=%+v", err, budgetRep)
	}
	if len(terminated) != 1 || terminated[0] != 202 {
		t.Fatalf("expected highest-RAM candidate 202 terminated, got %v", terminated)
	}
	if len(budgetRep.Outcomes) != 2 || budgetRep.Outcomes[1].Refusal != RefusalBudgetExceeded {
		t.Fatalf("expected second outcome BUDGET_EXCEEDED, got %+v", budgetRep.Outcomes)
	}
}

func TestLiveChildTreeTriageFreezeStop(t *testing.T) {
	cmd := exec.Command(os.Args[0], "-test.run=^TestHelperSleepProcess$")
	cmd.Env = append(os.Environ(), helperRoleEnv+"=parent")
	stdout, err := cmd.StdoutPipe()
	if err != nil {
		t.Fatalf("StdoutPipe: %v", err)
	}
	if err := cmd.Start(); err != nil {
		t.Fatalf("Start helper parent: %v", err)
	}
	childPID := cmd.Process.Pid
	var grandchildPID int
	// Reap the direct child as soon as it exits. A killed but unreaped child is
	// a zombie, and kill(pid, 0) reports zombies as alive, so Stop's verify-dead
	// poll would otherwise race the test's own Wait call.
	reaped := make(chan struct{})
	go func() { _ = cmd.Wait(); close(reaped) }()
	t.Cleanup(func() {
		if grandchildPID > 0 && procalive.Alive(grandchildPID) {
			_ = terminateProcess(grandchildPID)
		}
		if cmd.Process != nil {
			_ = cmd.Process.Kill()
		}
		select {
		case <-reaped:
		case <-time.After(10 * time.Second):
			t.Errorf("helper parent pid %d not reaped within 10s", childPID)
		}
	})

	lineCh := make(chan string, 1)
	go func() {
		sc := bufio.NewScanner(stdout)
		if sc.Scan() {
			lineCh <- sc.Text()
		} else {
			lineCh <- ""
		}
	}()

	var line string
	select {
	case line = <-lineCh:
	case <-time.After(10 * time.Second):
		t.Fatal("timed out waiting for helper grandchild PID")
	}
	if !strings.HasPrefix(line, "GRANDCHILD_PID:") {
		t.Fatalf("unexpected helper line: %q", line)
	}
	grandchildPID, err = strconv.Atoi(strings.TrimPrefix(line, "GRANDCHILD_PID:"))
	if err != nil || grandchildPID <= 0 {
		t.Fatalf("invalid grandchild pid from %q: %v", line, err)
	}

	tri, err := Triage(TriageOptions{TopN: 15})
	if err != nil {
		t.Fatalf("Triage: %v", err)
	}
	descSeen := map[int]bool{}
	for _, d := range tri.Descendants {
		descSeen[d.PID] = true
	}
	if !descSeen[childPID] || !descSeen[grandchildPID] {
		snap, _, _ := Snapshot(SnapshotOptions{IncludeCmdline: true})
		var relevant []ProcessInfo
		for _, p := range snap {
			if p.PID == os.Getpid() || p.PID == childPID || p.PID == grandchildPID {
				relevant = append(relevant, p)
			}
		}
		t.Fatalf("Triage Descendants missing child=%d or grandchild=%d: descendants=%+v relevant=%+v", childPID, grandchildPID, tri.Descendants, relevant)
	}
	protSeen := map[int]bool{}
	for _, pid := range tri.ProtectedPIDs {
		protSeen[pid] = true
	}
	if !protSeen[os.Getpid()] || (os.Getppid() > 0 && !protSeen[os.Getppid()]) {
		t.Fatalf("Triage ProtectedPIDs missing self=%d or ppid=%d", os.Getpid(), os.Getppid())
	}

	selfStop, err := Stop([]TargetSpec{{PID: os.Getpid()}}, StopOptions{Tree: true})
	if err != nil {
		t.Fatalf("Stop self err: %v", err)
	}
	if selfStop.OK || len(selfStop.Outcomes) != 1 || selfStop.Outcomes[0].Refusal != RefusalProtectedAncestor {
		t.Fatalf("Stop on self must refuse with PROTECTED_ANCESTOR: %+v", selfStop)
	}

	frz, err := Freeze([]TargetSpec{{PID: childPID}}, FreezeOptions{Tree: true, Yield: true})
	if err != nil || !frz.OK {
		t.Fatalf("Freeze live tree failed: err=%v rep=%+v", err, frz)
	}
	thw, err := Thaw([]TargetSpec{{PID: childPID}}, ThawOptions{Tree: true})
	if err != nil || !thw.OK {
		t.Fatalf("Thaw live tree failed: err=%v rep=%+v", err, thw)
	}

	stp, err := Stop([]TargetSpec{{PID: childPID}}, StopOptions{Tree: true, Grace: 50 * time.Millisecond})
	if err != nil {
		t.Fatalf("Stop live tree err: %v", err)
	}
	if !stp.OK || len(stp.Outcomes) != 1 || !stp.Outcomes[0].VerifiedDead {
		t.Fatalf("Stop live tree must succeed and verify dead: %+v", stp)
	}
	select {
	case <-reaped:
	case <-time.After(10 * time.Second):
		t.Fatalf("helper parent pid %d not reaped within 10s after Stop", childPID)
	}
	if procalive.Alive(childPID) || procalive.Alive(grandchildPID) {
		t.Fatalf("expected both child=%d and grandchild=%d dead after Stop(Tree:true)", childPID, grandchildPID)
	}
}

func BenchmarkBuildTriage(b *testing.B) {
	for _, n := range []int{100, 1000, 5000} {
		procs := make([]ProcessInfo, 0, n)
		for i := 1; i <= n; i++ {
			ppid := 1
			if i > 10 {
				ppid = i / 2
			}
			name := "worker"
			cmd := "worker --run"
			if i%25 == 0 {
				name = "claude"
				cmd = "claude -p task"
			} else if i%17 == 0 {
				name = "pwsh"
				cmd = "pwsh -NoProfile"
			}
			procs = append(procs, ProcessInfo{
				PID:     i,
				PPID:    ppid,
				Name:    name,
				Cmdline: cmd,
				Start:   "2026-12-01T00:00:00Z",
				AgeSec:  600,
				WSMB:    (i * 37) % 8192,
				Threads: (i * 13) % 3000,
				Handles: (i * 29) % 15000,
			})
		}
		host := EvaluateHostPressure(128*1024, 48*1024, 60*1024, 160*1024)
		opts := TriageOptions{TopN: 15, Classify: ClassifyOptions{CallerPID: 10}}

		b.Run(fmt.Sprintf("rows=%d", n), func(b *testing.B) {
			b.ReportAllocs()
			for i := 0; i < b.N; i++ {
				rep := BuildTriage(procs, host, opts)
				if rep.TotalProcesses != n {
					b.Fatalf("TotalProcesses = %d, want %d", rep.TotalProcesses, n)
				}
			}
		})
	}
}
