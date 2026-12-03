package oci

import (
	"context"
	"errors"
	"math"
	"testing"
	"time"
)

type fakeMemOps struct {
	committedBytes int64
	committedErr   error

	oomKilledRSS int64
	oomKillOK    bool
	oomKillCalls int
	lastOOMLimit int64

	psProcs      []RunscPSProc
	psErr        error
	killedPIDs   []int
	sandboxPIDs  []int
	sandboxKills int
}

func (f *fakeMemOps) ReadCommittedBytes(context.Context) (int64, error) {
	return f.committedBytes, f.committedErr
}

func (f *fakeMemOps) ExecOOMKill(_ context.Context, _ string, limitKB int64) (int64, bool, error) {
	f.oomKillCalls++
	f.lastOOMLimit = limitKB
	return f.oomKilledRSS, f.oomKillOK, nil
}

func (f *fakeMemOps) RunscPS(context.Context, string) ([]RunscPSProc, error) {
	return f.psProcs, f.psErr
}

func (f *fakeMemOps) RunscKillPID(_ context.Context, _ string, pid int) error {
	f.killedPIDs = append(f.killedPIDs, pid)
	return nil
}

func (f *fakeMemOps) KillSandboxHostProcs(context.Context, string) ([]int, error) {
	f.sandboxKills++
	return f.sandboxPIDs, nil
}

func TestMemEnforceParseRunscPS(t *testing.T) {
	out := `UID       PID       PPID      PGID      C         STIME     TTY       TIME         CMD
0         1         0         1         0         12:00     ?         0s           /bin/sleep infinity
0         42        1         42        0         12:01     ?         1m2.5s       python3 -m alloc_bomb
0         43        1         43        0         12:01     ?         350ms        /bin/sh
`
	procs := ParseRunscPS(out)
	if len(procs) != 3 {
		t.Fatalf("ParseRunscPS len = %d, want 3", len(procs))
	}
	if procs[1].PID != 42 || procs[1].Cmd != "python3 -m alloc_bomb" {
		t.Fatalf("unexpected proc[1]: %+v", procs[1])
	}
	if procs[1].CPUSeconds != 62.5 {
		t.Fatalf("proc[1].CPUSeconds = %v, want 62.5", procs[1].CPUSeconds)
	}
	if math.Abs(procs[2].CPUSeconds-0.35) > 1e-9 {
		t.Fatalf("proc[2].CPUSeconds = %v, want 0.35", procs[2].CPUSeconds)
	}
	if got := ParseRunscCPUTime("100us"); math.Abs(got-1e-4) > 1e-12 {
		t.Fatalf("ParseRunscCPUTime(100us) = %v, want 1e-4", got)
	}
}

func TestMemEnforceSoftOOMKillAndWait(t *testing.T) {
	const mib = int64(1 << 20)
	ops := &fakeMemOps{
		committedBytes: 400 * mib,
		oomKilledRSS:   200 * mib,
		oomKillOK:      true,
	}
	now := time.Unix(1700000000, 0)
	enf := NewMemEnforcer(MemEnforceSpec{
		ID:              "sbx-1",
		ContainerID:     "cid-1",
		LimitBytes:      512 * mib,
		RestChargeBytes: 36 * mib,
	}, ops)
	enf.now = func() time.Time { return now }

	// Under limit (400 + 36 = 436 MiB <= 512 MiB).
	st := enf.Step(context.Background())
	if st.OOMKills != 0 || st.MemEnforcedBytes != 436*mib {
		t.Fatalf("under limit state = %+v", st)
	}

	// Over limit (500 + 36 = 536 MiB > 512 MiB): triggers OOM kill.
	ops.committedBytes = 500 * mib
	st = enf.Step(context.Background())
	if st.OOMKills != 1 || ops.oomKillCalls != 1 || st.MemEnforcedPeakBytes != 536*mib {
		t.Fatalf("first breach state = %+v, calls=%d", st, ops.oomKillCalls)
	}

	// During 2s post-kill wait before memory drops by victimRSS/2: no second kill.
	now = now.Add(500 * time.Millisecond)
	ops.committedBytes = 490 * mib // 526 MiB, still > 512 MiB and drop < 100 MiB
	st = enf.Step(context.Background())
	if ops.oomKillCalls != 1 {
		t.Fatalf("expected post-kill wait to suppress repeat kill, calls=%d", ops.oomKillCalls)
	}

	// After 2s wait expires: next breach triggers another OOM kill.
	now = now.Add(2 * time.Second)
	st = enf.Step(context.Background())
	if st.OOMKills != 2 || ops.oomKillCalls != 2 {
		t.Fatalf("after wait expiry state = %+v, calls=%d", st, ops.oomKillCalls)
	}
}

func TestMemEnforceHardBackstopAndSandboxKill(t *testing.T) {
	const mib = int64(1 << 20)
	const gib = int64(1 << 30)
	ops := &fakeMemOps{
		committedBytes: 1800 * mib, // +36 MiB = 1836 MiB > 1.5*512 + 1024 = 1792 MiB
		oomKillOK:      true,
		psProcs: []RunscPSProc{
			{PID: 1, CPUSeconds: 999, Cmd: "/bin/init"},
			{PID: 12, CPUSeconds: 1.5, Cmd: "worker"},
			{PID: 25, CPUSeconds: 42.0, Cmd: "runaway"},
		},
		sandboxPIDs: []int{9001, 9002},
	}
	now := time.Unix(1700000000, 0)
	enf := NewMemEnforcer(MemEnforceSpec{
		ID:              "sbx-hard",
		ContainerID:     "cid-hard",
		StateDir:        "/tmp/state",
		LimitBytes:      512 * mib,
		RestChargeBytes: 36 * mib,
	}, ops)
	enf.now = func() time.Time { return now }

	// First hard-line breach: picks busiest non-PID-1 process (PID 25).
	st := enf.Step(context.Background())
	if st.HardKills != 1 || len(ops.killedPIDs) != 1 || ops.killedPIDs[0] != 25 {
		t.Fatalf("expected hard kill of PID 25, state=%+v killed=%v", st, ops.killedPIDs)
	}

	// After 10s grace past hard line: whole-sandbox kill.
	now = now.Add(11 * time.Second)
	st = enf.Step(context.Background())
	if st.SandboxKills != 1 || st.SandboxKill == nil || len(st.SandboxKill.PIDs) != 2 {
		t.Fatalf("expected whole-sandbox kill after grace, state=%+v", st)
	}

	// Also verify immediate escalation when runsc ps fails.
	ops2 := &fakeMemOps{
		committedBytes: 2 * gib,
		psErr:          errors.New("runsc ps timed out"),
		sandboxPIDs:    []int{9999},
	}
	enf2 := NewMemEnforcer(MemEnforceSpec{
		ID:          "sbx-ps-fail",
		ContainerID: "cid-ps-fail",
		StateDir:    "/tmp/state2",
		LimitBytes:  512 * mib,
	}, ops2)
	st2 := enf2.Step(context.Background())
	if st2.SandboxKills != 1 {
		t.Fatalf("expected immediate sandbox kill when runsc ps fails, state=%+v", st2)
	}
}
