package oci

import (
	"context"
	"errors"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"sort"
	"strconv"
	"strings"
	"sync"
	"time"
)

const (
	// DefaultMemPollInterval is the polling cadence for rootless runsc memory enforcement.
	DefaultMemPollInterval = 50 * time.Millisecond

	// DefaultMemRestChargeBytes approximates baseline gVisor memory overhead at rest (36 MiB).
	DefaultMemRestChargeBytes int64 = 36 << 20

	// DefaultMemHardFactor is the multiplier on the declared limit for the backstop hard line.
	DefaultMemHardFactor = 1.5

	// DefaultMemHardExtraBytes is added on top of HardFactor*LimitBytes (1 GiB).
	DefaultMemHardExtraBytes int64 = 1 << 30

	// DefaultMemHardGrace is how long a sandbox may remain past the hard line before whole-sandbox kill.
	DefaultMemHardGrace = 10 * time.Second

	// DefaultMemKillWaitTimeout is the maximum wait for a killed process's RSS to drain before re-evaluating.
	DefaultMemKillWaitTimeout = 2 * time.Second
)

// OOMKillScript runs inside the sandbox via runsc exec to SIGKILL the highest-scoring
// non-PID-1 process (skipping oom_score_adj == -1000) so the sandbox stays alive.
const OOMKillScript = `L=$1; best=; bs=-1; bc=; br=0
for d in /proc/[0-9]*; do p=${d#/proc/}; [ "$p" = 1 ] && continue; [ "$p" = $$ ] && continue
  r=0; while read k v u; do [ "$k" = VmRSS: ] && r=$v; done 2>/dev/null < $d/status
  a=0; read a 2>/dev/null < $d/oom_score_adj; [ "$a" = -1000 ] && continue
  sc=$((r + a * L / 1000)); if [ "$sc" -gt "$bs" ]; then bs=$sc; best=$p; br=$r; read bc 2>/dev/null < $d/comm; fi
done
[ -n "$best" ] || { echo none; exit 3; }
kill -9 "$best" && echo "killed $best $br $bc"
`

// MemEnforceSpec configures a polled memory enforcer for a rootless runsc sandbox.
type MemEnforceSpec struct {
	ID              string
	ContainerID     string
	StateDir        string
	RunscBin        string
	RunscFlags      []string
	LimitBytes      int64
	RestChargeBytes int64
	PollInterval    time.Duration
	HardFactor      float64
	HardExtraBytes  int64
	HardGrace       time.Duration
}

// SandboxKillRecord captures a whole-sandbox host SIGKILL event.
type SandboxKillRecord struct {
	Timestamp float64 `json:"t"`
	UsedMB    int64   `json:"used_mb"`
	LimitMB   int64   `json:"limit_mb"`
	Why       string  `json:"why"`
	PIDs      []int   `json:"pids"`
}

// MemEnforceState tracks enforced usage, peak, and kill counts.
type MemEnforceState struct {
	MemEnforcedBytes     int64              `json:"mem_enforced_bytes"`
	MemEnforcedPeakBytes int64              `json:"mem_enforced_peak_bytes"`
	OOMKills             int                `json:"oom_kills"`
	HardKills            int                `json:"hard_kills"`
	SandboxKills         int                `json:"sandbox_kills"`
	SandboxKill          *SandboxKillRecord `json:"sandbox_kill,omitempty"`
}

// RunscPSProc represents one row parsed from `runsc ps`.
type RunscPSProc struct {
	PID        int
	TimeRaw    string
	CPUSeconds float64
	Cmd        string
}

// MemEnforceOps provides the OS/runsc operations needed by MemEnforcer.
type MemEnforceOps interface {
	ReadCommittedBytes(ctx context.Context) (int64, error)
	ExecOOMKill(ctx context.Context, cid string, limitKB int64) (victimRSSBytes int64, killed bool, err error)
	RunscPS(ctx context.Context, cid string) ([]RunscPSProc, error)
	RunscKillPID(ctx context.Context, cid string, pid int) error
	KillSandboxHostProcs(ctx context.Context, stateDir string) ([]int, error)
}

type killWaitState struct {
	at        time.Time
	usedBytes int64
	victimRSS int64
}

// MemEnforcer enforces a cgroup-free polled memory limit on a rootless runsc sandbox.
type MemEnforcer struct {
	mu        sync.Mutex
	spec      MemEnforceSpec
	ops       MemEnforceOps
	now       func() time.Time
	state     MemEnforceState
	wait      *killWaitState
	hardSince time.Time
	lastHard  time.Time
}

// NewMemEnforcer constructs a MemEnforcer with defaults applied for zero-valued fields.
func NewMemEnforcer(spec MemEnforceSpec, ops MemEnforceOps) *MemEnforcer {
	if spec.RestChargeBytes == 0 {
		spec.RestChargeBytes = DefaultMemRestChargeBytes
	}
	if spec.PollInterval <= 0 {
		spec.PollInterval = DefaultMemPollInterval
	}
	if spec.HardFactor <= 0 {
		spec.HardFactor = DefaultMemHardFactor
	}
	if spec.HardExtraBytes == 0 {
		spec.HardExtraBytes = DefaultMemHardExtraBytes
	}
	if spec.HardGrace <= 0 {
		spec.HardGrace = DefaultMemHardGrace
	}
	if ops == nil {
		ops = &execMemEnforceOps{spec: spec}
	}
	return &MemEnforcer{
		spec: spec,
		ops:  ops,
		now:  time.Now,
	}
}

// State returns a snapshot of the current enforcement state.
func (e *MemEnforcer) State() MemEnforceState {
	e.mu.Lock()
	defer e.mu.Unlock()
	return e.state
}

// Step performs one poll-and-enforce evaluation cycle.
func (e *MemEnforcer) Step(ctx context.Context) MemEnforceState {
	e.mu.Lock()
	defer e.mu.Unlock()

	if e.spec.LimitBytes <= 0 {
		return e.state
	}
	committed, err := e.ops.ReadCommittedBytes(ctx)
	if err != nil {
		return e.state
	}

	now := e.now()
	used := committed + e.spec.RestChargeBytes
	e.state.MemEnforcedBytes = used
	if used > e.state.MemEnforcedPeakBytes {
		e.state.MemEnforcedPeakBytes = used
	}

	limit := e.spec.LimitBytes
	hardLine := int64(float64(limit)*e.spec.HardFactor) + e.spec.HardExtraBytes

	if used <= hardLine {
		e.hardSince = time.Time{}
	} else {
		if e.hardSince.IsZero() {
			e.hardSince = now
		}
		if e.lastHard.IsZero() || now.Sub(e.lastHard) >= time.Second {
			e.lastHard = now
			if now.Sub(e.hardSince) >= e.spec.HardGrace {
				why := fmt.Sprintf("past %d MB for %.0f s whatever was killed",
					hardLine>>20, now.Sub(e.hardSince).Seconds())
				e.killSandboxLocked(ctx, used, limit, why, now)
				return e.state
			}
			e.hardKillLocked(ctx, used, limit, now)
		}
	}

	if used <= limit {
		e.wait = nil
		return e.state
	}

	if e.wait != nil {
		released := used <= e.wait.usedBytes-e.wait.victimRSS/2
		timedOut := now.Sub(e.wait.at) > DefaultMemKillWaitTimeout
		if !released && !timedOut {
			return e.state
		}
		e.wait = nil
	}

	victimRSS, killed, _ := e.ops.ExecOOMKill(ctx, e.spec.ContainerID, limit/1024)
	if killed {
		e.state.OOMKills++
	}
	e.wait = &killWaitState{
		at:        now,
		usedBytes: used,
		victimRSS: victimRSS,
	}
	return e.state
}

func (e *MemEnforcer) hardKillLocked(ctx context.Context, used, limit int64, now time.Time) {
	procs, err := e.ops.RunscPS(ctx, e.spec.ContainerID)
	var nonInit []RunscPSProc
	if err == nil {
		for _, p := range procs {
			if p.PID > 1 {
				nonInit = append(nonInit, p)
			}
		}
	}
	if len(nonInit) == 0 {
		why := "runsc ps named no process other than PID 1"
		if err != nil {
			why = fmt.Sprintf("runsc ps failed: %v", err)
		}
		e.killSandboxLocked(ctx, used, limit, why, now)
		return
	}
	best := nonInit[0]
	for _, p := range nonInit[1:] {
		if p.CPUSeconds > best.CPUSeconds || (p.CPUSeconds == best.CPUSeconds && p.PID > best.PID) {
			best = p
		}
	}
	if err := e.ops.RunscKillPID(ctx, e.spec.ContainerID, best.PID); err == nil {
		e.state.HardKills++
	}
}

func (e *MemEnforcer) killSandboxLocked(ctx context.Context, used, limit int64, why string, now time.Time) {
	pids, err := e.ops.KillSandboxHostProcs(ctx, e.spec.StateDir)
	if err != nil || len(pids) == 0 {
		return
	}
	e.state.SandboxKills++
	e.state.SandboxKill = &SandboxKillRecord{
		Timestamp: float64(now.UnixMilli()) / 1000.0,
		UsedMB:    used >> 20,
		LimitMB:   limit >> 20,
		Why:       why,
		PIDs:      pids,
	}
}

// Run polls and enforces the memory limit until ctx is canceled.
func (e *MemEnforcer) Run(ctx context.Context) MemEnforceState {
	ticker := time.NewTicker(e.spec.PollInterval)
	defer ticker.Stop()
	for {
		e.Step(ctx)
		select {
		case <-ctx.Done():
			return e.State()
		case <-ticker.C:
		}
	}
}

// ParseRunscPS parses the tabular output of `runsc ps` into RunscPSProc entries.
func ParseRunscPS(out string) []RunscPSProc {
	var procs []RunscPSProc
	for _, line := range strings.Split(out, "\n") {
		fields := strings.Fields(line)
		if len(fields) < 8 {
			continue
		}
		pid, err := strconv.Atoi(fields[1])
		if err != nil {
			continue
		}
		cmd := ""
		if len(fields) >= 9 {
			cmd = strings.Join(fields[8:], " ")
		}
		procs = append(procs, RunscPSProc{
			PID:        pid,
			TimeRaw:    fields[7],
			CPUSeconds: ParseRunscCPUTime(fields[7]),
			Cmd:        cmd,
		})
	}
	return procs
}

// ParseRunscCPUTime parses `runsc ps` TIME strings ("1m2.5s", "350ms", "0s") into seconds.
func ParseRunscCPUTime(s string) float64 {
	var total float64
	var num strings.Builder
	for i := 0; i < len(s); i++ {
		c := s[i]
		if (c >= '0' && c <= '9') || c == '.' {
			num.WriteByte(c)
			continue
		}
		unit := string(c)
		if i+1 < len(s) {
			two := s[i : i+2]
			if two == "ms" || two == "us" || two == "ns" {
				unit = two
				i++
			}
		} else if i+2 < len(s) && s[i:i+2] == "µ" && s[i+2] == 's' {
			unit = "us"
			i += 2
		}
		val, _ := strconv.ParseFloat(num.String(), 64)
		num.Reset()
		switch unit {
		case "h":
			total += val * 3600
		case "m":
			total += val * 60
		case "s":
			total += val
		case "ms":
			total += val * 1e-3
		case "us":
			total += val * 1e-6
		case "ns":
			total += val * 1e-9
		}
	}
	return total
}

type execMemEnforceOps struct {
	spec MemEnforceSpec
}

func (o *execMemEnforceOps) runscCmd(ctx context.Context, args ...string) *exec.Cmd {
	bin := o.spec.RunscBin
	if bin == "" {
		bin = ProviderName
	}
	full := make([]string, 0, len(o.spec.RunscFlags)+len(args))
	full = append(full, o.spec.RunscFlags...)
	full = append(full, args...)
	return exec.CommandContext(ctx, bin, full...)
}

func (o *execMemEnforceOps) ReadCommittedBytes(ctx context.Context) (int64, error) {
	return readRunscCommittedBytes(o.spec.StateDir)
}

func (o *execMemEnforceOps) ExecOOMKill(ctx context.Context, cid string, limitKB int64) (int64, bool, error) {
	cmd := o.runscCmd(ctx, "exec", "--cwd", "/", cid, "/bin/sh", "-c", OOMKillScript, "oom", strconv.FormatInt(limitKB, 10))
	out, err := cmd.CombinedOutput()
	for _, line := range strings.Split(string(out), "\n") {
		if strings.HasPrefix(line, "killed ") {
			fields := strings.Fields(line)
			var rssKB int64
			if len(fields) >= 3 {
				rssKB, _ = strconv.ParseInt(fields[2], 10, 64)
			}
			return rssKB * 1024, true, nil
		}
	}
	return 0, false, err
}

func (o *execMemEnforceOps) RunscPS(ctx context.Context, cid string) ([]RunscPSProc, error) {
	out, err := o.runscCmd(ctx, "ps", cid).Output()
	if err != nil {
		return nil, err
	}
	return ParseRunscPS(string(out)), nil
}

func (o *execMemEnforceOps) RunscKillPID(ctx context.Context, cid string, pid int) error {
	return o.runscCmd(ctx, "kill", "--pid", strconv.Itoa(pid), cid, "KILL").Run()
}

func (o *execMemEnforceOps) KillSandboxHostProcs(ctx context.Context, stateDir string) ([]int, error) {
	return killRunscHostProcs(stateDir)
}

func readRunscCommittedBytes(stateDir string) (int64, error) {
	if runtime.GOOS != "linux" {
		return 0, errors.New("memenforce: /proc polling requires linux")
	}
	sentryPID, err := findRunscSentryPID(stateDir)
	if err != nil {
		return 0, err
	}
	// Read resident RSS pages from /proc/<pid>/statm (field 1 is resident pages * 4096)
	// as a portable Linux fallback without platform-specific syscall.Stat_t.
	data, err := os.ReadFile(fmt.Sprintf("/proc/%d/statm", sentryPID))
	if err != nil {
		return 0, err
	}
	fields := strings.Fields(string(data))
	if len(fields) < 2 {
		return 0, fmt.Errorf("memenforce: unexpected statm format for pid %d", sentryPID)
	}
	pages, err := strconv.ParseInt(fields[1], 10, 64)
	if err != nil {
		return 0, err
	}
	return pages * int64(os.Getpagesize()), nil
}

func findRunscSentryPID(stateDir string) (int, error) {
	entries, err := os.ReadDir("/proc")
	if err != nil {
		return 0, err
	}
	tag := "--root=" + stateDir + " "
	for _, ent := range entries {
		pid, err := strconv.Atoi(ent.Name())
		if err != nil {
			continue
		}
		raw, err := os.ReadFile(filepath.Join("/proc", ent.Name(), "cmdline"))
		if err != nil {
			continue
		}
		cmd := strings.ReplaceAll(string(raw), "\x00", " ")
		if strings.HasPrefix(cmd, "runsc-sandbox") && strings.Contains(cmd+" ", tag) {
			return pid, nil
		}
	}
	return 0, fmt.Errorf("memenforce: runsc-sandbox not found for %s", stateDir)
}

func killRunscHostProcs(stateDir string) ([]int, error) {
	if runtime.GOOS != "linux" {
		return nil, errors.New("memenforce: host proc kill requires linux")
	}
	entries, err := os.ReadDir("/proc")
	if err != nil {
		return nil, err
	}
	tag := "--root=" + stateDir + " "
	var sentryPIDs, otherPIDs []int
	for _, ent := range entries {
		pid, err := strconv.Atoi(ent.Name())
		if err != nil {
			continue
		}
		raw, err := os.ReadFile(filepath.Join("/proc", ent.Name(), "cmdline"))
		if err != nil {
			continue
		}
		cmd := strings.ReplaceAll(string(raw), "\x00", " ")
		if !strings.Contains(cmd+" ", tag) {
			continue
		}
		if strings.HasPrefix(cmd, "runsc-sandbox") {
			sentryPIDs = append(sentryPIDs, pid)
		} else if strings.HasPrefix(cmd, "runsc-gofer") {
			otherPIDs = append(otherPIDs, pid)
		}
	}
	sort.Ints(sentryPIDs)
	sort.Ints(otherPIDs)
	targets := append(sentryPIDs, otherPIDs...)
	var killed []int
	for _, pid := range targets {
		if proc, err := os.FindProcess(pid); err == nil {
			if err := proc.Kill(); err == nil {
				killed = append(killed, pid)
			}
		}
	}
	return killed, nil
}
