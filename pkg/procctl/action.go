package procctl

import (
	"fmt"
	"os"
	"sort"
	"strings"
	"time"

	"github.com/anthony-chaudhary/fak/pkg/procalive"
)

// Ops holds injectable OS process-control primitives for hermetic testing and live execution.
type Ops struct {
	Snapshot    func(SnapshotOptions) ([]ProcessInfo, HostPressure, error)
	Alive       func(pid int) bool
	Interrupt   func(pid int) error
	Terminate   func(pid int) error
	Suspend     func(pid int) error
	Resume      func(pid int) error
	YieldMemory func(pid int) error
	Sleep       func(time.Duration)
}

// DefaultOps returns the live OS-backed Ops implementation.
func DefaultOps() Ops {
	return Ops{
		Snapshot:    Snapshot,
		Alive:       procalive.Alive,
		Interrupt:   interruptProcess,
		Terminate:   terminateProcess,
		Suspend:     suspendProcess,
		Resume:      resumeProcess,
		YieldMemory: yieldProcessMemory,
		Sleep:       time.Sleep,
	}
}

func (o Ops) withDefaults() Ops {
	def := DefaultOps()
	if o.Snapshot == nil {
		o.Snapshot = def.Snapshot
	}
	if o.Alive == nil {
		o.Alive = def.Alive
	}
	if o.Interrupt == nil {
		o.Interrupt = def.Interrupt
	}
	if o.Terminate == nil {
		o.Terminate = def.Terminate
	}
	if o.Suspend == nil {
		o.Suspend = def.Suspend
	}
	if o.Resume == nil {
		o.Resume = def.Resume
	}
	if o.YieldMemory == nil {
		o.YieldMemory = def.YieldMemory
	}
	if o.Sleep == nil {
		o.Sleep = def.Sleep
	}
	return o
}

// StopOptions configures Stop and StopByFilter.
type StopOptions struct {
	CallerPID   int
	Tree        bool
	Single      bool
	Grace       time.Duration
	DryRun      bool
	AllowHostUI bool
}

// DefaultStopOptions returns safe defaults with tree killing enabled and a 2s grace window.
func DefaultStopOptions() StopOptions {
	return StopOptions{
		Tree:  true,
		Grace: DefaultGrace,
	}
}

// FilterSpec selects processes for StopByFilter.
type FilterSpec struct {
	NameContains    string
	CmdlineContains string
	Flags           []string
	Relations       []string
	MinAgeSec       int
}

// FreezeOptions configures Freeze.
type FreezeOptions struct {
	CallerPID   int
	Tree        bool
	Yield       bool
	AllowHostUI bool
	DryRun      bool
}

// ThawOptions configures Thaw.
type ThawOptions struct {
	CallerPID int
	Tree      bool
	DryRun    bool
}

// ReapOptions configures Reap (DryRun is default unless Apply is true).
type ReapOptions struct {
	CallerPID     int
	Classes       []string
	Budget        int
	MinAge        time.Duration
	Apply         bool
	DryRun        bool
	AllowHostUI   bool
	Grace         time.Duration
	Match         string
	ProbeInterval time.Duration
}

// Stop safely terminates target processes (and optionally their start-time-fenced subtrees).
func Stop(targets []TargetSpec, opts StopOptions) (ActionReport, error) {
	return DefaultOps().Stop(targets, opts)
}

// StopByFilter matches non-protected processes by filter and passes them to Stop.
func StopByFilter(filter FilterSpec, opts StopOptions) (ActionReport, error) {
	return DefaultOps().StopByFilter(filter, opts)
}

// Freeze suspends target processes and optionally trims their working-set memory.
func Freeze(targets []TargetSpec, opts FreezeOptions) (ActionReport, error) {
	return DefaultOps().Freeze(targets, opts)
}

// Thaw resumes previously suspended target processes.
func Thaw(targets []TargetSpec, opts ThawOptions) (ActionReport, error) {
	return DefaultOps().Thaw(targets, opts)
}

// Reap discovers eligible processes by class and applies bounded safe termination.
func Reap(opts ReapOptions) (ActionReport, error) {
	return DefaultOps().Reap(opts)
}

// Stop safely terminates target processes using o.
func (o Ops) Stop(targets []TargetSpec, opts StopOptions) (ActionReport, error) {
	ops := o.withDefaults()
	treeMode := opts.Tree && !opts.Single
	if !opts.Tree && !opts.Single {
		treeMode = true
	}
	grace := opts.Grace
	if grace < 0 {
		grace = 0
	}
	callerPID := resolveCallerPID(opts.CallerPID)

	procs, hostBefore, err := ops.Snapshot(SnapshotOptions{IncludeCmdline: true})
	if err != nil {
		return ActionReport{}, err
	}
	classified := Classify(procs, ClassifyOptions{CallerPID: callerPID})
	byPID := indexByPID(classified)

	outcomes := make([]ActionOutcome, 0, len(targets))
	allOK := true
	totalReclaimed := 0

	for _, tgt := range targets {
		outcome := ops.stopOne(tgt, byPID, treeMode, grace, opts.DryRun, opts.AllowHostUI)
		if !outcome.OK {
			allOK = false
		}
		totalReclaimed += outcome.ReclaimedWSMB
		outcomes = append(outcomes, outcome)
	}

	hostAfter := hostBefore
	if !opts.DryRun && len(targets) > 0 {
		if _, ha, err := ops.Snapshot(SnapshotOptions{IncludeCmdline: false}); err == nil {
			hostAfter = ha
		}
	}

	return ActionReport{
		Schema:             SchemaAction,
		Timestamp:          time.Now().UTC().Format(time.RFC3339Nano),
		Action:             "stop",
		DryRun:             opts.DryRun,
		OK:                 allOK,
		HostBefore:         hostBefore,
		HostAfter:          hostAfter,
		Outcomes:           outcomes,
		TotalReclaimedWSMB: totalReclaimed,
	}, nil
}

// StopByFilter selects matching non-protected processes and terminates them via Stop.
func (o Ops) StopByFilter(filter FilterSpec, opts StopOptions) (ActionReport, error) {
	ops := o.withDefaults()
	callerPID := resolveCallerPID(opts.CallerPID)

	procs, hostBefore, err := ops.Snapshot(SnapshotOptions{IncludeCmdline: true})
	if err != nil {
		return ActionReport{}, err
	}
	classified := Classify(procs, ClassifyOptions{CallerPID: callerPID})

	targets := make([]TargetSpec, 0)
	for _, p := range classified {
		if p.Protected {
			if p.ProtectedReason != RefusalProtectedHostUI || !opts.AllowHostUI {
				continue
			}
		}
		if matchesFilter(p, filter) {
			targets = append(targets, TargetSpec{
				PID:           p.PID,
				ExpectedStart: p.Start,
				Name:          p.Name,
			})
		}
	}
	if len(targets) == 0 {
		return ActionReport{
			Schema:     SchemaAction,
			Timestamp:  time.Now().UTC().Format(time.RFC3339Nano),
			Action:     "stop",
			DryRun:     opts.DryRun,
			OK:         true,
			HostBefore: hostBefore,
			HostAfter:  hostBefore,
			Outcomes:   []ActionOutcome{},
		}, nil
	}
	return ops.Stop(targets, opts)
}

func (o Ops) stopOne(tgt TargetSpec, byPID map[int]ProcessInfo, tree bool, grace time.Duration, dryRun, allowHostUI bool) ActionOutcome {
	out := ActionOutcome{
		PID:          tgt.PID,
		Name:         tgt.Name,
		Action:       "stop",
		DryRun:       dryRun,
		AffectedPIDs: []int{},
	}
	if tgt.PID <= 0 {
		out.Refusal = RefusalNotFound
		out.Detail = "invalid pid"
		return out
	}
	proc, ok := byPID[tgt.PID]
	if !ok {
		out.Refusal = RefusalNotFound
		out.Detail = fmt.Sprintf("pid %d not present in snapshot", tgt.PID)
		return out
	}
	out.Name = proc.Name

	if refusal := checkFence(proc, tgt.ExpectedStart, allowHostUI); refusal != "" {
		out.Skipped = true
		out.Refusal = refusal
		out.Detail = fmt.Sprintf("refused by safety fence: %s", refusal)
		return out
	}

	killOrder := []int{}
	wsSum := proc.WSMB
	if tree {
		for _, dpid := range PostOrderDescendants(tgt.PID, byPID) {
			dp, dok := byPID[dpid]
			if !dok {
				continue
			}
			if checkFence(dp, "", allowHostUI) != "" {
				continue
			}
			killOrder = append(killOrder, dpid)
			wsSum += dp.WSMB
		}
	}
	killOrder = append(killOrder, tgt.PID)
	out.AffectedPIDs = killOrder

	if dryRun {
		out.OK = true
		out.Detail = fmt.Sprintf("dry-run: would stop %d process(es)", len(killOrder))
		return out
	}

	if grace > 0 {
		sentInterrupt := false
		for _, pid := range killOrder {
			if err := o.Interrupt(pid); err == nil {
				sentInterrupt = true
			}
		}
		if sentInterrupt {
			o.waitAllDead(killOrder, grace, 50*time.Millisecond)
		}
	}

	var termErrs []string
	for _, pid := range killOrder {
		if !o.Alive(pid) {
			continue
		}
		if err := o.Terminate(pid); err != nil && o.Alive(pid) {
			termErrs = append(termErrs, fmt.Sprintf("pid %d: %v", pid, err))
		}
	}

	if !o.waitAllDead(killOrder, 1*time.Second, 50*time.Millisecond) {
		out.OK = false
		out.VerifiedDead = false
		out.Refusal = RefusalStillAlive
		if len(termErrs) > 0 {
			out.Detail = strings.Join(termErrs, "; ")
		} else {
			out.Detail = fmt.Sprintf("target pid %d or descendant still alive after termination", tgt.PID)
		}
		return out
	}

	out.OK = true
	out.VerifiedDead = true
	out.ReclaimedWSMB = wsSum
	out.Detail = fmt.Sprintf("stopped and verified dead (%d process(es))", len(killOrder))
	return out
}

// Freeze suspends target processes and optionally trims their working-set memory.
func (o Ops) Freeze(targets []TargetSpec, opts FreezeOptions) (ActionReport, error) {
	ops := o.withDefaults()
	callerPID := resolveCallerPID(opts.CallerPID)

	procs, hostBefore, err := ops.Snapshot(SnapshotOptions{IncludeCmdline: true})
	if err != nil {
		return ActionReport{}, err
	}
	classified := Classify(procs, ClassifyOptions{CallerPID: callerPID})
	byPID := indexByPID(classified)

	outcomes := make([]ActionOutcome, 0, len(targets))
	allOK := true
	for _, tgt := range targets {
		outcome := ops.freezeOne(tgt, byPID, opts)
		if !outcome.OK {
			allOK = false
		}
		outcomes = append(outcomes, outcome)
	}

	hostAfter := hostBefore
	if !opts.DryRun && opts.Yield && len(targets) > 0 {
		if _, ha, err := ops.Snapshot(SnapshotOptions{IncludeCmdline: false}); err == nil {
			hostAfter = ha
		}
	}

	return ActionReport{
		Schema:     SchemaAction,
		Timestamp:  time.Now().UTC().Format(time.RFC3339Nano),
		Action:     "freeze",
		DryRun:     opts.DryRun,
		OK:         allOK,
		HostBefore: hostBefore,
		HostAfter:  hostAfter,
		Outcomes:   outcomes,
	}, nil
}

func (o Ops) freezeOne(tgt TargetSpec, byPID map[int]ProcessInfo, opts FreezeOptions) ActionOutcome {
	out := ActionOutcome{
		PID:          tgt.PID,
		Name:         tgt.Name,
		Action:       "freeze",
		DryRun:       opts.DryRun,
		AffectedPIDs: []int{},
	}
	if tgt.PID <= 0 {
		out.Refusal = RefusalNotFound
		out.Detail = "invalid pid"
		return out
	}
	proc, ok := byPID[tgt.PID]
	if !ok {
		out.Refusal = RefusalNotFound
		out.Detail = fmt.Sprintf("pid %d not present in snapshot", tgt.PID)
		return out
	}
	out.Name = proc.Name

	if refusal := checkFence(proc, tgt.ExpectedStart, opts.AllowHostUI); refusal != "" {
		out.Skipped = true
		out.Refusal = refusal
		out.Detail = fmt.Sprintf("refused by safety fence: %s", refusal)
		return out
	}

	affected := []int{}
	if opts.Tree {
		for _, dpid := range PostOrderDescendants(tgt.PID, byPID) {
			dp, dok := byPID[dpid]
			if !dok || checkFence(dp, "", opts.AllowHostUI) != "" {
				continue
			}
			affected = append(affected, dpid)
		}
	}
	affected = append(affected, tgt.PID)
	out.AffectedPIDs = affected

	if opts.DryRun {
		out.OK = true
		out.Detail = fmt.Sprintf("dry-run: would freeze %d process(es)", len(affected))
		return out
	}

	var errs []string
	for _, pid := range affected {
		if err := o.Suspend(pid); err != nil {
			errs = append(errs, fmt.Sprintf("suspend pid %d: %v", pid, err))
			continue
		}
		if opts.Yield && o.YieldMemory != nil {
			_ = o.YieldMemory(pid)
		}
	}
	if len(errs) > 0 {
		out.OK = false
		out.Detail = strings.Join(errs, "; ")
		return out
	}
	out.OK = true
	out.Detail = fmt.Sprintf("frozen %d process(es)", len(affected))
	return out
}

// Thaw resumes target processes.
func (o Ops) Thaw(targets []TargetSpec, opts ThawOptions) (ActionReport, error) {
	ops := o.withDefaults()
	callerPID := resolveCallerPID(opts.CallerPID)

	procs, hostBefore, err := ops.Snapshot(SnapshotOptions{IncludeCmdline: false})
	if err != nil {
		return ActionReport{}, err
	}
	classified := Classify(procs, ClassifyOptions{CallerPID: callerPID})
	byPID := indexByPID(classified)

	outcomes := make([]ActionOutcome, 0, len(targets))
	allOK := true
	for _, tgt := range targets {
		outcome := ops.thawOne(tgt, byPID, opts)
		if !outcome.OK {
			allOK = false
		}
		outcomes = append(outcomes, outcome)
	}

	return ActionReport{
		Schema:     SchemaAction,
		Timestamp:  time.Now().UTC().Format(time.RFC3339Nano),
		Action:     "thaw",
		DryRun:     opts.DryRun,
		OK:         allOK,
		HostBefore: hostBefore,
		HostAfter:  hostBefore,
		Outcomes:   outcomes,
	}, nil
}

func (o Ops) thawOne(tgt TargetSpec, byPID map[int]ProcessInfo, opts ThawOptions) ActionOutcome {
	out := ActionOutcome{
		PID:          tgt.PID,
		Name:         tgt.Name,
		Action:       "thaw",
		DryRun:       opts.DryRun,
		AffectedPIDs: []int{},
	}
	if tgt.PID <= 0 {
		out.Refusal = RefusalNotFound
		out.Detail = "invalid pid"
		return out
	}
	proc, ok := byPID[tgt.PID]
	if !ok {
		out.Refusal = RefusalNotFound
		out.Detail = fmt.Sprintf("pid %d not present in snapshot", tgt.PID)
		return out
	}
	out.Name = proc.Name

	if proc.ProtectedReason == RefusalProtectedSystem {
		out.Skipped = true
		out.Refusal = RefusalProtectedSystem
		out.Detail = "refused by safety fence: PROTECTED_SYSTEM"
		return out
	}
	if tgt.ExpectedStart != "" && proc.Start != tgt.ExpectedStart {
		out.Skipped = true
		out.Refusal = RefusalStartTimeMismatch
		out.Detail = fmt.Sprintf("start time mismatch: got %q want %q", proc.Start, tgt.ExpectedStart)
		return out
	}

	affected := []int{}
	if opts.Tree {
		for _, dpid := range PostOrderDescendants(tgt.PID, byPID) {
			dp, dok := byPID[dpid]
			if !dok || dp.ProtectedReason == RefusalProtectedSystem {
				continue
			}
			affected = append(affected, dpid)
		}
	}
	affected = append(affected, tgt.PID)
	out.AffectedPIDs = affected

	if opts.DryRun {
		out.OK = true
		out.Detail = fmt.Sprintf("dry-run: would thaw %d process(es)", len(affected))
		return out
	}

	var errs []string
	for _, pid := range affected {
		if err := o.Resume(pid); err != nil {
			errs = append(errs, fmt.Sprintf("resume pid %d: %v", pid, err))
		}
	}
	if len(errs) > 0 {
		out.OK = false
		out.Detail = strings.Join(errs, "; ")
		return out
	}
	out.OK = true
	out.Detail = fmt.Sprintf("thawed %d process(es)", len(affected))
	return out
}

// Reap selects non-protected processes matching requested classes and min-age, bounded by Budget.
func (o Ops) Reap(opts ReapOptions) (ActionReport, error) {
	ops := o.withDefaults()
	callerPID := resolveCallerPID(opts.CallerPID)
	dryRun := !opts.Apply || opts.DryRun
	budget := opts.Budget
	if budget <= 0 {
		budget = DefaultReapBudget
	}
	minAge := opts.MinAge
	if minAge == 0 {
		minAge = DefaultMinAge
	} else if minAge < 0 {
		minAge = 0
	}
	minAgeSec := int(minAge.Seconds())
	grace := opts.Grace
	if grace == 0 {
		grace = DefaultGrace
	} else if grace < 0 {
		grace = 0
	}

	classes := expandReapClasses(opts.Classes)

	procs, hostBefore, err := ops.Snapshot(SnapshotOptions{IncludeCmdline: true})
	if err != nil {
		return ActionReport{}, err
	}
	classified := Classify(procs, ClassifyOptions{
		CallerPID:    callerPID,
		MinAgeSec:    minAgeSec,
		HasMinAgeSec: true,
	})
	if opts.ProbeInterval > 0 {
		probe := opts.ProbeInterval
		if probe > MaxProbeInterval {
			probe = MaxProbeInterval
		}
		ops.Sleep(probe)
		if secondProcs, _, err2 := ops.Snapshot(SnapshotOptions{IncludeCmdline: false}); err2 == nil {
			classified = ApplyCPUStallProbe(classified, secondProcs, probe, minAgeSec)
		}
	}
	byPID := indexByPID(classified)
	children := buildChildPIDMap(byPID)
	matchLower := strings.ToLower(strings.TrimSpace(opts.Match))

	type reapCandidate struct {
		proc      ProcessInfo
		treeCount int
		treeWSMB  int
	}
	candidates := make([]reapCandidate, 0)
	for _, p := range classified {
		if p.Protected {
			if p.ProtectedReason != RefusalProtectedHostUI || !opts.AllowHostUI {
				continue
			}
		}
		if minAgeSec > 0 && p.AgeSec < minAgeSec {
			continue
		}
		if !matchesReapClass(p, classes) {
			continue
		}
		if matchLower != "" && !matchesScopeWithChildren(p, matchLower, byPID, children) {
			continue
		}
		tc, tw, _ := inspectSuspectTree(p, byPID, children, matchLower)
		candidates = append(candidates, reapCandidate{proc: p, treeCount: tc, treeWSMB: tw})
	}

	sort.Slice(candidates, func(i, j int) bool {
		if candidates[i].treeWSMB != candidates[j].treeWSMB {
			return candidates[i].treeWSMB > candidates[j].treeWSMB
		}
		if candidates[i].treeCount != candidates[j].treeCount {
			return candidates[i].treeCount > candidates[j].treeCount
		}
		return candidates[i].proc.PID < candidates[j].proc.PID
	})

	outcomes := make([]ActionOutcome, 0, len(candidates))
	allOK := true
	totalReclaimed := 0
	reapedPIDs := map[int]bool{}
	attempted := 0

	for _, c := range candidates {
		cand := c.proc
		if reapedPIDs[cand.PID] {
			continue
		}
		if attempted >= budget {
			allOK = false
			outcomes = append(outcomes, ActionOutcome{
				PID:          cand.PID,
				Name:         cand.Name,
				Action:       "reap",
				DryRun:       dryRun,
				Skipped:      true,
				OK:           false,
				Refusal:      RefusalBudgetExceeded,
				Detail:       fmt.Sprintf("reap budget %d exceeded", budget),
				AffectedPIDs: []int{},
			})
			attempted++
			continue
		}
		attempted++
		tgt := TargetSpec{PID: cand.PID, ExpectedStart: cand.Start, Name: cand.Name}
		outcome := ops.stopOne(tgt, byPID, true, grace, dryRun, opts.AllowHostUI)
		outcome.Action = "reap"
		if !outcome.OK {
			allOK = false
		} else {
			for _, pid := range outcome.AffectedPIDs {
				reapedPIDs[pid] = true
			}
		}
		totalReclaimed += outcome.ReclaimedWSMB
		outcomes = append(outcomes, outcome)
	}

	hostAfter := hostBefore
	if !dryRun && len(candidates) > 0 {
		if _, ha, err := ops.Snapshot(SnapshotOptions{IncludeCmdline: false}); err == nil {
			hostAfter = ha
		}
	}

	return ActionReport{
		Schema:             SchemaAction,
		Timestamp:          time.Now().UTC().Format(time.RFC3339Nano),
		Action:             "reap",
		DryRun:             dryRun,
		OK:                 allOK,
		HostBefore:         hostBefore,
		HostAfter:          hostAfter,
		Outcomes:           outcomes,
		TotalReclaimedWSMB: totalReclaimed,
	}, nil
}

func (o Ops) waitAllDead(pids []int, timeout, interval time.Duration) bool {
	if len(pids) == 0 {
		return true
	}
	if interval <= 0 {
		interval = 20 * time.Millisecond
	}
	deadline := time.Now().Add(timeout)
	for {
		anyAlive := false
		for _, pid := range pids {
			if o.Alive(pid) {
				anyAlive = true
				break
			}
		}
		if !anyAlive {
			return true
		}
		if timeout <= 0 || !time.Now().Before(deadline) {
			return false
		}
		o.Sleep(interval)
	}
}

func checkFence(proc ProcessInfo, expectedStart string, allowHostUI bool) string {
	if proc.Protected {
		switch proc.ProtectedReason {
		case RefusalProtectedAncestor:
			return RefusalProtectedAncestor
		case RefusalProtectedSystem:
			return RefusalProtectedSystem
		case RefusalProtectedHostUI:
			if !allowHostUI {
				return RefusalProtectedHostUI
			}
		default:
			return RefusalProtectedSystem
		}
	}
	if expectedStart != "" && proc.Start != expectedStart {
		return RefusalStartTimeMismatch
	}
	return ""
}

func resolveCallerPID(pid int) int {
	if pid > 0 {
		return pid
	}
	return os.Getpid()
}

func indexByPID(procs []ProcessInfo) map[int]ProcessInfo {
	m := make(map[int]ProcessInfo, len(procs))
	for _, p := range procs {
		if p.PID >= 0 {
			m[p.PID] = p
		}
	}
	return m
}

func matchesFilter(p ProcessInfo, f FilterSpec) bool {
	if f.MinAgeSec > 0 && p.AgeSec < f.MinAgeSec {
		return false
	}
	if f.NameContains != "" && !strings.Contains(strings.ToLower(p.Name), strings.ToLower(f.NameContains)) {
		return false
	}
	if f.CmdlineContains != "" && !strings.Contains(strings.ToLower(p.Cmdline), strings.ToLower(f.CmdlineContains)) {
		return false
	}
	if len(f.Relations) > 0 {
		matchedRel := false
		for _, r := range f.Relations {
			if strings.EqualFold(p.Relation, strings.TrimSpace(r)) {
				matchedRel = true
				break
			}
		}
		if !matchedRel {
			return false
		}
	}
	if len(f.Flags) > 0 && !hasAnyFlag(p.Flags, f.Flags...) {
		return false
	}
	return true
}

func expandReapClasses(raw []string) map[string]bool {
	if len(raw) == 0 {
		raw = []string{"all-safe"}
	}
	set := map[string]bool{}
	for _, item := range raw {
		for _, part := range strings.Split(item, ",") {
			c := strings.ToLower(strings.TrimSpace(part))
			if c == "" {
				continue
			}
			if c == "all-safe" {
				set["orphans"] = true
				set["runaways"] = true
				set["idle-shells"] = true
				set["builds-tests"] = true
				set["stale-subtools"] = true
				continue
			}
			if c == "subtools" {
				set["stale-subtools"] = true
				continue
			}
			set[c] = true
		}
	}
	return set
}

func matchesReapClass(p ProcessInfo, classes map[string]bool) bool {
	if classes["orphans"] && hasAnyFlag(p.Flags, FlagOrphan) {
		return true
	}
	if classes["runaways"] && hasAnyFlag(p.Flags, FlagHighRAM, FlagHighThreads, FlagHighHandles) {
		return true
	}
	if classes["idle-shells"] && hasAnyFlag(p.Flags, FlagIdleShell) {
		return true
	}
	if classes["builds-tests"] && hasAnyFlag(p.Flags, FlagHungBuildOrTest) {
		return true
	}
	if classes["stale-subtools"] && hasAnyFlag(p.Flags, FlagStaleSubtool) {
		return true
	}
	if classes["stalled"] && hasAnyFlag(p.Flags, FlagStalledCPU) {
		return true
	}
	if classes["descendants"] && p.Relation == RelationDescendant {
		return true
	}
	return false
}
