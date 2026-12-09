package procctl

import (
	"os"
	"runtime"
	"sort"
	"strings"
	"time"
)

var DefaultProtectedSystemNames = map[string]bool{
	"system":             true,
	"idle":               true,
	"registry":           true,
	"smss":               true,
	"csrss":              true,
	"wininit":            true,
	"winlogon":           true,
	"services":           true,
	"lsass":              true,
	"fontdrvhost":        true,
	"dwm":                true,
	"sihost":             true,
	"memory compression": true,
	"init":               true,
	"systemd":            true,
	"launchd":            true,
	"kernel_task":        true,
	"kthreadd":           true,
}

var DefaultProtectedHostUINames = map[string]bool{
	"explorer":        true,
	"windowsterminal": true,
	"terminal":        true,
	"antigravity":     true,
	"code":            true,
	"cursor":          true,
	"windsurf":        true,
	"fak-mcp":         true,
	"dos-mcp":         true,
}

var DefaultProtectedHostUIPrefixes = []string{
	"language_server_",
}

var defaultIdleShellNames = map[string]bool{
	"pwsh":       true,
	"powershell": true,
	"cmd":        true,
	"bash":       true,
	"sh":         true,
	"zsh":        true,
	"fish":       true,
}

var defaultConsoleHostNames = map[string]bool{
	"conhost":     true,
	"openconsole": true,
}

var defaultBuildTestMarkers = []string{
	"go test",
	"go build",
	"fak validate",
	"cargo test",
	"cargo build",
	"pytest",
	"jest",
	"vitest",
	"ctest",
	"msbuild",
	"rustc",
	"ninja",
}

var defaultBuildTestNames = map[string]bool{
	"msbuild": true,
	"cl":      true,
	"link":    true,
	"lld":     true,
	"rustc":   true,
	"gcc":     true,
	"clang":   true,
	"cc1":     true,
	"ninja":   true,
}

var defaultAgentNames = map[string]bool{
	"claude":   true,
	"codex":    true,
	"opencode": true,
	"gemini":   true,
	"aider":    true,
	"goose":    true,
	"cline":    true,
}

var defaultAgentMarkers = []string{
	"fak agent",
	"fak c ",
	"fak loop",
	"fak up",
	"claude ",
	"codex ",
	"opencode ",
	"gemini ",
}

var defaultTransientSubtoolNames = map[string]bool{
	"rg":               true,
	"grep":             true,
	"find":             true,
	"fd":               true,
	"timeout":          true,
	"head":             true,
	"tail":             true,
	"awk":              true,
	"sed":              true,
	"wc":               true,
	"sort":             true,
	"xargs":            true,
	"git":              true,
	"go":               true,
	"gofmt":            true,
	"compile":          true,
	"asm":              true,
	"cgo":              true,
	"fak-run":          true,
	"fak-testjustify":  true,
	"fak-boundary":     true,
	"fak-landing":      true,
	"fak-featureindex": true,
	"fak-flow":         true,
	"fak-sync":         true,
	"pytest":           true,
	"ctest":            true,
	"cargo":            true,
	"rustc":            true,
	"ninja":            true,
	"msbuild":          true,
	"cl":               true,
	"link":             true,
	"lld":              true,
	"gcc":              true,
	"clang":            true,
	"cc1":              true,
}

var immediateTransientSearchTools = map[string]bool{
	"rg":      true,
	"grep":    true,
	"find":    true,
	"fd":      true,
	"head":    true,
	"tail":    true,
	"timeout": true,
}

var defaultLongLivedDaemonNames = map[string]bool{
	"fak-server": true,
	"fak-router": true,
	"fak-ops":    true,
	"sshd":       true,
	"ssh-agent":  true,
}

var defaultDaemonVerbs = []string{
	"serve",
	"daemon",
	"watch",
	"listen",
	"fak up",
	"fak-mcp",
	"dos-mcp",
	"fak-server",
	"fak-router",
	"fak-ops",
	"sshd",
	"ssh-agent",
}

func CurrentAncestorPIDs() []int {
	self := os.Getpid()
	ppid := os.Getppid()
	procs, _, err := Snapshot(SnapshotOptions{IncludeCmdline: false})
	if err != nil || len(procs) == 0 {
		if ppid > 0 && ppid != self {
			return []int{self, ppid}
		}
		return []int{self}
	}
	byPID := make(map[int]ProcessInfo, len(procs))
	for _, p := range procs {
		if p.PID > 0 {
			byPID[p.PID] = p
		}
	}
	chain := AncestorChain(self, byPID)
	if ppid > 0 {
		seen := false
		for _, pid := range chain {
			if pid == ppid {
				seen = true
				break
			}
		}
		if !seen {
			if parent, ok := byPID[ppid]; !ok || !parentPredatesInvalid(byPID[self], parent) {
				chain = append(chain, ppid)
			}
		}
	}
	return chain
}

func AncestorChain(callerPID int, byPID map[int]ProcessInfo) []int {
	if callerPID <= 0 {
		return []int{}
	}
	chain := []int{callerPID}
	seen := map[int]bool{callerPID: true}
	curPID := callerPID
	for {
		cur, ok := byPID[curPID]
		if !ok || cur.PPID <= 0 || seen[cur.PPID] {
			break
		}
		parent, hasParent := byPID[cur.PPID]
		if !hasParent {
			break
		}
		if parentPredatesInvalid(cur, parent) {
			break
		}
		chain = append(chain, parent.PID)
		seen[parent.PID] = true
		curPID = parent.PID
	}
	return chain
}

func Classify(procs []ProcessInfo, opts ClassifyOptions) []ProcessInfo {
	callerPID := opts.CallerPID
	if callerPID <= 0 {
		callerPID = os.Getpid()
	}
	highRAM := opts.HighRAMMB
	if highRAM <= 0 {
		highRAM = DefaultHighRAMMB
	}
	highThreads := opts.HighThreads
	if highThreads <= 0 {
		highThreads = DefaultHighThreads
	}
	highHandles := opts.HighHandles
	if highHandles <= 0 {
		highHandles = DefaultHighHandles
	}
	minAgeSec := int(DefaultMinAge.Seconds())
	if opts.HasMinAgeSec || opts.MinAgeSec > 0 {
		minAgeSec = opts.MinAgeSec
	}
	if minAgeSec < 0 {
		minAgeSec = 0
	}
	plat := opts.Platform
	if plat == "" {
		plat = runtime.GOOS
	}

	out := normalizeProcessSlice(procs)
	byPID := make(map[int]ProcessInfo, len(out))
	children := make(map[int][]int, len(out))
	for _, p := range out {
		byPID[p.PID] = p
	}
	for _, p := range out {
		if p.PPID > 0 && p.PPID != p.PID {
			if parent, ok := byPID[p.PPID]; ok && !parentPredatesInvalid(p, parent) {
				children[p.PPID] = append(children[p.PPID], p.PID)
			}
		}
	}

	ancestors := AncestorChain(callerPID, byPID)
	ancestorSet := make(map[int]bool, len(ancestors))
	for _, pid := range ancestors {
		ancestorSet[pid] = true
	}

	descendantSet := collectDescendantSet(callerPID, byPID, children)

	for i := range out {
		p := &out[i]
		p.ChildCount = len(children[p.PID])
		stem := strings.ToLower(stripExeSuffix(p.Name))
		cmdLower := strings.ToLower(p.Cmdline)

		switch {
		case p.PID == callerPID || ancestorSet[p.PID]:
			p.Protected = true
			p.ProtectedReason = RefusalProtectedAncestor
		case p.PID == 0 || (plat == "windows" && p.PID == 4) || DefaultProtectedSystemNames[stem]:
			p.Protected = true
			p.ProtectedReason = RefusalProtectedSystem
		case isProtectedHostUI(stem, cmdLower):
			p.Protected = true
			p.ProtectedReason = RefusalProtectedHostUI
		}

		hadStalledCPU := hasAnyFlag(p.Flags, FlagStalledCPU)
		flags := []string{}
		if p.WSMB >= highRAM {
			flags = append(flags, FlagHighRAM)
		}
		if p.Threads >= highThreads {
			flags = append(flags, FlagHighThreads)
		}
		if p.Handles > 0 && p.Handles >= highHandles {
			flags = append(flags, FlagHighHandles)
		}
		orphan := isOrphanProcess(*p, byPID, plat)
		if orphan {
			flags = append(flags, FlagOrphan)
		}
		if isIdleShell(*p, stem, children[p.PID], byPID, minAgeSec) {
			flags = append(flags, FlagIdleShell)
		}
		if isHungBuildOrTest(*p, stem, cmdLower, minAgeSec) {
			flags = append(flags, FlagHungBuildOrTest)
		}
		if isStaleSubtool(*p, stem, cmdLower, children[p.PID], byPID, orphan, minAgeSec) {
			flags = append(flags, FlagStaleSubtool)
		}
		if isAgentProcess(stem, cmdLower) {
			flags = append(flags, FlagAgentProcess)
		}
		if hadStalledCPU && !p.Protected {
			flags = append(flags, FlagStalledCPU)
		}
		p.Flags = flags

		switch {
		case p.PID == callerPID:
			p.Relation = RelationSelf
		case ancestorSet[p.PID]:
			p.Relation = RelationAncestor
		case descendantSet[p.PID]:
			p.Relation = RelationDescendant
		case hasAnyFlag(flags, FlagHighRAM, FlagHighThreads, FlagHighHandles):
			p.Relation = RelationRunaway
		case hasAnyFlag(flags, FlagOrphan, FlagIdleShell, FlagHungBuildOrTest, FlagStaleSubtool, FlagStalledCPU):
			p.Relation = RelationOrphan
		case hasAnyFlag(flags, FlagAgentProcess):
			p.Relation = RelationAgent
		default:
			p.Relation = RelationOther
		}
	}
	return out
}

func isProtectedHostUI(stem, cmdLower string) bool {
	if DefaultProtectedHostUINames[stem] {
		return true
	}
	for _, prefix := range DefaultProtectedHostUIPrefixes {
		if strings.HasPrefix(stem, prefix) {
			return true
		}
	}
	if strings.Contains(cmdLower, "fak-mcp") || strings.Contains(cmdLower, "dos-mcp") {
		return true
	}
	return false
}

func isOrphanProcess(p ProcessInfo, byPID map[int]ProcessInfo, plat string) bool {
	if p.Protected || p.PID <= 0 {
		return false
	}
	if p.PPID <= 0 {
		return false
	}
	if plat != "windows" && p.PPID == 1 {
		return true
	}
	if plat == "windows" && p.PPID == 4 {
		return false
	}
	parent, ok := byPID[p.PPID]
	if !ok {
		return p.PPID > 1
	}
	return parentPredatesInvalid(p, parent)
}

func isIdleShell(p ProcessInfo, stem string, childPIDs []int, byPID map[int]ProcessInfo, minAgeSec int) bool {
	if p.Protected || !defaultIdleShellNames[stem] {
		return false
	}
	if minAgeSec > 0 && p.AgeSec < minAgeSec {
		return false
	}
	for _, cid := range childPIDs {
		child, ok := byPID[cid]
		if !ok {
			continue
		}
		cStem := strings.ToLower(stripExeSuffix(child.Name))
		if !defaultConsoleHostNames[cStem] {
			return false
		}
	}
	return true
}

func isCompiledTestBinary(stem, cmdLower string) bool {
	if strings.HasSuffix(stem, ".test") {
		return true
	}
	if strings.Contains(cmdLower, "go-build") && (strings.Contains(cmdLower, ".test") || strings.Contains(cmdLower, "-test.")) {
		return true
	}
	return false
}

func isLongLivedDaemon(stem, cmdLower string) bool {
	if defaultLongLivedDaemonNames[stem] {
		return true
	}
	for _, marker := range defaultDaemonVerbs {
		if strings.Contains(cmdLower, marker) {
			return true
		}
	}
	return false
}

func isStaleSubtool(p ProcessInfo, stem, cmdLower string, childPIDs []int, byPID map[int]ProcessInfo, isOrphan bool, minAgeSec int) bool {
	if p.Protected {
		return false
	}
	if minAgeSec > 0 && p.AgeSec < minAgeSec {
		return false
	}
	if isLongLivedDaemon(stem, cmdLower) {
		return false
	}
	if isCompiledTestBinary(stem, cmdLower) {
		return true
	}
	if defaultTransientSubtoolNames[stem] {
		if isOrphan || immediateTransientSearchTools[stem] {
			return true
		}
		cpuLimit := 0.01 * float64(p.AgeSec)
		if cpuLimit < 2.0 {
			cpuLimit = 2.0
		}
		if p.CPUSec <= cpuLimit {
			return true
		}
	}
	if isOrphan && defaultConsoleHostNames[stem] {
		for _, cid := range childPIDs {
			child, ok := byPID[cid]
			if !ok {
				continue
			}
			cStem := strings.ToLower(stripExeSuffix(child.Name))
			if !defaultConsoleHostNames[cStem] {
				return false
			}
		}
		return true
	}
	return false
}

func isHungBuildOrTest(p ProcessInfo, stem, cmdLower string, minAgeSec int) bool {
	if p.Protected {
		return false
	}
	if minAgeSec > 0 && p.AgeSec < minAgeSec {
		return false
	}
	if isCompiledTestBinary(stem, cmdLower) {
		return true
	}
	if defaultBuildTestNames[stem] {
		return true
	}
	for _, marker := range defaultBuildTestMarkers {
		if strings.Contains(cmdLower, marker) {
			return true
		}
	}
	return false
}

// ApplyCPUStallProbe compares two process snapshots and marks aged non-protected suspects with near-zero CPU progress as STALLED_CPU.
func ApplyCPUStallProbe(procs, secondSample []ProcessInfo, probeWindow time.Duration, minAgeSec int) []ProcessInfo {
	out := normalizeProcessSlice(procs)
	secondByPID := make(map[int]ProcessInfo, len(secondSample))
	for _, s := range secondSample {
		if s.PID > 0 {
			secondByPID[s.PID] = s
		}
	}
	for i := range out {
		p := &out[i]
		flags := make([]string, len(p.Flags))
		copy(flags, p.Flags)
		p.Flags = flags
		if p.Protected {
			continue
		}
		if minAgeSec > 0 && p.AgeSec < minAgeSec {
			continue
		}
		if !hasAnyFlag(p.Flags, FlagHungBuildOrTest, FlagStaleSubtool, FlagIdleShell, FlagOrphan) {
			continue
		}
		sec, ok := secondByPID[p.PID]
		if !ok || p.Start != sec.Start {
			continue
		}
		if sec.CPUSec-p.CPUSec <= 0.005 {
			if !hasAnyFlag(p.Flags, FlagStalledCPU) {
				p.Flags = append(p.Flags, FlagStalledCPU)
			}
			if p.Relation == RelationOther || p.Relation == RelationAgent {
				p.Relation = RelationOrphan
			}
		}
	}
	return out
}

func isAgentProcess(stem, cmdLower string) bool {
	if defaultAgentNames[stem] {
		return true
	}
	for _, marker := range defaultAgentMarkers {
		if strings.Contains(cmdLower, marker) {
			return true
		}
	}
	return false
}

func hasAnyFlag(flags []string, targets ...string) bool {
	for _, f := range flags {
		for _, t := range targets {
			if f == t {
				return true
			}
		}
	}
	return false
}

func collectDescendantSet(rootPID int, byPID map[int]ProcessInfo, children map[int][]int) map[int]bool {
	set := map[int]bool{}
	if rootPID <= 0 {
		return set
	}
	queue := append([]int{}, children[rootPID]...)
	for len(queue) > 0 {
		pid := queue[0]
		queue = queue[1:]
		if pid == rootPID || set[pid] {
			continue
		}
		set[pid] = true
		queue = append(queue, children[pid]...)
	}
	return set
}

func parentPredatesInvalid(child, parent ProcessInfo) bool {
	if child.Start == "" || parent.Start == "" {
		return false
	}
	ct, err1 := time.Parse(time.RFC3339Nano, child.Start)
	pt, err2 := time.Parse(time.RFC3339Nano, parent.Start)
	if err1 != nil || err2 != nil {
		return false
	}
	return pt.After(ct)
}

func PostOrderDescendants(rootPID int, byPID map[int]ProcessInfo) []int {
	if rootPID <= 0 {
		return []int{}
	}
	children := make(map[int][]int)
	for _, p := range byPID {
		if p.PPID > 0 && p.PPID != p.PID {
			if parent, ok := byPID[p.PPID]; ok && !parentPredatesInvalid(p, parent) {
				children[p.PPID] = append(children[p.PPID], p.PID)
			}
		}
	}
	for k := range children {
		sort.Ints(children[k])
	}
	visited := map[int]bool{rootPID: true}
	out := []int{}
	var walk func(int)
	walk = func(cur int) {
		for _, cid := range children[cur] {
			if visited[cid] {
				continue
			}
			visited[cid] = true
			walk(cid)
			out = append(out, cid)
		}
	}
	walk(rootPID)
	return out
}
