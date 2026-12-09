package procctl

import (
	"fmt"
	"sort"
	"strings"
)

// SuspectOptions configures BuildSuspects ranking and scope filtering.
type SuspectOptions struct {
	TopN      int
	Match     string
	MatchOnly bool
}

// BuildSuspects scores, deduplicates by process tree root, and ranks non-protected suspect processes.
func BuildSuspects(classified []ProcessInfo, opts SuspectOptions) []Suspect {
	topN := opts.TopN
	if topN <= 0 {
		topN = DefaultTopN
	}
	matchLower := strings.ToLower(strings.TrimSpace(opts.Match))
	byPID := indexByPID(classified)
	children := buildChildPIDMap(byPID)

	rawSuspects := make([]Suspect, 0)
	suspectByPID := make(map[int]Suspect)

	for _, p := range classified {
		if p.Protected {
			continue
		}
		if !hasAnyFlag(p.Flags,
			FlagStaleSubtool,
			FlagHungBuildOrTest,
			FlagOrphan,
			FlagIdleShell,
			FlagStalledCPU,
			FlagHighRAM,
			FlagHighThreads,
			FlagHighHandles,
		) {
			continue
		}

		treeCount, treeWSMB, descScopeMatched := inspectSuspectTree(p, byPID, children, matchLower)
		scopeMatched := false
		if matchLower != "" {
			scopeMatched = descScopeMatched || processMatchesText(p, matchLower)
			if opts.MatchOnly && !scopeMatched {
				continue
			}
		}

		score, reasons := scoreSuspect(p, treeWSMB, scopeMatched)
		if score <= 0 {
			continue
		}

		reapCmd := fmt.Sprintf("fak process-guard stop --pid %d", p.PID)
		if p.Start != "" {
			reapCmd = fmt.Sprintf("fak process-guard stop --pid %d --expected-start %s", p.PID, p.Start)
		}

		s := Suspect{
			Process:      p,
			Score:        score,
			Severity:     suspectSeverity(score),
			Class:        suspectClass(p),
			Reasons:      reasons,
			TreeCount:    treeCount,
			TreeWSMB:     treeWSMB,
			SafeToReap:   hasAnyFlag(p.Flags, FlagStaleSubtool, FlagHungBuildOrTest, FlagOrphan, FlagIdleShell, FlagHighRAM, FlagHighThreads, FlagHighHandles),
			ScopeMatched: scopeMatched,
			ReapCommand:  reapCmd,
			ReapTarget: TargetSpec{
				PID:           p.PID,
				ExpectedStart: p.Start,
				Name:          p.Name,
			},
		}
		rawSuspects = append(rawSuspects, s)
		suspectByPID[p.PID] = s
	}

	out := make([]Suspect, 0, len(rawSuspects))
	for _, s := range rawSuspects {
		if hasHigherOrEqualSuspectAncestor(s, byPID, suspectByPID) {
			continue
		}
		out = append(out, s)
	}

	sort.Slice(out, func(i, j int) bool {
		if matchLower != "" && out[i].ScopeMatched != out[j].ScopeMatched {
			return out[i].ScopeMatched
		}
		if out[i].Score != out[j].Score {
			return out[i].Score > out[j].Score
		}
		if out[i].TreeWSMB != out[j].TreeWSMB {
			return out[i].TreeWSMB > out[j].TreeWSMB
		}
		if out[i].Process.AgeSec != out[j].Process.AgeSec {
			return out[i].Process.AgeSec > out[j].Process.AgeSec
		}
		return out[i].Process.PID < out[j].Process.PID
	})

	if len(out) > topN {
		out = out[:topN]
	}
	return out
}

func buildChildPIDMap(byPID map[int]ProcessInfo) map[int][]int {
	children := make(map[int][]int, len(byPID))
	for _, p := range byPID {
		if p.PPID > 0 && p.PPID != p.PID {
			if parent, ok := byPID[p.PPID]; ok && !parentPredatesInvalid(p, parent) {
				children[p.PPID] = append(children[p.PPID], p.PID)
			}
		}
	}
	return children
}

func inspectSuspectTree(root ProcessInfo, byPID map[int]ProcessInfo, children map[int][]int, matchLower string) (int, int, bool) {
	count := 1
	wsMB := root.WSMB
	scopeMatched := false
	visited := map[int]bool{root.PID: true}
	queue := append([]int(nil), children[root.PID]...)
	for len(queue) > 0 {
		pid := queue[0]
		queue = queue[1:]
		if visited[pid] {
			continue
		}
		visited[pid] = true
		dp, ok := byPID[pid]
		if !ok || dp.Protected {
			continue
		}
		count++
		wsMB += dp.WSMB
		if matchLower != "" && !scopeMatched && processMatchesText(dp, matchLower) {
			scopeMatched = true
		}
		queue = append(queue, children[pid]...)
	}
	return count, wsMB, scopeMatched
}

func processMatchesText(p ProcessInfo, matchLower string) bool {
	if matchLower == "" {
		return false
	}
	if strings.Contains(strings.ToLower(p.Name), matchLower) {
		return true
	}
	return strings.Contains(strings.ToLower(p.Cmdline), matchLower)
}

func matchesScopeWithChildren(p ProcessInfo, matchLower string, byPID map[int]ProcessInfo, children map[int][]int) bool {
	if matchLower == "" {
		return true
	}
	if processMatchesText(p, matchLower) {
		return true
	}
	_, _, descMatched := inspectSuspectTree(p, byPID, children, matchLower)
	return descMatched
}

func hasHigherOrEqualSuspectAncestor(s Suspect, byPID map[int]ProcessInfo, suspectByPID map[int]Suspect) bool {
	seen := map[int]bool{s.Process.PID: true}
	cur := s.Process
	for cur.PPID > 0 && !seen[cur.PPID] {
		parent, ok := byPID[cur.PPID]
		if !ok || parentPredatesInvalid(cur, parent) {
			break
		}
		seen[parent.PID] = true
		if !parent.Protected {
			if anc, isSuspect := suspectByPID[parent.PID]; isSuspect && anc.Score >= s.Score {
				return true
			}
		}
		cur = parent
	}
	return false
}

func scoreSuspect(p ProcessInfo, treeWSMB int, scopeMatched bool) (int, []string) {
	score := 0
	reasons := make([]string, 0, 6)

	if hasAnyFlag(p.Flags, FlagStalledCPU) {
		score += 30
		reasons = append(reasons, "stalled_cpu")
	}
	if hasAnyFlag(p.Flags, FlagStaleSubtool) {
		score += 25
		reasons = append(reasons, "stale_subtool")
	}
	if hasAnyFlag(p.Flags, FlagHungBuildOrTest) {
		score += 25
		reasons = append(reasons, "hung_build_or_test")
	}
	if hasAnyFlag(p.Flags, FlagOrphan) {
		score += 20
		reasons = append(reasons, "orphan")
	}
	if hasAnyFlag(p.Flags, FlagIdleShell) {
		score += 15
		reasons = append(reasons, "idle_shell")
	}
	if hasAnyFlag(p.Flags, FlagHighRAM) {
		score += 35
		reasons = append(reasons, "high_ram")
	}
	if hasAnyFlag(p.Flags, FlagHighThreads) {
		score += 25
		reasons = append(reasons, "high_threads")
	}
	if hasAnyFlag(p.Flags, FlagHighHandles) {
		score += 20
		reasons = append(reasons, "high_handles")
	}

	switch {
	case p.AgeSec >= 3600:
		score += 15
		reasons = append(reasons, "aged_1h+")
	case p.AgeSec >= 900:
		score += 10
		reasons = append(reasons, "aged_15m+")
	case p.AgeSec >= 300:
		score += 5
		reasons = append(reasons, "aged_5m+")
	}

	switch {
	case treeWSMB >= 1024:
		score += 15
		reasons = append(reasons, "tree_ws_1gb+")
	case treeWSMB >= 256:
		score += 10
		reasons = append(reasons, "tree_ws_256mb+")
	case treeWSMB >= 64:
		score += 5
		reasons = append(reasons, "tree_ws_64mb+")
	}

	if scopeMatched {
		score += 10
		reasons = append(reasons, "scope_matched")
	}

	if score > 100 {
		score = 100
	}
	return score, reasons
}

func suspectSeverity(score int) string {
	switch {
	case score >= 65:
		return "high"
	case score >= 35:
		return "medium"
	default:
		return "low"
	}
}

func suspectClass(p ProcessInfo) string {
	switch {
	case hasAnyFlag(p.Flags, FlagHungBuildOrTest):
		return "builds-tests"
	case hasAnyFlag(p.Flags, FlagStaleSubtool):
		return "stale-subtools"
	case hasAnyFlag(p.Flags, FlagStalledCPU):
		return "stalled"
	case hasAnyFlag(p.Flags, FlagHighRAM, FlagHighThreads, FlagHighHandles):
		return "runaways"
	case hasAnyFlag(p.Flags, FlagOrphan):
		return "orphans"
	case hasAnyFlag(p.Flags, FlagIdleShell):
		return "idle-shells"
	default:
		return "orphans"
	}
}
