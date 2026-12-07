package procctl

import (
	"fmt"
	"os"
	"sort"
	"strings"
	"time"
)

// Triage captures a live snapshot and builds a structured TriageReport.
func Triage(opts TriageOptions) (TriageReport, error) {
	includeCmdline := !opts.SkipCmdline
	if opts.IncludeCmdline {
		includeCmdline = true
	}
	procs, host, err := Snapshot(SnapshotOptions{IncludeCmdline: includeCmdline})
	if err != nil {
		return TriageReport{}, err
	}
	return BuildTriage(procs, host, opts), nil
}

// BuildTriage classifies procs and computes ranked TopN slices and concrete SuggestedActions.
func BuildTriage(procs []ProcessInfo, host HostPressure, opts TriageOptions) TriageReport {
	topN := opts.TopN
	if topN <= 0 {
		topN = DefaultTopN
	}
	callerPID := opts.Classify.CallerPID
	if callerPID <= 0 {
		callerPID = os.Getpid()
	}
	opts.Classify.CallerPID = callerPID

	classified := Classify(procs, opts.Classify)

	protectedPIDs := make([]int, 0, 16)
	descendants := make([]ProcessInfo, 0)
	orphans := make([]ProcessInfo, 0)
	runaways := make([]ProcessInfo, 0)

	for _, p := range classified {
		if p.Protected {
			protectedPIDs = append(protectedPIDs, p.PID)
		}
		if p.Relation == RelationDescendant {
			descendants = append(descendants, p)
		}
		if !p.Protected {
			if hasAnyFlag(p.Flags, FlagOrphan, FlagIdleShell, FlagHungBuildOrTest) {
				orphans = append(orphans, p)
			}
			if hasAnyFlag(p.Flags, FlagHighRAM, FlagHighThreads, FlagHighHandles) {
				runaways = append(runaways, p)
			}
		}
	}
	sort.Ints(protectedPIDs)

	topByRAM := make([]ProcessInfo, len(classified))
	copy(topByRAM, classified)
	sort.Slice(topByRAM, func(i, j int) bool {
		if topByRAM[i].WSMB != topByRAM[j].WSMB {
			return topByRAM[i].WSMB > topByRAM[j].WSMB
		}
		if topByRAM[i].CommitMB != topByRAM[j].CommitMB {
			return topByRAM[i].CommitMB > topByRAM[j].CommitMB
		}
		return topByRAM[i].PID < topByRAM[j].PID
	})
	if len(topByRAM) > topN {
		topByRAM = topByRAM[:topN]
	}

	topByThreads := make([]ProcessInfo, len(classified))
	copy(topByThreads, classified)
	sort.Slice(topByThreads, func(i, j int) bool {
		if topByThreads[i].Threads != topByThreads[j].Threads {
			return topByThreads[i].Threads > topByThreads[j].Threads
		}
		if topByThreads[i].Handles != topByThreads[j].Handles {
			return topByThreads[i].Handles > topByThreads[j].Handles
		}
		return topByThreads[i].PID < topByThreads[j].PID
	})
	if len(topByThreads) > topN {
		topByThreads = topByThreads[:topN]
	}

	sort.Slice(descendants, func(i, j int) bool {
		if descendants[i].WSMB != descendants[j].WSMB {
			return descendants[i].WSMB > descendants[j].WSMB
		}
		return descendants[i].PID < descendants[j].PID
	})
	if len(descendants) > topN {
		descendants = descendants[:topN]
	}

	sort.Slice(orphans, func(i, j int) bool {
		if orphans[i].WSMB != orphans[j].WSMB {
			return orphans[i].WSMB > orphans[j].WSMB
		}
		if orphans[i].AgeSec != orphans[j].AgeSec {
			return orphans[i].AgeSec > orphans[j].AgeSec
		}
		return orphans[i].PID < orphans[j].PID
	})
	if len(orphans) > topN {
		orphans = orphans[:topN]
	}

	sort.Slice(runaways, func(i, j int) bool {
		if runaways[i].WSMB != runaways[j].WSMB {
			return runaways[i].WSMB > runaways[j].WSMB
		}
		if runaways[i].Threads != runaways[j].Threads {
			return runaways[i].Threads > runaways[j].Threads
		}
		return runaways[i].PID < runaways[j].PID
	})
	if len(runaways) > topN {
		runaways = runaways[:topN]
	}

	suggestions := buildSuggestedActions(host, topByRAM, orphans, runaways)

	return TriageReport{
		Schema:           SchemaTriage,
		Timestamp:        time.Now().UTC().Format(time.RFC3339Nano),
		CallerPID:        callerPID,
		Host:             host,
		TotalProcesses:   len(classified),
		ProtectedPIDs:    protectedPIDs,
		TopByRAM:         topByRAM,
		TopByThreads:     topByThreads,
		Descendants:      descendants,
		Orphans:          orphans,
		Runaways:         runaways,
		SuggestedActions: suggestions,
	}
}

func buildSuggestedActions(host HostPressure, topByRAM, orphans, runaways []ProcessInfo) []SuggestedAction {
	actions := []SuggestedAction{}
	if len(runaways) > 0 {
		pids := make([]int, 0, len(runaways))
		flags := make([]string, 0, len(runaways))
		for _, r := range runaways {
			pids = append(pids, r.PID)
			flags = append(flags, fmt.Sprintf("%d:%s", r.PID, strings.Join(r.Flags, "+")))
			if len(pids) >= 5 {
				break
			}
		}
		actions = append(actions, SuggestedAction{
			Verb:       "stop",
			Command:    fmt.Sprintf("fak process-guard stop --pid %d", pids[0]),
			TargetPIDs: pids,
			Class:      "runaways",
			Reason:     fmt.Sprintf("%d non-protected runaway process(es): %s", len(runaways), strings.Join(flags, ", ")),
		})
	}
	if len(orphans) > 0 {
		pids := make([]int, 0, len(orphans))
		for _, o := range orphans {
			pids = append(pids, o.PID)
			if len(pids) >= 8 {
				break
			}
		}
		actions = append(actions, SuggestedAction{
			Verb:       "reap",
			Command:    "fak process-guard reap --class orphans --apply",
			TargetPIDs: pids,
			Class:      "orphans",
			Reason:     fmt.Sprintf("%d non-protected orphan/idle/hung process(es) eligible after min-age", len(orphans)),
		})
	}
	if (host.Level == PressureCritical || host.Level == PressureWarning) && len(topByRAM) > 0 {
		for _, p := range topByRAM {
			if p.Protected || p.WSMB < 512 {
				continue
			}
			actions = append(actions, SuggestedAction{
				Verb:       "freeze",
				Command:    fmt.Sprintf("fak process-guard freeze --pid %d --yield", p.PID),
				TargetPIDs: []int{p.PID},
				Reason:     fmt.Sprintf("host memory pressure is %s (%d MB avail); top non-protected consumer %s uses %d MB WS", host.Level, host.AvailPhysicalMB, p.Name, p.WSMB),
			})
			break
		}
	}
	return actions
}

// Tree captures a live snapshot and builds a start-time-fenced process tree.
func Tree(opts TreeOptions) (TreeReport, error) {
	includeCmdline := !opts.SkipCmdline
	if opts.IncludeCmdline {
		includeCmdline = true
	}
	procs, _, err := Snapshot(SnapshotOptions{IncludeCmdline: includeCmdline})
	if err != nil {
		return TreeReport{}, err
	}
	return BuildTree(procs, opts.RootPID, opts.CallerPID), nil
}

// BuildTree builds a hierarchical TreeReport rooted at rootPID (or all forest roots if <= 0).
func BuildTree(procs []ProcessInfo, rootPID int, callerPID int) TreeReport {
	if callerPID <= 0 {
		callerPID = os.Getpid()
	}
	classified := Classify(procs, ClassifyOptions{CallerPID: callerPID})
	byPID := make(map[int]ProcessInfo, len(classified))
	children := make(map[int][]ProcessInfo, len(classified))
	protectedPIDs := make([]int, 0, 16)

	for _, p := range classified {
		byPID[p.PID] = p
		if p.Protected {
			protectedPIDs = append(protectedPIDs, p.PID)
		}
	}
	sort.Ints(protectedPIDs)

	for _, p := range classified {
		if p.PPID > 0 && p.PPID != p.PID {
			if parent, ok := byPID[p.PPID]; ok && !parentPredatesInvalid(p, parent) {
				children[p.PPID] = append(children[p.PPID], p)
			}
		}
	}
	for ppid := range children {
		sort.Slice(children[ppid], func(i, j int) bool { return children[ppid][i].PID < children[ppid][j].PID })
	}

	visited := map[int]bool{}
	totalNodes := 0
	var buildNode func(ProcessInfo) TreeNode
	buildNode = func(p ProcessInfo) TreeNode {
		visited[p.PID] = true
		totalNodes++
		kids := children[p.PID]
		childNodes := make([]TreeNode, 0, len(kids))
		for _, child := range kids {
			if visited[child.PID] {
				continue
			}
			childNodes = append(childNodes, buildNode(child))
		}
		return TreeNode{Process: p, Children: childNodes}
	}

	roots := []TreeNode{}
	if rootPID > 0 {
		if root, ok := byPID[rootPID]; ok {
			roots = append(roots, buildNode(root))
		}
	} else {
		rootRows := make([]ProcessInfo, 0)
		for _, p := range classified {
			parent, hasParent := byPID[p.PPID]
			if p.PPID <= 0 || p.PPID == p.PID || !hasParent || parentPredatesInvalid(p, parent) {
				rootRows = append(rootRows, p)
			}
		}
		sort.Slice(rootRows, func(i, j int) bool { return rootRows[i].PID < rootRows[j].PID })
		for _, r := range rootRows {
			if !visited[r.PID] {
				roots = append(roots, buildNode(r))
			}
		}
	}

	return TreeReport{
		Schema:        SchemaTree,
		Timestamp:     time.Now().UTC().Format(time.RFC3339Nano),
		CallerPID:     callerPID,
		RootPID:       rootPID,
		ProtectedPIDs: protectedPIDs,
		Roots:         roots,
		TotalNodes:    totalNodes,
	}
}
