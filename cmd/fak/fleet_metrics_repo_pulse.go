package main

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"time"
)

const (
	repoPulseRollupSchema   = "fak-repo-pulse-rollup/1"
	repoPulseRollupFilename = "rollup.json"
	repoPulseLaunchPrefix   = "repo-pulse-launch-"
	repoPulseRetentionTTL   = 30 * 24 * time.Hour
	repoPulseMaxFiles       = 200
)

type repoPulseRollup struct {
	Schema           string `json:"schema"`
	Launches         int    `json:"launches"`
	SavedTokens      int64  `json:"saved_tokens"`
	ToolTurnsSkipped int64  `json:"tool_turns_skipped"`
	JournalRows      int64  `json:"journal_rows"`
	PrunedFiles      int    `json:"pruned_files"`
	UpdatedAt        string `json:"updated_at,omitempty"`
}

type dispatchRepoPulseTotals struct {
	Launches         int
	SavedTokens      int64
	ToolTurnsSkipped int64
	JournalRows      int64
	DuplicateRows    int
}

// foldDispatchRepoPulseReceipts folds one durable spawn sidecar per launch. The
// sidecar filename is the launch identity; duplicate JSON with the same pid/issue
// key is counted once so retries cannot manufacture savings.
var dispatchRepoPulseCommonDir = discoverGitCommonDir

func dispatchRepoPulseLedgerDir(runsDir string) string {
	if filepath.Base(filepath.Clean(runsDir)) != ".dispatch-runs" {
		return ""
	}
	commonDir := dispatchRepoPulseCommonDir(filepath.Dir(filepath.Clean(runsDir)))
	if commonDir == "" {
		return ""
	}
	return filepath.Join(commonDir, "fak-repo-pulse")
}

type parsedRepoPulseReceipt struct {
	valid            bool
	key              string
	savedTokens      int64
	toolTurnsSkipped int64
	journalRows      int64
}

func parseDispatchRepoPulseReceipt(name string, b []byte) parsedRepoPulseReceipt {
	var row struct {
		Schema   string `json:"schema"`
		LaunchID string `json:"launch_id"`
		Issue    int    `json:"issue"`
		PID      int    `json:"pid"`
		Spawned  struct {
			Issue int `json:"issue"`
			PID   int `json:"pid"`
		} `json:"spawned"`
		HostEnrollment struct {
			AgentID string `json:"agent_id"`
		} `json:"host_enrollment"`
		RepoPulse struct {
			Schema           string `json:"schema"`
			SavedTokens      int64  `json:"saved_tokens"`
			ToolTurnsSkipped int64  `json:"tool_turns_skipped"`
			JournalRows      int64  `json:"journal_rows"`
		} `json:"repo_pulse_receipt"`
	}
	if json.Unmarshal(b, &row) != nil || row.RepoPulse.Schema != "fak-dispatch-repo-pulse-receipt/1" {
		return parsedRepoPulseReceipt{}
	}
	issue, pid := row.Issue, row.PID
	if issue == 0 && pid == 0 {
		issue, pid = row.Spawned.Issue, row.Spawned.PID
	}
	key := name
	switch {
	case row.LaunchID != "":
		key = "launch/" + row.LaunchID
	case pid != 0 || issue != 0:
		key = fmt.Sprintf("process/%d/%d", issue, pid)
	case row.HostEnrollment.AgentID != "":
		key = "legacy-host/" + row.HostEnrollment.AgentID
	}
	return parsedRepoPulseReceipt{
		valid:            true,
		key:              key,
		savedTokens:      row.RepoPulse.SavedTokens,
		toolTurnsSkipped: row.RepoPulse.ToolTurnsSkipped,
		journalRows:      row.RepoPulse.JournalRows,
	}
}

func foldDispatchRepoPulseReceipts(dir string) dispatchRepoPulseTotals {
	var out dispatchRepoPulseTotals
	seen := map[string]bool{}
	dirs := []string{dir}
	if durableDir := dispatchRepoPulseLedgerDir(dir); durableDir != "" && durableDir != dir {
		dirs = append(dirs, durableDir)
	}
	now := time.Now()
	for _, receiptDir := range dirs {
		_ = pruneRepoPulseLedger(receiptDir, now, repoPulseRetentionTTL, repoPulseMaxFiles)
		if rollup, ok := readRepoPulseRollup(filepath.Join(receiptDir, repoPulseRollupFilename)); ok {
			out.Launches += rollup.Launches
			out.SavedTokens += rollup.SavedTokens
			out.ToolTurnsSkipped += rollup.ToolTurnsSkipped
			out.JournalRows += rollup.JournalRows
		}
		entries, err := os.ReadDir(receiptDir)
		if err != nil {
			continue
		}
		for _, entry := range entries {
			if entry.IsDir() || !strings.HasSuffix(entry.Name(), ".json") || entry.Name() == repoPulseRollupFilename {
				continue
			}
			b, err := os.ReadFile(filepath.Join(receiptDir, entry.Name()))
			if err != nil {
				continue
			}
			rec := parseDispatchRepoPulseReceipt(entry.Name(), b)
			if !rec.valid {
				continue
			}
			if seen[rec.key] {
				out.DuplicateRows++
				continue
			}
			seen[rec.key] = true
			out.Launches++
			out.SavedTokens += rec.savedTokens
			out.ToolTurnsSkipped += rec.toolTurnsSkipped
			out.JournalRows += rec.journalRows
		}
	}
	return out
}

func readRepoPulseRollup(path string) (repoPulseRollup, bool) {
	b, err := os.ReadFile(path)
	if err != nil {
		return repoPulseRollup{}, false
	}
	var rollup repoPulseRollup
	if json.Unmarshal(b, &rollup) != nil || rollup.Schema != repoPulseRollupSchema {
		return repoPulseRollup{}, false
	}
	return rollup, true
}

func writeRepoPulseRollupAtomic(path string, rollup repoPulseRollup) error {
	rollup.Schema = repoPulseRollupSchema
	b, err := json.MarshalIndent(rollup, "", "  ")
	if err != nil {
		return err
	}
	b = append(b, '\n')
	tmp, err := os.CreateTemp(filepath.Dir(path), ".rollup-*.tmp")
	if err != nil {
		return err
	}
	tmpPath := tmp.Name()
	defer os.Remove(tmpPath)
	if _, err := tmp.Write(b); err != nil {
		_ = tmp.Close()
		return err
	}
	if err := tmp.Close(); err != nil {
		return err
	}
	if err := os.Rename(tmpPath, path); err != nil {
		_ = os.Remove(path)
		return os.Rename(tmpPath, path)
	}
	return nil
}

func pruneRepoPulseLedger(receiptDir string, now time.Time, ttl time.Duration, maxFiles int) error {
	entries, err := os.ReadDir(receiptDir)
	if err != nil {
		return nil
	}
	type launchFile struct {
		name    string
		path    string
		modTime time.Time
	}
	var expired []launchFile
	var fresh []launchFile
	for _, entry := range entries {
		if entry.IsDir() {
			continue
		}
		name := entry.Name()
		if !strings.HasPrefix(name, repoPulseLaunchPrefix) || !strings.HasSuffix(name, ".json") {
			continue
		}
		info, err := entry.Info()
		if err != nil {
			continue
		}
		lf := launchFile{name: name, path: filepath.Join(receiptDir, name), modTime: info.ModTime()}
		if ttl > 0 && now.Sub(info.ModTime()) > ttl {
			expired = append(expired, lf)
			continue
		}
		fresh = append(fresh, lf)
	}
	var toPrune []launchFile
	var kept []launchFile
	toPrune = append(toPrune, expired...)
	if maxFiles > 0 && len(fresh) > maxFiles {
		sort.Slice(fresh, func(i, j int) bool {
			if !fresh[i].modTime.Equal(fresh[j].modTime) {
				return fresh[i].modTime.After(fresh[j].modTime)
			}
			return fresh[i].name > fresh[j].name
		})
		kept = fresh[:maxFiles]
		toPrune = append(toPrune, fresh[maxFiles:]...)
	} else {
		kept = fresh
	}
	if len(toPrune) == 0 {
		return nil
	}
	rollupPath := filepath.Join(receiptDir, repoPulseRollupFilename)
	rollup, _ := readRepoPulseRollup(rollupPath)
	seen := make(map[string]bool, len(kept)+len(toPrune))
	for _, lf := range kept {
		b, err := os.ReadFile(lf.path)
		if err != nil {
			continue
		}
		if rec := parseDispatchRepoPulseReceipt(lf.name, b); rec.valid {
			seen[rec.key] = true
		}
	}
	for _, lf := range toPrune {
		b, err := os.ReadFile(lf.path)
		if err != nil {
			continue
		}
		if rec := parseDispatchRepoPulseReceipt(lf.name, b); rec.valid && !seen[rec.key] {
			seen[rec.key] = true
			rollup.Launches++
			rollup.SavedTokens += rec.savedTokens
			rollup.ToolTurnsSkipped += rec.toolTurnsSkipped
			rollup.JournalRows += rec.journalRows
		}
		rollup.PrunedFiles++
	}
	rollup.UpdatedAt = now.UTC().Format(time.RFC3339)
	if err := writeRepoPulseRollupAtomic(rollupPath, rollup); err != nil {
		return err
	}
	for _, lf := range toPrune {
		_ = os.Remove(lf.path)
	}
	return nil
}

func writeRepoPulseMetrics(w *promWriter, dir string) {
	writeRepoPulseMetricsTotals(w, foldDispatchRepoPulseReceipts(dir))
}

func writeRepoPulseMetricsTotals(w *promWriter, t dispatchRepoPulseTotals) {
	const cohortMinimum = 5
	w.gauge("fak_fleet_repo_pulse_launches_total", "Dispatched coding-agent launches carrying a durable governed repo-pulse receipt.", float64(t.Launches))
	w.gauge("fak_fleet_repo_pulse_context_tokens_saved_total", "Estimated parent context tokens avoided by default-on governed repository orientation; not provider billing.", float64(t.SavedTokens))
	w.gauge("fak_fleet_repo_pulse_tool_turns_skipped_total", "Parent-visible tool turns avoided by default-on governed repository orientation.", float64(t.ToolTurnsSkipped))
	w.gauge("fak_fleet_repo_pulse_journal_rows_total", "Governed child-call journal rows represented by repository orientation receipts.", float64(t.JournalRows))
	w.gauge("fak_fleet_repo_pulse_duplicate_receipts_dropped_total", "Duplicate launch receipts excluded from cumulative repository-orientation savings.", float64(t.DuplicateRows))
	w.gauge("fak_fleet_repo_pulse_cohort_ready", "1 when durable post-default repository-orientation launches meet the minimum sample floor for outcome comparison; this does not itself prove improvement.", boolGauge(t.Launches >= cohortMinimum))
	w.gauge("fak_fleet_repo_pulse_cohort_sample_deficit", "Additional durable post-default launches required before repository-orientation outcome comparison.", float64(max(cohortMinimum-t.Launches, 0)))
}

type repoPulseCohortReadiness struct {
	Verdict          string `json:"verdict"`
	PostLaunches     int    `json:"post_launches"`
	Minimum          int    `json:"minimum"`
	Reason           string `json:"reason"`
	DispatchBlocker  string `json:"dispatch_blocker,omitempty"`
	DispatchEvidence string `json:"dispatch_evidence,omitempty"`
	NextAction       string `json:"next_action,omitempty"`
}

func assessRepoPulseCohort(dir string, minimum int) repoPulseCohortReadiness {
	return assessRepoPulseCohortTotals(dir, foldDispatchRepoPulseReceipts(dir), minimum)
}

func assessRepoPulseCohortTotals(dir string, t dispatchRepoPulseTotals, minimum int) repoPulseCohortReadiness {
	if minimum < 1 {
		minimum = 1
	}
	r := repoPulseCohortReadiness{Verdict: "not-yet", PostLaunches: t.Launches, Minimum: minimum}
	if t.Launches < minimum {
		r.Reason = fmt.Sprintf("need %d more durable post-default launch receipt(s) before outcome comparison", minimum-t.Launches)
		foldLatestDispatchBlocker(dir, &r)
		return r
	}
	r.Verdict = "ready"
	r.Reason = "post-default cohort meets the sample floor; match a pre-default cohort before claiming throughput change"
	return r
}
