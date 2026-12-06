package hooks

import (
	"encoding/json"
	"fmt"
	"path"
	"sort"
	"strings"
)

const reapTombstoneGate = "REAP_TOMBSTONE"

type reapTombstoneLedger struct {
	Entries []struct {
		Target  string `json:"target"`
		Summary string `json:"summary"`
		Reason  string `json:"reason"`
	} `json:"entries"`
}

func CheckReapTombstone(d *StagedDiff) ([]Finding, error) {
	if d == nil {
		return nil, nil
	}

	reapedPkgs := collectReapedGoPackages(d)
	d.NoteCandidates(reapTombstoneGate, len(reapedPkgs), "reaped Go packages")
	if len(reapedPkgs) == 0 {
		return nil, nil
	}

	covered := loadCoveredReapTargets(d)
	var findings []Finding
	for _, pkgDir := range reapedPkgs {
		if isReapTargetCovered(covered, pkgDir) {
			continue
		}
		findings = append(findings, Finding{
			Gate: reapTombstoneGate,
			File: pkgDir + "/",
			Detail: fmt.Sprintf(
				"reaped package %s/ has no durable tombstone entry; run `fak reap tombstone --target %s --summary \"<what it did>\" --reason \"<why reaped>\" --reusable-value \"<value or none>\"` to record in docs/reap-tombstones.json and docs/REAP-TOMBSTONES.md",
				pkgDir, pkgDir,
			),
		})
	}
	return findings, nil
}

func collectReapedGoPackages(d *StagedDiff) []string {
	deletedSet := make(map[string]bool, len(d.DeletedPaths))
	deletedPkgs := make(map[string]bool)
	for _, raw := range d.DeletedPaths {
		p := normalizeSlashPath(raw)
		if p == "" {
			continue
		}
		deletedSet[p] = true
		if isScopedProductionGo(p) {
			deletedPkgs[path.Dir(p)] = true
		}
	}
	if len(deletedPkgs) == 0 {
		return nil
	}

	survivingPkgs := make(map[string]bool)
	for _, raw := range d.IndexPaths {
		p := normalizeSlashPath(raw)
		if p == "" || deletedSet[p] {
			continue
		}
		if isScopedProductionGo(p) {
			survivingPkgs[path.Dir(p)] = true
		}
	}

	var out []string
	for pkgDir := range deletedPkgs {
		if !survivingPkgs[pkgDir] {
			out = append(out, pkgDir)
		}
	}
	sort.Strings(out)
	return out
}

func isScopedProductionGo(p string) bool {
	if !strings.HasSuffix(p, ".go") || strings.HasSuffix(p, "_test.go") {
		return false
	}
	return strings.HasPrefix(p, "cmd/") ||
		strings.HasPrefix(p, "internal/") ||
		strings.HasPrefix(p, "pkg/") ||
		strings.HasPrefix(p, "platform/")
}

func loadCoveredReapTargets(d *StagedDiff) map[string]bool {
	covered := make(map[string]bool)
	incomplete := make(map[string]bool)
	for _, regPath := range []string{"docs/reap-tombstones.json", ".fak/reap-tombstones.json"} {
		if data, ok := d.FileBytes(regPath); ok {
			var reg reapTombstoneLedger
			if err := json.Unmarshal(data, &reg); err == nil {
				for _, e := range reg.Entries {
					target := strings.TrimSuffix(normalizeSlashPath(e.Target), "/")
					if target == "" {
						continue
					}
					if strings.TrimSpace(e.Summary) != "" && strings.TrimSpace(e.Reason) != "" {
						covered[target] = true
					} else {
						incomplete[target] = true
					}
				}
			}
		}
	}
	if mdData, ok := d.FileBytes("docs/REAP-TOMBSTONES.md"); ok && len(mdData) > 0 {
		md := string(mdData)
		for _, pkgDir := range collectReapedGoPackages(d) {
			if incomplete[pkgDir] {
				continue
			}
			if strings.Contains(md, pkgDir) {
				covered[pkgDir] = true
			}
		}
	}
	return covered
}

func isReapTargetCovered(covered map[string]bool, pkgDir string) bool {
	if covered[pkgDir] {
		return true
	}
	for target := range covered {
		if strings.HasPrefix(target, pkgDir+"/") {
			return true
		}
	}
	return false
}
