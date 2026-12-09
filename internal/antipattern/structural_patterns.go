package antipattern

import (
	"fmt"
	"path"
	"path/filepath"
	"sort"
	"strings"

	"github.com/anthony-chaudhary/fak/internal/clonescan"
)

const (
	ClassStructuralClone  Class = "STRUCTURAL_CLONE"
	ClassTestHarnessClone Class = "TEST_HARNESS_CLONE"
	ClassRepeatFixChurn   Class = "REPEAT_FIX_CHURN"
)

const repeatFixChurnThreshold = 3

func DetectRepeatFixChurn(commits []Commit) []Finding {
	if len(commits) == 0 {
		return nil
	}
	shasByPkg := make(map[string][]string)
	for _, c := range commits {
		if !isFixSubject(c.Subject) {
			continue
		}
		seen := make(map[string]bool, len(c.Files))
		for _, f := range c.Files {
			pkg := topLevelPackageDir(f)
			if pkg == "" || seen[pkg] {
				continue
			}
			seen[pkg] = true
			shasByPkg[pkg] = append(shasByPkg[pkg], c.SHA)
		}
	}
	var out []Finding
	for pkg, shas := range shasByPkg {
		if len(shas) < repeatFixChurnThreshold {
			continue
		}
		sortedSHAs := append([]string(nil), shas...)
		sort.Strings(sortedSHAs)
		out = append(out, Finding{
			Class:  ClassRepeatFixChurn,
			Ref:    pkg,
			Detail: fmt.Sprintf("%d fix commits touched %s (%s)", len(shas), pkg, strings.Join(sortedSHAs, ", ")),
			Weight: len(shas),
		})
	}
	SortFindings(out)
	return out
}

func isFixSubject(subject string) bool {
	s := strings.ToLower(strings.TrimSpace(subject))
	return strings.HasPrefix(s, "fix:") || strings.HasPrefix(s, "fix(") || strings.HasPrefix(s, "fix!:")
}

func topLevelPackageDir(file string) string {
	slash := strings.TrimPrefix(filepath.ToSlash(strings.TrimSpace(file)), "./")
	if slash == "" {
		return ""
	}
	dir := path.Dir(slash)
	if dir == "." || dir == "" {
		return "."
	}
	parts := strings.Split(dir, "/")
	if len(parts) >= 2 {
		return parts[0] + "/" + parts[1]
	}
	return parts[0]
}

func structuralCatalogFindings(root string) []Finding {
	var cat clonescan.PatternCatalog
	var err error
	for _, rel := range []string{filepath.Join("docs", "patterns", "catalog.json"), filepath.Join(".fak", "patterns", "catalog.json")} {
		cat, err = clonescan.LoadCatalog(filepath.Join(root, rel))
		if err == nil {
			break
		}
	}
	if err != nil || len(cat.Patterns) == 0 {
		return nil
	}
	out := make([]Finding, 0, len(cat.Patterns))
	for _, p := range cat.Patterns {
		cls := ClassStructuralClone
		if p.Category == clonescan.CategoryTestHarness {
			cls = ClassTestHarnessClone
		}
		weight := p.Support * p.TotalLOC
		if weight < p.Support {
			weight = p.Support
		}
		if weight < 1 {
			weight = 1
		}
		detail := fmt.Sprintf("%s [%s/%s] support=%d loc=%d", p.ID, p.Status, p.Category, p.Support, p.TotalLOC)
		if p.CanonicalSeam != "" {
			detail += " seam=" + p.CanonicalSeam
		}
		mit := p.Remediation
		if mit == "" && p.CanonicalSeam != "" {
			mit = fmt.Sprintf("consolidate onto %s and verify with fak pattern check", p.CanonicalSeam)
		}
		out = append(out, Finding{
			Class:      cls,
			Ref:        p.ID,
			Detail:     detail,
			Mitigation: mit,
			Weight:     weight,
		})
	}
	SortFindings(out)
	return out
}
