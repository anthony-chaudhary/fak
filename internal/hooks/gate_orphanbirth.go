package hooks

import (
	"fmt"
	"go/parser"
	"go/token"
	"path"
	"path/filepath"
	"regexp"
	"sort"
	"strconv"
	"strings"
	"time"
)

const (
	orphanBirthGate = "ORPHAN_BIRTH"
	wiringTicketTTL = 30 * 24 * time.Hour
)

var (
	wiringTicketRE = regexp.MustCompile(`(?m)^\s*//\s*fak:wiring-ticket\s+(\S+)\s+expires=(\d{4}-\d{2}-\d{2})\b`)
	pyPortOfRE     = regexp.MustCompile(`(?i)\bGo port of\s+(tools/[A-Za-z0-9_./-]+\.py)\b`)
	sunsetHeaderRE = regexp.MustCompile(`(?im)^\s*//\s*fak:sunset\s+(tools/[A-Za-z0-9_./-]+\.py)\b`)
	tombstoneRE    = regexp.MustCompile(`(?i)(strix[1-3]|owned-rtx5090-raider|boostrun|qwen2\.?5)`)
	guardPathRE    = regexp.MustCompile(`(?i)(?:^|/)(?:[^/]*(?:guard|lint|tombstone)[^/]*)$`)
)

func CheckOrphanBirth(d *StagedDiff) ([]Finding, error) {
	return checkOrphanBirthAt(d, time.Now().UTC())
}

func checkOrphanBirthAt(d *StagedDiff, now time.Time) ([]Finding, error) {
	if d == nil {
		return nil, nil
	}
	added := orphanBirthAddedSet(d)
	indexSet := orphanBirthIndexSet(d)

	var findings []Finding
	findings = append(findings, checkStrandedPackages(d, added, indexSet, now)...)
	findings = append(findings, checkPortAndDelete(d, added, indexSet)...)
	findings = append(findings, checkTombstoneBirth(d, added)...)

	sort.Slice(findings, func(i, j int) bool {
		if findings[i].File != findings[j].File {
			return findings[i].File < findings[j].File
		}
		if findings[i].Line != findings[j].Line {
			return findings[i].Line < findings[j].Line
		}
		return findings[i].Detail < findings[j].Detail
	})
	d.NoteCandidates(orphanBirthGate, len(added), "newly added files")
	return findings, nil
}

func orphanBirthAddedSet(d *StagedDiff) map[string]bool {
	out := make(map[string]bool, len(d.AddedPaths)+len(d.AddedRenamedPaths))
	for _, raw := range d.AddedPaths {
		if p := normalizeSlashPath(raw); p != "" {
			out[p] = true
		}
	}
	for _, raw := range d.AddedRenamedPaths {
		if p := normalizeSlashPath(raw); p != "" {
			out[p] = true
		}
	}
	return out
}

func orphanBirthIndexSet(d *StagedDiff) map[string]bool {
	out := make(map[string]bool, len(d.IndexPaths))
	for _, raw := range d.IndexPaths {
		if p := normalizeSlashPath(raw); p != "" {
			out[p] = true
		}
	}
	return out
}

func normalizeSlashPath(p string) string {
	return strings.TrimPrefix(filepath.ToSlash(strings.ReplaceAll(p, "\\", "/")), "./")
}

func isNonTestInternalGo(p string) bool {
	return strings.HasPrefix(p, "internal/") && strings.HasSuffix(p, ".go") && !strings.HasSuffix(p, "_test.go")
}

func checkStrandedPackages(d *StagedDiff, added, indexSet map[string]bool, now time.Time) []Finding {
	existingPkg := make(map[string]bool)
	for p := range indexSet {
		if isNonTestInternalGo(p) && !added[p] {
			existingPkg[path.Dir(p)] = true
		}
	}

	newPkgFiles := make(map[string][]string)
	for p := range added {
		if isNonTestInternalGo(p) {
			pkgDir := path.Dir(p)
			if !existingPkg[pkgDir] {
				newPkgFiles[pkgDir] = append(newPkgFiles[pkgDir], p)
			}
		}
	}
	if len(newPkgFiles) == 0 {
		return nil
	}

	importers := collectInternalImporters(d, added)
	today := time.Date(now.Year(), now.Month(), now.Day(), 0, 0, 0, 0, time.UTC)

	var pkgDirs []string
	for pkgDir := range newPkgFiles {
		pkgDirs = append(pkgDirs, pkgDir)
	}
	sort.Strings(pkgDirs)

	var findings []Finding
	for _, pkgDir := range pkgDirs {
		if hasExternalImporter(importers, pkgDir) {
			continue
		}
		files := newPkgFiles[pkgDir]
		sort.Strings(files)
		ok, ticketErr := hasValidWiringTicket(d, files, today)
		if ok {
			continue
		}
		detail := fmt.Sprintf("new package %s/ has no non-test importer in cmd/ or another internal/ package in this diff", pkgDir)
		if ticketErr != "" {
			detail += " (" + ticketErr + ")"
		} else {
			detail += "; wire an importer or add `// fak:wiring-ticket <id> expires=YYYY-MM-DD` (<= 30d TTL)"
		}
		findings = append(findings, Finding{
			Gate:   orphanBirthGate,
			File:   pkgDir + "/",
			Detail: detail,
		})
	}
	return findings
}

func collectInternalImporters(d *StagedDiff, added map[string]bool) map[string]map[string]bool {
	candidates := make(map[string]bool)
	for _, raw := range d.StagedPaths {
		candidates[normalizeSlashPath(raw)] = true
	}
	for p := range added {
		candidates[p] = true
	}

	importers := make(map[string]map[string]bool)
	fset := token.NewFileSet()
	for p := range candidates {
		if !strings.HasSuffix(p, ".go") || strings.HasSuffix(p, "_test.go") {
			continue
		}
		if !strings.HasPrefix(p, "cmd/") && !strings.HasPrefix(p, "internal/") {
			continue
		}
		src, ok := d.FileBytes(p)
		if !ok {
			continue
		}
		f, err := parser.ParseFile(fset, p, src, parser.ImportsOnly)
		if err != nil {
			continue
		}
		importerDir := path.Dir(p)
		for _, imp := range f.Imports {
			val, err := strconv.Unquote(imp.Path.Value)
			if err != nil {
				continue
			}
			if !strings.HasPrefix(val, modulePkgPrefix) {
				continue
			}
			targetDir := strings.TrimSuffix(strings.TrimPrefix(val, modulePkgPrefix), "/")
			if importers[targetDir] == nil {
				importers[targetDir] = make(map[string]bool)
			}
			importers[targetDir][importerDir] = true
		}
	}
	return importers
}

func hasExternalImporter(importers map[string]map[string]bool, pkgDir string) bool {
	for importerDir := range importers[pkgDir] {
		if importerDir != pkgDir {
			return true
		}
	}
	return false
}

func hasValidWiringTicket(d *StagedDiff, files []string, today time.Time) (bool, string) {
	var firstErr string
	for _, f := range files {
		src, ok := d.FileBytes(f)
		if !ok {
			continue
		}
		for _, m := range wiringTicketRE.FindAllSubmatch(src, -1) {
			exp, err := time.Parse("2006-01-02", string(m[2]))
			if err != nil {
				if firstErr == "" {
					firstErr = fmt.Sprintf("invalid wiring-ticket date %q", string(m[2]))
				}
				continue
			}
			if exp.Before(today) {
				if firstErr == "" {
					firstErr = fmt.Sprintf("wiring-ticket %s expired on %s", string(m[1]), string(m[2]))
				}
				continue
			}
			if exp.Sub(today) > wiringTicketTTL {
				if firstErr == "" {
					firstErr = fmt.Sprintf("wiring-ticket %s expires on %s (> 30d TTL)", string(m[1]), string(m[2]))
				}
				continue
			}
			return true, ""
		}
	}
	return false, firstErr
}

func checkPortAndDelete(d *StagedDiff, added, indexSet map[string]bool) []Finding {
	var addedGo []string
	for p := range added {
		if strings.HasSuffix(p, ".go") {
			addedGo = append(addedGo, p)
		}
	}
	sort.Strings(addedGo)

	sunsetDocs := loadSunsetDocs(d)
	var findings []Finding
	for _, p := range addedGo {
		src, ok := d.FileBytes(p)
		if !ok {
			continue
		}
		lines := strings.Split(string(src), "\n")
		inlineSunsets := make(map[string]bool)
		for _, m := range sunsetHeaderRE.FindAllSubmatch(src, -1) {
			inlineSunsets[string(m[1])] = true
		}
		for idx, line := range lines {
			m := pyPortOfRE.FindStringSubmatch(line)
			if m == nil {
				continue
			}
			pyPath := m[1]
			if !pyStillPresent(d, indexSet, pyPath) {
				continue
			}
			if inlineSunsets[pyPath] || strings.Contains(sunsetDocs, pyPath) {
				continue
			}
			findings = append(findings, Finding{
				Gate:   orphanBirthGate,
				File:   p,
				Line:   idx + 1,
				Detail: fmt.Sprintf("declares Go port of %s, but %s is still present without deletion or sunset entry", pyPath, pyPath),
			})
		}
	}
	return findings
}

func pyStillPresent(d *StagedDiff, indexSet map[string]bool, pyPath string) bool {
	if len(indexSet) > 0 {
		return indexSet[pyPath]
	}
	_, ok := d.FileBytes(pyPath)
	return ok
}

func loadSunsetDocs(d *StagedDiff) string {
	var b strings.Builder
	for _, candidate := range []string{"tools/SUNSET.md", "SUNSET.md"} {
		if data, ok := d.FileBytes(candidate); ok {
			b.Write(data)
			b.WriteByte('\n')
		}
	}
	return b.String()
}

func checkTombstoneBirth(d *StagedDiff, added map[string]bool) []Finding {
	var paths []string
	for p := range added {
		paths = append(paths, p)
	}
	sort.Strings(paths)

	allowlist := loadTombstoneAllowlist(d)
	var findings []Finding
	for _, p := range paths {
		if !tombstoneRE.MatchString(p) {
			continue
		}
		if isTombstoneAllowlisted(p, allowlist) {
			continue
		}
		findings = append(findings, Finding{
			Gate:   orphanBirthGate,
			File:   p,
			Detail: fmt.Sprintf("newly added path %s matches retired tombstone pattern outside guard/lint allowlist", p),
		})
	}
	return findings
}

func loadTombstoneAllowlist(d *StagedDiff) map[string]bool {
	out := make(map[string]bool)
	for _, candidate := range []string{"tools/tombstone-allowlist.txt", ".fak/tombstone-allowlist"} {
		data, ok := d.FileBytes(candidate)
		if !ok {
			continue
		}
		for _, raw := range strings.Split(string(data), "\n") {
			line := strings.TrimSpace(raw)
			if line == "" || strings.HasPrefix(line, "#") {
				continue
			}
			out[normalizeSlashPath(line)] = true
		}
	}
	return out
}

func isTombstoneAllowlisted(p string, allowlist map[string]bool) bool {
	if allowlist[p] {
		return true
	}
	if strings.HasPrefix(p, "internal/hooks/") ||
		strings.HasPrefix(p, "internal/lint/") ||
		strings.HasPrefix(p, "internal/guard/") ||
		strings.Contains(p, "/testdata/") ||
		strings.HasPrefix(p, "testdata/") {
		return true
	}
	return guardPathRE.MatchString(p)
}
