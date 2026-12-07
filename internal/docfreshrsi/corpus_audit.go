package docfreshrsi

import (
	"fmt"
	"io/fs"
	"os"
	"path/filepath"
	"runtime"
	"sort"
	"strings"
	"sync"
	"sync/atomic"

	"github.com/anthony-chaudhary/fak/internal/modver"
)

var (
	maxCorpusDocs  = 50000
	maxCorpusBytes = 512 << 20
)

// CorpusAuditOptions controls the scope of a doc freshness corpus audit.
type CorpusAuditOptions struct {
	Root          string   `json:"root"`
	Globs         []string `json:"globs,omitempty"`
	TargetVersion string   `json:"target_version,omitempty"`
	CheckLinks    bool     `json:"check_links"`
	CheckClaims   bool     `json:"check_claims"`
	CheckModver   bool     `json:"check_modver"`
}

// StalePinFinding records an out-of-date release version pin within a document.
type StalePinFinding struct {
	DocPath string `json:"doc_path"`
	Found   string `json:"found"`
	Target  string `json:"target"`
	Line    int    `json:"line"`
}

// ModverFinding records the derived modver revision of a documentation module.
type ModverFinding struct {
	DocPath string `json:"doc_path"`
	Module  string `json:"module"`
	DocRev  int    `json:"doc_rev"`
}

// CorpusAuditReport records the complete health findings over a documentation corpus.
type CorpusAuditReport struct {
	TotalDocs          int               `json:"total_docs"`
	TotalDefects       int               `json:"total_defects"`
	OrientationMissing []string          `json:"orientation_missing,omitempty"`
	ReadNextMissing    []string          `json:"read_next_missing,omitempty"`
	StalePins          []StalePinFinding `json:"stale_pins,omitempty"`
	DanglingLinks      []string          `json:"dangling_links,omitempty"`
	VersionClaims      []VersionClaim    `json:"version_claims,omitempty"`
	ModverFindings     []ModverFinding   `json:"modver_findings,omitempty"`
	Fresh              bool              `json:"fresh"`
	Scorecard          Scorecard         `json:"scorecard"`
}

// CorpusRefreshReport records the outcome of applying kept mechanical improvements.
type CorpusRefreshReport struct {
	UpdatedDocs []string  `json:"updated_docs"`
	DebtBefore  int       `json:"debt_before"`
	DebtAfter   int       `json:"debt_after"`
	Verdicts    []Verdict `json:"verdicts,omitempty"`
}

// DefaultTargetVersion resolves the current release version from the workspace VERSION file.
func DefaultTargetVersion(root string) string {
	b, err := os.ReadFile(filepath.Join(root, "VERSION"))
	if err != nil {
		return "v0.1.0"
	}
	ver := strings.TrimSpace(string(b))
	if !strings.HasPrefix(ver, "v") {
		ver = "v" + ver
	}
	return ver
}

func shouldSkipCorpusDir(name string) bool {
	switch name {
	case ".git", ".worktrees", ".fak", ".dos", ".gotmp-main", "vendor", "node_modules", "testdata":
		return true
	}
	return strings.HasPrefix(name, "_")
}

// ScanCorpus walks root and builds an in-memory Corpus of tracked markdown documents.
func ScanCorpus(root string, globs []string) (Corpus, error) {
	c := make(Corpus)
	totalBytes := 0
	addDoc := func(slashRel string, b []byte) error {
		if prev, exists := c[slashRel]; exists {
			delta := len(b) - len(prev)
			if totalBytes+delta > maxCorpusBytes {
				return fmt.Errorf("corpus byte limit exceeded (%d > %d)", totalBytes+delta, maxCorpusBytes)
			}
			c[slashRel] = string(b)
			totalBytes += delta
			return nil
		}
		if len(c)+1 > maxCorpusDocs {
			return fmt.Errorf("corpus doc limit exceeded (%d > %d)", len(c)+1, maxCorpusDocs)
		}
		if totalBytes+len(b) > maxCorpusBytes {
			return fmt.Errorf("corpus byte limit exceeded (%d > %d)", totalBytes+len(b), maxCorpusBytes)
		}
		c[slashRel] = string(b)
		totalBytes += len(b)
		return nil
	}

	if len(globs) > 0 {
		for _, g := range globs {
			p := g
			if !filepath.IsAbs(p) {
				p = filepath.Join(root, g)
			}
			matches, err := filepath.Glob(p)
			if err != nil {
				continue
			}
			for _, m := range matches {
				rel, err := filepath.Rel(root, m)
				if err != nil {
					continue
				}
				slashRel := filepath.ToSlash(rel)
				if strings.HasSuffix(slashRel, ".md") {
					if len(c) >= maxCorpusDocs {
						return nil, fmt.Errorf("corpus doc limit exceeded (%d > %d)", len(c)+1, maxCorpusDocs)
					}
					b, err := os.ReadFile(m)
					if err == nil {
						if err := addDoc(slashRel, b); err != nil {
							return nil, err
						}
					}
				}
			}
		}
		return c, nil
	}

	type corpusFile struct {
		rel  string
		path string
	}
	var files []corpusFile
	err := filepath.WalkDir(root, func(path string, d fs.DirEntry, err error) error {
		if err != nil {
			return nil
		}
		name := d.Name()
		if d.IsDir() {
			if path != root && shouldSkipCorpusDir(name) {
				return filepath.SkipDir
			}
			return nil
		}
		if !strings.HasSuffix(strings.ToLower(name), ".md") {
			return nil
		}
		rel, err := filepath.Rel(root, path)
		if err != nil {
			return nil
		}
		if len(files) >= maxCorpusDocs {
			return fmt.Errorf("corpus doc limit exceeded (%d > %d)", len(files)+1, maxCorpusDocs)
		}
		files = append(files, corpusFile{rel: filepath.ToSlash(rel), path: path})
		return nil
	})
	if err != nil {
		return c, err
	}
	if len(files) == 0 {
		return c, nil
	}

	type readResult struct {
		data string
		ok   bool
	}
	results := make([]readResult, len(files))
	workers := corpusWorkers(len(files))
	if workers == 1 {
		for i, f := range files {
			if b, rerr := os.ReadFile(f.path); rerr == nil {
				results[i] = readResult{data: string(b), ok: true}
			}
		}
	} else {
		var next atomic.Int64
		var wg sync.WaitGroup
		wg.Add(workers)
		for w := 0; w < workers; w++ {
			go func() {
				defer wg.Done()
				for {
					idx := int(next.Add(1) - 1)
					if idx >= len(files) {
						return
					}
					if b, rerr := os.ReadFile(files[idx].path); rerr == nil {
						results[idx] = readResult{data: string(b), ok: true}
					}
				}
			}()
		}
		wg.Wait()
	}

	addDocStr := func(slashRel, s string) error {
		if prev, exists := c[slashRel]; exists {
			delta := len(s) - len(prev)
			if totalBytes+delta > maxCorpusBytes {
				return fmt.Errorf("corpus byte limit exceeded (%d > %d)", totalBytes+delta, maxCorpusBytes)
			}
			c[slashRel] = s
			totalBytes += delta
			return nil
		}
		if len(c)+1 > maxCorpusDocs {
			return fmt.Errorf("corpus doc limit exceeded (%d > %d)", len(c)+1, maxCorpusDocs)
		}
		if totalBytes+len(s) > maxCorpusBytes {
			return fmt.Errorf("corpus byte limit exceeded (%d > %d)", totalBytes+len(s), maxCorpusBytes)
		}
		c[slashRel] = s
		totalBytes += len(s)
		return nil
	}

	for i, f := range files {
		if !results[i].ok {
			continue
		}
		s := results[i].data
		results[i].data = ""
		if err := addDocStr(f.rel, s); err != nil {
			return c, err
		}
	}
	return c, nil
}

func corpusWorkers(n int) int {
	if n <= 1 {
		return 1
	}
	w := runtime.GOMAXPROCS(0)
	if w > 8 {
		w = 8
	}
	if w < 1 {
		w = 1
	}
	if n < w {
		return n
	}
	return w
}

func findStalePins(docPath, body, targetVersion string) []StalePinFinding {
	if !strings.Contains(body, "v") {
		return nil
	}
	locs := versionRe.FindAllStringIndex(body, -1)
	if len(locs) == 0 {
		return nil
	}
	var out []StalePinFinding
	line := 1
	prev := 0
	for _, loc := range locs {
		m := body[loc[0]:loc[1]]
		if m == targetVersion {
			continue
		}
		line += strings.Count(body[prev:loc[0]], "\n")
		prev = loc[0]
		out = append(out, StalePinFinding{
			DocPath: docPath,
			Found:   m,
			Target:  targetVersion,
			Line:    line,
		})
	}
	return out
}

// AuditCorpus evaluates mechanical defects, broken links, version claims, and modver drift.
func AuditCorpus(root string, c Corpus, tgt Target, opts CorpusAuditOptions) CorpusAuditReport {
	keys := sortedKeys(c)

	type docAuditResult struct {
		missingOrientation bool
		missingReadNext    bool
		stalePins          []StalePinFinding
		claims             []VersionClaim
	}
	docResults := make([]docAuditResult, len(keys))
	workers := corpusWorkers(len(keys))
	auditOne := func(i int) {
		k := keys[i]
		body := c[k]
		res := docAuditResult{
			missingOrientation: !hasOrientation(body),
			missingReadNext:    !hasReadNext(body),
			stalePins:          findStalePins(k, body, tgt.Version),
		}
		if opts.CheckClaims {
			res.claims = ScanVersionClaims(k, body)
		}
		docResults[i] = res
	}
	if workers == 1 {
		for i := range keys {
			auditOne(i)
		}
	} else {
		var next atomic.Int64
		var wg sync.WaitGroup
		wg.Add(workers)
		for w := 0; w < workers; w++ {
			go func() {
				defer wg.Done()
				for {
					idx := int(next.Add(1) - 1)
					if idx >= len(keys) {
						return
					}
					auditOne(idx)
				}
			}()
		}
		wg.Wait()
	}

	report := CorpusAuditReport{
		TotalDocs: len(keys),
	}
	for i, k := range keys {
		res := docResults[i]
		if res.missingOrientation {
			report.OrientationMissing = append(report.OrientationMissing, k)
		}
		if res.missingReadNext {
			report.ReadNextMissing = append(report.ReadNextMissing, k)
		}
		if len(res.stalePins) > 0 {
			report.StalePins = append(report.StalePins, res.stalePins...)
		}
		if len(res.claims) > 0 {
			report.VersionClaims = append(report.VersionClaims, res.claims...)
		}
	}
	report.TotalDefects = len(report.OrientationMissing) + len(report.ReadNextMissing) + len(report.StalePins)

	if opts.CheckLinks {
		ok, dangling := AuditCorpusLinks(root, c)
		if !ok {
			report.DanglingLinks = dangling
		}
	}

	if opts.CheckModver {
		ledgerPath := filepath.Join(root, "docs", "nightrun", "module-versions.jsonl")
		if ledgerBytes, err := os.ReadFile(ledgerPath); err == nil {
			revs := modver.DocRevsForPathsFromLedger(ledgerBytes, keys)
			for _, k := range keys {
				if mod, ok := modver.DocModule(k); ok {
					if rev, found := revs[k]; found {
						report.ModverFindings = append(report.ModverFindings, ModverFinding{
							DocPath: k,
							Module:  mod,
							DocRev:  rev,
						})
					}
				}
			}
		}
	}

	report.Fresh = (report.TotalDefects == 0 && len(report.DanglingLinks) == 0)

	report.Scorecard = Scorecard{
		Name:  "doc_freshness_debt",
		Value: float64(report.TotalDefects),
		Grade: "fresh",
		Components: []ScoreComponent{
			{Name: "total_docs", Value: float64(report.TotalDocs), Unit: "docs"},
			{Name: "total_defects", Value: float64(report.TotalDefects), Unit: "defects"},
			{Name: "orientation_missing", Value: float64(len(report.OrientationMissing)), Unit: "docs"},
			{Name: "read_next_missing", Value: float64(len(report.ReadNextMissing)), Unit: "docs"},
			{Name: "stale_pins", Value: float64(len(report.StalePins)), Unit: "pins"},
			{Name: "dangling_links", Value: float64(len(report.DanglingLinks)), Unit: "refs"},
			{Name: "unpointed_claims", Value: float64(len(report.VersionClaims)), Unit: "claims"},
		},
	}
	if !report.Fresh {
		report.Scorecard.Grade = "stale"
	}

	return report
}

// AuditCorpusLinks verifies internal links and anchors across the corpus with disk fallback.
func AuditCorpusLinks(root string, c Corpus) (bool, []string) {
	idx := newCorpusIndex(c)
	statCache := make(map[string]bool)
	ok := true
	var dangling []string
	for _, k := range idx.keys {
		for _, tgt := range linkTargets(c[k]) {
			if !resolvesWithDiskCached(idx, root, k, tgt, statCache) {
				ok = false
				dangling = append(dangling, k+" -> "+tgt)
			}
		}
	}
	return ok, dangling
}

func resolvesWithDisk(c Corpus, root, fromKey, target string) bool {
	return resolvesWithDiskCached(newCorpusIndex(c), root, fromKey, target, nil)
}

func statExistsCached(path string, cache map[string]bool) bool {
	if cache != nil {
		if exists, ok := cache[path]; ok {
			return exists
		}
	}
	_, err := os.Stat(path)
	exists := err == nil
	if cache != nil {
		cache[path] = exists
	}
	return exists
}

func resolvesWithDiskCached(idx *corpusIndex, root, fromKey, target string, statCache map[string]bool) bool {
	if idx.resolves(fromKey, target) {
		return true
	}
	if target == "" {
		return false
	}
	if isExternal(target) {
		return true
	}
	filePart := target
	if i := strings.IndexByte(target, '#'); i >= 0 {
		filePart = target[:i]
	}
	if filePart == "" {
		return false
	}
	if root == "" {
		return false
	}

	docDir := filepath.Dir(filepath.Join(root, filepath.FromSlash(fromKey)))
	candidatePath := filepath.Join(docDir, filepath.FromSlash(filePart))
	if statExistsCached(candidatePath, statCache) {
		return true
	}

	rootPath := filepath.Join(root, filepath.FromSlash(filePart))
	if statExistsCached(rootPath, statCache) {
		return true
	}

	return false
}

// RefreshCorpus applies kept mechanical fixes through shipgate evaluation and writes kept updates.
func RefreshCorpus(root string, c Corpus, tgt Target, dryRun bool) (CorpusRefreshReport, error) {
	beforeDebt := Debt(c, tgt)
	refreshedCorpus, verdicts := Refresh(c, tgt)
	afterDebt := Debt(refreshedCorpus, tgt)

	var updated []string
	for _, k := range sortedKeys(refreshedCorpus) {
		if refreshedCorpus[k] != c[k] {
			updated = append(updated, k)
			if !dryRun && root != "" {
				fullPath := filepath.Join(root, filepath.FromSlash(k))
				if err := os.WriteFile(fullPath, []byte(refreshedCorpus[k]), 0644); err != nil {
					return CorpusRefreshReport{}, err
				}
			}
		}
	}
	sort.Strings(updated)

	return CorpusRefreshReport{
		UpdatedDocs: updated,
		DebtBefore:  beforeDebt,
		DebtAfter:   afterDebt,
		Verdicts:    verdicts,
	}, nil
}
