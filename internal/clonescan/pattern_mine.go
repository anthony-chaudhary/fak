package clonescan

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"time"
)

type PatternStatus string

const (
	StatusObserved      PatternStatus = "OBSERVED"
	StatusCanonicalized PatternStatus = "CANONICALIZED"
	StatusRatcheted     PatternStatus = "RATCHETED"
)

type PatternCategory string

const (
	CategoryProdClone   PatternCategory = "prod-clone"
	CategoryTestHarness PatternCategory = "test-harness"
	CategoryCLIPlumbing PatternCategory = "cli-plumbing"
	CategoryBackendTwin PatternCategory = "backend-twin"
	CategoryModelFamily PatternCategory = "model-family"
)

const (
	PatternCatalogSchema = "fak-pattern-catalog/v1"
	maxPatternWindowKeys = 16
)

type PatternSite struct {
	File      string `json:"file"`
	StartLine int    `json:"start_line"`
	EndLine   int    `json:"end_line"`
	Windows   int    `json:"windows"`
}

type LearnedPattern struct {
	ID            string          `json:"id"`
	SignatureHash string          `json:"signature_hash"`
	WindowKeys    []string        `json:"window_keys"`
	Category      PatternCategory `json:"category"`
	Status        PatternStatus   `json:"status"`
	Support       int             `json:"support"`
	TotalLOC      int             `json:"total_loc"`
	CanonicalSeam string          `json:"canonical_seam,omitempty"`
	Remediation   string          `json:"remediation,omitempty"`
	SampleLine    string          `json:"sample_line,omitempty"`
	Sites         []PatternSite   `json:"sites"`
}

type PatternCatalog struct {
	Schema      string           `json:"schema"`
	GeneratedAt string           `json:"generated_at"`
	Scope       string           `json:"scope"`
	Patterns    []LearnedPattern `json:"patterns"`
}

type MineOptions struct {
	IncludeTests       bool
	MinSupport         int
	MaxPatterns        int
	MaxSitesPerPattern int
	Scope              string
}

type PatternHit struct {
	PatternID      string          `json:"pattern_id"`
	Status         PatternStatus   `json:"status"`
	Category       PatternCategory `json:"category"`
	Support        int             `json:"support"`
	CanonicalSeam  string          `json:"canonical_seam,omitempty"`
	Remediation    string          `json:"remediation,omitempty"`
	MatchedWindows int             `json:"matched_windows"`
	StartLine      int             `json:"start_line"`
	EndLine        int             `json:"end_line"`
}

type keyTracker struct {
	firstSite  PatternSite
	firstPos   int
	sampleLine string
	cliCue     bool
	sites      []PatternSite
}

type orderedWindowKey struct {
	key string
	pos int
}

type patternCluster struct {
	sites      []PatternSite
	keys       []orderedWindowKey
	sampleLine string
	cliCue     bool
}

func normalizeMineOptions(opts MineOptions) MineOptions {
	if opts.MinSupport <= 0 {
		opts.MinSupport = 3
	}
	if opts.MaxPatterns <= 0 {
		opts.MaxPatterns = 100
	}
	if opts.MaxSitesPerPattern <= 0 {
		opts.MaxSitesPerPattern = 20
	}
	return opts
}

func extractSampleLine(src string, startLine, endLine int) string {
	if startLine <= 0 {
		startLine = 1
	}
	if endLine < startLine {
		endLine = startLine
	}
	curLine := 1
	i := 0
	n := len(src)
	for i < n && curLine < startLine {
		if src[i] == '\n' {
			curLine++
		}
		i++
	}
	fallback := ""
	for i < n && curLine <= endLine {
		j := strings.IndexByte(src[i:], '\n')
		var line string
		if j < 0 {
			line = src[i:]
			i = n
		} else {
			line = src[i : i+j]
			i += j + 1
		}
		trimmed := strings.TrimSpace(line)
		if trimmed != "" {
			if len(trimmed) > 120 {
				trimmed = trimmed[:120]
			}
			if !strings.HasPrefix(trimmed, "//") && !strings.HasPrefix(trimmed, "/*") && !strings.HasPrefix(trimmed, "*") {
				return strings.Clone(trimmed)
			}
			if fallback == "" {
				fallback = strings.Clone(trimmed)
			}
		}
		curLine++
	}
	return fallback
}

func MinePatterns(files []string, readFile func(string) (string, bool), opts MineOptions) PatternCatalog {
	opts = normalizeMineOptions(opts)
	ordered := orderedUniqueFiles(files, opts.IncludeTests)
	trackers := make(map[string]*keyTracker)

	type fileSpan struct {
		lo       int
		hi       int
		count    int
		firstPos int
		cliCue   bool
	}

	for _, rel := range ordered {
		src, ok := readFile(rel)
		if !ok {
			continue
		}
		toks := goTokens(src, false)
		keys, spans := qualifyingAlphaWindows(toks, WindowTokens, MinLogicTokens)
		if len(keys) == 0 {
			continue
		}
		cmdFile := isCmdPath(rel)
		perFile := make(map[string]fileSpan, len(keys))
		for idx, k := range keys {
			sp := spans[idx]
			cue := cmdFile && windowHasCLICue(toks, idx, WindowTokens)
			fs, exists := perFile[k]
			if !exists {
				perFile[k] = fileSpan{lo: sp[0], hi: sp[1], count: 1, firstPos: idx, cliCue: cue}
			} else {
				if sp[0] < fs.lo {
					fs.lo = sp[0]
				}
				if sp[1] > fs.hi {
					fs.hi = sp[1]
				}
				fs.count++
				if cue {
					fs.cliCue = true
				}
				perFile[k] = fs
			}
		}
		for k, fs := range perFile {
			site := PatternSite{File: rel, StartLine: fs.lo, EndLine: fs.hi, Windows: fs.count}
			tr, exists := trackers[k]
			if !exists {
				sample := ""
				if opts.MinSupport == 1 {
					sample = extractSampleLine(src, fs.lo, fs.hi)
				}
				trackers[k] = &keyTracker{firstSite: site, firstPos: fs.firstPos, sampleLine: sample, cliCue: fs.cliCue}
			} else {
				if tr.sites == nil {
					tr.sites = []PatternSite{tr.firstSite, site}
				} else {
					tr.sites = append(tr.sites, site)
				}
				if fs.cliCue {
					tr.cliCue = true
				}
				if tr.sampleLine == "" {
					tr.sampleLine = extractSampleLine(src, fs.lo, fs.hi)
				}
			}
		}
	}

	type freqEntry struct {
		key        string
		sites      []PatternSite
		firstPos   int
		sampleLine string
		cliCue     bool
	}
	byFileSet := make(map[string][]freqEntry)
	for k, tr := range trackers {
		var sites []PatternSite
		if tr.sites == nil {
			if opts.MinSupport > 1 {
				continue
			}
			sites = []PatternSite{tr.firstSite}
		} else {
			if len(tr.sites) < opts.MinSupport {
				continue
			}
			sites = tr.sites
		}
		var b strings.Builder
		for i, s := range sites {
			if i > 0 {
				b.WriteByte('\x00')
			}
			b.WriteString(s.File)
		}
		sig := b.String()
		byFileSet[sig] = append(byFileSet[sig], freqEntry{
			key:        k,
			sites:      sites,
			firstPos:   tr.firstPos,
			sampleLine: tr.sampleLine,
			cliCue:     tr.cliCue,
		})
	}
	trackers = nil

	var fileSetKeys []string
	for sig := range byFileSet {
		fileSetKeys = append(fileSetKeys, sig)
	}
	sort.Strings(fileSetKeys)

	var clusters []*patternCluster
	for _, sig := range fileSetKeys {
		entries := byFileSet[sig]
		sort.Slice(entries, func(i, j int) bool {
			if entries[i].sites[0].StartLine != entries[j].sites[0].StartLine {
				return entries[i].sites[0].StartLine < entries[j].sites[0].StartLine
			}
			if entries[i].sites[0].EndLine != entries[j].sites[0].EndLine {
				return entries[i].sites[0].EndLine < entries[j].sites[0].EndLine
			}
			if entries[i].firstPos != entries[j].firstPos {
				return entries[i].firstPos < entries[j].firstPos
			}
			return entries[i].key < entries[j].key
		})
		var groupClusters []*patternCluster
		for _, e := range entries {
			merged := false
			for _, cl := range groupClusters {
				if allSitesOverlap(cl.sites, e.sites) {
					for idx := range cl.sites {
						if e.sites[idx].StartLine < cl.sites[idx].StartLine {
							cl.sites[idx].StartLine = e.sites[idx].StartLine
						}
						if e.sites[idx].EndLine > cl.sites[idx].EndLine {
							cl.sites[idx].EndLine = e.sites[idx].EndLine
						}
						cl.sites[idx].Windows += e.sites[idx].Windows
					}
					cl.keys = append(cl.keys, orderedWindowKey{key: e.key, pos: e.firstPos})
					if cl.sampleLine == "" {
						cl.sampleLine = e.sampleLine
					}
					if e.cliCue {
						cl.cliCue = true
					}
					merged = true
					break
				}
			}
			if !merged {
				sitesCopy := make([]PatternSite, len(e.sites))
				copy(sitesCopy, e.sites)
				groupClusters = append(groupClusters, &patternCluster{
					sites:      sitesCopy,
					keys:       []orderedWindowKey{{key: e.key, pos: e.firstPos}},
					sampleLine: e.sampleLine,
					cliCue:     e.cliCue,
				})
			}
		}
		clusters = append(clusters, groupClusters...)
	}

	sort.Slice(clusters, func(i, j int) bool {
		if len(clusters[i].sites) != len(clusters[j].sites) {
			return len(clusters[i].sites) > len(clusters[j].sites)
		}
		if len(clusters[i].keys) != len(clusters[j].keys) {
			return len(clusters[i].keys) > len(clusters[j].keys)
		}
		if clusters[i].sites[0].File != clusters[j].sites[0].File {
			return clusters[i].sites[0].File < clusters[j].sites[0].File
		}
		return clusters[i].sites[0].StartLine < clusters[j].sites[0].StartLine
	})

	var retained []*patternCluster
	for _, sub := range clusters {
		subsumed := false
		for _, parent := range retained {
			if sitesSubsumedBy(sub.sites, parent.sites) {
				parent.keys = append(parent.keys, sub.keys...)
				if sub.cliCue {
					parent.cliCue = true
				}
				subsumed = true
				break
			}
		}
		if !subsumed {
			retained = append(retained, sub)
		}
	}

	patterns := make([]LearnedPattern, 0, len(retained))
	for _, cl := range retained {
		repKeys := sampleRepresentativeKeys(cl.keys, maxPatternWindowKeys)
		sigHash := patternSignatureHash(repKeys)
		id := "PAT-" + sigHash[:8]
		totalLOC := 0
		for _, s := range cl.sites {
			totalLOC += s.EndLine - s.StartLine + 1
		}
		sites := make([]PatternSite, len(cl.sites))
		copy(sites, cl.sites)
		sort.Slice(sites, func(i, j int) bool {
			if sites[i].File != sites[j].File {
				return sites[i].File < sites[j].File
			}
			return sites[i].StartLine < sites[j].StartLine
		})
		support := len(sites)
		cat := classifyPatternCategory(sites, cl.sampleLine, repKeys, cl.cliCue)
		if opts.MaxSitesPerPattern > 0 && len(sites) > opts.MaxSitesPerPattern {
			sites = sites[:opts.MaxSitesPerPattern]
		}
		patterns = append(patterns, LearnedPattern{
			ID:            id,
			SignatureHash: sigHash,
			WindowKeys:    repKeys,
			Category:      cat,
			Status:        StatusObserved,
			Support:       support,
			TotalLOC:      totalLOC,
			SampleLine:    cl.sampleLine,
			Sites:         sites,
		})
	}

	sortPatterns(patterns)
	if opts.MaxPatterns > 0 && len(patterns) > opts.MaxPatterns {
		patterns = patterns[:opts.MaxPatterns]
	}

	return PatternCatalog{
		Schema:      PatternCatalogSchema,
		GeneratedAt: time.Now().UTC().Format(time.RFC3339),
		Scope:       opts.Scope,
		Patterns:    patterns,
	}
}

func allSitesOverlap(a, b []PatternSite) bool {
	if len(a) != len(b) {
		return false
	}
	for i := range a {
		if a[i].File != b[i].File {
			return false
		}
		if a[i].StartLine > b[i].EndLine || b[i].StartLine > a[i].EndLine {
			return false
		}
	}
	return true
}

func sitesSubsumedBy(sub, parent []PatternSite) bool {
	if len(sub) == 0 || len(sub) > len(parent) {
		return false
	}
	pIdx := 0
	for _, s := range sub {
		for pIdx < len(parent) && parent[pIdx].File < s.File {
			pIdx++
		}
		if pIdx >= len(parent) || parent[pIdx].File != s.File {
			return false
		}
		p := parent[pIdx]
		if s.StartLine > p.EndLine || p.StartLine > s.EndLine {
			return false
		}
	}
	return true
}

func sampleRepresentativeKeys(raw []orderedWindowKey, limit int) []string {
	sort.Slice(raw, func(i, j int) bool {
		if raw[i].pos != raw[j].pos {
			return raw[i].pos < raw[j].pos
		}
		return raw[i].key < raw[j].key
	})
	dedup := make([]string, 0, len(raw))
	seen := make(map[string]bool, len(raw))
	for _, r := range raw {
		if !seen[r.key] {
			seen[r.key] = true
			dedup = append(dedup, r.key)
		}
	}
	if limit <= 0 || len(dedup) <= limit {
		return dedup
	}
	out := make([]string, 0, limit)
	picked := make(map[int]bool, limit)
	for i := 0; i < limit; i++ {
		idx := i * (len(dedup) - 1) / (limit - 1)
		if !picked[idx] {
			picked[idx] = true
			out = append(out, dedup[idx])
		}
	}
	return out
}

func patternSignatureHash(keys []string) string {
	sorted := make([]string, len(keys))
	copy(sorted, keys)
	sort.Strings(sorted)
	h := sha256.New()
	for i, k := range sorted {
		if i > 0 {
			h.Write([]byte{'\n'})
		}
		h.Write([]byte(k))
	}
	return hex.EncodeToString(h.Sum(nil))
}

func isCmdPath(path string) bool {
	p := filepath.ToSlash(path)
	return strings.HasPrefix(p, "cmd/") || strings.Contains(p, "/cmd/")
}

var cliTokenCues = map[string]bool{
	"flag":          true,
	"FlagSet":       true,
	"NewFlagSet":    true,
	"PrintDefaults": true,
	"Usage":         true,
	"cobra":         true,
	"Args":          true,
	"subcommand":    true,
}

func windowHasCLICue(toks []token, start, windowLen int) bool {
	end := start + windowLen
	if end > len(toks) {
		end = len(toks)
	}
	for i := start; i < end; i++ {
		if cliTokenCues[toks[i].sym] {
			return true
		}
	}
	return false
}

func classifyPatternCategory(sites []PatternSite, sampleLine string, keys []string, cliCue bool) PatternCategory {
	if len(sites) == 0 {
		return CategoryProdClone
	}
	testCount := 0
	cmdCount := 0
	backendCount := 0
	modelCount := 0
	for _, s := range sites {
		p := filepath.ToSlash(s.File)
		if isTestGoFile(p) {
			testCount++
		}
		if isCmdPath(p) {
			cmdCount++
		}
		if hasBackendCue(p) {
			backendCount++
		}
		if strings.HasPrefix(p, "internal/model/") || strings.Contains(p, "/internal/model/") {
			modelCount++
		}
	}
	if testCount*2 >= len(sites) {
		return CategoryTestHarness
	}
	if cmdCount*2 >= len(sites) && (cliCue || hasCLICue(sampleLine, keys)) {
		return CategoryCLIPlumbing
	}
	if backendCount > 0 {
		return CategoryBackendTwin
	}
	if modelCount > 0 {
		return CategoryModelFamily
	}
	return CategoryProdClone
}

func hasBackendCue(p string) bool {
	lower := strings.ToLower(p)
	for _, cue := range []string{"cuda_", "vulkan_", "metal_", "_cuda.", "_vulkan.", "_metal.", "/cuda/", "/vulkan/", "/metal/"} {
		if strings.Contains(lower, cue) {
			return true
		}
	}
	return false
}

func hasCLICue(sampleLine string, keys []string) bool {
	lowerSample := strings.ToLower(sampleLine)
	cues := []string{"flag", "usage", "printdefaults", "args", "stderr", "stdout", "exit", "subcommand"}
	for _, cue := range cues {
		if strings.Contains(lowerSample, cue) {
			return true
		}
	}
	for _, k := range keys {
		lowerKey := strings.ToLower(k)
		for _, cue := range cues {
			if strings.Contains(lowerKey, cue) {
				return true
			}
		}
	}
	return false
}

func sortPatterns(patterns []LearnedPattern) {
	sort.Slice(patterns, func(i, j int) bool {
		si := patterns[i].Support * patterns[i].TotalLOC
		sj := patterns[j].Support * patterns[j].TotalLOC
		if si != sj {
			return si > sj
		}
		return patterns[i].ID < patterns[j].ID
	})
}

func MergeCatalog(existing, mined PatternCatalog) PatternCatalog {
	minedByID := make(map[string]LearnedPattern, len(mined.Patterns))
	minedBySig := make(map[string]LearnedPattern, len(mined.Patterns))
	for _, m := range mined.Patterns {
		if m.Status == "" {
			m.Status = StatusObserved
		}
		minedByID[m.ID] = m
		if m.SignatureHash != "" {
			minedBySig[m.SignatureHash] = m
		}
	}

	merged := make([]LearnedPattern, 0, len(existing.Patterns)+len(mined.Patterns))
	seenIDs := make(map[string]bool, len(existing.Patterns))
	seenSigs := make(map[string]bool, len(existing.Patterns))

	for _, ex := range existing.Patterns {
		if ex.Status != StatusCanonicalized && ex.Status != StatusRatcheted {
			continue
		}
		kept := ex
		if len(ex.WindowKeys) > 0 {
			kept.WindowKeys = append([]string(nil), ex.WindowKeys...)
		}
		if m, ok := minedByID[ex.ID]; ok {
			kept = mergeCuratedWithMined(kept, m)
			seenIDs[m.ID] = true
			if m.SignatureHash != "" {
				seenSigs[m.SignatureHash] = true
			}
		} else if ex.SignatureHash != "" {
			if m, ok := minedBySig[ex.SignatureHash]; ok {
				kept = mergeCuratedWithMined(kept, m)
				seenIDs[m.ID] = true
				seenSigs[m.SignatureHash] = true
			}
		}
		seenIDs[kept.ID] = true
		if kept.SignatureHash != "" {
			seenSigs[kept.SignatureHash] = true
		}
		merged = append(merged, kept)
	}

	for _, m := range mined.Patterns {
		if seenIDs[m.ID] || (m.SignatureHash != "" && seenSigs[m.SignatureHash]) {
			continue
		}
		if m.Status == "" {
			m.Status = StatusObserved
		}
		merged = append(merged, m)
	}

	sortPatterns(merged)
	genAt := mined.GeneratedAt
	if genAt == "" {
		genAt = existing.GeneratedAt
	}
	scope := mined.Scope
	if scope == "" {
		scope = existing.Scope
	}
	return PatternCatalog{
		Schema:      PatternCatalogSchema,
		GeneratedAt: genAt,
		Scope:       scope,
		Patterns:    merged,
	}
}

func mergeCuratedWithMined(curated, mined LearnedPattern) LearnedPattern {
	curated.Support = mined.Support
	curated.TotalLOC = mined.TotalLOC
	curated.Sites = mined.Sites
	if curated.SampleLine == "" {
		curated.SampleLine = mined.SampleLine
	}
	if curated.Category == "" {
		curated.Category = mined.Category
	}
	if len(curated.WindowKeys) == 0 {
		curated.WindowKeys = mined.WindowKeys
	}
	return curated
}

func isCanonicalSeamPath(selfPath, canonicalSeam string) bool {
	if selfPath == "" || canonicalSeam == "" {
		return false
	}
	normSelf := strings.TrimPrefix(filepath.ToSlash(selfPath), "./")
	normSeam := strings.TrimPrefix(filepath.ToSlash(canonicalSeam), "./")
	if normSelf == normSeam {
		return true
	}
	if !strings.HasSuffix(normSeam, ".go") {
		if idx := strings.LastIndex(normSeam, "."); idx > strings.LastIndex(normSeam, "/") {
			normSeam = normSeam[:idx]
		}
		normSeam = strings.TrimSuffix(normSeam, "/")
		if normSelf == normSeam || strings.HasPrefix(normSelf, normSeam+"/") {
			return true
		}
	}
	return false
}

func statusRank(s PatternStatus) int {
	switch s {
	case StatusRatcheted:
		return 2
	case StatusCanonicalized:
		return 1
	default:
		return 0
	}
}

func MatchAgainstCatalog(src, selfPath string, catalog PatternCatalog) []PatternHit {
	if len(catalog.Patterns) == 0 || src == "" {
		return nil
	}
	keys, spans := qualifyingAlphaWindows(goTokens(src, false), WindowTokens, MinLogicTokens)
	if len(keys) == 0 {
		return nil
	}
	byKey := make(map[string][]span, len(keys))
	for i, k := range keys {
		byKey[k] = append(byKey[k], spans[i])
	}
	var hits []PatternHit
	for _, p := range catalog.Patterns {
		if isCanonicalSeamPath(selfPath, p.CanonicalSeam) {
			continue
		}
		var lo, hi, matched int
		for _, wk := range p.WindowKeys {
			for _, s := range byKey[wk] {
				if matched == 0 {
					lo, hi = s[0], s[1]
				} else {
					if s[0] < lo {
						lo = s[0]
					}
					if s[1] > hi {
						hi = s[1]
					}
				}
				matched++
			}
		}
		if matched == 0 {
			continue
		}
		hits = append(hits, PatternHit{
			PatternID:      p.ID,
			Status:         p.Status,
			Category:       p.Category,
			Support:        p.Support,
			CanonicalSeam:  p.CanonicalSeam,
			Remediation:    p.Remediation,
			MatchedWindows: matched,
			StartLine:      lo,
			EndLine:        hi,
		})
	}
	sort.Slice(hits, func(i, j int) bool {
		ri, rj := statusRank(hits[i].Status), statusRank(hits[j].Status)
		if ri != rj {
			return ri > rj
		}
		if hits[i].MatchedWindows != hits[j].MatchedWindows {
			return hits[i].MatchedWindows > hits[j].MatchedWindows
		}
		return hits[i].PatternID < hits[j].PatternID
	})
	return hits
}

func LoadCatalog(path string) (PatternCatalog, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return PatternCatalog{}, err
	}
	var cat PatternCatalog
	if err := json.Unmarshal(data, &cat); err != nil {
		return PatternCatalog{}, err
	}
	return cat, nil
}

func SaveCatalog(path string, cat PatternCatalog) error {
	if cat.Schema == "" {
		cat.Schema = PatternCatalogSchema
	}
	if cat.Patterns == nil {
		cat.Patterns = []LearnedPattern{}
	}
	data, err := json.MarshalIndent(cat, "", "  ")
	if err != nil {
		return err
	}
	data = append(data, '\n')
	dir := filepath.Dir(path)
	if err := os.MkdirAll(dir, 0o755); err != nil {
		return err
	}
	tmp, err := os.CreateTemp(dir, ".pattern-catalog-*.tmp")
	if err != nil {
		return err
	}
	tmpName := tmp.Name()
	cleanup := func() {
		_ = os.Remove(tmpName)
	}
	if _, err := tmp.Write(data); err != nil {
		_ = tmp.Close()
		cleanup()
		return err
	}
	if err := tmp.Close(); err != nil {
		cleanup()
		return err
	}
	if err := os.Rename(tmpName, path); err != nil {
		cleanup()
		return err
	}
	return nil
}
