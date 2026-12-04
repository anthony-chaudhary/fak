package reap

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"io/fs"
	"os"
	"path"
	"path/filepath"
	"regexp"
	"sort"
	"strings"
	"time"
)

var (
	tombstonePathRe = regexp.MustCompile(`(?i)(strix[1-3]|owned-rtx5090-raider|boostrun|qwen2\.?5)`)
	wiringTicketRe  = regexp.MustCompile(`(?m)^//\s*fak:wiring-ticket\s+(\S+)\s+expires=(\d{4}-\d{2}-\d{2})`)
)

var allowlistedZeroImporterPkgs = map[string]bool{
	"internal/abi":          true,
	"internal/architest":    true,
	"internal/gardenbundle": true,
	"internal/reap":         true,
}

func isTombstoneGuardFile(rel string) bool {
	low := strings.ToLower(rel)
	if strings.Contains(low, "_witnesses/") {
		return true
	}
	base := path.Base(low)
	for _, tok := range []string{"guard", "lint", "tombstone", "reap", "architest", "policy"} {
		if strings.Contains(base, tok) || strings.Contains(low, "/"+tok+"/") {
			return true
		}
	}
	return false
}

func sha256File(p string) (string, int64, error) {
	data, err := os.ReadFile(p)
	if err != nil {
		return "", 0, err
	}
	sum := sha256.Sum256(data)
	return hex.EncodeToString(sum[:]), int64(len(data)), nil
}

type rawCandidate struct {
	target    string
	kind      string
	detail    string
	sizeBytes int64
}

func RunCensus(opts CensusOptions) (CensusReport, error) {
	root := resolveRoot(opts.Root)
	peerRoot := detectPeerRoot(root, opts.PeerRoot)
	now := opts.Now
	if now.IsZero() {
		now = time.Now().UTC()
	}
	today := now.UTC().Format("2006-01-02")

	idx, err := buildRepoIndex(root, peerRoot)
	if err != nil {
		return CensusReport{}, err
	}

	var raw []rawCandidate
	raw = append(raw, findDocDupes(root)...)
	raw = append(raw, findTombstones(root)...)
	raw = append(raw, findZeroImporters(idx)...)
	raw = append(raw, findOrphanTestdata(root, idx)...)
	raw = append(raw, findExpiredTickets(root, today)...)
	raw = append(raw, findExpiredSunsets(root, opts.SunsetRegistry, today)...)

	seen := make(map[string]bool, len(raw))
	deduped := make([]rawCandidate, 0, len(raw))
	sort.Slice(raw, func(i, j int) bool {
		if raw[i].target != raw[j].target {
			return raw[i].target < raw[j].target
		}
		return raw[i].kind < raw[j].kind
	})
	for _, c := range raw {
		if seen[c.target] {
			continue
		}
		seen[c.target] = true
		deduped = append(deduped, c)
	}

	report := CensusReport{
		Schema:     SchemaCensus,
		OK:         true,
		Root:       root,
		PeerRoot:   peerRoot,
		Candidates: []CensusCandidate{},
		Held:       []CensusCandidate{},
	}

	for _, c := range deduped {
		chk := idx.checkOne(c.target)
		cand := CensusCandidate{
			Target:     c.target,
			Kind:       c.kind,
			Tier:       chk.Tier,
			Verdict:    chk.Verdict,
			Reason:     chk.Reason,
			Detail:     c.detail,
			SizeBytes:  c.sizeBytes,
			Traps:      chk.Traps,
			Companions: chk.Companions,
		}
		switch c.kind {
		case "doc_dupe":
			report.Counts.DocDupes++
		case "tombstone":
			report.Counts.Tombstones++
		case "zero_importer":
			report.Counts.ZeroImporters++
		case "orphan_testdata":
			report.Counts.OrphanTestdata++
		case "expired_ticket":
			report.Counts.ExpiredTickets++
		case "expired_sunset":
			report.Counts.ExpiredSunsets++
		}
		if chk.Verdict == VerdictHold || chk.Verdict == VerdictBlocked || len(chk.Traps) > 0 {
			report.Held = append(report.Held, cand)
			if chk.Verdict == VerdictBlocked {
				report.Counts.Blocked++
			} else {
				report.Counts.Held++
			}
			continue
		}
		report.Candidates = append(report.Candidates, cand)
		if chk.Tier == R0 {
			report.Counts.AllowR0++
		} else {
			report.Counts.AllowR1++
		}
	}

	report.Counts.Total = len(report.Candidates) + len(report.Held)
	if len(report.Candidates) > 0 {
		report.Verdict = "ACTION"
		report.Reason = fmt.Sprintf("%d reapable candidate(s) found", len(report.Candidates))
	} else {
		report.Verdict = "OK"
		report.Reason = "0 reapable candidates"
	}
	return report, nil
}

func findDocDupes(root string) []rawCandidate {
	rootOS := filepath.FromSlash(root)
	docsDir := filepath.Join(rootOS, "docs")
	if info, err := os.Stat(docsDir); err != nil || !info.IsDir() {
		return nil
	}
	type docEntry struct {
		rel  string
		size int64
	}
	byHash := make(map[string][]docEntry)
	_ = filepath.WalkDir(docsDir, func(p string, d fs.DirEntry, err error) error {
		if err != nil {
			return nil
		}
		relOS, err := filepath.Rel(rootOS, p)
		if err != nil {
			return nil
		}
		rel := filepath.ToSlash(relOS)
		if d.IsDir() {
			if shouldSkipDir(rel, d.Name()) {
				return filepath.SkipDir
			}
			return nil
		}
		if !strings.HasSuffix(strings.ToLower(rel), ".md") {
			return nil
		}
		sum, size, err := sha256File(p)
		if err != nil || size == 0 {
			return nil
		}
		byHash[sum] = append(byHash[sum], docEntry{rel: rel, size: size})
		return nil
	})
	var out []rawCandidate
	for _, group := range byHash {
		if len(group) < 2 {
			continue
		}
		sort.Slice(group, func(i, j int) bool {
			return group[i].rel < group[j].rel
		})
		canon := group[0].rel
		for _, dup := range group[1:] {
			out = append(out, rawCandidate{
				target:    dup.rel,
				kind:      "doc_dupe",
				detail:    "exact SHA-256 duplicate of " + canon,
				sizeBytes: dup.size,
			})
		}
	}
	return out
}

func findTombstones(root string) []rawCandidate {
	rootOS := filepath.FromSlash(root)
	var out []rawCandidate
	_ = filepath.WalkDir(rootOS, func(p string, d fs.DirEntry, err error) error {
		if err != nil {
			return nil
		}
		relOS, err := filepath.Rel(rootOS, p)
		if err != nil {
			return nil
		}
		rel := filepath.ToSlash(relOS)
		if d.IsDir() {
			if rel != "." && shouldSkipDir(rel, d.Name()) {
				return filepath.SkipDir
			}
			return nil
		}
		if isTombstoneGuardFile(rel) {
			return nil
		}
		if tombstonePathRe.MatchString(rel) {
			var size int64
			if info, statErr := d.Info(); statErr == nil {
				size = info.Size()
			}
			out = append(out, rawCandidate{
				target:    rel,
				kind:      "tombstone",
				detail:    "matches retired tombstone path pattern",
				sizeBytes: size,
			})
		}
		return nil
	})
	return out
}

func findZeroImporters(idx *repoIndex) []rawCandidate {
	internalPkgs := make(map[string]bool)
	imported := make(map[string]bool)
	for _, gf := range idx.goFiles {
		if gf.repo == "fak" && strings.HasPrefix(gf.pkgDir, "internal/") {
			internalPkgs[gf.pkgDir] = true
		}
		for _, imp := range gf.imports {
			if strings.HasPrefix(imp, idx.modPath+"/internal/") {
				relPkg := strings.TrimPrefix(imp, idx.modPath+"/")
				if gf.repo != "fak" || gf.pkgDir != relPkg {
					imported[relPkg] = true
				}
			}
		}
	}
	var out []rawCandidate
	for pkg := range internalPkgs {
		if allowlistedZeroImporterPkgs[pkg] || strings.HasPrefix(pkg, "internal/testenv") {
			continue
		}
		if !imported[pkg] {
			out = append(out, rawCandidate{
				target: pkg,
				kind:   "zero_importer",
				detail: "0 Go importers across all build tags",
			})
		}
	}
	return out
}

func findOrphanTestdata(root string, idx *repoIndex) []rawCandidate {
	rootOS := filepath.FromSlash(root)
	goDirs := make(map[string]bool)
	for _, gf := range idx.goFiles {
		if gf.repo == "fak" {
			goDirs[gf.pkgDir] = true
		}
	}
	var out []rawCandidate
	_ = filepath.WalkDir(rootOS, func(p string, d fs.DirEntry, err error) error {
		if err != nil {
			return nil
		}
		relOS, err := filepath.Rel(rootOS, p)
		if err != nil {
			return nil
		}
		rel := filepath.ToSlash(relOS)
		if !d.IsDir() {
			return nil
		}
		if rel != "." && shouldSkipDir(rel, d.Name()) {
			return filepath.SkipDir
		}
		if d.Name() == "testdata" {
			parent := path.Dir(rel)
			if !goDirs[parent] {
				out = append(out, rawCandidate{
					target: rel,
					kind:   "orphan_testdata",
					detail: "testdata directory without Go files in parent " + parent,
				})
			}
			return filepath.SkipDir
		}
		return nil
	})
	return out
}

func findExpiredTickets(root, today string) []rawCandidate {
	rootOS := filepath.FromSlash(root)
	var out []rawCandidate
	_ = filepath.WalkDir(rootOS, func(p string, d fs.DirEntry, err error) error {
		if err != nil {
			return nil
		}
		relOS, err := filepath.Rel(rootOS, p)
		if err != nil {
			return nil
		}
		rel := filepath.ToSlash(relOS)
		if d.IsDir() {
			if rel != "." && shouldSkipDir(rel, d.Name()) {
				return filepath.SkipDir
			}
			return nil
		}
		if !strings.HasSuffix(rel, ".go") {
			return nil
		}
		data, err := os.ReadFile(p)
		if err != nil {
			return nil
		}
		head := data
		if len(head) > 2048 {
			head = head[:2048]
		}
		for _, m := range wiringTicketRe.FindAllStringSubmatch(string(head), -1) {
			ticketID, expires := m[1], m[2]
			if expires < today {
				out = append(out, rawCandidate{
					target: rel,
					kind:   "expired_ticket",
					detail: fmt.Sprintf("wiring-ticket %s expired %s", ticketID, expires),
				})
			}
		}
		return nil
	})
	return out
}

func findExpiredSunsets(root, registryRel, today string) []rawCandidate {
	if registryRel == "" {
		registryRel = ".fak/sunsets.json"
	}
	regPath := registryRel
	if !filepath.IsAbs(regPath) {
		regPath = filepath.Join(filepath.FromSlash(root), filepath.FromSlash(registryRel))
	}
	data, err := os.ReadFile(regPath)
	if err != nil {
		return nil
	}
	var reg SunsetRegistry
	if err := json.Unmarshal(data, &reg); err != nil {
		return nil
	}
	var out []rawCandidate
	for _, e := range reg.Entries {
		if e.Until != "" && e.Until < today {
			out = append(out, rawCandidate{
				target: normalizeTarget(root, e.Target),
				kind:   "expired_sunset",
				detail: fmt.Sprintf("sunset owner=%s expired %s", e.Owner, e.Until),
			})
		}
	}
	return out
}
