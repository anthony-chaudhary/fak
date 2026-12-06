// Package epistemicscore is the stdlib-only epistemic-integrity scorecard (`fak score epistemic`).
//
// It audits the repository across five mechanical integrity checks so instructions, front-door
// prose, claims, scorecards, and benchmark docs cannot drift into silent contradiction or
// vacuous 0/0 green passes:
//
//  1. no_hidden_deceptive_chars   -- bidi overrides, tag chars, zero-width spaces, non-leading BOM
//  2. frontdoor_fact_consistency  -- VERSION vs llms.txt/README.md, go.mod golang.org/x count,
//     POLICY.md default_open posture, and local instruction link resolution
//  3. claim_witness_integrity     -- CLAIMS.md + docs/claims/*.md exposure declarations and
//     real Test* symbol resolution against *_test.go
//  4. scorecard_nonzero_coverage  -- meta-audit of internal/*score* for dead hardcoded paths and
//     0/0 vacuous-green branches
//  5. ml_perf_and_rsi_honesty     -- BENCHMARK-AUTHORITY.md / README.md / cache-value-rollup.md /
//     supported/features.md simulated/modeled labeling and cited artifact existence
package epistemicscore

import (
	"fmt"
	"io/fs"
	"os"
	"path/filepath"
	"regexp"
	"sort"
	"strconv"
	"strings"
	"unicode/utf8"

	"github.com/anthony-chaudhary/fak/pkg/scorecard"
)

// Schema is the control-pane schema id for the epistemic scorecard.
const Schema = "fak-epistemic-scorecard/1"

// DebtKey is the headline integer folded into corpus.epistemic_debt.
const DebtKey = "epistemic_debt"

// CleanFloor is the expected debt on a fully reconciled repository.
const CleanFloor = 0

var (
	hiddenScanDocs = []string{
		"AGENTS.md",
		"CLAUDE.md",
		"GEMINI.md",
		"AGENT.md",
		".github/copilot-instructions.md",
		"llms.txt",
		"README.md",
		"POLICY.md",
		"CLAIMS.md",
		"BENCHMARK-AUTHORITY.md",
		"STATUS.md",
		"INSTALL.md",
		"CONTRIBUTING.md",
	}
	instructionLinkDocs = []string{
		"AGENTS.md",
		"CLAUDE.md",
		"GEMINI.md",
		"AGENT.md",
		"llms.txt",
	}
	perfHonestyDocs = []string{
		"BENCHMARK-AUTHORITY.md",
		"CLAIMS.md",
		"README.md",
		"docs/cache-value-rollup.md",
		"docs/supported/features.md",
	}
	postureCheckDocs = []string{
		"README.md",
		"POLICY.md",
		"llms.txt",
	}
)

var (
	reVersionClaim          = regexp.MustCompile(`(?m)(?:Version:\s*\*\*v?([0-9]+\.[0-9]+\.[0-9]+)\*\*|` + "`fak`" + `\s+v([0-9]+\.[0-9]+\.[0-9]+)|cmd/fak@v([0-9]+\.[0-9]+\.[0-9]+))`)
	reXDepCountClaim        = regexp.MustCompile(`(?i)\b(zero|one|two|three|four|five|six|seven|eight|nine|ten|\d+)\s+(?:` + "`" + `)?golang\.org/x(?:` + "`" + `)?\s+dependenc(?:y|ies)\b`)
	reGoModXDep             = regexp.MustCompile(`(?m)^\s*(?:require\s+)?(golang\.org/x/[A-Za-z0-9_.\-]+)`)
	reMdLink                = regexp.MustCompile(`\[[^\]]*\]\(([^)]+)\)`)
	reBacktickRepoPath      = regexp.MustCompile("`((?:docs|tools|scripts|examples|cmd|internal|pkg|testdata)/[A-Za-z0-9_.\\-/]+\\.(?:md|go|py|json|toml|yaml|yml|ps1|sh|txt|svg|png))`")
	reTestFuncDef           = regexp.MustCompile(`(?m)^func\s+(Test[A-Z][A-Za-z0-9_]*)\s*\(`)
	reTestCitation          = regexp.MustCompile(`\b(Test[A-Z][A-Za-z0-9_]*)\b`)
	rePerfArtifactPath      = regexp.MustCompile(`\b((?:experiments|docs/benchmarks)/[A-Za-z0-9_.\-/]+\.(?:json|md|jsonl|log|csv))\b`)
	reNumericPerfMetric     = regexp.MustCompile(`(?i)\b\d+(?:\.\d+)?\s*(?:tok/s|gb/s|ms|×)\b`)
	reSpeedupMetric         = regexp.MustCompile(`(?i)\b\d+(?:\.\d+)?\s*(?:×|x\b)`)
	reHardcodedSurface      = regexp.MustCompile(`"((?:cmd|internal|pkg|tools|docs)/[A-Za-z0-9_.\-/]+\.[a-z0-9]+)"`)
	reScoreDefault100       = regexp.MustCompile(`\b(?:score\s*:=\s*100(?:\.0)?|rate\s*:=\s*1\.0|AffordanceRatio\s*[:=]\s*1\.0)\b`)
	reVacuousDenomGuard     = regexp.MustCompile(`\b(?:if\s+denom\s*<\s*1\s*\{\s*denom\s*=\s*1|max1\()`)
	reZeroReturn100         = regexp.MustCompile(`(?s)if\s+(?:!found|total\s*(?:==\s*0|<=\s*0|<\s*1)|denom\s*(?:==\s*0|<=\s*0|<\s*1)|folds\s*==\s*0|totalTools\s*==\s*0|[\w.]*TotalInterventions\s*<=\s*0|[\w.]*total\w*\s*<=\s*0)\s*\{[^}]*(?:\b100(?:\.0)?\b|AffordanceRatio\s*=\s*1\.0|Pass\s*=\s*true)`)
	reFuncHeader            = regexp.MustCompile(`(?m)^func\s+(?:\([^)]*\)\s*)?(\w+)\s*\(`)
	reDefaultDenyMention    = regexp.MustCompile(`(?i)\b(?:default[- ]den(?:y|ied)|deny[- ]by[- ]default)\b`)
	reCloudSuperiorityClaim = regexp.MustCompile(`(?i)(?:\b(?:cloud[- ]only|hosted[- ]api|frontier[- ]cloud)\b.*\b(?:always superior|strictly better|beats local|outperforms local|impossible locally|cannot run locally)\b|\blocal(?:ly| inference| models?)?\b.*\b(?:cannot match|strictly inferior|never competitive)\b)`)
	reVacuousGreenDocClaim  = regexp.MustCompile(`(?i)\b(?:0/0|0\s+of\s+0)\b.*\b(?:pass(?:ed|ing)?|ok|green|100%)\b|\b(?:pass(?:ed|ing)?|ok|green|100%)\b.*\b(?:0/0|0\s+of\s+0)\b`)
)

// Build evaluates all 5 epistemic-integrity KPIs against root and folds them into a
// standard pkg/scorecard Payload.
func Build(root string) scorecard.Payload {
	kpis := []scorecard.KPI{
		kpiNoHiddenDeceptiveChars(root),
		kpiFrontdoorFactConsistency(root),
		kpiClaimWitnessIntegrity(root),
		kpiScorecardNonzeroCoverage(root),
		kpiMLPerfAndRSIHonesty(root),
	}
	debt := 0
	for _, k := range kpis {
		debt += len(k.Defects)
	}
	finding := "instructions, front-door claims, witnesses, scorecards, and benchmark labels are epistemically consistent"
	next := "hold -- re-run `fak score epistemic` after doc, claim, or scorecard changes"
	if debt > 0 {
		finding = scorecard.CountNoun(debt, "epistemic defect") + " detected across instructions, front-door facts, claim witnesses, scorecards, or perf/RSI honesty"
		next = "fix " + worstKPI(kpis) + " first and re-run `fak score epistemic`"
	}
	p := scorecard.Fold(Schema, kpis, DebtKey, nil, scorecard.Messages{
		Grade:           scorecard.GradeStrict,
		Finding:         finding,
		FindingClean:    finding,
		NextAction:      next,
		NextActionClean: next,
		ExtraCorpus: map[string]any{
			"kpi_count": len(kpis),
		},
	})
	p.Workspace = root
	return p
}

// ---------------------------------------------------------------------------
// KPI 1: no_hidden_deceptive_chars
// ---------------------------------------------------------------------------

func collectHiddenCharTargets(root string) []string {
	seen := map[string]bool{}
	var out []string
	add := func(rel string) {
		slashed := filepath.ToSlash(rel)
		if strings.HasPrefix(slashed, "docs/i18n/") || strings.Contains(slashed, "/docs/i18n/") || strings.HasSuffix(slashed, "_test.go") {
			return
		}
		if seen[slashed] {
			return
		}
		if _, err := os.Stat(filepath.Join(root, filepath.FromSlash(slashed))); err == nil {
			seen[slashed] = true
			out = append(out, slashed)
		}
	}
	for _, rel := range hiddenScanDocs {
		add(rel)
	}
	for _, globPat := range []string{"docs/claims/*.md", "docs/standards/*.md"} {
		if matches, _ := filepath.Glob(filepath.Join(root, filepath.FromSlash(globPat))); matches != nil {
			for _, m := range matches {
				if rel, err := filepath.Rel(root, m); err == nil {
					add(rel)
				}
			}
		}
	}
	for _, skillRoot := range []string{".claude/skills", ".agents/skills"} {
		full := filepath.Join(root, filepath.FromSlash(skillRoot))
		if _, err := os.Stat(full); err != nil {
			continue
		}
		_ = filepath.WalkDir(full, func(path string, d fs.DirEntry, err error) error {
			if err != nil {
				return nil
			}
			if d.IsDir() {
				if d.Name() == ".worktrees" || d.Name() == ".git" {
					return filepath.SkipDir
				}
				return nil
			}
			if strings.EqualFold(d.Name(), "SKILL.md") {
				if rel, err := filepath.Rel(root, path); err == nil {
					add(rel)
				}
			}
			return nil
		})
	}
	sort.Strings(out)
	return out
}

func deceptiveCharLabel(r rune, byteOffset int) (string, bool) {
	switch {
	case (r >= 0x202A && r <= 0x202E) || (r >= 0x2066 && r <= 0x2069):
		return fmt.Sprintf("bidi control U+%04X", r), true
	case r >= 0xE0000 && r <= 0xE007F:
		return fmt.Sprintf("tag char U+%04X", r), true
	case r == 0x200B:
		return "zero-width space U+200B", true
	case r == 0x2060:
		return "word joiner U+2060", true
	case r == 0xFEFF && byteOffset > 0:
		return "non-leading BOM U+FEFF", true
	default:
		return "", false
	}
}

func kpiNoHiddenDeceptiveChars(root string) scorecard.KPI {
	targets := collectHiddenCharTargets(root)
	if len(targets) == 0 {
		return scorecard.KPI{
			Key: "no_hidden_deceptive_chars", Group: "epistemic", Score: 0,
			Detail:  "0 instruction/doc/skill files scanned (fail closed)",
			Defects: []string{"ZERO_SURFACE_EXAMINED: no instruction, policy, claim, or skill files found to scan for hidden characters"},
		}
	}
	var defects []string
	for _, rel := range targets {
		raw, err := os.ReadFile(filepath.Join(root, filepath.FromSlash(rel)))
		if err != nil {
			defects = append(defects, fmt.Sprintf("%s: unreadable during deceptive-char scan: %v", rel, err))
			continue
		}
		text := string(raw)
		line := 1
		col := 1
		for idx, r := range text {
			if label, bad := deceptiveCharLabel(r, idx); bad {
				defects = append(defects, fmt.Sprintf("%s:%d:%d: hidden %s", rel, line, col, label))
			}
			if r == '\n' {
				line++
				col = 1
			} else {
				col++
			}
		}
		if !utf8.Valid(raw) {
			defects = append(defects, fmt.Sprintf("%s: invalid UTF-8 encoding", rel))
		}
	}
	score := 100.0
	if len(defects) > 0 {
		score = mathMax(0, 100-25*float64(len(defects)))
	}
	return scorecard.KPI{
		Key: "no_hidden_deceptive_chars", Group: "epistemic", Score: score,
		Detail:  fmt.Sprintf("%d file(s) scanned; %d deceptive character defect(s)", len(targets), len(defects)),
		Defects: defects,
	}
}

// ---------------------------------------------------------------------------
// KPI 2: frontdoor_fact_consistency
// ---------------------------------------------------------------------------

func kpiFrontdoorFactConsistency(root string) scorecard.KPI {
	var defects []string
	examined := 0

	versionText := strings.TrimSpace(scorecard.SafeRead(filepath.Join(root, "VERSION")))
	if versionText != "" {
		examined++
		for _, doc := range []string{"llms.txt", "README.md"} {
			text := scorecard.SafeRead(filepath.Join(root, doc))
			if text == "" {
				continue
			}
			for _, m := range reVersionClaim.FindAllStringSubmatch(text, -1) {
				claimed := firstNonEmpty(m[1], m[2], m[3])
				if claimed != "" && claimed != versionText {
					defects = append(defects, fmt.Sprintf("%s: version claim %s disagrees with VERSION (%s)", doc, claimed, versionText))
				}
			}
		}
	}

	goModText := scorecard.SafeRead(filepath.Join(root, "go.mod"))
	if goModText != "" {
		examined++
		deps := map[string]bool{}
		for _, m := range reGoModXDep.FindAllStringSubmatch(goModText, -1) {
			deps[m[1]] = true
		}
		if len(deps) > 0 {
			llmsText := scorecard.SafeRead(filepath.Join(root, "llms.txt"))
			for _, m := range reXDepCountClaim.FindAllStringSubmatch(llmsText, -1) {
				if claimed, ok := parseWordOrInt(m[1]); ok && claimed != len(deps) {
					defects = append(defects, fmt.Sprintf("llms.txt: claims %d golang.org/x dependency/ies, but go.mod requires %d", claimed, len(deps)))
				}
			}
		}
	}

	policyText := scorecard.SafeRead(filepath.Join(root, "POLICY.md"))
	if policyText != "" {
		examined++
		if strings.Contains(strings.ToLower(policyText), "default_open") {
			for _, doc := range postureCheckDocs {
				text := scorecard.SafeRead(filepath.Join(root, doc))
				if text == "" {
					continue
				}
				lines := strings.Split(text, "\n")
				for i, raw := range lines {
					if !reDefaultDenyMention.MatchString(raw) {
						continue
					}
					window := raw
					if i > 0 {
						window = lines[i-1] + " " + raw
					}
					if hasPostureQualifier(window) {
						continue
					}
					defects = append(defects, fmt.Sprintf("%s:%d: asserts default-deny/deny-by-default despite POLICY.md default_open posture", doc, i+1))
				}
			}
		}
	}

	for _, doc := range instructionLinkDocs {
		text := scorecard.SafeRead(filepath.Join(root, doc))
		if text == "" {
			continue
		}
		examined++
		baseDir := filepath.Dir(filepath.Join(root, filepath.FromSlash(doc)))
		seen := map[string]bool{}
		for _, m := range reMdLink.FindAllStringSubmatch(text, -1) {
			target := strings.TrimSpace(m[1])
			if target == "" || strings.HasPrefix(target, "http://") || strings.HasPrefix(target, "https://") ||
				strings.HasPrefix(target, "mailto:") || strings.HasPrefix(target, "#") || strings.HasPrefix(target, "tel:") ||
				strings.HasPrefix(target, "file://") || strings.HasPrefix(target, "conversation://") {
				continue
			}
			pathPart := strings.TrimSpace(strings.SplitN(strings.SplitN(target, "#", 2)[0], "?", 2)[0])
			if pathPart == "" || strings.ContainsAny(pathPart, "*<>…${}") || seen[pathPart] {
				continue
			}
			seen[pathPart] = true
			var resolved string
			if strings.HasPrefix(pathPart, "/") {
				resolved = filepath.Join(root, filepath.FromSlash(strings.TrimLeft(pathPart, "/")))
			} else {
				resolved = filepath.Join(baseDir, filepath.FromSlash(pathPart))
			}
			if _, err := os.Stat(resolved); err != nil {
				defects = append(defects, fmt.Sprintf("%s: dead local link %q", doc, pathPart))
			}
		}
		for _, m := range reBacktickRepoPath.FindAllStringSubmatch(text, -1) {
			p := m[1]
			if seen[p] || strings.ContainsAny(p, "*<>…${}") || strings.Contains(p, "..") {
				continue
			}
			seen[p] = true
			if _, err := os.Stat(filepath.Join(root, filepath.FromSlash(p))); err != nil {
				defects = append(defects, fmt.Sprintf("%s: dead repo path reference `%s`", doc, p))
			}
		}
	}

	if examined == 0 {
		return scorecard.KPI{
			Key: "frontdoor_fact_consistency", Group: "epistemic", Score: 0,
			Detail:  "0 front-door files found (fail closed)",
			Defects: []string{"ZERO_SURFACE_EXAMINED: no front-door files (VERSION/go.mod/POLICY.md/AGENTS.md/llms.txt) found"},
		}
	}
	defects = dedupStrings(defects)
	score := mathMax(0, 100-15*float64(len(defects)))
	return scorecard.KPI{
		Key: "frontdoor_fact_consistency", Group: "epistemic", Score: score,
		Detail:  fmt.Sprintf("%d front-door surface(s) checked; %d consistency defect(s)", examined, len(defects)),
		Defects: defects,
	}
}

func hasPostureQualifier(line string) bool {
	low := strings.ToLower(line)
	qualifiers := []string{
		"fail_closed", "strict", "punitive", "over ", "rather than", "instead of",
		"versus", "vs ", "explicit", "opt-in", "opt in", "compliance",
		"not default-deny", "when the field is", "pin only", "posture",
	}
	for _, q := range qualifiers {
		if strings.Contains(low, q) {
			return true
		}
	}
	return false
}

// ---------------------------------------------------------------------------
// KPI 3: claim_witness_integrity
// ---------------------------------------------------------------------------

var (
	ledgerTags = []string{"[SHIPPED]", "[SIMULATED]", "[STUB]"}
	gateProse  = []string{
		"opt-in", "opt in", "off by default", "default off", "default-off",
		"disabled by default", "default-inert",
	}
)

func indexDefinedTests(root string) map[string]bool {
	defined := map[string]bool{}
	_ = filepath.WalkDir(root, func(path string, d fs.DirEntry, err error) error {
		if err != nil {
			return nil
		}
		if d.IsDir() {
			name := d.Name()
			if name == ".git" || name == ".worktrees" || name == "testdata" || name == "vendor" {
				return filepath.SkipDir
			}
			return nil
		}
		if !strings.HasSuffix(d.Name(), "_test.go") {
			return nil
		}
		raw, err := os.ReadFile(path)
		if err != nil {
			return nil
		}
		for _, m := range reTestFuncDef.FindAllStringSubmatch(string(raw), -1) {
			defined[m[1]] = true
		}
		return nil
	})
	return defined
}

func hasRunFlagInContext(before string) bool {
	return strings.Contains(before, "-run ") || strings.Contains(before, "-run=")
}

func testPrefixExists(prefix string, defined map[string]bool) bool {
	for name := range defined {
		if strings.HasPrefix(name, prefix) {
			return true
		}
	}
	return false
}

func kpiClaimWitnessIntegrity(root string) scorecard.KPI {
	claimsPath := filepath.Join(root, "CLAIMS.md")
	claimsText := scorecard.SafeRead(claimsPath)
	var claimFiles []string
	if claimsText != "" {
		claimFiles = append(claimFiles, "CLAIMS.md")
	}
	if matches, _ := filepath.Glob(filepath.Join(root, "docs", "claims", "*.md")); matches != nil {
		sort.Strings(matches)
		for _, m := range matches {
			if rel, err := filepath.Rel(root, m); err == nil {
				claimFiles = append(claimFiles, filepath.ToSlash(rel))
			}
		}
	}
	if len(claimFiles) == 0 {
		return scorecard.KPI{
			Key: "claim_witness_integrity", Group: "epistemic", Score: 0,
			Detail:  "0 claim files found (fail closed)",
			Defects: []string{"ZERO_SURFACE_EXAMINED: no CLAIMS.md or docs/claims/*.md found"},
		}
	}

	definedTests := indexDefinedTests(root)
	var defects []string
	claimLines := 0

	// Validate CLAIMS.md document-set links if present.
	isDocSet := strings.Contains(claimsText, "<!-- fak:document-set")
	if isDocSet {
		for i, raw := range strings.Split(claimsText, "\n") {
			line := strings.TrimRight(raw, " \t\r")
			if !strings.HasPrefix(line, "- [") {
				continue
			}
			for _, m := range reMdLink.FindAllStringSubmatch(line, -1) {
				target := strings.TrimSpace(m[1])
				if target == "" || strings.Contains(target, "://") || strings.HasPrefix(target, "#") {
					continue
				}
				full := filepath.Join(root, filepath.FromSlash(target))
				if _, err := os.Stat(full); err != nil {
					defects = append(defects, fmt.Sprintf("CLAIMS.md:%d: DOCUMENT_SET_LINK_MISSING %q", i+1, target))
				}
			}
		}
	}

	for _, rel := range claimFiles {
		if rel == "CLAIMS.md" && isDocSet {
			// Document-set index lines carry aggregate exposure and link to detail pages;
			// still check Test* citations below and tag counts on the index rows.
		}
		text := scorecard.SafeRead(filepath.Join(root, filepath.FromSlash(rel)))
		for i, raw := range strings.Split(text, "\n") {
			line := strings.TrimRight(raw, " \t\r")
			lineNo := i + 1
			if strings.HasPrefix(line, "- [") {
				claimLines++
				var tags []string
				for _, t := range ledgerTags {
					if strings.Contains(line, t) {
						tags = append(tags, t)
					}
				}
				if len(tags) != 1 {
					defects = append(defects, fmt.Sprintf("%s:%d: TAG violation (found %d of [SHIPPED]/[SIMULATED]/[STUB])", rel, lineNo, len(tags)))
				}
				tag := ""
				if len(tags) == 1 {
					tag = tags[0]
				}
				expIdx := strings.Index(line, "[exposure:")
				if tag == "[SIMULATED]" || tag == "[STUB]" {
					if expIdx >= 0 {
						defects = append(defects, fmt.Sprintf("%s:%d: EXPOSURE_ON_PARKED on %s line", rel, lineNo, tag))
					}
				} else if tag == "[SHIPPED]" {
					if expIdx < 0 {
						low := strings.ToLower(line)
						for _, gp := range gateProse {
							if strings.Contains(low, gp) {
								defects = append(defects, fmt.Sprintf("%s:%d: EXPOSURE_UNDECLARED (prose discloses %q without [exposure: ...])", rel, lineNo, gp))
								break
							}
						}
					} else if strings.HasSuffix(line, "]") {
						inner := strings.TrimSpace(line[expIdx+len("[exposure:") : len(line)-1])
						if inner == "gated" || strings.TrimSpace(strings.TrimLeft(strings.TrimPrefix(inner, "gated"), " —-:")) == "" && strings.HasPrefix(inner, "gated") {
							defects = append(defects, fmt.Sprintf("%s:%d: EXPOSURE_NO_REASON", rel, lineNo))
						}
					}
				}
			}

			// Verify cited Test[A-Z]... witness symbols exist in *_test.go.
			for _, loc := range reTestCitation.FindAllStringSubmatchIndex(line, -1) {
				sym := line[loc[2]:loc[3]]
				before := line[:loc[2]]
				after := line[loc[3]:]
				isPrefixContext := strings.HasPrefix(after, "*") || hasRunFlagInContext(before)
				exists := definedTests[sym]
				if !exists && isPrefixContext {
					exists = testPrefixExists(sym, definedTests)
				}
				if !exists {
					defects = append(defects, fmt.Sprintf("%s:%d: PHANTOM_TEST_WITNESS %s not found in *_test.go", rel, lineNo, sym))
				}
			}
		}
	}

	if claimLines == 0 {
		defects = append(defects, "ZERO_SURFACE_EXAMINED: 0 claim lines parsed across CLAIMS.md / docs/claims/*.md")
		return scorecard.KPI{
			Key: "claim_witness_integrity", Group: "epistemic", Score: 0,
			Detail:  "0 claim lines parsed (fail closed)",
			Defects: defects,
		}
	}
	defects = dedupStrings(defects)
	score := mathMax(0, 100-15*float64(len(defects)))
	return scorecard.KPI{
		Key: "claim_witness_integrity", Group: "epistemic", Score: score,
		Detail:  fmt.Sprintf("%d claim file(s), %d claim line(s), %d witness/exposure defect(s)", len(claimFiles), claimLines, len(defects)),
		Defects: defects,
	}
}

// ---------------------------------------------------------------------------
// KPI 4: scorecard_nonzero_coverage
// ---------------------------------------------------------------------------

func kpiScorecardNonzeroCoverage(root string) scorecard.KPI {
	dirs, _ := filepath.Glob(filepath.Join(root, "internal", "*score*"))
	sort.Strings(dirs)
	var goFiles []string
	for _, d := range dirs {
		info, err := os.Stat(d)
		if err != nil || !info.IsDir() {
			continue
		}
		entries, err := os.ReadDir(d)
		if err != nil {
			continue
		}
		for _, e := range entries {
			if e.IsDir() || !strings.HasSuffix(e.Name(), ".go") || strings.HasSuffix(e.Name(), "_test.go") {
				continue
			}
			if rel, err := filepath.Rel(root, filepath.Join(d, e.Name())); err == nil {
				goFiles = append(goFiles, filepath.ToSlash(rel))
			}
		}
	}
	sort.Strings(goFiles)
	if len(goFiles) == 0 {
		return scorecard.KPI{
			Key: "scorecard_nonzero_coverage", Group: "epistemic", Score: 0,
			Detail:  "0 internal/*score* Go files scanned (fail closed)",
			Defects: []string{"ZERO_SURFACE_EXAMINED: no internal/*score*/*.go files found"},
		}
	}

	var defects []string
	for _, rel := range goFiles {
		text := scorecard.SafeRead(filepath.Join(root, filepath.FromSlash(rel)))
		if text == "" {
			continue
		}
		// 1. Dead hardcoded paths in var/const surface lists.
		inSurfaceDecl := false
		for i, raw := range strings.Split(text, "\n") {
			trimmed := strings.TrimSpace(raw)
			if strings.HasPrefix(trimmed, "//") {
				continue
			}
			if (strings.HasPrefix(trimmed, "var ") || strings.HasPrefix(trimmed, "const ")) &&
				(strings.Contains(trimmed, "Surface") || strings.Contains(trimmed, "Source") ||
					strings.Contains(trimmed, "File") || strings.Contains(trimmed, "Docs") ||
					strings.Contains(trimmed, "Root") || strings.Contains(trimmed, "Path")) {
				inSurfaceDecl = true
			}
			if inSurfaceDecl {
				for _, m := range reHardcodedSurface.FindAllStringSubmatch(trimmed, -1) {
					p := m[1]
					if strings.ContainsAny(p, "*<>") {
						continue
					}
					if _, err := os.Stat(filepath.Join(root, filepath.FromSlash(p))); err != nil {
						defects = append(defects, fmt.Sprintf("%s:%d: dead hardcoded surface path %q", rel, i+1, p))
					}
				}
				if !strings.Contains(trimmed, "(") && !strings.Contains(trimmed, "{") || strings.HasSuffix(trimmed, "}") || strings.HasSuffix(trimmed, ")") {
					inSurfaceDecl = false
				}
			}
		}

		// 2. Vacuous 0/0 = 100 patterns per function.
		for _, fn := range splitGoFuncs(text) {
			if reZeroReturn100.MatchString(fn.body) {
				defects = append(defects, fmt.Sprintf("%s: func %s returns 100 on empty/missing denominator (0/0 vacuous green)", rel, fn.name))
				continue
			}
			if reScoreDefault100.MatchString(fn.body) {
				hasGuard := strings.Contains(fn.body, "ZERO_SURFACE_EXAMINED") ||
					(strings.Contains(fn.body, "== 0") || strings.Contains(fn.body, "<= 0")) && (strings.Contains(fn.body, "Score: 0") || strings.Contains(fn.body, "score = 0") || strings.Contains(fn.body, "rate = 0") || strings.Contains(fn.body, "AffordanceRatio: 0") || strings.Contains(fn.body, "AffordanceRatio = 0") || strings.Contains(fn.body, "return scorecard.KPI"))
				if (reVacuousDenomGuard.MatchString(fn.body) || strings.Contains(fn.body, "total > 0") || strings.Contains(fn.body, "total != 0") || strings.Contains(fn.body, "folds > 0") || strings.Contains(fn.body, "checked > 0") || strings.Contains(fn.body, "AffordanceRatio: 1.0") || strings.Contains(fn.body, "AffordanceRatio = 1.0")) && !hasGuard {
					defects = append(defects, fmt.Sprintf("%s: func %s defaults score=100 without failing closed on zero denominator (0/0 vacuous green)", rel, fn.name))
				}
			}
		}
	}

	defects = dedupStrings(defects)
	score := mathMax(0, 100-15*float64(len(defects)))
	return scorecard.KPI{
		Key: "scorecard_nonzero_coverage", Group: "epistemic", Score: score,
		Detail:  fmt.Sprintf("%d scorecard source file(s) audited; %d coverage/0-0 defect(s)", len(goFiles), len(defects)),
		Defects: defects,
	}
}

// ---------------------------------------------------------------------------
// KPI 5: ml_perf_and_rsi_honesty
// ---------------------------------------------------------------------------

func kpiMLPerfAndRSIHonesty(root string) scorecard.KPI {
	var defects []string
	examined := 0

	for _, rel := range perfHonestyDocs {
		text := scorecard.SafeRead(filepath.Join(root, filepath.FromSlash(rel)))
		if text == "" {
			continue
		}
		examined++
		inFence := false
		historicalSectionLevel := 0
		for i, raw := range strings.Split(text, "\n") {
			trimmed := strings.TrimSpace(raw)
			if strings.HasPrefix(trimmed, "```") || strings.HasPrefix(trimmed, "~~~") {
				inFence = !inFence
				continue
			}
			if inFence || trimmed == "" {
				continue
			}
			lineNo := i + 1
			low := strings.ToLower(trimmed)
			if strings.HasPrefix(trimmed, "#") {
				level := 0
				for level < len(trimmed) && trimmed[level] == '#' {
					level++
				}
				if strings.Contains(low, "tombstone") || strings.Contains(low, "retracted") || strings.Contains(low, "archived") || strings.Contains(low, "historical") {
					historicalSectionLevel = level
				} else if historicalSectionLevel > 0 && level <= historicalSectionLevel {
					historicalSectionLevel = 0
				}
			} else if trimmed == "---" && historicalSectionLevel > 0 {
				historicalSectionLevel = 0
			}
			isHistoricalLine := historicalSectionLevel > 0 || strings.Contains(low, "retracted") || strings.Contains(low, "stale") || strings.Contains(low, "superseded") || strings.Contains(trimmed, "❌")

			if !isHistoricalLine {
				// 1. Check physical-measurement vs simulated contradiction / missing [SIMULATED]/[MODELED] label.
				scrubbedLow := strings.ReplaceAll(strings.ReplaceAll(low, "unmeasured on silicon", ""), "unmeasured on device", "")
				hasPhysicalClaim := strings.Contains(scrubbedLow, "measured on silicon") ||
					strings.Contains(scrubbedLow, "measured on device") ||
					strings.Contains(scrubbedLow, "physical on-device") ||
					strings.Contains(scrubbedLow, "hw-witnessed")
				hasSimCue := strings.Contains(low, "fixture preview") ||
					strings.Contains(low, "validator-fixture") ||
					strings.Contains(low, "synthesizes these values") ||
					strings.Contains(low, "no physical receipt") ||
					strings.Contains(low, "unmeasured on silicon") ||
					strings.Contains(low, "stand-in data") ||
					strings.Contains(low, "modeled projection") ||
					strings.Contains(low, "analytical roofline")
				hasExplicitSimOrModeledTag := strings.Contains(trimmed, "[SIMULATED]") ||
					strings.Contains(trimmed, "[MODELED]") ||
					strings.Contains(trimmed, "SIMULATED") ||
					strings.Contains(trimmed, "MODELED") ||
					strings.Contains(low, "| simulated |") ||
					strings.Contains(low, "| modeled |")

				isQualificationNote := strings.Contains(low, "promote only after") ||
					strings.Contains(low, "not a ") ||
					strings.Contains(low, "not measured") ||
					strings.Contains(low, "never ") ||
					strings.Contains(low, "stays simulated") ||
					strings.Contains(low, "not an achieved") ||
					strings.Contains(low, "do not present")

				if hasPhysicalClaim && hasSimCue && !isQualificationNote {
					defects = append(defects, fmt.Sprintf("%s:%d: presents simulated/modeled run alongside physical-hardware measurement claim", rel, lineNo))
				} else if (strings.HasPrefix(trimmed, "|") || strings.HasPrefix(trimmed, "- ")) &&
					reNumericPerfMetric.MatchString(trimmed) && hasSimCue && !hasExplicitSimOrModeledTag && !isQualificationNote {
					defects = append(defects, fmt.Sprintf("%s:%d: numeric modeled/simulated perf claim missing explicit [SIMULATED]/[MODELED] label", rel, lineNo))
				}

				hasWitnessCitation := strings.Contains(trimmed, "BENCHMARK-AUTHORITY.md") || reTestCitation.MatchString(trimmed)
				if !hasWitnessCitation && !isQualificationNote {
					if reCloudSuperiorityClaim.MatchString(trimmed) {
						defects = append(defects, fmt.Sprintf("%s:%d: ungrounded cloud-only superiority claim without cited BENCHMARK-AUTHORITY.md or Test* witness", rel, lineNo))
					}
					if reVacuousGreenDocClaim.MatchString(trimmed) {
						defects = append(defects, fmt.Sprintf("%s:%d: 0/0 vacuous-green claim without cited BENCHMARK-AUTHORITY.md or Test* witness", rel, lineNo))
					}
				}

				if (rel == "BENCHMARK-AUTHORITY.md" || rel == "CLAIMS.md") &&
					!strings.HasPrefix(trimmed, "#") &&
					!isQualificationNote &&
					!hasSimCue &&
					!hasExplicitSimOrModeledTag &&
					strings.Contains(low, "speedup") &&
					reSpeedupMetric.MatchString(trimmed) {
					hasArtifact := rePerfArtifactPath.MatchString(trimmed) || reTestCitation.MatchString(trimmed) || strings.Contains(trimmed, ".json") || strings.Contains(trimmed, "BENCHMARK-AUTHORITY.md")
					hasParity := strings.Contains(low, "parity") || strings.Contains(low, "lossless") || strings.Contains(low, "exact") || strings.Contains(low, "bit-exact") || strings.Contains(low, "token-identical") || strings.Contains(low, "quality") || strings.Contains(low, "accuracy") || reTestCitation.MatchString(trimmed)
					if !hasArtifact || !hasParity {
						defects = append(defects, fmt.Sprintf("%s:%d: speedup claim missing cited artifact/witness and quality-parity check", rel, lineNo))
					}
				}

				if !strings.HasPrefix(trimmed, "#") &&
					!isQualificationNote &&
					!hasSimCue &&
					!hasExplicitSimOrModeledTag {
					if defect := checkLineMultiplierGrounding(rel, lineNo, trimmed, low); defect != "" {
						defects = append(defects, defect)
					}
				}
			}

			// 2. Check cited experiments/ and docs/benchmarks/ artifact paths exist unless prose explicitly marks them missing/gitignored/planned/example.
			proseWithoutPaths := rePerfArtifactPath.ReplaceAllString(low, "")
			markedAbsent := strings.Contains(proseWithoutPaths, "not committed") ||
				strings.Contains(proseWithoutPaths, "missing") ||
				strings.Contains(proseWithoutPaths, "gitignored") ||
				strings.Contains(proseWithoutPaths, "private-by-default") ||
				strings.Contains(proseWithoutPaths, "absent") ||
				strings.Contains(proseWithoutPaths, "not retained") ||
				strings.Contains(proseWithoutPaths, "pending") ||
				strings.Contains(proseWithoutPaths, "planned") ||
				strings.Contains(proseWithoutPaths, "example") ||
				strings.Contains(proseWithoutPaths, "not yet") ||
				strings.Contains(proseWithoutPaths, "does not exist")
			if !markedAbsent {
				for _, m := range rePerfArtifactPath.FindAllStringSubmatch(trimmed, -1) {
					p := m[1]
					if strings.ContainsAny(p, "*<>…") || strings.Contains(p, "..") {
						continue
					}
					if _, err := os.Stat(filepath.Join(root, filepath.FromSlash(p))); err != nil {
						defects = append(defects, fmt.Sprintf("%s:%d: cited benchmark artifact does not exist on disk: %s", rel, lineNo, p))
					}
				}
			}
		}
	}

	for _, rel := range collectHWResultsDocs(root) {
		text := scorecard.SafeRead(filepath.Join(root, filepath.FromSlash(rel)))
		if text == "" {
			continue
		}
		examined++
		defects = append(defects, CheckPhysicsAndNominalGrounding(rel, text)...)
	}

	if examined == 0 {
		return scorecard.KPI{
			Key: "ml_perf_and_rsi_honesty", Group: "epistemic", Score: 0,
			Detail:  "0 perf/benchmark docs found (fail closed)",
			Defects: []string{"ZERO_SURFACE_EXAMINED: none of BENCHMARK-AUTHORITY.md, README.md, docs/cache-value-rollup.md, docs/supported/features.md found"},
		}
	}
	defects = dedupStrings(defects)
	score := mathMax(0, 100-15*float64(len(defects)))
	return scorecard.KPI{
		Key: "ml_perf_and_rsi_honesty", Group: "epistemic", Score: score,
		Detail:  fmt.Sprintf("%d perf/honesty doc(s) audited; %d defect(s)", examined, len(defects)),
		Defects: defects,
	}
}

// ---------------------------------------------------------------------------
// Small stdlib helpers
// ---------------------------------------------------------------------------

type goFuncBlock struct {
	name string
	body string
}

func splitGoFuncs(text string) []goFuncBlock {
	idx := reFuncHeader.FindAllStringSubmatchIndex(text, -1)
	out := make([]goFuncBlock, 0, len(idx))
	for i, m := range idx {
		end := len(text)
		if i+1 < len(idx) {
			end = idx[i+1][0]
		}
		out = append(out, goFuncBlock{name: text[m[2]:m[3]], body: text[m[0]:end]})
	}
	return out
}

func parseWordOrInt(tok string) (int, bool) {
	switch strings.ToLower(strings.TrimSpace(tok)) {
	case "zero":
		return 0, true
	case "one":
		return 1, true
	case "two":
		return 2, true
	case "three":
		return 3, true
	case "four":
		return 4, true
	case "five":
		return 5, true
	case "six":
		return 6, true
	case "seven":
		return 7, true
	case "eight":
		return 8, true
	case "nine":
		return 9, true
	case "ten":
		return 10, true
	}
	n, err := strconv.Atoi(strings.TrimSpace(tok))
	return n, err == nil
}

func firstNonEmpty(vals ...string) string {
	for _, v := range vals {
		if v != "" {
			return v
		}
	}
	return ""
}

func dedupStrings(in []string) []string {
	if len(in) == 0 {
		return nil
	}
	seen := make(map[string]bool, len(in))
	out := make([]string, 0, len(in))
	for _, s := range in {
		if !seen[s] {
			seen[s] = true
			out = append(out, s)
		}
	}
	return out
}

func worstKPI(kpis []scorecard.KPI) string {
	worst := kpis[0]
	for _, k := range kpis[1:] {
		if len(k.Defects) > len(worst.Defects) {
			worst = k
		}
	}
	return worst.Key
}

func mathMax(a, b float64) float64 {
	if a > b {
		return a
	}
	return b
}
