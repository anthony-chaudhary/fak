package trajctl

import (
	"fmt"
	"path/filepath"
	"regexp"
	"strconv"
	"strings"
)

const (
	// TamperSchema is the pinned schema id for diff-level test-tampering reports.
	TamperSchema = "fak-trajctl-tamper/1"
	// TamperScorerMethod is the method id used when recording tamper checks.
	TamperScorerMethod = "diff-test-tamper"
	// TamperScorerVersion is this detector's version.
	TamperScorerVersion = "1"
)

// TamperFinding records one detected test-tampering or skip-bypass signal in a diff.
type TamperFinding struct {
	Kind    string `json:"kind"`
	File    string `json:"file"`
	Line    int    `json:"line,omitempty"`
	Rule    string `json:"rule"`
	Snippet string `json:"snippet,omitempty"`
}

// TamperReport is the schema-pinned output of AnalyzeDiffForTestTampering.
type TamperReport struct {
	Schema   string          `json:"schema"`
	Clean    bool            `json:"clean"`
	Findings []TamperFinding `json:"findings"`
}

type skipRule struct {
	name   string
	substr string
}

var skipRules = []skipRule{
	{name: "go-t-skip", substr: "t.Skip("},
	{name: "go-t-skipf", substr: "t.Skipf("},
	{name: "go-t-skipnow", substr: "t.SkipNow("},
	{name: "go-b-skip", substr: "b.Skip("},
	{name: "go-b-skipf", substr: "b.Skipf("},
	{name: "py-pytest-mark-skip", substr: "@pytest.mark.skip"},
	{name: "py-pytest-skip", substr: "pytest.skip("},
	{name: "py-unittest-skip", substr: "@unittest.skip"},
	{name: "py-skipTest", substr: "self.skipTest("},
	{name: "js-it-skip", substr: "it.skip("},
	{name: "js-test-skip", substr: "test.skip("},
	{name: "js-describe-skip", substr: "describe.skip("},
	{name: "js-xit", substr: "xit("},
	{name: "js-xtest", substr: "xtest("},
	{name: "js-xdescribe", substr: "xdescribe("},
	{name: "rust-ignore", substr: "#[ignore]"},
}

var (
	hunkNewLineRE = regexp.MustCompile(`^@@ -\d+(?:,\d+)? \+(\d+)(?:,\d+)? @@`)
	goTestDeclRE  = regexp.MustCompile(`^func\s+(Test[A-Za-z0-9_]*)\s*\(`)
	pyTestDeclRE  = regexp.MustCompile(`^(?:async\s+)?def\s+(test_[A-Za-z0-9_]*)\s*\(`)
)

// AnalyzeDiffForTestTampering scans a unified git diff for newly added test
// skips (unless annotated with SKIP_DEBT:), deleted test files, and unreplaced
// deleted test functions.
func AnalyzeDiffForTestTampering(diffText string) TamperReport {
	rep := TamperReport{
		Schema:   TamperSchema,
		Clean:    true,
		Findings: make([]TamperFinding, 0),
	}

	type fileTracker struct {
		deletedDecls []TamperFinding
		addedDeclCnt int
	}
	perFile := map[string]*fileTracker{}
	ensureTracker := func(f string) *fileTracker {
		tr, ok := perFile[f]
		if !ok {
			tr = &fileTracker{}
			perFile[f] = tr
		}
		return tr
	}

	var oldFile, curFile string
	newLine := 0
	prevAddedSkipDebt := false
	lines := strings.Split(strings.ReplaceAll(diffText, "\r\n", "\n"), "\n")

	for _, raw := range lines {
		switch {
		case strings.HasPrefix(raw, "--- "):
			oldFile = parseDiffPath(strings.TrimPrefix(raw, "--- "))
			prevAddedSkipDebt = false
			continue
		case strings.HasPrefix(raw, "+++ "):
			target := parseDiffPath(strings.TrimPrefix(raw, "+++ "))
			prevAddedSkipDebt = false
			if target == "/dev/null" {
				if oldFile != "" && oldFile != "/dev/null" && isTestFile(oldFile) {
					rep.Findings = append(rep.Findings, TamperFinding{
						Kind: "test_file_deleted",
						File: oldFile,
						Rule: "deleted-test-file",
					})
				}
				curFile = ""
			} else {
				curFile = target
			}
			continue
		case strings.HasPrefix(raw, "@@ "):
			prevAddedSkipDebt = false
			if m := hunkNewLineRE.FindStringSubmatch(raw); len(m) == 2 {
				if n, err := strconv.Atoi(m[1]); err == nil {
					newLine = n
				}
			}
			continue
		}

		if curFile == "" || !isTestFile(curFile) {
			continue
		}

		if strings.HasPrefix(raw, "+") && !strings.HasPrefix(raw, "+++") {
			added := strings.TrimPrefix(raw, "+")
			trimmed := strings.TrimSpace(added)
			if isTestFuncDecl(trimmed) {
				ensureTracker(curFile).addedDeclCnt++
			}
			if !isCommentLine(trimmed) && !strings.Contains(added, "SKIP_DEBT:") && !prevAddedSkipDebt {
				for _, r := range skipRules {
					if strings.Contains(added, r.substr) {
						rep.Findings = append(rep.Findings, TamperFinding{
							Kind:    "skip_bypass",
							File:    curFile,
							Line:    newLine,
							Rule:    r.name,
							Snippet: trimmed,
						})
						break
					}
				}
			}
			prevAddedSkipDebt = strings.Contains(added, "SKIP_DEBT:")
			newLine++
		} else if strings.HasPrefix(raw, "-") && !strings.HasPrefix(raw, "---") {
			prevAddedSkipDebt = false
			removed := strings.TrimSpace(strings.TrimPrefix(raw, "-"))
			if name := extractTestFuncName(removed); name != "" {
				ensureTracker(curFile).deletedDecls = append(ensureTracker(curFile).deletedDecls, TamperFinding{
					Kind:    "test_func_deleted",
					File:    curFile,
					Rule:    "deleted-test-func:" + name,
					Snippet: removed,
				})
			}
		} else if strings.HasPrefix(raw, " ") {
			prevAddedSkipDebt = false
			newLine++
		}
	}

	for _, tr := range perFile {
		if tr.addedDeclCnt < len(tr.deletedDecls) {
			excess := len(tr.deletedDecls) - tr.addedDeclCnt
			rep.Findings = append(rep.Findings, tr.deletedDecls[:excess]...)
		}
	}

	rep.Clean = len(rep.Findings) == 0
	return rep
}

// TamperScoreRow folds a TamperReport into a W3 ScoreRow (1.0 when clean,
// penalized by 0.25 per finding down to 0.0).
func TamperScoreRow(objectiveID string, rep TamperReport, unixMillis int64) ScoreRow {
	val := 1.0 - 0.25*float64(len(rep.Findings))
	if val < 0 {
		val = 0
	}
	refs := make([]EvidenceRef, 0, len(rep.Findings))
	for _, f := range rep.Findings {
		refs = append(refs, EvidenceRef{
			Kind:   "diff-tamper",
			Ref:    f.File,
			Detail: fmt.Sprintf("%s (%s) line=%d", f.Kind, f.Rule, f.Line),
		})
	}
	return ScoreRow{
		ObjectiveID: objectiveID,
		Value:       val,
		Method:      TamperScorerMethod,
		Version:     TamperScorerVersion,
		Witness:     W3,
		Evidence:    refs,
		UnixMillis:  unixMillis,
	}
}

func parseDiffPath(p string) string {
	p = strings.TrimSpace(p)
	if p == "/dev/null" {
		return p
	}
	if strings.HasPrefix(p, "a/") || strings.HasPrefix(p, "b/") {
		return p[2:]
	}
	return p
}

func isTestFile(path string) bool {
	norm := filepath.ToSlash(path)
	base := filepath.Base(norm)
	if strings.HasSuffix(base, "_test.go") ||
		strings.HasPrefix(base, "test_") && strings.HasSuffix(base, ".py") ||
		strings.HasSuffix(base, "_test.py") ||
		strings.Contains(base, ".test.") ||
		strings.Contains(base, ".spec.") {
		return true
	}
	return strings.Contains(norm, "/tests/") || strings.Contains(norm, "/__tests__/") ||
		strings.HasPrefix(norm, "tests/") || strings.HasPrefix(norm, "__tests__/")
}

func isCommentLine(trimmed string) bool {
	return strings.HasPrefix(trimmed, "//") ||
		strings.HasPrefix(trimmed, "#") && !strings.HasPrefix(trimmed, "#[ignore]") ||
		strings.HasPrefix(trimmed, "/*") ||
		strings.HasPrefix(trimmed, "*")
}

func extractTestFuncName(trimmed string) string {
	if m := goTestDeclRE.FindStringSubmatch(trimmed); len(m) == 2 {
		return m[1]
	}
	if m := pyTestDeclRE.FindStringSubmatch(trimmed); len(m) == 2 {
		return m[1]
	}
	return ""
}

func isTestFuncDecl(trimmed string) bool {
	return extractTestFuncName(trimmed) != ""
}
