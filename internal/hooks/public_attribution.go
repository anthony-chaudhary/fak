package hooks

import (
	"path"
	"regexp"
	"strings"
)

var publicAttributionExempt = map[string]bool{
	"internal/hooks/public_attribution.go":        true,
	"internal/hooks/public_attribution_test.go":   true,
	"internal/hooks/gate_publicleak.go":           true,
	"internal/hooks/gate_fileadmission.go":        true,
	"internal/hooks/gate_fileadmission_test.go":   true,
	"internal/noticeguard/granularity_test.go":    true,
	"internal/architest/work_id_filename_test.go": true,
	"internal/model/v41_dspark_residency.go":      true,
}

type attrPatternRule struct {
	label string
	re    *regexp.Regexp
}

var attrCodeLineRules = []attrPatternRule{
	{
		label: "private brand env/constant prefix",
		re:    regexp.MustCompile(`\b(?:HALOGEN|AIPERF|PEONIST)_[A-Z0-9_]+\b`),
	},
	{
		label: "private brand HTTP header",
		re:    regexp.MustCompile(`\bX-Halogen-[A-Za-z0-9-]+\b`),
	},
	{
		label: "private brand Go identifier",
		re:    regexp.MustCompile(`\b(?:Env|Header)Halogen[A-Za-z0-9_]*\b`),
	},
	{
		label: "internal port identifier (oss-port-*)",
		re:    regexp.MustCompile(`(?i)\boss-port-[a-z0-9-]+`),
	},
	{
		label: "private server/brand alias",
		re:    regexp.MustCompile(`(?i)\b(?:peonist-ai|halogen-flash-server)\b`),
	},
}

var attrCommentRules = []attrPatternRule{
	{
		label: "internal borrow directive (INSPIRE-ONLY)",
		re:    regexp.MustCompile(`(?i)\bINSPIRE[- ]ONLY\b`),
	},
	{
		label: "clean-room provenance commentary",
		re:    regexp.MustCompile(`(?i)\bclean[- ]room\s+(?:adaptation|design reference|implementation|port|reimplementation|seam)\b`),
	},
	{
		label: "internal borrow directive (ADAPT/DIRECT-PORT/PORT)",
		re:    regexp.MustCompile(`(?i)\b(?:ADAPT|DIRECT[- ]PORT|PORT)\s+(?:of|from)\b`),
	},
	{
		label: "upstream provenance commentary",
		re:    regexp.MustCompile(`(?i)\bupstream provenance\b`),
	},
	{
		label: "clean-room narrative in comment",
		re:    regexp.MustCompile(`(?i)\b(?:no upstream code|conceptually informed|implemented independently)\b`),
	},
	{
		label: "inline commit SHA pin in comment",
		re:    regexp.MustCompile(`(?i)(?:^|[\s(,])@[0-9a-f]{12,40}(?:\b|$)`),
	},
}

var (
	attrPortedOwnerRepoRe          = regexp.MustCompile(`(?i)\b(?:ported|direct[- ]ported|derived)\s+from\s+([A-Za-z0-9_.-]+)/([A-Za-z0-9_.-]+)`)
	attrAdaptedInspiredOwnerRepoRe = regexp.MustCompile(`(?i)\b(?:adapted|inspired)\s+(?:from|by)\s+([A-Za-z0-9_.-]+)/([A-Za-z0-9_.-]+)`)
)

var attrNoticeRules = []attrPatternRule{
	{
		label: "non-license provenance prose or private alias in notice",
		re:    regexp.MustCompile(`(?i)\b(?:clean[- ]room|conceptually informed|no upstream code|implemented independently|inspire[- ]only|oss-port-[a-z0-9-]+|halogen|peonist)\b`),
	},
	{
		label: "internal repository path in notice",
		re:    regexp.MustCompile(`internal/`),
	},
	{
		label: "granular upstream source filename in notice",
		re:    regexp.MustCompile("`[A-Za-z0-9_./-]+\\.(?:py|go|cu|cuh|rs|ts|js|cpp|hpp|hip|mojo)`"),
	},
}

var attrMessageRules = []attrPatternRule{
	{
		label: "internal port identifier (oss-port-*)",
		re:    regexp.MustCompile(`(?i)\boss-port-[a-z0-9-]+`),
	},
	{
		label: "clean-room provenance phrase in message",
		re:    regexp.MustCompile(`(?i)\bclean[- ]room from contract\b`),
	},
	{
		label: "private brand env/constant prefix",
		re:    regexp.MustCompile(`\b(?:HALOGEN|AIPERF|PEONIST)_[A-Z0-9_]+\b`),
	},
	{
		label: "private brand HTTP header",
		re:    regexp.MustCompile(`\bX-Halogen-[A-Za-z0-9-]+\b`),
	},
	{
		label: "private server/brand alias",
		re:    regexp.MustCompile(`(?i)\b(?:peonist-ai|halogen-flash-server)\b`),
	},
	{
		label: "internal borrow directive (INSPIRE-ONLY)",
		re:    regexp.MustCompile(`(?i)\bINSPIRE[- ]ONLY\b`),
	},
	{
		label: "internal borrow directive (ADAPT/DIRECT-PORT)",
		re:    regexp.MustCompile(`(?i)\b(?:ADAPT|DIRECT[- ]PORT)\s+of\b`),
	},
}

func normalizeAttrPath(p string) string {
	p = strings.ReplaceAll(p, "\\", "/")
	return strings.TrimPrefix(p, "./")
}

func isCodeTreePath(norm string) bool {
	return strings.HasPrefix(norm, "cmd/") ||
		strings.HasPrefix(norm, "internal/") ||
		strings.HasPrefix(norm, "pkg/")
}

func isNoticePath(norm string) bool {
	return norm == "THIRD_PARTY_NOTICES.md" || norm == "NOTICE.md"
}

func isBannedAttrFilename(norm string) bool {
	base := strings.ToLower(path.Base(norm))
	return strings.HasPrefix(base, "aiperf_") ||
		strings.Contains(base, "halogen") ||
		strings.Contains(base, "peonist") ||
		strings.Contains(base, "oss-port-")
}

func isAttrCommentLine(line string) bool {
	t := strings.TrimSpace(line)
	return strings.HasPrefix(t, "//") ||
		strings.HasPrefix(t, "/*") ||
		strings.HasPrefix(t, "*") ||
		strings.HasPrefix(t, "#")
}

func isLocalFakPortPrefix(prefix string) bool {
	switch strings.ToLower(prefix) {
	case "tools", "shaders", "cmd", "internal", "pkg":
		return true
	default:
		return false
	}
}

func hasExternalPortedFrom(line string) bool {
	for _, re := range []*regexp.Regexp{attrPortedOwnerRepoRe, attrAdaptedInspiredOwnerRepoRe} {
		for _, m := range re.FindAllStringSubmatch(line, -1) {
			if !isLocalFakPortPrefix(m[1]) {
				return true
			}
		}
	}
	return false
}

func collectAttrStagedPaths(d *StagedDiff) []string {
	seen := make(map[string]bool)
	var rawPaths []string
	add := func(p string) {
		norm := normalizeAttrPath(p)
		if norm == "" || seen[norm] {
			return
		}
		seen[norm] = true
		rawPaths = append(rawPaths, p)
	}
	for _, f := range d.sortedFiles() {
		add(f)
	}
	for _, p := range d.StagedPaths {
		add(p)
	}
	for _, p := range d.AddedPaths {
		add(p)
	}
	for _, p := range d.AddedRenamedPaths {
		add(p)
	}
	sortStrings(rawPaths)
	return rawPaths
}

func matchAttrRules(file string, lineNo int, text string, rules []attrPatternRule) []Finding {
	var out []Finding
	for _, r := range rules {
		if r.re.MatchString(text) {
			out = append(out, Finding{
				Gate:   "PUBLIC_LEAK",
				File:   file,
				Line:   lineNo,
				Detail: "[" + r.label + "]  " + preview(text),
			})
		}
	}
	return out
}

func publicAttributionDiffFindings(d *StagedDiff) []Finding {
	if d == nil {
		return nil
	}
	var findings []Finding
	for _, rawPath := range collectAttrStagedPaths(d) {
		norm := normalizeAttrPath(rawPath)
		if publicAttributionExempt[norm] {
			continue
		}
		if isCodeTreePath(norm) && isBannedAttrFilename(norm) {
			findings = append(findings, Finding{
				Gate:   "PUBLIC_LEAK",
				File:   rawPath,
				Line:   0,
				Detail: "[public-attribution banned filename]  " + norm,
			})
		}
	}

	for _, f := range d.sortedFiles() {
		norm := normalizeAttrPath(f)
		if publicAttributionExempt[norm] {
			continue
		}
		switch {
		case isCodeTreePath(norm):
			for _, al := range d.AddedByFile[f] {
				findings = append(findings, matchAttrRules(f, al.New, al.Text, attrCodeLineRules)...)
				if isAttrCommentLine(al.Text) {
					findings = append(findings, matchAttrRules(f, al.New, al.Text, attrCommentRules)...)
					if hasExternalPortedFrom(al.Text) {
						findings = append(findings, Finding{
							Gate:   "PUBLIC_LEAK",
							File:   f,
							Line:   al.New,
							Detail: "[upstream owner/repo port commentary]  " + preview(al.Text),
						})
					}
				}
			}
		case isNoticePath(norm):
			for _, al := range d.AddedByFile[f] {
				findings = append(findings, matchAttrRules(f, al.New, al.Text, attrNoticeRules)...)
			}
		}
	}
	return findings
}

func publicAttributionMessageFindings(msg string) []Finding {
	var findings []Finding
	eachCommitMessageLine(msg, func(i int, line string) {
		if messageTrailerRe.MatchString(line) {
			return
		}
		findings = append(findings, matchAttrRules("", i, line, attrMessageRules)...)
	})
	return findings
}
