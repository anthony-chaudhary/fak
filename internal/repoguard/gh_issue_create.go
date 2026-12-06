package repoguard

import (
	"strings"

	"github.com/anthony-chaudhary/fak/internal/issuepolicy"
)

const ReasonMissingProcessCause = "MISSING_PROCESS_CAUSE"

func ClassifyGhIssueCreate(command string, bodyFiles map[string]string) []Violation {
	var out []Violation
	for _, seg := range splitShellSegments(command) {
		verb, operands, _ := tokenizeSegment(seg)
		if verb != "gh" || !isGhIssueCreate(operands) {
			continue
		}
		if v := checkGhIssueCreateArgs(operands, bodyFiles); v != nil {
			out = append(out, *v)
		}
	}
	return out
}

func ExtractGhIssueBodyFiles(command string) []string {
	var paths []string
	seen := make(map[string]bool)
	for _, seg := range splitShellSegments(command) {
		verb, operands, _ := tokenizeSegment(seg)
		if verb != "gh" || !isGhIssueCreate(operands) {
			continue
		}
		_, bodyFile, hasBodyFile := parseGhIssueCreateBodyFlags(operands)
		if hasBodyFile && bodyFile != "" && bodyFile != "-" && !seen[bodyFile] {
			seen[bodyFile] = true
			paths = append(paths, bodyFile)
		}
	}
	return paths
}

func splitShellSegments(command string) []string {
	var out []string
	var cur strings.Builder
	var quote byte
	for i := 0; i < len(command); i++ {
		ch := command[i]
		if quote != 0 {
			cur.WriteByte(ch)
			if ch == '\\' && quote == '"' && i+1 < len(command) {
				i++
				cur.WriteByte(command[i])
				continue
			}
			if ch == quote {
				quote = 0
			}
			continue
		}
		if ch == '\'' || ch == '"' {
			quote = ch
			cur.WriteByte(ch)
			continue
		}
		if i+1 < len(command) {
			two := command[i : i+2]
			if two == "||" || two == "&&" {
				out = append(out, cur.String())
				cur.Reset()
				i++
				continue
			}
		}
		if ch == ';' || ch == '|' || ch == '&' || ch == '\n' {
			out = append(out, cur.String())
			cur.Reset()
			continue
		}
		cur.WriteByte(ch)
	}
	out = append(out, cur.String())
	return out
}

func isGhIssueCreate(operands []string) bool {
	var words []string
	for _, t := range operands {
		if t == "--" {
			break
		}
		if strings.HasPrefix(t, "-") {
			continue
		}
		words = append(words, t)
		if len(words) == 2 {
			break
		}
	}
	return len(words) == 2 && words[0] == "issue" && words[1] == "create"
}

func parseGhIssueCreateBodyFlags(operands []string) (body string, bodyFile string, hasBodyFile bool) {
	for i := 0; i < len(operands); i++ {
		t := operands[i]
		if t == "--" {
			break
		}
		switch {
		case t == "--body" || t == "-b":
			if i+1 < len(operands) {
				body = operands[i+1]
				i++
			}
		case strings.HasPrefix(t, "--body="):
			body = strings.TrimPrefix(t, "--body=")
		case strings.HasPrefix(t, "-b="):
			body = strings.TrimPrefix(t, "-b=")
		case t == "--body-file" || t == "-F":
			hasBodyFile = true
			if i+1 < len(operands) {
				bodyFile = operands[i+1]
				i++
			}
		case strings.HasPrefix(t, "--body-file="):
			hasBodyFile = true
			bodyFile = strings.TrimPrefix(t, "--body-file=")
		case strings.HasPrefix(t, "-F="):
			hasBodyFile = true
			bodyFile = strings.TrimPrefix(t, "-F=")
		}
	}
	return body, bodyFile, hasBodyFile
}

func checkGhIssueCreateArgs(operands []string, bodyFiles map[string]string) *Violation {
	body, bodyFile, hasBodyFile := parseGhIssueCreateBodyFlags(operands)
	const fix = "include `Process cause: <value>` (e.g. `none`, `harness-failure`, `verification-gap`) in --body or --body-file"

	if hasBodyFile {
		if bodyFile == "-" || bodyFile == "" {
			return &Violation{
				Reason: ReasonMissingProcessCause,
				Op:     "gh issue create",
				Target: "gh issue create",
				Why:    "cannot verify Process cause from stdin (--body-file -); pass a file path or --body",
				Fix:    fix,
			}
		}
		content, ok := bodyFiles[bodyFile]
		if !ok {
			return &Violation{
				Reason: ReasonMissingProcessCause,
				Op:     "gh issue create",
				Target: bodyFile,
				Why:    "could not read --body-file to verify Process cause declaration",
				Fix:    fix,
			}
		}
		body = content
	} else if body == "" {
		return &Violation{
			Reason: ReasonMissingProcessCause,
			Op:     "gh issue create",
			Target: "gh issue create",
			Why:    "missing --body or --body-file with Process cause declaration",
			Fix:    fix,
		}
	}

	readout := issuepolicy.AssessProcessCause(body)
	if !readout.Valid {
		return &Violation{
			Reason: ReasonMissingProcessCause,
			Op:     "gh issue create",
			Target: "gh issue create",
			Why:    strings.Join(readout.Errors, "; "),
			Fix:    fix,
		}
	}
	return nil
}

func renderMissingProcessCauseReason(violations []Violation) string {
	parts := make([]string, len(violations))
	for i, v := range violations {
		parts[i] = v.Op + ": " + v.Why + " — fix: " + v.Fix
	}
	return ReasonMissingProcessCause + ": " + strings.Join(parts, "; ")
}
