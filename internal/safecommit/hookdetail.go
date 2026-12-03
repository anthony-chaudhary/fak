package safecommit

import (
	"fmt"
	"strings"
	"unicode/utf8"
)

const (
	// maxHookRefusedDetail bounds HOOK_REFUSED Result.Detail (#14338). Unlike generic
	// plumbing diagnostics (trimDetail = 2000), a commit hook chain routinely prints a
	// multi-kilobyte passing pre-commit report before commit-msg refuses; 16 KiB preserves
	// ordinary multi-stage hook runs verbatim without re-running the hook suite.
	maxHookRefusedDetail = 16 * 1024

	// hookRefusedHeadBytes retains leading banner/stage context when hook output exceeds
	// maxHookRefusedDetail, leaving the bulk of the budget for the tail where the failing
	// hook stage prints its refusal verdict.
	hookRefusedHeadBytes = 2 * 1024

	hookRefusedMarkerBudget = 64
)

type hookStageMarker struct {
	stage  string
	needle string
}

// hookStageMarkers maps deterministic hook banners and script paths to the git hook stage
// that emitted them. Because `git commit` runs hooks sequentially (pre-commit ->
// prepare-commit-msg -> commit-msg) and aborts on the first non-zero exit, the stage
// whose marker appears latest in the captured output is the stage that refused.
var hookStageMarkers = []hookStageMarker{
	{stage: "pre-commit", needle: "Running Companion-Aware Pre-Commit Check"},
	{stage: "pre-commit", needle: ".githooks/pre-commit"},
	{stage: "pre-commit", needle: ".git/hooks/pre-commit"},
	{stage: "pre-commit", needle: "hooks/pre-commit"},
	{stage: "pre-commit", needle: "hook 'pre-commit'"},
	{stage: "prepare-commit-msg", needle: ".githooks/prepare-commit-msg"},
	{stage: "prepare-commit-msg", needle: ".git/hooks/prepare-commit-msg"},
	{stage: "prepare-commit-msg", needle: "hooks/prepare-commit-msg"},
	{stage: "prepare-commit-msg", needle: "hook 'prepare-commit-msg'"},
	{stage: "commit-msg", needle: "Running Test-Lifecycle Check"},
	{stage: "commit-msg", needle: "fak-testlint lifecycle"},
	{stage: "commit-msg", needle: ".githooks/commit-msg"},
	{stage: "commit-msg", needle: ".git/hooks/commit-msg"},
	{stage: "commit-msg", needle: "hooks/commit-msg"},
	{stage: "commit-msg", needle: "hook 'commit-msg'"},
}

// formatHookRefusedDetail prepares captured git/hook stderr+stdout for ReasonHookRefused:
// it strips deterministic git line-ending conversion warnings so per-file CRLF noise does
// not consume the detail budget, labels the refusing hook stage when multi-stage markers
// identify it, and trims oversized output by eliding the middle so the refusing stage at
// the tail is never lost (#14338).
func formatHookRefusedDetail(out string) string {
	cleaned := stripGitLineEndingWarnings(out)
	if cleaned == "" {
		return ""
	}
	if stage := detectRefusingHookStage(cleaned); stage != "" && !strings.HasPrefix(cleaned, "[refusing hook: ") {
		cleaned = "[refusing hook: " + stage + "]\n" + cleaned
	}
	return trimHookRefusedDetail(cleaned, maxHookRefusedDetail, hookRefusedHeadBytes)
}

// stripGitLineEndingWarnings removes git's per-file LF/CRLF working-copy conversion
// warnings while preserving all genuine hook and git diagnostics. When input consists
// solely of line-ending warnings, the trimmed input is returned unchanged rather than
// erasing the only diagnostic text.
func stripGitLineEndingWarnings(out string) string {
	normalized := strings.ReplaceAll(out, "\r\n", "\n")
	if strings.TrimSpace(normalized) == "" {
		return ""
	}
	lines := strings.Split(normalized, "\n")
	kept := make([]string, 0, len(lines))
	dropFollowup := false
	for _, line := range lines {
		trimmed := strings.TrimSpace(line)
		if dropFollowup {
			dropFollowup = false
			if trimmed == "The file will have its original line endings in your working directory" ||
				trimmed == "The file will have its original line endings in your working directory." {
				continue
			}
		}
		if isGitLineEndingWarningLine(trimmed) {
			dropFollowup = true
			continue
		}
		kept = append(kept, line)
	}
	joined := strings.TrimSpace(strings.Join(kept, "\n"))
	if joined == "" {
		return strings.TrimSpace(normalized)
	}
	return joined
}

func isGitLineEndingWarningLine(trimmed string) bool {
	if !strings.HasPrefix(trimmed, "warning:") {
		return false
	}
	return strings.Contains(trimmed, "LF will be replaced by CRLF") ||
		strings.Contains(trimmed, "CRLF will be replaced by LF")
}

// detectRefusingHookStage returns the hook stage whose marker appears last in s, or ""
// when no stage marker is present (e.g. a pre-hook git error or a single-line custom hook).
func detectRefusingHookStage(s string) string {
	bestPos := -1
	bestStage := ""
	for _, m := range hookStageMarkers {
		if pos := strings.LastIndex(s, m.needle); pos > bestPos {
			bestPos = pos
			bestStage = m.stage
		}
	}
	return bestStage
}

// trimHookRefusedDetail bounds s to maxBytes while keeping both leading context and the
// trailing refusal output on UTF-8 boundaries.
func trimHookRefusedDetail(s string, maxBytes, headBytes int) string {
	s = strings.TrimSpace(s)
	if maxBytes <= 0 || len(s) <= maxBytes {
		return s
	}
	if maxBytes <= hookRefusedMarkerBudget+16 {
		const ellipsis = "…"
		if maxBytes <= len(ellipsis) {
			return ellipsis[:maxBytes]
		}
		start := utf8SafeSuffixStart(s, len(s)-(maxBytes-len(ellipsis)))
		return ellipsis + s[start:]
	}

	usable := maxBytes - hookRefusedMarkerBudget
	if headBytes < 0 {
		headBytes = 0
	}
	if headBytes > usable/3 {
		headBytes = usable / 3
	}

	headEnd := utf8SafePrefixEnd(s, headBytes)
	if nl := strings.LastIndexByte(s[headEnd/2:headEnd], '\n'); nl >= 0 {
		headEnd = headEnd/2 + nl
	}
	for headEnd > 0 && s[headEnd-1] == '\n' {
		headEnd--
	}

	tailBudget := maxBytes - headEnd - hookRefusedMarkerBudget
	tailStart := utf8SafeSuffixStart(s, len(s)-tailBudget)
	snapWindow := tailBudget / 4
	if snapWindow > 256 {
		snapWindow = 256
	}
	if tailStart+snapWindow > len(s) {
		snapWindow = len(s) - tailStart
	}
	if snapWindow > 0 {
		if nl := strings.IndexByte(s[tailStart:tailStart+snapWindow], '\n'); nl >= 0 {
			tailStart += nl + 1
		}
	}
	for tailStart < len(s) && s[tailStart] == '\n' {
		tailStart++
	}

	marker := fmt.Sprintf("\n… [truncated %d bytes] …\n", tailStart-headEnd)
	if headEnd == 0 {
		return strings.TrimLeft(marker, "\n") + s[tailStart:]
	}
	return s[:headEnd] + marker + s[tailStart:]
}

func utf8SafePrefixEnd(s string, end int) int {
	if end >= len(s) {
		return len(s)
	}
	if end <= 0 {
		return 0
	}
	for end > 0 && !utf8.RuneStart(s[end]) {
		end--
	}
	return end
}

func utf8SafeSuffixStart(s string, start int) int {
	if start <= 0 {
		return 0
	}
	if start >= len(s) {
		return len(s)
	}
	for start < len(s) && !utf8.RuneStart(s[start]) {
		start++
	}
	return start
}
