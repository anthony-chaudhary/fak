package adjudicator

import (
	"crypto/subtle"
	"fmt"
	"regexp"
	"strings"
)

// ReversibilityClass is the preview-gate label for a pending tool call.
type ReversibilityClass string

const (
	ReversibilityReversible    ReversibilityClass = "reversible"
	ReversibilityIrreversible  ReversibilityClass = "irreversible"
	ReversibilityOutwardFacing ReversibilityClass = "outward-facing"
)

// ReversibilityConfirmArg is the reserved argument key a caller must echo to
// confirm an irreversible/outward-facing preview. It is namespaced so ordinary
// tools are unlikely to define it accidentally.
const ReversibilityConfirmArg = "_fak_confirm"

// ReversibilityEnvelope is the bounded preview surfaced before an
// irreversible/outward-facing call is allowed to execute.
type ReversibilityEnvelope struct {
	Class        ReversibilityClass `json:"class"`
	Preview      string             `json:"preview"`
	ConfirmToken string             `json:"confirm_token,omitempty"`
	DryRunHint   string             `json:"dry_run_hint,omitempty"`
	// RewriteCommand / RewriteTool name the sanctioned sidestep this call could be
	// auto-substituted with, and the tool it would run under. They are populated ONLY
	// for the SAFE-subset push (a bare `git push` / `git push <remote>` with no branch)
	// and are empty for every other call — including every dangerous push.
	//
	// This is the CLASSIFIER half only. The opt-in actuation half (a Policy.AutoRepairSidestep knob that turns the
	// reversibility HOLD into an in-flight TRANSFORM) is landed in decide.go, where the rung reads RewriteCommand
	// to perform safe-subset substitutions when auto-repair is opted in.
	// The invariant this half establishes ahead of it is the one that makes the
	// eventual gate safe to write as a bare `env.RewriteCommand != ""`:
	// the safe-subset test lives HERE, so a rung that trusts a non-empty
	// RewriteCommand can never be handed a force/delete/refspec/named-branch push.
	RewriteCommand string `json:"rewrite_command,omitempty"`
	RewriteTool    string `json:"rewrite_tool,omitempty"`
}

var previewSecretRE = regexp.MustCompile(`(?i)(password|token|secret|api[_-]?key|authorization)(=|:)[^\s]+`)
var anyHTTPURLRE = regexp.MustCompile(`(?i)https?://[^\s'"` + "`" + `]+`)
var loopbackHTTPURLRE = regexp.MustCompile(`(?i)^https?://(localhost|127\.0\.0\.1|\[::1\])(:[0-9]+)?(/|$)`)

// ClassifyReversibility labels a pending tool call by the durability of its
// visible effect. The classifier is intentionally cheap and structural: it never
// shells out, never consults tool-specific code, and only escalates the known
// outward/destructive families that need a preview-confirm pause.
func ClassifyReversibility(tool string, args map[string]any) ReversibilityEnvelope {
	class, hint := classifyReversibility(tool, args)
	preview := reversibilityPreview(class, tool, args)
	env := ReversibilityEnvelope{Class: class, Preview: preview, DryRunHint: hint}
	if class != ReversibilityReversible {
		env.ConfirmToken = ReversibilityConfirmToken(class, tool, args)
	}
	// Populate the safe-subset sidestep target. Only a bare `git push` /
	// `git push <remote>` with no branch and no dangerous flag carries a rewrite; a
	// force/delete/tags/all/mirror/refspec/-u/named-branch/sibling push does not, so a
	// future `env.RewriteCommand != ""` gate can never see a dangerous push. Reads
	// the same sink-scoped view the classifier does (#5898): a declared tool's
	// payload prose can no more offer a sidestep than it can classify.
	if cmd := actionCommandText(tool, args); cmd != "" {
		if safeBareGitPush(cmd) {
			env.RewriteCommand = gitPushSidestepCommand
			env.RewriteTool = tool
		} else if safeBareGitPull(cmd) {
			env.RewriteCommand = gitPullSidestepCommand
			env.RewriteTool = tool
		}
	}
	return env
}

// ReversibilityConfirmed returns the call's preview envelope and whether it may
// proceed without another preview pause. Reversible calls are always confirmed;
// irreversible/outward-facing calls must echo the deterministic confirm token.
func ReversibilityConfirmed(tool string, args map[string]any) (ReversibilityEnvelope, bool) {
	env := ClassifyReversibility(tool, args)
	if env.Class == ReversibilityReversible {
		return env, true
	}
	got := confirmationToken(args)
	if got == "" {
		return env, false
	}
	return env, subtle.ConstantTimeCompare([]byte(got), []byte(env.ConfirmToken)) == 1
}

func classifyReversibility(tool string, args map[string]any) (ReversibilityClass, string) {
	// Action rules read the sink-scoped argument view (#5898): a tool that
	// declares which argument keys reach an execution sink exposes only those
	// to the family matchers, so payload prose (a commit message, an issue
	// body) cannot classify. An undeclared tool keeps the full scan.
	cmd := actionCommandText(tool, args)
	// The dry-run scan reads the quote-stripped payload view, not the raw
	// command: a QUOTED "--dry-run" is a mention, and must not launder a
	// destructive command past the preview gate (#2752).
	view := payloadScanView(cmd)
	if hasDryRunPreview(view, args) {
		return ReversibilityReversible, ""
	}
	class, hint := classifyAgainstFamilies(reversibilityFamilies, tool, cmd)
	if class == ReversibilityOutwardFacing && isLocalLoopbackHTTPOnly(cmd) {
		return classifyAgainstNonHTTPWriteFamilies(tool, cmd)
	}
	return class, hint
}

var httpClientHeads = map[string]bool{
	"curl":              true,
	"wget":              true,
	"http":              true,
	"https":             true,
	"invoke-webrequest": true,
	"iwr":               true,
	"invoke-restmethod": true,
	"irm":               true,
}

var curlValueFlags = map[string]bool{
	"-X": true, "--request": true,
	"-d": true, "--data": true, "--data-raw": true, "--data-binary": true, "--data-ascii": true, "--data-urlencode": true, "--json": true,
	"-H": true, "--header": true,
	"-F": true, "--form": true, "--form-string": true,
	"-o": true, "--output": true,
	"-u": true, "--user": true, "-U": true,
	"-A": true, "--user-agent": true,
	"-e": true, "--referer": true,
	"-b": true, "--cookie": true, "-c": true, "--cookie-jar": true,
	"-m": true, "--max-time": true, "--connect-timeout": true,
	"--retry": true, "--retry-delay": true, "--retry-max-time": true,
	"-w": true, "--write-out": true,
	"-D": true, "--dump-header": true,
	"-T": true, "--upload-file": true,
	"--cacert": true, "--cert": true, "--key": true, "--capath": true,
	"-r": true, "--range": true, "-C": true, "--continue-at": true,
	"-y": true, "--speed-time": true, "-Y": true, "--speed-limit": true,
	"-z": true, "--time-cond": true, "-E": true, "--interface": true,
	"--oauth2-bearer": true,
}

var curlUnsafeFlags = map[string]bool{
	"-K": true, "--config": true,
	"-x": true, "--proxy": true, "--preproxy": true,
	"--socks4": true, "--socks4a": true, "--socks5": true, "--socks5-hostname": true,
	"--resolve": true, "--connect-to": true,
}

var wgetValueFlags = map[string]bool{
	"--post-data": true, "--post-file": true, "--body-data": true, "--body-file": true,
	"--method": true, "--header": true,
	"-O": true, "--output-document": true, "-o": true, "--output-file": true,
	"-U": true, "--user-agent": true, "-T": true, "--timeout": true,
	"-t": true, "--tries": true, "-P": true, "--directory-prefix": true,
	"--user": true, "--password": true, "--http-user": true, "--http-password": true,
}

var wgetUnsafeFlags = map[string]bool{
	"-i": true, "--input-file": true, "--config": true, "-e": true, "--execute": true,
}

var httpieValueFlags = map[string]bool{
	"-a": true, "--auth": true, "--auth-type": true,
	"-o": true, "--output": true,
	"--session": true, "--session-read-only": true,
	"--timeout": true, "--max-redirects": true,
	"--style": true, "--pretty": true, "--format-options": true,
	"-p": true, "--print": true, "--verify": true, "--cert": true, "--cert-key": true, "--ssl": true,
}

var psHTTPValueFlags = map[string]bool{
	"-method": true, "-body": true, "-headers": true, "-contenttype": true,
	"-outfile": true, "-infile": true, "-useragent": true, "-timeoutsec": true,
	"-credential": true, "-authentication": true, "-token": true,
	"-websession": true, "-sessionvariable": true, "-maximumredirection": true,
}

func isLocalLoopbackHTTPOnly(cmd string) bool {
	if strings.TrimSpace(cmd) == "" {
		return false
	}
	httpSegs := 0
	for _, seg := range quoteAwareSegmentTexts(cmd) {
		if quotedPayloadIsLive(seg) {
			return false
		}
		fields := reversibilityCommandFields(seg)
		if fields == nil {
			if segmentHasHTTPClientHead(seg) {
				return false
			}
			continue
		}
		fields = stripCommandWrappersRaw(fields)
		if len(fields) == 0 {
			continue
		}
		headWord, ok := reversibilityShellWord(fields[0])
		if !ok {
			return false
		}
		head := ghHead(headWord)
		if !httpClientHeads[head] {
			continue
		}
		httpSegs++
		if !httpClientSegmentLoopbackOnly(head, fields[1:]) {
			return false
		}
	}
	return httpSegs > 0
}

func segmentHasHTTPClientHead(seg string) bool {
	fields := quoteAwareFields(seg)
	fields = stripCommandWrappersRaw(fields)
	if len(fields) == 0 {
		return false
	}
	return httpClientHeads[ghHead(unquoteSpans(fields[0]))]
}

func stripCommandWrappersRaw(fields []string) []string {
	for len(fields) > 0 {
		bare := unquoteSpans(fields[0])
		if !envAssignmentRE.MatchString(bare) && !commandWrapperHeads[strings.ToLower(bare)] {
			break
		}
		fields = fields[1:]
	}
	return fields
}

func httpClientSegmentLoopbackOnly(head string, rawArgs []string) bool {
	loopbackURLs := 0
	endOfFlags := false
	seenHTTPieURL := false
	for i := 0; i < len(rawArgs); i++ {
		tok, ok := reversibilityShellWord(rawArgs[i])
		if !ok {
			return false
		}
		if !allEmbeddedURLsLoopback(tok) {
			return false
		}
		if !endOfFlags && tok == "--" {
			endOfFlags = true
			continue
		}
		if !endOfFlags && strings.HasPrefix(tok, "-") && len(tok) > 1 {
			if isUnsafeHTTPClientFlag(head, tok) {
				return false
			}
			if urlVal, hasInlineURL, takesNextURL := parseHTTPURLFlag(head, tok); hasInlineURL {
				if !isLoopbackURLToken(urlVal) {
					return false
				}
				loopbackURLs++
				continue
			} else if takesNextURL {
				if i+1 >= len(rawArgs) {
					return false
				}
				i++
				nextTok, ok := reversibilityShellWord(rawArgs[i])
				if !ok || !allEmbeddedURLsLoopback(nextTok) || !isLoopbackURLToken(nextTok) {
					return false
				}
				loopbackURLs++
				continue
			}
			if httpFlagConsumesNext(head, tok) {
				if i+1 >= len(rawArgs) {
					return false
				}
				i++
				valTok, ok := reversibilityShellWord(rawArgs[i])
				if !ok || !allEmbeddedURLsLoopback(valTok) {
					return false
				}
			}
			continue
		}
		if head == "http" || head == "https" {
			if !seenHTTPieURL && isHTTPMethodToken(tok) {
				continue
			}
			if seenHTTPieURL && isHTTPieRequestItem(tok) {
				continue
			}
			if !isLoopbackURLToken(tok) {
				return false
			}
			seenHTTPieURL = true
			loopbackURLs++
			continue
		}
		if !isLoopbackURLToken(tok) {
			return false
		}
		loopbackURLs++
	}
	return loopbackURLs > 0
}

func allEmbeddedURLsLoopback(tok string) bool {
	for _, u := range anyHTTPURLRE.FindAllString(tok, -1) {
		if !isLoopbackURLToken(u) {
			return false
		}
	}
	return true
}

func isLoopbackURLToken(tok string) bool {
	if tok == "" || strings.ContainsAny(tok, "$`") {
		return false
	}
	return loopbackHTTPURLRE.MatchString(tok)
}

func isUnsafeHTTPClientFlag(head, tok string) bool {
	flagName := tok
	if eq := strings.IndexAny(flagName, "=:"); eq > 0 {
		flagName = flagName[:eq]
	}
	switch head {
	case "curl":
		if curlUnsafeFlags[flagName] {
			return true
		}
		return strings.HasPrefix(tok, "-K") || strings.HasPrefix(tok, "-x")
	case "wget":
		if wgetUnsafeFlags[flagName] {
			return true
		}
		return strings.HasPrefix(tok, "-i") && !strings.HasPrefix(tok, "--")
	case "invoke-webrequest", "iwr", "invoke-restmethod", "irm":
		return strings.EqualFold(flagName, "-proxy")
	}
	return false
}

func parseHTTPURLFlag(head, tok string) (inlineVal string, hasInline bool, takesNext bool) {
	switch head {
	case "curl":
		if tok == "--url" {
			return "", false, true
		}
		if strings.HasPrefix(tok, "--url=") {
			return tok[len("--url="):], true, false
		}
	case "invoke-webrequest", "iwr", "invoke-restmethod", "irm":
		lower := strings.ToLower(tok)
		if lower == "-uri" {
			return "", false, true
		}
		if strings.HasPrefix(lower, "-uri:") || strings.HasPrefix(lower, "-uri=") {
			return tok[len("-uri:"):], true, false
		}
	}
	return "", false, false
}

func httpFlagConsumesNext(head, tok string) bool {
	if strings.ContainsAny(tok, "=:") {
		return false
	}
	switch head {
	case "curl":
		return curlValueFlags[tok]
	case "wget":
		return wgetValueFlags[tok]
	case "http", "https":
		return httpieValueFlags[tok]
	case "invoke-webrequest", "iwr", "invoke-restmethod", "irm":
		return psHTTPValueFlags[strings.ToLower(tok)]
	}
	return false
}

func isHTTPMethodToken(tok string) bool {
	switch strings.ToUpper(tok) {
	case "GET", "POST", "PUT", "PATCH", "DELETE", "HEAD", "OPTIONS":
		return true
	default:
		return false
	}
}

func isHTTPieRequestItem(tok string) bool {
	if strings.Contains(tok, "://") || strings.ContainsAny(tok, "$`") {
		return false
	}
	return strings.ContainsAny(tok, "=:@")
}

func classifyAgainstNonHTTPWriteFamilies(tool, cmd string) (ReversibilityClass, string) {
	filtered := make([]reversibilityFamily, 0, len(reversibilityFamilies))
	for _, f := range reversibilityFamilies {
		if f.name == "http-write" {
			continue
		}
		filtered = append(filtered, f)
	}
	return classifyAgainstFamilies(filtered, tool, cmd)
}

func reversibilityPreview(class ReversibilityClass, tool string, args map[string]any) string {
	if cmd := commandText(args); cmd != "" {
		return string(class) + " command: " + previewSnippet(cmd)
	}
	if target := targetPath(args); target != "" {
		return fmt.Sprintf("%s tool %q targeting %s", class, tool, previewSnippet(target))
	}
	return fmt.Sprintf("%s tool %q", class, tool)
}

func previewSnippet(s string) string {
	s = strings.Join(strings.Fields(s), " ")
	s = previewSecretRE.ReplaceAllString(s, "$1=[REDACTED]")
	const max = 180
	if len(s) <= max {
		return s
	}
	return s[:max-3] + "..."
}
