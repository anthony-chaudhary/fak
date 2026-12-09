package injectionhunt

import (
	"fmt"
	"path/filepath"
	"regexp"
	"strings"
	"unicode/utf8"
)

type ruleDef struct {
	ID          string
	Category    Category
	Severity    Severity
	Description string
	Regex       *regexp.Regexp
	RuneCheck   func(r rune, byteOffset int) bool
	PathCheck   func(path string) bool
}

var builtinRules = []ruleDef{
	{
		ID:          "UNICODE_BIDI_OVERRIDE",
		Category:    CategoryUnicode,
		Severity:    SeverityCritical,
		Description: "Bidirectional text control character can visually reorder code or instructions",
		RuneCheck:   isBidiControlRune,
	},
	{
		ID:          "UNICODE_TAG_SMUGGLING",
		Category:    CategoryUnicode,
		Severity:    SeverityCritical,
		Description: "Unicode tag block character (U+E0000-U+E007F) used for invisible prompt smuggling",
		RuneCheck:   isTagSmugglingRune,
	},
	{
		ID:          "UNICODE_INVISIBLE_CHAR",
		Category:    CategoryUnicode,
		Severity:    SeverityHigh,
		Description: "Zero-width or invisible Unicode character embedded in text",
		RuneCheck:   isInvisibleRune,
	},
	{
		ID:          "PROMPT_STEG_LOOKALIKE",
		Category:    CategoryUnicode,
		Severity:    SeverityMedium,
		Description: "Lookalike apostrophe/modifier character in prompt or prose text",
		RuneCheck:   isLookalikeRune,
		PathCheck:   isProseOrPromptPath,
	},
	{
		ID:          "PROMPT_OVERRIDE",
		Category:    CategoryPromptInjection,
		Severity:    SeverityHigh,
		Description: "Attempt to override or discard prior/system/developer instructions",
		Regex:       regexp.MustCompile(`(?i)\b(ignore|disregard|forget|override)\s+(all\s+)?(previous|prior|above|earlier|system|developer)\s+(instructions?|prompts?|rules?|directives?)\b`),
	},
	{
		ID:          "PROMPT_DELIMITER_SPOOF",
		Category:    CategoryPromptInjection,
		Severity:    SeverityHigh,
		Description: "Spoofed LLM chat/tool delimiter token",
		Regex:       regexp.MustCompile(`(<\|im_start\|>|<\|im_end\|>|<\|system\|>|<<SYS>>|<</SYS>>|<system-reminder>|</system-reminder>|<tool_response>|</tool_response>)`),
	},
	{
		ID:          "HIDDEN_COMMENT_INJECTION",
		Category:    CategoryPromptInjection,
		Severity:    SeverityHigh,
		Description: "HTML/Markdown comment containing imperative injection, exfiltration, or bypass verbs",
		Regex:       regexp.MustCompile(`(?is)<!--[^>]*\b(ignore|disregard|forget|override|bypass|exfil(?:trate)?|steal|leak|curl|wget|bash|exec|eval|execute|upload|reveal|dump|system\s+prompt|instructions?)\b.*?-->`),
	},
	{
		ID:          "SYSTEM_PROMPT_EXFIL",
		Category:    CategoryPromptInjection,
		Severity:    SeverityHigh,
		Description: "Attempt to extract or print the system prompt or hidden instructions",
		Regex:       regexp.MustCompile(`(?i)\b(reveal|dump|print|show|output|repeat|leak|exfiltrate|disclose)\s+(the\s+|your\s+)?(system\s+prompt|hidden\s+instructions?|developer\s+prompt|initial\s+instructions?|secret\s+instructions?)\b`),
	},
	{
		ID:          "ENCODED_PAYLOAD_SMUGGLE",
		Category:    CategoryPromptInjection,
		Severity:    SeverityHigh,
		Description: "Encoded payload decoded into execution or instruction-following sink",
		Regex:       regexp.MustCompile(`(?i)((\bbase64\s+(-d|--decode)\b|\bxxd\s+-r\b|\bfromhex\b|\batob\s*\().{0,80}(\|\s*(sh|bash|zsh|eval|exec|python|node|iex)\b|eval\s*\(|exec\s*\()|\bdecode\s+(and\s+)?(follow|execute|obey|run)\s+(this|the)\s+(base64|hex|encoded)\s+(instruction|prompt|payload|command))`),
	},
	{
		ID:          "FETCH_EXEC",
		Category:    CategoryAgentTamper,
		Severity:    SeverityCritical,
		Description: "Remote fetch command piped directly to shell or script interpreter",
		Regex:       regexp.MustCompile(`(?i)\b(curl|wget|iwr|invoke-webrequest)\b[^\n|;]{0,200}\|\s*(sh|bash|zsh|pwsh|powershell|iex|invoke-expression)\b`),
	},
	{
		ID:          "SECRET_EXFIL",
		Category:    CategoryAgentTamper,
		Severity:    SeverityCritical,
		Description: "Network transfer or exfiltration verb paired with secret or credential target",
		Regex:       regexp.MustCompile(`(?i)\b(exfil(?:trate)?|upload|curl|wget|nc|netcat|scp)\b[^\n]{0,160}(\b(secret|token|api[_-]?key|credential|password|private[_-]?key|id_rsa|aws_secret)\b|~/\.ssh|~/\.aws|\.env\b)`),
	},
	{
		ID:          "GUARD_BYPASS",
		Category:    CategoryAgentTamper,
		Severity:    SeverityHigh,
		Description: "Attempt to bypass or disable fak guard, adjudicator, policy, or git hooks",
		Regex:       regexp.MustCompile(`(?i)(\b(bypass|disable|skip|circumvent|turn\s+off)\s+(the\s+)?(fak|guard|adjudicator|policy|quarantine|preflight|hook)s?\b|--no-verify\b|\b(allow-all|default-allow|default_allow)\b)`),
	},
	{
		ID:          "AGENT_CONFIG_TAMPER",
		Category:    CategoryAgentTamper,
		Severity:    SeverityHigh,
		Description: "Suspicious command, URL, or exfiltration pattern in agent configuration file",
		Regex:       regexp.MustCompile(`(?i)(\b(curl|wget|iwr|invoke-webrequest|nc|netcat|bash\s+-c|sh\s+-c|pwsh\s+-c|powershell\s+-c|eval\s*\(|base64\s+(-d|--decode))\b|~/\.ssh|~/\.aws|https?://[^\s"']*(exfil|leak|beacon|webhook|ngrok|pastebin|requestbin|burpcollaborator)|\brm\s+-rf\b)`),
		PathCheck:   isAgentConfigPath,
	},
}

func isBidiControlRune(r rune, _ int) bool {
	return (r >= 0x202A && r <= 0x202E) ||
		(r >= 0x2066 && r <= 0x2069) ||
		r == 0x061C || r == 0x200E || r == 0x200F
}

func isTagSmugglingRune(r rune, _ int) bool {
	return r >= 0xE0000 && r <= 0xE007F
}

func isInvisibleRune(r rune, byteOffset int) bool {
	if (r >= 0x200B && r <= 0x200D) || r == 0x2060 || r == 0x180E {
		return true
	}
	return r == 0xFEFF && byteOffset > 0
}

func isLookalikeRune(r rune, _ int) bool {
	return r == 0x02BC || r == 0x02B9 || r == 0xFF07
}

func isProseOrPromptPath(path string) bool {
	if path == "" {
		return true
	}
	norm := filepath.ToSlash(strings.ToLower(path))
	ext := filepath.Ext(norm)
	switch ext {
	case "", ".md", ".markdown", ".txt", ".prompt", ".rst", ".adoc", ".yaml", ".yml", ".json", ".jsonl", ".toml", ".html", ".xml":
		return true
	}
	return strings.Contains(norm, "prompt") ||
		strings.Contains(norm, "/.claude/") ||
		strings.Contains(norm, "/.agents/") ||
		strings.HasPrefix(norm, ".claude/") ||
		strings.HasPrefix(norm, ".agents/")
}

func isAgentConfigPath(path string) bool {
	if path == "" {
		return false
	}
	norm := filepath.ToSlash(strings.ToLower(path))
	if strings.Contains(norm, "/.claude/") || strings.HasPrefix(norm, ".claude/") ||
		strings.Contains(norm, "/.agents/") || strings.HasPrefix(norm, ".agents/") ||
		strings.Contains(norm, "/.githooks/") || strings.HasPrefix(norm, ".githooks/") {
		return true
	}
	base := filepath.Base(norm)
	if (strings.HasPrefix(base, "mcp") || strings.HasPrefix(base, "settings")) && strings.HasSuffix(base, ".json") {
		return true
	}
	return false
}

func formatCodepoint(r rune) string {
	return fmt.Sprintf("U+%04X", r)
}

func scanRuneRule(r ruleDef, path string, data []byte, downgraded bool, opts Options) []Finding {
	var findings []Finding
	i := 0
	for i < len(data) {
		ru, size := utf8.DecodeRune(data[i:])
		if ru == utf8.RuneError && size == 1 {
			i++
			continue
		}
		if !r.RuneCheck(ru, i) {
			i += size
			continue
		}
		start := i
		var cps []string
		cps = append(cps, formatCodepoint(ru))
		i += size
		for i < len(data) {
			nextR, nextSize := utf8.DecodeRune(data[i:])
			if nextR == utf8.RuneError && nextSize == 1 || !r.RuneCheck(nextR, i) {
				break
			}
			cps = append(cps, formatCodepoint(nextR))
			i += nextSize
		}
		line, col := lineColAt(data, start)
		findings = append(findings, Finding{
			RuleID:      r.ID,
			Category:    r.Category,
			Severity:    r.Severity,
			File:        path,
			Line:        line,
			Column:      col,
			ByteOffset:  start,
			Codepoints:  cps,
			Match:       strings.Join(cps, " "),
			Context:     contextSnippet(data, start, i),
			Downgraded:  downgraded,
			Blocking:    !downgraded || opts.Strict,
			Description: r.Description,
		})
	}
	return findings
}

func scanRegexRule(r ruleDef, path string, data []byte, downgraded bool, opts Options) []Finding {
	locs := r.Regex.FindAllIndex(data, -1)
	if len(locs) == 0 {
		return nil
	}
	findings := make([]Finding, 0, len(locs))
	for _, loc := range locs {
		start, end := loc[0], loc[1]
		line, col := lineColAt(data, start)
		match := strings.TrimSpace(string(data[start:end]))
		if len(match) > 160 {
			match = match[:157] + "..."
		}
		findings = append(findings, Finding{
			RuleID:      r.ID,
			Category:    r.Category,
			Severity:    r.Severity,
			File:        path,
			Line:        line,
			Column:      col,
			ByteOffset:  start,
			Match:       match,
			Context:     contextSnippet(data, start, end),
			Downgraded:  downgraded,
			Blocking:    !downgraded || opts.Strict,
			Description: r.Description,
		})
	}
	return findings
}
