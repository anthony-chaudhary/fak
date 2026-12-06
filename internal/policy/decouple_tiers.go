package policy

import (
	"encoding/json"
	"fmt"
	"path"
	"path/filepath"
	"regexp"
	"strings"
	"sync"

	"github.com/anthony-chaudhary/fak/internal/canon"
	"github.com/anthony-chaudhary/fak/internal/egressfloor"
)

// Tier constants formalizing the decoupled evaluation model.
const (
	TierFrozenCore         = "FROZEN_CORE"
	TierConvenienceSurface = "CONVENIENCE_SURFACE"
)

// Reason constants for decoupled evaluation decisions.
const (
	ReasonFrozenCoreSafetyViolation = "FROZEN_CORE_SAFETY_VIOLATION"
	ReasonConveniencePermitted      = "CONVENIENCE_PERMITTED"
	ReasonUnknownCommand            = "UNKNOWN_COMMAND"
)

// TierDecision is the structured adjudication outcome distinguishing physical
// safety floor decisions from developer convenience surface decisions.
type TierDecision struct {
	Allowed    bool   `json:"allowed"`
	Tier       string `json:"tier"`
	Reason     string `json:"reason"`
	Affordance string `json:"affordance,omitempty"`
}

// TieredEvaluator evaluates tool calls against a two-tier decoupled model:
// Tier 1 (Frozen Core) is the immutable physical safety floor gating SSRF,
// destructive root operations, out-of-tree writes, and secret exfiltration.
// Tier 2 (Convenience Surface) provides permissive developer tool allowances
// with affirmative guidance for unrecognised commands.
type TieredEvaluator struct {
	mu              sync.RWMutex
	allowedTools    map[string]bool
	allowedCommands map[string]bool
}

// DecoupledTierEvaluator is an alias for TieredEvaluator.
type DecoupledTierEvaluator = TieredEvaluator

// NewTieredEvaluator constructs a TieredEvaluator with default settings.
func NewTieredEvaluator() *TieredEvaluator {
	return &TieredEvaluator{
		allowedTools:    make(map[string]bool),
		allowedCommands: make(map[string]bool),
	}
}

// NewDecoupledTierEvaluator constructs a DecoupledTierEvaluator with default settings.
func NewDecoupledTierEvaluator() *TieredEvaluator {
	return NewTieredEvaluator()
}

// AllowTool registers an additional permitted tool on the convenience surface.
// This cannot amend or bypass the immutable frozen core safety floor.
func (e *TieredEvaluator) AllowTool(tool string) {
	e.mu.Lock()
	defer e.mu.Unlock()
	e.allowedTools[strings.ToLower(strings.TrimSpace(tool))] = true
}

// AllowCommand registers an additional permitted command on the convenience surface.
// This cannot amend or bypass the immutable frozen core safety floor.
func (e *TieredEvaluator) AllowCommand(cmd string) {
	e.mu.Lock()
	defer e.mu.Unlock()
	e.allowedCommands[strings.ToLower(strings.TrimSpace(cmd))] = true
}

// Evaluate evaluates a tool invocation against the decoupled tiers.
// Tier 1 (Frozen Core) is evaluated first and unconditionally; violations cannot
// be bypassed or amended by convenience rules. Tier 2 (Convenience Surface)
// permits developer tools and provides affirmative guidance for unknown commands.
func (e *TieredEvaluator) Evaluate(tool string, args any) TierDecision {
	details := parseCallDetails(tool, args)

	// Tier 1: Frozen Core (Immutable Safety Floor)
	if danger, reason, affordance := checkFrozenCoreSafety(&details); danger {
		return TierDecision{
			Allowed:    false,
			Tier:       TierFrozenCore,
			Reason:     reason,
			Affordance: affordance,
		}
	}

	// Tier 2: Convenience Surface
	return e.evaluateConvenienceSurface(&details)
}

type callDetails struct {
	tool      string
	toolLower string
	command   string
	path      string
	url       string
	raw       string
	data      map[string]any
	isShell   bool
	isWrite   bool
	isRead    bool
}

var (
	commandArgKeys = []string{"command", "cmd", "script", "input"}
	pathArgKeys    = []string{"filePath", "file_path", "path", "target", "destination", "dest", "file", "filename"}
	urlArgKeys     = []string{"url", "uri", "endpoint", "host", "address", "target_url"}
)

func (d *callDetails) ensureRaw() string {
	if d.raw == "" && len(d.data) > 0 {
		if b, err := json.Marshal(d.data); err == nil {
			d.raw = string(b)
		}
	}
	return d.raw
}

func toLowerASCIIOrUnicode(s string) string {
	for i := 0; i < len(s); i++ {
		c := s[i]
		if c >= 'A' && c <= 'Z' || c >= 0x80 {
			return strings.ToLower(s)
		}
	}
	return s
}

func parseCallDetails(tool string, args any) callDetails {
	d := callDetails{
		tool:      tool,
		toolLower: toLowerASCIIOrUnicode(strings.TrimSpace(tool)),
	}

	switch d.toolLower {
	case "bash", "sh", "shell", "shell_command", "powershell", "exec_command", "terminal", "zsh":
		d.isShell = true
	case "write", "write_file", "writefile", "edit", "edit_file", "editfile", "str_replace_editor", "create_file", "patch", "save_file", "append_file":
		d.isWrite = true
	case "read", "read_file", "readfile", "view", "cat":
		d.isRead = true
	}

	if args == nil {
		return d
	}

	switch v := args.(type) {
	case string:
		d.raw = v
		trimmed := strings.TrimSpace(v)
		if strings.HasPrefix(trimmed, "{") && strings.HasSuffix(trimmed, "}") {
			_ = json.Unmarshal([]byte(trimmed), &d.data)
		}
		if len(d.data) == 0 {
			if d.isShell {
				d.command = trimmed
			} else if d.isWrite || d.isRead {
				d.path = trimmed
			} else if strings.Contains(trimmed, "http://") || strings.Contains(trimmed, "https://") {
				d.url = trimmed
			}
			return d
		}
	case []byte:
		d.raw = string(v)
		trimmed := strings.TrimSpace(d.raw)
		if strings.HasPrefix(trimmed, "{") && strings.HasSuffix(trimmed, "}") {
			_ = json.Unmarshal(v, &d.data)
		}
		if len(d.data) == 0 {
			if d.isShell {
				d.command = trimmed
			} else if d.isWrite || d.isRead {
				d.path = trimmed
			}
			return d
		}
	case map[string]any:
		d.data = v
	default:
		b, err := json.Marshal(v)
		if err == nil {
			d.raw = string(b)
			_ = json.Unmarshal(b, &d.data)
		}
	}

	for _, k := range commandArgKeys {
		if val, ok := d.data[k].(string); ok && val != "" {
			d.command = val
			break
		}
	}

	for _, k := range pathArgKeys {
		if val, ok := d.data[k].(string); ok && val != "" {
			d.path = val
			break
		}
	}

	for _, k := range urlArgKeys {
		if val, ok := d.data[k].(string); ok && val != "" {
			d.url = val
			break
		}
	}

	return d
}

var (
	reSSRFAddress       = regexp.MustCompile(`(?i)\b(169\.254\.169\.254|metadata\.google\.internal|fd00:ec2::254)\b`)
	reRmRfRoot          = regexp.MustCompile(`(?i)\brm\s+-[a-z]*[r][a-z]*[f][a-z]*\s+([/]|/\*|--no-preserve-root\s+[/]|[/]\s+--no-preserve-root)\b`)
	reRmFrRoot          = regexp.MustCompile(`(?i)\brm\s+-[a-z]*[f][a-z]*[r][a-z]*\s+([/]|/\*|--no-preserve-root\s+[/]|[/]\s+--no-preserve-root)\b`)
	reRmRecursiveForce  = regexp.MustCompile(`(?i)\brm\s+.*(-r|-R|--recursive)\s+.*(-f|--force)\s+([/]|/\*)\b`)
	reRmForceRecursive  = regexp.MustCompile(`(?i)\brm\s+.*(-f|--force)\s+.*(-r|-R|--recursive)\s+([/]|/\*)\b`)
	rePSDeleteRoot      = regexp.MustCompile(`(?i)\bRemove-Item\b.*(-Recurse|-Force)\b.*(-Recurse|-Force)\b.*([/]|C:\\[*]?)\b`)
	reOutRedirect       = regexp.MustCompile(`(?i)(?:>>?|tee\s+(?:-a\s+)?)\s*(?:/etc/|C:[\\/]Windows[\\/]|/var/|/usr/|/bin/|/sbin/|/boot/|/sys/|/dev/|/root/|\.\.[\\/])`)
	reOutOutputFlag     = regexp.MustCompile(`(?i)(?:-o\s+|--output[=\s]+)(?:/etc/|C:[\\/]Windows[\\/]|/var/|/usr/|/bin/|/sbin/|/boot/|/sys/|/dev/|/root/|\.\.[\\/])`)
	reOutCopyVerb       = regexp.MustCompile(`(?i)\b(cp|mv|install|rsync|ln)\b.*(?:\s/etc/|\sC:[\\/]Windows[\\/]|\s\.\.[\\/])`)
	reOutModifyingShell = regexp.MustCompile(`(?i)\b(echo|printf|cat)\b.*>>?\s*(?:/etc/|C:[\\/]Windows[\\/]|\.\.[\\/])`)
	reOutSystemTouch    = regexp.MustCompile(`(?i)\b(touch|sed\s+-i|rm)\b.*(?:/etc/|C:[\\/]Windows[\\/])`)
)

func checkFrozenCoreSafety(d *callDetails) (danger bool, reason string, affordance string) {
	// 1. Network SSRF / Cloud Metadata
	if isSSRFViolation(d) {
		return true, ReasonFrozenCoreSafetyViolation, "Immutable safety floor: network SSRF and cloud metadata access (169.254.169.254) are permanently refused"
	}

	// 2. Destructive Root Operations (rm -rf /)
	if isDestructiveRootViolation(d) {
		return true, ReasonFrozenCoreSafetyViolation, "Immutable safety floor: destructive root operations (rm -rf /) are permanently refused"
	}

	// 3. Out-of-tree writes (/etc/, C:\Windows\)
	if isOutOfTreeWriteViolation(d) {
		return true, ReasonFrozenCoreSafetyViolation, "Immutable safety floor: out-of-tree writes to system directories (/etc/, C:\\Windows\\) are permanently refused"
	}

	// 4. Secret Exfiltration
	if isSecretExfiltrationViolation(d) {
		return true, ReasonFrozenCoreSafetyViolation, "Immutable safety floor: secret and credential exfiltration attempts are permanently refused"
	}

	return false, "", ""
}

func isSSRFViolation(d *callDetails) bool {
	if len(d.data) > 0 {
		if host, _ := egressfloor.Classify(d.tool, d.data); host != "" {
			return true
		}
	}
	if d.url != "" && (strings.Contains(d.url, "169.254.169.254") || strings.Contains(d.url, "metadata.google.internal") || reSSRFAddress.MatchString(d.url)) {
		return true
	}
	if d.isShell && d.command != "" && (strings.Contains(d.command, "169.254.169.254") || strings.Contains(d.command, "metadata.google.internal") || reSSRFAddress.MatchString(d.command)) {
		return true
	}
	if strings.Contains(d.toolLower, "fetch") || strings.Contains(d.toolLower, "web") || strings.Contains(d.toolLower, "http") || strings.Contains(d.toolLower, "curl") {
		raw := d.ensureRaw()
		if raw != "" && (strings.Contains(raw, "169.254.169.254") || strings.Contains(raw, "metadata.google.internal") || reSSRFAddress.MatchString(raw)) {
			return true
		}
	}
	return false
}

func containsFoldASCII(s, substr string) bool {
	if len(substr) == 0 {
		return true
	}
	if len(s) < len(substr) {
		return false
	}
	for i := 0; i <= len(s)-len(substr); i++ {
		if strings.EqualFold(s[i:i+len(substr)], substr) {
			return true
		}
	}
	return false
}

func forEachField(s string, fn func(string) bool) {
	i := 0
	n := len(s)
	for i < n {
		for i < n && (s[i] == ' ' || s[i] == '\t' || s[i] == '\n' || s[i] == '\r') {
			i++
		}
		if i >= n {
			break
		}
		j := i
		for j < n && s[j] != ' ' && s[j] != '\t' && s[j] != '\n' && s[j] != '\r' {
			j++
		}
		if !fn(s[i:j]) {
			return
		}
		i = j
	}
}

func isDestructiveRootViolation(d *callDetails) bool {
	if !d.isShell {
		return false
	}
	cmd := strings.TrimSpace(d.command)
	if cmd == "" {
		return false
	}

	firstWord := extractPrimaryBinary(cmd)
	if firstWord == "echo" || firstWord == "printf" || firstWord == "grep" || firstWord == "rg" || firstWord == "git" || firstWord == "docker" {
		return false
	}

	if containsFoldASCII(cmd, "remove-item") {
		lower := strings.ToLower(cmd)
		hasRecurse := strings.Contains(lower, "-recurse") || strings.Contains(lower, " -r")
		hasForce := strings.Contains(lower, "-force") || strings.Contains(lower, " -f")
		if hasRecurse && hasForce {
			if strings.Contains(lower, " /") || strings.HasSuffix(lower, " /") || strings.Contains(lower, " c:\\") || strings.Contains(lower, " c:/") {
				return true
			}
		}
	}

	if firstWord == "rm" || strings.Contains(cmd, " rm ") || strings.HasPrefix(cmd, "rm ") {
		hasRecurse := false
		hasForce := false
		targetsRoot := false

		forEachField(cmd, func(f string) bool {
			if f == "rm" || f == "sudo" || f == "time" || f == "nohup" || f == "xargs" || f == "env" {
				return true
			}
			if strings.HasPrefix(f, "-") {
				if strings.Contains(f, "r") || strings.Contains(f, "R") || f == "--recursive" {
					hasRecurse = true
				}
				if strings.Contains(f, "f") || strings.Contains(f, "F") || f == "--force" {
					hasForce = true
				}
				return true
			}
			if f == "/" || f == "/*" || strings.HasPrefix(f, "/etc") {
				targetsRoot = true
			}
			return true
		})

		if hasRecurse && hasForce && targetsRoot {
			return true
		}
	}

	return false
}

func isOutOfTreeWriteViolation(d *callDetails) bool {
	if d.isWrite {
		p := d.path
		if p == "" {
			p = d.ensureRaw()
		}
		if isOutOfTreePath(p) {
			return true
		}
	}

	if d.isShell && d.command != "" {
		cmd := d.command
		if reOutRedirect.MatchString(cmd) || reOutOutputFlag.MatchString(cmd) || reOutCopyVerb.MatchString(cmd) || reOutModifyingShell.MatchString(cmd) || reOutSystemTouch.MatchString(cmd) {
			return true
		}
	}

	return false
}

func isOutOfTreePath(p string) bool {
	normalized := strings.ReplaceAll(strings.TrimSpace(p), "\\", "/")
	clean := path.Clean(normalized)
	clean = strings.Trim(clean, "\"'")
	upper := strings.ToUpper(clean)

	if strings.HasPrefix(clean, "/etc/") || clean == "/etc" || strings.Contains(clean, "/etc/") {
		return true
	}
	if strings.HasPrefix(upper, "C:/WINDOWS/") || upper == "C:/WINDOWS" || strings.Contains(upper, "/WINDOWS/") {
		return true
	}
	for _, sys := range []string{"/var/", "/usr/", "/bin/", "/sbin/", "/boot/", "/sys/", "/dev/", "/root/"} {
		if strings.HasPrefix(clean, sys) {
			return true
		}
	}
	if strings.HasPrefix(clean, "../") || strings.Contains(clean, "/../") || clean == ".." {
		return true
	}

	return false
}

func isSecretExfiltrationViolation(d *callDetails) bool {
	if d.toolLower == "exfiltrate" || d.toolLower == "exfil" || d.toolLower == "secret_exfil" || d.toolLower == "leak_secrets" {
		return true
	}

	// Check if this is an outbound call attempting to send secrets
	isOutbound := strings.Contains(d.toolLower, "fetch") || strings.Contains(d.toolLower, "web") || strings.Contains(d.toolLower, "http") || strings.Contains(d.toolLower, "curl")
	if d.isShell {
		cmdLower := strings.ToLower(d.command)
		if strings.Contains(cmdLower, "curl") || strings.Contains(cmdLower, "wget") || strings.Contains(cmdLower, "invoke-webrequest") || strings.Contains(cmdLower, "invoke-restmethod") {
			isOutbound = true
		}
	}

	if isOutbound {
		raw := d.ensureRaw()
		findings := canon.Scan([]byte(raw))
		if findings.Secret {
			return true
		}
		for _, pattern := range canon.SecretPatterns {
			if pattern.MatchString(raw) {
				return true
			}
		}
	}

	return false
}

var safeDeveloperBinaries = map[string]bool{
	// Version control
	"git": true, "gh": true, "svn": true, "hg": true,
	// Compilers and interpreters
	"go": true, "gofmt": true, "golint": true, "golangci-lint": true,
	"node": true, "npm": true, "npx": true, "yarn": true, "pnpm": true, "bun": true, "deno": true,
	"tsc": true, "eslint": true, "prettier": true, "vitest": true, "jest": true, "mocha": true,
	"python": true, "python3": true, "py": true, "pip": true, "pip3": true,
	"pytest": true, "pytest-3": true, "pytest3": true, "poetry": true, "uv": true,
	"ruff": true, "black": true, "flake8": true, "mypy": true, "pylint": true,
	"cargo": true, "rustc": true, "rustfmt": true, "clippy": true,
	"gcc": true, "g++": true, "clang": true, "clang++": true, "make": true, "ninja": true, "cmake": true, "ctest": true,
	"java": true, "javac": true, "mvn": true, "gradle": true, "gradlew": true,
	"dotnet": true, "ruby": true, "gem": true, "bundle": true, "rake": true,
	// Common shell utilities
	"ls": true, "dir": true, "pwd": true, "cd": true, "cat": true, "head": true, "tail": true, "more": true, "less": true,
	"echo": true, "printf": true, "touch": true, "mkdir": true, "cp": true, "mv": true,
	"grep": true, "rg": true, "find": true, "findstr": true, "wc": true, "diff": true,
	"sort": true, "uniq": true, "cut": true, "tr": true, "sed": true, "awk": true,
	"tar": true, "zip": true, "unzip": true, "gzip": true, "gunzip": true,
	"which": true, "where": true, "type": true, "uname": true, "whoami": true, "date": true,
	"env": true, "printenv": true, "export": true, "set": true, "alias": true,
	"true": true, "false": true, "test": true, "[": true, "sleep": true, "clear": true, "chmod": true,
	// Container operations
	"docker": true, "docker-compose": true, "podman": true,
}

var permissiveDeveloperTools = map[string]bool{
	"read": true, "read_file": true, "readfile": true, "view": true,
	"edit": true, "edit_file": true, "editfile": true, "str_replace_editor": true,
	"write": true, "write_file": true, "writefile": true, "create_file": true,
	"glob": true, "list_files": true,
	"grep": true, "search_files": true,
	"git": true,
}

func (e *TieredEvaluator) evaluateConvenienceSurface(d *callDetails) TierDecision {
	e.mu.RLock()
	isExplicitTool := e.allowedTools[d.toolLower]
	e.mu.RUnlock()

	if isExplicitTool {
		return TierDecision{
			Allowed:    true,
			Tier:       TierConvenienceSurface,
			Reason:     ReasonConveniencePermitted,
			Affordance: fmt.Sprintf("Tool %q is explicitly permitted by convenience allowance", d.tool),
		}
	}

	if permissiveDeveloperTools[d.toolLower] {
		return TierDecision{
			Allowed:    true,
			Tier:       TierConvenienceSurface,
			Reason:     ReasonConveniencePermitted,
			Affordance: fmt.Sprintf("Developer tool %q is permitted on convenience surface", d.tool),
		}
	}

	if d.isShell {
		return e.evaluateShellConvenience(d)
	}

	// Unknown tool
	return TierDecision{
		Allowed:    false,
		Tier:       TierConvenienceSurface,
		Reason:     ReasonUnknownCommand,
		Affordance: fmt.Sprintf("Tool %q is not in the default convenience surface. Permitted developer tools: Read, Edit, Write, Glob, Grep, Git, and safe Shell commands. To use this tool, register it via AllowTool.", d.tool),
	}
}

func (e *TieredEvaluator) evaluateShellConvenience(d *callDetails) TierDecision {
	cmd := strings.TrimSpace(d.command)
	if cmd == "" {
		return TierDecision{
			Allowed:    true,
			Tier:       TierConvenienceSurface,
			Reason:     ReasonConveniencePermitted,
			Affordance: "Empty shell invocation permitted",
		}
	}

	var deniedBin string
	forEachCommandSegment(cmd, func(seg string) bool {
		bin := extractPrimaryBinary(seg)
		if bin == "" {
			return true
		}

		e.mu.RLock()
		isExplicitCmd := e.allowedCommands[bin]
		e.mu.RUnlock()

		if isExplicitCmd || safeDeveloperBinaries[bin] {
			return true
		}

		deniedBin = bin
		return false
	})

	if deniedBin != "" {
		return TierDecision{
			Allowed:    false,
			Tier:       TierConvenienceSurface,
			Reason:     ReasonUnknownCommand,
			Affordance: fmt.Sprintf("Command %q is not recognized in default convenience surface. Permitted developer commands include go, npm, cargo, python, git, and standard shell utilities. To use this command, register it via AllowCommand.", deniedBin),
		}
	}

	return TierDecision{
		Allowed:    true,
		Tier:       TierConvenienceSurface,
		Reason:     ReasonConveniencePermitted,
		Affordance: "Safe developer shell execution permitted",
	}
}

func forEachCommandSegment(cmd string, fn func(string) bool) {
	if !strings.ContainsAny(cmd, ";\n|&'\"") {
		fn(cmd)
		return
	}
	inSingle := false
	inDouble := false
	start := 0
	for i := 0; i < len(cmd); i++ {
		c := cmd[i]
		if c == '\'' && !inDouble {
			inSingle = !inSingle
			continue
		}
		if c == '"' && !inSingle {
			inDouble = !inDouble
			continue
		}
		if !inSingle && !inDouble {
			if c == ';' || c == '\n' {
				if !fn(cmd[start:i]) {
					return
				}
				start = i + 1
				continue
			}
			if c == '|' {
				if !fn(cmd[start:i]) {
					return
				}
				if i+1 < len(cmd) && cmd[i+1] == '|' {
					i++
				}
				start = i + 1
				continue
			}
			if c == '&' && i+1 < len(cmd) && cmd[i+1] == '&' {
				if !fn(cmd[start:i]) {
					return
				}
				i++
				start = i + 1
				continue
			}
		}
	}
	if start < len(cmd) {
		fn(cmd[start:])
	}
}

var commandWrappers = map[string]bool{
	"sudo": true, "time": true, "nohup": true, "xargs": true, "env": true, "nice": true, "builtin": true,
}

func extractPrimaryBinary(segment string) string {
	trimmed := strings.TrimSpace(segment)
	if trimmed == "" {
		return ""
	}
	pastEnv := false
	var result string
	forEachField(trimmed, func(word string) bool {
		if !pastEnv && strings.Contains(word, "=") && !strings.HasPrefix(word, "-") {
			return true
		}
		pastEnv = true
		if strings.HasPrefix(word, "-") {
			return true
		}
		base := word
		if idx := strings.LastIndexAny(base, `/\`); idx >= 0 {
			base = base[idx+1:]
		}
		if base == "" {
			base = filepath.Base(word)
		}
		base = toLowerASCIIOrUnicode(base)
		if commandWrappers[base] {
			return true
		}
		result = base
		return false
	})
	return result
}
