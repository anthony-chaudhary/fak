package codetools

import (
	"bytes"
	"encoding/json"
	"strings"
)

// args.go — the TYPED operation, argument, and result schemas.
//
// Decoding is STRICT (DisallowUnknownFields). That is a deliberate cost: a model that
// emits `{"filePath": ...}` for a tool whose parameter is `file_path` gets a MALFORMED
// refusal instead of a call that runs with an empty path. The permissive alternative —
// ignore what you do not recognize — is how a typo silently becomes a different
// operation, and a call that quietly reads the wrong file is a wrong answer. UnknownFieldError also names
// the offending key, so the refusal is model-fixable in one turn.
//
// Every tool's arguments decode into a concrete Go struct with a Validate() that owns its
// OWN required-field rules. The rung calls Validate before admitting; the engine calls it
// again on entry. That is not redundancy for its own sake: an engine is reachable through
// abi.RegisterEngine by any kernel, including one whose chain does not carry this
// package's rung, and an engine that trusted its caller to have validated would be a hole
// exactly where the toolset is most exposed.

// Tool names. These are the names a planner emits and the rung matches on; they mirror
// the harness-conventional spellings so a model already fluent in Read/Grep/Glob needs
// no retraining to drive the kernel-mediated versions.
const (
	ToolRead  = "Read"
	ToolGrep  = "Grep"
	ToolGlob  = "Glob"
	ToolWrite = "Write"
	ToolEdit  = "Edit"
	ToolBash  = "Bash"
)

// ReadArgs names one file and an optional line window. Offset is 1-based (line 1 is the
// first line) to match how every editor and every stack trace numbers lines; Limit is a
// line count. A zero window means "the whole file, up to the byte bound".
const maxBatchReadFiles = 16

type ReadArgs struct {
	FilePath    string   `json:"file_path,omitempty"`
	FilePaths   []string `json:"file_paths,omitempty"`
	Offset      int      `json:"offset,omitempty"`
	Limit       int      `json:"limit,omitempty"`
	Outline     bool     `json:"outline,omitempty"`
	Section     string   `json:"section,omitempty"`
	LineNumbers bool     `json:"line_numbers,omitempty"`
}

func (a ReadArgs) Validate() *Refusal {
	hasSingle := strings.TrimSpace(a.FilePath) != ""
	hasBatch := len(a.FilePaths) > 0
	if !hasSingle && !hasBatch {
		return refuse(CodeMalformed, "Read: missing required field: file_path")
	}
	if hasSingle && hasBatch {
		return refuse(CodeMalformed, "Read: pass either file_path or file_paths, not both")
	}
	if len(a.FilePaths) > maxBatchReadFiles {
		return refuse(CodeTooLarge, "Read: file_paths exceeds batch limit")
	}
	for _, p := range a.FilePaths {
		if strings.TrimSpace(p) == "" {
			return refuse(CodeMalformed, "Read: file_paths entries must not be empty")
		}
	}
	if a.Offset < 0 || a.Limit < 0 {
		return refuse(CodeMalformed, "Read: offset and limit must be >= 0")
	}
	if a.Outline && a.Section != "" {
		return refuse(CodeMalformed, "Read: pass either outline or section, not both")
	}
	if a.Outline && hasBatch {
		return refuse(CodeMalformed, "Read: outline is not supported with file_paths")
	}
	if a.Section != "" && hasBatch {
		return refuse(CodeMalformed, "Read: section is not supported with file_paths")
	}
	return nil
}

// WriteArgs replaces one file with Content. Mode makes creation semantics explicit:
// "create" refuses an existing file, "overwrite" refuses a missing file, and "upsert"
// permits either. No omitted/default mode can silently change a caller's intent.
type WriteArgs struct {
	FilePath        string `json:"file_path"`
	Content         string `json:"content"`
	Mode            string `json:"mode"`
	ExpectedVersion string `json:"expected_version,omitempty"`
}

func (a WriteArgs) Validate() *Refusal {
	if strings.TrimSpace(a.FilePath) == "" {
		return refuse(CodeMalformed, "Write: missing required field: file_path")
	}
	switch a.Mode {
	case "create":
		if a.ExpectedVersion != "" {
			return refuse(CodeMalformed, "Write create must not present expected_version")
		}
		return nil
	case "overwrite":
		if a.ExpectedVersion == "" {
			return refuse(CodeMalformed, "Write overwrite: missing required field: expected_version; Read the file first and pass the version it returns as expected_version")
		}
		return nil
	case "upsert":
		return nil
	default:
		return refuse(CodeMalformed, "Write: mode must be create, overwrite, or upsert")
	}
}

// EditArgs performs an exact textual replacement. The default requires exactly one
// match; ReplaceAll requires at least one and replaces every match.
type EditArgs struct {
	FilePath        string `json:"file_path"`
	OldString       string `json:"old_string,omitempty"`
	NewString       string `json:"new_string,omitempty"`
	ReplaceAll      bool   `json:"replace_all,omitempty"`
	ExpectedVersion string `json:"expected_version"`
	Section         string `json:"section,omitempty"`
	SectionOp       string `json:"section_op,omitempty"`
	StartLine       int    `json:"start_line,omitempty"`
	EndLine         int    `json:"end_line,omitempty"`
}

func (a EditArgs) Validate() *Refusal {
	if strings.TrimSpace(a.FilePath) == "" {
		return refuse(CodeMalformed, "Edit: missing required field: file_path")
	}
	switch {
	case a.OldString != "":
		if a.Section != "" || a.SectionOp != "" || a.StartLine != 0 || a.EndLine != 0 {
			return refuse(CodeMalformed, "Edit: old_string cannot be combined with section, section_op, start_line, or end_line")
		}
	case a.Section != "":
		if a.StartLine != 0 || a.EndLine != 0 {
			return refuse(CodeMalformed, "Edit: section cannot be combined with start_line or end_line")
		}
		switch a.SectionOp {
		case "", "replace", "replace_body", "append", "prepend", "insert_after", "delete":
		default:
			return refuse(CodeMalformed, "Edit: invalid section_op")
		}
	case a.StartLine > 0:
		if a.Section != "" || a.SectionOp != "" {
			return refuse(CodeMalformed, "Edit: start_line cannot be combined with section or section_op")
		}
		if a.EndLine < a.StartLine {
			return refuse(CodeMalformed, "Edit: end_line must be >= start_line")
		}
	default:
		return refuse(CodeMalformed, "Edit: must specify old_string, section, or start_line > 0")
	}
	if a.ExpectedVersion == "" {
		return refuse(CodeMalformed, "Edit: missing required field: expected_version; Read the file first and pass the version it returns as expected_version")
	}
	return nil
}

// BashArgs runs one command through the platform shell inside a confined workspace cwd.
// TimeoutMS is optional but always capped by the toolset's configured maximum.
type BashArgs struct {
	Command   string `json:"command"`
	Cwd       string `json:"cwd,omitempty"`
	TimeoutMS int    `json:"timeout_ms,omitempty"`
}

func (a BashArgs) Validate() *Refusal {
	if strings.TrimSpace(a.Command) == "" {
		return refuse(CodeMalformed, "Bash: missing required field: command")
	}
	if a.TimeoutMS < 0 {
		return refuse(CodeMalformed, "Bash: timeout_ms must be >= 0")
	}
	return nil
}

// GrepArgs is a regexp content search over a confined subtree. Path defaults to the
// workspace root; Glob filters candidate files by base name before any file is opened.
type GrepArgs struct {
	Pattern    string `json:"pattern"`
	Path       string `json:"path,omitempty"`
	Glob       string `json:"glob,omitempty"`
	MaxMatches int    `json:"max_matches,omitempty"`
}

// Validate enforces GrepArgs' own rules. The pattern itself is compiled by the engine —
// a malformed regexp is a MALFORMED refusal there, not here, because compiling twice to
// validate is wasted work on the hot path.
func (a GrepArgs) Validate() *Refusal {
	if a.Pattern == "" {
		return refuse(CodeMalformed, "Grep: missing required field: pattern")
	}
	if a.MaxMatches < 0 {
		return refuse(CodeMalformed, "Grep: max_matches must be >= 0")
	}
	return nil
}

// GlobArgs is a path-shape search. Pattern is matched against each candidate's
// slash-separated path RELATIVE to the search root, so a pattern is portable across
// checkouts and cannot be written to address a host-absolute location.
type GlobArgs struct {
	Pattern string `json:"pattern"`
	Path    string `json:"path,omitempty"`
}

// Validate enforces GlobArgs' own rules.
func (a GlobArgs) Validate() *Refusal {
	if strings.TrimSpace(a.Pattern) == "" {
		return refuse(CodeMalformed, "Glob: missing required field: pattern")
	}
	return nil
}

// decodeArgs strictly decodes a call's raw argument bytes into v. Empty args decode as
// the zero value so a required-field Validate — not a decode fault — produces the
// refusal, which keeps the message actionable ("missing file_path", not "unexpected end
// of JSON input").
func decodeArgs(body []byte, v any) *Refusal {
	if len(bytes.TrimSpace(body)) == 0 {
		return nil
	}
	dec := json.NewDecoder(bytes.NewReader(body))
	dec.DisallowUnknownFields()
	if err := dec.Decode(v); err != nil {
		return refuse(CodeMalformed, "cannot decode arguments: "+err.Error())
	}
	return nil
}

// ReadObservationKey returns the same canonical mutation identity used by the
// guarded filesystem engine. Callers may use it to scope an observation without
// reproducing platform-specific path, case, or symlink normalization.
func (t *Toolset) ReadObservationKey(path string) (string, bool) {
	target, refusal := t.resolveMutation(path)
	if refusal != nil {
		return "", false
	}
	return target.Key, true
}

// MutationObservationKey strictly decodes a Write or Edit and resolves its target
// through the engine's canonical mutation path. Unknown fields and malformed paths
// return false, leaving the original call for the normal closed validation path.
func (t *Toolset) MutationObservationKey(tool string, body []byte) (string, bool) {
	var path string
	switch tool {
	case ToolWrite:
		var args WriteArgs
		if decodeArgs(body, &args) != nil {
			return "", false
		}
		path = args.FilePath
	case ToolEdit:
		var args EditArgs
		if decodeArgs(body, &args) != nil {
			return "", false
		}
		path = args.FilePath
	default:
		return "", false
	}
	if strings.TrimSpace(path) == "" {
		return "", false
	}
	return t.ReadObservationKey(path)
}

// BindObservedVersion fills only fields omitted by a model after a successful Read.
// Explicit mode and version semantics stay authoritative, and strict decode ensures
// unknown fields are never erased by the rewrite.
func BindObservedVersion(tool string, body []byte, version string) ([]byte, bool) {
	if version == "" {
		return body, false
	}
	switch tool {
	case ToolWrite:
		var args WriteArgs
		if decodeArgs(body, &args) != nil || jsonFieldPresent(body, "expected_version") {
			return body, false
		}
		switch args.Mode {
		case "":
			if jsonFieldPresent(body, "mode") {
				return body, false
			}
			args.Mode = "overwrite"
		case "overwrite", "upsert":
		case "create":
			return body, false
		default:
			return body, false
		}
		args.ExpectedVersion = version
		bound, err := json.Marshal(args)
		return bound, err == nil
	case ToolEdit:
		var args EditArgs
		if decodeArgs(body, &args) != nil || jsonFieldPresent(body, "expected_version") {
			return body, false
		}
		args.ExpectedVersion = version
		bound, err := json.Marshal(args)
		return bound, err == nil
	default:
		return body, false
	}
}

func jsonFieldPresent(body []byte, field string) bool {
	var fields map[string]json.RawMessage
	if json.Unmarshal(body, &fields) != nil {
		return false
	}
	_, ok := fields[field]
	return ok
}

// ToolDef is one entry in the catalog a caller advertises to a planner: the tool's name,
// what it does, its JSON-Schema parameters, and whether it is read-only. ReadOnly is part
// of the DEFINITION rather than a caller's annotation because it is the same bit CallMeta
// stamps onto the vDSO scope — one source of truth, so a catalog and a cache key cannot
// disagree about whether a tool mutates.
type ToolDef struct {
	Name        string          `json:"name"`
	Description string          `json:"description"`
	Parameters  json.RawMessage `json:"parameters"`
	ReadOnly    bool            `json:"read_only"`
}

// Catalog returns the implemented coding-tool definitions in a stable order. It is a pure function of
// the package: a caller binds it into its own planner-facing catalog shape (the owned
// loop's ToolDef, an MCP tools/list, an Anthropic tools[]) without this leaf having to
// know which wire it is being advertised on.
func Catalog() []ToolDef {
	return []ToolDef{
		{
			Name:        ToolRead,
			Description: "Read one or more files from the workspace (pass file_path for one file or file_paths to batch multiple files). Returns content and an opaque version for guarded mutation, optionally windowed by line offset and limit. In the same agent run, omit expected_version from a later Write or Edit so the exact observed version is bound automatically.",
			Parameters: json.RawMessage(`{"type":"object","properties":{` +
				`"file_path":{"type":"string","description":"workspace-relative or absolute path inside the workspace"},` +
				`"file_paths":{"type":"array","items":{"type":"string"},"description":"multiple workspace-relative or absolute paths to read in one call"},` +
				`"offset":{"type":"integer","description":"1-based first line to return"},` +
				`"limit":{"type":"integer","description":"maximum number of lines to return"},` +
				`"outline":{"type":"boolean","description":"return markdown heading outline"},` +
				`"section":{"type":"string","description":"markdown section query"},` +
				`"line_numbers":{"type":"boolean","description":"prefix lines with 1-based L<n>: numbers"}},` +
				`"additionalProperties":false}`),
			ReadOnly: true,
		},
		{
			Name:        ToolGrep,
			Description: "Search workspace file contents with a regular expression. Never invokes a shell.",
			Parameters: json.RawMessage(`{"type":"object","properties":{` +
				`"pattern":{"type":"string","description":"RE2 regular expression"},` +
				`"path":{"type":"string","description":"subtree to search; defaults to the workspace root"},` +
				`"glob":{"type":"string","description":"file base-name filter, e.g. *.go"},` +
				`"max_matches":{"type":"integer"}},` +
				`"required":["pattern"],"additionalProperties":false}`),
			ReadOnly: true,
		},
		{
			Name:        ToolWrite,
			Description: "Atomically create or replace a workspace file. After Read in the same agent run, omit mode and expected_version to overwrite with the exact observed version. Direct create calls require mode=create and no version; direct overwrite calls require mode and version.",
			Parameters:  json.RawMessage(`{"type":"object","properties":{"file_path":{"type":"string"},"content":{"type":"string"},"mode":{"type":"string","enum":["create","overwrite","upsert"]},"expected_version":{"type":"string","description":"opaque version returned by Read; omit after a successful same-run Read"}},"required":["file_path","content"],"additionalProperties":false}`),
			ReadOnly:    false,
		},
		{
			Name:        ToolEdit,
			Description: "Atomically replace exact text in a file. After Read in the same agent run, omit expected_version so the exact observed version is bound automatically; direct calls must provide it.",
			Parameters:  json.RawMessage(`{"type":"object","properties":{"file_path":{"type":"string"},"old_string":{"type":"string"},"new_string":{"type":"string"},"replace_all":{"type":"boolean"},"expected_version":{"type":"string","description":"opaque version returned by Read; omit after a successful same-run Read"},"section":{"type":"string","description":"markdown section query"},"section_op":{"type":"string","enum":["replace","replace_body","append","prepend","insert_after","delete"],"description":"section edit op"},"start_line":{"type":"integer","description":"1-based start line"},"end_line":{"type":"integer","description":"1-based end line"}},"required":["file_path"],"additionalProperties":false}`),
			ReadOnly:    false,
		},
		{
			Name:        ToolBash,
			Description: "Run a bounded command through the platform shell in a confined workspace directory. Default timeout is 120s (override via timeout_ms); the OS process tree is automatically cleaned up on exit or timeout.",
			Parameters:  json.RawMessage(`{"type":"object","properties":{"command":{"type":"string"},"cwd":{"type":"string"},"timeout_ms":{"type":"integer","minimum":0}},"required":["command"],"additionalProperties":false}`),
			ReadOnly:    false,
		},
		{
			Name:        ToolGlob,
			Description: "List workspace files whose path matches a glob pattern. Never invokes a shell.",
			Parameters: json.RawMessage(`{"type":"object","properties":{` +
				`"pattern":{"type":"string","description":"glob matched against the path relative to the search root"},` +
				`"path":{"type":"string","description":"subtree to walk; defaults to the workspace root"}},` +
				`"required":["pattern"],"additionalProperties":false}`),
			ReadOnly: true,
		},
		{
			Name:        ToolApplyPatch,
			Description: "Apply a unified diff patch to workspace files atomically with optimistic concurrency verification.",
			Parameters: json.RawMessage(`{"type":"object","properties":{` +
				`"patch":{"type":"string","description":"unified diff patch text"},` +
				`"expected_version":{"type":"string","description":"opaque version returned by Read or SHA-256 hash; required for optimistic concurrency verification"},` +
				`"fuzz_margin":{"type":"integer","description":"maximum line drift tolerance (0-5 lines, default 2) for hunk matching","minimum":0,"maximum":5}},` +
				`"required":["patch"],"additionalProperties":false}`),
			ReadOnly: false,
		},
	}
}
