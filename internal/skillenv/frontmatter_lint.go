package skillenv

import (
	"encoding/json"
	"flag"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"sort"
	"strings"
)

const FrontmatterLintSchema = "fak/skill-frontmatter-lint@1"

var opencodeHonored = []string{"name", "description", "license", "compatibility", "metadata"}
var claudeOnlyFields = []string{"allowed-tools", "user-invocable", "disable-model-invocation", "argument-hint", "output_root"}
var mutatingTools = map[string]bool{"Write": true, "Edit": true, "NotebookEdit": true}
var ackValues = map[string]bool{"claude-only": true, "agent-permission": true}

type FrontmatterRecord struct {
	Path             string   `json:"path"`
	Name             string   `json:"name,omitempty"`
	ClaudeOnlyFields []string `json:"claude_only_fields"`
	LoadBearing      bool     `json:"load_bearing"`
	Reasons          []string `json:"reasons"`
	Acknowledged     *string  `json:"acknowledged"`
	Flagged          bool     `json:"flagged"`
	Error            string   `json:"error,omitempty"`
}

type FrontmatterTaxonomy struct {
	OpencodeHonored []string `json:"opencode_honored"`
	ClaudeOnly      []string `json:"claude_only"`
	AckValues       []string `json:"ack_values"`
}

type FrontmatterReport struct {
	Schema        string              `json:"schema"`
	OK            bool                `json:"ok"`
	Verdict       string              `json:"verdict"`
	Workspace     string              `json:"workspace"`
	Taxonomy      FrontmatterTaxonomy `json:"taxonomy"`
	NSkills       int                 `json:"n_skills"`
	NLoadBearing  int                 `json:"n_load_bearing"`
	NAcknowledged int                 `json:"n_acknowledged"`
	NFlagged      int                 `json:"n_flagged"`
	Flagged       []FrontmatterRecord `json:"flagged"`
	Skills        []FrontmatterRecord `json:"skills"`
	NextAction    string              `json:"next_action"`
	GateExit      *int                `json:"gate_exit,omitempty"`
	GateMessage   string              `json:"gate_message,omitempty"`
}

func unquoteFrontmatterVal(val string) string {
	val = strings.TrimSpace(val)
	if len(val) > 0 && (val[0] == '"' || val[0] == '\'') {
		q := val[0]
		if idx := strings.IndexByte(val[1:], q); idx >= 0 {
			return val[1 : 1+idx]
		}
		return val[1:]
	}
	if cut := strings.Index(val, " #"); cut >= 0 {
		val = strings.TrimRight(val[:cut], " \t")
	}
	if strings.HasPrefix(val, "#") {
		return ""
	}
	return val
}

func ParseFrontmatter(text string) (map[string]string, map[string]map[string]string) {
	lines := strings.Split(text, "\n")
	if len(lines) == 0 || strings.TrimSpace(lines[0]) != "---" {
		return map[string]string{}, map[string]map[string]string{}
	}
	scalars := map[string]string{}
	nested := map[string]map[string]string{}
	parent := ""
	for _, raw := range lines[1:] {
		line := strings.TrimRight(raw, "\r")
		trimmed := strings.TrimSpace(line)
		if trimmed == "---" {
			break
		}
		if trimmed == "" || strings.HasPrefix(trimmed, "#") {
			continue
		}
		indent := len(line) - len(strings.TrimLeft(line, " \t"))
		if indent == 0 {
			k, v, ok := strings.Cut(line, ":")
			if !ok {
				continue
			}
			key := strings.TrimSpace(k)
			val := strings.TrimSpace(v)
			if val == "" {
				nested[key] = map[string]string{}
				parent = key
			} else {
				scalars[key] = unquoteFrontmatterVal(val)
				parent = ""
			}
		} else if parent != "" {
			if m, ok := nested[parent]; ok {
				k, v, sep := strings.Cut(trimmed, ":")
				if sep {
					m[strings.TrimSpace(k)] = unquoteFrontmatterVal(v)
				}
			}
		}
	}
	return scalars, nested
}

func parseAllowedTools(raw string) []string {
	trimmed := strings.Trim(strings.TrimSpace(raw), "[]")
	var out []string
	for _, part := range strings.Split(trimmed, ",") {
		if t := strings.TrimSpace(part); t != "" {
			out = append(out, t)
		}
	}
	return out
}

func ClassifyFrontmatter(scalars map[string]string, nested map[string]map[string]string) FrontmatterRecord {
	present := []string{}
	for _, f := range claudeOnlyFields {
		if _, ok := scalars[f]; ok {
			present = append(present, f)
		} else if _, ok := nested[f]; ok {
			present = append(present, f)
		}
	}
	reasons := []string{}
	if raw, ok := scalars["allowed-tools"]; ok {
		tools := parseAllowedTools(raw)
		if len(tools) > 0 {
			hasMutating := false
			for _, t := range tools {
				if mutatingTools[t] {
					hasMutating = true
					break
				}
			}
			if !hasMutating {
				reasons = append(reasons, "read_only_boundary")
			}
		}
	}
	if strings.EqualFold(strings.TrimSpace(scalars["disable-model-invocation"]), "true") {
		reasons = append(reasons, "model_invocation_gated")
	}
	if strings.EqualFold(strings.TrimSpace(scalars["user-invocable"]), "false") {
		reasons = append(reasons, "not_user_invocable")
	}

	var ack *string
	if md, ok := nested["metadata"]; ok {
		if val := strings.TrimSpace(md["opencode"]); ackValues[val] {
			v := val
			ack = &v
		}
	}
	loadBearing := len(reasons) > 0
	flagged := loadBearing && ack == nil
	return FrontmatterRecord{
		Name:             scalars["name"],
		ClaudeOnlyFields: present,
		LoadBearing:      loadBearing,
		Reasons:          reasons,
		Acknowledged:     ack,
		Flagged:          flagged,
	}
}

func LintSkillFile(path, root string) FrontmatterRecord {
	data, err := os.ReadFile(path)
	if err != nil {
		return FrontmatterRecord{
			Path:             path,
			Error:            err.Error(),
			Reasons:          []string{},
			ClaudeOnlyFields: []string{},
		}
	}
	scalars, nested := ParseFrontmatter(string(data))
	rec := ClassifyFrontmatter(scalars, nested)
	rel, err := filepath.Rel(root, path)
	if err != nil {
		rel = path
	}
	rec.Path = filepath.ToSlash(rel)
	return rec
}

func FindSkillFiles(root string) []string {
	matches, err := filepath.Glob(filepath.Join(root, ".claude", "skills", "*", "SKILL.md"))
	if err != nil {
		return nil
	}
	sort.Strings(matches)
	return matches
}

func FoldFrontmatterRecords(records []FrontmatterRecord, root string) FrontmatterReport {
	flagged := []FrontmatterRecord{}
	nLoadBearing := 0
	nAcked := 0
	for _, r := range records {
		if r.Flagged {
			flagged = append(flagged, r)
		}
		if r.LoadBearing {
			nLoadBearing++
			if r.Acknowledged != nil {
				nAcked++
			}
		}
	}
	ok := len(flagged) == 0
	verdict := "OK"
	nextAction := "none — no skill's Claude-only frontmatter is load-bearing-and-unacknowledged"
	if !ok {
		verdict = "LOAD_BEARING_UNACKNOWLEDGED"
		nextAction = "for each flagged skill: re-express the boundary in opencode's per-agent `permission` object (e.g. `permission.skill: {<name>: deny}` for an invocation gate, `permission.edit: deny` for a read-only agent) and mark `metadata.opencode: agent-permission`; if it cannot be ported per-skill, mark `metadata.opencode: claude-only` (documented Claude-only -- opencode auto-loads .claude/skills/** and cannot exclude a skill)"
	}
	return FrontmatterReport{
		Schema:    FrontmatterLintSchema,
		OK:        ok,
		Verdict:   verdict,
		Workspace: root,
		Taxonomy: FrontmatterTaxonomy{
			OpencodeHonored: opencodeHonored,
			ClaudeOnly:      claudeOnlyFields,
			AckValues:       []string{"claude-only", "agent-permission"},
		},
		NSkills:       len(records),
		NLoadBearing:  nLoadBearing,
		NAcknowledged: nAcked,
		NFlagged:      len(flagged),
		Flagged:       flagged,
		Skills:        records,
		NextAction:    nextAction,
	}
}

func RenderFrontmatterReport(rep FrontmatterReport) string {
	lines := []string{
		fmt.Sprintf("skill-frontmatter-lint: %s  (%d skills, %d load-bearing, %d acknowledged, %d flagged)",
			rep.Verdict, rep.NSkills, rep.NLoadBearing, rep.NAcknowledged, rep.NFlagged),
		"",
		"opencode honors : " + strings.Join(rep.Taxonomy.OpencodeHonored, ", "),
		"claude-only     : " + strings.Join(rep.Taxonomy.ClaudeOnly, ", "),
		"",
	}
	if len(rep.Flagged) > 0 {
		lines = append(lines, "FLAGGED — load-bearing Claude-only frontmatter, not acknowledged:")
		for _, r := range rep.Flagged {
			lines = append(lines, fmt.Sprintf("  ✗ %s  [%s]", r.Path, strings.Join(r.Reasons, ", ")))
		}
		lines = append(lines, "")
	}
	var acked []FrontmatterRecord
	for _, r := range rep.Skills {
		if r.LoadBearing && r.Acknowledged != nil {
			acked = append(acked, r)
		}
	}
	if len(acked) > 0 {
		lines = append(lines, "acknowledged (mitigated):")
		for _, r := range acked {
			lines = append(lines, fmt.Sprintf("  ✓ %s  [%s] -> metadata.opencode: %s", r.Path, strings.Join(r.Reasons, ", "), *r.Acknowledged))
		}
		lines = append(lines, "")
	}
	lines = append(lines, rep.NextAction)
	return strings.Join(lines, "\n")
}

func CheckFrontmatterGate(rep FrontmatterReport) (int, string) {
	if rep.OK {
		return 0, fmt.Sprintf("OK: no load-bearing Claude-only frontmatter is unacknowledged (%d load-bearing, all acknowledged)", rep.NLoadBearing)
	}
	names := make([]string, 0, len(rep.Flagged))
	for _, r := range rep.Flagged {
		n := r.Path
		if n == "" {
			n = r.Name
		}
		if n == "" {
			n = "?"
		}
		names = append(names, n)
	}
	return 1, fmt.Sprintf("FAIL: %d skill(s) carry load-bearing Claude-only frontmatter that opencode silently drops, unacknowledged: %s",
		rep.NFlagged, strings.Join(names, ", "))
}

func RunFrontmatterLint(stdout, stderr io.Writer, argv []string, defaultRoot string) int {
	fs := flag.NewFlagSet("fak skill lint", flag.ContinueOnError)
	fs.SetOutput(stderr)
	workspace := fs.String("workspace", "", "workspace root (default: repo root)")
	asJSON := fs.Bool("json", false, "emit machine-readable JSON")
	check := fs.Bool("check", false, "gate: exit 1 if any skill is load-bearing-and-unacknowledged")
	if err := fs.Parse(argv); err != nil {
		return 2
	}
	root := strings.TrimSpace(*workspace)
	if root == "" {
		root = defaultRoot
	}
	absRoot, err := filepath.Abs(root)
	if err != nil {
		absRoot = root
	}
	files := FindSkillFiles(absRoot)
	records := make([]FrontmatterRecord, 0, len(files))
	for _, f := range files {
		records = append(records, LintSkillFile(f, absRoot))
	}
	rep := FoldFrontmatterRecords(records, absRoot)
	if *check {
		code, msg := CheckFrontmatterGate(rep)
		if *asJSON {
			rep.GateExit = &code
			rep.GateMessage = msg
			enc := json.NewEncoder(stdout)
			enc.SetIndent("", "  ")
			_ = enc.Encode(rep)
		} else {
			fmt.Fprintln(stdout, msg)
		}
		return code
	}
	if *asJSON {
		enc := json.NewEncoder(stdout)
		enc.SetIndent("", "  ")
		_ = enc.Encode(rep)
	} else {
		fmt.Fprintln(stdout, RenderFrontmatterReport(rep))
	}
	if rep.OK {
		return 0
	}
	return 1
}
