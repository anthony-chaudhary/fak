package gateway

import (
	"regexp"
	"strings"
)

const subagentFoldBy = "subagent-fold-witness"

var subagentSpawnShapes = []string{"task", "agent", "subagent", "dispatch", "spawn"}

// subagentSpawnTool reports whether a tool name looks like a subagent-spawn tool.
func subagentSpawnTool(tool string) bool {
	return containsAnySubstring(strings.ToLower(tool), subagentSpawnShapes)
}

func (s *Server) subagentSpawnOperation(tool string) bool {
	return subagentSpawnName(canonicalToolName(tool, s.PolicyRuntime()))
}

func subagentSpawnName(tool string) bool {
	tool = strings.ToLower(tool)
	if strings.HasPrefix(tool, "mcp__") {
		rest := strings.TrimPrefix(tool, "mcp__")
		if i := strings.Index(rest, "__"); i > 0 && i+2 < len(rest) {
			tool = rest[i+2:]
		}
	}
	if i := strings.LastIndexAny(tool, ".:"); i >= 0 {
		tool = tool[i+1:]
	}
	switch tool {
	case "task", "agent", "workflow", "subagent", "dispatch", "spawn",
		"task_spawn", "spawn_task", "spawn_agent", "spawn_subagent",
		"agent_spawn", "subagent_spawn", "create_agent", "create_subagent":
		return true
	default:
		return false
	}
}

type doneClaim struct{ phrase, kind string }

var subagentDoneClaims = []doneClaim{
	{" shipped ", "ship"},
	{" committed ", "ship"},
	{" merged ", "ship"},
	{" landed ", "ship"},
	{" pushed ", "ship"},
	{" created ", "create"},
	{" wrote ", "create"},
	{" added ", "create"},
	{" generated ", "create"},
	{" fixed ", "fix"},
	{" resolved ", "fix"},
	{" patched ", "fix"},
	{" implemented ", "fix"},
	{" done ", "done"},
	{" completed ", "done"},
}

func claimedDoneKind(content string) string {
	body := " " + strings.ToLower(strings.Join(strings.Fields(content), " ")) + " "
	if strings.TrimSpace(body) == "" {
		return ""
	}
	for _, dc := range subagentDoneClaims {
		if strings.Contains(body, dc.phrase) {
			return dc.kind
		}
	}
	return ""
}

var commitMarkerPat = regexp.MustCompile(`\[[^\]]*?\b[0-9a-f]{7,40}\]`)

var fullHashPat = regexp.MustCompile(`\b([0-9a-f]{40}|[0-9a-f]{64})\b`)

func resultCarriesArtifactWitness(content string) bool {
	if content == "" {
		return false
	}
	if commitMarkerPat.MatchString(content) {
		return true
	}
	lc := strings.ToLower(content)
	if strings.Contains(lc, "sha256:") || strings.Contains(lc, "sha1:") {
		return true
	}
	return fullHashPat.MatchString(lc)
}

func isCleanResultAdmission(kind string) bool {
	return kind == "ALLOW" || kind == "DEFER"
}

func subagentDoneVerdict(tool, content string, base WireVerdict) (WireVerdict, bool) {
	if !isCleanResultAdmission(base.Kind) {
		return base, false
	}
	if !subagentSpawnTool(tool) {
		return base, false
	}
	kind := claimedDoneKind(content)
	if kind == "" {
		return base, false
	}
	if resultCarriesArtifactWitness(content) {
		return base, false
	}
	return WireVerdict{
		Kind:        "RESIDUAL",
		Reason:      ReasonLoopBodyUnwitnessed,
		By:          subagentFoldBy,
		Disposition: "RETRYABLE",
		Detail:      map[string]string{"claim": kind},
	}, true
}

const scriptedFoldMetaKey = "subagent_fold"

func witnessScriptedFold(tool string, env *ResultEnvelope, base WireVerdict) WireVerdict {
	if env == nil {
		return base
	}
	demoted, tainted := subagentDoneVerdict(tool, env.Content, base)
	if !tainted {
		return base
	}
	meta := make(map[string]string, len(env.Meta)+1)
	for k, v := range env.Meta {
		meta[k] = v
	}
	meta[scriptedFoldMetaKey] = demoted.Reason
	env.Meta = meta
	return demoted
}
