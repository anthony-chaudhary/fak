package policy

import (
	"path"
	"strings"
)

type RuleEffect string

const (
	RuleAllow RuleEffect = "allow"
	RuleDeny  RuleEffect = "deny"
	RuleAsk   RuleEffect = "ask"
)

type DynamicRule struct {
	Action   string     `json:"action"`
	Resource string     `json:"resource"`
	Effect   RuleEffect `json:"effect"`
	Scope    string     `json:"scope,omitempty"`
}

type Ruleset []DynamicRule

type RulesetEvalResult struct {
	Matched bool        `json:"matched"`
	Effect  RuleEffect  `json:"effect"`
	Rule    DynamicRule `json:"rule,omitempty"`
}

func MatchWildcard(pattern, value string) bool {
	p := normalizeWildcardInput(pattern)
	v := normalizeWildcardInput(value)
	if p == "*" || p == "**" {
		return true
	}
	if p == "" {
		return v == ""
	}
	return matchSegments(strings.Split(p, "/"), strings.Split(v, "/"))
}

func normalizeWildcardInput(s string) string {
	s = strings.TrimSpace(strings.ReplaceAll(s, "\\", "/"))
	s = strings.TrimPrefix(s, "./")
	return s
}

func matchSegments(pat, val []string) bool {
	if len(pat) == 0 {
		return len(val) == 0
	}
	if pat[0] == "**" {
		if matchSegments(pat[1:], val) {
			return true
		}
		if len(val) > 0 {
			return matchSegments(pat, val[1:])
		}
		return false
	}
	if len(val) == 0 {
		return false
	}
	ok, err := path.Match(pat[0], val[0])
	if err != nil || !ok {
		return false
	}
	return matchSegments(pat[1:], val[1:])
}

func EvaluateRulesets(action, resource string, sets ...Ruleset) RulesetEvalResult {
	var res RulesetEvalResult
	for _, set := range sets {
		for _, rule := range set {
			if !MatchWildcard(rule.Action, action) {
				continue
			}
			if !MatchWildcard(rule.Resource, resource) {
				continue
			}
			res.Matched = true
			res.Effect = rule.Effect
			res.Rule = rule
		}
	}
	return res
}

type AgentRulesetConfig struct {
	AgentID string  `json:"agent_id"`
	Rules   Ruleset `json:"rules,omitempty"`
}

func EvaluateForAgent(action, resource string, base Ruleset, saved Ruleset, agentCfg *AgentRulesetConfig, session Ruleset) RulesetEvalResult {
	sets := []Ruleset{base, saved}
	if agentCfg != nil && len(agentCfg.Rules) > 0 {
		sets = append(sets, agentCfg.Rules)
	}
	if len(session) > 0 {
		sets = append(sets, session)
	}
	return EvaluateRulesets(action, resource, sets...)
}
