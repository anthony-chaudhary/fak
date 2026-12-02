package claudeprofile

import "strings"

// rule is a parsed permission rule: Tool or Tool(spec).
type rule struct {
	tool, spec string
}

func parseRule(s string) rule {
	s = strings.TrimSpace(s)
	if i := strings.IndexByte(s, '('); i > 0 && strings.HasSuffix(s, ")") {
		return rule{tool: s[:i], spec: s[i+1 : len(s)-1]}
	}
	return rule{tool: s}
}

// coversTool reports whether r applies to every use of tool: a bare tool name,
// a "(*)" spec, or an mcp__server rule that names the tool's server.
func (r rule) coversTool(tool string) bool {
	if r.spec != "" && r.spec != "*" {
		return false
	}
	if r.tool == tool {
		return true
	}
	if strings.HasPrefix(r.tool, "mcp__") {
		prefix := strings.TrimSuffix(strings.TrimSuffix(r.tool, "*"), "__")
		return strings.HasPrefix(tool, prefix+"__")
	}
	return false
}

// coversRule reports whether deny rule r takes away everything allow rule a
// grants. It is used only to tell the operator an allow was narrowed.
func (r rule) coversRule(a rule) bool {
	if a.spec == "" {
		return r.coversTool(a.tool)
	}
	if r.tool != a.tool {
		return r.coversTool(a.tool)
	}
	return r.spec == "" || r.spec == "*" || r.spec == a.spec
}
