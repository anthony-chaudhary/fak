package agent

// tool_slim.go — OpenAI-wire (local upstream) cold-tool schema slimming. Off by default.
//
// The Anthropic passthrough defers cold tools with defer_loading (messages_tooldefer.go),
// but a local OpenAI-wire upstream such as Inkling receives every tool schema in full,
// because the passthrough gate never fires there. SlimToolSchemasForOpenAI is the
// local-wire lever: it keeps hot tools byte-identical and replaces each cold custom
// tool with a one-line stub (name kept, description cut to its first line, parameters
// reduced to property names, types and the required list). The stub keeps the name and
// the argument skeleton, so a direct call by name stays valid without the full schema.
//
// Determinism: the transform is a pure function of the tool list and the hot set. It
// iterates the slice in order and never ranges over a map, so identical input yields
// byte-identical output on every turn, and applying it twice equals applying it once.
// That keeps the rendered tools[] block stable for the prefix cache.
//
// Gate: FAK_SLIM_TOOL_SCHEMAS=1 turns it on; FAK_ABLATE_SLIM_TOOLS=1 forces it off. Any
// other value, including unset, leaves the adapter output identical to before.

import (
	"encoding/json"
	"os"
	"strings"
	"unicode/utf8"
)

const (
	// slimToolEnvFlag arms the lever; slimToolAblateEnvFlag disarms it for A/B arms.
	slimToolEnvFlag       = "FAK_SLIM_TOOL_SCHEMAS"
	slimToolAblateEnvFlag = "FAK_ABLATE_SLIM_TOOLS"
	// slimStubDescriptionMaxRunes bounds the one-line description kept on a cold stub.
	slimStubDescriptionMaxRunes = 120
)

// slimStubParametersFallback is the parameter schema used when a cold tool's schema cannot
// be parsed. It is a constant byte string so the stub serializes identically on every call.
var slimStubParametersFallback = json.RawMessage(`{"type":"object"}`)

// slimParamSkeleton is the subset of a JSON-schema object kept on a cold stub: property
// names and types plus the required list. Descriptions, enums, defaults, nested bodies and
// additionalProperties are dropped.
type slimParamSkeleton struct {
	Properties map[string]struct {
		Type json.RawMessage `json:"type,omitempty"`
	} `json:"properties"`
	Required []string `json:"required,omitempty"`
}

// slimStubParameters reduces a cold tool's parameter schema to names, types and required.
// Why: a stub with no argument schema makes the model guess keys, so a direct call by name
// fails at the client. Names, types and required are the minimum that keeps a direct call
// valid. encoding/json sorts map keys, so the output is a pure function of the input bytes.
func slimStubParameters(schema json.RawMessage) json.RawMessage {
	if len(schema) == 0 {
		return slimStubParametersFallback
	}
	var sk slimParamSkeleton
	if err := json.Unmarshal(schema, &sk); err != nil {
		return slimStubParametersFallback
	}
	out := struct {
		Type       string `json:"type"`
		Properties map[string]struct {
			Type json.RawMessage `json:"type,omitempty"`
		} `json:"properties,omitempty"`
		Required []string `json:"required,omitempty"`
	}{Type: "object", Properties: sk.Properties, Required: sk.Required}
	b, err := json.Marshal(out)
	if err != nil {
		return slimStubParametersFallback
	}
	return b
}

// SlimToolSchemasEnabled reports whether the OpenAI-wire cold-tool slimming lever is armed.
func SlimToolSchemasEnabled() bool {
	return SlimToolSchemasEnabledFor(false)
}

// SlimToolSchemasEnabledFor reports whether OpenAI-wire cold-tool slimming is armed for a target endpoint.
func SlimToolSchemasEnabledFor(local bool) bool {
	if envTruthy(slimToolAblateEnvFlag) {
		return false
	}
	if v, ok := os.LookupEnv(slimToolEnvFlag); ok && strings.TrimSpace(v) != "" {
		return envTruthy(slimToolEnvFlag)
	}
	return local
}

// SlimToolSchemasForOpenAI returns a copy of tools where every cold custom function tool is
// replaced by a stub. Hot tools, non-function tools, hosted or ResponsesWire tools, and
// nameless tools pass through as the same values, so their marshalled bytes do not change.
// The input slice is not mutated.
func SlimToolSchemasForOpenAI(tools []ToolDef, hot map[string]bool) []ToolDef {
	if len(tools) == 0 {
		return tools
	}
	out := make([]ToolDef, len(tools))
	for i, td := range tools {
		out[i] = slimToolDef(td, hot)
	}
	return out
}

func slimToolDef(td ToolDef, hot map[string]bool) ToolDef {
	if len(td.ResponsesWire) > 0 || (td.Type != "" && td.Type != "function") || td.Function.Name == "" {
		return td
	}
	if hot[td.Function.Name] {
		return td
	}
	return ToolDef{
		Type: td.Type,
		Function: ToolDefFunction{
			Name:        td.Function.Name,
			Description: slimStubDescription(td.Function.Description),
			Parameters:  slimStubParameters(td.Function.Parameters),
			// Strict is the grammar-constrained-decoding mark. Dropping it would change how a
			// local engine decodes a cold call, so the stub carries it through unchanged.
			Strict: td.Function.Strict,
		},
	}
}

// slimStubDescription keeps the first line of a description, truncated to the rune budget.
// It is idempotent: an output already within budget and single-line is returned unchanged.
func slimStubDescription(desc string) string {
	line := desc
	if i := strings.IndexByte(line, '\n'); i >= 0 {
		line = line[:i]
	}
	line = strings.TrimSpace(line)
	if utf8.RuneCountInString(line) <= slimStubDescriptionMaxRunes {
		return line
	}
	return truncateRunes(line, slimStubDescriptionMaxRunes-1)
}
