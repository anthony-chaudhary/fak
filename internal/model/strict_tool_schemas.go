package model

import (
	"fmt"
	"regexp"
	"sort"
	"strings"
)

// EnvHalogenStrictTools enables strict JSON-schema validation and normalization
// for tool definitions.
const EnvHalogenStrictTools = "HALOGEN_STRICT_TOOLS"

var toolNamePattern = regexp.MustCompile(`^[a-zA-Z0-9_-]{1,64}$`)

// IsStrictToolsEnabled reports whether HALOGEN_STRICT_TOOLS is enabled.
func IsStrictToolsEnabled(getenv func(string) string) bool {
	if getenv == nil {
		return false
	}
	switch strings.ToLower(strings.TrimSpace(getenv(EnvHalogenStrictTools))) {
	case "1", "true", "yes", "on":
		return true
	default:
		return false
	}
}

// ToolDefinition represents an inference tool schema definition.
type ToolDefinition struct {
	Name        string         `json:"name"`
	Description string         `json:"description,omitempty"`
	Parameters  map[string]any `json:"parameters,omitempty"`
}

// StrictSchemaIssue describes a schema validation finding.
type StrictSchemaIssue struct {
	Path    string `json:"path"`
	Code    string `json:"code"`
	Message string `json:"message"`
}

// ValidateAndNormalizeToolSchemas validates and normalizes tool definitions.
// When strict is true, object schemas are normalized (stripping $schema,
// setting additionalProperties=false when omitted) and strict constraints are
// enforced (valid names, no additionalProperties=true, array items required,
// required keys must exist in properties).
func ValidateAndNormalizeToolSchemas(tools []ToolDefinition, strict bool) ([]ToolDefinition, []StrictSchemaIssue, error) {
	out := make([]ToolDefinition, 0, len(tools))
	var issues []StrictSchemaIssue

	for idx, tool := range tools {
		toolPath := fmt.Sprintf("tools[%d]", idx)
		if !toolNamePattern.MatchString(tool.Name) {
			issues = append(issues, StrictSchemaIssue{
				Path:    toolPath + ".name",
				Code:    "INVALID_TOOL_NAME",
				Message: fmt.Sprintf("tool name %q must match ^[a-zA-Z0-9_-]{1,64}$", tool.Name),
			})
		}

		var normParams map[string]any
		if tool.Parameters == nil {
			if strict {
				normParams = map[string]any{
					"type":                 "object",
					"properties":           map[string]any{},
					"required":             []string{},
					"additionalProperties": false,
				}
			}
		} else {
			normParams = normalizeSchemaNode(tool.Parameters, toolPath+".parameters", strict, &issues)
		}

		out = append(out, ToolDefinition{
			Name:        tool.Name,
			Description: tool.Description,
			Parameters:  normParams,
		})
	}

	if len(issues) > 0 {
		return out, issues, fmt.Errorf("strict tool schema validation failed with %d issue(s)", len(issues))
	}
	return out, nil, nil
}

func normalizeSchemaNode(node map[string]any, path string, strict bool, issues *[]StrictSchemaIssue) map[string]any {
	cloned := make(map[string]any, len(node))
	for k, v := range node {
		if strict && k == "$schema" {
			continue
		}
		cloned[k] = cloneAny(v)
	}

	if _, hasProps := cloned["properties"]; hasProps {
		if _, hasType := cloned["type"]; !hasType && strict {
			cloned["type"] = "object"
		}
	}

	nodeType, _ := cloned["type"].(string)
	if nodeType == "object" {
		if strict {
			if ap, exists := cloned["additionalProperties"]; exists {
				if apBool, ok := ap.(bool); ok && apBool {
					*issues = append(*issues, StrictSchemaIssue{
						Path:    path + ".additionalProperties",
						Code:    "ADDITIONAL_PROPERTIES_TRUE",
						Message: "strict mode forbids additionalProperties=true",
					})
				}
			} else {
				cloned["additionalProperties"] = false
			}
		}

		props, _ := cloned["properties"].(map[string]any)
		if props != nil {
			normProps := make(map[string]any, len(props))
			keys := make([]string, 0, len(props))
			for k := range props {
				keys = append(keys, k)
			}
			sort.Strings(keys)
			for _, k := range keys {
				if childMap, ok := props[k].(map[string]any); ok {
					normProps[k] = normalizeSchemaNode(childMap, path+".properties."+k, strict, issues)
				} else {
					*issues = append(*issues, StrictSchemaIssue{
						Path:    path + ".properties." + k,
						Code:    "INVALID_PROPERTY_SCHEMA",
						Message: "property schema must be an object",
					})
				}
			}
			cloned["properties"] = normProps
		}

		if reqRaw, hasReq := cloned["required"]; hasReq && strict {
			reqSlice := toStringSlice(reqRaw)
			if reqSlice == nil {
				*issues = append(*issues, StrictSchemaIssue{
					Path:    path + ".required",
					Code:    "INVALID_REQUIRED",
					Message: "required must be an array of strings",
				})
			} else {
				for _, rk := range reqSlice {
					if props == nil {
						*issues = append(*issues, StrictSchemaIssue{
							Path:    path + ".required",
							Code:    "UNKNOWN_REQUIRED_KEY",
							Message: fmt.Sprintf("required key %q not defined in properties", rk),
						})
						continue
					}
					if _, exists := props[rk]; !exists {
						*issues = append(*issues, StrictSchemaIssue{
							Path:    path + ".required",
							Code:    "UNKNOWN_REQUIRED_KEY",
							Message: fmt.Sprintf("required key %q not defined in properties", rk),
						})
					}
				}
				cloned["required"] = reqSlice
			}
		}
	}

	if nodeType == "array" && strict {
		itemsRaw, hasItems := cloned["items"]
		if !hasItems {
			*issues = append(*issues, StrictSchemaIssue{
				Path:    path + ".items",
				Code:    "MISSING_ARRAY_ITEMS",
				Message: "array schema must define items in strict mode",
			})
		} else if itemsMap, ok := itemsRaw.(map[string]any); ok {
			cloned["items"] = normalizeSchemaNode(itemsMap, path+".items", strict, issues)
		}
	}

	return cloned
}

func toStringSlice(v any) []string {
	switch s := v.(type) {
	case []string:
		cp := make([]string, len(s))
		copy(cp, s)
		return cp
	case []any:
		out := make([]string, 0, len(s))
		for _, item := range s {
			str, ok := item.(string)
			if !ok {
				return nil
			}
			out = append(out, str)
		}
		return out
	default:
		return nil
	}
}

func cloneAny(v any) any {
	switch val := v.(type) {
	case map[string]any:
		cp := make(map[string]any, len(val))
		for k, item := range val {
			cp[k] = cloneAny(item)
		}
		return cp
	case []any:
		cp := make([]any, len(val))
		for i, item := range val {
			cp[i] = cloneAny(item)
		}
		return cp
	case []string:
		cp := make([]string, len(val))
		copy(cp, val)
		return cp
	default:
		return val
	}
}
