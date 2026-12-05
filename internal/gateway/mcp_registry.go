package gateway

import (
	"encoding/json"
	"errors"
	"fmt"
	"path"
	"strings"
)

func ToolDescriptorsForResolver() []map[string]any {
	return toolDescriptors()
}

func validateToolDescriptors() error {
	for _, td := range toolDescriptors() {
		name, _ := td["name"].(string)
		if name == "" {
			return errors.New("gateway: tool descriptor missing name")
		}
		desc, _ := td["description"].(string)
		if desc == "" {
			return fmt.Errorf("gateway: tool %q missing description", name)
		}
		raw, ok := td["inputSchema"].(json.RawMessage)
		if !ok || len(raw) == 0 {
			continue
		}
		var schemaObj map[string]any
		if err := json.Unmarshal(raw, &schemaObj); err != nil {
			return fmt.Errorf("gateway: tool %q inputSchema is not valid JSON: %w", name, err)
		}
		if err := validateOpenAPISchemaNode(name, schemaObj); err != nil {
			return err
		}
	}
	return nil
}

func validateOpenAPISchemaNode(path string, schema map[string]any) error {
	stype, _ := schema["type"].(string)
	if req, ok := schema["required"].([]any); ok {
		if !strings.EqualFold(stype, "object") {
			return fmt.Errorf("gateway: schema %s.required only allowed for type object (got %q)", path, stype)
		}
		props, _ := schema["properties"].(map[string]any)
		for _, r := range req {
			rStr, _ := r.(string)
			if props == nil || props[rStr] == nil {
				return fmt.Errorf("gateway: schema %s.required property %q not declared in properties", path, rStr)
			}
		}
	}
	for _, key := range []string{"anyOf", "any_of", "oneOf", "one_of", "allOf", "all_of"} {
		if alts, ok := schema[key].([]any); ok {
			for i, alt := range alts {
				if altMap, ok := alt.(map[string]any); ok {
					subPath := fmt.Sprintf("%s.%s[%d]", path, key, i)
					if err := validateOpenAPISchemaNode(subPath, altMap); err != nil {
						return err
					}
				}
			}
		}
	}
	if props, ok := schema["properties"].(map[string]any); ok {
		for k, child := range props {
			if childMap, ok := child.(map[string]any); ok {
				if err := validateOpenAPISchemaNode(path+".properties."+k, childMap); err != nil {
					return err
				}
			}
		}
	}
	if items, ok := schema["items"].(map[string]any); ok {
		if err := validateOpenAPISchemaNode(path+".items", items); err != nil {
			return err
		}
	}
	return nil
}

func toolRegistryNames() []string {
	all := toolDescriptors()
	names := make([]string, 0, len(all))
	for _, td := range all {
		if n, _ := td["name"].(string); n != "" {
			names = append(names, n)
		}
	}
	return names
}

func compileToolExposeAllow(raw []string) (func(string) bool, error) {
	var patterns []string
	for _, entry := range raw {
		for _, p := range strings.Split(entry, ",") {
			if p = strings.TrimSpace(p); p != "" {
				patterns = append(patterns, p)
			}
		}
	}
	if len(patterns) == 0 {
		return nil, nil
	}
	names := toolRegistryNames()
	for _, p := range patterns {
		matched := false
		for _, n := range names {
			ok, err := path.Match(p, n)
			if err != nil {
				return nil, fmt.Errorf("gateway: --expose pattern %q is not a valid glob: %w", p, err)
			}
			if ok {
				matched = true
			}
		}
		if !matched {
			return nil, fmt.Errorf("gateway: --expose pattern %q matches no known tool (have: %s)", p, strings.Join(names, ", "))
		}
	}
	return func(name string) bool {
		for _, p := range patterns {
			if ok, _ := path.Match(p, name); ok {
				return true
			}
		}
		return false
	}, nil
}

func (s *Server) supportsVision() bool {
	if s == nil {
		return false
	}
	if s.modelVision {
		return true
	}
	if envEnabled("FAK_MODEL_VISION") {
		return true
	}
	m := strings.ToLower(s.model)
	if m != "" && (strings.Contains(m, "vision") || strings.Contains(m, "-vl") || strings.Contains(m, "4o") || strings.Contains(m, "claude") || strings.Contains(m, "gemini")) {
		return true
	}
	return false
}

func (s *Server) exposedToolDescriptors() []map[string]any {
	all := toolDescriptors()
	hasVision := s.supportsVision()
	out := make([]map[string]any, 0, len(all))
	for _, td := range all {
		name, _ := td["name"].(string)
		if !hasVision && (name == "view_image" || name == "functions.view_image") {
			continue
		}
		if s != nil && s.exposeAllow != nil && !s.exposeAllow(name) {
			continue
		}
		out = append(out, td)
	}
	return out
}
