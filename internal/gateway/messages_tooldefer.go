package gateway

import (
	"bytes"
	"encoding/json"
	"strings"

	"github.com/anthony-chaudhary/fak/internal/agent"
)

const (
	toolSearchToolType = "tool_search_tool_regex_20251119"
	toolSearchToolName = "tool_search_tool_regex"
)

const extendedCacheTTLBeta = "extended-cache-ttl-2025-04-11"

var defaultHotToolSet = func() map[string]bool {
	hot := map[string]bool{toolSearchToolName: true}
	for name := range agent.DeferHotToolNames {
		hot[name] = true
	}
	return hot
}()

type deferResult struct {
	Body      []byte
	Changed   bool
	Reason    string
	ColdCount int
	ColdNames []string
}

func (s *Server) maybeDeferColdTools(req *agent.AnthropicMessagesRequest, trace string) int {
	if s == nil || !s.deferColdTools || req == nil || len(req.Raw) == 0 || !s.anthropicPassthroughFor(req.Model) {
		return 0
	}
	if envEnabled("FAK_ABLATE_DEFER_TOOLS") {
		return 0
	}
	res := deferColdToolsInBody(req.Raw, defaultHotToolSet, func(b []byte) error {
		_, err := agent.DecodeAnthropicMessagesRequest(b)
		return err
	})
	s.metrics.observeToolDefer(res.ColdCount, res.Changed, res.ColdNames...)
	s.recordDeferredToolDefinitions(trace, res.ColdNames)
	if !res.Changed {
		s.metrics.observeToolDeferStandDown(res.Reason)
		return 0
	}
	req.Raw = res.Body
	return res.ColdCount
}

func deferColdToolsInBody(raw []byte, hot map[string]bool, decode func([]byte) error) deferResult {
	if len(raw) == 0 {
		return deferResult{Reason: "empty"}
	}
	var obj map[string]json.RawMessage
	if json.Unmarshal(raw, &obj) != nil {
		return deferResult{Reason: "not_json_object"}
	}
	if _, ok := obj["tools"]; !ok {
		return deferResult{Reason: "no_tools"}
	}
	start, end, ok := agent.TopLevelValueSpan(raw, "tools")
	if !ok {
		return deferResult{Reason: "tools_not_located"}
	}
	toolsRaw := raw[start:end]

	var elems []json.RawMessage
	if json.Unmarshal(toolsRaw, &elems) != nil {
		return deferResult{Reason: "undecodable_tools"}
	}
	if len(elems) == 0 {
		return deferResult{Reason: "no_tools"}
	}

	parsed := make([]map[string]json.RawMessage, len(elems))
	for i, el := range elems {
		var m map[string]json.RawMessage
		if json.Unmarshal(el, &m) != nil {
			return deferResult{Reason: "undecodable_elem"}
		}
		parsed[i] = m
		if string(bytes.TrimSpace(m["defer_loading"])) == "true" {
			return deferResult{Reason: "already_deferred"}
		}
		if agent.IsToolSearchDescriptor(rawStringField(m, "type"), rawStringField(m, "name")) {
			return deferResult{Reason: "already_deferred"}
		}
	}
	forced := forcedToolChoiceName(obj["tool_choice"])

	newElems := make([]json.RawMessage, 0, len(elems)+1)
	cold := 0
	var coldNames []string
	lastHadCacheControl := false
	for i, m := range parsed {
		if i == len(parsed)-1 {
			_, lastHadCacheControl = m["cache_control"]
		}
		name := rawStringField(m, "name")
		typ := rawStringField(m, "type")
		isCustom := typ == "" || typ == "custom" || typ == "function"
		if hot[name] || (forced != "" && name == forced) || !isCustom {
			newElems = append(newElems, elems[i]) // verbatim
			continue
		}
		m["defer_loading"] = json.RawMessage("true")
		nb, err := json.Marshal(m)
		if err != nil {
			return deferResult{Reason: "remarshal_failed"}
		}
		newElems = append(newElems, nb)
		cold++
		coldNames = append(coldNames, name)
	}
	if cold == 0 {
		return deferResult{Reason: "no_cold_tools"}
	}

	newElems = append(newElems, toolSearchToolElement(lastHadCacheControl))

	newArr, err := json.Marshal(newElems)
	if err != nil {
		return deferResult{Reason: "marshal_array_failed"}
	}

	out := make([]byte, 0, start+len(newArr)+(len(raw)-end))
	out = append(out, raw[:start]...)
	out = append(out, newArr...)
	out = append(out, raw[end:]...)
	if decode != nil {
		if err := decode(out); err != nil {
			return deferResult{Reason: "decode_failed"}
		}
	}
	return deferResult{Body: out, Changed: true, ColdCount: cold, ColdNames: coldNames}
}

func forcedToolChoiceName(raw json.RawMessage) string {
	var choice struct {
		Type string `json:"type"`
		Name string `json:"name"`
	}
	if json.Unmarshal(raw, &choice) != nil || choice.Type != "tool" {
		return ""
	}
	return choice.Name
}

func toolSearchToolElement(cacheControl bool) json.RawMessage {
	if cacheControl {
		return json.RawMessage(`{"type":"` + toolSearchToolType + `","name":"` + toolSearchToolName + `","cache_control":{"type":"ephemeral"}}`)
	}
	return json.RawMessage(`{"type":"` + toolSearchToolType + `","name":"` + toolSearchToolName + `"}`)
}

// rawStringField reads a string field from a decoded object, "" if absent/non-string.
func rawStringField(m map[string]json.RawMessage, key string) string {
	v, ok := m[key]
	if !ok {
		return ""
	}
	var s string
	if json.Unmarshal(v, &s) != nil {
		return ""
	}
	return s
}

// unionBeta adds add to the comma-separated anthropic-beta list if not already present.
func unionBeta(existing, add string) string {
	if strings.TrimSpace(add) == "" {
		return existing
	}
	for _, p := range strings.Split(existing, ",") {
		if strings.TrimSpace(p) == add {
			return existing
		}
	}
	if strings.TrimSpace(existing) == "" {
		return add
	}
	return existing + "," + add
}
