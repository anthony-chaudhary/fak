package gateway

import (
	"bytes"
	"encoding/json"

	"github.com/anthony-chaudhary/fak/internal/agent"
)

type DeferABArms struct {
	Ablated   []byte
	Armed     []byte
	Changed   bool
	ColdCount int
	Reason    string
}

func DeferColdToolsAB(raw []byte) DeferABArms {
	res := deferColdToolsInBody(raw, defaultHotToolSet, func(b []byte) error {
		_, err := agent.DecodeAnthropicMessagesRequest(b)
		return err
	})
	arms := DeferABArms{
		Ablated:   raw,
		Changed:   res.Changed,
		ColdCount: res.ColdCount,
		Reason:    res.Reason,
	}
	if res.Changed {
		arms.Armed = res.Body
	} else {
		arms.Armed = raw
	}
	return arms
}

func ResidentToolDefs(body []byte) []agent.ToolDef {
	deferred := deferredToolNames(body)
	req, err := agent.DecodeAnthropicMessagesRequest(body)
	if err != nil {
		return nil
	}
	out := make([]agent.ToolDef, 0, len(req.Tools)+1)
	for _, t := range req.Tools {
		if deferred[t.Function.Name] {
			continue
		}
		out = append(out, t)
	}
	// The decoder drops the hosted tool-search descriptor, but the provider keeps it resident.
	for _, name := range toolSearchDescriptorNames(body) {
		out = append(out, agent.ToolDef{Type: "function", Function: agent.ToolDefFunction{Name: name}})
	}
	return out
}

func toolSearchDescriptorNames(body []byte) []string {
	var obj struct {
		Tools []struct {
			Type string `json:"type"`
			Name string `json:"name"`
		} `json:"tools"`
	}
	if json.Unmarshal(body, &obj) != nil {
		return nil
	}
	var names []string
	for _, t := range obj.Tools {
		if agent.IsToolSearchDescriptor(t.Type, t.Name) {
			names = append(names, t.Name)
		}
	}
	return names
}

func deferredToolNames(body []byte) map[string]bool {
	out := map[string]bool{}
	var obj map[string]json.RawMessage
	if json.Unmarshal(body, &obj) != nil {
		return out
	}
	toolsRaw, ok := obj["tools"]
	if !ok {
		return out
	}
	var elems []map[string]json.RawMessage
	if json.Unmarshal(toolsRaw, &elems) != nil {
		return out
	}
	for _, m := range elems {
		if v, ok := m["defer_loading"]; ok && string(v) == "true" {
			if name := rawStringField(m, "name"); name != "" {
				out[name] = true
			}
		}
	}
	return out
}

func NonToolsByteIdentical(a, b []byte) bool {
	aPre, aSuf, ok := nonToolsSpans(a)
	if !ok {
		return false
	}
	bPre, bSuf, ok := nonToolsSpans(b)
	if !ok {
		return false
	}
	return bytes.Equal(aPre, bPre) && bytes.Equal(aSuf, bSuf)
}

func nonToolsSpans(raw []byte) (prefix, suffix []byte, ok bool) {
	var obj map[string]json.RawMessage
	if json.Unmarshal(raw, &obj) != nil {
		return nil, nil, false
	}
	toolsRaw, has := obj["tools"]
	if !has {
		return nil, nil, false
	}
	start := bytes.Index(raw, toolsRaw)
	if start < 0 {
		return nil, nil, false
	}
	end := start + len(toolsRaw)
	return raw[:start], raw[end:], true
}

func CanonicalDeferABBody() []byte {
	hot := []agent.ToolDef{
		{Function: agent.ToolDefFunction{Name: "Read", Description: "read a file", Parameters: json.RawMessage(`{"type":"object"}`)}},
		{Function: agent.ToolDefFunction{Name: "Bash", Description: "run a command", Parameters: json.RawMessage(`{"type":"object"}`)}},
	}
	defs := append(hot, MCPFloorToolDefs()...)

	elems := make([]json.RawMessage, 0, len(defs))
	for i, d := range defs {
		params := d.Function.Parameters
		if len(params) == 0 {
			params = json.RawMessage(`{"type":"object"}`)
		}
		m := map[string]json.RawMessage{
			"name":         mustMarshalString(d.Function.Name),
			"input_schema": params,
		}
		if d.Function.Description != "" {
			m["description"] = mustMarshalString(d.Function.Description)
		}
		if i == len(defs)-1 {
			m["cache_control"] = json.RawMessage(`{"type":"ephemeral"}`)
		}
		b, _ := json.Marshal(m)
		elems = append(elems, b)
	}
	toolsArr, _ := json.Marshal(elems)

	var buf bytes.Buffer
	buf.WriteString(`{"model":"claude-x","system":"SYS-PROMPT","messages":[{"role":"user","content":"hello"}],"tools":`)
	buf.Write(toolsArr)
	buf.WriteByte('}')
	return buf.Bytes()
}

func mustMarshalString(s string) json.RawMessage {
	b, _ := json.Marshal(s)
	return b
}
