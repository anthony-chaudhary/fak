package gateway

import (
	"bytes"
	"encoding/json"
	"io"
)

// StripToolDescriptorSchemas returns a shallow-copied slice of MCP tool descriptors
// with "$schema" and "additionalProperties" stripped recursively from each tool's
// inputSchema. Input descriptors are not mutated.
func StripToolDescriptorSchemas(rawList []map[string]any) []map[string]any {
	if len(rawList) == 0 {
		return rawList
	}
	res := make([]map[string]any, len(rawList))
	for i, td := range rawList {
		cp := make(map[string]any, len(td))
		for k, v := range td {
			cp[k] = v
		}
		if schemaRaw, ok := td["inputSchema"]; ok {
			cp["inputSchema"] = stripAnyInputSchema(schemaRaw)
		}
		res[i] = cp
	}
	return res
}

func stripAnyInputSchema(schemaRaw any) any {
	var rawBytes []byte
	switch s := schemaRaw.(type) {
	case json.RawMessage:
		rawBytes = s
	case []byte:
		rawBytes = s
	case string:
		rawBytes = []byte(s)
	default:
		b, err := json.Marshal(s)
		if err != nil {
			return schemaRaw
		}
		rawBytes = b
	}
	stripped := StripSchemaKeywordsJSON(rawBytes, true)
	if len(stripped) == 0 {
		return schemaRaw
	}
	return stripped
}

// StripSchemaKeywordsJSON strips "$schema" and, when stripAdditionalProperties is true,
// "additionalProperties" recursively from a JSON Schema payload while preserving
// integer precision and HTML characters.
func StripSchemaKeywordsJSON(raw json.RawMessage, stripAdditionalProperties bool) json.RawMessage {
	if len(bytes.TrimSpace(raw)) == 0 {
		return raw
	}
	dec := json.NewDecoder(bytes.NewReader(raw))
	dec.UseNumber()
	var v any
	if err := dec.Decode(&v); err != nil {
		return raw
	}
	var trailing any
	if err := dec.Decode(&trailing); err != io.EOF {
		return raw
	}
	stripSchemaKeywordsNode(v, stripAdditionalProperties)
	var buf bytes.Buffer
	enc := json.NewEncoder(&buf)
	enc.SetEscapeHTML(false)
	if err := enc.Encode(v); err != nil {
		return raw
	}
	return json.RawMessage(bytes.TrimSuffix(buf.Bytes(), []byte("\n")))
}

func stripSchemaKeywordsNode(node any, stripAdditionalProperties bool) {
	switch n := node.(type) {
	case map[string]any:
		delete(n, "$schema")
		if stripAdditionalProperties {
			delete(n, "additionalProperties")
		}
		for k, v := range n {
			if k == "properties" || k == "$defs" || k == "definitions" {
				if pm, ok := v.(map[string]any); ok {
					for _, propSchema := range pm {
						stripSchemaKeywordsNode(propSchema, stripAdditionalProperties)
					}
				}
				continue
			}
			stripSchemaKeywordsNode(v, stripAdditionalProperties)
		}
	case []any:
		for _, item := range n {
			stripSchemaKeywordsNode(item, stripAdditionalProperties)
		}
	}
}
