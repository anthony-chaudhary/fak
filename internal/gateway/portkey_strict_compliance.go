package gateway

var standardOpenAIResponseKeys = map[string]bool{
	"id":                 true,
	"object":             true,
	"created":            true,
	"model":              true,
	"choices":            true,
	"usage":              true,
	"system_fingerprint": true,
	"service_tier":       true,
}

var standardOpenAIChoiceKeys = map[string]bool{
	"index":         true,
	"message":       true,
	"delta":         true,
	"logprobs":      true,
	"finish_reason": true,
}

// SanitizeOpenAIResponse returns a copy of resp with non-standard provider
// extension fields removed when strict is true. When strict is false, the input
// map is returned unchanged.
func SanitizeOpenAIResponse(resp map[string]any, strict bool) map[string]any {
	if !strict || resp == nil {
		return resp
	}
	out := make(map[string]any, len(resp))
	for k, v := range resp {
		if !standardOpenAIResponseKeys[k] {
			continue
		}
		if k == "choices" {
			out[k] = sanitizeChoices(v)
			continue
		}
		out[k] = v
	}
	return out
}

func sanitizeChoices(raw any) any {
	items, ok := raw.([]any)
	if !ok {
		return raw
	}
	out := make([]any, 0, len(items))
	for _, item := range items {
		m, ok := item.(map[string]any)
		if !ok {
			out = append(out, item)
			continue
		}
		cleaned := make(map[string]any, len(m))
		for k, v := range m {
			if standardOpenAIChoiceKeys[k] {
				cleaned[k] = v
			}
		}
		out = append(out, cleaned)
	}
	return out
}
