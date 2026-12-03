package model

import (
	"fmt"
	"os"
	"strings"
)

// EnvHalogenClientMarkers lists client-injected text markers to parse and strip.
const EnvHalogenClientMarkers = "HALOGEN_CLIENT_MARKERS"

// ClientMarkerSpec defines either a single literal marker (End == "") or a bounded span Start...End.
type ClientMarkerSpec struct {
	Start string
	End   string
}

// ParseClientMarkerSpecs parses comma- or semicolon-separated marker specs.
// A spec of the form "START...END" defines a bounded span; any other non-empty token is a literal marker.
func ParseClientMarkerSpecs(raw string) ([]ClientMarkerSpec, error) {
	trimmed := strings.TrimSpace(raw)
	if trimmed == "" {
		return nil, nil
	}

	parts := strings.FieldsFunc(trimmed, func(r rune) bool {
		return r == ',' || r == ';'
	})

	specs := make([]ClientMarkerSpec, 0, len(parts))
	for _, part := range parts {
		token := strings.TrimSpace(part)
		if token == "" {
			continue
		}
		if strings.Contains(token, "...") {
			if strings.Count(token, "...") != 1 {
				return nil, fmt.Errorf("invalid client marker span %q: multiple '...' delimiters", token)
			}
			idx := strings.Index(token, "...")
			start := token[:idx]
			end := token[idx+3:]
			if start == "" || end == "" {
				return nil, fmt.Errorf("invalid client marker span %q: start and end must be non-empty", token)
			}
			specs = append(specs, ClientMarkerSpec{Start: start, End: end})
			continue
		}
		specs = append(specs, ClientMarkerSpec{Start: token})
	}
	return specs, nil
}

// StripClientMarkers removes all configured client-injected markers or bounded marker spans from text.
func StripClientMarkers(text string, specs []ClientMarkerSpec) (string, int) {
	if text == "" || len(specs) == 0 {
		return text, 0
	}

	out := text
	totalStripped := 0
	for _, spec := range specs {
		if spec.Start == "" {
			continue
		}
		if spec.End == "" {
			count := strings.Count(out, spec.Start)
			if count > 0 {
				out = strings.ReplaceAll(out, spec.Start, "")
				totalStripped += count
			}
			continue
		}

		var b strings.Builder
		pos := 0
		for pos < len(out) {
			startRel := strings.Index(out[pos:], spec.Start)
			if startRel < 0 {
				b.WriteString(out[pos:])
				break
			}
			startAbs := pos + startRel
			searchEndFrom := startAbs + len(spec.Start)
			endRel := strings.Index(out[searchEndFrom:], spec.End)
			if endRel < 0 {
				// Unclosed span: preserve remainder as-is.
				b.WriteString(out[pos:])
				break
			}
			b.WriteString(out[pos:startAbs])
			pos = searchEndFrom + endRel + len(spec.End)
			totalStripped++
		}
		out = b.String()
	}
	return out, totalStripped
}

// StripClientMarkersFromEnv parses HALOGEN_CLIENT_MARKERS via getenv (or os.Getenv) and strips them from text.
func StripClientMarkersFromEnv(text string, getenv func(string) string) (string, int, error) {
	if getenv == nil {
		getenv = os.Getenv
	}
	specs, err := ParseClientMarkerSpecs(getenv(EnvHalogenClientMarkers))
	if err != nil {
		return text, 0, err
	}
	cleaned, count := StripClientMarkers(text, specs)
	return cleaned, count, nil
}
