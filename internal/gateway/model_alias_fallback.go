package gateway

import (
	"bytes"
	"fmt"
	"net/http"
	"strings"

	"github.com/anthony-chaudhary/fak/internal/agent"
)

const (
	HeaderAliasFallback = "X-Fak-Alias-Fallback"

	ErrCodeAliasModelNotFound = "model_not_found"
)

var aliasVariantMarkers = []string{"[1m]", "-1m"}

func stripAliasVariantMarkers(id string) (string, bool) {
	stripped := id
	any := false
	for {
		lower := strings.ToLower(stripped)
		cut := -1
		for _, m := range aliasVariantMarkers {
			if strings.HasSuffix(lower, m) {
				cut = len(m)
				break
			}
		}
		if cut < 0 {
			return stripped, any
		}
		stripped = strings.TrimSpace(stripped[:len(stripped)-cut])
		any = true
	}
}

func resolveAliasVariant(requested string, canonical func(string) string) (served string, fell bool, ok bool) {
	requested = strings.TrimSpace(requested)
	if requested == "" {
		return requested, false, true
	}
	if canonical(requested) != "" {
		return requested, false, true
	}
	base, hadMarker := stripAliasVariantMarkers(requested)
	if !hadMarker {
		return requested, false, true
	}
	served = canonical(strings.TrimSpace(base))
	if served == "" {
		return requested, false, false
	}
	return served, true, true
}

func (s *Server) canonicalServedAlias(id string) string {
	if s == nil {
		return ""
	}
	id = strings.TrimSpace(id)
	if id == "" {
		return ""
	}
	if served := strings.TrimSpace(s.model); served != "" && strings.EqualFold(id, served) {
		return served
	}
	if s.roster != nil {
		for _, b := range s.roster.Bindings {
			if served := strings.TrimSpace(b.Model); served != "" && strings.EqualFold(id, served) {
				return served
			}
		}
	}
	if s.planner != nil {
		if served := strings.TrimSpace(s.planner.Model()); served != "" && strings.EqualFold(id, served) {
			return served
		}
	}
	if served := strings.TrimSpace(s.model); served != "" && sameServedModel(id, served) {
		return served
	}
	if s.planner != nil {
		if served := strings.TrimSpace(s.planner.Model()); served != "" && sameServedModel(id, served) {
			return served
		}
	}
	return ""
}

func (s *Server) normalizeAnthropicRequestModel(w http.ResponseWriter, req *agent.AnthropicMessagesRequest) bool {
	if req == nil {
		return true
	}
	requested := strings.TrimSpace(req.Model)
	if requested == "" {
		return true
	}
	served, fell, ok := resolveAliasVariant(requested, s.canonicalServedAlias)
	if !ok {
		base, _ := stripAliasVariantMarkers(requested)
		base = strings.TrimSpace(base)
		writeErrCodeFields(w, http.StatusBadRequest, ErrCodeAliasModelNotFound,
			fmt.Sprintf("requested model %q carries an alias-variant marker but its base %q resolves to no model this facade serves; drop the variant marker or name a served model", requested, base),
			map[string]any{"requested_model": requested, "resolved_base": base})
		return false
	}
	if !fell {
		return true
	}
	req.Model = served
	w.Header().Set(HeaderAliasFallback, requested+" -> "+served)
	if len(req.Raw) > 0 {
		if out, spliced := spliceAnthropicModel(req.Raw, served); spliced {
			req.Raw = out
		}
	}
	return true
}

func spliceAnthropicModel(raw []byte, model string) ([]byte, bool) {
	key := []byte(`"model"`)
	offset := 0
	for {
		ki := bytes.Index(raw[offset:], key)
		if ki < 0 {
			return nil, false
		}
		ki += offset
		offset = ki + 1
		if out, ok := spliceModelKeyAt(raw, ki, model); ok {
			return out, true
		}
	}
}

// spliceModelKeyAt tries one splice at the "model" key occurrence starting at ki.
func spliceModelKeyAt(raw []byte, ki int, model string) ([]byte, bool) {
	i := ki + len(`"model"`)
	for i < len(raw) && (raw[i] == ' ' || raw[i] == '\t' || raw[i] == '\n' || raw[i] == '\r') {
		i++
	}
	if i >= len(raw) || raw[i] != ':' {
		return nil, false
	}
	i++
	for i < len(raw) && (raw[i] == ' ' || raw[i] == '\t' || raw[i] == '\n' || raw[i] == '\r') {
		i++
	}
	if i >= len(raw) || raw[i] != '"' {
		return nil, false
	}
	i++
	start := i
	for i < len(raw) && raw[i] != '"' {
		if raw[i] == '\\' { // escaped byte: not a plain model id — bail
			return nil, false
		}
		i++
	}
	if i >= len(raw) {
		return nil, false
	}
	var b bytes.Buffer
	b.Grow(len(raw))
	b.Write(raw[:start])
	b.WriteString(model)
	b.Write(raw[i:])
	out := b.Bytes()
	dec, err := agent.DecodeAnthropicMessagesRequest(out)
	if err != nil || strings.TrimSpace(dec.Model) != model {
		return nil, false
	}
	return out, true
}
