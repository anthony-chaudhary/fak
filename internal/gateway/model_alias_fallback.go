package gateway

import (
	"bytes"
	"fmt"
	"net/http"
	"sort"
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

func cloneAnthropicModelTiers(in map[string]string) map[string]string {
	if len(in) == 0 {
		return nil
	}
	out := make(map[string]string, len(in))
	for k, v := range in {
		key := strings.ToLower(strings.TrimSpace(k))
		val := strings.TrimSpace(v)
		if key != "" && val != "" {
			out[key] = val
		}
	}
	if len(out) == 0 {
		return nil
	}
	return out
}

func formatAnthropicModelTiers(tiers map[string]string) string {
	if len(tiers) == 0 {
		return "none"
	}
	keys := make([]string, 0, len(tiers))
	for k := range tiers {
		keys = append(keys, k)
	}
	sort.Strings(keys)
	parts := make([]string, 0, len(keys))
	for _, k := range keys {
		parts = append(parts, k+"="+tiers[k])
	}
	return strings.Join(parts, ", ")
}

func ResolveAnthropicModelTier(requested string, tierMap map[string]string) (target, tier string, ok bool) {
	req := strings.TrimSpace(requested)
	if req == "" || len(tierMap) == 0 {
		return "", "", false
	}
	base, _ := stripAliasVariantMarkers(strings.ToLower(req))
	base = strings.TrimSpace(base)
	if t := strings.TrimSpace(tierMap[base]); t != "" {
		return t, base, true
	}
	for _, mapped := range tierMap {
		m := strings.TrimSpace(mapped)
		if m != "" && (strings.EqualFold(req, m) || strings.EqualFold(base, m)) {
			return m, "direct", true
		}
	}
	lookup := func(keys ...string) string {
		for _, k := range keys {
			if t := strings.TrimSpace(tierMap[k]); t != "" {
				return t
			}
		}
		return ""
	}
	switch {
	case base == "haiku" || base == "small" || base == "fast" || base == "small_fast" ||
		strings.HasPrefix(base, "claude-haiku-") || strings.HasPrefix(base, "claude-3-5-haiku") || strings.HasPrefix(base, "claude-3-haiku"):
		if t := lookup("haiku", "small", "fast"); t != "" {
			return t, "small", true
		}
	case base == "sonnet" || strings.HasPrefix(base, "claude-sonnet-") || strings.HasPrefix(base, "claude-3-5-sonnet") || strings.HasPrefix(base, "claude-3-7-sonnet") || strings.HasPrefix(base, "claude-3-sonnet"):
		if t := lookup("sonnet", "main", "default"); t != "" {
			return t, "main", true
		}
	case base == "opus" || strings.HasPrefix(base, "claude-opus-") || strings.HasPrefix(base, "claude-3-opus"):
		if t := lookup("opus", "main", "default"); t != "" {
			return t, "main", true
		}
	case base == "main" || base == "default":
		if t := lookup("main", "default"); t != "" {
			return t, "main", true
		}
	}
	return "", "", false
}

func (s *Server) normalizeAnthropicRequestModel(w http.ResponseWriter, req *agent.AnthropicMessagesRequest) bool {
	if req == nil {
		return true
	}
	requested := strings.TrimSpace(req.Model)
	if s != nil && (len(s.anthropicModelTiers) > 0 || s.strictAnthropicModelMap) {
		target, tier, ok := ResolveAnthropicModelTier(requested, s.anthropicModelTiers)
		if !ok {
			writeErrCodeFields(w, http.StatusBadRequest, ErrCodeAliasModelNotFound,
				fmt.Sprintf("unknown or unmapped Claude model %q for router tier map (%s)", requested, formatAnthropicModelTiers(s.anthropicModelTiers)),
				map[string]any{"requested_model": requested})
			return false
		}
		if target != requested {
			req.Model = target
			w.Header().Set(HeaderAliasFallback, requested+" -> "+target+" ("+tier+")")
			if len(req.Raw) > 0 {
				if out, spliced := spliceAnthropicModel(req.Raw, target); spliced {
					req.Raw = out
				}
			}
		}
		return true
	}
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
