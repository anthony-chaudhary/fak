package gateway

import (
	"bytes"
	"encoding/json"
	"strconv"

	"github.com/anthony-chaudhary/fak/internal/agent"
	"github.com/anthony-chaudhary/fak/internal/ctxplan"
)

func anthropicSurvivalPages(raw []byte) (pages []ctxplan.Page, pinned [][]byte, ok bool) {
	var doc struct {
		Messages []json.RawMessage `json:"messages"`
	}
	if err := json.Unmarshal(raw, &doc); err != nil || len(doc.Messages) == 0 {
		return nil, nil, false
	}
	labels, _, invalidRetention := anthropicRetentionMetadata(raw)
	lastUser := -1
	for i, el := range doc.Messages {
		if anthropicElementRole(el) == "user" {
			lastUser = i
		}
	}
	retentionByPage := make(map[string][]ctxplan.RetentionAnnotation, len(labels))
	knownPage := make(map[string]bool, len(doc.Messages))
	for i := range doc.Messages {
		knownPage["msg:"+strconv.Itoa(i)] = true
	}
	invalidTarget := false
	for _, label := range labels {
		if !knownPage[label.PageID] {
			invalidTarget = true
			continue
		}
		retentionByPage[label.PageID] = append(retentionByPage[label.PageID], ctxplan.RetentionAnnotation{
			Intent: label.Intent, Source: label.Source, ReasonCode: label.ReasonCode,
		})
	}
	pages = make([]ctxplan.Page, 0, len(doc.Messages))
	for i, el := range doc.Messages {
		kind := ctxplan.KindTranscriptProse
		switch {
		case agent.IsGoalPinnedMessage(el):
			kind = ctxplan.KindActiveSteer
		case i == lastUser:
			kind = ctxplan.KindContinuationSeed
		case anthropicElementHasToolBlocks(el):
			kind = ctxplan.KindCASResult
		}
		id := "msg:" + strconv.Itoa(i)
		p := ctxplan.Page{ID: id, Kind: kind, Tokens: (len(el) + 3) / 4, Retention: retentionByPage[id]}
		pages = append(pages, p)
		if p.Class() == ctxplan.ClassPinned {
			pinned = append(pinned, el)
		}
	}
	if invalidTarget || invalidRetention {
		pages[0].Retention = append(pages[0].Retention, ctxplan.RetentionAnnotation{})
	}
	return pages, pinned, true
}

type anthropicRetentionLabel struct {
	PageID     string                  `json:"page_id"`
	Intent     ctxplan.RetentionIntent `json:"intent"`
	Source     string                  `json:"source"`
	ReasonCode string                  `json:"reason_code,omitempty"`
}

func anthropicRetentionMetadata(raw []byte) (labels []anthropicRetentionLabel, present, invalid bool) {
	var doc map[string]json.RawMessage
	if json.Unmarshal(raw, &doc) != nil {
		return nil, false, false
	}
	fakRaw, ok := doc["fak"]
	if !ok {
		return nil, false, false
	}
	var fak map[string]json.RawMessage
	if json.Unmarshal(fakRaw, &fak) != nil {
		return nil, false, false
	}
	retentionRaw, ok := fak["retention"]
	if !ok {
		return nil, false, false
	}
	present = true
	trimmed := bytes.TrimSpace(retentionRaw)
	if len(trimmed) == 0 || trimmed[0] != '[' || json.Unmarshal(retentionRaw, &labels) != nil {
		return nil, true, true
	}
	return labels, true, false
}

// anthropicElementRole extracts a messages[] element's role, or "" when it does not parse.
func anthropicElementRole(el json.RawMessage) string {
	var m struct {
		Role string `json:"role"`
	}
	if json.Unmarshal(el, &m) != nil {
		return ""
	}
	return m.Role
}

func anthropicElementHasToolBlocks(el json.RawMessage) bool {
	return bytes.Contains(el, []byte(`"tool_result"`)) || bytes.Contains(el, []byte(`"tool_use"`))
}

func pagesHaveRetention(pages []ctxplan.Page) bool {
	for _, p := range pages {
		if len(p.Retention) != 0 {
			return true
		}
	}
	return false
}

func stripAnthropicRetention(raw []byte) []byte {
	var doc map[string]json.RawMessage
	if json.Unmarshal(raw, &doc) != nil {
		return raw
	}
	fakRaw, ok := doc["fak"]
	if !ok {
		return raw
	}
	var fak map[string]json.RawMessage
	if json.Unmarshal(fakRaw, &fak) != nil {
		return raw
	}
	delete(fak, "retention")
	if len(fak) == 0 {
		delete(doc, "fak")
	} else if encoded, err := json.Marshal(fak); err == nil {
		doc["fak"] = encoded
	}
	encoded, err := json.Marshal(doc)
	if err != nil {
		return raw
	}
	return encoded
}

func compactAnthropicByPlan(raw []byte, plan ctxplan.EvictionPlan, budget int) ([]byte, agent.CompactOutcome, bool) {
	if len(plan.Evict) == 0 {
		return raw, agent.CompactOutcome{Reason: agent.CompactReasonUnderBudget}, true
	}
	var doc map[string]json.RawMessage
	if json.Unmarshal(raw, &doc) != nil {
		return nil, agent.CompactOutcome{}, false
	}
	var messages []json.RawMessage
	if json.Unmarshal(doc["messages"], &messages) != nil {
		return nil, agent.CompactOutcome{}, false
	}
	evicted := make(map[string]bool, len(plan.Evict))
	for _, id := range plan.Evict {
		evicted[id] = true
	}
	for i, message := range messages {
		id := "msg:" + strconv.Itoa(i)
		if !evicted[id] {
			continue
		}
		if anthropicElementHasToolBlocks(message) {
			return nil, agent.CompactOutcome{}, false
		}
		var object map[string]json.RawMessage
		if json.Unmarshal(message, &object) != nil {
			return nil, agent.CompactOutcome{}, false
		}
		tombstone, _ := json.Marshal("[fak: context page " + id + " evicted]")
		object["content"] = tombstone
		encoded, err := json.Marshal(object)
		if err != nil {
			return nil, agent.CompactOutcome{}, false
		}
		messages[i] = encoded
	}
	encodedMessages, err := json.Marshal(messages)
	if err != nil {
		return nil, agent.CompactOutcome{}, false
	}
	doc["messages"] = encodedMessages
	out, err := json.Marshal(doc)
	if err != nil {
		return nil, agent.CompactOutcome{}, false
	}
	outPages, _, ok := anthropicSurvivalPages(out)
	if !ok {
		return nil, agent.CompactOutcome{}, false
	}
	residentTokens := 0
	for _, page := range outPages {
		residentTokens += page.Tokens
	}
	if residentTokens > budget {
		return nil, agent.CompactOutcome{}, false
	}
	shedTokens := 0
	if len(raw) > len(out) {
		shedTokens = (len(raw) - len(out) + 3) / 4
	}
	return out, agent.CompactOutcome{Reason: agent.CompactReasonNone, Dropped: len(plan.Evict), ShedTokens: shedTokens}, true
}

func pinnedPagesSurvive(body []byte, pinned [][]byte) bool {
	for _, p := range pinned {
		if !bytes.Contains(body, p) {
			return false
		}
	}
	return true
}

func (s *Server) compactWithSurvivalClasses(raw []byte, opts agent.CompactOptions, trace string) ([]byte, agent.CompactOutcome) {
	pages, pinned, ok := anthropicSurvivalPages(raw)
	if !ok {
		return agent.CompactAnthropicHistoryWithOptions(raw, opts)
	}
	_, retentionPresent, _ := anthropicRetentionMetadata(raw)
	annotated := pagesHaveRetention(pages)
	providerRaw := raw
	if retentionPresent {
		providerRaw = stripAnthropicRetention(raw)
	}
	plan := ctxplan.PlanEviction(pages, s.compactHistoryBudget)
	if plan.Refusal != "" {
		reason := plan.Refusal
		if reason == ctxplan.ReasonPinEvictRefused {
			reason = agent.CompactReasonPinEvictRefused
		}
		return providerRaw, agent.CompactOutcome{Reason: reason}
	}
	announce := func() {
		s.noteCompactionContract(trace, compactionContractFrom(pages, anthropicMessageElements(raw), plan))
	}
	if annotated {
		out, outcome, applied := compactAnthropicByPlan(providerRaw, plan, s.compactHistoryBudget)
		if !applied {
			return providerRaw, agent.CompactOutcome{Reason: agent.CompactReasonWindowNoDrop}
		}
		if outcome.Reason == agent.CompactReasonNone {
			announce()
		}
		return out, outcome
	}
	out, outcome := agent.CompactAnthropicHistoryWithOptions(providerRaw, opts)
	if outcome.Reason != agent.CompactReasonNone {
		return out, outcome
	}
	if pinnedPagesSurvive(out, pinned) {
		announce()
		return out, outcome
	}
	retry := opts
	retry.Budget = opts.Budget + plan.PinnedTokens
	if out2, outcome2 := agent.CompactAnthropicHistoryWithOptions(providerRaw, retry); outcome2.Reason == agent.CompactReasonNone && pinnedPagesSurvive(out2, pinned) {
		announce()
		return out2, outcome2
	}
	return providerRaw, agent.CompactOutcome{Reason: agent.CompactReasonPinEvictRefused}
}
