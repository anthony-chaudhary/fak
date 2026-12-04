package harnessweb

import (
	"fmt"
	"sort"
	"strings"
	"time"
	"unicode"

	"github.com/anthony-chaudhary/fak/pkg/harnesskit"
)

const defaultPersonalityID = "default"

type Personality struct {
	ID           string             `json:"id"`
	Name         string             `json:"name"`
	Role         string             `json:"role,omitempty"`
	Instructions string             `json:"instructions,omitempty"`
	CreatedAt    time.Time          `json:"created_at"`
	UpdatedAt    time.Time          `json:"updated_at"`
	Entries      []PersonalityEntry `json:"entries"`
}

type PersonalityEntry struct {
	ID        string              `json:"id"`
	RunID     string              `json:"run_id,omitempty"`
	Prompt    string              `json:"prompt"`
	Status    string              `json:"status"`
	Headline  string              `json:"headline"`
	Body      string              `json:"body,omitempty"`
	Artifacts []PresentedArtifact `json:"artifacts,omitempty"`
	Approval  *PresentedApproval  `json:"approval,omitempty"`
	ErrorText string              `json:"error_text,omitempty"`
	CreatedAt time.Time           `json:"created_at"`
	UpdatedAt time.Time           `json:"updated_at"`
}

type PresentedArtifact struct {
	Label string `json:"label"`
	Kind  string `json:"kind,omitempty"`
}

type PresentedApproval struct {
	ApprovalID  string `json:"approval_id"`
	Question    string `json:"question"`
	Consequence string `json:"consequence,omitempty"`
	Resolved    bool   `json:"resolved"`
	Decision    string `json:"decision,omitempty"`
}

func defaultPersonalities() map[string]*Personality {
	now := time.Now().UTC()
	return map[string]*Personality{
		defaultPersonalityID: {
			ID:        defaultPersonalityID,
			Name:      "fak",
			Role:      "Continuous workspace",
			CreatedAt: now,
			UpdatedAt: now,
			Entries:   []PersonalityEntry{},
		},
	}
}

func distillRunEvents(runID, prompt string, events []harnesskit.Envelope, now time.Time) PersonalityEntry {
	entryID := runID
	if entryID == "" {
		entryID = fmt.Sprintf("entry-%d", now.UnixNano())
	}
	entry := PersonalityEntry{
		ID:        entryID,
		RunID:     runID,
		Prompt:    prompt,
		Status:    "done",
		CreatedAt: now,
		UpdatedAt: now,
	}

	var completedText string
	var deltaText strings.Builder
	var hasRunStarted bool
	var hasRunCompleted bool
	var hasError bool
	var approval *PresentedApproval

	for _, ev := range events {
		switch ev.Type {
		case harnesskit.EventRunStarted:
			hasRunStarted = true
		case harnesskit.EventRunCompleted:
			hasRunCompleted = true
			var p harnesskit.RunPayload
			if err := ev.DecodePayload(&p); err == nil && p.Status == "failed" {
				hasError = true
			}
		case harnesskit.EventMessageDelta:
			var p harnesskit.MessagePayload
			if err := ev.DecodePayload(&p); err == nil {
				if p.Role == "" || p.Role == "assistant" {
					deltaText.WriteString(p.Text)
				}
			}
		case harnesskit.EventMessageCompleted:
			var p harnesskit.MessagePayload
			if err := ev.DecodePayload(&p); err == nil {
				if (p.Role == "" || p.Role == "assistant") && strings.TrimSpace(p.Text) != "" {
					completedText = p.Text
				}
			}
		case harnesskit.EventArtifactPublished:
			var p harnesskit.ArtifactPayload
			if err := ev.DecodePayload(&p); err == nil {
				if p.URI != "memory://selfcheck-receipt" && !strings.EqualFold(strings.TrimSpace(p.Name), "Offline receipt") {
					entry.Artifacts = append(entry.Artifacts, distillArtifact(p))
				}
			}
		case harnesskit.EventApprovalRequested:
			var p harnesskit.ApprovalPayload
			if err := ev.DecodePayload(&p); err == nil {
				question := strings.TrimSpace(p.Prompt)
				if question == "" {
					question = "Action needs your approval"
				}
				consequence := strings.TrimSpace(p.Consequence)
				if consequence == "" {
					consequence = strings.TrimSpace(p.Scope)
				}
				approval = &PresentedApproval{
					ApprovalID:  p.ApprovalID,
					Question:    question,
					Consequence: consequence,
					Resolved:    false,
				}
			}
		case harnesskit.EventApprovalResolved:
			var p harnesskit.ApprovalPayload
			if err := ev.DecodePayload(&p); err == nil {
				if approval == nil {
					approval = &PresentedApproval{
						ApprovalID: p.ApprovalID,
						Question:   "Action needs your approval",
					}
				}
				if approval.Consequence == "" && strings.TrimSpace(p.Scope) != "" {
					approval.Consequence = strings.TrimSpace(p.Scope)
				}
				approval.Resolved = true
				approval.Decision = p.Status
			}
		case harnesskit.EventError:
			hasError = true
			var p harnesskit.ErrorPayload
			if err := ev.DecodePayload(&p); err == nil {
				entry.ErrorText = distillErrorText(p)
			}
		}
	}

	switch {
	case hasError:
		entry.Status = "failed"
		if entry.ErrorText == "" {
			entry.ErrorText = "Could not complete this request."
		}
	case approval != nil && !approval.Resolved:
		entry.Status = "needs_attention"
	case hasRunStarted && !hasRunCompleted:
		entry.Status = "working"
	default:
		entry.Status = "done"
	}
	entry.Approval = approval

	rawMsg := strings.TrimSpace(completedText)
	if rawMsg == "" {
		rawMsg = strings.TrimSpace(deltaText.String())
	}
	stripped := stripOfflineReplyPrefix(rawMsg)
	if len(rawMsg) >= len("offline reply: ") && strings.EqualFold(rawMsg[:len("offline reply: ")], "offline reply: ") && strings.EqualFold(stripped, strings.TrimSpace(prompt)) {
		entry.Headline = "Not connected yet"
		entry.Body = "Your request was saved here. Start the local service to run it live."
		return entry
	}
	msg := sanitizePresentedText(stripped)

	entry.Headline, entry.Body = splitHeadlineAndBody(msg, entry.Status)
	return entry
}

func stripOfflineReplyPrefix(s string) string {
	const prefix = "offline reply: "
	if len(s) >= len(prefix) && strings.EqualFold(s[:len(prefix)], prefix) {
		return strings.TrimSpace(s[len(prefix):])
	}
	return s
}

func sanitizePresentedText(s string) string {
	replacements := []string{
		string(harnesskit.EventRunStarted),
		string(harnesskit.EventRunCompleted),
		string(harnesskit.EventMessageStarted),
		string(harnesskit.EventMessageDelta),
		string(harnesskit.EventMessageCompleted),
		string(harnesskit.EventUIBlock),
		string(harnesskit.EventToolStarted),
		string(harnesskit.EventToolCompleted),
		string(harnesskit.EventPlanUpdated),
		string(harnesskit.EventApprovalRequested),
		string(harnesskit.EventApprovalResolved),
		string(harnesskit.EventArtifactPublished),
		string(harnesskit.EventRunCanceled),
		string(harnesskit.EventCheckpoint),
		"OFFLINE_DEMO_FAILURE",
		"LIVE_FAK_ERROR",
	}
	out := s
	for _, token := range replacements {
		out = strings.ReplaceAll(out, token, "")
	}
	return strings.TrimSpace(out)
}

func splitHeadlineAndBody(msg, status string) (string, string) {
	if msg == "" {
		switch status {
		case "needs_attention":
			return "Needs your approval", ""
		case "failed":
			return "Could not complete", ""
		case "working":
			return "Working...", ""
		default:
			return "Completed", ""
		}
	}

	splitIdx := -1
	includePunct := false
	if nl := strings.IndexByte(msg, '\n'); nl >= 0 {
		splitIdx = nl
	}
	for i := 0; i < len(msg); i++ {
		if splitIdx >= 0 && i >= splitIdx {
			break
		}
		c := msg[i]
		if c == '.' || c == '!' || c == '?' {
			if i+1 == len(msg) || msg[i+1] == ' ' || msg[i+1] == '\n' || msg[i+1] == '\t' {
				splitIdx = i
				includePunct = true
				break
			}
		}
	}

	var headline, body string
	if splitIdx >= 0 {
		end := splitIdx
		if includePunct {
			end++
		}
		headline = strings.TrimSpace(msg[:end])
		body = strings.TrimSpace(msg[end:])
	} else {
		headline = msg
	}

	runes := []rune(headline)
	if len(runes) > 140 {
		cut := 137
		for cut > 80 && !unicode.IsSpace(runes[cut]) {
			cut--
		}
		if cut <= 80 {
			cut = 137
		}
		headline = strings.TrimSpace(string(runes[:cut])) + "..."
		if body == "" {
			body = msg
		}
	}
	if body == headline {
		body = ""
	}
	return headline, body
}

func distillArtifact(p harnesskit.ArtifactPayload) PresentedArtifact {
	lowerName := strings.ToLower(strings.TrimSpace(p.Name))
	lowerURI := strings.ToLower(strings.TrimSpace(p.URI))

	kind := "artifact"
	fallbackLabel := "Updated files"
	if p.MediaType == "text/x-diff" || strings.Contains(lowerName, "patch") || strings.Contains(lowerName, "diff") {
		kind = "diff"
		fallbackLabel = "Updated files"
	} else if strings.Contains(lowerName, "receipt") || strings.Contains(lowerURI, "receipt") {
		kind = "receipt"
		fallbackLabel = "Receipt"
	}

	label := strings.TrimSpace(p.Name)
	if label == "" || strings.HasPrefix(strings.ToLower(label), "memory://") || strings.HasPrefix(strings.ToLower(label), "fak-native://") {
		label = fallbackLabel
	}
	return PresentedArtifact{Label: label, Kind: kind}
}

func distillErrorText(p harnesskit.ErrorPayload) string {
	switch strings.TrimSpace(p.Code) {
	case "OFFLINE_DEMO_FAILURE":
		return "Could not complete this request in offline mode; no action was taken."
	case "LIVE_FAK_ERROR":
		return "The workspace could not complete this request right now. Please try again."
	}
	msg := sanitizePresentedText(p.Message)
	if msg == "" {
		return "Could not complete this request."
	}
	return msg
}

func (s *store) ensureDefaultPersonalityLocked(now time.Time) {
	if s.personalities == nil {
		s.personalities = make(map[string]*Personality)
	}
	if s.personalities[defaultPersonalityID] == nil {
		s.personalities[defaultPersonalityID] = &Personality{
			ID:        defaultPersonalityID,
			Name:      "fak",
			Role:      "Continuous workspace",
			CreatedAt: now,
			UpdatedAt: now,
			Entries:   []PersonalityEntry{},
		}
	} else if s.personalities[defaultPersonalityID].Entries == nil {
		s.personalities[defaultPersonalityID].Entries = []PersonalityEntry{}
	}
	for _, id := range s.personalityOrder {
		if id == defaultPersonalityID {
			return
		}
	}
	s.personalityOrder = append([]string{defaultPersonalityID}, s.personalityOrder...)
}

func clonePersonality(p *Personality) Personality {
	cp := *p
	cp.Entries = make([]PersonalityEntry, len(p.Entries))
	for i, e := range p.Entries {
		if len(e.Artifacts) > 0 {
			arts := make([]PresentedArtifact, len(e.Artifacts))
			copy(arts, e.Artifacts)
			e.Artifacts = arts
		}
		if e.Approval != nil {
			app := *e.Approval
			e.Approval = &app
		}
		cp.Entries[i] = e
	}
	return cp
}

func (s *store) listPersonalities() []Personality {
	s.mu.RLock()
	defer s.mu.RUnlock()

	if len(s.personalities) == 0 || s.personalities[defaultPersonalityID] == nil {
		def := defaultPersonalities()[defaultPersonalityID]
		out := []Personality{clonePersonality(def)}
		var others []*Personality
		for id, p := range s.personalities {
			if id != defaultPersonalityID && p != nil {
				others = append(others, p)
			}
		}
		sort.Slice(others, func(i, j int) bool {
			if !others[i].UpdatedAt.Equal(others[j].UpdatedAt) {
				return others[i].UpdatedAt.After(others[j].UpdatedAt)
			}
			return others[i].ID < others[j].ID
		})
		for _, p := range others {
			out = append(out, clonePersonality(p))
		}
		return out
	}

	out := make([]Personality, 0, len(s.personalities))
	out = append(out, clonePersonality(s.personalities[defaultPersonalityID]))
	var others []*Personality
	for id, p := range s.personalities {
		if id != defaultPersonalityID && p != nil {
			others = append(others, p)
		}
	}
	sort.Slice(others, func(i, j int) bool {
		if !others[i].UpdatedAt.Equal(others[j].UpdatedAt) {
			return others[i].UpdatedAt.After(others[j].UpdatedAt)
		}
		return others[i].ID < others[j].ID
	})
	for _, p := range others {
		out = append(out, clonePersonality(p))
	}
	return out
}

func (s *store) getPersonality(id string) (Personality, bool) {
	s.mu.RLock()
	defer s.mu.RUnlock()

	target := strings.TrimSpace(id)
	if target == "" {
		target = defaultPersonalityID
	}
	p := s.personalities[target]
	if p == nil {
		if target == defaultPersonalityID {
			return clonePersonality(defaultPersonalities()[defaultPersonalityID]), true
		}
		return Personality{}, false
	}
	return clonePersonality(p), true
}

func slugifyPersonalityID(name string) string {
	var b strings.Builder
	prevDash := false
	for _, r := range strings.ToLower(strings.TrimSpace(name)) {
		if (r >= 'a' && r <= 'z') || (r >= '0' && r <= '9') {
			b.WriteRune(r)
			prevDash = false
		} else if !prevDash && b.Len() > 0 {
			b.WriteByte('-')
			prevDash = true
		}
	}
	slug := strings.Trim(b.String(), "-")
	if slug == "" {
		return "personality"
	}
	return slug
}

func (s *store) upsertPersonality(id, name, role, instructions string) (Personality, error) {
	trimmedName := strings.TrimSpace(name)
	if trimmedName == "" {
		return Personality{}, fmt.Errorf("personality name is required")
	}
	trimmedRole := strings.TrimSpace(role)
	trimmedInstructions := strings.TrimSpace(instructions)
	trimmedID := strings.TrimSpace(id)

	s.mu.Lock()
	defer s.mu.Unlock()
	now := time.Now().UTC()
	s.ensureDefaultPersonalityLocked(now)

	if trimmedID == "" {
		base := slugifyPersonalityID(trimmedName)
		trimmedID = base
		for n := 2; s.personalities[trimmedID] != nil; n++ {
			trimmedID = fmt.Sprintf("%s-%d", base, n)
		}
	}

	if existing := s.personalities[trimmedID]; existing != nil {
		existing.Name = trimmedName
		existing.Role = trimmedRole
		existing.Instructions = trimmedInstructions
		existing.UpdatedAt = now
		_ = s.saveLocked()
		return clonePersonality(existing), nil
	}

	created := &Personality{
		ID:           trimmedID,
		Name:         trimmedName,
		Role:         trimmedRole,
		Instructions: trimmedInstructions,
		CreatedAt:    now,
		UpdatedAt:    now,
		Entries:      []PersonalityEntry{},
	}
	s.personalities[trimmedID] = created
	s.personalityOrder = append(s.personalityOrder, trimmedID)
	_ = s.saveLocked()
	return clonePersonality(created), nil
}

func (s *store) recordPersonalityTurn(personalityID, runID, prompt string, events []harnesskit.Envelope) PersonalityEntry {
	s.mu.Lock()
	defer s.mu.Unlock()
	now := time.Now().UTC()
	s.ensureDefaultPersonalityLocked(now)

	targetID := strings.TrimSpace(personalityID)
	p := s.personalities[targetID]
	if p == nil {
		p = s.personalities[defaultPersonalityID]
	}

	entry := distillRunEvents(runID, prompt, events, now)
	updatedExisting := false
	if runID != "" {
		for i := range p.Entries {
			if p.Entries[i].RunID == runID {
				entry.ID = p.Entries[i].ID
				entry.CreatedAt = p.Entries[i].CreatedAt
				p.Entries[i] = entry
				updatedExisting = true
				break
			}
		}
	}
	if !updatedExisting {
		p.Entries = append(p.Entries, entry)
	}
	p.UpdatedAt = now
	_ = s.saveLocked()
	return entry
}

func (s *store) refreshPersonalityEntry(runID string) {
	if strings.TrimSpace(runID) == "" {
		return
	}
	s.mu.Lock()
	defer s.mu.Unlock()

	state := s.runs[runID]
	if state == nil {
		return
	}
	now := time.Now().UTC()
	changed := false
	for _, p := range s.personalities {
		if p == nil {
			continue
		}
		for i := range p.Entries {
			if p.Entries[i].RunID == runID {
				updated := distillRunEvents(runID, p.Entries[i].Prompt, state.events, now)
				updated.ID = p.Entries[i].ID
				updated.CreatedAt = p.Entries[i].CreatedAt
				p.Entries[i] = updated
				p.UpdatedAt = now
				changed = true
			}
		}
	}
	if changed {
		_ = s.saveLocked()
	}
}
