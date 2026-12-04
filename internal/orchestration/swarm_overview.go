package orchestration

import (
	"fmt"
	"net/url"
	"path/filepath"
	"sort"
	"strconv"
	"strings"
)

type SwarmPlanGoal struct {
	Title string `json:"title"`
	Line  string `json:"line"`
}

type SwarmPlanThread struct {
	ID    string   `json:"id"`
	Title string   `json:"title"`
	Goal  string   `json:"goal"`
	Tasks []string `json:"tasks"`
}

type SwarmPlan struct {
	Goal    SwarmPlanGoal     `json:"goal"`
	Tasks   map[string]string `json:"tasks,omitempty"`
	Threads []SwarmPlanThread `json:"threads"`
}

type SwarmOverviewPhase struct {
	Label string `json:"label"`
	Index int    `json:"index"`
	Total int    `json:"total"`
}

type SwarmOverviewRef struct {
	Seq        uint64 `json:"seq,omitempty"`
	Member     string `json:"member,omitempty"`
	Unverified bool   `json:"unverified,omitempty"`
}

type SwarmOverviewAction struct {
	Type   string `json:"type"`
	Target string `json:"target"`
	Label  string `json:"label"`
}

type SwarmOverviewAttention struct {
	ID       string                `json:"id"`
	Kind     string                `json:"kind"`
	Severity string                `json:"severity"`
	Title    string                `json:"title"`
	Why      string                `json:"why,omitempty"`
	Refs     []SwarmOverviewRef    `json:"refs,omitempty"`
	Actions  []SwarmOverviewAction `json:"actions,omitempty"`
	Uncited  bool                  `json:"uncited,omitempty"`
}

type SwarmOverviewWorkstream struct {
	ID      string                `json:"id"`
	Title   string                `json:"title"`
	Owners  []string              `json:"owners,omitempty"`
	State   string                `json:"state"`
	Note    string                `json:"note,omitempty"`
	Refs    []SwarmOverviewRef    `json:"refs,omitempty"`
	Actions []SwarmOverviewAction `json:"actions,omitempty"`
	Uncited bool                  `json:"uncited,omitempty"`
}

type SwarmOverviewNoteItem struct {
	ID      string             `json:"id"`
	Text    string             `json:"text"`
	Refs    []SwarmOverviewRef `json:"refs,omitempty"`
	Uncited bool               `json:"uncited,omitempty"`
}

type SwarmFeedbackAck struct {
	ThroughSeq uint64 `json:"through_seq,omitempty"`
	Text       string `json:"text,omitempty"`
}

type SwarmOverview struct {
	Version     int                       `json:"version,omitempty"`
	AsOfSeq     uint64                    `json:"as_of_seq,omitempty"`
	UpdatedAt   string                    `json:"updated_at,omitempty"`
	Headline    string                    `json:"headline,omitempty"`
	Phase       *SwarmOverviewPhase       `json:"phase,omitempty"`
	Attention   []SwarmOverviewAttention  `json:"attention,omitempty"`
	Workstreams []SwarmOverviewWorkstream `json:"workstreams,omitempty"`
	Milestones  []SwarmOverviewNoteItem   `json:"milestones,omitempty"`
	Risks       []SwarmOverviewNoteItem   `json:"risks,omitempty"`
	FeedbackAck *SwarmFeedbackAck         `json:"feedback_ack,omitempty"`
}

func ValidateSwarmPlan(plan SwarmPlan, s *SwarmState) error {
	if strings.TrimSpace(plan.Goal.Title) == "" || strings.TrimSpace(plan.Goal.Line) == "" {
		return fmt.Errorf("%w: plan goal title and line are required", ErrSwarmInvalidRequest)
	}
	if len(plan.Threads) < 1 || len(plan.Threads) > 6 {
		return fmt.Errorf("%w: plan must have 1..6 outcome threads (got %d)", ErrSwarmInvalidRequest, len(plan.Threads))
	}
	for i, th := range plan.Threads {
		if strings.TrimSpace(th.ID) == "" || strings.TrimSpace(th.Title) == "" {
			return fmt.Errorf("%w: thread %d missing id or title", ErrSwarmInvalidRequest, i)
		}
		if s != nil {
			for _, taskOwner := range th.Tasks {
				if s.memberIndex(taskOwner) < 0 {
					return fmt.Errorf("%w: thread %q references unknown member %q", ErrSwarmUnknownMember, th.ID, taskOwner)
				}
			}
		}
	}
	return nil
}

func clampString(s string, maxLen int) string {
	trimmed := strings.TrimSpace(s)
	if maxLen > 0 && len(trimmed) > maxLen {
		return trimmed[:maxLen]
	}
	return trimmed
}

func normalizeAttentionKind(k string) string {
	switch strings.ToLower(strings.TrimSpace(k)) {
	case "decision", "failure", "review", "stuck", "quota", "error", "fyi":
		return strings.ToLower(strings.TrimSpace(k))
	default:
		return "fyi"
	}
}

func normalizeAttentionSeverity(sev string) string {
	switch strings.ToLower(strings.TrimSpace(sev)) {
	case "high", "med", "low":
		return strings.ToLower(strings.TrimSpace(sev))
	default:
		return "low"
	}
}

func normalizeWorkstreamState(st string) string {
	switch strings.ToLower(strings.TrimSpace(st)) {
	case "queued", "active", "blocked", "review", "done", "failed":
		return strings.ToLower(strings.TrimSpace(st))
	default:
		return "queued"
	}
}

func attentionKindRank(k string) int {
	switch k {
	case "decision":
		return 0
	case "failure":
		return 1
	case "review":
		return 2
	case "stuck":
		return 3
	case "quota":
		return 4
	case "error":
		return 5
	default:
		return 6
	}
}

func attentionSeverityRank(sev string) int {
	switch sev {
	case "high":
		return 0
	case "med":
		return 1
	default:
		return 2
	}
}

func sanitizeRefs(refs []SwarmOverviewRef, s *SwarmState) ([]SwarmOverviewRef, bool) {
	if len(refs) == 0 {
		return nil, true
	}
	if len(refs) > 16 {
		refs = refs[:16]
	}
	out := make([]SwarmOverviewRef, 0, len(refs))
	for _, r := range refs {
		r.Member = clampString(r.Member, 64)
		r.Unverified = false
		if s != nil {
			if r.Seq > s.NextSeq {
				r.Unverified = true
			}
			if r.Member != "" && s.memberIndex(r.Member) < 0 {
				r.Unverified = true
			}
		}
		if r.Seq == 0 && r.Member == "" {
			r.Unverified = true
		}
		out = append(out, r)
	}
	return out, false
}

func isCanonicalSafeFileTarget(target string) bool {
	if target == "" || strings.ContainsRune(target, '\x00') || strings.ContainsRune(target, '%') {
		return false
	}
	if strings.ContainsRune(target, '\\') || !filepath.IsAbs(target) {
		return false
	}
	for _, seg := range strings.Split(target, "/") {
		if seg == "." || seg == ".." {
			return false
		}
	}
	return true
}

func sanitizeActions(actions []SwarmOverviewAction, s *SwarmState) []SwarmOverviewAction {
	if len(actions) == 0 {
		return nil
	}
	var out []SwarmOverviewAction
	for _, a := range actions {
		typ := strings.ToLower(strings.TrimSpace(a.Type))
		target := clampString(a.Target, 512)
		label := clampString(a.Label, 80)
		if target == "" {
			continue
		}
		switch typ {
		case "open_conv":
			if s != nil && s.memberIndex(target) < 0 {
				continue
			}
		case "board_post":
			seq, err := strconv.ParseUint(target, 10, 64)
			if err != nil || seq == 0 || (s != nil && seq > s.NextSeq) {
				continue
			}
		case "url":
			u, err := url.Parse(target)
			if err != nil || u.Scheme != "https" || u.Host == "" {
				continue
			}
		case "file":
			if !isCanonicalSafeFileTarget(target) {
				continue
			}
		default:
			continue
		}
		if label == "" {
			label = target
		}
		out = append(out, SwarmOverviewAction{Type: typ, Target: target, Label: label})
		if len(out) >= 8 {
			break
		}
	}
	return out
}

func SanitizeSwarmOverview(raw SwarmOverview, s *SwarmState) SwarmOverview {
	out := SwarmOverview{
		Version:   raw.Version,
		AsOfSeq:   raw.AsOfSeq,
		UpdatedAt: clampString(raw.UpdatedAt, 64),
		Headline:  clampString(raw.Headline, 200),
	}
	if s != nil && out.AsOfSeq > s.NextSeq {
		out.AsOfSeq = s.NextSeq
	}
	if raw.Phase != nil {
		out.Phase = &SwarmOverviewPhase{
			Label: clampString(raw.Phase.Label, 80),
			Index: raw.Phase.Index,
			Total: raw.Phase.Total,
		}
	}
	if raw.FeedbackAck != nil {
		ack := &SwarmFeedbackAck{
			ThroughSeq: raw.FeedbackAck.ThroughSeq,
			Text:       clampString(raw.FeedbackAck.Text, 240),
		}
		if s != nil && ack.ThroughSeq > s.NextSeq {
			ack.ThroughSeq = s.NextSeq
		}
		out.FeedbackAck = ack
	}

	attnLimit := len(raw.Attention)
	if attnLimit > 32 {
		attnLimit = 32
	}
	for i := 0; i < attnLimit; i++ {
		a := raw.Attention[i]
		refs, uncited := sanitizeRefs(a.Refs, s)
		out.Attention = append(out.Attention, SwarmOverviewAttention{
			ID:       clampString(a.ID, 64),
			Kind:     normalizeAttentionKind(a.Kind),
			Severity: normalizeAttentionSeverity(a.Severity),
			Title:    clampString(a.Title, 160),
			Why:      clampString(a.Why, 400),
			Refs:     refs,
			Actions:  sanitizeActions(a.Actions, s),
			Uncited:  uncited,
		})
	}
	sort.SliceStable(out.Attention, func(i, j int) bool {
		ki, kj := attentionKindRank(out.Attention[i].Kind), attentionKindRank(out.Attention[j].Kind)
		if ki != kj {
			return ki < kj
		}
		return attentionSeverityRank(out.Attention[i].Severity) < attentionSeverityRank(out.Attention[j].Severity)
	})

	wsLimit := len(raw.Workstreams)
	if wsLimit > 32 {
		wsLimit = 32
	}
	for i := 0; i < wsLimit; i++ {
		w := raw.Workstreams[i]
		refs, uncited := sanitizeRefs(w.Refs, s)
		var owners []string
		for _, o := range w.Owners {
			if c := clampString(o, 64); c != "" {
				owners = append(owners, c)
			}
		}
		out.Workstreams = append(out.Workstreams, SwarmOverviewWorkstream{
			ID:      clampString(w.ID, 64),
			Title:   clampString(w.Title, 160),
			Owners:  owners,
			State:   normalizeWorkstreamState(w.State),
			Note:    clampString(w.Note, 320),
			Refs:    refs,
			Actions: sanitizeActions(w.Actions, s),
			Uncited: uncited,
		})
	}

	sanitizeNotes := func(items []SwarmOverviewNoteItem) []SwarmOverviewNoteItem {
		limit := len(items)
		if limit > 32 {
			limit = 32
		}
		var res []SwarmOverviewNoteItem
		for i := 0; i < limit; i++ {
			refs, uncited := sanitizeRefs(items[i].Refs, s)
			res = append(res, SwarmOverviewNoteItem{
				ID:      clampString(items[i].ID, 64),
				Text:    clampString(items[i].Text, 240),
				Refs:    refs,
				Uncited: uncited,
			})
		}
		return res
	}
	out.Milestones = sanitizeNotes(raw.Milestones)
	out.Risks = sanitizeNotes(raw.Risks)
	return out
}
