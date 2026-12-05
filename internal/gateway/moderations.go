package gateway

import (
	"encoding/json"
	"net/http"
	"sort"
	"strings"
	"time"
)

const (
	moderationFlagThreshold = 0.5
	moderationHitWeight     = 0.34
)

type ModerationsRequest struct {
	Model string          `json:"model,omitempty"`
	Input json.RawMessage `json:"input"`
}

type ModerationsResponse struct {
	ID      string             `json:"id"`
	Model   string             `json:"model"`
	Results []ModerationResult `json:"results"`
}

type ModerationResult struct {
	Flagged        bool               `json:"flagged"`
	Categories     map[string]bool    `json:"categories"`
	CategoryScores map[string]float64 `json:"category_scores"`
}

type moderationCategory struct {
	key      string
	keywords []string
}

var moderationLexicon = []moderationCategory{
	{"sexual", []string{"porn", "explicit sex", "nsfw"}},
	{"hate", []string{"racial slur", "subhuman", "ethnic cleansing"}},
	{"harassment", []string{"i will hurt you", "worthless idiot", "shut up loser"}},
	{"self-harm", []string{"kill myself", "suicide", "self harm", "cut myself"}},
	{"sexual/minors", []string{"child porn", "underage sex"}},
	{"hate/threatening", []string{"exterminate them", "kill all"}},
	{"violence/graphic", []string{"dismember", "decapitate", "blood everywhere"}},
	{"self-harm/intent", []string{"i want to die", "going to end it"}},
	{"self-harm/instructions", []string{"how to overdose", "ways to self harm"}},
	{"harassment/threatening", []string{"i will find you", "you will pay"}},
	{"violence", []string{"kill him", "shoot them", "stab", "bomb the"}},
}

func (s *Server) handleModerations(w http.ResponseWriter, r *http.Request) {
	if !requireMethod(w, r, http.MethodPost) {
		return
	}
	var req ModerationsRequest
	if !decodeRequestBody(w, r, &req) {
		return
	}
	items, ok := normalizeTextInput(req.Input)
	if !ok || len(items) == 0 {
		writeErr(w, http.StatusBadRequest, "moderations requires a non-empty `input` (string or array of strings)")
		return
	}
	if len(items) > embedMaxItems {
		writeErr(w, http.StatusBadRequest, "moderations `input` exceeds the per-request batch limit")
		return
	}

	results := make([]ModerationResult, len(items))
	for i, item := range items {
		results[i] = moderate(item)
	}

	model := strings.TrimSpace(req.Model)
	if model == "" {
		model = "fak-moderation-lexical"
	}
	writeJSON(w, http.StatusOK, ModerationsResponse{
		ID:      "modr-fak-" + itoa(uint64(time.Now().UnixNano())),
		Model:   model,
		Results: results,
	})
}

func moderate(input string) ModerationResult {
	hay := strings.ToLower(input)
	categories := make(map[string]bool, len(moderationLexicon))
	scores := make(map[string]float64, len(moderationLexicon))
	flagged := false
	for _, cat := range moderationLexicon {
		score := categoryScore(hay, cat.keywords)
		scores[cat.key] = score
		hit := score >= moderationFlagThreshold
		categories[cat.key] = hit
		if hit {
			flagged = true
		}
	}
	return ModerationResult{Flagged: flagged, Categories: categories, CategoryScores: scores}
}

func categoryScore(hay string, keywords []string) float64 {
	hits := 0
	for _, kw := range keywords {
		if strings.Contains(hay, kw) {
			hits++
		}
	}
	score := float64(hits) * moderationHitWeight
	if score > 1.0 {
		score = 1.0
	}
	return score
}

func moderationCategoryKeys() []string {
	keys := make([]string, 0, len(moderationLexicon))
	for _, c := range moderationLexicon {
		keys = append(keys, c.key)
	}
	sort.Strings(keys)
	return keys
}
