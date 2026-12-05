package agent

import (
	"context"
	"encoding/json"
	"math"
	"sort"
	"strings"
	"unicode"
)

const (
	defaultToolSearchLimit = 10
	maxToolSearchLimit     = 50
	toolSearchRRFK         = 60.0
	toolSearchBM25K1       = 1.2
	toolSearchBM25B        = 0.75
)

type ToolSearchCandidate struct {
	Def         ToolDef
	Category    string
	Tags        []string
	Summary     string
	Active      bool
	ReadOnly    bool
	SchemaBytes int
}

type ToolSearchRequest struct {
	Query       string
	Category    string
	DetailLevel string
	Limit       int
	Promote     bool
}

type ToolCategorySummary struct {
	Category    string   `json:"category"`
	Count       int      `json:"count"`
	ActiveCount int      `json:"active_count"`
	SampleTools []string `json:"sample_tools"`
}

type ToolSearchResultItem struct {
	Name        string          `json:"name"`
	Category    string          `json:"category,omitempty"`
	Active      bool            `json:"active,omitempty"`
	Description string          `json:"description,omitempty"`
	InputSchema json.RawMessage `json:"inputSchema,omitempty"`
	Parameters  json.RawMessage `json:"parameters,omitempty"`
	Score       float64         `json:"score,omitempty"`
}

type ToolSearchResponse struct {
	Tools       []ToolSearchResultItem `json:"tools,omitempty"`
	Categories  []ToolCategorySummary  `json:"categories,omitempty"`
	Total       int                    `json:"total"`
	Returned    int                    `json:"returned"`
	DetailLevel string                 `json:"detail_level"`
	Promoted    []string               `json:"promoted,omitempty"`
}

type progressiveSearchSurface interface {
	IsActive(name string) bool
	Promote(names ...string) (promoted []string, unknown []string)
	SearchCandidates() []ToolSearchCandidate
}

var progressiveSearchSurfaceHook func(context.Context) progressiveSearchSurface

func normalizeToolSearchDetailLevel(raw string) (string, bool) {
	level := strings.ToLower(strings.TrimSpace(raw))
	if level == "" {
		return "description", true
	}
	switch level {
	case "categories", "name", "stub", "description", "full":
		return level, true
	default:
		return "", false
	}
}

func normalizeToolSearchLimit(limit int) int {
	if limit <= 0 {
		return defaultToolSearchLimit
	}
	if limit > maxToolSearchLimit {
		return maxToolSearchLimit
	}
	return limit
}

// RankToolCandidates ranks tool candidates using exact, prefix, and BM25 TF-IDF signals fused via RRF (k=60).
func RankToolCandidates(candidates []ToolSearchCandidate, req ToolSearchRequest) ToolSearchResponse {
	level, ok := normalizeToolSearchDetailLevel(req.DetailLevel)
	if !ok {
		level = "description"
	}
	limit := normalizeToolSearchLimit(req.Limit)
	query := strings.TrimSpace(req.Query)
	catFilter := strings.TrimSpace(req.Category)

	filtered := make([]ToolSearchCandidate, 0, len(candidates))
	for _, c := range candidates {
		if c.Def.Function.Name == "" {
			continue
		}
		if catFilter != "" && !strings.EqualFold(inferCandidateCategory(c), catFilter) {
			continue
		}
		filtered = append(filtered, c)
	}

	if level == "categories" {
		return rankCategoryRollup(filtered, query, limit)
	}

	ranked := rankCandidateList(filtered, query)
	total := len(ranked)
	if len(ranked) > limit {
		ranked = ranked[:limit]
	}

	items := make([]ToolSearchResultItem, 0, len(ranked))
	for _, r := range ranked {
		items = append(items, formatToolSearchItem(r.candidate, r.score, level))
	}

	return ToolSearchResponse{
		Tools:       items,
		Total:       total,
		Returned:    len(items),
		DetailLevel: level,
	}
}

type scoredToolCandidate struct {
	candidate ToolSearchCandidate
	score     float64
}

func rankCategoryRollup(candidates []ToolSearchCandidate, query string, limit int) ToolSearchResponse {
	pool := candidates
	if query != "" {
		ranked := rankCandidateList(candidates, query)
		pool = make([]ToolSearchCandidate, 0, len(ranked))
		for _, r := range ranked {
			pool = append(pool, r.candidate)
		}
	}

	type catAgg struct {
		count  int
		active int
		names  []string
	}
	byCat := make(map[string]*catAgg)
	for _, c := range pool {
		cat := inferCandidateCategory(c)
		agg, ok := byCat[cat]
		if !ok {
			agg = &catAgg{}
			byCat[cat] = agg
		}
		agg.count++
		if c.Active {
			agg.active++
		}
		agg.names = append(agg.names, c.Def.Function.Name)
	}

	cats := make([]string, 0, len(byCat))
	for cat := range byCat {
		cats = append(cats, cat)
	}
	sort.Strings(cats)

	total := len(cats)
	if len(cats) > limit {
		cats = cats[:limit]
	}

	summaries := make([]ToolCategorySummary, 0, len(cats))
	for _, cat := range cats {
		agg := byCat[cat]
		sort.Strings(agg.names)
		samples := agg.names
		if len(samples) > 5 {
			samples = samples[:5]
		}
		summaries = append(summaries, ToolCategorySummary{
			Category:    cat,
			Count:       agg.count,
			ActiveCount: agg.active,
			SampleTools: append([]string(nil), samples...),
		})
	}

	return ToolSearchResponse{
		Categories:  summaries,
		Total:       total,
		Returned:    len(summaries),
		DetailLevel: "categories",
	}
}

func rankCandidateList(candidates []ToolSearchCandidate, query string) []scoredToolCandidate {
	if query == "" {
		out := make([]scoredToolCandidate, 0, len(candidates))
		for _, c := range candidates {
			out = append(out, scoredToolCandidate{candidate: c})
		}
		sort.Slice(out, func(i, j int) bool {
			return out[i].candidate.Def.Function.Name < out[j].candidate.Def.Function.Name
		})
		return out
	}

	lq := strings.ToLower(query)
	qTokens := tokenizeToolSearchText(query)

	var exactList []int
	var prefixList []int
	for i, c := range candidates {
		nameLower := strings.ToLower(c.Def.Function.Name)
		normLower := strings.ToLower(normalizeMCPTool(c.Def.Function.Name))
		if nameLower == lq || normLower == lq {
			exactList = append(exactList, i)
		}
		if strings.HasPrefix(nameLower, lq) || strings.HasPrefix(normLower, lq) {
			prefixList = append(prefixList, i)
		}
	}

	sort.Slice(exactList, func(i, j int) bool {
		return candidates[exactList[i]].Def.Function.Name < candidates[exactList[j]].Def.Function.Name
	})
	sort.Slice(prefixList, func(i, j int) bool {
		ni := candidates[prefixList[i]].Def.Function.Name
		nj := candidates[prefixList[j]].Def.Function.Name
		if len(ni) != len(nj) {
			return len(ni) < len(nj)
		}
		return ni < nj
	})

	bm25Scores := scoreBM25Candidates(candidates, qTokens, lq)
	var bm25List []int
	for i, s := range bm25Scores {
		if s > 0 {
			bm25List = append(bm25List, i)
		}
	}
	sort.Slice(bm25List, func(i, j int) bool {
		si, sj := bm25Scores[bm25List[i]], bm25Scores[bm25List[j]]
		if si != sj {
			return si > sj
		}
		return candidates[bm25List[i]].Def.Function.Name < candidates[bm25List[j]].Def.Function.Name
	})

	rrf := make(map[int]float64)
	for rank, idx := range exactList {
		rrf[idx] += 1.0 / (toolSearchRRFK + float64(rank) + 1.0)
	}
	for rank, idx := range prefixList {
		rrf[idx] += 1.0 / (toolSearchRRFK + float64(rank) + 1.0)
	}
	for rank, idx := range bm25List {
		rrf[idx] += 1.0 / (toolSearchRRFK + float64(rank) + 1.0)
	}

	out := make([]scoredToolCandidate, 0, len(rrf))
	for idx, score := range rrf {
		out = append(out, scoredToolCandidate{
			candidate: candidates[idx],
			score:     score,
		})
	}
	sort.Slice(out, func(i, j int) bool {
		if out[i].score != out[j].score {
			return out[i].score > out[j].score
		}
		return out[i].candidate.Def.Function.Name < out[j].candidate.Def.Function.Name
	})
	return out
}

func scoreBM25Candidates(candidates []ToolSearchCandidate, qTokens []string, lq string) []float64 {
	n := len(candidates)
	scores := make([]float64, n)
	if n == 0 {
		return scores
	}

	docs := make([]map[string]float64, n)
	docLens := make([]float64, n)
	df := make(map[string]int)
	var totalLen float64

	for i, c := range candidates {
		tf := buildCandidateTermFreq(c)
		docs[i] = tf
		var dl float64
		for tok, freq := range tf {
			dl += freq
			if freq > 0 {
				df[tok]++
			}
		}
		docLens[i] = dl
		totalLen += dl
	}
	avgDL := totalLen / float64(n)
	if avgDL == 0 {
		avgDL = 1
	}

	for i, c := range candidates {
		var s float64
		dl := docLens[i]
		tfMap := docs[i]
		for _, tok := range qTokens {
			tf := tfMap[tok]
			if tf == 0 {
				continue
			}
			dft := float64(df[tok])
			idf := math.Log(1.0 + (float64(n)-dft+0.5)/(dft+0.5))
			num := tf * (toolSearchBM25K1 + 1.0)
			den := tf + toolSearchBM25K1*(1.0-toolSearchBM25B+toolSearchBM25B*(dl/avgDL))
			s += idf * (num / den)
		}
		if s == 0 && lq != "" {
			if strings.Contains(strings.ToLower(c.Def.Function.Name), lq) ||
				strings.Contains(strings.ToLower(c.Def.Function.Description), lq) ||
				strings.Contains(strings.ToLower(string(c.Def.Function.Parameters)), lq) {
				s = 0.01
			}
		}
		scores[i] = s
	}
	return scores
}

func buildCandidateTermFreq(c ToolSearchCandidate) map[string]float64 {
	tf := make(map[string]float64)
	addWeighted := func(text string, weight float64) {
		for _, tok := range tokenizeToolSearchText(text) {
			tf[tok] += weight
		}
	}
	addWeighted(c.Def.Function.Name, 3.0)
	addWeighted(inferCandidateCategory(c), 2.0)
	for _, tag := range c.Tags {
		addWeighted(tag, 2.0)
	}
	addWeighted(c.Summary, 1.5)
	addWeighted(c.Def.Function.Description, 1.0)
	for _, prop := range extractSchemaPropertyNames(c.Def.Function.Parameters) {
		addWeighted(prop, 2.0)
	}
	return tf
}

func extractSchemaPropertyNames(schema json.RawMessage) []string {
	if len(schema) == 0 {
		return nil
	}
	var parsed struct {
		Properties map[string]json.RawMessage `json:"properties"`
	}
	if err := json.Unmarshal(schema, &parsed); err != nil || len(parsed.Properties) == 0 {
		return nil
	}
	names := make([]string, 0, len(parsed.Properties))
	for k := range parsed.Properties {
		names = append(names, k)
	}
	sort.Strings(names)
	return names
}

func tokenizeToolSearchText(s string) []string {
	if s == "" {
		return nil
	}
	var tokens []string
	var cur []rune
	flush := func() {
		if len(cur) > 0 {
			tokens = append(tokens, strings.ToLower(string(cur)))
			cur = cur[:0]
		}
	}
	runes := []rune(s)
	for i, r := range runes {
		if !unicode.IsLetter(r) && !unicode.IsDigit(r) {
			flush()
			continue
		}
		if i > 0 && unicode.IsUpper(r) && unicode.IsLower(runes[i-1]) {
			flush()
		}
		cur = append(cur, r)
	}
	flush()
	return tokens
}

func formatToolSearchItem(c ToolSearchCandidate, score float64, level string) ToolSearchResultItem {
	item := ToolSearchResultItem{
		Name:     c.Def.Function.Name,
		Category: inferCandidateCategory(c),
		Active:   c.Active,
		Score:    score,
	}
	switch level {
	case "name":
		return item
	case "stub":
		item.Description = slimStubDescription(c.Def.Function.Description)
		item.Parameters = slimStubParameters(c.Def.Function.Parameters)
	case "description":
		item.Description = c.Def.Function.Description
	case "full":
		item.Description = c.Def.Function.Description
		if len(c.Def.Function.Parameters) > 0 && json.Valid(c.Def.Function.Parameters) {
			item.InputSchema = c.Def.Function.Parameters
			item.Parameters = c.Def.Function.Parameters
		}
	}
	return item
}

func inferCandidateCategory(c ToolSearchCandidate) string {
	if cat := strings.TrimSpace(c.Category); cat != "" {
		return strings.ToLower(cat)
	}
	name := strings.ToLower(normalizeMCPTool(c.Def.Function.Name))
	switch {
	case strings.HasPrefix(name, "fak_"):
		return "kernel"
	case strings.HasPrefix(name, "sandbox_"):
		return "sandbox"
	case strings.HasPrefix(name, "todo_"):
		return "todo"
	case strings.HasPrefix(name, "task_"):
		return "task"
	case strings.HasPrefix(name, "git_"):
		return "git"
	case name == "read" || name == "write" || name == "edit" || name == "grep" || name == "glob" ||
		strings.Contains(name, "file") || strings.Contains(name, "code"):
		return "code"
	case name == "bash" || name == "exec" || name == "shell" || strings.HasPrefix(name, "sys_"):
		return "system"
	default:
		return "general"
	}
}

func candidatesFromToolDefs(defs []ToolDef) []ToolSearchCandidate {
	out := make([]ToolSearchCandidate, 0, len(defs))
	for _, d := range defs {
		out = append(out, ToolSearchCandidate{
			Def:         d,
			SchemaBytes: len(d.Function.Parameters),
		})
	}
	return out
}
