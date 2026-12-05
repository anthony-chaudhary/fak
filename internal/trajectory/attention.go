package trajectory

import (
	"bufio"
	"encoding/json"
	"fmt"
	"io"
	"math"
	"sort"
	"strings"
)

const AttentionSchema = "fak-trajectory-attention/1"

type AttentionOptions struct {
	Baseline          []AuditTranscriptRow
	BaselineIntegrity map[string][]IntegrityFinding
	Top               int
	BudgetMinutes     float64
}

type NovelTermHit struct {
	Term          string  `json:"term"`
	IDF           float64 `json:"idf"`
	CorpusDF      int     `json:"corpus_df"`
	BaselineDF    int     `json:"baseline_df"`
	IsBaselineOOV bool    `json:"is_baseline_oov"`
}

type ThreadAttentionScore struct {
	SessionID            string         `json:"session_id"`
	Source               string         `json:"source"`
	SourcePath           string         `json:"source_path"`
	Score                float64        `json:"score"`
	Basis                string         `json:"basis"`
	SurpriseBits         float64        `json:"surprise_bits"`
	SurpriseScore        float64        `json:"surprise_score"`
	ConfusionScore       float64        `json:"confusion_score"`
	DissonanceScore      float64        `json:"dissonance_score"`
	NovelTermScore       float64        `json:"novel_term_score"`
	NovelTerms           []NovelTermHit `json:"novel_terms,omitempty"`
	EstimatedReadMinutes float64        `json:"estimated_read_minutes"`
	AttentionROI         float64        `json:"attention_roi"`
	ClusterID            string         `json:"cluster_id,omitempty"`
	Disposition          string         `json:"disposition"`
	Reasons              []string       `json:"reasons,omitempty"`
}

type AttentionCluster struct {
	ClusterID            string   `json:"cluster_id"`
	Fingerprint          string   `json:"fingerprint"`
	Title                string   `json:"title"`
	MemberCount          int      `json:"member_count"`
	MemberSessionIDs     []string `json:"member_session_ids"`
	ExemplarSessionID    string   `json:"exemplar_session_id"`
	MaxScore             float64  `json:"max_score"`
	MeanSurpriseBits     float64  `json:"mean_surprise_bits"`
	TotalTokens          int64    `json:"total_tokens"`
	TotalToolErrors      int      `json:"total_tool_errors"`
	EstimatedReadMinutes float64  `json:"estimated_read_minutes"`
	Disposition          string   `json:"disposition"`
}

type CrossCheckFinding struct {
	Kind       string   `json:"kind"`
	Severity   string   `json:"severity"`
	SessionIDs []string `json:"session_ids"`
	Detail     string   `json:"detail"`
}

type BriefingItem struct {
	Rank                 int     `json:"rank"`
	Kind                 string  `json:"kind"`
	ID                   string  `json:"id"`
	ExemplarSessionID    string  `json:"exemplar_session_id"`
	Title                string  `json:"title"`
	Score                float64 `json:"score"`
	EstimatedReadMinutes float64 `json:"estimated_read_minutes"`
	Disposition          string  `json:"disposition"`
	Why                  string  `json:"why"`
}

type AttentionReport struct {
	Schema              string                 `json:"schema"`
	Basis               string                 `json:"basis"`
	ThreadsExamined     int                    `json:"threads_examined"`
	ThreadsSkippedClean int                    `json:"threads_skipped_clean"`
	BaselineThreads     int                    `json:"baseline_threads"`
	ClustersFormed      int                    `json:"clusters_formed"`
	CompressionRatio    float64                `json:"compression_ratio"`
	BudgetMinutes       float64                `json:"budget_minutes"`
	PlannedReadMinutes  float64                `json:"planned_read_minutes"`
	Threads             []ThreadAttentionScore `json:"threads"`
	Clusters            []AttentionCluster     `json:"clusters,omitempty"`
	CrossChecks         []CrossCheckFinding    `json:"cross_checks,omitempty"`
	TopNovelTerms       []NovelTermHit         `json:"top_novel_terms,omitempty"`
	Briefing            []BriefingItem         `json:"briefing,omitempty"`
}

func ReadAuditTranscripts(r io.Reader) ([]AuditTranscriptRow, map[string][]IntegrityFinding, error) {
	scanner := bufio.NewScanner(r)
	scanner.Buffer(make([]byte, 64*1024), 16*1024*1024)
	var rows []AuditTranscriptRow
	integrityBySession := map[string][]IntegrityFinding{}
	for scanner.Scan() {
		line := strings.TrimSpace(scanner.Text())
		if line == "" {
			continue
		}
		var env struct {
			Schema string `json:"schema"`
			Kind   string `json:"kind"`
		}
		if err := json.Unmarshal([]byte(line), &env); err != nil {
			return nil, nil, fmt.Errorf("trajectory attention: decode audit row: %w", err)
		}
		if env.Schema != AuditSchema {
			return nil, nil, fmt.Errorf("trajectory attention: unsupported schema %q (want %s)", env.Schema, AuditSchema)
		}
		switch env.Kind {
		case "session", "transcript":
			var row AuditTranscriptRow
			if err := json.Unmarshal([]byte(line), &row); err != nil {
				return nil, nil, fmt.Errorf("trajectory attention: decode session row: %w", err)
			}
			rows = append(rows, row)
			if len(row.integrityFindings) > 0 {
				integrityBySession[row.TranscriptID] = append(integrityBySession[row.TranscriptID], row.integrityFindings...)
			}
		case "summary":
			var summary AuditSummaryRow
			if err := json.Unmarshal([]byte(line), &summary); err != nil {
				return nil, nil, fmt.Errorf("trajectory attention: decode summary row: %w", err)
			}
			if summary.Integrity != nil {
				for _, f := range summary.Integrity.Findings {
					if f.TranscriptID != "" {
						integrityBySession[f.TranscriptID] = append(integrityBySession[f.TranscriptID], f)
					}
				}
			}
		}
	}
	if err := scanner.Err(); err != nil {
		return nil, nil, fmt.Errorf("trajectory attention: scan audit jsonl: %w", err)
	}
	return rows, integrityBySession, nil
}

func ScoreThreadAttention(rows []AuditTranscriptRow, integrityBySession map[string][]IntegrityFinding, opts AttentionOptions) AttentionReport {
	if opts.Top <= 0 {
		opts.Top = 10
	}
	if opts.BudgetMinutes <= 0 {
		opts.BudgetMinutes = 15.0
	}
	if integrityBySession == nil {
		integrityBySession = map[string][]IntegrityFinding{}
	}

	rep := AttentionReport{
		Schema:          AttentionSchema,
		Basis:           "computed",
		ThreadsExamined: len(rows),
		BaselineThreads: len(opts.Baseline),
		BudgetMinutes:   opts.BudgetMinutes,
	}
	if len(rows) == 0 {
		return rep
	}

	mergedIntegrity := make(map[string][]IntegrityFinding, len(rows))
	for _, row := range rows {
		var combined []IntegrityFinding
		combined = append(combined, row.integrityFindings...)
		combined = append(combined, integrityBySession[row.TranscriptID]...)
		mergedIntegrity[row.TranscriptID] = combined
	}

	sigCounts, sigTotal, sigDistinct := buildSignatureModel(rows, mergedIntegrity, opts.Baseline, opts.BaselineIntegrity)
	errRates, repeatRates, tokRates := collectRateDistributions(rows)
	corpusDF, baselineDF, threadTerms := buildTermDF(rows, mergedIntegrity, opts.Baseline, opts.BaselineIntegrity)

	scored := make([]ThreadAttentionScore, 0, len(rows))
	fingerprints := make(map[string]string, len(rows))
	for _, row := range rows {
		findings := mergedIntegrity[row.TranscriptID]
		sig := behavioralSignature(row, findings)
		p := float64(sigCounts[sig]+1) / float64(sigTotal+sigDistinct)
		surpriseBits := -math.Log2(p)
		madZ := maxRateMADZ(row, errRates, repeatRates, tokRates)
		surpriseScore := clampFloat(surpriseBits*12.0+madZ*8.0, 0, 100)

		confusionScore, confReasons := scoreConfusion(row)
		dissonanceScore, dissReasons := scoreDissonance(row, findings)
		novelScore, novelHits := scoreNovelTerms(threadTerms[row.TranscriptID], len(rows), len(opts.Baseline), corpusDF, baselineDF)

		composite := clampFloat(0.30*dissonanceScore+0.25*confusionScore+0.25*surpriseScore+0.20*novelScore, 0, 100)
		readMins := estimateReadMinutes(row, findings)
		roi := composite / readMins

		var reasons []string
		reasons = append(reasons, dissReasons...)
		reasons = append(reasons, confReasons...)
		if surpriseScore >= 40 {
			reasons = append(reasons, fmt.Sprintf("rare behavioral signature (%.1f bits)", surpriseBits))
		}
		if len(novelHits) > 0 && novelHits[0].IsBaselineOOV {
			reasons = append(reasons, fmt.Sprintf("baseline-OOV term %q", novelHits[0].Term))
		}
		if len(reasons) > 4 {
			reasons = reasons[:4]
		}

		fingerprints[row.TranscriptID] = symptomFingerprint(row, findings)
		scored = append(scored, ThreadAttentionScore{
			SessionID:            row.TranscriptID,
			Source:               row.Source,
			SourcePath:           row.SourcePath,
			Score:                round2(composite),
			Basis:                "computed",
			SurpriseBits:         round2(surpriseBits),
			SurpriseScore:        round2(surpriseScore),
			ConfusionScore:       round2(confusionScore),
			DissonanceScore:      round2(dissonanceScore),
			NovelTermScore:       round2(novelScore),
			NovelTerms:           novelHits,
			EstimatedReadMinutes: round2(readMins),
			AttentionROI:         round2(roi),
			Reasons:              reasons,
		})
	}

	crossChecks := runPostHocCrossChecks(rows, mergedIntegrity, corpusDF, baselineDF, threadTerms, len(opts.Baseline) > 0)
	highCrossSessions := map[string]bool{}
	for _, cc := range crossChecks {
		if cc.Severity == "high" {
			for _, id := range cc.SessionIDs {
				highCrossSessions[id] = true
			}
		}
	}

	for i := range scored {
		hasDirectAnomaly := scored[i].DissonanceScore > 0 || highCrossSessions[scored[i].SessionID]
		switch {
		case scored[i].DissonanceScore >= 40 || scored[i].Score >= 60 || highCrossSessions[scored[i].SessionID]:
			scored[i].Disposition = "READ_NOW"
		case scored[i].Score >= 30:
			scored[i].Disposition = "DELEGATE_LLM_REVIEW"
		case scored[i].Score >= 15 || hasDirectAnomaly:
			scored[i].Disposition = "BATCH_DIGEST"
		default:
			scored[i].Disposition = "SKIP_CLEAN"
		}
	}

	clusters, clusterBySession := clusterScoredThreads(rows, scored, fingerprints)
	for i := range scored {
		if cid, ok := clusterBySession[scored[i].SessionID]; ok {
			scored[i].ClusterID = cid
			if scored[i].Disposition == "SKIP_CLEAN" {
				scored[i].Disposition = "BATCH_DIGEST"
			}
		} else if scored[i].Disposition == "SKIP_CLEAN" {
			rep.ThreadsSkippedClean++
		}
	}

	sort.Slice(scored, func(i, j int) bool {
		if scored[i].Score != scored[j].Score {
			return scored[i].Score > scored[j].Score
		}
		return scored[i].SessionID < scored[j].SessionID
	})

	briefing, planned := packBriefing(scored, clusters, opts.BudgetMinutes, opts.Top)
	rep.Threads = scored
	rep.Clusters = clusters
	rep.ClustersFormed = len(clusters)
	rep.CrossChecks = crossChecks
	rep.TopNovelTerms = summarizeTopNovelTerms(scored, 10)
	rep.Briefing = briefing
	rep.PlannedReadMinutes = round2(planned)
	denom := len(briefing)
	if denom < 1 {
		denom = 1
	}
	rep.CompressionRatio = round2(float64(len(rows)) / float64(denom))
	return rep
}

func RenderAttentionMarkdown(rep AttentionReport) string {
	var b strings.Builder
	b.WriteString("# Thread Attention Briefing\n\n")
	fmt.Fprintf(&b, "- **Coverage (%s):** %d examined, %d skipped_clean, %d baseline_threads, %d clusters, compression=%.2fx\n",
		rep.Basis, rep.ThreadsExamined, rep.ThreadsSkippedClean, rep.BaselineThreads, rep.ClustersFormed, rep.CompressionRatio)
	fmt.Fprintf(&b, "- **Reading Budget:** %.1f / %.1f min planned across %d briefing items\n\n",
		rep.PlannedReadMinutes, rep.BudgetMinutes, len(rep.Briefing))

	if len(rep.Briefing) > 0 {
		b.WriteString("## Budgeted Triage Queue\n\n")
		b.WriteString("| Rank | Kind | Exemplar | Score | Est Min | Disposition | Why |\n")
		b.WriteString("|---:|---|---|---:|---:|---|---|\n")
		for _, item := range rep.Briefing {
			fmt.Fprintf(&b, "| %d | %s | `%s` | %.1f | %.1f | %s | %s |\n",
				item.Rank, item.Kind, item.ExemplarSessionID, item.Score, item.EstimatedReadMinutes, item.Disposition, item.Why)
		}
		b.WriteString("\n")
	}

	if len(rep.CrossChecks) > 0 {
		b.WriteString("## Post-Hoc Cross-Checks\n\n")
		for _, cc := range rep.CrossChecks {
			fmt.Fprintf(&b, "- **[%s] %s** (%d threads): %s\n", strings.ToUpper(cc.Severity), cc.Kind, len(cc.SessionIDs), cc.Detail)
		}
		b.WriteString("\n")
	}

	if len(rep.TopNovelTerms) > 0 {
		b.WriteString("## Top Novel Terms\n\n")
		for _, t := range rep.TopNovelTerms {
			oov := ""
			if t.IsBaselineOOV {
				oov = " [BASELINE-OOV]"
			}
			fmt.Fprintf(&b, "- `%s`: idf=%.2f df=%d (baseline=%d)%s\n", t.Term, t.IDF, t.CorpusDF, t.BaselineDF, oov)
		}
	}
	return b.String()
}

func buildSignatureModel(rows []AuditTranscriptRow, integrity map[string][]IntegrityFinding, baseline []AuditTranscriptRow, baseIntegrity map[string][]IntegrityFinding) (map[string]int, int, int) {
	refRows := rows
	refInt := integrity
	if len(baseline) > 0 {
		refRows = baseline
		refInt = baseIntegrity
	}
	counts := map[string]int{}
	distinct := map[string]struct{}{}
	for _, r := range refRows {
		var f []IntegrityFinding
		if refInt != nil {
			f = refInt[r.TranscriptID]
		}
		sig := behavioralSignature(r, f)
		counts[sig]++
		distinct[sig] = struct{}{}
	}
	for _, r := range rows {
		distinct[behavioralSignature(r, integrity[r.TranscriptID])] = struct{}{}
	}
	k := len(distinct)
	if k < 1 {
		k = 1
	}
	return counts, len(refRows), k
}

func behavioralSignature(r AuditTranscriptRow, findings []IntegrityFinding) string {
	errBand := "err0"
	if r.ToolCalls > 0 {
		rate := float64(r.ToolErrors) / float64(r.ToolCalls)
		switch {
		case rate >= 0.40:
			errBand = "err_high"
		case rate > 0:
			errBand = "err_low"
		}
	} else if r.ToolErrors > 0 {
		errBand = "err_high"
	}
	repBand := "rep0"
	if r.RepeatedFailures >= 3 {
		repBand = "rep_high"
	} else if r.RepeatedFailures > 0 {
		repBand = "rep_low"
	}
	cycBand := "cyc0"
	if r.DegenerateCycles > 0 {
		cycBand = "cyc1"
	}
	termBand := "term0"
	if r.TerminalFailures > 0 {
		termBand = "term1"
	} else if r.ToolCalls == 0 && r.Tokens.accountedTotal() == 0 && r.UsageRecords == 0 {
		termBand = "silent0"
	}
	intBand := "int0"
	if len(findings) > 0 {
		intBand = "int1"
	}
	return strings.Join([]string{r.Source, errBand, repBand, cycBand, termBand, intBand}, "|")
}

func collectRateDistributions(rows []AuditTranscriptRow) ([]float64, []float64, []float64) {
	errRates := make([]float64, 0, len(rows))
	repRates := make([]float64, 0, len(rows))
	tokRates := make([]float64, 0, len(rows))
	for _, r := range rows {
		errRates = append(errRates, toolErrorRate(r))
		repRates = append(repRates, repeatFailureRate(r))
		tokRates = append(tokRates, tokensPerCall(r))
	}
	return errRates, repRates, tokRates
}

func maxRateMADZ(r AuditTranscriptRow, errRates, repRates, tokRates []float64) float64 {
	z1 := robustMADZ(toolErrorRate(r), errRates)
	z2 := robustMADZ(repeatFailureRate(r), repRates)
	z3 := robustMADZ(tokensPerCall(r), tokRates)
	m := z1
	if z2 > m {
		m = z2
	}
	if z3 > m {
		m = z3
	}
	if m < 0 {
		return 0
	}
	return m
}

func robustMADZ(x float64, vals []float64) float64 {
	if len(vals) < 3 {
		return 0
	}
	med := medianFloat64(vals)
	devs := make([]float64, len(vals))
	for i, v := range vals {
		devs[i] = math.Abs(v - med)
	}
	mad := medianFloat64(devs)
	if mad <= 1e-9 {
		if x > med {
			return 2.0
		}
		return 0
	}
	return (x - med) / (1.4826 * mad)
}

func medianFloat64(vals []float64) float64 {
	cp := append([]float64(nil), vals...)
	sort.Float64s(cp)
	n := len(cp)
	if n == 0 {
		return 0
	}
	if n%2 == 1 {
		return cp[n/2]
	}
	return (cp[n/2-1] + cp[n/2]) / 2.0
}

func toolErrorRate(r AuditTranscriptRow) float64 {
	if r.ToolCalls <= 0 {
		return 0
	}
	return float64(r.ToolErrors) / float64(r.ToolCalls)
}

func repeatFailureRate(r AuditTranscriptRow) float64 {
	if r.ToolCalls <= 0 {
		return 0
	}
	return float64(r.RepeatedFailures) / float64(r.ToolCalls)
}

func tokensPerCall(r AuditTranscriptRow) float64 {
	if r.ToolCalls <= 0 {
		return float64(r.Tokens.accountedTotal())
	}
	return float64(r.Tokens.accountedTotal()) / float64(r.ToolCalls)
}

func scoreConfusion(r AuditTranscriptRow) (float64, []string) {
	var pts float64
	var reasons []string
	if r.DegenerateCycles > 0 {
		pts += math.Min(50, float64(r.DegenerateCycles)*25)
		reasons = append(reasons, fmt.Sprintf("%d degenerate cycle(s)", r.DegenerateCycles))
	}
	if r.RepeatedFailures > 0 {
		pts += math.Min(32, float64(r.RepeatedFailures)*8)
		reasons = append(reasons, fmt.Sprintf("%d repeated failure(s)", r.RepeatedFailures))
	}
	if r.MutationChurn > 0 {
		pts += math.Min(24, float64(r.MutationChurn)*6)
		reasons = append(reasons, fmt.Sprintf("%d mutation churn event(s)", r.MutationChurn))
	}
	if len(r.CompactionEvents) > 0 {
		pts += math.Min(24, float64(len(r.CompactionEvents))*8)
	}
	if r.UnknownExemplars.Retained > 0 {
		pts += math.Min(15, float64(r.UnknownExemplars.Retained)*5)
	}
	agy := float64(r.AntigravityManageTaskStatusCalls*5 + r.AntigravitySpillOutputReads*4 + r.AntigravityStaleBannerHits*3)
	if agy > 0 {
		pts += math.Min(20, agy)
	}
	return clampFloat(pts, 0, 100), reasons
}

func scoreDissonance(r AuditTranscriptRow, findings []IntegrityFinding) (float64, []string) {
	var pts float64
	var reasons []string
	for _, f := range findings {
		if f.Severity == "high" {
			pts += 40
		} else {
			pts += 20
		}
	}
	if len(findings) > 0 {
		reasons = append(reasons, fmt.Sprintf("%d integrity finding(s)", len(findings)))
	}
	if r.TerminalFailures > 0 {
		pts += 30
		if r.Tokens.accountedTotal() >= 100000 {
			pts += 15
			reasons = append(reasons, "high-token terminal failure")
		} else {
			reasons = append(reasons, fmt.Sprintf("%d terminal failure(s)", r.TerminalFailures))
		}
	}
	if r.TerminalStallSeconds >= 300 {
		pts += 20
		reasons = append(reasons, fmt.Sprintf("terminal stall %ds", r.TerminalStallSeconds))
	}
	if isSilentZeroThread(r) {
		pts += 35
		reasons = append(reasons, "silent zero-work transcript")
	}
	return clampFloat(pts, 0, 100), reasons
}

func isSilentZeroThread(r AuditTranscriptRow) bool {
	return r.ToolCalls == 0 && r.Tokens.accountedTotal() == 0 && r.UsageRecords == 0
}

func extractThreadTerms(r AuditTranscriptRow, findings []IntegrityFinding) []string {
	seen := map[string]struct{}{}
	add := func(prefix, raw string) {
		norm := strings.ToLower(strings.TrimSpace(raw))
		if norm == "" {
			return
		}
		seen[prefix+":"+norm] = struct{}{}
	}
	for _, m := range r.Models {
		add("model", m)
	}
	for _, b := range r.BuildIdentities {
		add("harness", b.Harness)
		add("provider", b.Provider)
	}
	for _, tr := range r.ToolResults {
		if tr.Errors > 0 || tr.Timeouts > 0 {
			add("tool_fail", tr.Name)
			if tr.Subtype != "" {
				add("tool_subtype", tr.Subtype)
			}
		}
	}
	for cls, n := range r.TerminalFailureClasses {
		if n > 0 {
			add("term_class", cls)
		}
	}
	for _, f := range findings {
		add("integrity", f.Kind)
	}
	for _, ex := range r.UnknownExemplars.Exemplars {
		add("unknown_sub", ex.Subtype)
		add("unknown_agg", ex.Aggregate)
	}
	out := make([]string, 0, len(seen))
	for k := range seen {
		out = append(out, k)
	}
	sort.Strings(out)
	return out
}

func buildTermDF(rows []AuditTranscriptRow, integrity map[string][]IntegrityFinding, baseline []AuditTranscriptRow, baseIntegrity map[string][]IntegrityFinding) (map[string]int, map[string]int, map[string][]string) {
	corpusDF := map[string]int{}
	baselineDF := map[string]int{}
	threadTerms := make(map[string][]string, len(rows))
	for _, r := range rows {
		terms := extractThreadTerms(r, integrity[r.TranscriptID])
		threadTerms[r.TranscriptID] = terms
		for _, t := range terms {
			corpusDF[t]++
		}
	}
	for _, r := range baseline {
		var f []IntegrityFinding
		if baseIntegrity != nil {
			f = baseIntegrity[r.TranscriptID]
		}
		for _, t := range extractThreadTerms(r, f) {
			baselineDF[t]++
		}
	}
	return corpusDF, baselineDF, threadTerms
}

func scoreNovelTerms(terms []string, nCorpus, nBaseline int, corpusDF, baselineDF map[string]int) (float64, []NovelTermHit) {
	if len(terms) == 0 {
		return 0, nil
	}
	hits := make([]NovelTermHit, 0, len(terms))
	for _, t := range terms {
		cdf := corpusDF[t]
		bdf := baselineDF[t]
		idf := math.Log2(float64(nCorpus+1) / float64(cdf+1))
		oov := nBaseline > 0 && bdf == 0
		hits = append(hits, NovelTermHit{
			Term:          t,
			IDF:           round2(idf),
			CorpusDF:      cdf,
			BaselineDF:    bdf,
			IsBaselineOOV: oov,
		})
	}
	sort.Slice(hits, func(i, j int) bool {
		si := hits[i].IDF
		if hits[i].IsBaselineOOV {
			si += 2.0
		}
		sj := hits[j].IDF
		if hits[j].IsBaselineOOV {
			sj += 2.0
		}
		if si != sj {
			return si > sj
		}
		return hits[i].Term < hits[j].Term
	})
	top := hits
	if len(top) > 3 {
		top = top[:3]
	}
	var sum float64
	for _, h := range top {
		w := h.IDF
		if h.IsBaselineOOV {
			w += 2.0
		}
		sum += w
	}
	return clampFloat(sum*12.0, 0, 100), top
}

func estimateReadMinutes(r AuditTranscriptRow, findings []IntegrityFinding) float64 {
	m := 1.0 + float64(r.ToolCalls)/40.0 + float64(len(r.CompactionEvents))*0.75 + float64(len(findings))*0.5
	return clampFloat(m, 1.0, 20.0)
}

func symptomFingerprint(r AuditTranscriptRow, findings []IntegrityFinding) string {
	if len(findings) > 0 {
		kinds := make([]string, 0, len(findings))
		for _, f := range findings {
			kinds = append(kinds, f.Kind)
		}
		sort.Strings(kinds)
		return "integrity:" + kinds[0]
	}
	if r.TerminalFailures > 0 {
		var classes []string
		for cls, n := range r.TerminalFailureClasses {
			if n > 0 {
				classes = append(classes, cls)
			}
		}
		sort.Strings(classes)
		if len(classes) > 0 {
			return "terminal:" + classes[0]
		}
		return "terminal:unknown"
	}
	if isSilentZeroThread(r) {
		return "silent:zero"
	}
	topTool := ""
	topErrs := 0
	for _, tr := range r.ToolResults {
		if tr.Errors > topErrs || (tr.Errors == topErrs && tr.Errors > 0 && tr.Name < topTool) {
			topErrs = tr.Errors
			topTool = tr.Name
		}
	}
	if topErrs > 0 {
		return "tool_fail:" + topTool
	}
	if r.DegenerateCycles > 0 {
		return "cycle:degenerate"
	}
	return "clean:nominal"
}

func clusterScoredThreads(rows []AuditTranscriptRow, scored []ThreadAttentionScore, fingerprints map[string]string) ([]AttentionCluster, map[string]string) {
	byID := make(map[string]AuditTranscriptRow, len(rows))
	for _, r := range rows {
		byID[r.TranscriptID] = r
	}
	groups := map[string][]ThreadAttentionScore{}
	for _, s := range scored {
		fp := fingerprints[s.SessionID]
		if fp == "clean:nominal" && s.Score < 25 {
			continue
		}
		groups[fp] = append(groups[fp], s)
	}
	var clusters []AttentionCluster
	clusterBySession := map[string]string{}
	for fp, members := range groups {
		if len(members) < 2 && members[0].Score < 25 {
			continue
		}
		sort.Slice(members, func(i, j int) bool {
			if members[i].Score != members[j].Score {
				return members[i].Score > members[j].Score
			}
			return members[i].SessionID < members[j].SessionID
		})
		exemplar := members[0]
		cid := "cl-" + strings.NewReplacer(":", "-", "/", "-", " ", "_").Replace(fp)
		var memberIDs []string
		var sumSurprise float64
		var totTokens int64
		var totErrs int
		for _, m := range members {
			memberIDs = append(memberIDs, m.SessionID)
			clusterBySession[m.SessionID] = cid
			sumSurprise += m.SurpriseBits
			row := byID[m.SessionID]
			totTokens += row.Tokens.accountedTotal()
			totErrs += row.ToolErrors
		}
		clusters = append(clusters, AttentionCluster{
			ClusterID:            cid,
			Fingerprint:          fp,
			Title:                fp,
			MemberCount:          len(members),
			MemberSessionIDs:     memberIDs,
			ExemplarSessionID:    exemplar.SessionID,
			MaxScore:             exemplar.Score,
			MeanSurpriseBits:     round2(sumSurprise / float64(len(members))),
			TotalTokens:          totTokens,
			TotalToolErrors:      totErrs,
			EstimatedReadMinutes: exemplar.EstimatedReadMinutes,
			Disposition:          exemplar.Disposition,
		})
	}
	sort.Slice(clusters, func(i, j int) bool {
		if clusters[i].MaxScore != clusters[j].MaxScore {
			return clusters[i].MaxScore > clusters[j].MaxScore
		}
		return clusters[i].ClusterID < clusters[j].ClusterID
	})
	return clusters, clusterBySession
}

func runPostHocCrossChecks(rows []AuditTranscriptRow, integrity map[string][]IntegrityFinding, corpusDF, baselineDF map[string]int, threadTerms map[string][]string, hasBaseline bool) []CrossCheckFinding {
	var findings []CrossCheckFinding

	toolFails := map[string][]string{}
	termClasses := map[string][]string{}
	var silentZeroIDs []string

	type sourceToolStats struct {
		calls int
		errs  int
	}
	harnessTool := map[string]map[string]*sourceToolStats{}

	for _, r := range rows {
		if isSilentZeroThread(r) {
			silentZeroIDs = append(silentZeroIDs, r.TranscriptID)
		}
		seenTool := map[string]bool{}
		for _, tr := range r.ToolResults {
			if tr.Errors > 0 && !seenTool[tr.Name] {
				seenTool[tr.Name] = true
				toolFails[tr.Name] = append(toolFails[tr.Name], r.TranscriptID)
			}
			if tr.Name != "" && r.Source != "" {
				if harnessTool[tr.Name] == nil {
					harnessTool[tr.Name] = map[string]*sourceToolStats{}
				}
				if harnessTool[tr.Name][r.Source] == nil {
					harnessTool[tr.Name][r.Source] = &sourceToolStats{}
				}
				harnessTool[tr.Name][r.Source].calls += tr.Results
				harnessTool[tr.Name][r.Source].errs += tr.Errors
			}
		}
		for cls, n := range r.TerminalFailureClasses {
			if n > 0 {
				termClasses[cls] = append(termClasses[cls], r.TranscriptID)
			}
		}
		intFindings := integrity[r.TranscriptID]
		hasHighInt := false
		for _, f := range intFindings {
			if f.Severity == "high" {
				hasHighInt = true
				break
			}
		}
		if r.TerminalFailures == 0 && (hasHighInt || r.DegenerateCycles > 0 || (r.ToolCalls >= 5 && toolErrorRate(r) >= 0.30)) {
			findings = append(findings, CrossCheckFinding{
				Kind:       "post_hoc_claimed_done_with_anomalies",
				Severity:   "high",
				SessionIDs: []string{r.TranscriptID},
				Detail:     fmt.Sprintf("session %s exited without terminal failure despite anomalies (err_rate=%.2f, cycles=%d, high_integrity=%v)", r.TranscriptID, toolErrorRate(r), r.DegenerateCycles, hasHighInt),
			})
		}
	}

	var sharedToolNames []string
	for name, ids := range toolFails {
		if len(ids) >= 2 {
			sharedToolNames = append(sharedToolNames, name)
		}
	}
	sort.Strings(sharedToolNames)
	for _, name := range sharedToolNames {
		ids := append([]string(nil), toolFails[name]...)
		sort.Strings(ids)
		findings = append(findings, CrossCheckFinding{
			Kind:       "cross_thread_shared_failure",
			Severity:   "medium",
			SessionIDs: ids,
			Detail:     fmt.Sprintf("tool %q failed across %d threads", name, len(ids)),
		})
	}

	var sharedClasses []string
	for cls, ids := range termClasses {
		if len(ids) >= 2 {
			sharedClasses = append(sharedClasses, cls)
		}
	}
	sort.Strings(sharedClasses)
	for _, cls := range sharedClasses {
		ids := append([]string(nil), termClasses[cls]...)
		sort.Strings(ids)
		findings = append(findings, CrossCheckFinding{
			Kind:       "cross_thread_shared_failure",
			Severity:   "high",
			SessionIDs: ids,
			Detail:     fmt.Sprintf("terminal failure class %q recurred across %d threads", cls, len(ids)),
		})
	}

	if len(silentZeroIDs) >= 2 {
		sort.Strings(silentZeroIDs)
		findings = append(findings, CrossCheckFinding{
			Kind:       "silent_zero_cohort",
			Severity:   "high",
			SessionIDs: silentZeroIDs,
			Detail:     fmt.Sprintf("%d zero-call/zero-token transcripts detected (Signal Honesty dead-worker cohort)", len(silentZeroIDs)),
		})
	}

	var divergeTools []string
	for tname := range harnessTool {
		divergeTools = append(divergeTools, tname)
	}
	sort.Strings(divergeTools)
	for _, tname := range divergeTools {
		bySrc := harnessTool[tname]
		if len(bySrc) < 2 {
			continue
		}
		minRate := 2.0
		maxRate := -1.0
		minSrc, maxSrc := "", ""
		for src, st := range bySrc {
			if st.calls < 5 {
				continue
			}
			rate := float64(st.errs) / float64(st.calls)
			if rate < minRate {
				minRate = rate
				minSrc = src
			}
			if rate > maxRate {
				maxRate = rate
				maxSrc = src
			}
		}
		if minSrc != "" && maxSrc != "" && minSrc != maxSrc && maxRate >= 0.20 && maxRate >= 2.0*math.Max(minRate, 0.01) {
			findings = append(findings, CrossCheckFinding{
				Kind:       "cross_harness_divergence",
				Severity:   "medium",
				SessionIDs: toolFails[tname],
				Detail:     fmt.Sprintf("tool %q diverged across harnesses: %s err=%.2f vs %s err=%.2f", tname, maxSrc, maxRate, minSrc, minRate),
			})
		}
	}

	maxBurstDF := len(rows) / 4
	if maxBurstDF < 2 {
		maxBurstDF = 2
	}
	var burstTerms []string
	for term, df := range corpusDF {
		if df < 2 {
			continue
		}
		if (hasBaseline && baselineDF[term] == 0) || (!hasBaseline && df <= maxBurstDF) {
			burstTerms = append(burstTerms, term)
		}
	}
	sort.Strings(burstTerms)
	for _, term := range burstTerms {
		var ids []string
		for _, r := range rows {
			for _, t := range threadTerms[r.TranscriptID] {
				if t == term {
					ids = append(ids, r.TranscriptID)
					break
				}
			}
		}
		sort.Strings(ids)
		findings = append(findings, CrossCheckFinding{
			Kind:       "novel_term_burst",
			Severity:   "medium",
			SessionIDs: ids,
			Detail:     fmt.Sprintf("novel term %q appeared in %d threads", term, len(ids)),
		})
	}

	return findings
}

func packBriefing(scored []ThreadAttentionScore, clusters []AttentionCluster, budget float64, top int) ([]BriefingItem, float64) {
	type cand struct {
		kind     string
		id       string
		exemplar string
		title    string
		score    float64
		mins     float64
		disp     string
		why      string
		roi      float64
	}
	clustered := map[string]bool{}
	var cands []cand
	byID := make(map[string]ThreadAttentionScore, len(scored))
	for _, s := range scored {
		byID[s.SessionID] = s
	}
	for _, c := range clusters {
		for _, id := range c.MemberSessionIDs {
			clustered[id] = true
		}
		ex := byID[c.ExemplarSessionID]
		why := strings.Join(ex.Reasons, "; ")
		if c.MemberCount > 1 {
			why = fmt.Sprintf("%d threads rolled up; %s", c.MemberCount, why)
		}
		cands = append(cands, cand{
			kind:     "cluster",
			id:       c.ClusterID,
			exemplar: c.ExemplarSessionID,
			title:    c.Title,
			score:    c.MaxScore,
			mins:     c.EstimatedReadMinutes,
			disp:     c.Disposition,
			why:      why,
			roi:      c.MaxScore / math.Max(c.EstimatedReadMinutes, 0.1),
		})
	}
	for _, s := range scored {
		if clustered[s.SessionID] || s.Disposition == "SKIP_CLEAN" {
			continue
		}
		cands = append(cands, cand{
			kind:     "thread",
			id:       s.SessionID,
			exemplar: s.SessionID,
			title:    s.Source + ":" + s.SessionID,
			score:    s.Score,
			mins:     s.EstimatedReadMinutes,
			disp:     s.Disposition,
			why:      strings.Join(s.Reasons, "; "),
			roi:      s.AttentionROI,
		})
	}
	sort.Slice(cands, func(i, j int) bool {
		pi := dispositionRank(cands[i].disp)
		pj := dispositionRank(cands[j].disp)
		if pi != pj {
			return pi < pj
		}
		if cands[i].roi != cands[j].roi {
			return cands[i].roi > cands[j].roi
		}
		if cands[i].score != cands[j].score {
			return cands[i].score > cands[j].score
		}
		return cands[i].id < cands[j].id
	})

	var briefing []BriefingItem
	var planned float64
	for _, c := range cands {
		if len(briefing) >= top {
			break
		}
		if len(briefing) > 0 && planned+c.mins > budget {
			continue
		}
		planned += c.mins
		briefing = append(briefing, BriefingItem{
			Rank:                 len(briefing) + 1,
			Kind:                 c.kind,
			ID:                   c.id,
			ExemplarSessionID:    c.exemplar,
			Title:                c.title,
			Score:                c.score,
			EstimatedReadMinutes: c.mins,
			Disposition:          c.disp,
			Why:                  c.why,
		})
	}
	return briefing, planned
}

func dispositionRank(d string) int {
	switch d {
	case "READ_NOW":
		return 0
	case "DELEGATE_LLM_REVIEW":
		return 1
	case "BATCH_DIGEST":
		return 2
	default:
		return 3
	}
}

func summarizeTopNovelTerms(scored []ThreadAttentionScore, limit int) []NovelTermHit {
	best := map[string]NovelTermHit{}
	for _, s := range scored {
		for _, t := range s.NovelTerms {
			if prev, ok := best[t.Term]; !ok || t.IDF > prev.IDF {
				best[t.Term] = t
			}
		}
	}
	out := make([]NovelTermHit, 0, len(best))
	for _, t := range best {
		out = append(out, t)
	}
	sort.Slice(out, func(i, j int) bool {
		if out[i].IsBaselineOOV != out[j].IsBaselineOOV {
			return out[i].IsBaselineOOV
		}
		if out[i].IDF != out[j].IDF {
			return out[i].IDF > out[j].IDF
		}
		return out[i].Term < out[j].Term
	})
	if len(out) > limit {
		out = out[:limit]
	}
	return out
}

func clampFloat(v, lo, hi float64) float64 {
	if v < lo {
		return lo
	}
	if v > hi {
		return hi
	}
	return v
}

func round2(v float64) float64 {
	return math.Round(v*100) / 100
}
