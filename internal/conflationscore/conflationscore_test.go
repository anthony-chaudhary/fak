package conflationscore

import (
	"encoding/json"
	"os"
	"sort"
	"strings"
	"testing"
)

// These mirror tools/conflation_scorecard_test.py 1:1 -- each KPI on a DEFECT fixture (the
// conflation it must catch) and a CLEAN fixture (the honest phrasing it must pass). The
// fixtures are the rendered fact-strings, exactly what the KPIs read. A clean live tree
// cannot exercise the defect branches, so these are the proof the port catches what the
// Python oracle catches.

func TestProvenanceLabeled_UnlabeledExternalIsDebt(t *testing.T) {
	surfaces := map[string][]string{"x/metrics.go": {
		"Prompt tokens cache_read_input_tokens served by the provider across turns."}}
	k := kpiProvenanceLabeled(surfaces)
	if len(k.Defects) == 0 {
		t.Error("an external value with no OBSERVED qualifier must be debt")
	}
	if k.Score >= 100.0 {
		t.Errorf("score should drop below 100 on a defect, got %v", k.Score)
	}
}

func TestProvenanceLabeled_LabeledExternalIsClean(t *testing.T) {
	surfaces := map[string][]string{"x/metrics.go": {
		"OBSERVED (provider-reported, relayed verbatim): cache_read_input_tokens on compacted turns."}}
	k := kpiProvenanceLabeled(surfaces)
	if len(k.Defects) != 0 {
		t.Errorf("an OBSERVED-labeled external value is honest, got defects %v", k.Defects)
	}
	if k.Score != 100.0 {
		t.Errorf("clean score=%v want 100", k.Score)
	}
}

func TestProvenanceLabeled_HonestProviderSidePhrasingRecognized(t *testing.T) {
	// The phrasing already in the tree ("provider-side reuse, distinct from the local caches")
	// is genuinely disambiguated and must NOT be flagged.
	surfaces := map[string][]string{"x/metrics.go": {
		"Prompt tokens the upstream provider served from its own prompt cache (cache_read). This is " +
			"provider-side reuse -- distinct from the local fak caches."}}
	k := kpiProvenanceLabeled(surfaces)
	if len(k.Defects) != 0 {
		t.Errorf("honest provider-side phrasing must not be debt, got %v", k.Defects)
	}
	if k.Score != 100.0 {
		t.Errorf("clean score=%v want 100", k.Score)
	}
}

func TestNoFalseAttribution_BlamingFakIsDebt(t *testing.T) {
	surfaces := map[string][]string{"x/metrics.go": {
		"cache_read on the most recent turn. Cratering to 0 while fires climb means the cache broke."}}
	k := kpiNoFalseAttribution(surfaces)
	if len(k.Defects) == 0 {
		t.Error("'the cache broke' attributed to fak with no qualifier is debt")
	}
	if k.Score != 0.0 {
		t.Errorf("attribution defect score=%v want 0", k.Score)
	}
}

func TestNoFalseAttribution_DisambiguatedIsClean(t *testing.T) {
	// Describing the failure to PREVENT it (not asserting it) is honest.
	surfaces := map[string][]string{"x/metrics.go": {
		"If cache_read craters the prefix was still byte-identical, so the provider missed for a " +
			"reason fak does NOT control. Reading the crater as 'the cache broke' is the conflation " +
			"this split prevents."}}
	k := kpiNoFalseAttribution(surfaces)
	if len(k.Defects) != 0 {
		t.Errorf("disambiguated attribution is honest, got %v", k.Defects)
	}
	if k.Score != 100.0 {
		t.Errorf("clean score=%v want 100", k.Score)
	}
}

func TestFaultSignalIsolated_MixedWithoutFaultIsSoft(t *testing.T) {
	surfaces := map[string][]string{"x/metrics.go": {
		"WITNESSED fak authored shed tokens.",
		"OBSERVED provider cache_read_input_tokens relayed."}}
	k := kpiFaultSignalIsolated(surfaces)
	if len(k.Soft) == 0 {
		t.Error("a mixed family naming no single fak-fault signal is a soft nudge")
	}
	if len(k.Defects) != 0 {
		t.Errorf("fault isolation is SOFT, never HARD debt, got defects %v", k.Defects)
	}
}

func TestFaultSignalIsolated_MixedWithNamedFaultIsClean(t *testing.T) {
	surfaces := map[string][]string{"x/metrics.go": {
		"WITNESSED fak authored shed; byte-identical prefix.",
		"OBSERVED provider cache_read_input_tokens; only bail_reason prefix_mismatch>0 is fak's bug."}}
	k := kpiFaultSignalIsolated(surfaces)
	if len(k.Soft) != 0 {
		t.Errorf("a named fault signal clears the soft nudge, got %v", k.Soft)
	}
}

func TestCacheHeadlineProvenance_BareCacheWinIsDebt(t *testing.T) {
	surfaces := map[string][]cacheHeadlineLine{"docs/x.md": {
		{Line: 12, Text: "The frozen trajectory cache win is obvious."},
	}}
	k := kpiCacheHeadlineProvenance(surfaces)
	if len(k.Defects) == 0 {
		t.Fatal("bare cache win headline must be provenance debt")
	}
	if !strings.Contains(k.Defects[0], "docs/x.md:12") {
		t.Fatalf("defect should include a stable file:line, got %v", k.Defects)
	}
}

func TestCacheHeadlineProvenance_ObservedWithoutOwnerIsDebt(t *testing.T) {
	surfaces := map[string][]cacheHeadlineLine{"docs/x.md": {
		{Line: 7, Text: "OBSERVED cache win across the session."},
	}}
	k := kpiCacheHeadlineProvenance(surfaces)
	if len(k.Defects) == 0 {
		t.Fatal("cache headline with provenance but no owner/plane must be debt")
	}
	if !strings.Contains(k.Defects[0], "owner/plane/provenance") {
		t.Fatalf("defect should name the missing owner/plane/provenance contract, got %v", k.Defects)
	}
}

func TestCacheHeadlineProvenance_LabeledProviderCacheHitIsClean(t *testing.T) {
	surfaces := map[string][]cacheHeadlineLine{"docs/x.md": {
		{Line: 3, Text: "OBSERVED provider cache-hit 0.99, WITNESSED ctxplan S/N 0.30."},
		{Line: 4, Text: "Same OBSERVED provider-cache cost/latency win, no trust claim."},
	}}
	k := kpiCacheHeadlineProvenance(surfaces)
	if len(k.Defects) != 0 {
		t.Fatalf("labeled cache headlines should be clean, got %v", k.Defects)
	}
}

func TestCacheHeadlineProvenance_NamedExternalClaimIsClean(t *testing.T) {
	surfaces := map[string][]cacheHeadlineLine{"docs/x.md": {
		{Line: 3, Text: "SGLang claims 75-95% cache hit rates in agentic workflows."},
	}}
	if k := kpiCacheHeadlineProvenance(surfaces); len(k.Defects) != 0 {
		t.Fatalf("named external cache claim should be clean, got %v", k.Defects)
	}
}

func TestExtractCacheHeadlineLinesSkipsCodeFence(t *testing.T) {
	src := "```text\n99% cache-hit\n```\n\n# OBSERVED provider cache-hit 99%\n"
	lines := extractCacheHeadlineLines(src)
	if len(lines) != 1 {
		t.Fatalf("lines=%v, want one non-fenced cache headline", lines)
	}
	if lines[0].Line != 5 || !strings.Contains(lines[0].Text, "OBSERVED provider") {
		t.Fatalf("line=%+v, want markdown headline outside fence", lines[0])
	}
}

func TestExtractHelpAndSummaryStrings(t *testing.T) {
	src := `writeCounter(b, "n", "OBSERVED provider cache_read_input_tokens relayed", x)` + "\n" +
		`fmt.Fprintf(&b, "fak guard: compaction -- %d fired", n)` + "\n"
	got := ExtractHelpStrings(src)
	if !containsSubstr(got, "cache_read_input_tokens") {
		t.Errorf("did not extract the writeCounter help string: %v", got)
	}
	if !containsSubstr(got, "fak guard: compaction") {
		t.Errorf("did not extract the Fprintf summary string: %v", got)
	}
}

func TestBuildEnvelopeShape(t *testing.T) {
	// Build over the repo root (resolved relative to this test's package dir) must carry the
	// full control-pane envelope keys the fold reads.
	p := Build("../..") // internal/conflationscore -> repo root
	if p.Schema != Schema {
		t.Errorf("schema=%q want %q", p.Schema, Schema)
	}
	for _, key := range []string{DebtKey, "grade", "score", "surfaces", "external_values_seen", "cache_headline_claims_seen"} {
		if _, ok := p.Corpus[key]; !ok {
			t.Errorf("corpus missing key %q: %v", key, p.Corpus)
		}
	}
	if p.Verdict == "" || p.Finding == "" || p.NextAction == "" {
		t.Error("envelope prose fields must be populated")
	}
}

func TestScorecardTaxonomySourceCarriesCacheHeadlineProvenance(t *testing.T) {
	// The scorecard pages are regenerated from this source, so a SOTA bar that is only
	// labelled in the rendered page loses its owner/plane/provenance on the next regeneration.
	const src = "../../tools/industry_scorecard.data/_taxonomy.json"
	raw, err := os.ReadFile(src)
	if err != nil {
		t.Fatalf("read scorecard taxonomy source: %v", err)
	}
	var doc any
	if err := json.Unmarshal(raw, &doc); err != nil {
		t.Fatalf("parse scorecard taxonomy source: %v", err)
	}
	var bars []string
	var walk func(v any)
	walk = func(v any) {
		switch n := v.(type) {
		case map[string]any:
			for key, child := range n {
				if bar, ok := child.(string); ok && key == "sota_bar" {
					bars = append(bars, bar)
				}
				walk(child)
			}
		case []any:
			for _, child := range n {
				walk(child)
			}
		}
	}
	walk(doc)
	if len(bars) == 0 {
		t.Fatal("no sota_bar entries found; the rendered field moved and this guard reads nothing")
	}
	sort.Strings(bars)
	k := kpiCacheHeadlineProvenance(map[string][]cacheHeadlineLine{src: extractCacheHeadlineLines(strings.Join(bars, "\n"))})
	if len(k.Defects) != 0 {
		t.Errorf("generator source carries unlabelled cache headlines: %v", k.Defects)
	}
}

func TestLiveTreeFloorIsZero(t *testing.T) {
	// The regression sentinel: the real reporting surfaces must stay provenance-honest.
	p := Build("../..")
	if got := p.Corpus[DebtKey]; got != CleanFloor {
		t.Errorf("conflation debt rose above %d: %v (%s)", CleanFloor, got, p.Reason)
	}
	if !p.OK {
		t.Errorf("disciplined tree should be ok, reason=%q", p.Reason)
	}
	if got, _ := p.Corpus["external_values_seen"].(int); got <= 0 {
		t.Errorf("external_values_seen=%v, want > 0 (dynamically discovered surfaces must not silently scan 0 strings)", p.Corpus["external_values_seen"])
	}
	if got, _ := p.Corpus["surfaces"].(int); got <= 2 {
		t.Errorf("surfaces=%v, want > 2 (must dynamically discover metrics*.go and guard*.go)", p.Corpus["surfaces"])
	}
}

func TestZeroZeroNegativeControl_NoExternalValuesIsDebt(t *testing.T) {
	k := kpiProvenanceLabeled(map[string][]string{"empty/metrics.go": {}})
	if len(k.Defects) == 0 || !strings.Contains(k.Defects[0], "ZERO_SURFACE_EXAMINED") {
		t.Fatalf("0/0 external-value scan must emit ZERO_SURFACE_EXAMINED defect, got %+v", k)
	}
	if k.Score != 0.0 {
		t.Fatalf("0/0 provenance_labeled score=%v, want 0", k.Score)
	}

	kv := kpiValuationBasisLabeled(map[string][]string{})
	if len(kv.Defects) == 0 || !strings.Contains(kv.Defects[0], "ZERO_SURFACE_EXAMINED") {
		t.Fatalf("0/0 valuation_basis_labeled scan must emit ZERO_SURFACE_EXAMINED defect, got %+v", kv)
	}
	if kv.Score != 0.0 {
		t.Fatalf("0/0 valuation_basis_labeled score=%v, want 0", kv.Score)
	}

	p := Build(t.TempDir())
	if p.OK {
		t.Fatalf("empty root must fail closed (OK=false), got %+v", p)
	}
	if debt, _ := p.Corpus[DebtKey].(int); debt <= 0 {
		t.Fatalf("empty root conflation_debt=%v, want > 0", p.Corpus[DebtKey])
	}
}

func TestValuationBasisLabeled_UnlabeledCacheDollarIsDebt(t *testing.T) {
	// The pre-B1 report: a compaction dollar booked with no basis -- the reader cannot tell
	// 1.0x full-input from 0.1x cache-read marginal (the ~7.7x warm overvaluation #2794/#2798).
	surfaces := map[string][]string{"x/metrics.go": {
		"fak compaction saved $0.42 this session (fak_share of the cache economy)."}}
	k := kpiValuationBasisLabeled(surfaces)
	if len(k.Defects) == 0 {
		t.Error("a cache-value dollar with no valuation_basis must be debt")
	}
	if k.Score >= 100.0 {
		t.Errorf("score should drop below 100 on a defect, got %v", k.Score)
	}
}

func TestValuationBasisLabeled_BasisLabeledCacheDollarIsClean(t *testing.T) {
	// The post-B1 report: the same dollar naming its basis is honest.
	surfaces := map[string][]string{"x/metrics.go": {
		"fak compaction saved $0.42 this session (valuation_basis=CACHE_READ_MARGINAL, shed priced 0.1x on warm reads)."}}
	k := kpiValuationBasisLabeled(surfaces)
	if len(k.Defects) != 0 {
		t.Errorf("a basis-labeled cache dollar is honest, got defects %v", k.Defects)
	}
	if k.Score != 100.0 {
		t.Errorf("clean score=%v want 100", k.Score)
	}
}

func TestValuationBasisLabeled_TokenEquivSavingIsNotADollarClaim(t *testing.T) {
	// A raw token-equivalent saving (no $) is graded by the owner/provenance KPIs, not this one
	// -- this KPI must fire ONLY on a dollar figure, so it never over-flags the live tree.
	surfaces := map[string][]string{"x/metrics.go": {
		"WITNESSED fak-authored token savings (compaction shed + in-kernel KV-prefix reuse)."}}
	k := kpiValuationBasisLabeled(surfaces)
	if len(k.Defects) != 0 {
		t.Errorf("a token-equivalent saving is not a dollar claim, got %v", k.Defects)
	}
	if k.Score != 100.0 {
		t.Errorf("clean score=%v want 100", k.Score)
	}
}

func TestValuationBasisLabeled_NonCacheDollarIgnored(t *testing.T) {
	// A dollar with no cache-savings context (a handoff env-var reference) is not a cache-value
	// claim -- the context gate is why the disciplined live tree stays at debt 0.
	surfaces := map[string][]string{"x/guard.go": {
		"fak guard: task handoff Stop gate; child sees $%s"}}
	k := kpiValuationBasisLabeled(surfaces)
	if len(k.Defects) != 0 {
		t.Errorf("a non-cache dollar (env ref) must not be a valuation-basis defect, got %v", k.Defects)
	}
}

func containsSubstr(ss []string, sub string) bool {
	for _, s := range ss {
		if strings.Contains(s, sub) {
			return true
		}
	}
	return false
}
