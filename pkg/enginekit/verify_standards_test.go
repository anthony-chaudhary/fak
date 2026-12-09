package enginekit_test

import (
	"bytes"
	"context"
	"encoding/json"
	"math"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/anthony-chaudhary/fak/pkg/enginekit"
)

func ptrFloat(v float64) *float64 {
	return &v
}

func TestAssessKLDivergence(t *testing.T) {
	cases := []struct {
		name string
		val  float64
		want enginekit.MetricBand
	}{
		{name: "pass_zero", val: 0, want: enginekit.BandPass},
		{name: "pass_boundary", val: 1e-4, want: enginekit.BandPass},
		{name: "tight", val: 4e-4, want: enginekit.BandTight},
		{name: "tight_boundary", val: 1e-3, want: enginekit.BandTight},
		{name: "caution", val: 4e-3, want: enginekit.BandCaution},
		{name: "caution_boundary", val: 1e-2, want: enginekit.BandCaution},
		{name: "poor", val: 3e-2, want: enginekit.BandPoor},
		{name: "fail_boundary", val: 5e-2, want: enginekit.BandFail},
		{name: "fail_negative", val: -1e-4, want: enginekit.BandFail},
		{name: "fail_nan", val: math.NaN(), want: enginekit.BandFail},
		{name: "fail_inf", val: math.Inf(1), want: enginekit.BandFail},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			got := enginekit.AssessKLDivergence(tc.val)
			if got.Band != tc.want {
				t.Fatalf("band = %q, want %q (assessment=%+v)", got.Band, tc.want, got)
			}
			if got.Metric != "kl_divergence" || got.Unit != "nats" {
				t.Fatalf("unexpected metadata: %+v", got)
			}
			if !strings.Contains(got.Formatted, "nats") {
				t.Fatalf("expected nats unit in formatted: %q", got.Formatted)
			}
			if !strings.Contains(got.Summary, "KL(ref||cand)") {
				t.Fatalf("expected KL(ref||cand) in summary: %q", got.Summary)
			}
			if !math.IsNaN(tc.val) && !math.IsInf(tc.val, 0) && tc.val >= 0 && !strings.Contains(got.Formatted, "e") {
				t.Fatalf("expected scientific notation in formatted: %q", got.Formatted)
			}
		})
	}
}

func TestAssessGreedyParity(t *testing.T) {
	cases := []struct {
		name string
		val  float64
		want enginekit.MetricBand
	}{
		{name: "pass_exact", val: 1.0, want: enginekit.BandPass},
		{name: "pass_boundary", val: 0.9999, want: enginekit.BandPass},
		{name: "tight", val: 0.995, want: enginekit.BandTight},
		{name: "caution", val: 0.975, want: enginekit.BandCaution},
		{name: "poor_92", val: 0.92, want: enginekit.BandPoor},
		{name: "fail_low", val: 0.85, want: enginekit.BandFail},
		{name: "fail_gt1", val: 1.01, want: enginekit.BandFail},
		{name: "fail_neg", val: -0.1, want: enginekit.BandFail},
		{name: "fail_nan", val: math.NaN(), want: enginekit.BandFail},
		{name: "fail_inf", val: math.Inf(-1), want: enginekit.BandFail},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			got := enginekit.AssessGreedyParity(tc.val)
			if got.Band != tc.want {
				t.Fatalf("band = %q, want %q (assessment=%+v)", got.Band, tc.want, got)
			}
		})
	}
	p92 := enginekit.AssessGreedyParity(0.92)
	if p92.Band != enginekit.BandPoor {
		t.Fatalf("0.92 band = %q, want poor", p92.Band)
	}
	if !strings.Contains(p92.Formatted, "12.5") || !strings.Contains(p92.Formatted, "64-tok exact") {
		t.Fatalf("expected diverge cadence and 64-tok exact match in formatted: %q", p92.Formatted)
	}
	if !strings.Contains(strings.ToLower(p92.Summary), "autoregressive") || !strings.Contains(strings.ToLower(p92.Summary), "poor") {
		t.Fatalf("expected autoregressive warning in summary: %q", p92.Summary)
	}
}

func TestAssessTopKOverlap(t *testing.T) {
	cases := []struct {
		name string
		val  float64
		k    int
		want enginekit.MetricBand
	}{
		{name: "pass", val: 0.995, k: 5, want: enginekit.BandPass},
		{name: "tight", val: 0.975, k: 5, want: enginekit.BandTight},
		{name: "caution", val: 0.955, k: 10, want: enginekit.BandCaution},
		{name: "poor_92_default_k", val: 0.92, k: 0, want: enginekit.BandPoor},
		{name: "fail", val: 0.80, k: 5, want: enginekit.BandFail},
		{name: "fail_out_of_range", val: 1.2, k: 5, want: enginekit.BandFail},
		{name: "fail_nan", val: math.NaN(), k: 5, want: enginekit.BandFail},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			got := enginekit.AssessTopKOverlap(tc.val, tc.k)
			if got.Band != tc.want {
				t.Fatalf("band = %q, want %q", got.Band, tc.want)
			}
		})
	}
	p92 := enginekit.AssessTopKOverlap(0.92, 0)
	if !strings.Contains(p92.Formatted, "top-5") || !strings.Contains(p92.Formatted, "0.40/5") {
		t.Fatalf("expected default top-5 and 0.40/5 dropped slots in formatted: %q", p92.Formatted)
	}
}

func TestAssessCosineMaxAbsRelL2AndSpecAccept(t *testing.T) {
	if got := enginekit.AssessCosineSimilarity(0.999995); got.Band != enginekit.BandPass || !strings.Contains(got.Formatted, "5 nines") || !strings.Contains(got.Formatted, "1-cos=") {
		t.Fatalf("unexpected cosine pass: %+v", got)
	}
	if got := enginekit.AssessCosineSimilarity(0.99995); got.Band != enginekit.BandTight || !strings.Contains(got.Formatted, "4 nines") {
		t.Fatalf("unexpected cosine tight: %+v", got)
	}
	if got := enginekit.AssessCosineSimilarity(0.9995); got.Band != enginekit.BandCaution || !strings.Contains(got.Formatted, "3 nines") {
		t.Fatalf("unexpected cosine caution: %+v", got)
	}
	if got := enginekit.AssessCosineSimilarity(0.995); got.Band != enginekit.BandPoor || !strings.Contains(got.Formatted, "2 nines") {
		t.Fatalf("unexpected cosine poor: %+v", got)
	}
	if got := enginekit.AssessCosineSimilarity(0.95); got.Band != enginekit.BandFail {
		t.Fatalf("unexpected cosine fail: %+v", got)
	}
	if got := enginekit.AssessCosineSimilarity(-1.1); got.Band != enginekit.BandFail {
		t.Fatalf("expected out-of-range cosine fail: %+v", got)
	}

	if got := enginekit.AssessMaxAbsDiff(1e-6); got.Band != enginekit.BandPass || !strings.Contains(got.Formatted, "e") {
		t.Fatalf("unexpected max_abs_diff pass: %+v", got)
	}
	if got := enginekit.AssessMaxAbsDiff(1e-3); got.Band != enginekit.BandTight {
		t.Fatalf("unexpected max_abs_diff tight: %+v", got)
	}
	if got := enginekit.AssessMaxAbsDiff(1e-2); got.Band != enginekit.BandCaution {
		t.Fatalf("unexpected max_abs_diff caution: %+v", got)
	}
	if got := enginekit.AssessMaxAbsDiff(5e-2); got.Band != enginekit.BandPoor {
		t.Fatalf("unexpected max_abs_diff poor: %+v", got)
	}
	if got := enginekit.AssessMaxAbsDiff(1e-1); got.Band != enginekit.BandFail {
		t.Fatalf("unexpected max_abs_diff fail: %+v", got)
	}
	if got := enginekit.AssessMaxAbsDiff(math.Inf(1)); got.Band != enginekit.BandFail {
		t.Fatalf("expected inf max_abs_diff fail: %+v", got)
	}

	if got := enginekit.AssessRelativeL2(1e-4); got.Band != enginekit.BandPass || !strings.Contains(got.Formatted, "e") {
		t.Fatalf("unexpected relative_l2 pass: %+v", got)
	}
	if got := enginekit.AssessRelativeL2(1e-2); got.Band != enginekit.BandTight {
		t.Fatalf("unexpected relative_l2 tight: %+v", got)
	}
	if got := enginekit.AssessRelativeL2(5e-2); got.Band != enginekit.BandCaution {
		t.Fatalf("unexpected relative_l2 caution: %+v", got)
	}
	if got := enginekit.AssessRelativeL2(8e-2); got.Band != enginekit.BandPoor {
		t.Fatalf("unexpected relative_l2 poor: %+v", got)
	}
	if got := enginekit.AssessRelativeL2(1e-1); got.Band != enginekit.BandFail {
		t.Fatalf("unexpected relative_l2 fail: %+v", got)
	}
	if got := enginekit.AssessRelativeL2(-0.01); got.Band != enginekit.BandFail {
		t.Fatalf("expected negative relative_l2 fail: %+v", got)
	}

	if got := enginekit.AssessSpecAcceptRate(0.80); got.Band != enginekit.BandPass || !strings.Contains(strings.ToLower(got.Summary), "lossless") {
		t.Fatalf("unexpected spec_accept_rate pass: %+v", got)
	}
	if got := enginekit.AssessSpecAcceptRate(0.65); got.Band != enginekit.BandTight || !strings.Contains(got.Summary, "NOT a quality loss") {
		t.Fatalf("unexpected spec_accept_rate tight: %+v", got)
	}
	if got := enginekit.AssessSpecAcceptRate(0.40); got.Band != enginekit.BandCaution {
		t.Fatalf("unexpected spec_accept_rate caution: %+v", got)
	}
	if got := enginekit.AssessSpecAcceptRate(0.20); got.Band != enginekit.BandPoor {
		t.Fatalf("unexpected spec_accept_rate poor: %+v", got)
	}
	if got := enginekit.AssessSpecAcceptRate(1.5); got.Band != enginekit.BandFail {
		t.Fatalf("expected out-of-range spec_accept_rate fail: %+v", got)
	}
}

func TestVerificationStandardsAndFamiliarMentalModel(t *testing.T) {
	stds := enginekit.VerificationStandards()
	if len(stds) != 7 {
		t.Fatalf("len(VerificationStandards) = %d, want 7", len(stds))
	}
	seen := make(map[string]bool, 7)
	for _, s := range stds {
		if s.Metric == "" || s.Unit == "" || s.Direction == "" || s.LosslessBar == "" || s.QuantBar == "" || s.WarningBar == "" || s.CommonTrap == "" {
			t.Fatalf("incomplete standard doc: %+v", s)
		}
		seen[s.Metric] = true
	}
	for _, want := range []string{"kl_divergence", "greedy_parity", "topk_overlap", "cosine_similarity", "max_abs_diff", "relative_l2", "spec_accept_rate"} {
		if !seen[want] {
			t.Fatalf("missing metric standard %q", want)
		}
	}

	mm := enginekit.FamiliarMentalModel()
	wantKeys := []string{
		"create_vite_scaffold",
		"vite_or_fastapi_dev",
		"react_fast_refresh_hmr",
		"vite_error_overlay",
		"fastapi_openapi_json",
		"fastapi_swagger_docs",
		"react_hooks_or_middleware",
		"package_lock_json",
	}
	if len(mm) != len(wantKeys) {
		t.Fatalf("len(FamiliarMentalModel) = %d, want %d", len(mm), len(wantKeys))
	}
	for _, k := range wantKeys {
		if strings.TrimSpace(mm[k]) == "" {
			t.Fatalf("missing or empty FamiliarMentalModel[%q]", k)
		}
	}
}

func TestParityReportPopulateAssessmentsAndDigestMismatch(t *testing.T) {
	pr := enginekit.ParityReport{
		Checked:          true,
		Passed:           false,
		OracleDigest:     "sha256:oracle1111111111111111",
		CandidateDigest:  "sha256:cand2222222222222222",
		MaxDiff:          1.0,
		KLDivergenceNats: ptrFloat(4e-4),
		TopKOverlap:      ptrFloat(0.92),
		TopK:             5,
		GreedyMatchRatio: ptrFloat(0.92),
		CosineMin:        ptrFloat(0.99995),
		Reason:           "candidate output digest mismatch",
	}
	pr.PopulateAssessments()

	byMetric := make(map[string]enginekit.MetricAssessment, len(pr.Assessments))
	for _, a := range pr.Assessments {
		byMetric[a.Metric] = a
	}
	if _, hasMaxAbs := byMetric["max_abs_diff"]; hasMaxAbs {
		t.Fatalf("did not expect fake max_abs_diff assessment on digest mismatch: %+v", pr.Assessments)
	}
	od, ok := byMetric["output_digest_parity"]
	if !ok || od.Band != enginekit.BandFail {
		t.Fatalf("expected output_digest_parity BandFail, got %+v", byMetric["output_digest_parity"])
	}
	if byMetric["kl_divergence"].Band != enginekit.BandTight {
		t.Fatalf("expected kl_divergence tight, got %+v", byMetric["kl_divergence"])
	}
	if byMetric["greedy_parity"].Band != enginekit.BandPoor {
		t.Fatalf("expected greedy_parity poor, got %+v", byMetric["greedy_parity"])
	}
	if byMetric["topk_overlap"].Band != enginekit.BandPoor {
		t.Fatalf("expected topk_overlap poor, got %+v", byMetric["topk_overlap"])
	}
	if byMetric["cosine_similarity"].Band != enginekit.BandTight {
		t.Fatalf("expected cosine_similarity tight, got %+v", byMetric["cosine_similarity"])
	}

	eng, err := validBaseBuilder().Build()
	if err != nil {
		t.Fatalf("Build: %v", err)
	}
	runner := enginekit.NewRunner(eng, enginekit.Hooks{
		DecodeStep: func(_ context.Context, _ enginekit.EngineSpec, req enginekit.TurnRequest, _ enginekit.ScheduleDecision, _ enginekit.ControlState) (enginekit.DecodeResult, error) {
			return enginekit.DecodeResult{Tokens: 2, Text: "oracle:" + req.Prompt, TauMsPerTok: 5}, nil
		},
	})
	rec, err := runner.HotReload(context.Background(), enginekit.HotReloadRequest{
		ComponentID:   "decode-v1",
		Plane:         enginekit.PlaneDecoding,
		RequireParity: true,
		Hook: &enginekit.Hooks{
			DecodeStep: func(_ context.Context, _ enginekit.EngineSpec, req enginekit.TurnRequest, _ enginekit.ScheduleDecision, _ enginekit.ControlState) (enginekit.DecodeResult, error) {
				return enginekit.DecodeResult{Tokens: 2, Text: "cand:" + req.Prompt, TauMsPerTok: 4}, nil
			},
		},
	})
	if err != nil {
		t.Fatalf("HotReload: %v", err)
	}
	if rec.Parity.MaxDiff != 1.0 || rec.Parity.Passed {
		t.Fatalf("expected MaxDiff=1.0 digest mismatch failure, got %+v", rec.Parity)
	}
	if len(rec.Parity.Assessments) != 1 || rec.Parity.Assessments[0].Metric != "output_digest_parity" || rec.Parity.Assessments[0].Band != enginekit.BandFail {
		t.Fatalf("expected single output_digest_parity BandFail assessment, got %+v", rec.Parity.Assessments)
	}
}

func TestSchemaAndSelfcheckVerificationSurface(t *testing.T) {
	eng, err := validBaseBuilder().Build()
	if err != nil {
		t.Fatalf("Build: %v", err)
	}
	runner := enginekit.NewRunner(eng, enginekit.Hooks{})

	var buf bytes.Buffer
	report, err := runner.Selfcheck(context.Background(), &buf)
	if err != nil {
		t.Fatalf("Selfcheck: %v", err)
	}
	if report.EvidenceClass != "sw_verified" {
		t.Fatalf("EvidenceClass = %q, want sw_verified", report.EvidenceClass)
	}

	h := enginekit.NewHTTPHandler(runner)
	req := httptest.NewRequest(http.MethodGet, "/v1/engine/schema", nil)
	rec := httptest.NewRecorder()
	h.ServeHTTP(rec, req)
	if rec.Code != http.StatusOK {
		t.Fatalf("schema status = %d", rec.Code)
	}
	var schema enginekit.EngineSchema
	if err := json.Unmarshal(rec.Body.Bytes(), &schema); err != nil {
		t.Fatalf("Unmarshal schema: %v", err)
	}
	if len(schema.FamiliarAnalogies) != 8 {
		t.Fatalf("FamiliarAnalogies len = %d, want 8", len(schema.FamiliarAnalogies))
	}
	if len(schema.VerificationStandards) != 7 {
		t.Fatalf("VerificationStandards len = %d, want 7", len(schema.VerificationStandards))
	}
	desc := make(map[string]string, len(schema.Endpoints))
	for _, ep := range schema.Endpoints {
		desc[ep.Path] = ep.Description
	}
	if !strings.Contains(desc["/v1/engine/schema"], "FastAPI") {
		t.Fatalf("expected FastAPI analogy on /v1/engine/schema: %q", desc["/v1/engine/schema"])
	}
	if !strings.Contains(desc["/v1/engine/events"], "Vite") {
		t.Fatalf("expected Vite analogy on /v1/engine/events: %q", desc["/v1/engine/events"])
	}
	if !strings.Contains(desc["/v1/engine/mcp"], "Swagger") {
		t.Fatalf("expected Swagger analogy on /v1/engine/mcp: %q", desc["/v1/engine/mcp"])
	}
}
