package gateway

import (
	"strings"
	"testing"
	"time"

	"github.com/anthony-chaudhary/fak/internal/resume"
)

func newResumeProjServer() *Server {
	return &Server{metrics: newGatewayMetrics(time.Now())}
}

func opusPricing() resume.Pricing {
	return resume.Pricing{InputPerMTokUSD: 5, OutputPerMTokUSD: 25}
}

func TestComputeResumeProjectionResidual_ColdMatchesCalibratedProjection(t *testing.T) {
	const resident = 250_000
	in := resume.Input{ResidentTokens: resident, IdleSeconds: 7200, TTL: resume.TTL5m, Pricing: opusPricing()}

	creation := resident * 852 / 1000 // == 213000 for resident == 250000
	input := resident - creation
	observed := CacheUsage{InputTokens: input, CacheCreationTokens: creation, CacheReadTokens: 0, WriteTTL: CacheTTL5m}

	r := computeResumeProjectionResidual(in, observed)

	if r.Posture != resume.PostureCold {
		t.Fatalf("idle 7200s on a 300s TTL must project COLD, got %s", r.Posture)
	}
	if r.Recommended != resume.StrategyCut {
		t.Fatalf("a 250k cold resume must recommend CUT (cut-by-default), got %s", r.Recommended)
	}
	if r.ProjectedColdWriteShare != resume.ColdWriteShare {
		t.Fatalf("projected cold-write share must echo the calibrated constant %v, got %v", resume.ColdWriteShare, r.ProjectedColdWriteShare)
	}
	if abs(r.ColdWriteShareResidual) > 1e-6 {
		t.Fatalf("share residual must be ~0 when observed share equals the calibrated share, got %v", r.ColdWriteShareResidual)
	}
	if abs(r.PromptCostDeltaUSD) > 1e-6 {
		t.Fatalf("cost residual must be ~0 when the observed bill matches the calibrated projection, got %v (projected=%v observed=%v)",
			r.PromptCostDeltaUSD, r.ProjectedPromptCostUSD, r.ObservedPromptCostUSD)
	}
	if r.ProjectedPromptCostUSD <= 0 || r.ObservedPromptCostUSD <= 0 {
		t.Fatalf("a 250k cold re-prefill must carry a positive prompt cost, got projected=%v observed=%v", r.ProjectedPromptCostUSD, r.ObservedPromptCostUSD)
	}
}

func TestComputeResumeProjectionResidual_WarmPostureProjectsCacheRead(t *testing.T) {
	const resident = 200_000
	in := resume.Input{ResidentTokens: resident, IdleSeconds: 60, TTL: resume.TTL5m, Pricing: opusPricing()}
	observed := CacheUsage{InputTokens: 30_000, CacheCreationTokens: 170_000, WriteTTL: CacheTTL5m}

	r := computeResumeProjectionResidual(in, observed)
	if r.Posture != resume.PostureWarm {
		t.Fatalf("idle 60s within a 300s TTL must project WARM, got %s", r.Posture)
	}
	wantWarm := float64(resident) * perToken(in.Pricing.InputPerMTokUSD) * CacheReadMultiplier
	if abs(r.ProjectedPromptCostUSD-wantWarm) > 1e-9 {
		t.Fatalf("warm projected prompt cost must be a 0.1x read of the resident (%v), got %v", wantWarm, r.ProjectedPromptCostUSD)
	}
	if r.PromptCostDeltaUSD <= 0 {
		t.Fatalf("a cold re-prefill against a WARM projection must read a positive cost residual (live proj=warm obs=cold), got %v", r.PromptCostDeltaUSD)
	}
}

func TestObserveResumeProjection_RecordsRowMetricAndLog(t *testing.T) {
	var sb strings.Builder
	s := newResumeProjServer()
	s.logf = func(format string, args ...any) {
		if len(args) == 1 {
			if b, ok := args[0].([]byte); ok {
				sb.Write(b)
				sb.WriteByte('\n')
				return
			}
		}
		sb.WriteString(strings.TrimSpace(format))
		sb.WriteByte('\n')
	}

	in := resume.Input{ResidentTokens: 250_000, IdleSeconds: 7200, TTL: resume.TTL5m, Pricing: opusPricing()}
	observed := CacheUsage{InputTokens: 37_000, CacheCreationTokens: 213_000, WriteTTL: CacheTTL5m}

	r := s.observeResumeProjection("trace-r1", in, observed)
	if r.Recommended != resume.StrategyCut || r.Posture != resume.PostureCold {
		t.Fatalf("expected the audit row to carry a COLD/CUT plan, got posture=%s rec=%s", r.Posture, r.Recommended)
	}

	snap := s.resumeProj.snapshot()
	if snap.boundaries != 1 {
		t.Fatalf("want 1 recorded boundary, got %d", snap.boundaries)
	}
	if snap.postures[string(resume.PostureCold)] != 1 {
		t.Fatalf("cold posture bucket must be 1, got %d", snap.postures[string(resume.PostureCold)])
	}
	if snap.strategies[string(resume.StrategyCut)] != 1 {
		t.Fatalf("cut strategy bucket must be 1, got %d", snap.strategies[string(resume.StrategyCut)])
	}

	out := sb.String()
	for _, want := range []string{
		`"event":"gateway_resume_projection"`,
		`"recommended":"cut"`,
		`"projected_prompt_cost_usd"`,
		`"observed_prompt_cost_usd"`,
		`"prompt_cost_delta_usd"`,
	} {
		if !strings.Contains(out, want) {
			t.Fatalf("audit row missing %q:\n%s", want, out)
		}
	}
}

func TestWriteResumeProjectionMetrics_DefaultOffThenRenders(t *testing.T) {
	s := newResumeProjServer()

	var off strings.Builder
	s.resumeProj.writeMetrics(&off)
	offOut := off.String()
	for _, want := range []string{
		`fak_gateway_resume_projection_boundaries_total 0`,
		`fak_gateway_resume_projection_posture_total{posture="cold"} 0`,
		`fak_gateway_resume_projection_posture_total{posture="warm"} 0`,
		`fak_gateway_resume_projection_posture_total{posture="unknown"} 0`,
		`fak_gateway_resume_projection_recommendation_total{strategy="resume_full"} 0`,
		`fak_gateway_resume_projection_recommendation_total{strategy="cut"} 0`,
		`fak_gateway_resume_projection_recommendation_total{strategy="reset"} 0`,
		`fak_gateway_resume_projection_cost_delta_usd `,
		`fak_gateway_resume_projection_cold_write_share_residual `,
	} {
		if !strings.Contains(offOut, want) {
			t.Fatalf("default-off render missing %q:\n%s", want, offOut)
		}
	}

	in := resume.Input{ResidentTokens: 250_000, IdleSeconds: 7200, TTL: resume.TTL5m, Pricing: opusPricing()}
	observed := CacheUsage{InputTokens: 37_000, CacheCreationTokens: 213_000, WriteTTL: CacheTTL5m}
	s.observeResumeProjection("trace-m", in, observed)

	var on strings.Builder
	s.resumeProj.writeMetrics(&on)
	onOut := on.String()
	if !strings.Contains(onOut, `fak_gateway_resume_projection_boundaries_total 1`) {
		t.Fatalf("after one boundary the counter must read 1:\n%s", onOut)
	}
	if !strings.Contains(onOut, `fak_gateway_resume_projection_posture_total{posture="cold"} 1`) {
		t.Fatalf("after one cold boundary the cold bucket must read 1:\n%s", onOut)
	}
	if !strings.Contains(onOut, `fak_gateway_resume_projection_recommendation_total{strategy="cut"} 1`) {
		t.Fatalf("after one cut recommendation the cut bucket must read 1:\n%s", onOut)
	}
}

func TestObserveResumeProjection_NilServerIsSafeNoop(t *testing.T) {
	var s *Server
	if r := s.observeResumeProjection("t", resume.Input{ResidentTokens: 1000, Pricing: opusPricing()}, CacheUsage{}); r != (ResumeProjectionResidual{}) {
		t.Fatalf("a nil server must be a safe no-op returning the zero residual, got %+v", r)
	}
}

func abs(f float64) float64 {
	if f < 0 {
		return -f
	}
	return f
}
