package rsi

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"strings"
	"time"

	"github.com/anthony-chaudhary/fak/pkg/enginekit"
)

type Proposer interface {
	Name() string
	Propose(ctx context.Context, input ProposalInput) (Proposal, error)
}

type Evaluator interface {
	Evaluate(ctx context.Context, client *Client, obj Objective) (EvalResult, error)
}

type LoopConfig struct {
	TargetURL string
	Objective Objective
	MaxRounds int
	Proposer  Proposer
	Evaluator Evaluator
	Client    *Client
}

type TelemetrySnapshot struct {
	ContractVersion    string                       `json:"contract_version"`
	EngineID           string                       `json:"engine_id"`
	SpecDigest         string                       `json:"spec_digest"`
	ControlState       enginekit.ControlState       `json:"control_state"`
	ActivePolicy       enginekit.ExternalPolicy     `json:"active_policy"`
	PolicyHistoryDepth int                          `json:"policy_history_depth"`
	Telemetry          enginekit.TrafficObservation `json:"telemetry"`
}

type SpecSnapshot struct {
	ContractVersion string                 `json:"contract_version"`
	SpecDigest      string                 `json:"spec_digest"`
	Spec            enginekit.EngineSpec   `json:"spec"`
	ControlState    enginekit.ControlState `json:"control_state"`
}

type Client struct {
	BaseURL string
	HTTP    *http.Client
}

func NewClient(baseURL string) *Client {
	return &Client{
		BaseURL: strings.TrimRight(strings.TrimSpace(baseURL), "/"),
		HTTP:    &http.Client{Timeout: 15 * time.Second},
	}
}

func (c *Client) httpClient() *http.Client {
	if c.HTTP != nil {
		return c.HTTP
	}
	return &http.Client{Timeout: 15 * time.Second}
}

func (c *Client) GetSpec(ctx context.Context) (SpecSnapshot, error) {
	var out SpecSnapshot
	if err := c.doJSON(ctx, http.MethodGet, "/v1/engine/spec", nil, &out); err != nil {
		return SpecSnapshot{}, err
	}
	return out, nil
}

func (c *Client) GetTelemetry(ctx context.Context) (TelemetrySnapshot, error) {
	var out TelemetrySnapshot
	if err := c.doJSON(ctx, http.MethodGet, "/v1/engine/telemetry", nil, &out); err != nil {
		return TelemetrySnapshot{}, err
	}
	return out, nil
}

func (c *Client) ApplyPolicy(ctx context.Context, policy enginekit.ExternalPolicy) (enginekit.PolicyTransition, int, error) {
	var out enginekit.PolicyTransition
	status, body, err := c.doRaw(ctx, http.MethodPost, "/v1/engine/rsi/policy", policy)
	if err != nil {
		return enginekit.PolicyTransition{}, 0, err
	}
	if status < 200 || status >= 300 {
		return enginekit.PolicyTransition{}, status, fmt.Errorf("apply policy HTTP %d: %s", status, strings.TrimSpace(string(body)))
	}
	if err := json.Unmarshal(body, &out); err != nil {
		return enginekit.PolicyTransition{}, status, err
	}
	return out, status, nil
}

func (c *Client) RevertPolicy(ctx context.Context) (enginekit.PolicyTransition, error) {
	var out enginekit.PolicyTransition
	if err := c.doJSON(ctx, http.MethodPost, "/v1/engine/rsi/revert", map[string]any{}, &out); err != nil {
		return enginekit.PolicyTransition{}, err
	}
	return out, nil
}

func (c *Client) ChatCompletion(ctx context.Context, prompt string, maxTokens int, workload, tenantID, sessionID string) (int, error) {
	payload := map[string]any{
		"messages": []map[string]string{
			{"role": "user", "content": prompt},
		},
		"max_tokens": maxTokens,
		"workload":   workload,
		"tenant_id":  tenantID,
		"session_id": sessionID,
	}
	raw, err := json.Marshal(payload)
	if err != nil {
		return 0, err
	}
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, c.BaseURL+"/v1/chat/completions", bytes.NewReader(raw))
	if err != nil {
		return 0, err
	}
	req.Header.Set("Content-Type", "application/json")
	if workload != "" {
		req.Header.Set("X-Fak-Workload", workload)
	}
	resp, err := c.httpClient().Do(req)
	if err != nil {
		return 0, err
	}
	defer resp.Body.Close()
	_, _ = io.Copy(io.Discard, resp.Body)
	return resp.StatusCode, nil
}

func (c *Client) doJSON(ctx context.Context, method, path string, in, out any) error {
	status, body, err := c.doRaw(ctx, method, path, in)
	if err != nil {
		return err
	}
	if status < 200 || status >= 300 {
		return fmt.Errorf("%s %s HTTP %d: %s", method, path, status, strings.TrimSpace(string(body)))
	}
	if out != nil {
		if err := json.Unmarshal(body, out); err != nil {
			return err
		}
	}
	return nil
}

func (c *Client) doRaw(ctx context.Context, method, path string, in any) (int, []byte, error) {
	var bodyReader io.Reader
	if in != nil {
		raw, err := json.Marshal(in)
		if err != nil {
			return 0, nil, err
		}
		bodyReader = bytes.NewReader(raw)
	}
	req, err := http.NewRequestWithContext(ctx, method, c.BaseURL+path, bodyReader)
	if err != nil {
		return 0, nil, err
	}
	if in != nil {
		req.Header.Set("Content-Type", "application/json")
	}
	resp, err := c.httpClient().Do(req)
	if err != nil {
		return 0, nil, err
	}
	defer resp.Body.Close()
	body, err := io.ReadAll(io.LimitReader(resp.Body, 4<<20))
	if err != nil {
		return resp.StatusCode, nil, err
	}
	return resp.StatusCode, body, nil
}

type Driver struct{}

func NewDriver() *Driver {
	return &Driver{}
}

func (d *Driver) Run(ctx context.Context, cfg LoopConfig) (LoopReport, error) {
	if cfg.TargetURL == "" && cfg.Client == nil {
		return LoopReport{}, errors.New("TargetURL or Client is required")
	}
	if cfg.Proposer == nil {
		return LoopReport{}, errors.New("Proposer is required")
	}
	if cfg.Evaluator == nil {
		return LoopReport{}, errors.New("Evaluator is required")
	}
	if cfg.MaxRounds <= 0 {
		cfg.MaxRounds = 3
	}
	if cfg.Objective.Direction == "" {
		cfg.Objective.Direction = "minimize"
	}

	client := cfg.Client
	if client == nil {
		client = NewClient(cfg.TargetURL)
	}

	specSnap, err := client.GetSpec(ctx)
	if err != nil {
		return LoopReport{}, fmt.Errorf("get spec: %w", err)
	}
	baseEval, err := cfg.Evaluator.Evaluate(ctx, client, cfg.Objective)
	if err != nil {
		return LoopReport{}, fmt.Errorf("baseline evaluate: %w", err)
	}
	telSnap, err := client.GetTelemetry(ctx)
	if err != nil {
		return LoopReport{}, fmt.Errorf("baseline telemetry: %w", err)
	}

	report := LoopReport{
		Schema:            ReportSchema,
		TargetURL:         client.BaseURL,
		EngineID:          specSnap.Spec.ID,
		SpecDigest:        specSnap.SpecDigest,
		Objective:         cfg.Objective,
		ProposerName:      cfg.Proposer.Name(),
		BaselineScore:     baseEval.Score,
		FinalScore:        baseEval.Score,
		FinalPolicyDigest: telSnap.ActivePolicy.PolicyDigest,
	}

	incumbentScore := baseEval.Score
	activeDigest := telSnap.ActivePolicy.PolicyDigest

	for round := 1; round <= cfg.MaxRounds; round++ {
		telSnap, err = client.GetTelemetry(ctx)
		if err != nil {
			return report, fmt.Errorf("round %d telemetry: %w", round, err)
		}
		prop, err := cfg.Proposer.Propose(ctx, ProposalInput{
			Round:        round,
			Objective:    cfg.Objective,
			Spec:         specSnap.Spec,
			ControlState: telSnap.ControlState,
			ActivePolicy: telSnap.ActivePolicy,
			Observation:  baseEval.Observation,
			PriorRounds:  append([]RoundReceipt(nil), report.Rounds...),
		})
		if err != nil {
			return report, fmt.Errorf("round %d propose: %w", round, err)
		}

		tr, status, applyErr := client.ApplyPolicy(ctx, prop.Policy)
		if applyErr != nil {
			receipt := RoundReceipt{
				Round:             round,
				Hypothesis:        prop.Hypothesis,
				BaselineScore:     incumbentScore,
				CandidateScore:    incumbentScore,
				Decision:          "rejected",
				Reason:            fmt.Sprintf("policy rejected (status=%d): %v", status, applyErr),
				ActiveDigestAfter: activeDigest,
			}
			report.RejectedRounds++
			report.Rounds = append(report.Rounds, receipt)
			continue
		}

		candEval, evalErr := cfg.Evaluator.Evaluate(ctx, client, cfg.Objective)
		if evalErr != nil {
			_, _ = client.RevertPolicy(ctx)
			return report, fmt.Errorf("round %d evaluate: %w", round, evalErr)
		}

		deltaPct := improvementPct(incumbentScore, candEval.Score, cfg.Objective.Direction)
		improved := len(candEval.GateFailures) == 0 && deltaPct >= cfg.Objective.MinImprovementPct && isStrictlyBetter(incumbentScore, candEval.Score, cfg.Objective.Direction)

		if improved {
			incumbentScore = candEval.Score
			activeDigest = tr.NewDigest
			baseEval = candEval
			report.KeptRounds++
			report.Rounds = append(report.Rounds, RoundReceipt{
				Round:             round,
				Hypothesis:        prop.Hypothesis,
				CandidateDigest:   tr.NewDigest,
				BaselineScore:     report.FinalScore,
				CandidateScore:    candEval.Score,
				DeltaPct:          deltaPct,
				Decision:          "keep",
				Reason:            fmt.Sprintf("improved %s by %.2f%%", cfg.Objective.TargetMetric, deltaPct),
				ActiveDigestAfter: activeDigest,
			})
			report.FinalScore = candEval.Score
		} else {
			rev, revErr := client.RevertPolicy(ctx)
			if revErr != nil {
				return report, fmt.Errorf("round %d revert: %w", round, revErr)
			}
			activeDigest = rev.NewDigest
			reason := fmt.Sprintf("no improvement (delta=%.2f%%)", deltaPct)
			if len(candEval.GateFailures) > 0 {
				reason = "gate failures: " + strings.Join(candEval.GateFailures, "; ")
			}
			report.RevertedRounds++
			report.Rounds = append(report.Rounds, RoundReceipt{
				Round:             round,
				Hypothesis:        prop.Hypothesis,
				CandidateDigest:   tr.NewDigest,
				BaselineScore:     incumbentScore,
				CandidateScore:    candEval.Score,
				DeltaPct:          deltaPct,
				GateFailures:      candEval.GateFailures,
				Decision:          "revert",
				Reason:            reason,
				ActiveDigestAfter: activeDigest,
			})
		}
	}

	report.FinalPolicyDigest = activeDigest
	report.ImprovementPct = improvementPct(report.BaselineScore, report.FinalScore, cfg.Objective.Direction)
	report.Passed = len(report.Rounds) > 0
	return report, nil
}

func isStrictlyBetter(baseline, candidate float64, direction string) bool {
	if strings.EqualFold(direction, "maximize") {
		return candidate > baseline
	}
	return candidate < baseline
}

func improvementPct(baseline, candidate float64, direction string) float64 {
	if baseline == 0 {
		return 0
	}
	if strings.EqualFold(direction, "maximize") {
		return ((candidate - baseline) / absFloat(baseline)) * 100.0
	}
	return ((baseline - candidate) / absFloat(baseline)) * 100.0
}

func absFloat(v float64) float64 {
	if v < 0 {
		return -v
	}
	return v
}
