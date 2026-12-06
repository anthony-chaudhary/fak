package rsi

import (
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"strings"
	"sync"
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
	BaseURL     string
	HTTP        *http.Client
	once        sync.Once
	defaultHTTP *http.Client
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
	c.once.Do(func() {
		c.defaultHTTP = &http.Client{Timeout: 15 * time.Second}
	})
	return c.defaultHTTP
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

type loopState struct {
	client          *Client
	cfg             LoopConfig
	specSnap        SpecSnapshot
	baseEval        EvalResult
	incumbentScore  float64
	activeDigest    string
	bestPolicy      enginekit.ExternalPolicy
	seen            map[string]bool
	seenDigests     []string
	failureLessons  []string
	noImproveStreak int
	report          LoopReport
}

type batchCandidate struct {
	prop     Proposal
	digest   string
	tr       enginekit.PolicyTransition
	eval     EvalResult
	deltaPct float64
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

	start := time.Now()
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

	state := &loopState{
		client:         client,
		cfg:            cfg,
		specSnap:       specSnap,
		baseEval:       baseEval,
		incumbentScore: baseEval.Score,
		activeDigest:   telSnap.ActivePolicy.PolicyDigest,
		bestPolicy:     telSnap.ActivePolicy,
		seen:           make(map[string]bool),
		report: LoopReport{
			Schema:            ReportSchema,
			TargetURL:         client.BaseURL,
			EngineID:          specSnap.Spec.ID,
			SpecDigest:        specSnap.SpecDigest,
			Objective:         cfg.Objective,
			ProposerName:      cfg.Proposer.Name(),
			BaselineScore:     baseEval.Score,
			FinalScore:        baseEval.Score,
			FinalPolicyDigest: telSnap.ActivePolicy.PolicyDigest,
		},
	}

	if d0 := canonicalPolicyDigest(telSnap.ActivePolicy); d0 != "" {
		state.markSeen(d0)
	}
	if telSnap.ActivePolicy.PolicyDigest != "" {
		state.markSeen(telSnap.ActivePolicy.PolicyDigest)
	}

	batchProposer, isBatchProposer := cfg.Proposer.(BatchProposer)

	for round := 1; round <= cfg.MaxRounds; round++ {
		if round > 1 {
			telSnap, err = client.GetTelemetry(ctx)
			if err != nil {
				state.finalize(start)
				return state.report, fmt.Errorf("round %d telemetry: %w", round, err)
			}
		}

		input := ProposalInput{
			Round:           round,
			Objective:       cfg.Objective,
			Spec:            specSnap.Spec,
			ControlState:    telSnap.ControlState,
			ActivePolicy:    telSnap.ActivePolicy,
			BestScore:       state.incumbentScore,
			BestPolicy:      state.bestPolicy,
			SeenDigests:     append([]string(nil), state.seenDigests...),
			BottleneckHints: deriveBottleneckHints(state.baseEval.Observation, cfg.Objective.Invariants),
			FailureLessons:  append([]string(nil), state.failureLessons...),
			Observation:     state.baseEval.Observation,
			PriorRounds:     append([]RoundReceipt(nil), state.report.Rounds...),
		}

		var improved bool
		if cfg.BatchSize > 1 && isBatchProposer {
			improved, err = state.runBatchRound(ctx, round, batchProposer, input)
		} else {
			improved, err = state.runSingleRound(ctx, round, input)
		}
		if err != nil {
			state.finalize(start)
			return state.report, err
		}

		if improved {
			state.noImproveStreak = 0
		} else {
			state.noImproveStreak++
			if cfg.Patience > 0 && state.noImproveStreak >= cfg.Patience {
				state.report.EarlyStopped = true
				break
			}
		}
	}

	state.finalize(start)
	return state.report, nil
}

func (s *loopState) markSeen(digest string) {
	if digest == "" || s.seen[digest] {
		return
	}
	s.seen[digest] = true
	s.seenDigests = append(s.seenDigests, digest)
}

func (s *loopState) addFailureLesson(lesson string) {
	if lesson == "" {
		return
	}
	s.failureLessons = append(s.failureLessons, lesson)
}

func (s *loopState) finalize(start time.Time) {
	elapsedMs := float64(time.Since(start).Nanoseconds()) / 1e6
	if elapsedMs <= 0 {
		elapsedMs = 0.001
	}
	s.report.DurationMs = elapsedMs
	s.report.CandidatesPerSec = float64(s.report.EvaluatedCandidates) / (elapsedMs / 1000.0)
	if s.report.EvaluatedCandidates > 0 {
		s.report.UsefulProgressRate = float64(s.report.KeptRounds) / float64(s.report.EvaluatedCandidates)
	}
	s.report.FinalPolicyDigest = s.activeDigest
	s.report.ImprovementPct = improvementPct(s.report.BaselineScore, s.report.FinalScore, s.cfg.Objective.Direction)
	s.report.Passed = len(s.report.Rounds) > 0
}

func (s *loopState) runSingleRound(ctx context.Context, round int, input ProposalInput) (bool, error) {
	prop, err := s.cfg.Proposer.Propose(ctx, input)
	if err != nil {
		return false, fmt.Errorf("round %d propose: %w", round, err)
	}

	digest := canonicalPolicyDigest(prop.Policy)
	if !s.cfg.DisableDedup && digest != "" && s.seen[digest] {
		s.report.SkippedDuplicates++
		s.report.Rounds = append(s.report.Rounds, RoundReceipt{
			Round:             round,
			Hypothesis:        prop.Hypothesis,
			CandidateDigest:   digest,
			BaselineScore:     s.incumbentScore,
			CandidateScore:    s.incumbentScore,
			Decision:          "skipped",
			Reason:            "duplicate policy digest",
			ActiveDigestAfter: s.activeDigest,
		})
		return false, nil
	}
	s.markSeen(digest)

	tr, status, applyErr := s.client.ApplyPolicy(ctx, prop.Policy)
	if applyErr != nil {
		reason := fmt.Sprintf("policy rejected (status=%d): %v", status, applyErr)
		s.addFailureLesson(fmt.Sprintf("round %d rejected (%s): %s", round, prop.Hypothesis, reason))
		s.report.RejectedRounds++
		s.report.Rounds = append(s.report.Rounds, RoundReceipt{
			Round:             round,
			Hypothesis:        prop.Hypothesis,
			CandidateDigest:   digest,
			BaselineScore:     s.incumbentScore,
			CandidateScore:    s.incumbentScore,
			Decision:          "rejected",
			Reason:            reason,
			ActiveDigestAfter: s.activeDigest,
		})
		return false, nil
	}
	s.markSeen(tr.NewDigest)

	candEval, evalErr := s.cfg.Evaluator.Evaluate(ctx, s.client, s.cfg.Objective)
	s.report.EvaluatedCandidates++
	if evalErr != nil {
		_, _ = s.client.RevertPolicy(ctx)
		return false, fmt.Errorf("round %d evaluate: %w", round, evalErr)
	}

	deltaPct := improvementPct(s.incumbentScore, candEval.Score, s.cfg.Objective.Direction)
	improved := len(candEval.GateFailures) == 0 &&
		deltaPct >= s.cfg.Objective.MinImprovementPct &&
		isStrictlyBetter(s.incumbentScore, candEval.Score, s.cfg.Objective.Direction)

	if improved {
		prevScore := s.incumbentScore
		s.incumbentScore = candEval.Score
		s.activeDigest = tr.NewDigest
		s.baseEval = candEval
		s.bestPolicy = prop.Policy
		s.report.FinalScore = candEval.Score
		s.report.KeptRounds++
		s.report.Rounds = append(s.report.Rounds, RoundReceipt{
			Round:             round,
			Hypothesis:        prop.Hypothesis,
			CandidateDigest:   tr.NewDigest,
			BaselineScore:     prevScore,
			CandidateScore:    candEval.Score,
			DeltaPct:          deltaPct,
			Decision:          "keep",
			Reason:            fmt.Sprintf("improved %s by %.2f%%", s.cfg.Objective.TargetMetric, deltaPct),
			ActiveDigestAfter: s.activeDigest,
		})
		return true, nil
	}

	rev, revErr := s.client.RevertPolicy(ctx)
	if revErr != nil {
		return false, fmt.Errorf("round %d revert: %w", round, revErr)
	}
	s.activeDigest = rev.NewDigest
	reason := fmt.Sprintf("no improvement (delta=%.2f%%)", deltaPct)
	if len(candEval.GateFailures) > 0 {
		reason = "gate failures: " + strings.Join(candEval.GateFailures, "; ")
	}
	s.addFailureLesson(fmt.Sprintf("round %d reverted (%s): %s", round, prop.Hypothesis, reason))
	s.report.RevertedRounds++
	s.report.Rounds = append(s.report.Rounds, RoundReceipt{
		Round:             round,
		Hypothesis:        prop.Hypothesis,
		CandidateDigest:   tr.NewDigest,
		BaselineScore:     s.incumbentScore,
		CandidateScore:    candEval.Score,
		DeltaPct:          deltaPct,
		GateFailures:      candEval.GateFailures,
		Decision:          "revert",
		Reason:            reason,
		ActiveDigestAfter: s.activeDigest,
	})
	return false, nil
}

func (s *loopState) runBatchRound(ctx context.Context, round int, bp BatchProposer, input ProposalInput) (bool, error) {
	proposals, err := bp.ProposeBatch(ctx, input, s.cfg.BatchSize)
	if err != nil {
		return false, fmt.Errorf("round %d propose batch: %w", round, err)
	}

	var best *batchCandidate
	var lastFailed *batchCandidate
	var lastRejectReason string
	var lastRejectHypothesis string
	var lastRejectDigest string
	var lastEvalErr error
	var lastEvalErrHypothesis string
	var lastEvalErrDigest string
	evaluatedInBatch := 0

	for _, prop := range proposals {
		digest := canonicalPolicyDigest(prop.Policy)
		if !s.cfg.DisableDedup && digest != "" && s.seen[digest] {
			s.report.SkippedDuplicates++
			continue
		}
		s.markSeen(digest)

		tr, status, applyErr := s.client.ApplyPolicy(ctx, prop.Policy)
		if applyErr != nil {
			lastRejectReason = fmt.Sprintf("policy rejected (status=%d): %v", status, applyErr)
			lastRejectHypothesis = prop.Hypothesis
			lastRejectDigest = digest
			s.addFailureLesson(fmt.Sprintf("round %d rejected (%s): %s", round, prop.Hypothesis, lastRejectReason))
			continue
		}
		s.markSeen(tr.NewDigest)

		candEval, evalErr := s.cfg.Evaluator.Evaluate(ctx, s.client, s.cfg.Objective)
		s.report.EvaluatedCandidates++
		evaluatedInBatch++
		if evalErr != nil {
			if rev, revErr := s.client.RevertPolicy(ctx); revErr == nil {
				s.activeDigest = rev.NewDigest
			}
			lastEvalErr = evalErr
			lastEvalErrHypothesis = prop.Hypothesis
			lastEvalErrDigest = tr.NewDigest
			s.addFailureLesson(fmt.Sprintf("round %d eval error (%s): %v", round, prop.Hypothesis, evalErr))
			continue
		}

		rev, revErr := s.client.RevertPolicy(ctx)
		if revErr != nil {
			return false, fmt.Errorf("round %d revert: %w", round, revErr)
		}
		s.activeDigest = rev.NewDigest

		deltaPct := improvementPct(s.incumbentScore, candEval.Score, s.cfg.Objective.Direction)
		valid := len(candEval.GateFailures) == 0 &&
			deltaPct >= s.cfg.Objective.MinImprovementPct &&
			isStrictlyBetter(s.incumbentScore, candEval.Score, s.cfg.Objective.Direction)

		cand := &batchCandidate{
			prop:     prop,
			digest:   tr.NewDigest,
			tr:       tr,
			eval:     candEval,
			deltaPct: deltaPct,
		}

		if valid {
			if best == nil || isStrictlyBetter(best.eval.Score, candEval.Score, s.cfg.Objective.Direction) {
				best = cand
			}
		} else {
			reason := fmt.Sprintf("no improvement (delta=%.2f%%)", deltaPct)
			if len(candEval.GateFailures) > 0 {
				reason = "gate failures: " + strings.Join(candEval.GateFailures, "; ")
			}
			s.addFailureLesson(fmt.Sprintf("round %d reverted (%s): %s", round, prop.Hypothesis, reason))
			if lastFailed == nil || isStrictlyBetter(lastFailed.eval.Score, candEval.Score, s.cfg.Objective.Direction) {
				lastFailed = cand
			}
		}
	}

	if best != nil {
		tr, _, applyErr := s.client.ApplyPolicy(ctx, best.prop.Policy)
		if applyErr != nil {
			return false, fmt.Errorf("round %d apply batch winner: %w", round, applyErr)
		}
		s.markSeen(tr.NewDigest)
		prevScore := s.incumbentScore
		s.incumbentScore = best.eval.Score
		s.activeDigest = tr.NewDigest
		s.baseEval = best.eval
		s.bestPolicy = best.prop.Policy
		s.report.FinalScore = best.eval.Score
		s.report.KeptRounds++
		s.report.Rounds = append(s.report.Rounds, RoundReceipt{
			Round:             round,
			Hypothesis:        best.prop.Hypothesis,
			CandidateDigest:   tr.NewDigest,
			BaselineScore:     prevScore,
			CandidateScore:    best.eval.Score,
			DeltaPct:          best.deltaPct,
			Decision:          "keep",
			Reason:            fmt.Sprintf("improved %s by %.2f%%", s.cfg.Objective.TargetMetric, best.deltaPct),
			ActiveDigestAfter: s.activeDigest,
		})
		return true, nil
	}

	if evaluatedInBatch == 0 {
		if lastRejectReason != "" {
			s.report.RejectedRounds++
			s.report.Rounds = append(s.report.Rounds, RoundReceipt{
				Round:             round,
				Hypothesis:        lastRejectHypothesis,
				CandidateDigest:   lastRejectDigest,
				BaselineScore:     s.incumbentScore,
				CandidateScore:    s.incumbentScore,
				Decision:          "rejected",
				Reason:            lastRejectReason,
				ActiveDigestAfter: s.activeDigest,
			})
			return false, nil
		}
		s.report.Rounds = append(s.report.Rounds, RoundReceipt{
			Round:             round,
			Hypothesis:        "batch-dedup",
			BaselineScore:     s.incumbentScore,
			CandidateScore:    s.incumbentScore,
			Decision:          "skipped",
			Reason:            "all batch candidates were duplicate policy digests",
			ActiveDigestAfter: s.activeDigest,
		})
		return false, nil
	}

	if lastFailed == nil && lastEvalErr != nil {
		s.report.RejectedRounds++
		s.report.Rounds = append(s.report.Rounds, RoundReceipt{
			Round:             round,
			Hypothesis:        lastEvalErrHypothesis,
			CandidateDigest:   lastEvalErrDigest,
			BaselineScore:     s.incumbentScore,
			CandidateScore:    s.incumbentScore,
			Decision:          "rejected",
			Reason:            fmt.Sprintf("evaluate error: %v", lastEvalErr),
			ActiveDigestAfter: s.activeDigest,
		})
		return false, nil
	}

	reason := fmt.Sprintf("no improvement (delta=%.2f%%)", lastFailed.deltaPct)
	if len(lastFailed.eval.GateFailures) > 0 {
		reason = "gate failures: " + strings.Join(lastFailed.eval.GateFailures, "; ")
	}
	s.report.RevertedRounds++
	s.report.Rounds = append(s.report.Rounds, RoundReceipt{
		Round:             round,
		Hypothesis:        lastFailed.prop.Hypothesis,
		CandidateDigest:   lastFailed.digest,
		BaselineScore:     s.incumbentScore,
		CandidateScore:    lastFailed.eval.Score,
		DeltaPct:          lastFailed.deltaPct,
		GateFailures:      lastFailed.eval.GateFailures,
		Decision:          "revert",
		Reason:            reason,
		ActiveDigestAfter: s.activeDigest,
	})
	return false, nil
}

func canonicalPolicyDigest(p enginekit.ExternalPolicy) string {
	d, err := enginekit.ComputePolicyDigest(p)
	if err == nil && d != "" {
		return d
	}
	p.PolicyDigest = ""
	raw, err := json.Marshal(p)
	if err != nil {
		return ""
	}
	sum := sha256.Sum256(raw)
	return "sha256:" + hex.EncodeToString(sum[:])
}

func deriveBottleneckHints(obs enginekit.TrafficObservation, inv Invariants) []string {
	var hints []string

	kvLimit := inv.MaxKVPressure
	if kvLimit <= 0 {
		kvLimit = 0.75
	}
	if obs.AvgKVPressure > kvLimit {
		hints = append(hints, "kv_pressure_high")
	}

	ttftLimit := inv.MaxP95TTFTMs
	if ttftLimit <= 0 {
		ttftLimit = 50.0
	}
	if obs.P95TTFTMs > ttftLimit {
		hints = append(hints, "ttft_above_slo")
	}

	if obs.TotalTurns > 0 {
		admitRate := float64(obs.AdmittedTurns) / float64(obs.TotalTurns)
		minAdmit := inv.MinAdmitRate
		if minAdmit <= 0 {
			minAdmit = 0.50
		}
		if admitRate < minAdmit {
			hints = append(hints, "admit_rate_low")
		}

		errRate := float64(obs.DeniedTurns+obs.RejectedTurns) / float64(obs.TotalTurns)
		maxErr := inv.MaxErrorRate
		if maxErr <= 0 {
			maxErr = 0.10
		}
		if errRate > maxErr {
			hints = append(hints, "error_rate_high")
		}
	}

	return hints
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
