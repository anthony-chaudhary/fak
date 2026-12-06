package rsi

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"strings"
	"time"

	"github.com/anthony-chaudhary/fak/pkg/enginekit"
	"github.com/anthony-chaudhary/fak/pkg/enginekit/climb"
)

type JointRSIDriver struct{}

func NewJointRSIDriver() *JointRSIDriver {
	return &JointRSIDriver{}
}

type jointLoopState struct {
	cfg             JointLoopConfig
	baseEval        EvalResult
	incumbentScore  float64
	activeDigest    string
	bestPolicy      enginekit.ExternalPolicy
	prevKernelName  string
	seen            map[string]bool
	seenDigests     []string
	failureLessons  []string
	noImproveStreak int
	report          JointLoopReport
}

type jointBatchCandidate struct {
	prop          JointProposal
	kind          string
	digest        string
	eval          EvalResult
	deltaPct      float64
	parityChecked bool
	parityPassed  bool
	alreadyActive bool
}

func (d *JointRSIDriver) Run(ctx context.Context, cfg JointLoopConfig) (JointLoopReport, error) {
	if cfg.Runner == nil {
		return JointLoopReport{}, errors.New("Runner is required")
	}
	if cfg.Proposer == nil {
		return JointLoopReport{}, errors.New("Proposer is required")
	}
	if cfg.MaxRounds <= 0 {
		cfg.MaxRounds = 3
	}
	if cfg.Objective.Direction == "" {
		cfg.Objective.Direction = "minimize"
	}
	if len(cfg.Probes) == 0 {
		cfg.Probes = DefaultMixedTrafficProbes()
	}

	start := time.Now()
	baseEval, err := evaluateRunner(ctx, cfg.Runner, cfg.Objective, cfg.Probes, cfg.ScoreFunc)
	if err != nil {
		return JointLoopReport{}, fmt.Errorf("baseline evaluate: %w", err)
	}

	eng := cfg.Runner.Engine()
	spec := eng.Spec()
	specDigest := eng.SpecDigest()
	gen := cfg.Runner.Generation()
	activePolicy := cfg.Runner.ActivePolicy()

	state := &jointLoopState{
		cfg:            cfg,
		baseEval:       baseEval,
		incumbentScore: baseEval.Score,
		activeDigest:   activePolicy.PolicyDigest,
		bestPolicy:     activePolicy,
		prevKernelName: "baseline",
		seen:           make(map[string]bool),
		report: JointLoopReport{
			Schema:             JointReportSchema,
			EngineID:           spec.ID,
			BaselineSpecDigest: specDigest,
			FinalSpecDigest:    specDigest,
			BaselineGeneration: gen,
			FinalGeneration:    gen,
			Objective:          cfg.Objective,
			ProposerName:       cfg.Proposer.Name(),
			BaselineScore:      baseEval.Score,
			FinalScore:         baseEval.Score,
			FinalPolicyDigest:  activePolicy.PolicyDigest,
		},
	}

	if d0 := canonicalPolicyDigest(activePolicy); d0 != "" {
		state.markSeen(d0)
	}
	if activePolicy.PolicyDigest != "" {
		state.markSeen(activePolicy.PolicyDigest)
	}
	if specDigest != "" {
		state.markSeen(specDigest)
	}

	batchProposer, isBatchProposer := cfg.Proposer.(JointBatchProposer)

	for round := 1; round <= cfg.MaxRounds; round++ {
		if err := ctx.Err(); err != nil {
			state.finalize(start)
			return state.report, err
		}

		curEng := cfg.Runner.Engine()
		input := JointProposalInput{
			Round:           round,
			Objective:       cfg.Objective,
			Spec:            curEng.Spec(),
			SpecDigest:      curEng.SpecDigest(),
			Generation:      cfg.Runner.Generation(),
			ControlState:    cfg.Runner.State(),
			ActivePolicy:    cfg.Runner.ActivePolicy(),
			BestScore:       state.incumbentScore,
			BestPolicy:      state.bestPolicy,
			SeenDigests:     append([]string(nil), state.seenDigests...),
			BottleneckHints: deriveBottleneckHints(state.baseEval.Observation, cfg.Objective.Invariants),
			FailureLessons:  append([]string(nil), state.failureLessons...),
			Observation:     state.baseEval.Observation,
			PriorRounds:     append([]JointRoundReceipt(nil), state.report.Rounds...),
		}

		var proposals []JointProposal
		if cfg.BatchSize > 1 && isBatchProposer {
			proposals, err = batchProposer.ProposeBatch(ctx, input, cfg.BatchSize)
		} else {
			var prop JointProposal
			prop, err = cfg.Proposer.Propose(ctx, input)
			if err == nil {
				proposals = []JointProposal{prop}
			}
		}
		if err != nil {
			state.finalize(start)
			return state.report, fmt.Errorf("round %d propose: %w", round, err)
		}

		improved, err := state.runJointBatchRound(ctx, round, proposals)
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

func (s *jointLoopState) markSeen(digest string) {
	if digest == "" || s.seen[digest] {
		return
	}
	s.seen[digest] = true
	s.seenDigests = append(s.seenDigests, digest)
}

func (s *jointLoopState) addFailureLesson(lesson string) {
	if lesson == "" {
		return
	}
	s.failureLessons = append(s.failureLessons, lesson)
}

func (s *jointLoopState) finalize(start time.Time) {
	elapsedMs := float64(time.Since(start).Nanoseconds()) / 1e6
	if elapsedMs <= 0 {
		elapsedMs = 0.001
	}
	s.report.DurationMs = elapsedMs
	s.report.CandidatesPerSec = float64(s.report.EvaluatedCandidates) / (elapsedMs / 1000.0)
	if s.report.EvaluatedCandidates > 0 {
		s.report.UsefulProgressRate = float64(s.report.KeptRounds) / float64(s.report.EvaluatedCandidates)
	}
	s.report.FinalPolicyDigest = s.cfg.Runner.ActivePolicy().PolicyDigest
	s.report.FinalSpecDigest = s.cfg.Runner.Engine().SpecDigest()
	s.report.FinalGeneration = s.cfg.Runner.Generation()
	s.report.ImprovementPct = improvementPct(s.report.BaselineScore, s.report.FinalScore, s.cfg.Objective.Direction)
	s.report.Passed = len(s.report.Rounds) > 0
}

type indexedJointProposal struct {
	prop   JointProposal
	kind   string
	digest string
}

func (s *jointLoopState) runJointBatchRound(ctx context.Context, round int, proposals []JointProposal) (bool, error) {
	baseGen := s.cfg.Runner.Generation()

	var (
		kernelOnly            []indexedJointProposal
		policyOrJoint         []indexedJointProposal
		best                  *jointBatchCandidate
		lastFailed            *jointBatchCandidate
		lastRejectReason      string
		lastRejectHypothesis  string
		lastRejectKind        string
		lastRejectDigest      string
		lastEvalErr           error
		lastEvalErrHypothesis string
		lastEvalErrKind       string
		lastEvalErrDigest     string
		evaluatedInBatch      int
	)

	for _, prop := range proposals {
		if prop.Policy == nil && prop.Kernel == nil {
			lastRejectReason = "proposal must include policy or kernel"
			lastRejectHypothesis = prop.Hypothesis
			lastRejectKind = "empty"
			lastRejectDigest = ""
			s.addFailureLesson(fmt.Sprintf("round %d rejected (%s): %s", round, prop.Hypothesis, lastRejectReason))
			continue
		}

		kind := jointProposalKind(prop)
		digest := canonicalJointDigest(prop)
		if !s.cfg.DisableDedup && digest != "" && s.seen[digest] {
			s.report.SkippedDuplicates++
			continue
		}
		s.markSeen(digest)

		if s.cfg.StaticGate != nil && prop.Kernel != nil {
			sgIn := staticCheckInputFromKernelProposal(prop)
			sgRes, sgErr := s.cfg.StaticGate.Check(ctx, sgIn)
			if sgErr != nil {
				lastRejectReason = fmt.Sprintf("static gate error: %v", sgErr)
				lastRejectHypothesis = prop.Hypothesis
				lastRejectKind = kind
				lastRejectDigest = digest
				s.addFailureLesson(fmt.Sprintf("round %d static gate error (%s): %v", round, prop.Hypothesis, sgErr))
				continue
			}
			if !sgRes.Passed {
				reason := sgRes.Reason
				if reason == "" {
					reason = "rejected by static gate"
				}
				lastRejectReason = "static gate: " + reason
				lastRejectHypothesis = prop.Hypothesis
				lastRejectKind = kind
				lastRejectDigest = digest
				s.addFailureLesson(fmt.Sprintf("round %d static gate rejected (%s): %s", round, prop.Hypothesis, reason))
				continue
			}
		}

		item := indexedJointProposal{
			prop:   prop,
			kind:   kind,
			digest: digest,
		}
		if prop.Policy == nil && prop.Kernel != nil {
			kernelOnly = append(kernelOnly, item)
		} else {
			policyOrJoint = append(policyOrJoint, item)
		}
	}

	if len(kernelOnly) > 0 {
		reqs := make([]enginekit.HotReloadRequest, len(kernelOnly))
		for i, item := range kernelOnly {
			k := *item.prop.Kernel
			if s.cfg.RequireParity {
				k.RequireParity = true
			}
			reqs[i] = k
		}
		batchReport, err := s.cfg.Runner.HotReloadBatch(ctx, enginekit.HotReloadBatchRequest{
			Candidates:      reqs,
			MaxConcurrency:  s.cfg.MaxConcurrency,
			ContinueOnError: true,
			SelectBest:      true,
		})
		if err != nil {
			lastRejectReason = fmt.Sprintf("kernel batch rejected: %v", err)
			lastRejectHypothesis = kernelOnly[0].prop.Hypothesis
			lastRejectKind = "kernel"
			lastRejectDigest = kernelOnly[0].digest
			s.addFailureLesson(fmt.Sprintf("round %d rejected (%s): %s", round, lastRejectHypothesis, lastRejectReason))
		} else {
			for i, res := range batchReport.Results {
				item := kernelOnly[i]
				s.report.EvaluatedCandidates++
				evaluatedInBatch++
				if res.Error != "" {
					lastRejectReason = res.Error
					lastRejectHypothesis = item.prop.Hypothesis
					lastRejectKind = item.kind
					lastRejectDigest = item.digest
					s.addFailureLesson(fmt.Sprintf("round %d kernel error (%s): %s", round, item.prop.Hypothesis, res.Error))
					continue
				}
				if res.Receipt.Parity.Checked && !res.Receipt.Parity.Passed {
					reason := "parity failed: " + res.Receipt.Parity.Reason
					lastRejectReason = reason
					lastRejectHypothesis = item.prop.Hypothesis
					lastRejectKind = item.kind
					lastRejectDigest = item.digest
					s.addFailureLesson(fmt.Sprintf("round %d parity rejected (%s): %s", round, item.prop.Hypothesis, reason))
					continue
				}
				if res.Receipt.AutoRolledBack {
					reason := res.Receipt.Reason
					if reason == "" {
						reason = "kernel auto-rolled back"
					}
					s.addFailureLesson(fmt.Sprintf("round %d kernel rolled back (%s): %s", round, item.prop.Hypothesis, reason))
				}
				if batchReport.WinnerIndex != i {
					candScore := res.Receipt.Candidate.TauMsPerTok
					deltaPct := -res.Receipt.Delta.TauDeltaPct
					if candScore > 0 {
						deltaPct = improvementPct(s.incumbentScore, candScore, s.cfg.Objective.Direction)
					}
					reason := res.Receipt.Reason
					if reason == "" {
						reason = fmt.Sprintf("no improvement (delta=%.2f%%)", deltaPct)
					}
					s.addFailureLesson(fmt.Sprintf("round %d reverted (%s): %s", round, item.prop.Hypothesis, reason))
					if lastFailed == nil {
						lastFailed = &jointBatchCandidate{
							prop:          item.prop,
							kind:          item.kind,
							digest:        item.digest,
							eval:          EvalResult{Score: candScore},
							deltaPct:      deltaPct,
							parityChecked: res.Receipt.Parity.Checked,
							parityPassed:  res.Receipt.Parity.Passed,
						}
					}
				}
			}

			if batchReport.WinnerIndex >= 0 && batchReport.WinnerIndex < len(kernelOnly) {
				winItem := kernelOnly[batchReport.WinnerIndex]
				winRes := batchReport.Results[batchReport.WinnerIndex]
				candEval, evalErr := evaluateRunner(ctx, s.cfg.Runner, s.cfg.Objective, s.cfg.Probes, s.cfg.ScoreFunc)
				if evalErr != nil {
					if _, rbErr := s.cfg.Runner.Rollback(ctx, baseGen); rbErr != nil {
						return false, fmt.Errorf("round %d rollback after eval error: %w", round, rbErr)
					}
					lastEvalErr = evalErr
					lastEvalErrHypothesis = winItem.prop.Hypothesis
					lastEvalErrKind = winItem.kind
					lastEvalErrDigest = winItem.digest
					s.addFailureLesson(fmt.Sprintf("round %d eval error (%s): %v", round, winItem.prop.Hypothesis, evalErr))
				} else {
					deltaPct := improvementPct(s.incumbentScore, candEval.Score, s.cfg.Objective.Direction)
					parityOK := !winRes.Receipt.Parity.Checked || winRes.Receipt.Parity.Passed
					valid := parityOK &&
						len(candEval.GateFailures) == 0 &&
						deltaPct >= s.cfg.Objective.MinImprovementPct &&
						isStrictlyBetter(s.incumbentScore, candEval.Score, s.cfg.Objective.Direction)

					cand := &jointBatchCandidate{
						prop:          winItem.prop,
						kind:          winItem.kind,
						digest:        winItem.digest,
						eval:          candEval,
						deltaPct:      deltaPct,
						parityChecked: winRes.Receipt.Parity.Checked,
						parityPassed:  winRes.Receipt.Parity.Passed,
						alreadyActive: len(policyOrJoint) == 0 && valid,
					}
					if valid {
						best = cand
					} else {
						reason := fmt.Sprintf("no improvement (delta=%.2f%%)", deltaPct)
						if !parityOK {
							reason = "parity failed: " + winRes.Receipt.Parity.Reason
						} else if len(candEval.GateFailures) > 0 {
							reason = "gate failures: " + strings.Join(candEval.GateFailures, "; ")
						}
						s.addFailureLesson(fmt.Sprintf("round %d reverted (%s): %s", round, winItem.prop.Hypothesis, reason))
						lastFailed = cand
					}

					if !cand.alreadyActive {
						if _, rbErr := s.cfg.Runner.Rollback(ctx, baseGen); rbErr != nil {
							return false, fmt.Errorf("round %d rollback: %w", round, rbErr)
						}
					}
				}
			}
		}
	}

	for _, item := range policyOrJoint {
		tr, applyErr := s.cfg.Runner.ApplyExternalPolicy(*item.prop.Policy)
		if applyErr != nil {
			lastRejectReason = fmt.Sprintf("policy rejected: %v", applyErr)
			lastRejectHypothesis = item.prop.Hypothesis
			lastRejectKind = item.kind
			lastRejectDigest = item.digest
			s.addFailureLesson(fmt.Sprintf("round %d rejected (%s): %s", round, item.prop.Hypothesis, lastRejectReason))
			continue
		}
		s.markSeen(tr.NewDigest)

		var parityChecked, parityPassed bool
		parityOK := true
		kernelApplied := false
		if item.prop.Kernel != nil {
			k := *item.prop.Kernel
			if s.cfg.RequireParity {
				k.RequireParity = true
			}
			kReport, kErr := s.cfg.Runner.HotReloadBatch(ctx, enginekit.HotReloadBatchRequest{
				Candidates:      []enginekit.HotReloadRequest{k},
				MaxConcurrency:  1,
				ContinueOnError: true,
				SelectBest:      true,
			})
			if kErr != nil || len(kReport.Results) == 0 || kReport.Results[0].Error != "" || kReport.WinnerIndex < 0 {
				_, _ = s.cfg.Runner.RevertExternalPolicy()
				reason := "kernel rejected"
				if kErr != nil {
					reason = fmt.Sprintf("kernel rejected: %v", kErr)
				} else if len(kReport.Results) > 0 {
					if kReport.Results[0].Error != "" {
						reason = kReport.Results[0].Error
					} else if kReport.Results[0].Receipt.Reason != "" {
						reason = kReport.Results[0].Receipt.Reason
					}
					parityChecked = kReport.Results[0].Receipt.Parity.Checked
					parityPassed = kReport.Results[0].Receipt.Parity.Passed
				}
				lastRejectReason = reason
				lastRejectHypothesis = item.prop.Hypothesis
				lastRejectKind = item.kind
				lastRejectDigest = item.digest
				s.addFailureLesson(fmt.Sprintf("round %d rejected (%s): %s", round, item.prop.Hypothesis, reason))
				continue
			}
			res := kReport.Results[0]
			parityChecked = res.Receipt.Parity.Checked
			parityPassed = res.Receipt.Parity.Passed
			parityOK = !parityChecked || parityPassed
			kernelApplied = true
		}

		candEval, evalErr := evaluateRunner(ctx, s.cfg.Runner, s.cfg.Objective, s.cfg.Probes, s.cfg.ScoreFunc)
		s.report.EvaluatedCandidates++
		evaluatedInBatch++

		if kernelApplied {
			if _, rbErr := s.cfg.Runner.Rollback(ctx, baseGen); rbErr != nil {
				_, _ = s.cfg.Runner.RevertExternalPolicy()
				return false, fmt.Errorf("round %d rollback kernel: %w", round, rbErr)
			}
		}
		if _, revErr := s.cfg.Runner.RevertExternalPolicy(); revErr != nil {
			return false, fmt.Errorf("round %d revert policy: %w", round, revErr)
		}

		if evalErr != nil {
			lastEvalErr = evalErr
			lastEvalErrHypothesis = item.prop.Hypothesis
			lastEvalErrKind = item.kind
			lastEvalErrDigest = item.digest
			s.addFailureLesson(fmt.Sprintf("round %d eval error (%s): %v", round, item.prop.Hypothesis, evalErr))
			continue
		}

		deltaPct := improvementPct(s.incumbentScore, candEval.Score, s.cfg.Objective.Direction)
		valid := parityOK &&
			len(candEval.GateFailures) == 0 &&
			deltaPct >= s.cfg.Objective.MinImprovementPct &&
			isStrictlyBetter(s.incumbentScore, candEval.Score, s.cfg.Objective.Direction)

		cand := &jointBatchCandidate{
			prop:          item.prop,
			kind:          item.kind,
			digest:        item.digest,
			eval:          candEval,
			deltaPct:      deltaPct,
			parityChecked: parityChecked,
			parityPassed:  parityPassed,
		}
		if valid {
			if best == nil || isStrictlyBetter(best.eval.Score, candEval.Score, s.cfg.Objective.Direction) {
				best = cand
			}
		} else {
			reason := fmt.Sprintf("no improvement (delta=%.2f%%)", deltaPct)
			if !parityOK {
				reason = "parity failed"
			} else if len(candEval.GateFailures) > 0 {
				reason = "gate failures: " + strings.Join(candEval.GateFailures, "; ")
			}
			s.addFailureLesson(fmt.Sprintf("round %d reverted (%s): %s", round, item.prop.Hypothesis, reason))
			if lastFailed == nil || isStrictlyBetter(lastFailed.eval.Score, candEval.Score, s.cfg.Objective.Direction) {
				lastFailed = cand
			}
		}
	}

	if best != nil {
		if !best.alreadyActive {
			if s.cfg.Runner.Generation() != baseGen {
				if _, rbErr := s.cfg.Runner.Rollback(ctx, baseGen); rbErr != nil {
					return false, fmt.Errorf("round %d rollback before winner: %w", round, rbErr)
				}
			}
			if best.prop.Policy != nil {
				tr, err := s.cfg.Runner.ApplyExternalPolicy(*best.prop.Policy)
				if err != nil {
					return false, fmt.Errorf("round %d apply winning policy: %w", round, err)
				}
				s.markSeen(tr.NewDigest)
				s.bestPolicy = *best.prop.Policy
			}
			if best.prop.Kernel != nil {
				k := *best.prop.Kernel
				if s.cfg.RequireParity {
					k.RequireParity = true
				}
				kRep, err := s.cfg.Runner.HotReloadBatch(ctx, enginekit.HotReloadBatchRequest{
					Candidates:      []enginekit.HotReloadRequest{k},
					MaxConcurrency:  1,
					ContinueOnError: false,
					SelectBest:      true,
				})
				if err != nil || kRep.WinnerIndex < 0 {
					if best.prop.Policy != nil {
						_, _ = s.cfg.Runner.RevertExternalPolicy()
					}
					return false, fmt.Errorf("round %d apply winning kernel: %w", round, err)
				}
			}
		}

		prevScore := s.incumbentScore
		s.incumbentScore = best.eval.Score
		s.baseEval = best.eval
		s.activeDigest = s.cfg.Runner.ActivePolicy().PolicyDigest
		s.report.FinalScore = best.eval.Score
		s.report.KeptRounds++
		if s.cfg.WinnerPairSink != nil && best.prop.Kernel != nil {
			pair := buildJointWinnerPair(round, s.cfg, s.prevKernelName, prevScore, best)
			if err := s.cfg.WinnerPairSink.RecordWinnerPair(ctx, pair); err != nil {
				return false, fmt.Errorf("round %d record winner pair: %w", round, err)
			}
			s.prevKernelName = pair.KernelAfter
		}
		s.report.Rounds = append(s.report.Rounds, JointRoundReceipt{
			Round:             round,
			Hypothesis:        best.prop.Hypothesis,
			Kind:              best.kind,
			CandidateDigest:   best.digest,
			BaselineScore:     prevScore,
			CandidateScore:    best.eval.Score,
			DeltaPct:          best.deltaPct,
			ParityChecked:     best.parityChecked,
			ParityPassed:      best.parityPassed,
			Decision:          "keep",
			Reason:            fmt.Sprintf("improved %s by %.2f%%", s.cfg.Objective.TargetMetric, best.deltaPct),
			GenerationAfter:   s.cfg.Runner.Generation(),
			ActiveDigestAfter: s.activeDigest,
		})
		return true, nil
	}

	if evaluatedInBatch == 0 {
		if lastRejectReason != "" {
			s.report.RejectedRounds++
			s.report.Rounds = append(s.report.Rounds, JointRoundReceipt{
				Round:             round,
				Hypothesis:        lastRejectHypothesis,
				Kind:              lastRejectKind,
				CandidateDigest:   lastRejectDigest,
				BaselineScore:     s.incumbentScore,
				CandidateScore:    s.incumbentScore,
				Decision:          "rejected",
				Reason:            lastRejectReason,
				GenerationAfter:   s.cfg.Runner.Generation(),
				ActiveDigestAfter: s.activeDigest,
			})
			return false, nil
		}
		s.report.Rounds = append(s.report.Rounds, JointRoundReceipt{
			Round:             round,
			Hypothesis:        "batch-dedup",
			BaselineScore:     s.incumbentScore,
			CandidateScore:    s.incumbentScore,
			Decision:          "skipped",
			Reason:            "all batch candidates were duplicate specs",
			GenerationAfter:   s.cfg.Runner.Generation(),
			ActiveDigestAfter: s.activeDigest,
		})
		return false, nil
	}

	if lastFailed == nil && lastEvalErr != nil {
		s.report.RejectedRounds++
		s.report.Rounds = append(s.report.Rounds, JointRoundReceipt{
			Round:             round,
			Hypothesis:        lastEvalErrHypothesis,
			Kind:              lastEvalErrKind,
			CandidateDigest:   lastEvalErrDigest,
			BaselineScore:     s.incumbentScore,
			CandidateScore:    s.incumbentScore,
			Decision:          "rejected",
			Reason:            fmt.Sprintf("evaluate error: %v", lastEvalErr),
			GenerationAfter:   s.cfg.Runner.Generation(),
			ActiveDigestAfter: s.activeDigest,
		})
		return false, nil
	}

	if lastFailed == nil {
		s.report.RejectedRounds++
		s.report.Rounds = append(s.report.Rounds, JointRoundReceipt{
			Round:             round,
			Hypothesis:        lastRejectHypothesis,
			Kind:              lastRejectKind,
			CandidateDigest:   lastRejectDigest,
			BaselineScore:     s.incumbentScore,
			CandidateScore:    s.incumbentScore,
			Decision:          "rejected",
			Reason:            lastRejectReason,
			GenerationAfter:   s.cfg.Runner.Generation(),
			ActiveDigestAfter: s.activeDigest,
		})
		return false, nil
	}

	reason := fmt.Sprintf("no improvement (delta=%.2f%%)", lastFailed.deltaPct)
	if lastFailed.parityChecked && !lastFailed.parityPassed {
		reason = "parity failed"
	} else if len(lastFailed.eval.GateFailures) > 0 {
		reason = "gate failures: " + strings.Join(lastFailed.eval.GateFailures, "; ")
	}
	s.report.RevertedRounds++
	s.report.Rounds = append(s.report.Rounds, JointRoundReceipt{
		Round:             round,
		Hypothesis:        lastFailed.prop.Hypothesis,
		Kind:              lastFailed.kind,
		CandidateDigest:   lastFailed.digest,
		BaselineScore:     s.incumbentScore,
		CandidateScore:    lastFailed.eval.Score,
		DeltaPct:          lastFailed.deltaPct,
		ParityChecked:     lastFailed.parityChecked,
		ParityPassed:      lastFailed.parityPassed,
		GateFailures:      lastFailed.eval.GateFailures,
		Decision:          "revert",
		Reason:            reason,
		GenerationAfter:   s.cfg.Runner.Generation(),
		ActiveDigestAfter: s.activeDigest,
	})
	return false, nil
}

func jointProposalKind(prop JointProposal) string {
	switch {
	case prop.Policy != nil && prop.Kernel != nil:
		return "joint"
	case prop.Kernel != nil:
		return "kernel"
	case prop.Policy != nil:
		return "policy"
	default:
		return ""
	}
}

func canonicalKernelDigest(req enginekit.HotReloadRequest) string {
	hookPtr := ""
	if req.Hook != nil && req.SourcePath == "" && req.ArtifactPath == "" {
		hookPtr = fmt.Sprintf("%p", req.Hook)
	}
	payload := struct {
		ComponentID  string                `json:"component_id"`
		Plane        enginekit.EnginePlane `json:"plane"`
		SourcePath   string                `json:"source_path,omitempty"`
		ArtifactPath string                `json:"artifact_path,omitempty"`
		Toolchain    string                `json:"toolchain,omitempty"`
		BuildCmd     []string              `json:"build_cmd,omitempty"`
		Config       map[string]string     `json:"config,omitempty"`
		HookPtr      string                `json:"hook_ptr,omitempty"`
	}{
		ComponentID:  req.ComponentID,
		Plane:        req.Plane,
		SourcePath:   req.SourcePath,
		ArtifactPath: req.ArtifactPath,
		Toolchain:    req.Toolchain,
		BuildCmd:     req.BuildCmd,
		Config:       req.Config,
		HookPtr:      hookPtr,
	}
	raw, err := json.Marshal(payload)
	if err != nil {
		return ""
	}
	sum := sha256.Sum256(raw)
	return "sha256:" + hex.EncodeToString(sum[:])
}

func canonicalJointDigest(prop JointProposal) string {
	var pDigest, kDigest string
	if prop.Policy != nil {
		pDigest = canonicalPolicyDigest(*prop.Policy)
	}
	if prop.Kernel != nil {
		kDigest = canonicalKernelDigest(*prop.Kernel)
	}
	switch {
	case pDigest != "" && kDigest != "":
		sum := sha256.Sum256([]byte("joint|" + pDigest + "|" + kDigest))
		return "sha256:" + hex.EncodeToString(sum[:])
	case pDigest != "":
		return pDigest
	default:
		return kDigest
	}
}

func evaluateRunner(
	ctx context.Context,
	runner *enginekit.Runner,
	obj Objective,
	probes []WorkloadProbe,
	scoreFunc func(obj Objective, obs enginekit.TrafficObservation, interactiveTTFT []float64) float64,
) (EvalResult, error) {
	beforeObs := runner.Observe()
	startSeq := 0
	if n := len(beforeObs.Recent); n > 0 {
		startSeq = beforeObs.Recent[n-1].Seq
	}

	var deniedOrError int
	for i, p := range probes {
		sess := p.SessionID
		if sess == "" {
			sess = fmt.Sprintf("probe-%d", i)
		}
		req := enginekit.TurnRequest{
			SessionID: sess,
			TenantID:  p.TenantID,
			Prompt:    p.Prompt,
			MaxTokens: p.MaxTokens,
		}
		if p.Workload != "" {
			req.Metadata = map[string]string{"workload": p.Workload}
		}
		receipt, err := runner.ExecuteTurn(ctx, req)
		if err != nil || !receipt.Schedule.Admitted || !receipt.Cyber.Allowed {
			deniedOrError++
		}
	}

	obs := runner.Observe()
	var interactiveTTFT []float64
	var allTTFT []float64
	var roundSamples []enginekit.TurnSample
	var sumTau float64
	var admittedCount int
	var maxKV float64

	for _, s := range obs.Recent {
		if s.Seq <= startSeq {
			continue
		}
		roundSamples = append(roundSamples, s)
		if s.Allowed && s.Admitted {
			admittedCount++
			sumTau += s.TauMsPerTok
			allTTFT = append(allTTFT, s.TTFTMs)
			if s.Workload == "interactive" {
				interactiveTTFT = append(interactiveTTFT, s.TTFTMs)
			}
			if s.KVPressure > maxKV {
				maxKV = s.KVPressure
			}
		}
	}

	admitRate := 1.0
	if len(roundSamples) > 0 {
		admitRate = float64(admittedCount) / float64(len(roundSamples))
	}
	errorRate := float64(deniedOrError) / float64(len(probes))

	p95Interactive := p95(interactiveTTFT)
	if p95Interactive == 0 {
		p95Interactive = p95(allTTFT)
	}
	if p95Interactive == 0 {
		p95Interactive = obs.P95TTFTMs
	}
	overallP95 := p95(allTTFT)
	if overallP95 == 0 {
		overallP95 = obs.P95TTFTMs
	}
	avgTau := obs.AvgTauMsPerTok
	if admittedCount > 0 {
		avgTau = sumTau / float64(admittedCount)
	}

	var score float64
	if scoreFunc != nil {
		score = scoreFunc(obj, obs, interactiveTTFT)
	} else {
		switch obj.TargetMetric {
		case "avg_tau_ms_per_tok":
			score = avgTau
		case "p95_ttft_ms":
			score = overallP95
		default:
			score = p95Interactive
		}
	}

	var failures []string
	if obj.Invariants.MaxP95TTFTMs > 0 && p95Interactive > obj.Invariants.MaxP95TTFTMs {
		failures = append(failures, fmt.Sprintf("interactive_p95_ttft=%.2f > max=%.2f", p95Interactive, obj.Invariants.MaxP95TTFTMs))
	}
	if obj.Invariants.MinAdmitRate > 0 && admitRate < obj.Invariants.MinAdmitRate {
		failures = append(failures, fmt.Sprintf("admit_rate=%.2f < min=%.2f", admitRate, obj.Invariants.MinAdmitRate))
	}
	if obj.Invariants.MaxKVPressure > 0 && maxKV > obj.Invariants.MaxKVPressure {
		failures = append(failures, fmt.Sprintf("kv_pressure=%.2f > max=%.2f", maxKV, obj.Invariants.MaxKVPressure))
	}
	if obj.Invariants.MaxErrorRate > 0 && errorRate > obj.Invariants.MaxErrorRate {
		failures = append(failures, fmt.Sprintf("error_rate=%.2f > max=%.2f", errorRate, obj.Invariants.MaxErrorRate))
	}

	return EvalResult{
		Score: score,
		Metrics: map[string]float64{
			"interactive_p95_ttft_ms": p95Interactive,
			"overall_p95_ttft_ms":     overallP95,
			"avg_tau_ms_per_tok":      avgTau,
			"admit_rate":              admitRate,
			"max_kv_pressure":         maxKV,
		},
		Observation:  obs,
		GateFailures: failures,
	}, nil
}

func staticCheckInputFromKernelProposal(prop JointProposal) climb.StaticCheckInput {
	k := prop.Kernel
	kernelName := k.Config["kernel_name"]
	if kernelName == "" {
		kernelName = k.ComponentID
	}
	return climb.StaticCheckInput{
		CandidateName: prop.Hypothesis,
		KernelName:    kernelName,
		OpFamily:      k.Config["op_family"],
		Arch:          k.Config["arch"],
		SourcePath:    k.SourcePath,
		ArtifactPath:  k.ArtifactPath,
		Disasm:        k.Config["disasm"],
		Config:        k.Config,
	}
}

func buildJointWinnerPair(round int, cfg JointLoopConfig, prevKernel string, prevScore float64, best *jointBatchCandidate) climb.WinnerClimbPair {
	k := best.prop.Kernel
	kernelAfter := k.Config["kernel_name"]
	if kernelAfter == "" {
		kernelAfter = k.ComponentID
	}
	if kernelAfter == "" {
		kernelAfter = best.prop.Hypothesis
	}
	opFamily := k.Config["op_family"]
	if opFamily == "" {
		opFamily = cfg.Objective.Name
	}
	hw := cfg.Runner.Engine().Spec().Hardware
	backend := hw.Backend
	arch := k.Config["arch"]
	if arch == "" {
		arch = hw.Device
	}
	afterDisasm := []string{}
	if dis := strings.TrimSpace(k.Config["disasm"]); dis != "" {
		for _, line := range strings.Split(dis, "\n") {
			if trimmed := strings.TrimSpace(line); trimmed != "" {
				afterDisasm = append(afterDisasm, trimmed)
			}
		}
	}
	return climb.WinnerClimbPair{
		Schema:         climb.WinnerClimbPairSchema,
		ID:             fmt.Sprintf("joint-round-%d", round),
		OpFamily:       opFamily,
		KernelBefore:   prevKernel,
		KernelAfter:    kernelAfter,
		Backend:        backend,
		TargetArch:     arch,
		RootCausePipe:  k.Config["root_cause_pipe"],
		BeforeSASSOrIR: []string{},
		AfterSASSOrIR:  afterDisasm,
		BeforeMetric:   fmt.Sprintf("%s=%.4f", cfg.Objective.TargetMetric, prevScore),
		AfterMetric:    fmt.Sprintf("%s=%.4f", cfg.Objective.TargetMetric, best.eval.Score),
		SpeedupNote:    fmt.Sprintf("%.2f%% improvement", best.deltaPct),
		FixSummary:     best.prop.Hypothesis,
		BitExactSafe:   !best.parityChecked || best.parityPassed,
		ProvenanceTag:  "joint-rsi-driver",
		LessonOrCommit: best.digest,
		SourceRef:      k.SourcePath,
	}
}
