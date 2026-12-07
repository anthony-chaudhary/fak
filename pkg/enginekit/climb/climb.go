package climb

import (
	"context"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"math"
	"sort"

	"github.com/anthony-chaudhary/fak/pkg/enginekit"
)

type MetricName string

const (
	MetricDecodeTokPerSec MetricName = "decode_tok_s"
	MetricTTFTMs          MetricName = "ttft_ms"
	MetricAggTokPerSec    MetricName = "agg_tok_s"
	MetricVRAMGB          MetricName = "vram_gb"
)

type Objective struct {
	Metric         MetricName `json:"metric"`
	HigherIsBetter bool       `json:"higher_is_better"`
}

type Config struct {
	Objective              Objective             `json:"objective"`
	WarmupRuns             int                   `json:"warmup_runs"`
	MeasureRuns            int                   `json:"measure_runs"`
	MinDeltaPct            float64               `json:"min_delta_pct"`
	EvalGates              []enginekit.EvalGate  `json:"-"`
	ReceiptSink            enginekit.ReceiptSink `json:"-"`
	PriorScorer            PriorScorer           `json:"-"`
	StaticGate             StaticGate            `json:"-"`
	WinnerPairSink         WinnerPairSink        `json:"-"`
	ContextSpec            *ContextSpec          `json:"context_spec,omitempty"`
	AllowPreflightOverride bool                  `json:"allow_preflight_override,omitempty"`
}

type Measurement struct {
	Value        float64                `json:"value"`
	EvalSnapshot enginekit.EvalSnapshot `json:"eval_snapshot"`
}

type Rung struct {
	ID             string
	Description    string
	KernelName     string            `json:"kernel_name,omitempty"`
	OpFamily       string            `json:"op_family,omitempty"`
	Arch           string            `json:"arch,omitempty"`
	SourcePath     string            `json:"source_path,omitempty"`
	ArtifactPath   string            `json:"artifact_path,omitempty"`
	Disasm         string            `json:"disasm,omitempty"`
	RegCount       int               `json:"reg_count,omitempty"`
	LocalSizeBytes int               `json:"local_size_bytes,omitempty"`
	Cost           float64           `json:"cost,omitempty"`
	Config         map[string]string `json:"config,omitempty"`
	Apply          func(context.Context) error
	Measure        func(context.Context) (Measurement, error)
	Revert         func(context.Context) error
}

type RungResult struct {
	ID             string                 `json:"id"`
	Description    string                 `json:"description,omitempty"`
	BaselineValue  float64                `json:"baseline_value"`
	MeasuredValue  float64                `json:"measured_value"`
	DeltaPct       float64                `json:"delta_pct"`
	GatesPassed    bool                   `json:"gates_passed"`
	GateResults    []enginekit.EvalResult `json:"gate_results,omitempty"`
	PriorScore     *PriorScore            `json:"prior_score,omitempty"`
	StaticRejected bool                   `json:"static_rejected,omitempty"`
	StaticFindings []string               `json:"static_findings,omitempty"`
	Kept           bool                   `json:"kept"`
	Reverted       bool                   `json:"reverted"`
	Reason         string                 `json:"reason,omitempty"`
}

type ClimbReceipt struct {
	Objective     Objective        `json:"objective"`
	BaselineValue float64          `json:"baseline_value"`
	FinalValue    float64          `json:"final_value"`
	WinnerRungID  string           `json:"winner_rung_id,omitempty"`
	Preflight     *PreflightReport `json:"preflight,omitempty"`
	Rungs         []RungResult     `json:"rungs"`
}

type Runner struct {
	cfg Config
}

func NewRunner(cfg Config) *Runner {
	if cfg.WarmupRuns < 0 {
		cfg.WarmupRuns = 0
	}
	if cfg.MeasureRuns <= 0 {
		cfg.MeasureRuns = 1
	}
	if cfg.Objective.Metric == "" {
		cfg.Objective = Objective{
			Metric:         MetricDecodeTokPerSec,
			HigherIsBetter: true,
		}
	}
	return &Runner{cfg: cfg}
}

func (r *Runner) Run(ctx context.Context, measureBaseline func(context.Context) (Measurement, error), rungs []Rung) (ClimbReceipt, error) {
	if measureBaseline == nil {
		return ClimbReceipt{}, errors.New("climb: measureBaseline function is nil")
	}

	var spec ContextSpec
	if r.cfg.ContextSpec != nil {
		spec = *r.cfg.ContextSpec
	} else {
		spec = inferContextSpecFromRungs(rungs)
	}
	report := EvaluateContext(spec)
	preflight := &report
	if report.Verdict != VerdictProceed && !r.cfg.AllowPreflightOverride {
		return ClimbReceipt{
			Objective: r.cfg.Objective,
			Preflight: preflight,
		}, fmt.Errorf("climb: context preflight %s: %s", report.Verdict, report.Summary)
	}

	baseline, err := r.sample(ctx, measureBaseline)
	if err != nil {
		return ClimbReceipt{}, fmt.Errorf("climb: baseline measurement: %w", err)
	}

	receipt := ClimbReceipt{
		Objective:     r.cfg.Objective,
		BaselineValue: baseline.Value,
		FinalValue:    baseline.Value,
		Preflight:     preflight,
		Rungs:         make([]RungResult, 0, len(rungs)),
	}

	type scheduledRung struct {
		rung       Rung
		priorScore *PriorScore
		origIdx    int
	}
	ordered := make([]scheduledRung, len(rungs))
	for i, rung := range rungs {
		ordered[i] = scheduledRung{rung: rung, origIdx: i}
		if r.cfg.PriorScorer != nil {
			ps, err := r.cfg.PriorScorer.Score(ctx, priorCandidateFromRung(rung))
			if err != nil {
				return receipt, fmt.Errorf("climb: prior score rung %q: %w", rung.ID, err)
			}
			psCopy := ps
			ordered[i].priorScore = &psCopy
		}
	}
	if r.cfg.PriorScorer != nil && len(ordered) > 1 {
		sort.SliceStable(ordered, func(i, j int) bool {
			si := ordered[i].priorScore.EffectiveScore()
			sj := ordered[j].priorScore.EffectiveScore()
			if si != sj {
				return si > sj
			}
			return ordered[i].origIdx < ordered[j].origIdx
		})
	}

	currentBest := baseline.Value
	prevKernel := "baseline"
	prevDisasm := ""
	for _, entry := range ordered {
		rung := entry.rung
		if r.cfg.StaticGate != nil {
			sgRes, err := r.cfg.StaticGate.Check(ctx, staticCheckInputFromRung(rung))
			if err != nil {
				return receipt, fmt.Errorf("climb: static gate rung %q: %w", rung.ID, err)
			}
			if !sgRes.Passed {
				reason := sgRes.Reason
				if reason == "" {
					reason = "rejected by static gate"
				}
				receipt.Rungs = append(receipt.Rungs, RungResult{
					ID:             rung.ID,
					Description:    rung.Description,
					BaselineValue:  currentBest,
					MeasuredValue:  currentBest,
					PriorScore:     entry.priorScore,
					StaticRejected: true,
					StaticFindings: sgRes.Findings,
					Reason:         reason,
				})
				continue
			}
		}

		if rung.Measure == nil {
			return receipt, fmt.Errorf("climb: rung %q has nil Measure function", rung.ID)
		}
		if rung.Apply != nil {
			if err := rung.Apply(ctx); err != nil {
				return receipt, fmt.Errorf("climb: apply rung %q: %w", rung.ID, err)
			}
		}

		measured, err := r.sample(ctx, rung.Measure)
		if err != nil {
			return receipt, fmt.Errorf("climb: measure rung %q: %w", rung.ID, err)
		}

		deltaPct := computeDeltaPct(currentBest, measured.Value, r.cfg.Objective.HigherIsBetter)
		gatesPassed, gateResults := enginekit.EvaluateGates(ctx, measured.EvalSnapshot, r.cfg.EvalGates)

		res := RungResult{
			ID:            rung.ID,
			Description:   rung.Description,
			BaselineValue: currentBest,
			MeasuredValue: measured.Value,
			DeltaPct:      deltaPct,
			GatesPassed:   gatesPassed,
			GateResults:   gateResults,
			PriorScore:    entry.priorScore,
		}

		if gatesPassed && deltaPct > r.cfg.MinDeltaPct {
			prevBest := currentBest
			res.Kept = true
			res.Reason = fmt.Sprintf("improved by %.2f%% (min %.2f%%) with all gates green", deltaPct, r.cfg.MinDeltaPct)
			currentBest = measured.Value
			receipt.FinalValue = measured.Value
			receipt.WinnerRungID = rung.ID

			kernelAfter := rung.KernelName
			if kernelAfter == "" {
				kernelAfter = rung.ID
			}
			if r.cfg.WinnerPairSink != nil {
				rootCause := ""
				if entry.priorScore != nil {
					rootCause = entry.priorScore.RootCausePipe
				}
				fixSummary := rung.Description
				if fixSummary == "" {
					fixSummary = res.Reason
				}
				pair := WinnerClimbPair{
					Schema:         WinnerClimbPairSchema,
					ID:             "climb-" + rung.ID,
					OpFamily:       rung.OpFamily,
					KernelBefore:   prevKernel,
					KernelAfter:    kernelAfter,
					TargetArch:     rung.Arch,
					RootCausePipe:  rootCause,
					BeforeSASSOrIR: splitDisasmLines(prevDisasm),
					AfterSASSOrIR:  splitDisasmLines(rung.Disasm),
					BeforeMetric:   fmt.Sprintf("%s=%.4f", r.cfg.Objective.Metric, prevBest),
					AfterMetric:    fmt.Sprintf("%s=%.4f", r.cfg.Objective.Metric, measured.Value),
					SpeedupNote:    fmt.Sprintf("%.2f%% improvement", deltaPct),
					FixSummary:     fixSummary,
					BitExactSafe:   gatesPassed,
					ProvenanceTag:  "climb-runner",
					LessonOrCommit: rung.ID,
					SourceRef:      rung.SourcePath,
				}
				if err := r.cfg.WinnerPairSink.RecordWinnerPair(ctx, pair); err != nil {
					return receipt, fmt.Errorf("climb: record winner pair %q: %w", rung.ID, err)
				}
			}
			prevKernel = kernelAfter
			prevDisasm = rung.Disasm
		} else {
			res.Reason = rejectionReason(gatesPassed, gateResults, deltaPct, r.cfg.MinDeltaPct)
			if rung.Revert != nil {
				if err := rung.Revert(ctx); err != nil {
					return receipt, fmt.Errorf("climb: revert rung %q: %w", rung.ID, err)
				}
				res.Reverted = true
			}
		}

		receipt.Rungs = append(receipt.Rungs, res)
	}

	if r.cfg.ReceiptSink != nil {
		if err := r.cfg.ReceiptSink.Record(ctx, receipt); err != nil {
			return receipt, fmt.Errorf("climb: record receipt: %w", err)
		}
	}

	return receipt, nil
}

func (r *Runner) sample(ctx context.Context, fn func(context.Context) (Measurement, error)) (Measurement, error) {
	for i := 0; i < r.cfg.WarmupRuns; i++ {
		if _, err := fn(ctx); err != nil {
			return Measurement{}, fmt.Errorf("warmup run %d: %w", i+1, err)
		}
	}

	var sumValue float64
	var sumParity, sumVRAM, sumTTFT, sumTPOT, sumDecode float64
	var minContext, minConcurrency int
	var lastMeta map[string]any

	n := r.cfg.MeasureRuns
	for i := 0; i < n; i++ {
		m, err := fn(ctx)
		if err != nil {
			return Measurement{}, fmt.Errorf("measure run %d: %w", i+1, err)
		}
		sumValue += m.Value
		sumParity += m.EvalSnapshot.GreedyParity
		sumVRAM += m.EvalSnapshot.VRAMGB
		sumTTFT += m.EvalSnapshot.TTFTMs
		sumTPOT += m.EvalSnapshot.TPOTMs
		sumDecode += m.EvalSnapshot.DecodeTokPerSec
		if i == 0 || m.EvalSnapshot.ContextWindow < minContext {
			minContext = m.EvalSnapshot.ContextWindow
		}
		if i == 0 || m.EvalSnapshot.Concurrency < minConcurrency {
			minConcurrency = m.EvalSnapshot.Concurrency
		}
		lastMeta = m.EvalSnapshot.Metadata
	}

	count := float64(n)
	return Measurement{
		Value: sumValue / count,
		EvalSnapshot: enginekit.EvalSnapshot{
			GreedyParity:    sumParity / count,
			ContextWindow:   minContext,
			Concurrency:     minConcurrency,
			VRAMGB:          sumVRAM / count,
			TTFTMs:          sumTTFT / count,
			TPOTMs:          sumTPOT / count,
			DecodeTokPerSec: sumDecode / count,
			Metadata:        lastMeta,
		},
	}, nil
}

func computeDeltaPct(baseline, measured float64, higherIsBetter bool) float64 {
	diff := measured - baseline
	if !higherIsBetter {
		diff = baseline - measured
	}
	if baseline == 0 {
		if diff > 0 {
			return 100
		}
		if diff < 0 {
			return -100
		}
		return 0
	}
	return (diff / math.Abs(baseline)) * 100
}

func rejectionReason(gatesPassed bool, gateResults []enginekit.EvalResult, deltaPct, minDeltaPct float64) string {
	if !gatesPassed {
		for _, gr := range gateResults {
			if !gr.Passed {
				if gr.Reason != "" {
					return fmt.Sprintf("gate %s failed: %s", gr.Gate, gr.Reason)
				}
				return fmt.Sprintf("gate %s failed", gr.Gate)
			}
		}
		return "eval gate failed"
	}
	return fmt.Sprintf("delta %.2f%% did not exceed min %.2f%%", deltaPct, minDeltaPct)
}

func objectiveForMetric(metric MetricName) (Objective, bool) {
	switch metric {
	case MetricDecodeTokPerSec, MetricAggTokPerSec:
		return Objective{Metric: metric, HigherIsBetter: true}, true
	case MetricTTFTMs, MetricVRAMGB:
		return Objective{Metric: metric, HigherIsBetter: false}, true
	default:
		return Objective{}, false
	}
}

func RunCLI(stdout, stderr io.Writer, argv []string) int {
	fs := flag.NewFlagSet("engine climb", flag.ContinueOnError)
	fs.SetOutput(stderr)
	objFlag := fs.String("objective", string(MetricDecodeTokPerSec), "optimization metric (decode_tok_s|ttft_ms|agg_tok_s|vram_gb)")
	warmupFlag := fs.Int("warmup", 1, "number of discarded warmup runs per measurement")
	runsFlag := fs.Int("runs", 3, "number of averaged measurement runs per step")
	minDeltaFlag := fs.Float64("min-delta", 1.0, "minimum improvement percentage required to keep a rung")
	dryRunFlag := fs.Bool("dry-run", false, "validate configuration and print plan without mutating engine state")
	jsonFlag := fs.Bool("json", false, "emit machine-readable JSON")
	if err := fs.Parse(argv); err != nil {
		return 2
	}

	obj, ok := objectiveForMetric(MetricName(*objFlag))
	if !ok {
		fmt.Fprintf(stderr, "fak engine climb: unknown objective %q (expected decode_tok_s|ttft_ms|agg_tok_s|vram_gb)\n", *objFlag)
		return 2
	}
	if *warmupFlag < 0 {
		fmt.Fprintln(stderr, "fak engine climb: --warmup must be >= 0")
		return 2
	}
	if *runsFlag <= 0 {
		fmt.Fprintln(stderr, "fak engine climb: --runs must be > 0")
		return 2
	}

	cfg := Config{
		Objective:   obj,
		WarmupRuns:  *warmupFlag,
		MeasureRuns: *runsFlag,
		MinDeltaPct: *minDeltaFlag,
	}

	if *dryRunFlag {
		if *jsonFlag {
			return encodeJSON(stdout, stderr, struct {
				DryRun bool   `json:"dry_run"`
				Config Config `json:"config"`
			}{DryRun: true, Config: cfg})
		}
		fmt.Fprintf(stdout, "dry-run: objective=%s higher_is_better=%v warmup=%d runs=%d min_delta=%.2f%%\n",
			cfg.Objective.Metric, cfg.Objective.HigherIsBetter, cfg.WarmupRuns, cfg.MeasureRuns, cfg.MinDeltaPct)
		return 0
	}

	runner := NewRunner(cfg)
	receipt, err := runner.Run(context.Background(), func(context.Context) (Measurement, error) {
		return Measurement{
			Value: 0,
			EvalSnapshot: enginekit.EvalSnapshot{
				GreedyParity: 1.0,
			},
		}, nil
	}, nil)
	if err != nil {
		fmt.Fprintf(stderr, "fak engine climb: %v\n", err)
		return 1
	}

	if *jsonFlag {
		return encodeJSON(stdout, stderr, receipt)
	}
	fmt.Fprintf(stdout, "climb complete: objective=%s baseline=%.2f final=%.2f rungs=%d\n",
		receipt.Objective.Metric, receipt.BaselineValue, receipt.FinalValue, len(receipt.Rungs))
	return 0
}

func encodeJSON(stdout, stderr io.Writer, v any) int {
	enc := json.NewEncoder(stdout)
	enc.SetIndent("", "  ")
	if err := enc.Encode(v); err != nil {
		fmt.Fprintf(stderr, "fak engine climb: encode json: %v\n", err)
		return 1
	}
	return 0
}
