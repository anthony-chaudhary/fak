package scorecard

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"os"
	"sort"
	"strings"
)

const LabeledCorpusSchema = "fak-scorecard-labeled-corpus/1"

const CorpusEvalReceiptSchema = "fak-scorecard-corpus-eval/1"

type LabeledSample struct {
	ID            string          `json:"id"`
	Negative      bool            `json:"negative,omitempty"`
	ExpectedRules []string        `json:"expected_rules"`
	Input         json.RawMessage `json:"input"`
}

type LabeledCorpus struct {
	Schema         string          `json:"schema"`
	CorpusID       string          `json:"corpus_id"`
	CorpusRevision string          `json:"corpus_revision"`
	DeclaredRules  []string        `json:"declared_rules"`
	Samples        []LabeledSample `json:"samples"`
}

type CorpusEvalOptions struct {
	AnalyzerRevision   string
	MinPrecision       float64
	MinRecall          float64
	RequireFullSupport bool
}

type RuleMetrics struct {
	Rule      string  `json:"rule"`
	TP        int     `json:"tp"`
	FP        int     `json:"fp"`
	FN        int     `json:"fn"`
	Support   int     `json:"support"`
	Precision float64 `json:"precision"`
	Recall    float64 `json:"recall"`
}

type CorpusEvalReceipt struct {
	Schema           string        `json:"schema"`
	CorpusID         string        `json:"corpus_id"`
	CorpusRevision   string        `json:"corpus_revision"`
	CorpusSHA256     string        `json:"corpus_sha256"`
	AnalyzerRevision string        `json:"analyzer_revision"`
	SamplesTotal     int           `json:"samples_total"`
	NegativeSamples  int           `json:"negative_samples"`
	DeclaredRules    []string      `json:"declared_rules"`
	UnsupportedRules []string      `json:"unsupported_rules"`
	PerRule          []RuleMetrics `json:"per_rule"`
	TotalTP          int           `json:"total_tp"`
	TotalFP          int           `json:"total_fp"`
	TotalFN          int           `json:"total_fn"`
	Precision        float64       `json:"precision"`
	Recall           float64       `json:"recall"`
	GatePassed       bool          `json:"gate_passed"`
	FailureReasons   []string      `json:"failure_reasons"`
}

func LoadLabeledCorpus(path string) (LabeledCorpus, string, error) {
	raw, err := os.ReadFile(path)
	if err != nil {
		return LabeledCorpus{}, "", err
	}
	var c LabeledCorpus
	if err := json.Unmarshal(raw, &c); err != nil {
		return LabeledCorpus{}, "", err
	}
	if c.Schema != LabeledCorpusSchema {
		return LabeledCorpus{}, "", fmt.Errorf("unexpected corpus schema %q, want %q", c.Schema, LabeledCorpusSchema)
	}
	sum := sha256.Sum256(raw)
	return c, hex.EncodeToString(sum[:]), nil
}

func EvaluateLabeledCorpus(
	corpus LabeledCorpus,
	corpusSHA256 string,
	opts CorpusEvalOptions,
	run func(LabeledSample) ([]string, error),
) (CorpusEvalReceipt, error) {
	if corpus.Schema != LabeledCorpusSchema {
		return CorpusEvalReceipt{}, fmt.Errorf("unexpected corpus schema %q", corpus.Schema)
	}
	if strings.TrimSpace(corpus.CorpusID) == "" {
		return CorpusEvalReceipt{}, fmt.Errorf("corpus_id is required")
	}
	if strings.TrimSpace(corpus.CorpusRevision) == "" {
		return CorpusEvalReceipt{}, fmt.Errorf("corpus_revision is required")
	}
	if strings.TrimSpace(opts.AnalyzerRevision) == "" {
		return CorpusEvalReceipt{}, fmt.Errorf("analyzer_revision is required")
	}
	if run == nil {
		return CorpusEvalReceipt{}, fmt.Errorf("analyzer callback is required")
	}
	if corpusSHA256 == "" {
		canonical, err := json.Marshal(corpus)
		if err != nil {
			return CorpusEvalReceipt{}, err
		}
		sum := sha256.Sum256(canonical)
		corpusSHA256 = hex.EncodeToString(sum[:])
	}

	ruleSet := make(map[string]struct{}, len(corpus.DeclaredRules))
	declared := make([]string, 0, len(corpus.DeclaredRules))
	for _, r := range corpus.DeclaredRules {
		r = strings.TrimSpace(r)
		if r == "" {
			continue
		}
		if _, ok := ruleSet[r]; !ok {
			ruleSet[r] = struct{}{}
			declared = append(declared, r)
		}
	}
	sort.Strings(declared)

	samples := make([]LabeledSample, len(corpus.Samples))
	copy(samples, corpus.Samples)
	sort.Slice(samples, func(i, j int) bool { return samples[i].ID < samples[j].ID })

	metricsByRule := make(map[string]*RuleMetrics, len(declared))
	for _, r := range declared {
		metricsByRule[r] = &RuleMetrics{Rule: r}
	}
	ensureRule := func(r string) *RuleMetrics {
		m, ok := metricsByRule[r]
		if !ok {
			m = &RuleMetrics{Rule: r}
			metricsByRule[r] = m
		}
		return m
	}

	negCount := 0
	for _, sample := range samples {
		if sample.Negative {
			negCount++
		}
		expected := make(map[string]struct{}, len(sample.ExpectedRules))
		for _, r := range sample.ExpectedRules {
			r = strings.TrimSpace(r)
			if r != "" {
				expected[r] = struct{}{}
				ensureRule(r).Support++
			}
		}
		gotList, err := run(sample)
		if err != nil {
			return CorpusEvalReceipt{}, fmt.Errorf("sample %q: %w", sample.ID, err)
		}
		actual := make(map[string]struct{}, len(gotList))
		for _, r := range gotList {
			r = strings.TrimSpace(r)
			if r != "" {
				actual[r] = struct{}{}
			}
		}
		for r := range expected {
			if _, hit := actual[r]; hit {
				ensureRule(r).TP++
			} else {
				ensureRule(r).FN++
			}
		}
		for r := range actual {
			if _, want := expected[r]; !want {
				ensureRule(r).FP++
			}
		}
	}

	allRuleNames := make([]string, 0, len(metricsByRule))
	for r := range metricsByRule {
		allRuleNames = append(allRuleNames, r)
	}
	sort.Strings(allRuleNames)

	perRule := make([]RuleMetrics, 0, len(allRuleNames))
	unsupported := make([]string, 0)
	failures := make([]string, 0)
	totalTP, totalFP, totalFN := 0, 0, 0

	for _, r := range allRuleNames {
		m := metricsByRule[r]
		totalTP += m.TP
		totalFP += m.FP
		totalFN += m.FN
		if m.TP+m.FP > 0 {
			m.Precision = float64(m.TP) / float64(m.TP+m.FP)
		} else if m.Support == 0 {
			m.Precision = 0
		} else {
			m.Precision = 1
		}
		if m.TP+m.FN > 0 {
			m.Recall = float64(m.TP) / float64(m.TP+m.FN)
		}
		perRule = append(perRule, *m)
		if m.Support == 0 {
			unsupported = append(unsupported, r)
			if opts.RequireFullSupport {
				failures = append(failures, fmt.Sprintf("unsupported_rule:%s", r))
			}
			if m.FP > 0 {
				failures = append(failures, fmt.Sprintf("rule_false_positive:%s(fp=%d)", r, m.FP))
			}
			continue
		}
		if opts.MinPrecision > 0 && m.Precision < opts.MinPrecision {
			failures = append(failures, fmt.Sprintf("rule_precision_below_floor:%s(%.4f<%.4f)", r, m.Precision, opts.MinPrecision))
		}
		if opts.MinRecall > 0 && m.Recall < opts.MinRecall {
			failures = append(failures, fmt.Sprintf("rule_recall_below_floor:%s(%.4f<%.4f)", r, m.Recall, opts.MinRecall))
		}
	}

	var precision, recall float64
	if totalTP+totalFP > 0 {
		precision = float64(totalTP) / float64(totalTP+totalFP)
	}
	if totalTP+totalFN > 0 {
		recall = float64(totalTP) / float64(totalTP+totalFN)
	}
	if opts.MinPrecision > 0 && precision < opts.MinPrecision {
		failures = append(failures, fmt.Sprintf("aggregate_precision_below_floor:%.4f<%.4f", precision, opts.MinPrecision))
	}
	if opts.MinRecall > 0 && recall < opts.MinRecall {
		failures = append(failures, fmt.Sprintf("aggregate_recall_below_floor:%.4f<%.4f", recall, opts.MinRecall))
	}
	sort.Strings(unsupported)
	sort.Strings(failures)

	return CorpusEvalReceipt{
		Schema:           CorpusEvalReceiptSchema,
		CorpusID:         corpus.CorpusID,
		CorpusRevision:   corpus.CorpusRevision,
		CorpusSHA256:     corpusSHA256,
		AnalyzerRevision: opts.AnalyzerRevision,
		SamplesTotal:     len(samples),
		NegativeSamples:  negCount,
		DeclaredRules:    declared,
		UnsupportedRules: unsupported,
		PerRule:          perRule,
		TotalTP:          totalTP,
		TotalFP:          totalFP,
		TotalFN:          totalFN,
		Precision:        precision,
		Recall:           recall,
		GatePassed:       len(failures) == 0,
		FailureReasons:   failures,
	}, nil
}
