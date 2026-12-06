package scorecard

import (
	"bytes"
	"encoding/json"
	"path/filepath"
	"testing"
)

func floatPtr(v float64) *float64 { return &v }

func runCacheHealthFixtureAnalyzer(sample LabeledSample) ([]string, error) {
	var values map[string]float64
	if err := json.Unmarshal(sample.Input, &values); err != nil {
		return nil, err
	}
	var facts CacheHealthFacts
	if v, ok := values[CacheHealthPosture]; ok {
		facts.ManagedCachePosture = floatPtr(v)
	}
	if v, ok := values[CacheHealthReuse]; ok {
		facts.ReuseRatio = floatPtr(v)
	}
	if v, ok := values[CacheHealthShed]; ok {
		facts.ShedEffectiveness = floatPtr(v)
	}
	if v, ok := values[CacheHealthAgreement]; ok {
		facts.WitnessedObservedAgreement = floatPtr(v)
	}
	if v, ok := values[CacheHealthUpgradeFired]; ok {
		facts.UpgradeFiredRate = floatPtr(v)
	}
	payload := ComposeCacheHealth(facts)
	var fired []string
	for _, kpi := range payload.KPIs {
		if len(kpi.Defects) > 0 {
			fired = append(fired, kpi.Key)
		}
	}
	return fired, nil
}

func TestEvaluateLabeledCorpusRepresentativeAnalyzer(t *testing.T) {
	corpus, sha, err := LoadLabeledCorpus(filepath.Join("testdata", "cachehealth_corpus.json"))
	if err != nil {
		t.Fatalf("LoadLabeledCorpus: %v", err)
	}
	receipt, err := EvaluateLabeledCorpus(corpus, sha, CorpusEvalOptions{
		AnalyzerRevision:   "pkg/scorecard@cachehealth-v1",
		MinPrecision:       1.0,
		MinRecall:          1.0,
		RequireFullSupport: true,
	}, runCacheHealthFixtureAnalyzer)
	if err != nil {
		t.Fatalf("EvaluateLabeledCorpus: %v", err)
	}
	if !receipt.GatePassed {
		t.Fatalf("expected GatePassed=true, failures=%v", receipt.FailureReasons)
	}
	if receipt.CorpusRevision != "2026-12-06.1" || receipt.CorpusSHA256 != sha || receipt.AnalyzerRevision != "pkg/scorecard@cachehealth-v1" {
		t.Fatalf("unexpected revision metadata: %+v", receipt)
	}
	if receipt.TotalTP != 5 || receipt.TotalFP != 0 || receipt.TotalFN != 0 {
		t.Fatalf("counts = TP:%d FP:%d FN:%d, want 5/0/0", receipt.TotalTP, receipt.TotalFP, receipt.TotalFN)
	}
	if receipt.Precision != 1.0 || receipt.Recall != 1.0 {
		t.Fatalf("precision=%.4f recall=%.4f, want 1.0/1.0", receipt.Precision, receipt.Recall)
	}
	if len(receipt.UnsupportedRules) != 0 {
		t.Fatalf("unexpected unsupported rules: %v", receipt.UnsupportedRules)
	}
	if receipt.NegativeSamples != 2 {
		t.Fatalf("negative_samples = %d, want 2", receipt.NegativeSamples)
	}
}

func TestEvaluateLabeledCorpusDeterministicRepeatedRuns(t *testing.T) {
	corpus, sha, err := LoadLabeledCorpus(filepath.Join("testdata", "cachehealth_corpus.json"))
	if err != nil {
		t.Fatalf("LoadLabeledCorpus: %v", err)
	}
	opts := CorpusEvalOptions{
		AnalyzerRevision:   "pkg/scorecard@cachehealth-v1",
		MinPrecision:       1.0,
		MinRecall:          1.0,
		RequireFullSupport: true,
	}
	var baseline []byte
	for i := 0; i < 5; i++ {
		receipt, err := EvaluateLabeledCorpus(corpus, sha, opts, runCacheHealthFixtureAnalyzer)
		if err != nil {
			t.Fatalf("run %d: %v", i, err)
		}
		enc, err := json.Marshal(receipt)
		if err != nil {
			t.Fatalf("marshal %d: %v", i, err)
		}
		if i == 0 {
			baseline = enc
		} else if !bytes.Equal(baseline, enc) {
			t.Fatalf("non-deterministic receipt on run %d:\ngot:  %s\nwant: %s", i, enc, baseline)
		}
	}
}

func TestEvaluateLabeledCorpusFalsePositiveRegressionFailsGate(t *testing.T) {
	corpus, sha, err := LoadLabeledCorpus(filepath.Join("testdata", "cachehealth_corpus.json"))
	if err != nil {
		t.Fatalf("LoadLabeledCorpus: %v", err)
	}
	mutatedAnalyzer := func(sample LabeledSample) ([]string, error) {
		got, err := runCacheHealthFixtureAnalyzer(sample)
		if err != nil {
			return nil, err
		}
		if sample.Negative {
			got = append(got, CacheHealthReuse)
		}
		return got, nil
	}
	receipt, err := EvaluateLabeledCorpus(corpus, sha, CorpusEvalOptions{
		AnalyzerRevision:   "pkg/scorecard@cachehealth-v1+fp-regression",
		MinPrecision:       1.0,
		MinRecall:          1.0,
		RequireFullSupport: true,
	}, mutatedAnalyzer)
	if err != nil {
		t.Fatalf("EvaluateLabeledCorpus: %v", err)
	}
	if receipt.GatePassed {
		t.Fatalf("expected GatePassed=false on false-positive regression, got %+v", receipt)
	}
	if receipt.TotalFP != 2 || receipt.Precision >= 1.0 {
		t.Fatalf("expected TotalFP=2 and Precision<1.0, got FP=%d Precision=%.4f", receipt.TotalFP, receipt.Precision)
	}
	if len(receipt.FailureReasons) == 0 {
		t.Fatal("expected non-empty FailureReasons on regression")
	}
}

func TestEvaluateLabeledCorpusSurfacesUnsupportedRulesSeparately(t *testing.T) {
	corpus, sha, err := LoadLabeledCorpus(filepath.Join("testdata", "cachehealth_corpus.json"))
	if err != nil {
		t.Fatalf("LoadLabeledCorpus: %v", err)
	}
	corpus.DeclaredRules = append(corpus.DeclaredRules, "untested_future_rule")
	receipt, err := EvaluateLabeledCorpus(corpus, sha, CorpusEvalOptions{
		AnalyzerRevision:   "pkg/scorecard@cachehealth-v1",
		MinPrecision:       1.0,
		MinRecall:          1.0,
		RequireFullSupport: true,
	}, runCacheHealthFixtureAnalyzer)
	if err != nil {
		t.Fatalf("EvaluateLabeledCorpus: %v", err)
	}
	if receipt.GatePassed {
		t.Fatalf("aggregate score must not hide unsupported rule; got GatePassed=true (%+v)", receipt)
	}
	if len(receipt.UnsupportedRules) != 1 || receipt.UnsupportedRules[0] != "untested_future_rule" {
		t.Fatalf("UnsupportedRules = %v, want [untested_future_rule]", receipt.UnsupportedRules)
	}
}
