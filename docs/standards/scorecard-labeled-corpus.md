# Scorecard Labeled Precision/Recall Corpus Contract

`pkg/scorecard` provides a deterministic labeled-corpus evaluator (`EvaluateLabeledCorpus`, schema `fak-scorecard-labeled-corpus/1`, receipt `fak-scorecard-corpus-eval/1`) so analyzer and scorecard rule changes are falsifiable under matched corpus and analyzer revisions.

## Analyzer Eligibility

An analyzer or scorecard is eligible for this benchmark contract when:

1. **Deterministic rule emission**: given a fixture input, it emits a deterministic set of stable rule or debt IDs without network calls, wall-clock dependence, or model-judged labels.
2. **Explicit positive and negative fixtures**: the committed corpus includes positive examples covering every declared rule and explicit negative examples (`"negative": true`, `"expected_rules": []`) where no rule may fire.
3. **Quality-constrained gating**: aggregate precision/recall never hides per-rule zero support (`unsupported_rules`) or per-rule precision/recall regressions (`failure_reasons`).
4. **Matched revision provenance**: every evaluation receipt records `corpus_id`, `corpus_revision`, `corpus_sha256`, and `analyzer_revision`.
