package armbench

import (
	"bytes"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"io"
	"math"
	"os"
	"sort"
	"strings"
	"time"
)

const (
	ComparisonLedgerSchema     = "fak.armbench.comparison-ledger/1"
	ComparisonLedgerDiffSchema = "fak.armbench.comparison-ledger-diff/1"

	ReasonComparisonArtifactMissing = "COMPARISON_ARTIFACT_MISSING"
	ReasonComparisonArtifactDigest  = "COMPARISON_ARTIFACT_DIGEST_MISMATCH"
	ReasonComparisonProvenance      = "COMPARISON_PROVENANCE_INVALID"
	ReasonComparisonLedgerInvalid   = "COMPARISON_LEDGER_INVALID"
	DriftModel                      = "model_drift"
	DriftCorpus                     = "corpus_drift"
	DriftHarness                    = "harness_drift"
	DriftCapability                 = "capability_drift"
	DriftMeasuredRegression         = "measured_regression"
	DriftMeasurementAbstained       = "measurement_abstained"
	DriftNoRegression               = "no_regression"
)

// ProvenanceField is an explicitly supplied, already-redacted key/value. A
// slice, rather than a map, makes duplicate keys a refusal and canonical order
// visible in the artifact.
type ProvenanceField struct {
	Name  string `json:"name"`
	Value string `json:"value"`
}

// ExecutionProvenance contains no ambient discovery. The caller supplies every
// value and attests that identifiers and argv have already been redacted.
type ExecutionProvenance struct {
	Redacted    bool              `json:"redacted"`
	Command     []string          `json:"command"`
	Worker      string            `json:"worker"`
	Environment []ProvenanceField `json:"environment"`
	Modules     []ProvenanceField `json:"modules"`
}

type ComparisonProvenance struct {
	A ExecutionProvenance `json:"a"`
	B ExecutionProvenance `json:"b"`
}

type ComparisonArtifactInput struct {
	Path           string
	ExpectedSHA256 string
}

type ComparisonLedgerRequest struct {
	ObservedAt string
	A          ComparisonArtifactInput
	B          ComparisonArtifactInput
	Provenance ComparisonProvenance
}

type ComparisonArtifact struct {
	ManifestIdentity string `json:"manifest_identity"`
	RunSHA256        string `json:"run_sha256"`
	ReportSHA256     string `json:"report_sha256"`
}

type MeasuredRegression struct {
	ArmID       string  `json:"arm_id"`
	Metric      string  `json:"metric"`
	A           float64 `json:"a"`
	B           float64 `json:"b"`
	SampleCount int     `json:"sample_count"`
}

type MeasurementAbstention struct {
	ArmID     string `json:"arm_id"`
	Reason    string `json:"reason"`
	AMeasured int    `json:"a_measured"`
	BMeasured int    `json:"b_measured"`
}

type MeasurementCoverage struct {
	ArmID       string  `json:"arm_id"`
	AMeasured   int     `json:"a_measured"`
	BMeasured   int     `json:"b_measured"`
	AKeysSHA256 string  `json:"a_keys_sha256"`
	BKeysSHA256 string  `json:"b_keys_sha256"`
	Paired      bool    `json:"paired"`
	AMeanScore  float64 `json:"a_mean_score"`
	BMeanScore  float64 `json:"b_mean_score"`
	APassRate   float64 `json:"a_pass_rate"`
	BPassRate   float64 `json:"b_pass_rate"`
}

type ComparisonLedger struct {
	Schema          string                  `json:"schema"`
	LedgerSHA256    string                  `json:"ledger_sha256"`
	ObservedAt      string                  `json:"observed_at"`
	A               ComparisonArtifact      `json:"a"`
	B               ComparisonArtifact      `json:"b"`
	Provenance      ComparisonProvenance    `json:"provenance"`
	Classes         []string                `json:"classes"`
	IdentityDrift   []ComparabilityField    `json:"identity_drift,omitempty"`
	ProvenanceDrift []string                `json:"provenance_drift,omitempty"`
	Regressions     []MeasuredRegression    `json:"regressions,omitempty"`
	Abstentions     []MeasurementAbstention `json:"abstentions,omitempty"`
	Measurements    []MeasurementCoverage   `json:"measurements,omitempty"`
	Publishable     bool                    `json:"publishable"`
}

type ComparisonLedgerChange struct {
	Field string `json:"field"`
	A     string `json:"a"`
	B     string `json:"b"`
}

type ComparisonLedgerDiff struct {
	Schema         string                   `json:"schema"`
	ALedgerSHA256  string                   `json:"a_ledger_sha256"`
	BLedgerSHA256  string                   `json:"b_ledger_sha256"`
	Same           bool                     `json:"same"`
	SameReportPair bool                     `json:"same_report_pair"`
	AClasses       []string                 `json:"a_classes"`
	BClasses       []string                 `json:"b_classes"`
	Changes        []ComparisonLedgerChange `json:"changes,omitempty"`
}

func BuildComparisonLedger(req ComparisonLedgerRequest) (*ComparisonLedger, error) {
	if _, err := time.Parse(time.RFC3339Nano, req.ObservedAt); err != nil {
		return nil, refuse(ReasonComparisonLedgerInvalid, "observed_at %q is not RFC3339Nano", req.ObservedAt)
	}
	p := req.Provenance
	if err := canonicalizeProvenance(&p); err != nil {
		return nil, err
	}
	aRun, aArtifact, _, err := loadComparisonArtifact("a", req.A)
	if err != nil {
		return nil, err
	}
	bRun, bArtifact, _, err := loadComparisonArtifact("b", req.B)
	if err != nil {
		return nil, err
	}

	identityDrift, _ := CheckRunsComparable(aRun, bRun)
	provenanceDrift := compareProvenance(p.A, p.B)
	classes := classifyIdentityDrift(identityDrift)
	if len(provenanceDrift) > 0 {
		classes = appendUnique(classes, DriftHarness)
	}
	regressions := []MeasuredRegression(nil)
	abstentions := []MeasurementAbstention(nil)
	measurements := []MeasurementCoverage(nil)
	if len(identityDrift) == 0 && len(provenanceDrift) == 0 {
		regressions, abstentions, measurements, err = measuredRegressions(aRun, bRun)
		if err != nil {
			return nil, err
		}
		if len(abstentions) > 0 {
			regressions = nil
			classes = append(classes, DriftMeasurementAbstained)
		} else if len(regressions) > 0 {
			classes = append(classes, DriftMeasuredRegression)
		} else {
			classes = append(classes, DriftNoRegression)
		}
	}
	sort.Strings(classes)
	ledger := &ComparisonLedger{
		Schema: ComparisonLedgerSchema, ObservedAt: req.ObservedAt,
		A: aArtifact, B: bArtifact, Provenance: p, Classes: classes,
		IdentityDrift: identityDrift, ProvenanceDrift: provenanceDrift,
		Regressions: regressions, Abstentions: abstentions, Measurements: measurements, Publishable: true,
	}
	ledger.LedgerSHA256, err = comparisonLedgerDigest(ledger)
	if err != nil {
		return nil, err
	}
	return ledger, nil
}

func loadComparisonArtifact(side string, in ComparisonArtifactInput) (*Run, ComparisonArtifact, *Report, error) {
	if strings.TrimSpace(in.Path) == "" || strings.TrimSpace(in.ExpectedSHA256) == "" {
		return nil, ComparisonArtifact{}, nil, refuse(ReasonComparisonArtifactMissing, "%s run path and expected sha256 are required", side)
	}
	if !validSHA256(in.ExpectedSHA256) {
		return nil, ComparisonArtifact{}, nil, refuse(ReasonComparisonArtifactDigest, "%s expected digest %q is not sha256:<64 lowercase hex>", side, in.ExpectedSHA256)
	}
	b, err := os.ReadFile(in.Path)
	if err != nil {
		return nil, ComparisonArtifact{}, nil, refuse(ReasonComparisonArtifactMissing, "%s run: %v", side, err)
	}
	actual := digestComparisonBytes(b)
	if actual != in.ExpectedSHA256 {
		return nil, ComparisonArtifact{}, nil, refuse(ReasonComparisonArtifactDigest, "%s run digest is %s, expected %s", side, actual, in.ExpectedSHA256)
	}
	if err := rejectDuplicateObjectKeys(b); err != nil {
		return nil, ComparisonArtifact{}, nil, refuse(ReasonComparisonLedgerInvalid, "%s run JSON is ambiguous: %v", side, err)
	}
	run, err := UnmarshalRun(b)
	if err != nil {
		return nil, ComparisonArtifact{}, nil, err
	}
	report, err := Summarize(run)
	if err != nil {
		return nil, ComparisonArtifact{}, nil, err
	}
	reportBytes, err := MarshalReport(report)
	if err != nil {
		return nil, ComparisonArtifact{}, nil, err
	}
	return run, ComparisonArtifact{ManifestIdentity: run.ManifestIdentity, RunSHA256: actual, ReportSHA256: digestComparisonBytes(reportBytes)}, report, nil
}

func canonicalizeProvenance(p *ComparisonProvenance) error {
	if err := canonicalizeExecution("a", &p.A); err != nil {
		return err
	}
	return canonicalizeExecution("b", &p.B)
}

func canonicalizeExecution(side string, p *ExecutionProvenance) error {
	if !p.Redacted || len(p.Command) == 0 || strings.TrimSpace(p.Worker) == "" {
		return refuse(ReasonComparisonProvenance, "%s provenance requires redacted=true, non-empty command, and redacted worker", side)
	}
	for _, arg := range p.Command {
		trimmed := strings.TrimSpace(arg)
		if trimmed == "" || containsSecretShape(trimmed) || isSensitiveCommandFlag(trimmed) {
			return refuse(ReasonComparisonProvenance, "%s command contains an empty or secret-shaped argument", side)
		}
	}
	if containsSecretShape(p.Worker) {
		return refuse(ReasonComparisonProvenance, "%s worker contains secret-shaped data", side)
	}
	var err error
	p.Environment, err = canonicalizeFields(side+" environment", p.Environment)
	if err != nil {
		return err
	}
	if len(p.Environment) == 0 {
		return refuse(ReasonComparisonProvenance, "%s environment must name at least one explicit redacted field", side)
	}
	p.Modules, err = canonicalizeFields(side+" modules", p.Modules)
	if err != nil {
		return err
	}
	if len(p.Modules) == 0 {
		return refuse(ReasonComparisonProvenance, "%s modules must name at least one explicit version", side)
	}
	return nil
}

func canonicalizeFields(label string, fields []ProvenanceField) ([]ProvenanceField, error) {
	out := append([]ProvenanceField(nil), fields...)
	sort.Slice(out, func(i, j int) bool { return out[i].Name < out[j].Name })
	for i := range out {
		out[i].Name = strings.TrimSpace(out[i].Name)
		out[i].Value = strings.TrimSpace(out[i].Value)
		if out[i].Name == "" || out[i].Value == "" || containsSecretShape(out[i].Value) {
			return nil, refuse(ReasonComparisonProvenance, "%s contains an empty or secret-shaped field", label)
		}
		if i > 0 && out[i-1].Name == out[i].Name {
			return nil, refuse(ReasonComparisonProvenance, "%s repeats key %q", label, out[i].Name)
		}
		lowerName := strings.ToLower(out[i].Name)
		if isSensitiveName(lowerName) && out[i].Value != "[redacted]" {
			return nil, refuse(ReasonComparisonProvenance, "%s key %q must carry [redacted]", label, out[i].Name)
		}
	}
	return out, nil
}

func containsSecretShape(s string) bool {
	lower := strings.ToLower(s)
	for _, marker := range []string{"bearer ", "api_key=", "apikey=", "password=", "secret=", "token="} {
		if strings.Contains(lower, marker) {
			return true
		}
	}
	return false
}

func isSensitiveName(s string) bool {
	for _, marker := range []string{"token", "secret", "password", "api_key", "apikey"} {
		if strings.Contains(s, marker) {
			return true
		}
	}
	return false
}

func isSensitiveCommandFlag(s string) bool {
	lower := strings.ToLower(s)
	for _, marker := range []string{"--api-key", "--apikey", "--token", "--password", "--secret"} {
		if lower == marker || strings.HasPrefix(lower, marker+"=") {
			return true
		}
	}
	return false
}

func compareProvenance(a, b ExecutionProvenance) []string {
	var drift []string
	if !equalStrings(a.Command, b.Command) {
		drift = append(drift, "command")
	}
	if a.Worker != b.Worker {
		drift = append(drift, "worker")
	}
	if !equalFields(a.Environment, b.Environment) {
		drift = append(drift, "environment")
	}
	if !equalFields(a.Modules, b.Modules) {
		drift = append(drift, "modules")
	}
	return drift
}

func classifyIdentityDrift(fields []ComparabilityField) []string {
	var classes []string
	for _, f := range fields {
		switch {
		case strings.HasPrefix(f.Field, "model."):
			classes = appendUnique(classes, DriftModel)
		case strings.HasPrefix(f.Field, "corpus."):
			classes = appendUnique(classes, DriftCorpus)
		case strings.HasPrefix(f.Field, "arms["):
			classes = appendUnique(classes, DriftCapability)
		default:
			classes = appendUnique(classes, DriftHarness)
		}
	}
	return classes
}

func measuredRegressions(a, b *Run) ([]MeasuredRegression, []MeasurementAbstention, []MeasurementCoverage, error) {
	type measuredRow struct {
		pass  bool
		score float64
	}
	rows := func(run *Run, armID string) (map[string]measuredRow, error) {
		out := map[string]measuredRow{}
		for _, row := range run.Trials {
			if row.ArmID != armID || row.Response.Failure != "" {
				continue
			}
			if !validUnitFloat(row.Judgment.Score) {
				return nil, refuse(ReasonComparisonLedgerInvalid, "arm %s task %s trial %d has non-finite or out-of-domain score %v", armID, row.TaskID, row.Trial, row.Judgment.Score)
			}
			key := fmt.Sprintf("%s\x00%d", row.TaskID, row.Trial)
			out[key] = measuredRow{pass: row.Judgment.Pass, score: row.Judgment.Score}
		}
		return out, nil
	}
	aggregate := func(rows map[string]measuredRow) (float64, float64) {
		if len(rows) == 0 {
			return 0, 0
		}
		var score float64
		passes := 0
		for _, row := range rows {
			score += row.score
			if row.pass {
				passes++
			}
		}
		return score / float64(len(rows)), float64(passes) / float64(len(rows))
	}
	arms := append([]Arm(nil), a.Manifest.Arms...)
	sort.Slice(arms, func(i, j int) bool { return arms[i].ID < arms[j].ID })
	var out []MeasuredRegression
	var abstained []MeasurementAbstention
	var measurements []MeasurementCoverage
	for _, arm := range arms {
		aRows, err := rows(a, arm.ID)
		if err != nil {
			return nil, nil, nil, err
		}
		bRows, err := rows(b, arm.ID)
		if err != nil {
			return nil, nil, nil, err
		}
		aKeys, bKeys := sortedMeasuredKeys(aRows), sortedMeasuredKeys(bRows)
		aMean, aPassRate := aggregate(aRows)
		bMean, bPassRate := aggregate(bRows)
		coverage := MeasurementCoverage{
			ArmID: arm.ID, AMeasured: len(aRows), BMeasured: len(bRows),
			AKeysSHA256: digestComparisonJSON(aKeys), BKeysSHA256: digestComparisonJSON(bKeys),
			Paired:     len(aRows) > 0 && sameMeasuredKeys(aRows, bRows),
			AMeanScore: aMean, BMeanScore: bMean, APassRate: aPassRate, BPassRate: bPassRate,
		}
		measurements = append(measurements, coverage)
		reason := ""
		if len(aRows) == 0 || len(bRows) == 0 {
			reason = "zero_graded_rows"
		} else if !sameMeasuredKeys(aRows, bRows) {
			reason = "measured_key_coverage_mismatch"
		}
		if reason != "" {
			abstained = append(abstained, MeasurementAbstention{ArmID: arm.ID, Reason: reason, AMeasured: len(aRows), BMeasured: len(bRows)})
			continue
		}
	}
	out = derivedRegressions(measurements)
	return out, abstained, measurements, nil
}

func derivedRegressions(measurements []MeasurementCoverage) []MeasuredRegression {
	var out []MeasuredRegression
	for _, coverage := range measurements {
		if !coverage.Paired {
			continue
		}
		if coverage.BMeanScore < coverage.AMeanScore {
			out = append(out, MeasuredRegression{ArmID: coverage.ArmID, Metric: "mean_score", A: coverage.AMeanScore, B: coverage.BMeanScore, SampleCount: coverage.AMeasured})
		}
		if coverage.BPassRate < coverage.APassRate {
			out = append(out, MeasuredRegression{ArmID: coverage.ArmID, Metric: "pass_rate", A: coverage.APassRate, B: coverage.BPassRate, SampleCount: coverage.AMeasured})
		}
	}
	return out
}

func equalRegressions(a, b []MeasuredRegression) bool {
	if len(a) != len(b) {
		return false
	}
	for i := range a {
		if a[i] != b[i] {
			return false
		}
	}
	return true
}

func validUnitFloat(v float64) bool {
	return !math.IsNaN(v) && !math.IsInf(v, 0) && v >= 0 && v <= 1
}

func sortedMeasuredKeys[T any](rows map[string]T) []string {
	keys := make([]string, 0, len(rows))
	for key := range rows {
		keys = append(keys, key)
	}
	sort.Strings(keys)
	return keys
}

func digestComparisonJSON(v any) string {
	b, _ := json.Marshal(v)
	return digestComparisonBytes(b)
}

func sameMeasuredKeys[T any](a, b map[string]T) bool {
	if len(a) != len(b) {
		return false
	}
	for key := range a {
		if _, ok := b[key]; !ok {
			return false
		}
	}
	return true
}

func DiffComparisonLedgers(a, b *ComparisonLedger) (*ComparisonLedgerDiff, error) {
	if err := validateComparisonLedger(a); err != nil {
		return nil, fmt.Errorf("ledger a: %w", err)
	}
	if err := validateComparisonLedger(b); err != nil {
		return nil, fmt.Errorf("ledger b: %w", err)
	}
	d := &ComparisonLedgerDiff{
		Schema: ComparisonLedgerDiffSchema, ALedgerSHA256: a.LedgerSHA256, BLedgerSHA256: b.LedgerSHA256,
		Same:           a.LedgerSHA256 == b.LedgerSHA256,
		SameReportPair: a.A.ReportSHA256 == b.A.ReportSHA256 && a.B.ReportSHA256 == b.B.ReportSHA256,
		AClasses:       append([]string(nil), a.Classes...), BClasses: append([]string(nil), b.Classes...),
	}
	add := func(field, av, bv string) {
		if av != bv {
			d.Changes = append(d.Changes, ComparisonLedgerChange{Field: field, A: av, B: bv})
		}
	}
	add("a.manifest_identity", a.A.ManifestIdentity, b.A.ManifestIdentity)
	add("a.run_sha256", a.A.RunSHA256, b.A.RunSHA256)
	add("a.report_sha256", a.A.ReportSHA256, b.A.ReportSHA256)
	add("b.manifest_identity", a.B.ManifestIdentity, b.B.ManifestIdentity)
	add("b.run_sha256", a.B.RunSHA256, b.B.RunSHA256)
	add("b.report_sha256", a.B.ReportSHA256, b.B.ReportSHA256)
	add("classes", strings.Join(a.Classes, ","), strings.Join(b.Classes, ","))
	aProvenance, _ := json.Marshal(a.Provenance)
	bProvenance, _ := json.Marshal(b.Provenance)
	add("provenance_sha256", digestComparisonBytes(aProvenance), digestComparisonBytes(bProvenance))
	add("observed_at", a.ObservedAt, b.ObservedAt)
	return d, nil
}

func MarshalComparisonLedgerDiff(d *ComparisonLedgerDiff) ([]byte, error) {
	if d == nil || d.Schema != ComparisonLedgerDiffSchema || !validSHA256(d.ALedgerSHA256) || !validSHA256(d.BLedgerSHA256) {
		return nil, refuse(ReasonComparisonLedgerInvalid, "comparison ledger diff is invalid")
	}
	b, err := json.MarshalIndent(d, "", "  ")
	if err != nil {
		return nil, err
	}
	return append(b, '\n'), nil
}

func MarshalComparisonLedger(l *ComparisonLedger) ([]byte, error) {
	if err := validateComparisonLedger(l); err != nil {
		return nil, err
	}
	b, err := json.MarshalIndent(l, "", "  ")
	if err != nil {
		return nil, err
	}
	return append(b, '\n'), nil
}

func UnmarshalComparisonLedger(b []byte) (*ComparisonLedger, error) {
	var l ComparisonLedger
	if err := strictJSON(b, &l); err != nil {
		return nil, refuse(ReasonComparisonLedgerInvalid, "decode: %v", err)
	}
	if err := validateComparisonLedger(&l); err != nil {
		return nil, err
	}
	return &l, nil
}

func UnmarshalComparisonProvenance(b []byte) (*ComparisonProvenance, error) {
	var p ComparisonProvenance
	if err := strictJSON(b, &p); err != nil {
		return nil, refuse(ReasonComparisonProvenance, "decode: %v", err)
	}
	if err := canonicalizeProvenance(&p); err != nil {
		return nil, err
	}
	return &p, nil
}

func validateComparisonLedger(l *ComparisonLedger) error {
	if l == nil || l.Schema != ComparisonLedgerSchema || !l.Publishable || !validSHA256(l.LedgerSHA256) {
		return refuse(ReasonComparisonLedgerInvalid, "ledger schema, hash, or publishable state is invalid")
	}
	if _, err := time.Parse(time.RFC3339Nano, l.ObservedAt); err != nil {
		return refuse(ReasonComparisonLedgerInvalid, "observed_at: %v", err)
	}
	if err := canonicalizeProvenance(&l.Provenance); err != nil {
		return err
	}
	for _, artifact := range []ComparisonArtifact{l.A, l.B} {
		if artifact.ManifestIdentity == "" || !validSHA256(artifact.RunSHA256) || !validSHA256(artifact.ReportSHA256) {
			return refuse(ReasonComparisonLedgerInvalid, "artifact identity or digest is invalid")
		}
	}
	known := map[string]bool{
		DriftModel: true, DriftCorpus: true, DriftHarness: true, DriftCapability: true,
		DriftMeasuredRegression: true, DriftMeasurementAbstained: true, DriftNoRegression: true,
	}
	if len(l.Classes) == 0 {
		return refuse(ReasonComparisonLedgerInvalid, "classes are required")
	}
	for i, class := range l.Classes {
		if !known[class] {
			return refuse(ReasonComparisonLedgerInvalid, "unknown class %q", class)
		}
		if i > 0 && l.Classes[i-1] >= class {
			return refuse(ReasonComparisonLedgerInvalid, "classes must be unique and sorted")
		}
	}
	actualProvenanceDrift := compareProvenance(l.Provenance.A, l.Provenance.B)
	if !equalStrings(l.ProvenanceDrift, actualProvenanceDrift) {
		return refuse(ReasonComparisonLedgerInvalid, "provenance_drift does not match the bound provenance")
	}
	seenIdentityFields := map[string]bool{}
	hasManifestFieldDrift := false
	for _, field := range l.IdentityDrift {
		if field.Field == "" || seenIdentityFields[field.Field] {
			return refuse(ReasonComparisonLedgerInvalid, "identity_drift has an empty or duplicate field")
		}
		seenIdentityFields[field.Field] = true
		if !strings.HasPrefix(field.Field, "run.") {
			hasManifestFieldDrift = true
		}
	}
	identitiesEqual := l.A.ManifestIdentity == l.B.ManifestIdentity
	if (identitiesEqual && hasManifestFieldDrift) || (!identitiesEqual && !hasManifestFieldDrift) {
		return refuse(ReasonComparisonLedgerInvalid, "identity_drift contradicts the bound manifest identities")
	}

	for i, coverage := range l.Measurements {
		if coverage.ArmID == "" || coverage.AMeasured < 0 || coverage.BMeasured < 0 || !validSHA256(coverage.AKeysSHA256) || !validSHA256(coverage.BKeysSHA256) {
			return refuse(ReasonComparisonLedgerInvalid, "measurement coverage is invalid")
		}
		if !validUnitFloat(coverage.AMeanScore) || !validUnitFloat(coverage.BMeanScore) || !validUnitFloat(coverage.APassRate) || !validUnitFloat(coverage.BPassRate) {
			return refuse(ReasonComparisonLedgerInvalid, "measurement aggregates for %s are non-finite or outside [0,1]", coverage.ArmID)
		}
		if (coverage.AMeasured == 0 && (coverage.AMeanScore != 0 || coverage.APassRate != 0)) || (coverage.BMeasured == 0 && (coverage.BMeanScore != 0 || coverage.BPassRate != 0)) {
			return refuse(ReasonComparisonLedgerInvalid, "zero coverage for %s carries non-zero aggregates", coverage.ArmID)
		}
		if i > 0 && l.Measurements[i-1].ArmID >= coverage.ArmID {
			return refuse(ReasonComparisonLedgerInvalid, "measurement coverage must have unique sorted arms")
		}
		wantPaired := coverage.AMeasured > 0 && coverage.AMeasured == coverage.BMeasured && coverage.AKeysSHA256 == coverage.BKeysSHA256
		if coverage.Paired != wantPaired {
			return refuse(ReasonComparisonLedgerInvalid, "measurement coverage for %s has contradictory paired state", coverage.ArmID)
		}
	}

	expectedClasses := classifyIdentityDrift(l.IdentityDrift)
	if len(actualProvenanceDrift) > 0 {
		expectedClasses = appendUnique(expectedClasses, DriftHarness)
	}
	if len(l.IdentityDrift) > 0 || len(actualProvenanceDrift) > 0 {
		if len(l.Measurements) > 0 || len(l.Regressions) > 0 || len(l.Abstentions) > 0 {
			return refuse(ReasonComparisonLedgerInvalid, "drifted identities/provenance cannot carry measured-regression claims")
		}
	} else {
		if len(l.Measurements) == 0 {
			return refuse(ReasonComparisonLedgerInvalid, "comparable ledgers require measured-row coverage")
		}
		unpaired := map[string]MeasurementCoverage{}
		for _, coverage := range l.Measurements {
			if !coverage.Paired {
				unpaired[coverage.ArmID] = coverage
			}
		}
		seenAbstentions := map[string]bool{}
		for _, abstention := range l.Abstentions {
			coverage, ok := unpaired[abstention.ArmID]
			if !ok || seenAbstentions[abstention.ArmID] || abstention.AMeasured != coverage.AMeasured || abstention.BMeasured != coverage.BMeasured {
				return refuse(ReasonComparisonLedgerInvalid, "abstention is not bound to unpaired coverage")
			}
			wantReason := "measured_key_coverage_mismatch"
			if coverage.AMeasured == 0 || coverage.BMeasured == 0 {
				wantReason = "zero_graded_rows"
			}
			if abstention.Reason != wantReason {
				return refuse(ReasonComparisonLedgerInvalid, "abstention reason %q is not derived from coverage", abstention.Reason)
			}
			seenAbstentions[abstention.ArmID] = true
		}
		if len(seenAbstentions) != len(unpaired) {
			return refuse(ReasonComparisonLedgerInvalid, "unpaired coverage is missing an abstention")
		}
		expectedRegressions := derivedRegressions(l.Measurements)
		switch {
		case len(unpaired) > 0:
			if len(l.Regressions) > 0 {
				return refuse(ReasonComparisonLedgerInvalid, "abstention forbids regression claims")
			}
			expectedClasses = append(expectedClasses, DriftMeasurementAbstained)
		case !equalRegressions(l.Regressions, expectedRegressions):
			return refuse(ReasonComparisonLedgerInvalid, "regression rows are missing, reordered, reversed, or mismatched against paired aggregates")
		case len(expectedRegressions) > 0:
			expectedClasses = append(expectedClasses, DriftMeasuredRegression)
		default:
			expectedClasses = append(expectedClasses, DriftNoRegression)
		}
	}
	sort.Strings(expectedClasses)
	if !equalStrings(l.Classes, expectedClasses) {
		return refuse(ReasonComparisonLedgerInvalid, "classes %v are not derived from bound evidence %v", l.Classes, expectedClasses)
	}
	want, err := comparisonLedgerDigest(l)
	if err != nil {
		return err
	}
	if l.LedgerSHA256 != want {
		return refuse(ReasonComparisonLedgerInvalid, "ledger digest is %s, recomputed %s", l.LedgerSHA256, want)
	}
	return nil
}

func comparisonLedgerDigest(l *ComparisonLedger) (string, error) {
	copy := *l
	copy.LedgerSHA256 = ""
	b, err := json.Marshal(copy)
	if err != nil {
		return "", err
	}
	return digestComparisonBytes(b), nil
}

func MarkdownComparisonLedger(l *ComparisonLedger) string {
	var b strings.Builder
	b.WriteString("| class | a manifest | b manifest | publishable |\n|---|---|---|---|\n")
	fmt.Fprintf(&b, "| %s | `%s` | `%s` | %t |\n", strings.Join(l.Classes, ", "), l.A.ManifestIdentity, l.B.ManifestIdentity, l.Publishable)
	fmt.Fprintf(&b, "\nLedger: `%s`\n", l.LedgerSHA256)
	return b.String()
}

func MarkdownComparisonLedgerDiff(d *ComparisonLedgerDiff) string {
	var b strings.Builder
	b.WriteString("| prior ledger | current ledger | same report pair | prior classes | current classes |\n|---|---|---|---|---|\n")
	fmt.Fprintf(&b, "| `%s` | `%s` | %t | %s | %s |\n", d.ALedgerSHA256, d.BLedgerSHA256, d.SameReportPair, strings.Join(d.AClasses, ", "), strings.Join(d.BClasses, ", "))
	return b.String()
}

func strictJSON(b []byte, dst any) error {
	if err := rejectDuplicateObjectKeys(b); err != nil {
		return err
	}
	dec := json.NewDecoder(bytes.NewReader(b))
	dec.DisallowUnknownFields()
	if err := dec.Decode(dst); err != nil {
		return err
	}
	if err := dec.Decode(new(any)); err != io.EOF {
		return fmt.Errorf("trailing JSON value")
	}
	return nil
}

func rejectDuplicateObjectKeys(b []byte) error {
	dec := json.NewDecoder(bytes.NewReader(b))
	dec.UseNumber()
	if err := readUniqueJSONValue(dec); err != nil {
		return err
	}
	var extra json.RawMessage
	if err := dec.Decode(&extra); err != io.EOF {
		if err != nil {
			return err
		}
		return fmt.Errorf("trailing JSON value")
	}
	return nil
}

func readUniqueJSONValue(dec *json.Decoder) error {
	tok, err := dec.Token()
	if err != nil {
		return err
	}
	delim, composite := tok.(json.Delim)
	if !composite {
		return nil
	}
	switch delim {
	case '{':
		seen := map[string]bool{}
		for dec.More() {
			keyToken, err := dec.Token()
			if err != nil {
				return err
			}
			key, ok := keyToken.(string)
			if !ok {
				return fmt.Errorf("object key is %T", keyToken)
			}
			if seen[key] {
				return fmt.Errorf("duplicate object key %q", key)
			}
			seen[key] = true
			if err := readUniqueJSONValue(dec); err != nil {
				return err
			}
		}
		end, err := dec.Token()
		if err != nil || end != json.Delim('}') {
			return fmt.Errorf("object close: %v %v", end, err)
		}
		return nil
	case '[':
		for dec.More() {
			if err := readUniqueJSONValue(dec); err != nil {
				return err
			}
		}
		end, err := dec.Token()
		if err != nil || end != json.Delim(']') {
			return fmt.Errorf("array close: %v %v", end, err)
		}
		return nil
	default:
		return fmt.Errorf("unexpected JSON delimiter %q", delim)
	}
}

func digestComparisonBytes(b []byte) string {
	sum := sha256.Sum256(b)
	return "sha256:" + hex.EncodeToString(sum[:])
}

func appendUnique(in []string, value string) []string {
	for _, existing := range in {
		if existing == value {
			return in
		}
	}
	return append(in, value)
}

func equalStrings(a, b []string) bool {
	if len(a) != len(b) {
		return false
	}
	for i := range a {
		if a[i] != b[i] {
			return false
		}
	}
	return true
}

func equalFields(a, b []ProvenanceField) bool {
	if len(a) != len(b) {
		return false
	}
	for i := range a {
		if a[i] != b[i] {
			return false
		}
	}
	return true
}
