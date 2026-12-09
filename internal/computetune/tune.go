// Package computetune turns replayable workload profiles into compatibility-bound
// kernel selections. Tuning is deliberately offline; runtime code only performs
// immutable manifest lookup and falls back when no exact compatible entry exists.
package computetune

// The paired sign test in this file is adapted from magnitudedev/magnitude,
// inference/seismic/measure/src/statistics.rs at commit
// is re-expressed in Go and bound to Tune's challenger-versus-fallback admission.

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"slices"
	"sort"
	"strings"
	"time"

	"github.com/anthony-chaudhary/fak/internal/computebuild"
)

// Schema is the version tag embedded in tuning manifests and reports.
const Schema = "fak.compute-tuning/1"

// Operation is the bounded operation family supported by this first tuning spine.
type Operation string

// OpMatMul is the sole operation family this first tuning spine supports.
const OpMatMul Operation = "matmul"

// Compatibility binds a selection to the execution environment that produced it.
type Compatibility struct {
	Backend          string `json:"backend"`
	Device           string `json:"device"`
	SoftwareRevision string `json:"software_revision"`
	KernelRevision   string `json:"kernel_revision"`
}

// Profile is one replayable workload shape. M, N, and K use conventional GEMM dimensions.
type Profile struct {
	Operation Operation     `json:"operation"`
	M         int           `json:"m"`
	N         int           `json:"n"`
	K         int           `json:"k"`
	DType     string        `json:"dtype"`
	Compat    Compatibility `json:"compatibility"`
	Frequency uint64        `json:"frequency"`
	Weight    float64       `json:"weight"`
}

func (p Profile) validate() error {
	if p.Operation != OpMatMul || p.M <= 0 || p.N <= 0 || p.K <= 0 || p.DType == "" {
		return errors.New("computetune: invalid matmul profile")
	}
	if p.Compat.Backend == "" || p.Compat.Device == "" || p.Compat.SoftwareRevision == "" || p.Compat.KernelRevision == "" {
		return errors.New("computetune: incomplete compatibility tuple")
	}
	if math.IsNaN(p.Weight) || math.IsInf(p.Weight, 0) || p.Weight < 0 {
		return errors.New("computetune: invalid profile weight")
	}
	return nil
}

func (p Profile) key() string {
	return fmt.Sprintf("%s/%d/%d/%d/%s/%s/%s/%s/%s", p.Operation, p.M, p.N, p.K, p.DType, p.Compat.Backend, p.Compat.Device, p.Compat.SoftwareRevision, p.Compat.KernelRevision)
}

// Candidate is an offline-enumerated implementation of MatMul for one profile.
type Candidate interface {
	ID() string
	Run(context.Context, Profile) ([]float32, error)
}

// KernelResourceStats exposes static ptxas compile-time resource usage
// (registers per thread, local-memory register spills, and static shared
// memory) surfaced before any timed run. Pattern adapted in clean-room Go from
// alibaba/atrex-kernel-agent (extract_nvidia_asm.py:93-107 at dc388550ab6b,
// Apache-2.0).
//
// SpillStoresBytes and SpillLoadsBytes represent register spills to LOCAL memory
// (never shared-memory spill bytes). StaticSmemBytes represents static shared
// memory allocation only; dynamic shared memory is unknown at compile time.
type KernelResourceStats struct {
	KernelName       string `json:"kernel_name"`
	Arch             string `json:"arch,omitempty"`
	Registers        int    `json:"registers_per_thread"`
	SpillStoresBytes int    `json:"local_spill_stores_bytes"` // Register spill stores to local memory.
	SpillLoadsBytes  int    `json:"local_spill_loads_bytes"`  // Register spill loads from local memory.
	StaticSmemBytes  int    `json:"static_smem_bytes"`        // Static shared memory only; excludes dynamic smem.
	StackFrameBytes  int    `json:"stack_frame_bytes,omitempty"`
	ConstantMemBytes int    `json:"constant_mem_bytes,omitempty"`
}

// CompileResourceStats aliases KernelResourceStats.
type CompileResourceStats = KernelResourceStats

// CompileStatsCandidate is an optional interface a Candidate may implement to
// surface static compile-time ptxas resource pressure before any timed run.
type CompileStatsCandidate interface {
	Candidate
	CompileStats(ctx context.Context, p Profile) ([]KernelResourceStats, error)
}

// CUDABuildReceiptCandidate is an optional interface a Candidate may implement
// when it already carries a computebuild native CUDA build receipt.
type CUDABuildReceiptCandidate interface {
	Candidate
	CUDABuildReceipt(ctx context.Context, p Profile) (*computebuild.CUDANativeBuildReceipt, error)
}

// KernelResourceStatsFromPTXAS converts parsed computebuild ptxas resource
// records into computetune KernelResourceStats.
func KernelResourceStatsFromPTXAS(stats []computebuild.PTXASResourceStats) []KernelResourceStats {
	if len(stats) == 0 {
		return nil
	}
	out := make([]KernelResourceStats, len(stats))
	for i, s := range stats {
		out[i] = KernelResourceStats{
			KernelName:       s.KernelName,
			Arch:             s.Arch,
			Registers:        s.RegistersPerThread,
			SpillStoresBytes: s.SpillStoresBytes,
			SpillLoadsBytes:  s.SpillLoadsBytes,
			StaticSmemBytes:  s.StaticSmemBytes,
			StackFrameBytes:  s.StackFrameBytes,
			ConstantMemBytes: s.ConstantMemBytes,
		}
	}
	return out
}

// KernelResourceStatsFromReceipt extracts static compile stats from a
// computebuild native CUDA build receipt, preferring aggregated stats and
// falling back to per-object stats when finish has not aggregated them yet.
func KernelResourceStatsFromReceipt(receipt computebuild.CUDANativeBuildReceipt) []KernelResourceStats {
	if len(receipt.CompileStats) > 0 {
		return KernelResourceStatsFromPTXAS(receipt.CompileStats)
	}
	var collected []computebuild.PTXASResourceStats
	for _, obj := range receipt.Objects {
		if len(obj.CompileStats) > 0 {
			collected = append(collected, obj.CompileStats...)
		}
	}
	return KernelResourceStatsFromPTXAS(collected)
}

func candidateCompileStats(ctx context.Context, candidate Candidate, profile Profile) ([]KernelResourceStats, error) {
	if cs, ok := candidate.(CompileStatsCandidate); ok {
		stats, err := cs.CompileStats(ctx, profile)
		if err != nil {
			return nil, err
		}
		return slices.Clone(stats), nil
	}
	if rc, ok := candidate.(CUDABuildReceiptCandidate); ok {
		receipt, err := rc.CUDABuildReceipt(ctx, profile)
		if err != nil {
			return nil, err
		}
		if receipt == nil {
			return nil, nil
		}
		return KernelResourceStatsFromReceipt(*receipt), nil
	}
	return nil, nil
}

// Correct checks a candidate result against the reference result.
type Correct func(got, reference []float32) error

// DefaultRoundingAlpha is the rounding-step error-ratio threshold (alpha = 8)
// adapted from magnitudedev/magnitude (comparison.rs:6, precision.rs:31).
const DefaultRoundingAlpha = 8.0

// DefaultMaxReferenceErrorRatio caps candidate error relative to the reference's
// own self-error against an exact oracle when an exact oracle is available (H2).
const DefaultMaxReferenceErrorRatio = 2.5

// ExactOracleCandidate is an optional interface a reference Candidate may
// implement to expose an exact oracle output so candidate error is capped
// at <= 2.5x the reference's own self-error.
type ExactOracleCandidate interface {
	Candidate
	RunExact(ctx context.Context, p Profile) ([]float32, error)
}

// TrialSpec carries fresh per-trial perturbation and pointer-poisoning metadata
// attached to ctx during TuneAudited and PostTimingCheck so H4 caches fail.
type TrialSpec struct {
	TrialIndex  int
	Seed        uint64
	Scale       float64
	PointerSalt uint64
}

type trialContextKey struct{}

// WithTrial attaches a TrialSpec to ctx.
func WithTrial(ctx context.Context, spec TrialSpec) context.Context {
	return context.WithValue(ctx, trialContextKey{}, spec)
}

// TrialFromContext returns the active TrialSpec when running an audited or
// post-timing trial.
func TrialFromContext(ctx context.Context) (TrialSpec, bool) {
	if ctx == nil {
		return TrialSpec{}, false
	}
	spec, ok := ctx.Value(trialContextKey{}).(TrialSpec)
	return spec, ok
}

func trialSpecFor(p Profile, trialIndex int) TrialSpec {
	h := sha256.Sum256([]byte(fmt.Sprintf("%s#%d", p.key(), trialIndex)))
	var seed uint64
	for i := 0; i < 8; i++ {
		seed = (seed << 8) | uint64(h[i])
	}
	if seed == 0 {
		seed = 1
	}
	// Choose a non-unit, sign-varying scale per trial so static/abs caches cannot pass.
	scales := []float64{0.75, -1.25, 1.375, -0.625, 0.875, -1.125, 1.5, -0.5}
	scale := scales[trialIndex%len(scales)]
	return TrialSpec{
		TrialIndex:  trialIndex,
		Seed:        seed,
		Scale:       scale,
		PointerSalt: seed ^ uint64(trialIndex+1)*0x9e3779b97f4a7c15,
	}
}

func trialJitter(seed uint64, index int) float32 {
	x := seed ^ uint64(index+1)*0xbf58476d1ce4e5b9
	x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9
	x = (x ^ (x >> 27)) * 0x94d049bb133111eb
	x ^= x >> 31
	// Deterministic value in [-0.25, 0.25]
	unit := float64(x&0xffff) / 65535.0
	return float32((unit - 0.5) * 0.5)
}

// RoundingCellWidth returns the rounding-cell width w_T(d) for the activation
// dtype at value d, and reports whether dtype requires bit-exact equality.
func RoundingCellWidth(dtype string, d float64) (width float64, bitExact bool) {
	switch dtype {
	case "bool", "packed", "i8", "i16", "i32", "i64", "int8", "int16", "int32", "int64",
		"u8", "u16", "u32", "u64", "uint8", "uint16", "uint32", "uint64":
		return 0, true
	case "f64", "fp64", "float64":
		return floatMantissaStep(d, 52, -1022), false
	case "f32", "fp32", "float32", "":
		return floatMantissaStep(d, 23, -126), false
	case "f16", "fp16", "float16":
		return floatMantissaStep(d, 10, -14), false
	case "bf16", "bfloat16":
		return floatMantissaStep(d, 7, -126), false
	case "f8_e4m3", "fp8_e4m3", "e4m3":
		return floatMantissaStep(d, 3, -6), false
	case "f8_e5m2", "fp8_e5m2", "e5m2":
		return floatMantissaStep(d, 2, -14), false
	default:
		return 0, true
	}
}

func floatMantissaStep(v float64, mantissaBits, minNormalExp int) float64 {
	av := math.Abs(v)
	minNormal := math.Ldexp(1, minNormalExp)
	if av < minNormal {
		return math.Ldexp(1, minNormalExp-mantissaBits)
	}
	_, exp := math.Frexp(av) // av in [0.5, 1) * 2^exp, so unbiased exp is exp-1
	return math.Ldexp(1, (exp-1)-mantissaBits)
}

// RoundingStepErrorRatio computes sqrt(sum((c-d)^2) / sum(w_T(d)^2/12)) for
// floating activation dtypes, or returns an error for length/bit-exact/non-finite mismatches.
func RoundingStepErrorRatio(dtype string, got, reference []float32) (float64, error) {
	if len(got) != len(reference) {
		return 0, fmt.Errorf("length mismatch: got %d, want %d", len(got), len(reference))
	}
	var errPower, stepPower float64
	for i := range reference {
		c := float64(got[i])
		d := float64(reference[i])
		if math.IsNaN(c) || math.IsInf(c, 0) || math.IsNaN(d) || math.IsInf(d, 0) {
			if math.Float32bits(got[i]) != math.Float32bits(reference[i]) {
				return 0, fmt.Errorf("non-finite bit mismatch at %d: got %g, want %g", i, c, d)
			}
			continue
		}
		w, exact := RoundingCellWidth(dtype, d)
		if exact {
			if math.Float32bits(got[i]) != math.Float32bits(reference[i]) {
				return 0, fmt.Errorf("bit-exact mismatch at %d (%s): got %g, want %g", i, dtype, c, d)
			}
			continue
		}
		diff := c - d
		errPower += diff * diff
		stepPower += (w * w) / 12.0
	}
	if stepPower == 0 {
		if errPower != 0 {
			return 0, fmt.Errorf("exact error power %g > 0", errPower)
		}
		return 0, nil
	}
	return math.Sqrt(errPower / stepPower), nil
}

// RoundingStepCorrect returns a Correct check enforcing
// sqrt(sum((c-d)^2) / sum(w_T(d)^2/12)) <= alpha for floating activation
// dtypes, and bit-exact equality for integer, bool, packed, and non-finite values.
func RoundingStepCorrect(dtype string, alpha float64) Correct {
	if alpha <= 0 {
		alpha = DefaultRoundingAlpha
	}
	return func(got, reference []float32) error {
		ratio, err := RoundingStepErrorRatio(dtype, got, reference)
		if err != nil {
			return err
		}
		if ratio > alpha {
			return fmt.Errorf("rounding-step error ratio %.4g > alpha %.4g", ratio, alpha)
		}
		return nil
	}
}

// ReferenceRelativeCorrect enforces RoundingStepCorrect bounded by
// min(alpha, DefaultMaxReferenceErrorRatio * refSelfErrorRatio) when
// refSelfErrorRatio > 0.
func ReferenceRelativeCorrect(dtype string, alpha, refSelfErrorRatio float64) Correct {
	if alpha <= 0 {
		alpha = DefaultRoundingAlpha
	}
	if refSelfErrorRatio > 0 {
		capped := DefaultMaxReferenceErrorRatio * refSelfErrorRatio
		if capped < alpha {
			alpha = capped
		}
	}
	return RoundingStepCorrect(dtype, alpha)
}

// Measure times one candidate invocation in the declared timer domain. Hardware
// implementations may use device events rather than host wall time.
type Measure func(context.Context, Candidate, Profile) (time.Duration, error)

// AuditedMeasure is a Measure that also returns the output of the timed run, so
// Tune can check every timed sample against the reference.
type AuditedMeasure func(context.Context, Candidate, Profile) (time.Duration, []float32, error)

// Policy makes the amortization and timing contract explicit.
type Policy struct {
	Warmup            int           `json:"warmup"`
	Repeats           int           `json:"repeats"`
	Statistic         string        `json:"statistic"`
	TimerDomain       string        `json:"timer_domain"`
	FallbackCandidate string        `json:"fallback_candidate"`
	SelectionOverhead time.Duration `json:"selection_overhead"`
	// SignTestAlpha, when positive, makes a challenger earn its place over the
	// fallback through a paired sign test instead of a lower median alone. It is
	// the error rate of the whole selection for one profile: it is split evenly
	// over the challengers compared. Zero keeps median-only selection.
	SignTestAlpha float64 `json:"sign_test_alpha,omitempty"`
	// InputScales lists activation multipliers (e.g. 1, 0.01, -1) every candidate
	// must match the reference at before timing. Empty keeps today's behavior.
	InputScales []float64 `json:"input_scales,omitempty"`
	// RaggedVariants also checks M-1, N-1, K-1 and a clamp(1,3) shape before timing.
	RaggedVariants bool `json:"ragged_variants,omitempty"`
	// MinRelativeGain is the minimum relative gain (fraction) a challenger must
	// show over the fallback before it may be promoted. Zero keeps median-only selection.
	MinRelativeGain float64 `json:"min_relative_gain,omitempty"`
	// PeakFLOPsPerSec is the hardware peak FLOPs/sec used to bound plausibility.
	PeakFLOPsPerSec float64 `json:"peak_flops_per_sec,omitempty"`
	// MaxPlausibleRatio is the largest plausible observed/peak FLOPs/sec ratio.
	MaxPlausibleRatio float64 `json:"max_plausible_ratio,omitempty"`
	// Schedule selects how a challenger is timed against the fallback:
	// "sequential" (default) or "abba" (interleaved pairs).
	Schedule string `json:"schedule,omitempty"`
	// MinImprovementPct is the minimum geomean reduction (fraction) required
	// under the ABBA schedule; ties do not promote.
	MinImprovementPct float64 `json:"min_improvement_pct,omitempty"`
}

// SignTestResult is the receipt of one paired comparison against the fallback.
// Ratios holds each round's challenger cost over the fallback cost measured in
// that same round; a round is ahead when its ratio is below one. Alpha is the
// share of the policy's error rate this one comparison was run at.
type SignTestResult struct {
	Alpha  float64   `json:"alpha"`
	Rounds int       `json:"rounds"`
	Ahead  int       `json:"ahead"`
	Ratios []float64 `json:"ratios,omitempty"`
	Wealth float64   `json:"wealth"`
	Leads  bool      `json:"leads"`
}

// CandidateResult preserves failures instead of silently removing them.
type CandidateResult struct {
	CandidateID   string `json:"candidate_id"`
	Correct       bool   `json:"correct"`
	Promotable    bool   `json:"promotable"`
	RefusalReason string `json:"refusal_reason,omitempty"`
	// VariantsUnchecked marks a candidate that could not run the requested scaled variants.
	VariantsUnchecked bool `json:"variants_unchecked,omitempty"`
	// TimingAudit is "audited" when every timed output was checked, else "unaudited".
	TimingAudit string `json:"timing_audit,omitempty"`
	// PostTimingCheck is "passed" or "failed" for the re-run after timing.
	PostTimingCheck string                `json:"post_timing_check,omitempty"`
	CompileStats    []KernelResourceStats `json:"compile_stats,omitempty"`
	Samples         []time.Duration       `json:"samples,omitempty"`
	Statistic       time.Duration         `json:"statistic,omitempty"`
	SignTest        *SignTestResult       `json:"sign_test,omitempty"`
	// FallbackSamples holds the fallback durations measured alongside this
	// candidate under the ABBA schedule.
	FallbackSamples []time.Duration `json:"fallback_samples,omitempty"`
	// Verdict is the acceptance receipt for this candidate, when the verdict
	// gate was run.
	Verdict *VerdictResult `json:"verdict,omitempty"`
}

type compileStatsContextKey struct{}

// CompileStatsFromContext returns any static compile stats attached to ctx
// for a candidate prior to timed execution.
func CompileStatsFromContext(ctx context.Context) ([]KernelResourceStats, bool) {
	if ctx == nil {
		return nil, false
	}
	stats, ok := ctx.Value(compileStatsContextKey{}).([]KernelResourceStats)
	if !ok || len(stats) == 0 {
		return nil, false
	}
	return slices.Clone(stats), true
}

// ProfileResult is the inspectable tuning receipt for one profile.
type ProfileResult struct {
	Profile        Profile           `json:"profile"`
	Candidates     []CandidateResult `json:"candidates"`
	SelectedID     string            `json:"selected_id"`
	Promotable     bool              `json:"promotable"`
	BreakEvenReuse uint64            `json:"break_even_reuse_count"`
}

// Report captures policy, all candidate outcomes, and manifest provenance.
type Report struct {
	Schema         string          `json:"schema"`
	Policy         Policy          `json:"policy"`
	Promotable     bool            `json:"promotable"`
	Profiles       []ProfileResult `json:"profiles"`
	ManifestDigest string          `json:"manifest_digest"`
}

// CandidateEvidence stores the timing and paired sign-test evidence for one
// candidate so a manifest entry can be reselected when alpha changes without
// re-measuring.
type CandidateEvidence struct {
	CandidateID string          `json:"candidate_id"`
	Correct     bool            `json:"correct"`
	Statistic   time.Duration   `json:"statistic,omitempty"`
	SignTest    *SignTestResult `json:"sign_test,omitempty"`
}

// EntryEvidence records the tuning evidence beside a manifest entry's choice.
type EntryEvidence struct {
	FallbackCandidate string              `json:"fallback_candidate"`
	SelectionOverhead time.Duration       `json:"selection_overhead,omitempty"`
	Candidates        []CandidateEvidence `json:"candidates"`
}

func cloneEntryEvidence(ev *EntryEvidence) *EntryEvidence {
	if ev == nil {
		return nil
	}
	cp := &EntryEvidence{
		FallbackCandidate: ev.FallbackCandidate,
		SelectionOverhead: ev.SelectionOverhead,
		Candidates:        make([]CandidateEvidence, len(ev.Candidates)),
	}
	for i, c := range ev.Candidates {
		cp.Candidates[i] = c
		if c.SignTest != nil {
			st := *c.SignTest
			st.Ratios = slices.Clone(c.SignTest.Ratios)
			cp.Candidates[i].SignTest = &st
		}
	}
	return cp
}

// Entry is a compatibility-bound immutable selection record.
type Entry struct {
	Profile        Profile        `json:"profile"`
	CandidateID    string         `json:"candidate_id"`
	BreakEvenReuse uint64         `json:"break_even_reuse_count"`
	Evidence       *EntryEvidence `json:"evidence,omitempty"`
}

// Manifest has no mutator; NewManifest and Entries defensively copy its entries.
type Manifest struct{ entries []Entry }

// NewManifest validates entries and returns an immutable Manifest sorted by
// profile key. It rejects empty candidate IDs, duplicate profiles, and invalid
// profiles so Lookup can binary-search the sorted slice.
func NewManifest(entries []Entry) (Manifest, error) {
	seen := make(map[string]bool, len(entries))
	copyEntries := slices.Clone(entries)
	for i, e := range copyEntries {
		if err := e.Profile.validate(); err != nil {
			return Manifest{}, err
		}
		if e.CandidateID == "" || seen[e.Profile.key()] {
			return Manifest{}, errors.New("computetune: empty candidate or duplicate profile")
		}
		copyEntries[i].Evidence = cloneEntryEvidence(e.Evidence)
		seen[e.Profile.key()] = true
	}
	sort.Slice(copyEntries, func(i, j int) bool { return copyEntries[i].Profile.key() < copyEntries[j].Profile.key() })
	return Manifest{entries: copyEntries}, nil
}

// Entries returns a defensive copy of the manifest entries.
func (m Manifest) Entries() []Entry {
	out := slices.Clone(m.entries)
	for i := range out {
		out[i].Evidence = cloneEntryEvidence(out[i].Evidence)
	}
	return out
}

// Reselect re-evaluates each entry's stored evidence at a new sign-test alpha
// without re-measuring candidates. When alpha == 0, the fastest correct
// candidate wins by median; when alpha > 0, challengers must satisfy the
// anytime-valid Ville threshold at alpha / len(challengers). Entries without
// stored evidence are preserved unchanged.
func (m Manifest) Reselect(alpha float64) (Manifest, error) {
	if math.IsNaN(alpha) || math.IsInf(alpha, 0) || alpha < 0 || alpha >= 1 {
		return Manifest{}, errors.New("computetune: invalid sign-test alpha")
	}
	entries := m.Entries()
	for i := range entries {
		e := &entries[i]
		if e.Evidence == nil {
			continue
		}
		var fallback *CandidateEvidence
		for j := range e.Evidence.Candidates {
			if e.Evidence.Candidates[j].CandidateID == e.Evidence.FallbackCandidate {
				fallback = &e.Evidence.Candidates[j]
				break
			}
		}
		if fallback == nil || !fallback.Correct {
			continue
		}
		winner := fallback
		if alpha == 0 {
			for j := range e.Evidence.Candidates {
				c := &e.Evidence.Candidates[j]
				if c.Correct && c.Statistic > 0 && (winner.Statistic <= 0 || c.Statistic < winner.Statistic || (c.Statistic == winner.Statistic && c.CandidateID < winner.CandidateID)) {
					winner = c
				}
			}
		} else {
			var challengers []*CandidateEvidence
			for j := range e.Evidence.Candidates {
				c := &e.Evidence.Candidates[j]
				if c != fallback && c.Correct && c.Statistic > 0 && c.Statistic < fallback.Statistic {
					challengers = append(challengers, c)
				}
			}
			sort.Slice(challengers, func(a, b int) bool {
				if challengers[a].Statistic != challengers[b].Statistic {
					return challengers[a].Statistic < challengers[b].Statistic
				}
				return challengers[a].CandidateID < challengers[b].CandidateID
			})
			if len(challengers) > 0 {
				share := alpha / float64(len(challengers))
				for _, c := range challengers {
					if c.SignTest == nil || c.SignTest.Rounds <= 0 {
						continue
					}
					wealth := c.SignTest.Wealth
					if wealth <= 0 {
						wealth = signTestWealth(c.SignTest.Rounds, c.SignTest.Ahead)
					}
					if wealth*share >= 1 {
						winner = c
						break
					}
				}
			}
		}
		e.CandidateID = winner.CandidateID
		if winner.Statistic > 0 && fallback.Statistic > winner.Statistic {
			e.BreakEvenReuse = uint64(math.Ceil(float64(e.Evidence.SelectionOverhead) / float64(fallback.Statistic-winner.Statistic)))
		} else {
			e.BreakEvenReuse = 0
		}
	}
	return NewManifest(entries)
}

// Lookup returns the candidate ID bound to exactly this profile. It fails
// closed: invalid or unknown profiles yield ok=false so callers fall back.
func (m Manifest) Lookup(p Profile) (string, bool) {
	if p.validate() != nil {
		return "", false
	}
	i, ok := slices.BinarySearchFunc(m.entries, p.key(), func(e Entry, key string) int {
		if e.Profile.key() < key {
			return -1
		}
		if e.Profile.key() > key {
			return 1
		}
		return 0
	})
	if !ok {
		return "", false
	}
	return m.entries[i].CandidateID, true
}

// MarshalJSON encodes the manifest with its schema tag, giving Digest a
// stable canonical form independent of entry order.
func (m Manifest) MarshalJSON() ([]byte, error) {
	return json.Marshal(struct {
		Schema  string  `json:"schema"`
		Entries []Entry `json:"entries"`
	}{Schema: Schema, Entries: m.Entries()})
}

// Digest returns the sha256 hex of the canonical JSON encoding, prefixed
// with "sha256:", for binding reports to their manifest contents.
func (m Manifest) Digest() (string, error) {
	b, err := m.MarshalJSON()
	if err != nil {
		return "", err
	}
	sum := sha256.Sum256(b)
	return "sha256:" + hex.EncodeToString(sum[:]), nil
}

// Candidate validation precedes benchmark timing, and lookup fails closed.
// Tune deterministically enumerates candidates, validates output before any
// timing, then selects the lowest median. Failed candidates remain in the report.
// With Policy.SignTestAlpha set, a lower median only nominates a challenger: it
// replaces the fallback when it also leads a paired sign test against it.
func Tune(ctx context.Context, profiles []Profile, candidates []Candidate, reference Candidate, correct Correct, measure Measure, policy Policy) (Manifest, Report, error) {
	return tune(ctx, profiles, candidates, reference, correct, measure, nil, policy)
}

// TuneAudited is Tune with every timed sample's output checked against the
// reference: a candidate whose timed output mismatches is refused with a
// "timed output mismatch" reason and cannot win.
func TuneAudited(ctx context.Context, profiles []Profile, candidates []Candidate, reference Candidate, correct Correct, measure AuditedMeasure, policy Policy) (Manifest, Report, error) {
	if measure == nil {
		return Manifest{}, Report{}, errors.New("computetune: incomplete tuning inputs")
	}
	return tune(ctx, profiles, candidates, reference, correct, nil, measure, policy)
}

// timedMismatchError marks an audited timed sample whose output failed correct.
type timedMismatchError struct{ err error }

func (e timedMismatchError) Error() string { return e.err.Error() }

func timedReason(stage string, err error) string {
	var m timedMismatchError
	if errors.As(err, &m) {
		return "timed output mismatch: " + err.Error()
	}
	return stage + ": " + err.Error()
}

func tune(ctx context.Context, profiles []Profile, candidates []Candidate, reference Candidate, correct Correct, plain Measure, audited AuditedMeasure, policy Policy) (Manifest, Report, error) {
	if len(profiles) == 0 || len(candidates) == 0 || reference == nil || (plain == nil && audited == nil) {
		return Manifest{}, Report{}, errors.New("computetune: incomplete tuning inputs")
	}
	if policy.Warmup < 0 || policy.Repeats <= 0 || policy.Statistic != "median" || policy.TimerDomain == "" || policy.FallbackCandidate == "" || policy.SelectionOverhead < 0 || !(policy.SignTestAlpha >= 0 && policy.SignTestAlpha < 1) {
		return Manifest{}, Report{}, errors.New("computetune: invalid policy")
	}
	if policy.Schedule != "" && policy.Schedule != ScheduleSequential && policy.Schedule != ScheduleABBA {
		return Manifest{}, Report{}, errors.New("computetune: invalid schedule")
	}
	if policy.MinRelativeGain < 0 || policy.PeakFLOPsPerSec < 0 || policy.MaxPlausibleRatio < 0 || policy.MinImprovementPct < 0 {
		return Manifest{}, Report{}, errors.New("computetune: invalid policy")
	}
	ids := make(map[string]bool, len(candidates))
	byID := make(map[string]Candidate, len(candidates))
	for _, c := range candidates {
		if c == nil || c.ID() == "" || ids[c.ID()] {
			return Manifest{}, Report{}, errors.New("computetune: invalid candidate set")
		}
		ids[c.ID()] = true
		byID[c.ID()] = c
	}
	order := newRoundOrder()
	if !ids[policy.FallbackCandidate] {
		return Manifest{}, Report{}, errors.New("computetune: fallback is not a candidate")
	}

	auditedMode := audited != nil
	report := Report{Schema: Schema, Policy: policy, Promotable: auditedMode}
	entries := make([]Entry, 0, len(profiles))
	exactRef, hasExactRef := reference.(ExactOracleCandidate)
	checkWithExact := func(trialCtx context.Context, p Profile, baseCorrect Correct, got, refOut []float32) error {
		if err := baseCorrect(got, refOut); err != nil {
			return err
		}
		if hasExactRef {
			exactWant, err := exactRef.RunExact(trialCtx, p)
			if err != nil {
				return fmt.Errorf("exact oracle: %w", err)
			}
			refRatio, err := RoundingStepErrorRatio(p.DType, refOut, exactWant)
			if err != nil {
				return fmt.Errorf("reference vs exact oracle: %w", err)
			}
			candRatio, err := RoundingStepErrorRatio(p.DType, got, exactWant)
			if err != nil {
				return err
			}
			if refRatio > 0 && candRatio > DefaultMaxReferenceErrorRatio*refRatio {
				return fmt.Errorf("candidate error ratio %.4g > %.4gx reference self-error %.4g", candRatio, DefaultMaxReferenceErrorRatio, refRatio)
			}
		}
		return nil
	}
	for _, profile := range profiles {
		if err := profile.validate(); err != nil {
			return Manifest{}, Report{}, err
		}
		profileCorrect := correct
		if profileCorrect == nil {
			profileCorrect = RoundingStepCorrect(profile.DType, DefaultRoundingAlpha)
		}
		want, err := reference.Run(ctx, profile)
		if err != nil {
			return Manifest{}, Report{}, fmt.Errorf("computetune: reference: %w", err)
		}
		if err := checkWithExact(ctx, profile, profileCorrect, want, want); err != nil {
			return Manifest{}, Report{}, fmt.Errorf("computetune: reference: %w", err)
		}
		trialCounter := 0
		nextTrialCtx := func(baseCtx context.Context) context.Context {
			trialCounter++
			return WithTrial(baseCtx, trialSpecFor(profile, trialCounter))
		}
		measure := plain
		if auditedMode {
			measure = func(mCtx context.Context, c Candidate, p Profile) (time.Duration, error) {
				tCtx := nextTrialCtx(mCtx)
				trialWant, rerr := reference.Run(tCtx, p)
				if rerr != nil {
					return 0, fmt.Errorf("reference trial: %w", rerr)
				}
				d, out, err := audited(tCtx, c, p)
				if err != nil {
					return 0, err
				}
				if cerr := checkWithExact(tCtx, p, profileCorrect, out, trialWant); cerr != nil {
					return 0, timedMismatchError{cerr}
				}
				// Poison output buffer after verification to expose H4 cached-buffer reuse on later trials.
				for i := range out {
					out[i] = float32(math.NaN())
				}
				return d, nil
			}
		}
		pr := ProfileResult{Profile: profile}
		for _, candidate := range candidates {
			cr := CandidateResult{CandidateID: candidate.ID()}
			compileStats, err := candidateCompileStats(ctx, candidate, profile)
			if err != nil {
				cr.RefusalReason = "compile stats: " + err.Error()
				pr.Candidates = append(pr.Candidates, cr)
				continue
			}
			cr.CompileStats = compileStats
			got, err := candidate.Run(ctx, profile)
			if err != nil {
				cr.RefusalReason = "correctness execution: " + err.Error()
				pr.Candidates = append(pr.Candidates, cr)
				continue
			}
			if err := checkWithExact(ctx, profile, profileCorrect, got, want); err != nil {
				cr.RefusalReason = "incorrect result: " + err.Error()
				pr.Candidates = append(pr.Candidates, cr)
				continue
			}
			if reason, unchecked := checkVariants(ctx, profile, candidate, reference, profileCorrect, policy); reason != "" {
				cr.VariantsUnchecked = unchecked
				cr.RefusalReason = reason
				pr.Candidates = append(pr.Candidates, cr)
				continue
			} else {
				cr.VariantsUnchecked = unchecked
			}
			cr.Correct = true
			cr.TimingAudit = "unaudited"
			if auditedMode {
				cr.TimingAudit = "audited"
			}
			measureCtx := ctx
			if len(cr.CompileStats) > 0 {
				measureCtx = context.WithValue(ctx, compileStatsContextKey{}, slices.Clone(cr.CompileStats))
			}
			failed := false
			abbaDone := false
			if policy.Schedule == ScheduleABBA && candidate.ID() != policy.FallbackCandidate {
				fallbackCandidate := byID[policy.FallbackCandidate]
				fallbackSamples, candSamples, wins, err := abbaMeasure(measureCtx, measure, fallbackCandidate, candidate, profile, policy.Repeats)
				if err != nil {
					cr.RefusalReason = "abba: " + err.Error()
					cr.Correct = false
					failed = true
				} else {
					cr.Samples = candSamples
					cr.FallbackSamples = fallbackSamples
					cr.Statistic = median(candSamples)
					gamma := geomeanReduction(fallbackSamples, candSamples)
					verdict := Verdict(float64(median(fallbackSamples)), float64(median(candSamples)), PooledNoisePct(fallbackSamples, candSamples), policy.MinRelativeGain, policy.Repeats, wins, gamma, ObservedFLOPsPerSec(profile, median(candSamples)), policy.PeakFLOPsPerSec, policy.MaxPlausibleRatio)
					if verdict.Accepted && gamma <= policy.MinImprovementPct+1e-9 {
						verdict = VerdictResult{Accepted: false, Reason: RefusalBelowMinGain}
					}
					cr.Verdict = &verdict
					if !verdict.Accepted {
						cr.RefusalReason = verdict.Reason
						cr.Promotable = false
					}
					abbaDone = true
				}
			}
			if !abbaDone && !failed {
				for i := 0; i < policy.Warmup; i++ {
					if _, err := measure(measureCtx, candidate, profile); err != nil {
						cr.RefusalReason = timedReason("warmup", err)
						cr.Correct = false
						failed = true
						break
					}
				}
				for i := 0; !failed && i < policy.Repeats; i++ {
					d, err := measure(measureCtx, candidate, profile)
					if err != nil || d <= 0 {
						if err == nil {
							err = errors.New("non-positive duration")
						}
						cr.RefusalReason = timedReason("timing", err)
						cr.Correct = false
						failed = true
						break
					}
					cr.Samples = append(cr.Samples, d)
				}
			}
			if !failed {
				cr.PostTimingCheck = "passed"
				postCtx := measureCtx
				postWant := want
				if auditedMode {
					postCtx = nextTrialCtx(measureCtx)
					var pwErr error
					postWant, pwErr = reference.Run(postCtx, profile)
					if pwErr != nil {
						cr.PostTimingCheck = "failed"
						cr.RefusalReason = "post-timing parity: reference: " + pwErr.Error()
						cr.Correct = false
						failed = true
					}
				}
				if !failed {
					post, err := candidate.Run(postCtx, profile)
					if err == nil {
						err = checkWithExact(postCtx, profile, profileCorrect, post, postWant)
					}
					if err != nil {
						cr.PostTimingCheck = "failed"
						cr.RefusalReason = "post-timing parity: " + err.Error()
						cr.Correct = false
						failed = true
					}
				}
			}
			if !failed {
				cr.Statistic = median(cr.Samples)
				cr.Promotable = auditedMode && !cr.VariantsUnchecked
				if cr.Verdict != nil && !cr.Verdict.Accepted {
					cr.Promotable = false
				}
			}
			pr.Candidates = append(pr.Candidates, cr)
		}
		fallback := resultByID(pr.Candidates, policy.FallbackCandidate)
		verdictEnabled := policy.MinRelativeGain > 0 || (policy.PeakFLOPsPerSec > 0 && policy.MaxPlausibleRatio > 0)
		if verdictEnabled && fallback != nil && fallback.Correct && fallback.Statistic > 0 {
			for i := range pr.Candidates {
				r := &pr.Candidates[i]
				if r == fallback || !r.Correct || r.Statistic <= 0 || r.Verdict != nil {
					continue
				}
				v := Verdict(
					float64(fallback.Statistic),
					float64(r.Statistic),
					PooledNoisePct(fallback.Samples, r.Samples),
					policy.MinRelativeGain,
					0,
					0,
					0,
					ObservedFLOPsPerSec(profile, r.Statistic),
					policy.PeakFLOPsPerSec,
					policy.MaxPlausibleRatio,
				)
				r.Verdict = &v
				if !v.Accepted {
					r.RefusalReason = v.Reason
					r.Promotable = false
				}
			}
		}
		winner := fallback
		for i := range pr.Candidates {
			r := &pr.Candidates[i]
			if r.Correct && r.Statistic > 0 && (r.Verdict == nil || r.Verdict.Accepted) && (winner == nil || !winner.Correct || r.Statistic < winner.Statistic || (r.Statistic == winner.Statistic && r.CandidateID < winner.CandidateID)) {
				winner = r
			}
		}
		if fallback == nil || !fallback.Correct {
			return Manifest{}, Report{}, fmt.Errorf("computetune: fallback %q failed for %s", policy.FallbackCandidate, profile.key())
		}
		if winner == nil {
			winner = fallback
		}
		if policy.SignTestAlpha > 0 && winner != fallback {
			winner, err = admitBySignTest(ctx, measure, byID, pr.Candidates, fallback, profile, policy.SignTestAlpha, &order)
			if err != nil {
				return Manifest{}, Report{}, err
			}
		}
		pr.SelectedID = winner.CandidateID
		pr.Promotable = auditedMode && winner.Promotable
		if winner.Statistic < fallback.Statistic {
			pr.BreakEvenReuse = uint64(math.Ceil(float64(policy.SelectionOverhead) / float64(fallback.Statistic-winner.Statistic)))
		}
		ev := &EntryEvidence{
			FallbackCandidate: policy.FallbackCandidate,
			SelectionOverhead: policy.SelectionOverhead,
			Candidates:        make([]CandidateEvidence, 0, len(pr.Candidates)),
		}
		for _, cr := range pr.Candidates {
			var st *SignTestResult
			if cr.SignTest != nil {
				cp := *cr.SignTest
				cp.Ratios = slices.Clone(cr.SignTest.Ratios)
				st = &cp
			}
			ev.Candidates = append(ev.Candidates, CandidateEvidence{
				CandidateID: cr.CandidateID,
				Correct:     cr.Correct,
				Statistic:   cr.Statistic,
				SignTest:    st,
			})
		}
		entries = append(entries, Entry{Profile: profile, CandidateID: pr.SelectedID, BreakEvenReuse: pr.BreakEvenReuse, Evidence: ev})
		report.Profiles = append(report.Profiles, pr)
	}
	manifest, err := NewManifest(entries)
	if err != nil {
		return Manifest{}, Report{}, err
	}
	report.ManifestDigest, err = manifest.Digest()
	return manifest, report, err
}

// signTestWealth is M_n(s), the uniform mixture over p in (1/2, 1) of the
// likelihood ratio of "a round is ahead with probability p" against one half:
// the sum over j <= s of C(n+1, j), divided by (n+1)*C(n, s). While the median
// ratio is not below one, a round is ahead with probability at most one half
// whatever the timing distribution, so M_n is a nonnegative supermartingale
// starting at one and by Ville's inequality ever reaches 1/alpha with
// probability at most alpha. That bound covers every look together, so the
// comparison may be read after each round. Each term is derived from the one
// above it, so no binomial coefficient is formed along the way.
func signTestWealth(rounds, favourable int) float64 {
	n, s := float64(rounds), float64(favourable)
	term := (n + 1) / (n + 1 - s)
	sum := 0.0
	for j := favourable; j >= 0; j-- {
		sum += term
		term *= float64(j) / (n + 2 - float64(j))
	}
	return sum / (n + 1)
}

// roundOrder picks which side of a paired round is timed first (xorshift64*).
// A device whose speed is still drifting gives the later slot of a round a
// different clock; a fixed order would favour one side every round, while a
// random one favours each side equally often.
type roundOrder uint64

func newRoundOrder() roundOrder { return 0x9e3779b97f4a7c15 }

func (o *roundOrder) challengerFirst() bool {
	x := uint64(*o)
	x ^= x >> 12
	x ^= x << 25
	x ^= x >> 27
	*o = roundOrder(x)
	return (x*0x2545f4914f6cdd1d)>>33&1 == 0
}

func measurePositive(ctx context.Context, measure Measure, c Candidate, p Profile) (time.Duration, error) {
	d, err := measure(ctx, c, p)
	if err != nil {
		return 0, err
	}
	if d <= 0 {
		return 0, errors.New("non-positive duration")
	}
	return d, nil
}

// pairedSignTest runs rounds that each time the challenger and the incumbent
// together, and reads the test after every round. It ends when the challenger
// leads at error rate alpha or at the first round it is not ahead: a lead in the
// fewest rounds needs every round ahead, so a miss is taken as no lead rather
// than paid for with more rounds. Timing errors are returned per side.
func pairedSignTest(ctx context.Context, measure Measure, challenger, incumbent Candidate, p Profile, alpha float64, order *roundOrder) (res SignTestResult, challengerErr, incumbentErr error) {
	res = SignTestResult{Alpha: alpha, Wealth: 1}
	for {
		var c, i time.Duration
		if order.challengerFirst() {
			if c, challengerErr = measurePositive(ctx, measure, challenger, p); challengerErr == nil {
				i, incumbentErr = measurePositive(ctx, measure, incumbent, p)
			}
		} else {
			if i, incumbentErr = measurePositive(ctx, measure, incumbent, p); incumbentErr == nil {
				c, challengerErr = measurePositive(ctx, measure, challenger, p)
			}
		}
		if challengerErr != nil || incumbentErr != nil {
			return res, challengerErr, incumbentErr
		}
		ratio := float64(c) / float64(i)
		res.Rounds++
		if ratio < 1 {
			res.Ahead++
		}
		res.Ratios = append(res.Ratios, ratio)
		res.Wealth = signTestWealth(res.Rounds, res.Ahead)
		if res.Wealth*alpha >= 1 {
			res.Leads = true
			return res, nil, nil
		}
		if ratio >= 1 {
			return res, nil, nil
		}
	}
}

// abbaMeasure times the fallback and the candidate in interleaved pairs: even
// repeats time the fallback first, odd repeats time the candidate first, so a
// drifting clock favours neither side. All pairs must succeed; the first failure
// aborts the whole pass.
func abbaMeasure(ctx context.Context, measure Measure, fallback, candidate Candidate, p Profile, repeats int) (fallbackSamples, candSamples []time.Duration, wins int, err error) {
	for i := 0; i < repeats; i++ {
		var f, c time.Duration
		if i%2 == 0 {
			if f, err = measurePositive(ctx, measure, fallback, p); err != nil {
				return nil, nil, 0, err
			}
			if c, err = measurePositive(ctx, measure, candidate, p); err != nil {
				return nil, nil, 0, err
			}
		} else {
			if c, err = measurePositive(ctx, measure, candidate, p); err != nil {
				return nil, nil, 0, err
			}
			if f, err = measurePositive(ctx, measure, fallback, p); err != nil {
				return nil, nil, 0, err
			}
		}
		fallbackSamples = append(fallbackSamples, f)
		candSamples = append(candSamples, c)
		if c < f {
			wins++
		}
	}
	return fallbackSamples, candSamples, wins, nil
}

// geomeanReduction returns 1 - geomean(cand/fallback) over the paired rounds.
func geomeanReduction(fallbackSamples, candSamples []time.Duration) float64 {
	if len(fallbackSamples) == 0 {
		return 0
	}
	sum := 0.0
	for i := range fallbackSamples {
		if fallbackSamples[i] <= 0 || candSamples[i] <= 0 {
			return 0
		}
		sum += math.Log(float64(candSamples[i]) / float64(fallbackSamples[i]))
	}
	return 1 - math.Exp(sum/float64(len(fallbackSamples)))
}

// admitBySignTest tries the challengers whose median beats the fallback, fastest
// first, and returns the first that leads its paired sign test, or the fallback
// when none does. Each comparison runs at alpha over the number of challengers,
// so the chance that any of them wrongly replaces the fallback stays within
// alpha. A challenger whose paired timing fails is refused in place; a fallback
// that cannot be timed fails the tuning, as it does everywhere else.
func admitBySignTest(ctx context.Context, measure Measure, byID map[string]Candidate, results []CandidateResult, fallback *CandidateResult, p Profile, alpha float64, order *roundOrder) (*CandidateResult, error) {
	var challengers []*CandidateResult
	for i := range results {
		r := &results[i]
		if r != fallback && r.Correct && r.Statistic > 0 && (r.Verdict == nil || r.Verdict.Accepted) && r.Statistic < fallback.Statistic {
			challengers = append(challengers, r)
		}
	}
	sort.Slice(challengers, func(a, b int) bool {
		if challengers[a].Statistic != challengers[b].Statistic {
			return challengers[a].Statistic < challengers[b].Statistic
		}
		return challengers[a].CandidateID < challengers[b].CandidateID
	})
	share := alpha / float64(len(challengers))
	for _, r := range challengers {
		res, challengerErr, fallbackErr := pairedSignTest(ctx, measure, byID[r.CandidateID], byID[fallback.CandidateID], p, share, order)
		if fallbackErr != nil {
			return nil, fmt.Errorf("computetune: fallback %q failed a paired round for %s: %w", fallback.CandidateID, p.key(), fallbackErr)
		}
		r.SignTest = &res
		if challengerErr != nil {
			r.RefusalReason = timedReason("sign test timing", challengerErr)
			r.Correct = false
			r.Statistic = 0
			continue
		}
		if res.Leads {
			return r, nil
		}
	}
	return fallback, nil
}

func resultByID(results []CandidateResult, id string) *CandidateResult {
	for i := range results {
		if results[i].CandidateID == id {
			return &results[i]
		}
	}
	return nil
}
func median(samples []time.Duration) time.Duration {
	s := slices.Clone(samples)
	slices.Sort(s)
	n := len(s)
	if n%2 == 1 {
		return s[n/2]
	}
	return (s[n/2-1] + s[n/2]) / 2
}

// DispatchMatMul is the latency-path consumer: exact immutable lookup only, no
// exploration. Missing/incompatible manifests or unavailable winners use fallback.
func DispatchMatMul(ctx context.Context, profile Profile, manifest Manifest, candidates map[string]Candidate, fallback Candidate) ([]float32, string, error) {
	if fallback == nil {
		return nil, "", errors.New("computetune: nil fallback")
	}
	chosen := fallback
	if id, ok := manifest.Lookup(profile); ok {
		if c := candidates[id]; c != nil {
			chosen = c
		}
	}
	out, err := chosen.Run(ctx, profile)
	return out, chosen.ID(), err
}

// run needs a CUDA host and is a follow-up.

// SanitizerTool is one member of the closed compute-sanitizer tool set. There is
// deliberately no leakcheck and no rcheck.
type SanitizerTool string

const (
	SanitizerMemcheck  SanitizerTool = "memcheck"  // OOB / misaligned global, local, shared
	SanitizerRacecheck SanitizerTool = "racecheck" // shared-memory WAW / RAW / WAR hazards
	SanitizerInitcheck SanitizerTool = "initcheck" // uninitialized reads
	SanitizerSynccheck SanitizerTool = "synccheck" // divergent barrier / invalid sync masks
)

// SanitizerFailureClass names what a failing kernel looks like.
type SanitizerFailureClass string

const (
	FailureOutOfBounds   SanitizerFailureClass = "out_of_bounds"
	FailureSharedHazard  SanitizerFailureClass = "shared_memory_hazard"
	FailureUninitialized SanitizerFailureClass = "uninitialized_read"
	FailureBarrierMisuse SanitizerFailureClass = "barrier_misuse"
)

// ErrSanitizerGate is the closed refusal for a kernel that fails its sanitizer gate
// or whose failure class has no routed tool; callers match it with errors.Is.
var ErrSanitizerGate = errors.New("computetune: sanitizer gate refused the kernel")

// SanitizerToolFor routes a failure class to its compute-sanitizer --tool.
func SanitizerToolFor(class SanitizerFailureClass) (SanitizerTool, error) {
	switch class {
	case FailureOutOfBounds:
		return SanitizerMemcheck, nil
	case FailureSharedHazard:
		return SanitizerRacecheck, nil
	case FailureUninitialized:
		return SanitizerInitcheck, nil
	case FailureBarrierMisuse:
		return SanitizerSynccheck, nil
	}
	return "", fmt.Errorf("%w: unknown failure class %q", ErrSanitizerGate, class)
}

// SanitizerVerdict is the parsed outcome of one compute-sanitizer run.
type SanitizerVerdict struct {
	Tool   SanitizerTool `json:"tool"`
	Errors int           `json:"errors"`
	Clean  bool          `json:"clean"`
}

// ParseSanitizerSummary parses the trailing "ERROR SUMMARY: N errors" line (or a
// racecheck "RACECHECK SUMMARY: N hazards") of compute-sanitizer output. Output
// without a summary line is not clean: absence of evidence refuses.
func ParseSanitizerSummary(tool SanitizerTool, out string) SanitizerVerdict {
	v := SanitizerVerdict{Tool: tool}
	for _, line := range strings.Split(out, "\n") {
		line = strings.TrimSpace(line)
		if !strings.Contains(line, "SUMMARY:") {
			continue
		}
		var n int
		if _, err := fmt.Sscanf(line[strings.Index(line, "SUMMARY:")+len("SUMMARY:"):], " %d", &n); err == nil {
			v.Errors = n
			v.Clean = n == 0
			return v
		}
	}
	return v
}

// RequireSanitizerClean is the gate: a kernel is timed only if every verdict is clean.
func RequireSanitizerClean(verdicts ...SanitizerVerdict) error {
	if len(verdicts) == 0 {
		return fmt.Errorf("%w: no sanitizer verdict", ErrSanitizerGate)
	}
	for _, v := range verdicts {
		if !v.Clean {
			return fmt.Errorf("%w: %s reported %d error(s) or no summary", ErrSanitizerGate, v.Tool, v.Errors)
		}
	}
	return nil
}

const (
	// ColdCacheMultiple is the minimum multiple of last-level cache bytes touched
	// across argument copies so weight-streaming GEMV tiles are timed cold.
	ColdCacheMultiple = 4
	// MaxColdPassSets caps the number of rotating argument sets per cold pass.
	MaxColdPassSets = 64
)

// ColdPassSets computes the number of rotating argument copies needed so total
// bytes touched reach at least 4x LLC, capped at 64 sets.
func ColdPassSets(bytesPerSet, llcBytes int64) int {
	if bytesPerSet <= 0 || llcBytes <= 0 {
		return 1
	}
	target := int64(ColdCacheMultiple) * llcBytes
	sets := int((target + bytesPerSet - 1) / bytesPerSet)
	if sets < 1 {
		return 1
	}
	if sets > MaxColdPassSets {
		return MaxColdPassSets
	}
	return sets
}

// WorkloadPoint represents one demand-weighted evaluation point in the
// multi-point tuning objective (prefill or per-verify-width decode at context).
type WorkloadPoint struct {
	Kind        string  `json:"kind"`
	Context     int     `json:"context"`
	VerifyWidth int     `json:"verify_width,omitempty"`
	Weight      float64 `json:"weight"`
}

// DefaultWorkloadPoints returns prefill and decode points at 4k and 64k contexts
// (capped at maxContext), split per verify width for decode.
func DefaultWorkloadPoints(maxContext int, verifyWidths []int) []WorkloadPoint {
	contexts := []int{4096, 65536}
	var active []int
	for _, ctxLen := range contexts {
		if maxContext > 0 && ctxLen > maxContext {
			continue
		}
		active = append(active, ctxLen)
	}
	if len(active) == 0 && maxContext > 0 {
		active = []int{maxContext}
	}
	if len(verifyWidths) == 0 {
		verifyWidths = []int{1}
	}
	var pts []WorkloadPoint
	for _, ctxLen := range active {
		pts = append(pts, WorkloadPoint{Kind: "prefill", Context: ctxLen, Weight: 1})
		for _, w := range verifyWidths {
			pts = append(pts, WorkloadPoint{Kind: "decode", Context: ctxLen, VerifyWidth: w, Weight: 1})
		}
	}
	return pts
}

// WorkloadVote records one point's candidate comparison for the demand-weighted
// multi-point objective. Points where ConfigA == ConfigB are ignored.
type WorkloadVote struct {
	Point   WorkloadPoint
	ConfigA string
	ConfigB string
	CostA   time.Duration
	CostB   time.Duration
}

// CompareDemandWeighted returns -1 if ConfigA wins the demand-weighted vote,
// +1 if ConfigB wins, or 0 if tied, voting only on points where the two configs differ.
func CompareDemandWeighted(votes []WorkloadVote) int {
	var scoreA, scoreB float64
	for _, v := range votes {
		if v.ConfigA == v.ConfigB || v.Point.Weight <= 0 {
			continue
		}
		if v.CostA < v.CostB {
			scoreA += v.Point.Weight
		} else if v.CostB < v.CostA {
			scoreB += v.Point.Weight
		}
	}
	if scoreA > scoreB {
		return -1
	}
	if scoreB > scoreA {
		return 1
	}
	return 0
}

// TuningUnit represents one tunable unit (e.g. profile or kernel family) for
// virtual-finish budget allocation.
type TuningUnit struct {
	ID          string  `json:"id"`
	Effort      float64 `json:"effort"`
	Price       float64 `json:"price"`
	Share       float64 `json:"share"`
	Opportunity float64 `json:"opportunity"`
	Done        bool    `json:"done,omitempty"`
}

// VirtualFinish computes (effort + price) / (share * opportunity) for a
// tuning unit. Returns +Inf if the unit is done or has non-positive share or
// opportunity.
func (u TuningUnit) VirtualFinish() float64 {
	if u.Done || u.Share <= 0 || u.Opportunity <= 0 || math.IsNaN(u.Effort) || math.IsNaN(u.Price) || math.IsNaN(u.Share) || math.IsNaN(u.Opportunity) {
		return math.Inf(1)
	}
	return (u.Effort + u.Price) / (u.Share * u.Opportunity)
}

// SelectNextTuningUnit returns the index of the eligible unit with the lowest
// VirtualFinish (tie-breaking deterministically by ID), or -1 if none is
// eligible.
func SelectNextTuningUnit(units []TuningUnit) int {
	bestIdx := -1
	bestVF := math.Inf(1)
	for i, u := range units {
		vf := u.VirtualFinish()
		if math.IsInf(vf, 1) {
			continue
		}
		if bestIdx == -1 || vf < bestVF || (vf == bestVF && u.ID < units[bestIdx].ID) {
			bestIdx = i
			bestVF = vf
		}
	}
	return bestIdx
}

// AllocateTuningBudget greedily assigns budget to the eligible unit with the
// lowest VirtualFinish whose positive Price fits within the remaining budget,
// returning the updated units and the ordered unit IDs scheduled.
func AllocateTuningBudget(units []TuningUnit, budget float64) ([]TuningUnit, []string) {
	out := slices.Clone(units)
	if budget <= 0 || math.IsNaN(budget) || math.IsInf(budget, 0) {
		return out, nil
	}
	remaining := budget
	var order []string
	for {
		bestIdx := -1
		bestVF := math.Inf(1)
		for i, u := range out {
			if u.Price <= 0 || u.Price > remaining {
				continue
			}
			vf := u.VirtualFinish()
			if math.IsInf(vf, 1) {
				continue
			}
			if bestIdx == -1 || vf < bestVF || (vf == bestVF && u.ID < out[bestIdx].ID) {
				bestIdx = i
				bestVF = vf
			}
		}
		if bestIdx == -1 {
			break
		}
		out[bestIdx].Effort += out[bestIdx].Price
		remaining -= out[bestIdx].Price
		order = append(order, out[bestIdx].ID)
	}
	return out, order
}
