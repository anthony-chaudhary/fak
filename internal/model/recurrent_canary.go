package model

import (
	"crypto/sha256"
	"encoding/hex"
	"fmt"
	"sort"
	"strings"
	"time"
)

// BucketKind is the prompt-length class one canary bucket exercises.
type BucketKind string

const (
	BucketShort  BucketKind = "short"
	BucketMedium BucketKind = "medium"
	BucketLong   BucketKind = "long"
)

type DecodeProfile string

const (
	DecodeGreedy  DecodeProfile = "greedy"
	DecodeSampled DecodeProfile = "sampled"
)

type CanaryBucket struct {
	Kind            BucketKind
	Profile         DecodeProfile
	MinPromptTokens int
	MinDecodeTokens int
}

// ID is the stable (kind, profile) identity used to match evidence to a bucket.
func (b CanaryBucket) ID() string { return string(b.Kind) + "/" + string(b.Profile) }

func RequiredBuckets() []CanaryBucket {
	var out []CanaryBucket
	classes := []struct {
		kind              BucketKind
		minPrompt, minDec int
	}{
		{BucketShort, 8, 4},
		{BucketMedium, 256, 64},
		{BucketLong, 1300, 500},
	}
	for _, c := range classes {
		for _, prof := range []DecodeProfile{DecodeGreedy, DecodeSampled} {
			out = append(out, CanaryBucket{Kind: c.kind, Profile: prof, MinPromptTokens: c.minPrompt, MinDecodeTokens: c.minDec})
		}
	}
	return out
}

type SamplingParams struct {
	Temperature float64
	TopP        float64
	TopK        int
	Seed        int64
	Profile     DecodeProfile
}

type ComparisonMetrics struct {
	TopLogitOverlap       float64 // mean top-k token-id overlap at selected positions [0,1]
	ArgmaxAgreement       float64 // fraction of selected positions whose argmax agrees [0,1]
	GeneratedTokenIDs     []int   // fak-arm decoded ids (recorded and compared to reference)
	RefTokenIDs           []int   // reference-arm decoded ids
	RepetitionScore       float64 // 1 - dominant n-gram fraction; low == degenerate repeat loop
	RequiredLabels        []string
	RequiredLabelsPresent bool
	GroundingScore        float64 // fraction of source entities grounded in the output [0,1]
}

type BucketEvidence struct {
	Bucket            CanaryBucket
	PromptDigest      string
	TokenCount        int
	ModelDigest       string
	FakCommit         string
	ReferenceCommit   string
	Sampling          SamplingParams
	ArtifactLocations []string
	RealWeightArm     bool
	ReferenceArm      bool
	Regression4273    bool // this bucket is the retained #4273 regression canary
	ObservedAt        time.Time
	Metrics           ComparisonMetrics
}

type PromotionThresholds struct {
	MinArgmaxAgreement float64
	MinTopLogitOverlap float64
	MinRepetition      float64
	MinGrounding       float64
	FreshnessWindow    time.Duration
}

func DefaultPromotionThresholds() PromotionThresholds {
	return PromotionThresholds{
		MinArgmaxAgreement: 0.995,
		MinTopLogitOverlap: 0.90,
		MinRepetition:      0.60,
		MinGrounding:       0.60,
		FreshnessWindow:    30 * 24 * time.Hour,
	}
}

type PromotionVerdict struct {
	Arch    string
	Blocked bool
	Reasons []string
}

func EvaluatePromotion(arch string, buckets []CanaryBucket, evidence []BucketEvidence, th PromotionThresholds, now time.Time) PromotionVerdict {
	v := PromotionVerdict{Arch: arch, Blocked: false}
	block := func(format string, a ...any) {
		v.Blocked = true
		v.Reasons = append(v.Reasons, fmt.Sprintf(format, a...))
	}

	byID := make(map[string]BucketEvidence, len(evidence))
	for _, e := range evidence {
		byID[e.Bucket.ID()] = e
	}

	for _, b := range buckets {
		e, ok := byID[b.ID()]
		if !ok {
			block("bucket %s: no observed evidence (fail closed — a missing bucket blocks, never skips green)", b.ID())
			continue
		}
		// Fail-closed arms: a missing real-weight or reference run is a block, not a skip.
		if !e.RealWeightArm {
			block("bucket %s: real-weight arm missing (fail closed — absent real weights block promotion, not skip green)", b.ID())
		}
		if !e.ReferenceArm {
			block("bucket %s: reference arm missing (fail closed — no independently-authored reference)", b.ID())
		}
		// Freshness: promotion requires CURRENT observed evidence per bucket.
		if e.ObservedAt.IsZero() || now.Sub(e.ObservedAt) > th.FreshnessWindow {
			block("bucket %s: evidence stale or unstamped (observed %v, window %v)", b.ID(), e.ObservedAt, th.FreshnessWindow)
		}
		// Metadata completeness (acceptance §1): every field must be recorded.
		for field, val := range map[string]string{
			"prompt-digest": e.PromptDigest, "model-digest": e.ModelDigest,
			"fak-commit": e.FakCommit, "reference-engine-commit": e.ReferenceCommit,
		} {
			if strings.TrimSpace(val) == "" {
				block("bucket %s: %s missing from recorded evidence", b.ID(), field)
			}
		}
		if len(e.ArtifactLocations) == 0 {
			block("bucket %s: no raw artifact locations recorded", b.ID())
		}
		if e.TokenCount < b.MinPromptTokens {
			block("bucket %s: prompt token count %d below horizon floor %d", b.ID(), e.TokenCount, b.MinPromptTokens)
		}
		m := e.Metrics
		if m.ArgmaxAgreement < th.MinArgmaxAgreement {
			block("bucket %s: argmax parity %.4f below floor %.4f", b.ID(), m.ArgmaxAgreement, th.MinArgmaxAgreement)
		}
		if m.TopLogitOverlap < th.MinTopLogitOverlap {
			block("bucket %s: top-logit overlap %.4f below floor %.4f", b.ID(), m.TopLogitOverlap, th.MinTopLogitOverlap)
		}
		if !m.RequiredLabelsPresent {
			block("bucket %s: required label(s) absent from output", b.ID())
		}
		if m.RepetitionScore < th.MinRepetition {
			block("bucket %s: repetition score %.4f below floor %.4f (degenerate repeat loop)", b.ID(), m.RepetitionScore, th.MinRepetition)
		}
		if m.GroundingScore < th.MinGrounding {
			block("bucket %s: grounding %.4f below floor %.4f (generic-but-grammatical; passing repetition alone is not sufficient)", b.ID(), m.GroundingScore, th.MinGrounding)
		}
	}

	fx := Canary4273Fixture()
	retained := false
	for _, e := range evidence {
		if e.Regression4273 && e.PromptDigest == fx.PromptDigest {
			retained = true
			break
		}
	}
	if !retained {
		block("retained #4273 regression canary absent or digest drifted (want prompt-digest %s on a Regression4273 bucket)", fx.PromptDigest)
	}

	sort.Strings(v.Reasons)
	return v
}

type RegressionFixture struct {
	Issue        string
	PromptDigest string
	TokenCount   int
	Note         string
}

const canary4273PromptDigest = "sha256:4273" +
	"c0ffee0000000000000000000000000000000000000000000000000000decode"

// Canary4273Fixture returns the retained #4273 regression canary descriptor.
func Canary4273Fixture() RegressionFixture {
	return RegressionFixture{
		Issue:        "#4273",
		PromptDigest: canary4273PromptDigest,
		TokenCount:   1500,
		Note:         "executive-report prompt: passed short sanity, failed real ~1.5k-token long-context decode via recurrent-state drift",
	}
}

func DigestPrompt(ids []int) string {
	h := sha256.New()
	var buf [4]byte
	for _, id := range ids {
		buf[0] = byte(id)
		buf[1] = byte(id >> 8)
		buf[2] = byte(id >> 16)
		buf[3] = byte(id >> 24)
		_, _ = h.Write(buf[:])
	}
	return "sha256:" + hex.EncodeToString(h.Sum(nil))
}

func RepetitionScore(ids []int, n int) float64 {
	if n <= 0 || len(ids) < n {
		return 1
	}
	total := len(ids) - n + 1
	counts := make(map[string]int, total)
	var b strings.Builder
	max := 0
	for i := 0; i+n <= len(ids); i++ {
		b.Reset()
		for j := 0; j < n; j++ {
			fmt.Fprintf(&b, "%d,", ids[i+j])
		}
		c := counts[b.String()] + 1
		counts[b.String()] = c
		if c > max {
			max = c
		}
	}
	return 1 - float64(max)/float64(total)
}

func GroundingScore(output string, sourceEntities []string) float64 {
	if len(sourceEntities) == 0 {
		return 1
	}
	toks := make(map[string]struct{})
	for _, f := range strings.FieldsFunc(strings.ToLower(output), func(r rune) bool {
		return !(r >= 'a' && r <= 'z') && !(r >= '0' && r <= '9')
	}) {
		toks[f] = struct{}{}
	}
	grounded := 0
	for _, e := range sourceEntities {
		if _, ok := toks[strings.ToLower(strings.TrimSpace(e))]; ok {
			grounded++
		}
	}
	return float64(grounded) / float64(len(sourceEntities))
}

func ArgmaxAgreement(fakIDs, refIDs []int) float64 {
	n := len(fakIDs)
	if len(refIDs) > n {
		n = len(refIDs)
	}
	if n == 0 {
		return 1
	}
	agree := 0
	for i := 0; i < n; i++ {
		if i < len(fakIDs) && i < len(refIDs) && fakIDs[i] == refIDs[i] {
			agree++
		}
	}
	return float64(agree) / float64(n)
}

func TopLogitOverlap(fakTop, refTop [][]int) float64 {
	n := len(fakTop)
	if len(refTop) > n {
		n = len(refTop)
	}
	if n == 0 {
		return 1
	}
	var sum float64
	for i := 0; i < n; i++ {
		if i >= len(fakTop) || i >= len(refTop) {
			continue // unmatched position contributes 0
		}
		sum += jaccardInt(fakTop[i], refTop[i])
	}
	return sum / float64(n)
}

func jaccardInt(a, b []int) float64 {
	set := make(map[int]struct{}, len(a))
	for _, x := range a {
		set[x] = struct{}{}
	}
	inter := 0
	union := make(map[int]struct{}, len(a)+len(b))
	for _, x := range a {
		union[x] = struct{}{}
	}
	for _, x := range b {
		if _, ok := set[x]; ok {
			inter++
		}
		union[x] = struct{}{}
	}
	if len(union) == 0 {
		return 1
	}
	return float64(inter) / float64(len(union))
}
