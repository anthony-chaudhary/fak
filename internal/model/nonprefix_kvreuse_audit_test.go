package model

import (
	"testing"

	"github.com/anthony-chaudhary/fak/internal/cachemeta"
)

type nonPrefixVerdict string

const (
	verdictHIT       nonPrefixVerdict = "HIT"       // bit-exact to oracle; safe to serve
	verdictRECOMPUTE nonPrefixVerdict = "RECOMPUTE" // not exact; must fault to exact recompute
	verdictREFUSE    nonPrefixVerdict = "REFUSE"    // not exact and no repair; deny the reuse
)

func classifyAgainstOracle(candidate, oracle []float32, repairAvailable bool) (nonPrefixVerdict, float64, bool) {
	d, _ := maxAbsDiff(candidate, oracle)
	argEq := argmax(candidate) == argmax(oracle)
	if d <= fmaCrossPathTol && argEq {
		return verdictHIT, d, argEq
	}
	if repairAvailable {
		return verdictRECOMPUTE, d, argEq
	}
	return verdictREFUSE, d, argEq
}

func nonPrefixAuditCfg() Config {
	return Config{
		HiddenSize:        32,
		NumLayers:         2,
		NumHeads:          4,
		NumKVHeads:        2,
		HeadDim:           8,
		IntermediateSize:  64,
		VocabSize:         97,
		RMSNormEps:        1e-5,
		RopeTheta:         10000,
		TieWordEmbeddings: true,
		EOSTokenID:        -1,
	}
}

func spliceSegmentKV(dst, src *KVCache, srcFrom, n int) {
	w := src.kvStride()
	for l := 0; l < src.cfg.NumLayers; l++ {
		dst.K[l] = append(dst.K[l], src.K[l][srcFrom*w:(srcFrom+n)*w]...)
		dst.Kraw[l] = append(dst.Kraw[l], src.Kraw[l][srcFrom*w:(srcFrom+n)*w]...)
		dst.V[l] = append(dst.V[l], src.V[l][srcFrom*w:(srcFrom+n)*w]...)
	}
	for i := 0; i < n; i++ {
		dst.pos = append(dst.pos, src.pos[srcFrom+i])
	}
}

func TestNonPrefixKVSegmentReuseAudit(t *testing.T) {
	cfg := nonPrefixAuditCfg()
	m := NewSynthetic(cfg)

	A := []int{7, 41, 19, 2}      // source-only prefix
	P := []int{53, 11, 88, 3, 27} // target prefix (different length + content than A)
	S := []int{31, 5, 62}         // the non-prefix middle segment under audit
	Q := []int{17, 44}            // target tail after S

	target := concatInts(P, S, Q)
	posS := len(P)    // S's intended position range in the target: [posS, posS+len(S))
	srcSPos := len(A) // S's position range in the SOURCE A+S: [srcSPos, srcSPos+len(S))
	t.Logf("layout: target=P+S+Q len=%d; S target-positions=[%d,%d) source-positions=[%d,%d) (relocation Δ=%d)",
		len(target), posS, posS+len(S), srcSPos, srcSPos+len(S), posS-srcSPos)

	oracle := m.Forward(target).Logits[len(target)-1]

	base := m.NewSession()
	base.PrefillNoLogits(P)
	prefixReuse := m.SessionFromPrefix(base.Cache)
	prefixReuse.PrefillNoLogits(S)
	lPrefix := lastLogitsAfter(prefixReuse, Q)

	source := m.NewSession()
	source.PrefillNoLogits(concatInts(A, S))

	naive := m.NewSession()
	naive.PrefillNoLogits(P)
	spliceSegmentKV(naive.Cache, source.Cache, srcSPos, len(S))
	if naive.Cache.Len() != len(P)+len(S) {
		t.Fatalf("after splice, cache len = %d, want %d", naive.Cache.Len(), len(P)+len(S))
	}
	lNaive := lastLogitsAfter(naive, Q)

	repair := m.NewSession()
	repair.PrefillNoLogits(P)
	repairReuse := m.SessionFromPrefix(repair.Cache)
	repairReuse.PrefillNoLogits(S)
	lRepair := lastLogitsAfter(repairReuse, Q)

	segMeta := nonPrefixSegmentManifest(cfg, S)
	if segMeta.PositionConvention != cachemeta.PositionRecomputeRequired {
		t.Fatalf("non-prefix middle segment must be tagged %q, got %q",
			cachemeta.PositionRecomputeRequired, segMeta.PositionConvention)
	}
	t.Logf("candidate-segment axes: model=%q tokenizer=%q serializer=%q precision=%q position_mode=%q tokens=%d",
		segMeta.ModelID, segMeta.TokenizerID, segMeta.AdapterID,
		segMeta.Precision, segMeta.PositionConvention, segMeta.Tokens)

	type row struct {
		name          string
		logits        []float32
		repairExists  bool
		wantVerdict   nonPrefixVerdict
		wantExact     bool // must this candidate be bit-exact to the oracle?
		wantDivergent bool // must this candidate DIFFER from the oracle (non-vacuity)?
	}
	rows := []row{
		{"full_recompute(oracle)", oracle, false, verdictHIT, true, false},
		{"exact_prefix_baseline", lPrefix, false, verdictHIT, true, false},
		{"naive_segment_reuse", lNaive, true, verdictRECOMPUTE, false, true},
		{"selective_recompute_repair", lRepair, false, verdictHIT, true, false},
	}

	for _, r := range rows {
		got, d, argEq := classifyAgainstOracle(r.logits, oracle, r.repairExists)
		mustFault := got != verdictHIT
		t.Logf("%-28s verdict=%-9s last-logit max|Δ|=%.3e argmax_eq=%v must_fault_to_recompute=%v",
			r.name, got, d, argEq, mustFault)

		if got != r.wantVerdict {
			t.Errorf("%s verdict = %s, want %s (max|Δ|=%.3e argmax_eq=%v)",
				r.name, got, r.wantVerdict, d, argEq)
		}
		if r.wantExact && d > fmaCrossPathTol {
			t.Errorf("%s must be bit-exact to oracle but max|Δ|=%.3e > tol %.0e",
				r.name, d, fmaCrossPathTol)
		}
		if r.wantDivergent && d <= fmaCrossPathTol {
			t.Errorf("%s must DIVERGE from the oracle (audit would be vacuous) but max|Δ|=%.3e",
				r.name, d)
		}
	}

	if v, _, _ := classifyAgainstOracle(lNaive, oracle, true); v == verdictHIT {
		t.Errorf("ACCEPTANCE VIOLATION: naive non-prefix segment reuse was classified HIT; " +
			"a failed exactness budget must produce RECOMPUTE/REFUSE, never HIT")
	}
}

func TestNonPrefixSegmentMetaRefusedAcrossAxes(t *testing.T) {
	cfg := nonPrefixAuditCfg()
	S := []int{31, 5, 62}
	seg := nonPrefixSegmentManifest(cfg, S)

	if seg.PositionConvention == cachemeta.PositionPrefixAligned {
		t.Fatalf("non-prefix middle segment was tagged prefix_aligned; it is not")
	}
	if seg.Precision == "" {
		t.Fatalf("candidate segment has no precision regime recorded")
	}
	if seg.ModelID == "" || seg.TokenizerID == "" || seg.AdapterID == "" {
		t.Fatalf("candidate segment missing model/tokenizer/serializer id: %+v", seg)
	}

	exact := residentClaimFor(seg, true)
	if v := cachemeta.CheckResidentClaim(exact, seg); v.Kind != cachemeta.LookupHit {
		t.Fatalf("exact-axis claim should be a HIT, got %s/%s", v.Kind, v.Reason)
	}

	wrongPrec := residentClaimFor(seg, true)
	wrongPrec.Precision = "int8"
	if v := cachemeta.CheckResidentClaim(wrongPrec, seg); v.Kind == cachemeta.LookupHit {
		t.Errorf("precision-mismatched claim was a HIT; cross-axis reuse must FAULT")
	} else {
		t.Logf("precision-mismatch refused: kind=%s reason=%s", v.Kind, v.Reason)
	}

	wrongPos := residentClaimFor(seg, true)
	wrongPos.PositionConvention = cachemeta.PositionPrefixAligned
	if v := cachemeta.CheckResidentClaim(wrongPos, seg); v.Kind == cachemeta.LookupHit {
		t.Errorf("position-mismatched claim was a HIT; cross-axis reuse must FAULT")
	} else {
		t.Logf("position-mismatch refused: kind=%s reason=%s", v.Kind, v.Reason)
	}

	unsigned := residentClaimFor(seg, false)
	if v := cachemeta.CheckResidentClaim(unsigned, seg); v.Kind == cachemeta.LookupHit {
		t.Errorf("unsigned claim was a HIT; a digest-only reuse must FAULT")
	} else {
		t.Logf("unsigned claim refused: kind=%s reason=%s", v.Kind, v.Reason)
	}
}

func nonPrefixSegmentManifest(cfg Config, S []int) cachemeta.KVManifest {
	_ = cfg
	return cachemeta.KVManifest{
		SourceDigest:       cachemeta.DigestTokenIDs(S),
		SpanDigest:         cachemeta.DigestTokenIDs(S),
		Tokens:             int64(len(S)),
		ModelID:            "synthetic-nonprefix-audit",
		TokenizerID:        "synthetic-tok",
		AdapterID:          "fak-f32-raw", // serializer id axis for this synthetic span
		Precision:          "f32",
		PositionConvention: cachemeta.PositionRecomputeRequired,
		Producer:           "issue-109-audit",
		ProducerKeyID:      "audit-key",
		AccessPolicy:       "fleet-internal", // §2.4 access-control axis — admissibility precondition for any third-party KV
		IntegrityChecksum:  "audit-checksum",
		Signature:          cachemeta.ManifestSignature{Algorithm: "hmac-sha256", Value: "deadbeef"},
	}
}

func residentClaimFor(m cachemeta.KVManifest, verified bool) cachemeta.ResidentClaim {
	return cachemeta.ResidentClaim{
		ModelID:            m.ModelID,
		TokenizerID:        m.TokenizerID,
		AdapterID:          m.AdapterID,
		Precision:          m.Precision,
		PositionConvention: m.PositionConvention,
		Producer:           m.Producer,
		SpanDigest:         m.SpanDigest,
		Tokens:             m.Tokens,
		IntegrityChecksum:  m.IntegrityChecksum,
		SignatureVerified:  verified,
	}
}

func lastLogitsAfter(s *Session, tail []int) []float32 {
	if len(tail) == 0 {
		panic("lastLogitsAfter: empty tail")
	}
	return s.Prefill(tail)
}

func concatInts(parts ...[]int) []int {
	var out []int
	for _, p := range parts {
		out = append(out, p...)
	}
	return out
}
