package model

import (
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"strings"
	"testing"
)

const (
	testSSMATransform = "value-head-deinterleave+invert-neg-exp-decay"
	testInvertDecay   = "invert-neg-exp-decay"
	testGainMinusOne  = "gain-minus-one"
)

func qwen36SSMAObservations(layers []int) []TransformObservation {
	obs := make([]TransformObservation, 0, len(layers))
	for _, n := range layers {
		obs = append(obs, TransformObservation{
			Tensor:          fmt.Sprintf("blk.%d.ssm_a", n),
			Transform:       testSSMATransform,
			External:        "ssm_a",
			Canonical:       "linear_attn.A_log",
			SourceDomain:    NegativeDecayDomain,
			CanonicalDomain: "raw gated-delta-net decay parameter A_log (finite real)",
			Lossless:        false,
			Invertible:      true,
			DomainValidated: true,
		})
	}
	return obs
}

func normGainObservations(layers []int) []TransformObservation {
	obs := make([]TransformObservation, 0, len(layers))
	for _, n := range layers {
		obs = append(obs, TransformObservation{
			Tensor:          fmt.Sprintf("blk.%d.attn_norm.weight", n),
			Transform:       testGainMinusOne,
			External:        "attn_norm.weight",
			Canonical:       "input_layernorm.weight",
			SourceDomain:    "full RMSNorm gain g (typically near 1)",
			CanonicalDomain: "residual RMSNorm gain g-1 consumed by the NormGain1p forward",
			Lossless:        false,
			Invertible:      true,
		})
	}
	return obs
}

func completeProvenance(t *testing.T) LoadProvenance {
	t.Helper()
	p := LoadProvenance{
		ModelDigest:    "sha256:" + strings.Repeat("ab", 32),
		ModelBytes:     4_294_967_296,
		GGUFArch:       "qwen35",
		GGUFVersion:    3,
		ManifestDigest: "sha256:" + strings.Repeat("cd", 32),
		LoaderRev:      "4f302a441",
		Quant:          "Q4_K_M",
		ForwardPath:    ForwardQwen35GDN,
		Transforms: FoldTransformRecords(append(
			qwen36SSMAObservations([]int{0, 1, 2, 3}),
			normGainObservations([]int{0, 1, 2, 3})...)),
		DomainChecks: []DomainCheck{
			{
				Transform:      testSSMATransform,
				ExpectedDomain: NegativeDecayDomain,
				Tensors:        4,
				Rejected:       0,
			},
			{
				Transform:      testGainMinusOne,
				ExpectedDomain: "finite RMSNorm gain",
				Tensors:        4,
				Rejected:       0,
			},
		},
		TensorSummaries: []TensorSummary{
			SummarizeTransformedTensor("model.layers.0.linear_attn.A_log", testSSMATransform,
				[]int{2, 2}, []float32{0.5, -0.25, 1.5, -2}),
			SummarizeTransformedTensor("model.layers.0.input_layernorm.weight", testGainMinusOne,
				[]int{4}, []float32{0.5, 0.25, 0.125, 0.0625}),
		},
	}
	if err := p.Validate(); err != nil {
		t.Fatalf("base artifact must be valid: %v", err)
	}
	return p
}

func reversed[T any](in []T) []T {
	out := make([]T, len(in))
	for i, v := range in {
		out[len(in)-1-i] = v
	}
	return out
}

func TestProvenanceReportsSSMADecayInversionWithLayerCounts(t *testing.T) {
	layers := []int{3, 7, 11, 15, 19, 23, 27, 31, 35, 39, 43, 47}
	p := LoadProvenance{Transforms: FoldTransformRecords(qwen36SSMAObservations(layers))}

	tensors, layerCount, ok := p.TransformTensors(testInvertDecay)
	if !ok {
		t.Fatalf("TransformTensors(%q) reported the decay inversion did not run; the artifact must "+
			"surface it by component id inside the composite %q", testInvertDecay, testSSMATransform)
	}
	if tensors != len(layers) {
		t.Errorf("tensors = %d, want %d", tensors, len(layers))
	}
	if layerCount != len(layers) {
		t.Errorf("layers = %d, want %d", layerCount, len(layers))
	}

	if _, _, ok := p.TransformTensors(testSSMATransform); !ok {
		t.Errorf("TransformTensors(%q) must match the full composite id too", testSSMATransform)
	}
	recs := p.Normalize().Transforms
	if len(recs) != 1 {
		t.Fatalf("one tensor mapping must fold to one record, got %d: %+v", len(recs), recs)
	}
	if recs[0].External != "ssm_a" || recs[0].Canonical != "linear_attn.A_log" {
		t.Errorf("record must name the external->canonical mapping, got %s -> %s",
			recs[0].External, recs[0].Canonical)
	}
	if recs[0].SourceDomain != NegativeDecayDomain {
		t.Errorf("source domain = %q, want %q", recs[0].SourceDomain, NegativeDecayDomain)
	}
	if !recs[0].DomainValidated {
		t.Error("ssm_a carries a source-domain guard; the record must say so")
	}

	if _, _, ok := p.TransformTensors("rotary-unpermute"); ok {
		t.Error("a transform that did not run must report ok=false")
	}
}

func TestFoldTransformRecordsIsIdempotentPerTensor(t *testing.T) {
	once := qwen36SSMAObservations([]int{0, 1})
	twice := append(append([]TransformObservation(nil), once...), once...)

	a := LoadProvenance{Transforms: FoldTransformRecords(once)}
	b := LoadProvenance{Transforms: FoldTransformRecords(twice)}

	tensorsA, layersA, _ := a.TransformTensors(testInvertDecay)
	tensorsB, layersB, _ := b.TransformTensors(testInvertDecay)
	if tensorsA != tensorsB || layersA != layersB {
		t.Errorf("re-observing a tensor changed the counts: (%d,%d) -> (%d,%d)",
			tensorsA, layersA, tensorsB, layersB)
	}
	if a.Digest() != b.Digest() {
		t.Error("re-observing a tensor moved the digest; folding must be idempotent per tensor")
	}
}

func TestProvenanceDigestIsOrderIndependentAndChangeSensitive(t *testing.T) {
	base := completeProvenance(t)

	shuffled := base
	shuffled.LoaderRev = "  " + base.LoaderRev + "  "
	shuffled.Transforms = reversed(base.Transforms)
	shuffled.DomainChecks = reversed(base.DomainChecks)
	shuffled.TensorSummaries = reversed(base.TensorSummaries)
	if len(shuffled.Transforms) < 2 || len(shuffled.DomainChecks) < 2 || len(shuffled.TensorSummaries) < 2 {
		t.Fatalf("this test is vacuous unless every list holds >1 entry: %d/%d/%d",
			len(shuffled.Transforms), len(shuffled.DomainChecks), len(shuffled.TensorSummaries))
	}

	if base.Digest() != shuffled.Digest() {
		t.Errorf("recording order/whitespace moved the digest:\n base = %s\n shuf = %s",
			base.Digest(), shuffled.Digest())
	}
	for i := 0; i < 8; i++ {
		if got := base.Digest(); got != base.Digest() {
			t.Fatalf("digest is unstable across evaluations at i=%d: %s", i, got)
		}
	}

	for _, tc := range []struct {
		name  string
		mutot func(*LoadProvenance)
	}{
		{"model bytes differ", func(p *LoadProvenance) { p.ModelDigest = "sha256:" + strings.Repeat("ef", 32) }},
		{"loader revision differs", func(p *LoadProvenance) { p.LoaderRev = "deadbeef" }},
		{"quant differs", func(p *LoadProvenance) { p.Quant = "Q8_0" }},
		{"forward path differs", func(p *LoadProvenance) { p.ForwardPath = ForwardAttnSeqGQA }},
		{"transform ran on fewer layers", func(p *LoadProvenance) {
			p.Transforms = FoldTransformRecords(qwen36SSMAObservations([]int{0, 1}))
		}},
		{"transform vanished", func(p *LoadProvenance) { p.Transforms = nil }},
		{"a domain check rejected values", func(p *LoadProvenance) {
			p.DomainChecks[0].Rejected = 1
			p.DomainChecks[0].FirstFailure = "tensor blk.0.ssm_a element 7 violates ..."
		}},
		{"a transformed tensor hash moved", func(p *LoadProvenance) {
			p.TensorSummaries = []TensorSummary{SummarizeTransformedTensor(
				"model.layers.0.linear_attn.A_log", testSSMATransform,
				[]int{2, 2}, []float32{0.5, -0.25, 1.5, -2.5})}
		}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			mutated := base
			mutated.Transforms = append([]TransformRecord(nil), base.Transforms...)
			mutated.DomainChecks = append([]DomainCheck(nil), base.DomainChecks...)
			mutated.TensorSummaries = append([]TensorSummary(nil), base.TensorSummaries...)
			tc.mutot(&mutated)
			if mutated.Digest() == base.Digest() {
				t.Errorf("%s did not move the digest (%s); the artifact would publish under a stale address",
					tc.name, base.Digest())
			}
		})
	}
}

func TestSummarizeTransformedTensorDetectsPermutationAndNonFinite(t *testing.T) {
	vals := []float32{-1, -2, -3, -4}
	permuted := []float32{-3, -4, -1, -2}

	a := SummarizeTransformedTensor("linear_attn.A_log", testSSMATransform, []int{2, 2}, vals)
	b := SummarizeTransformedTensor("linear_attn.A_log", testSSMATransform, []int{2, 2}, permuted)
	if a.Hash == b.Hash {
		t.Error("a permutation of the same values must change the hash (the deinterleave class)")
	}
	if a.Min != "-4" || a.Max != "-1" {
		t.Errorf("min/max = %q/%q, want -4/-1", a.Min, a.Max)
	}
	if !a.Finite || a.FirstNonFinite != -1 {
		t.Errorf("clean tensor reported non-finite: finite=%t first=%d", a.Finite, a.FirstNonFinite)
	}

	bad := SummarizeTransformedTensor("linear_attn.A_log", testSSMATransform, []int{4},
		[]float32{-1, float32(math.NaN()), -3, float32(math.Inf(1))})
	if bad.Finite {
		t.Error("a tensor containing NaN must report Finite=false")
	}
	if bad.FirstNonFinite != 1 {
		t.Errorf("FirstNonFinite = %d, want 1", bad.FirstNonFinite)
	}
	if bad.Min != "-3" || bad.Max != "-1" {
		t.Errorf("min/max over the finite elements = %q/%q, want -3/-1", bad.Min, bad.Max)
	}

	lead := SummarizeTransformedTensor("linear_attn.A_log", testSSMATransform, []int{3},
		[]float32{float32(math.NaN()), 1, 2})
	if lead.Min != "1" || lead.Max != "2" {
		t.Errorf("leading-NaN min/max = %q/%q, want 1/2", lead.Min, lead.Max)
	}

	none := SummarizeTransformedTensor("linear_attn.A_log", testSSMATransform, []int{2},
		[]float32{float32(math.NaN()), float32(math.Inf(-1))})
	if none.Min != "" || none.Max != "" {
		t.Errorf("all-non-finite min/max = %q/%q, want empty", none.Min, none.Max)
	}
	if none.Finite || none.FirstNonFinite != 0 {
		t.Errorf("all-non-finite summary = finite:%t first:%d, want false/0", none.Finite, none.FirstNonFinite)
	}

	empty := SummarizeTransformedTensor("linear_attn.A_log", testSSMATransform, []int{0}, nil)
	if empty.Min != "" || empty.Max != "" || !empty.Finite || empty.FirstNonFinite != -1 || empty.Values != 0 {
		t.Errorf("empty tensor summary = %+v, want empty range, finite, first=-1, values=0", empty)
	}
}

func TestSourceDomainRefusalNamesAllFourFacts(t *testing.T) {
	vals := []float32{-1, -2, -3, -4, -5, 0.75, -7}
	err := CheckSourceDomain("blk.13.ssm_a", testSSMATransform, NegativeDecayDomain, vals, IsNegativeDecay)
	if err == nil {
		t.Fatal("a non-negative decay value must be refused")
	}
	var sde *SourceDomainError
	if !errors.As(err, &sde) {
		t.Fatalf("refusal must be a *SourceDomainError, got %T", err)
	}
	if sde.Tensor != "blk.13.ssm_a" {
		t.Errorf("tensor = %q, want blk.13.ssm_a", sde.Tensor)
	}
	if sde.Transform != testSSMATransform {
		t.Errorf("transform = %q, want %q", sde.Transform, testSSMATransform)
	}
	if sde.Index != 5 {
		t.Errorf("index = %d, want 5 (the FIRST violation)", sde.Index)
	}
	if sde.ExpectedDomain != NegativeDecayDomain {
		t.Errorf("expected domain = %q, want %q", sde.ExpectedDomain, NegativeDecayDomain)
	}

	for _, rendering := range []struct {
		name string
		text string
	}{{"Error", sde.Error()}, {"Evidence", sde.Evidence()}} {
		for _, want := range []string{"blk.13.ssm_a", testSSMATransform, "5", NegativeDecayDomain} {
			if !strings.Contains(rendering.text, want) {
				t.Errorf("%s() = %q, missing required fact %q", rendering.name, rendering.text, want)
			}
		}
	}
	if !strings.Contains(sde.Error(), "0.75") {
		t.Errorf("Error() must show the operator the offending value, got %q", sde.Error())
	}
	if strings.Contains(sde.Evidence(), "0.75") {
		t.Errorf("Evidence() is publish-safe and must NOT carry the weight value, got %q", sde.Evidence())
	}

	if err := CheckSourceDomain("blk.0.ssm_a", testSSMATransform, NegativeDecayDomain,
		[]float32{-1, -2, -3}, IsNegativeDecay); err != nil {
		t.Errorf("an in-domain tensor must pass, got %v", err)
	}
	if err := CheckSourceDomain("blk.0.ssm_a", testSSMATransform, NegativeDecayDomain,
		[]float32{-1, float32(math.NaN())}, IsNegativeDecay); err == nil {
		t.Error("a NaN decay value must be refused")
	}
}

func TestDiffLoadProvenanceRoutesEachDeltaToItsInvestigation(t *testing.T) {
	base := completeProvenance(t)

	if d := DiffLoadProvenance(base, base); len(d) != 0 {
		t.Errorf("identical artifacts must diff empty, got %v", d)
	}

	for _, tc := range []struct {
		name  string
		field string
		area  InvestigationArea
		mutot func(*LoadProvenance)
	}{
		{"different model file", "model_digest", AreaModelBytes,
			func(p *LoadProvenance) { p.ModelDigest = "sha256:" + strings.Repeat("ef", 32) }},
		{"different container version", "gguf_version", AreaModelBytes,
			func(p *LoadProvenance) { p.GGUFVersion = 2 }},
		{"different loader revision", "loader_rev", AreaLoader,
			func(p *LoadProvenance) { p.LoaderRev = "deadbeef" }},
		{"transform ran on fewer layers", "transforms." + testSSMATransform + "/ssm_a", AreaLoader,
			func(p *LoadProvenance) { p.Transforms = FoldTransformRecords(qwen36SSMAObservations([]int{0, 1})) }},
		{"different quantization", "quant", AreaQuant,
			func(p *LoadProvenance) { p.Quant = "Q8_0" }},
		{"different forward path", "forward_path", AreaForward,
			func(p *LoadProvenance) { p.ForwardPath = ForwardAttnSeqGQA }},
	} {
		t.Run(tc.name, func(t *testing.T) {
			other := base
			other.Transforms = append([]TransformRecord(nil), base.Transforms...)
			other.DomainChecks = append([]DomainCheck(nil), base.DomainChecks...)
			other.TensorSummaries = append([]TensorSummary(nil), base.TensorSummaries...)
			tc.mutot(&other)

			deltas := DiffLoadProvenance(base, other)
			if len(deltas) == 0 {
				t.Fatalf("%s produced no delta", tc.name)
			}
			var found *ProvenanceDelta
			for i := range deltas {
				if deltas[i].Field == tc.field {
					found = &deltas[i]
					break
				}
			}
			if found == nil {
				t.Fatalf("no delta for field %q; got %v", tc.field, deltas)
			}
			if found.Area != tc.area {
				t.Errorf("%s routed to %q, want %q — an operator would investigate the wrong subsystem",
					tc.field, found.Area, tc.area)
			}
			if !strings.Contains(found.String(), string(tc.area)) {
				t.Errorf("delta line %q must name the investigation area", found.String())
			}
		})
	}

	gone := base
	gone.Transforms = nil
	deltas := DiffLoadProvenance(base, gone)
	var sawVanished bool
	for _, d := range deltas {
		if strings.HasPrefix(d.Field, "transforms.") && d.B == "" && d.A != "" {
			sawVanished, _ = true, d
			if d.Area != AreaLoader {
				t.Errorf("a vanished transform must route to %q, got %q", AreaLoader, d.Area)
			}
		}
	}
	if !sawVanished {
		t.Errorf("a transform disappearing between runs must produce a delta, got %v", deltas)
	}

	mixed := base
	mixed.ModelDigest = "sha256:" + strings.Repeat("ef", 32)
	mixed.Quant = "Q8_0"
	mixed.ForwardPath = ForwardAttnSeqGQA
	got := DiffLoadProvenance(base, mixed)
	if len(got) == 0 || got[0].Area != AreaModelBytes {
		t.Errorf("model-bytes deltas must be reported first, got %v", got)
	}
}

func TestProvenanceArtifactLeaksNoWeightsOrPaths(t *testing.T) {
	const interiorA, interiorB = -0.31415927, -0.27182817
	vals := []float32{-9.75, interiorA, interiorB, -0.015625}

	p := completeProvenance(t)
	p.TensorSummaries = []TensorSummary{
		SummarizeTransformedTensor("model.layers.0.linear_attn.A_log", testSSMATransform, []int{4}, vals),
	}

	encoded := string(p.JSON())
	for _, leak := range []string{
		formatF32(interiorA), formatF32(interiorB),
		"0.31415927", "0.27182817",
	} {
		if strings.Contains(encoded, leak) {
			t.Errorf("artifact leaked an interior weight value %q:\n%s", leak, encoded)
		}
	}

	s := p.Normalize().TensorSummaries[0]
	if s.Values != len(vals) || len(s.Shape) != 1 || s.Shape[0] != 4 {
		t.Errorf("summary lost the shape/count: %+v", s)
	}
	if !strings.HasPrefix(s.Hash, "sha256:") {
		t.Errorf("summary hash = %q, want a sha256: one-way digest", s.Hash)
	}

	var back LoadProvenance
	if err := json.Unmarshal(p.JSON(), &back); err != nil {
		t.Fatalf("artifact must round-trip as JSON: %v", err)
	}
	if back.Schema != LoadProvenanceSchema {
		t.Errorf("schema = %q, want %q", back.Schema, LoadProvenanceSchema)
	}
	if back.Digest() != p.Digest() {
		t.Errorf("digest did not survive a JSON round-trip: %s -> %s", p.Digest(), back.Digest())
	}
}

func TestProvenanceValidateIsFailClosed(t *testing.T) {
	for _, tc := range []struct {
		name  string
		mutot func(*LoadProvenance)
	}{
		{"no model digest", func(p *LoadProvenance) { p.ModelDigest = "" }},
		{"no model size", func(p *LoadProvenance) { p.ModelBytes = 0 }},
		{"no gguf arch", func(p *LoadProvenance) { p.GGUFArch = "" }},
		{"no gguf version", func(p *LoadProvenance) { p.GGUFVersion = 0 }},
		{"no manifest digest", func(p *LoadProvenance) { p.ManifestDigest = "" }},
		{"no loader revision", func(p *LoadProvenance) { p.LoaderRev = "" }},
		{"no quant", func(p *LoadProvenance) { p.Quant = "" }},
		{"no forward path", func(p *LoadProvenance) { p.ForwardPath = "" }},
		{"transform with no id", func(p *LoadProvenance) {
			p.Transforms = []TransformRecord{{External: "ssm_a", Canonical: "linear_attn.A_log"}}
		}},
		{"transform recorded on no tensors", func(p *LoadProvenance) {
			p.Transforms = []TransformRecord{{
				ID: testSSMATransform, External: "ssm_a", Canonical: "linear_attn.A_log",
				SourceDomain: NegativeDecayDomain, CanonicalDomain: "A_log", Tensors: 0,
			}}
		}},
		{"rejection with no evidence", func(p *LoadProvenance) { p.DomainChecks[0].Rejected = 3 }},
	} {
		t.Run(tc.name, func(t *testing.T) {
			p := completeProvenance(t)
			p.Transforms = append([]TransformRecord(nil), p.Transforms...)
			p.DomainChecks = append([]DomainCheck(nil), p.DomainChecks...)
			tc.mutot(&p)
			if err := p.Validate(); err == nil {
				t.Errorf("%s must be refused, Validate returned nil", tc.name)
			}
		})
	}
}
