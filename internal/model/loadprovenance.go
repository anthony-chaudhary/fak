package model

import (
	"crypto/sha256"
	"encoding/binary"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"math"
	"sort"
	"strconv"
	"strings"
)

const LoadProvenanceSchema = "fak-model-load-provenance/1"

const NegativeDecayDomain = "finite, strictly negative -exp(A_log)"

type InvestigationArea string

const (
	AreaModelBytes InvestigationArea = "model-bytes"
	AreaLoader     InvestigationArea = "loader"
	AreaQuant      InvestigationArea = "quant"
	AreaForward    InvestigationArea = "forward"
)

type TransformObservation struct {
	Tensor string
	// Transform is the named transform id ("+"-joined if composite).
	Transform string
	// External / Canonical are the contract's layer-stripped tensor names.
	External  string
	Canonical string
	// SourceDomain / CanonicalDomain are the contract's semantic domains.
	SourceDomain    string
	CanonicalDomain string
	// Lossless / Invertible mirror the contract's value-preservation claims.
	Lossless        bool
	Invertible      bool
	DomainValidated bool
}

type TransformRecord struct {
	ID              string `json:"id"`
	External        string `json:"external"`
	Canonical       string `json:"canonical"`
	SourceDomain    string `json:"source_domain"`
	CanonicalDomain string `json:"canonical_domain"`
	Tensors         int    `json:"tensors"`
	Layers          int    `json:"layers"`
	Lossless        bool   `json:"lossless"`
	Invertible      bool   `json:"invertible"`
	DomainValidated bool   `json:"domain_validated"`
}

type TensorSummary struct {
	Canonical      string `json:"canonical"`
	Transform      string `json:"transform"`
	Shape          []int  `json:"shape"`
	Values         int    `json:"values"`
	Finite         bool   `json:"finite"`
	FirstNonFinite int    `json:"first_non_finite"`
	Min            string `json:"min"`
	Max            string `json:"max"`
	Hash           string `json:"hash"`
}

type DomainCheck struct {
	Transform      string `json:"transform"`
	ExpectedDomain string `json:"expected_domain"`
	Tensors        int    `json:"tensors"`
	Rejected       int    `json:"rejected"`
	FirstFailure   string `json:"first_failure,omitempty"`
}

type LoadProvenance struct {
	Schema string `json:"schema"`

	// The artifact identity: what was loaded.
	ModelDigest string `json:"model_digest"` // "sha256:<hex>" over the model file bytes
	ModelBytes  int64  `json:"model_bytes"`
	GGUFArch    string `json:"gguf_arch"`    // header general.architecture, canonicalized
	GGUFVersion uint32 `json:"gguf_version"` // GGUF container version

	// The loader identity: what interpreted it.
	ManifestDigest string `json:"manifest_digest"` // canonical shape-first manifest digest (#3251)
	LoaderRev      string `json:"loader_rev"`      // loader/canonicalizer version or commit

	// The runtime selection the load implies.
	Quant       string          `json:"quant"`
	ForwardPath ForwardPathKind `json:"forward_path"`

	// The loader semantics themselves.
	Transforms      []TransformRecord `json:"transforms"`
	DomainChecks    []DomainCheck     `json:"domain_checks"`
	TensorSummaries []TensorSummary   `json:"tensor_summaries"`
}

type SourceDomainError struct {
	Tensor         string
	Transform      string
	Index          int
	Value          float32
	ExpectedDomain string
}

// Error renders the operator-facing message, including the offending value.
func (e *SourceDomainError) Error() string {
	return fmt.Sprintf("model: tensor %s element %d = %g violates transform %s source domain (want %s)",
		e.Tensor, e.Index, e.Value, e.Transform, e.ExpectedDomain)
}

func (e *SourceDomainError) Evidence() string {
	return fmt.Sprintf("tensor %s element %d violates transform %s source domain (want %s)",
		e.Tensor, e.Index, e.Transform, e.ExpectedDomain)
}

func CheckSourceDomain(tensor, transform, expectedDomain string, vals []float32, inDomain func(float32) bool) error {
	if inDomain == nil {
		return nil
	}
	for i, v := range vals {
		if inDomain(v) {
			continue
		}
		return &SourceDomainError{
			Tensor: tensor, Transform: transform,
			Index: i, Value: v, ExpectedDomain: expectedDomain,
		}
	}
	return nil
}

func IsNegativeDecay(v float32) bool {
	return v < 0 && !math.IsInf(float64(v), -1)
}

func SummarizeTransformedTensor(canonical, transform string, shape []int, vals []float32) TensorSummary {
	s := TensorSummary{
		Canonical:      strings.TrimSpace(canonical),
		Transform:      strings.TrimSpace(transform),
		Shape:          append([]int(nil), shape...),
		Values:         len(vals),
		Finite:         true,
		FirstNonFinite: -1,
	}
	h := sha256.New()
	h.Write([]byte(s.Canonical))
	var word [8]byte
	for _, d := range s.Shape {
		binary.LittleEndian.PutUint64(word[:], uint64(int64(d)))
		h.Write(word[:])
	}
	var min, max float32
	var haveRange bool
	for i, v := range vals {
		binary.LittleEndian.PutUint32(word[:4], math.Float32bits(v))
		h.Write(word[:4])
		f := float64(v)
		if math.IsNaN(f) || math.IsInf(f, 0) {
			if s.Finite {
				s.Finite = false
				s.FirstNonFinite = i
			}
			continue
		}
		if !haveRange {
			min, max, haveRange = v, v, true
			continue
		}
		if v < min {
			min = v
		}
		if v > max {
			max = v
		}
	}
	if haveRange {
		s.Min = formatF32(min)
		s.Max = formatF32(max)
	}
	s.Hash = "sha256:" + hex.EncodeToString(h.Sum(nil))
	return s
}

func formatF32(v float32) string {
	return strconv.FormatFloat(float64(v), 'g', -1, 32)
}

func FoldTransformRecords(obs []TransformObservation) []TransformRecord {
	type key struct{ id, external, canonical string }
	order := make([]key, 0, len(obs))
	rec := make(map[key]*TransformRecord, len(obs))
	tensors := make(map[key]map[string]bool, len(obs))
	layers := make(map[key]map[int]bool, len(obs))
	for _, o := range obs {
		k := key{strings.TrimSpace(o.Transform), strings.TrimSpace(o.External), strings.TrimSpace(o.Canonical)}
		if k.id == "" {
			continue // an identity mapping is not provenance — it is the absence of it
		}
		r, seen := rec[k]
		if !seen {
			r = &TransformRecord{
				ID: k.id, External: k.external, Canonical: k.canonical,
				SourceDomain:    strings.TrimSpace(o.SourceDomain),
				CanonicalDomain: strings.TrimSpace(o.CanonicalDomain),
				Lossless:        o.Lossless,
				Invertible:      o.Invertible,
				DomainValidated: o.DomainValidated,
			}
			rec[k] = r
			tensors[k] = map[string]bool{}
			layers[k] = map[int]bool{}
			order = append(order, k)
		}
		name := strings.TrimSpace(o.Tensor)
		if name == "" || tensors[k][name] {
			continue
		}
		tensors[k][name] = true
		r.Tensors++
		if n, ok := provenanceLayerIndex(name); ok {
			layers[k][n] = true
		}
	}
	out := make([]TransformRecord, 0, len(order))
	for _, k := range order {
		r := *rec[k]
		r.Layers = len(layers[k])
		out = append(out, r)
	}
	sortTransformRecords(out)
	return out
}

func provenanceLayerIndex(tensor string) (int, bool) {
	for _, prefix := range []string{"blk.", "model.layers."} {
		if !strings.HasPrefix(tensor, prefix) {
			continue
		}
		rest := tensor[len(prefix):]
		dot := strings.IndexByte(rest, '.')
		if dot <= 0 {
			continue
		}
		n, err := strconv.Atoi(rest[:dot])
		if err != nil || n < 0 {
			continue
		}
		return n, true
	}
	return 0, false
}

func sortTransformRecords(rs []TransformRecord) {
	sort.SliceStable(rs, func(i, j int) bool {
		if rs[i].ID != rs[j].ID {
			return rs[i].ID < rs[j].ID
		}
		if rs[i].External != rs[j].External {
			return rs[i].External < rs[j].External
		}
		return rs[i].Canonical < rs[j].Canonical
	})
}

func (p LoadProvenance) Normalize() LoadProvenance {
	out := p
	out.Schema = LoadProvenanceSchema
	out.ModelDigest = strings.TrimSpace(p.ModelDigest)
	out.GGUFArch = strings.TrimSpace(p.GGUFArch)
	out.ManifestDigest = strings.TrimSpace(p.ManifestDigest)
	out.LoaderRev = strings.TrimSpace(p.LoaderRev)
	out.Quant = strings.TrimSpace(p.Quant)
	out.ForwardPath = ForwardPathKind(strings.TrimSpace(string(p.ForwardPath)))

	out.Transforms = append([]TransformRecord(nil), p.Transforms...)
	for i := range out.Transforms {
		r := &out.Transforms[i]
		r.ID = strings.TrimSpace(r.ID)
		r.External = strings.TrimSpace(r.External)
		r.Canonical = strings.TrimSpace(r.Canonical)
		r.SourceDomain = strings.TrimSpace(r.SourceDomain)
		r.CanonicalDomain = strings.TrimSpace(r.CanonicalDomain)
	}
	sortTransformRecords(out.Transforms)

	out.DomainChecks = append([]DomainCheck(nil), p.DomainChecks...)
	for i := range out.DomainChecks {
		c := &out.DomainChecks[i]
		c.Transform = strings.TrimSpace(c.Transform)
		c.ExpectedDomain = strings.TrimSpace(c.ExpectedDomain)
		c.FirstFailure = strings.TrimSpace(c.FirstFailure)
	}
	sort.SliceStable(out.DomainChecks, func(i, j int) bool {
		return out.DomainChecks[i].Transform < out.DomainChecks[j].Transform
	})

	out.TensorSummaries = append([]TensorSummary(nil), p.TensorSummaries...)
	for i := range out.TensorSummaries {
		s := &out.TensorSummaries[i]
		s.Canonical = strings.TrimSpace(s.Canonical)
		s.Transform = strings.TrimSpace(s.Transform)
		s.Hash = strings.TrimSpace(s.Hash)
	}
	sort.SliceStable(out.TensorSummaries, func(i, j int) bool {
		if out.TensorSummaries[i].Canonical != out.TensorSummaries[j].Canonical {
			return out.TensorSummaries[i].Canonical < out.TensorSummaries[j].Canonical
		}
		return out.TensorSummaries[i].Transform < out.TensorSummaries[j].Transform
	})
	return out
}

func (p LoadProvenance) canonicalBytes() []byte {
	b, err := json.Marshal(p.Normalize())
	if err != nil {
		return []byte(`{"schema":"` + LoadProvenanceSchema + `","error":"marshal"}`)
	}
	return b
}

func (p LoadProvenance) Digest() string {
	sum := sha256.Sum256(p.canonicalBytes())
	return "sha256:" + hex.EncodeToString(sum[:])
}

func (p LoadProvenance) JSON() []byte {
	b, err := json.MarshalIndent(p.Normalize(), "", "  ")
	if err != nil {
		return p.canonicalBytes()
	}
	return b
}

func (p LoadProvenance) Validate() error {
	n := p.Normalize()
	switch {
	case n.ModelDigest == "":
		return fmt.Errorf("load provenance: missing model_digest")
	case n.ModelBytes <= 0:
		return fmt.Errorf("load provenance: model_bytes must be positive, got %d", n.ModelBytes)
	case n.GGUFArch == "":
		return fmt.Errorf("load provenance: missing gguf_arch")
	case n.GGUFVersion == 0:
		return fmt.Errorf("load provenance: missing gguf_version")
	case n.ManifestDigest == "":
		return fmt.Errorf("load provenance: missing manifest_digest")
	case n.LoaderRev == "":
		return fmt.Errorf("load provenance: missing loader_rev")
	case n.Quant == "":
		return fmt.Errorf("load provenance: missing quant")
	case n.ForwardPath == "":
		return fmt.Errorf("load provenance: missing forward_path")
	}
	for _, r := range n.Transforms {
		switch {
		case r.ID == "":
			return fmt.Errorf("load provenance: transform record with no id")
		case r.External == "" || r.Canonical == "":
			return fmt.Errorf("load provenance: transform %s missing external/canonical names", r.ID)
		case r.SourceDomain == "" || r.CanonicalDomain == "":
			return fmt.Errorf("load provenance: transform %s missing source/canonical domain", r.ID)
		case r.Tensors <= 0:
			return fmt.Errorf("load provenance: transform %s recorded on %d tensors", r.ID, r.Tensors)
		}
	}
	for _, c := range n.DomainChecks {
		if c.Transform == "" {
			return fmt.Errorf("load provenance: domain check with no transform")
		}
		if c.ExpectedDomain == "" {
			return fmt.Errorf("load provenance: domain check %s missing expected domain", c.Transform)
		}
		if c.Rejected > 0 && c.FirstFailure == "" {
			return fmt.Errorf("load provenance: domain check %s rejected %d values with no evidence", c.Transform, c.Rejected)
		}
	}
	return nil
}

func (p LoadProvenance) TransformTensors(id string) (tensors, layers int, ok bool) {
	id = strings.TrimSpace(id)
	if id == "" {
		return 0, 0, false
	}
	for _, r := range p.Normalize().Transforms {
		if !transformIDMatches(r.ID, id) {
			continue
		}
		tensors += r.Tensors
		if r.Layers > layers {
			layers = r.Layers
		}
		ok = true
	}
	return tensors, layers, ok
}

func transformIDMatches(recorded, want string) bool {
	if recorded == want {
		return true
	}
	for _, part := range strings.Split(recorded, "+") {
		if part == want {
			return true
		}
	}
	return false
}

type ProvenanceDelta struct {
	Field string            `json:"field"`
	A     string            `json:"a"`
	B     string            `json:"b"`
	Area  InvestigationArea `json:"area"`
}

func (d ProvenanceDelta) String() string {
	return fmt.Sprintf("%s: %q -> %q [investigate %s]", d.Field, d.A, d.B, d.Area)
}

func DiffLoadProvenance(a, b LoadProvenance) []ProvenanceDelta {
	na, nb := a.Normalize(), b.Normalize()
	var out []ProvenanceDelta
	add := func(field, x, y string, area InvestigationArea) {
		if x != y {
			out = append(out, ProvenanceDelta{Field: field, A: x, B: y, Area: area})
		}
	}

	// 1. Identity of the loaded artifact.
	add("model_digest", na.ModelDigest, nb.ModelDigest, AreaModelBytes)
	add("model_bytes", strconv.FormatInt(na.ModelBytes, 10), strconv.FormatInt(nb.ModelBytes, 10), AreaModelBytes)
	add("gguf_version", strconv.FormatUint(uint64(na.GGUFVersion), 10), strconv.FormatUint(uint64(nb.GGUFVersion), 10), AreaModelBytes)
	add("manifest_digest", na.ManifestDigest, nb.ManifestDigest, AreaModelBytes)

	// 2. Loader semantics.
	add("gguf_arch", na.GGUFArch, nb.GGUFArch, AreaLoader)
	add("loader_rev", na.LoaderRev, nb.LoaderRev, AreaLoader)
	for _, k := range unionKeys(transformKeys(na.Transforms), transformKeys(nb.Transforms)) {
		add("transforms."+k, transformReading(na.Transforms, k), transformReading(nb.Transforms, k), AreaLoader)
	}
	for _, k := range unionKeys(domainKeys(na.DomainChecks), domainKeys(nb.DomainChecks)) {
		add("domain_checks."+k, domainReading(na.DomainChecks, k), domainReading(nb.DomainChecks, k), AreaLoader)
	}
	for _, k := range unionKeys(summaryKeys(na.TensorSummaries), summaryKeys(nb.TensorSummaries)) {
		add("tensor_summaries."+k, summaryReading(na.TensorSummaries, k), summaryReading(nb.TensorSummaries, k), AreaLoader)
	}

	// 3. Quantization, then 4. forward-path selection.
	add("quant", na.Quant, nb.Quant, AreaQuant)
	add("forward_path", string(na.ForwardPath), string(nb.ForwardPath), AreaForward)
	return out
}

func unionKeys(a, b []string) []string {
	seen := make(map[string]bool, len(a)+len(b))
	out := make([]string, 0, len(a)+len(b))
	for _, k := range append(append([]string(nil), a...), b...) {
		if seen[k] {
			continue
		}
		seen[k] = true
		out = append(out, k)
	}
	sort.Strings(out)
	return out
}

func transformKeys(rs []TransformRecord) []string {
	out := make([]string, 0, len(rs))
	for _, r := range rs {
		out = append(out, r.ID+"/"+r.External)
	}
	return out
}

func transformReading(rs []TransformRecord, key string) string {
	for _, r := range rs {
		if r.ID+"/"+r.External != key {
			continue
		}
		return fmt.Sprintf("canonical=%s tensors=%d layers=%d lossless=%t invertible=%t domain_validated=%t",
			r.Canonical, r.Tensors, r.Layers, r.Lossless, r.Invertible, r.DomainValidated)
	}
	return ""
}

func domainKeys(cs []DomainCheck) []string {
	out := make([]string, 0, len(cs))
	for _, c := range cs {
		out = append(out, c.Transform)
	}
	return out
}

func domainReading(cs []DomainCheck, key string) string {
	for _, c := range cs {
		if c.Transform != key {
			continue
		}
		return fmt.Sprintf("tensors=%d rejected=%d expected=%s", c.Tensors, c.Rejected, c.ExpectedDomain)
	}
	return ""
}

func summaryKeys(ss []TensorSummary) []string {
	out := make([]string, 0, len(ss))
	for _, s := range ss {
		out = append(out, s.Canonical)
	}
	return out
}

func summaryReading(ss []TensorSummary, key string) string {
	for _, s := range ss {
		if s.Canonical != key {
			continue
		}
		return fmt.Sprintf("transform=%s shape=%v values=%d finite=%t min=%s max=%s hash=%s",
			s.Transform, s.Shape, s.Values, s.Finite, s.Min, s.Max, s.Hash)
	}
	return ""
}
