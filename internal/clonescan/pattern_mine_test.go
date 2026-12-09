package clonescan

import (
	"path/filepath"
	"strings"
	"testing"
)

func makeModelClone(prefix string) string {
	return `package model
func ` + prefix + `LayerNorm(` + prefix + `In []float32, ` + prefix + `Eps float32) []float32 {
	` + prefix + `Out := make([]float32, len(` + prefix + `In))
	var ` + prefix + `Sum float32
	for i := 0; i < len(` + prefix + `In); i++ {
		` + prefix + `Sum += ` + prefix + `In[i] * ` + prefix + `In[i]
	}
	` + prefix + `Scale := ` + prefix + `Sum + ` + prefix + `Eps
	for j := 0; j < len(` + prefix + `In); j++ {
		if ` + prefix + `Scale > 0 {
			` + prefix + `Out[j] = ` + prefix + `In[j] / ` + prefix + `Scale
		}
	}
	return ` + prefix + `Out
}
`
}

func makeRecordingTestClone(prefix string) string {
	return `package model
type ` + prefix + `RecordingBackend struct {
	ops   []string
	bytes int
}
func (b *` + prefix + `RecordingBackend) Dispatch(op string, size int) int {
	if size <= 0 {
		return 0
	}
	for k := 0; k < size; k++ {
		b.ops = append(b.ops, op)
		b.bytes += k*4 + 1
	}
	return b.bytes
}
`
}

func makeCLIPlumbingClone(prefix string) string {
	return `package main
import (
	"flag"
	"fmt"
	"io"
)
func run` + prefix + `(stdout, stderr io.Writer, args []string) int {
	fs := flag.NewFlagSet("` + prefix + `", flag.ContinueOnError)
	fs.SetOutput(stderr)
	asJSON := fs.Bool("json", false, "emit json")
	if err := fs.Parse(args); err != nil {
		return 2
	}
	if *asJSON {
		fmt.Fprintln(stdout, "{}")
		return 0
	}
	fmt.Fprintln(stdout, "ok")
	return 0
}
`
}

func makeBackendTwinClone(prefix string) string {
	return `package compute
func ` + prefix + `MatMulTile(` + prefix + `A, ` + prefix + `B, ` + prefix + `C []float32, n int) int {
	if n <= 0 || len(` + prefix + `A) < n*n {
		return -1
	}
	for row := 0; row < n; row++ {
		for col := 0; col < n; col++ {
			` + prefix + `C[row*n+col] += ` + prefix + `A[row*n+col] * ` + prefix + `B[col*n+row]
		}
	}
	return n * n
}
`
}

func TestMinePatternsDetectsRenamedModelBackendCLIAndTests(t *testing.T) {
	corpus := map[string]string{
		"internal/model/qwen35_norm.go":     makeModelClone("qwen35"),
		"internal/model/qwen38_norm.go":     makeModelClone("qwen38"),
		"internal/model/qwen39_norm.go":     makeModelClone("qwen39"),
		"internal/model/v41_attn_test.go":   makeRecordingTestClone("v41Attn"),
		"internal/model/v41_norm_test.go":   makeRecordingTestClone("v41Norm"),
		"internal/model/v41_mlp_test.go":    makeRecordingTestClone("v41Mlp"),
		"cmd/fak/alpha/main.go":             makeCLIPlumbingClone("Alpha"),
		"cmd/fak/beta/main.go":              makeCLIPlumbingClone("Beta"),
		"cmd/fak/gamma/main.go":             makeCLIPlumbingClone("Gamma"),
		"internal/compute/cuda_matmul.go":   makeBackendTwinClone("cuda"),
		"internal/compute/vulkan_matmul.go": makeBackendTwinClone("vulkan"),
		"internal/compute/metal_matmul.go":  makeBackendTwinClone("metal"),
		"internal/other/unique_helper.go":   "package other\nfunc Unique(x int) int { if x > 1 { return x + 2 }; return x }\n",
	}
	files := make([]string, 0, len(corpus))
	for k := range corpus {
		files = append(files, k)
	}
	read := func(p string) (string, bool) {
		s, ok := corpus[p]
		return s, ok
	}

	prodOnly := MinePatterns(files, read, MineOptions{IncludeTests: false, MinSupport: 3, Scope: "prod"})
	if prodOnly.Schema != PatternCatalogSchema || prodOnly.Scope != "prod" {
		t.Fatalf("unexpected catalog metadata: %+v", prodOnly)
	}
	catsProd := make(map[PatternCategory]LearnedPattern)
	for _, p := range prodOnly.Patterns {
		if !strings.HasPrefix(p.ID, "PAT-") || len(p.ID) != 12 {
			t.Fatalf("unexpected pattern ID format: %q", p.ID)
		}
		if p.Status != StatusObserved {
			t.Fatalf("expected OBSERVED status, got %q", p.Status)
		}
		if p.Support < 3 || p.TotalLOC <= 0 {
			t.Fatalf("unexpected metrics on %s: support=%d loc=%d", p.ID, p.Support, p.TotalLOC)
		}
		if len(p.WindowKeys) == 0 || len(p.WindowKeys) > maxPatternWindowKeys {
			t.Fatalf("window keys out of bounds on %s: %d", p.ID, len(p.WindowKeys))
		}
		if p.SampleLine == "" {
			t.Fatalf("expected non-empty SampleLine on %s", p.ID)
		}
		catsProd[p.Category] = p
	}
	if _, ok := catsProd[CategoryTestHarness]; ok {
		t.Fatal("did not expect test-harness pattern when IncludeTests=false")
	}
	for _, wantCat := range []PatternCategory{CategoryModelFamily, CategoryCLIPlumbing, CategoryBackendTwin} {
		if _, ok := catsProd[wantCat]; !ok {
			t.Fatalf("expected category %q in mined patterns, got %+v", wantCat, catsProd)
		}
	}

	withTests := MinePatterns(files, read, MineOptions{IncludeTests: true, MinSupport: 3, Scope: "all"})
	foundTest := false
	for _, p := range withTests.Patterns {
		if p.Category == CategoryTestHarness {
			foundTest = true
		}
	}
	if !foundTest {
		t.Fatalf("expected test-harness pattern when IncludeTests=true, got %+v", withTests.Patterns)
	}
	for i := 1; i < len(withTests.Patterns); i++ {
		prev := withTests.Patterns[i-1]
		cur := withTests.Patterns[i]
		if prev.Support*prev.TotalLOC < cur.Support*cur.TotalLOC {
			t.Fatalf("patterns not sorted by Support*TotalLOC desc: %d < %d", prev.Support*prev.TotalLOC, cur.Support*cur.TotalLOC)
		}
	}
}

func TestMergeCatalogPreservesCuratedAndRefreshesObserved(t *testing.T) {
	modelSrc := makeModelClone("qwen35")
	keys := make([]string, 0)
	for k := range StructuralCandidateKeys(modelSrc, StructuralOptions{}) {
		keys = append(keys, k)
	}
	pinned := keys[:1]

	existing := PatternCatalog{
		Schema: PatternCatalogSchema,
		Scope:  "old",
		Patterns: []LearnedPattern{
			{
				ID:            "PAT-11112222",
				SignatureHash: "11112222deadbeef",
				WindowKeys:    pinned,
				Category:      CategoryModelFamily,
				Status:        StatusRatcheted,
				Support:       2,
				TotalLOC:      20,
				CanonicalSeam: "internal/model/norm_seam.go",
				Remediation:   "use shared LayerNorm",
			},
			{
				ID:            "PAT-33334444",
				SignatureHash: "33334444deadbeef",
				WindowKeys:    []string{"pinned-key"},
				Category:      CategoryCLIPlumbing,
				Status:        StatusCanonicalized,
				Support:       4,
				TotalLOC:      40,
				CanonicalSeam: "internal/clikit",
				Remediation:   "use clikit.Dispatch",
			},
			{
				ID:            "PAT-staleobs",
				SignatureHash: "staleobs",
				WindowKeys:    []string{"stale-key"},
				Category:      CategoryProdClone,
				Status:        StatusObserved,
				Support:       3,
				TotalLOC:      30,
			},
		},
	}

	mined := PatternCatalog{
		Schema:      PatternCatalogSchema,
		GeneratedAt: "2026-12-07T00:00:00Z",
		Scope:       "new",
		Patterns: []LearnedPattern{
			{
				ID:            "PAT-11112222",
				SignatureHash: "11112222deadbeef",
				WindowKeys:    keys,
				Category:      CategoryModelFamily,
				Status:        StatusObserved,
				Support:       5,
				TotalLOC:      75,
				SampleLine:    "func qwen35LayerNorm",
				Sites:         []PatternSite{{File: "internal/model/qwen35_norm.go", StartLine: 2, EndLine: 15, Windows: 3}},
			},
			{
				ID:            "PAT-99990000",
				SignatureHash: "99990000cafebabe",
				WindowKeys:    []string{"new-key"},
				Category:      CategoryBackendTwin,
				Status:        StatusObserved,
				Support:       3,
				TotalLOC:      36,
			},
		},
	}

	merged := MergeCatalog(existing, mined)
	if merged.Scope != "new" || merged.GeneratedAt != "2026-12-07T00:00:00Z" {
		t.Fatalf("unexpected merged header: %+v", merged)
	}
	byID := make(map[string]LearnedPattern)
	for _, p := range merged.Patterns {
		byID[p.ID] = p
	}
	if _, ok := byID["PAT-staleobs"]; ok {
		t.Fatal("stale OBSERVED pattern should be pruned during merge")
	}
	ratcheted, ok := byID["PAT-11112222"]
	if !ok {
		t.Fatal("missing RATCHETED pattern after merge")
	}
	if ratcheted.Status != StatusRatcheted || ratcheted.CanonicalSeam != "internal/model/norm_seam.go" || ratcheted.Remediation != "use shared LayerNorm" {
		t.Fatalf("curated fields lost: %+v", ratcheted)
	}
	if len(ratcheted.WindowKeys) != 1 || ratcheted.WindowKeys[0] != pinned[0] {
		t.Fatalf("expected pinned WindowKeys preserved, got %+v", ratcheted.WindowKeys)
	}
	if ratcheted.Support != 5 || ratcheted.TotalLOC != 75 || len(ratcheted.Sites) != 1 {
		t.Fatalf("expected metrics refreshed from mined, got %+v", ratcheted)
	}
	if _, ok := byID["PAT-33334444"]; !ok {
		t.Fatal("CANONICALIZED pattern missing from smaller-scope merge")
	}
	if _, ok := byID["PAT-99990000"]; !ok {
		t.Fatal("new OBSERVED pattern missing from merge")
	}
}

func TestMatchAgainstCatalogRankingAndCanonicalSeamExclusion(t *testing.T) {
	modelSrc := makeModelClone("qwen40")
	cliSrc := makeCLIPlumbingClone("Delta")
	modelKeys := make([]string, 0)
	for k := range StructuralCandidateKeys(modelSrc, StructuralOptions{}) {
		modelKeys = append(modelKeys, k)
	}
	cliKeys := make([]string, 0)
	for k := range StructuralCandidateKeys(cliSrc, StructuralOptions{}) {
		cliKeys = append(cliKeys, k)
	}

	catalog := PatternCatalog{
		Schema: PatternCatalogSchema,
		Patterns: []LearnedPattern{
			{
				ID:            "PAT-obs-cli",
				WindowKeys:    cliKeys,
				Category:      CategoryCLIPlumbing,
				Status:        StatusObserved,
				Support:       6,
				CanonicalSeam: "internal/clikit",
				Remediation:   "use clikit.Dispatch",
			},
			{
				ID:            "PAT-rat-model",
				WindowKeys:    modelKeys[:1],
				Category:      CategoryModelFamily,
				Status:        StatusRatcheted,
				Support:       4,
				CanonicalSeam: "internal/model/norm_seam.go",
				Remediation:   "use shared LayerNorm",
			},
		},
	}

	combined := modelSrc + "\n" + cliSrc
	hits := MatchAgainstCatalog(combined, "cmd/fak/new/main.go", catalog)
	if len(hits) != 2 {
		t.Fatalf("expected 2 hits, got %d: %+v", len(hits), hits)
	}
	if hits[0].PatternID != "PAT-rat-model" || hits[0].Status != StatusRatcheted {
		t.Fatalf("expected RATCHETED hit first even with fewer windows, got %+v", hits)
	}

	seamHits := MatchAgainstCatalog(combined, "internal/clikit/clikit.go", catalog)
	for _, h := range seamHits {
		if h.PatternID == "PAT-obs-cli" {
			t.Fatalf("expected CanonicalSeam package path to exclude self, got %+v", seamHits)
		}
	}

	fileSeamHits := MatchAgainstCatalog(combined, "internal/model/norm_seam.go", catalog)
	for _, h := range fileSeamHits {
		if h.PatternID == "PAT-rat-model" {
			t.Fatalf("expected CanonicalSeam file path to exclude self, got %+v", fileSeamHits)
		}
	}

	none := MatchAgainstCatalog("package x\nfunc tiny(a int) int { return a + 1 }\n", "", catalog)
	if len(none) != 0 {
		t.Fatalf("expected 0 hits for unrelated tiny code, got %+v", none)
	}
}

func TestLoadSaveCatalogRoundTrip(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "nested", "catalog.json")
	in := PatternCatalog{
		GeneratedAt: "2026-12-07T00:00:00Z",
		Scope:       "unit",
		Patterns: []LearnedPattern{
			{
				ID:            "PAT-abcd1234",
				SignatureHash: "abcd1234",
				WindowKeys:    []string{"k1", "k2"},
				Category:      CategoryProdClone,
				Status:        StatusCanonicalized,
				Support:       3,
				TotalLOC:      30,
				CanonicalSeam: "internal/shared/seam.go",
				Remediation:   "call shared.Helper",
				Sites:         []PatternSite{{File: "a.go", StartLine: 1, EndLine: 10, Windows: 2}},
			},
		},
	}
	if err := SaveCatalog(path, in); err != nil {
		t.Fatalf("SaveCatalog failed: %v", err)
	}
	out, err := LoadCatalog(path)
	if err != nil {
		t.Fatalf("LoadCatalog failed: %v", err)
	}
	if out.Schema != PatternCatalogSchema || out.Scope != "unit" || len(out.Patterns) != 1 {
		t.Fatalf("unexpected loaded catalog: %+v", out)
	}
	if out.Patterns[0].ID != "PAT-abcd1234" || out.Patterns[0].Status != StatusCanonicalized {
		t.Fatalf("unexpected pattern round-trip: %+v", out.Patterns[0])
	}

	in.Scope = "updated"
	in.Patterns = nil
	if err := SaveCatalog(path, in); err != nil {
		t.Fatalf("SaveCatalog overwrite failed: %v", err)
	}
	out2, err := LoadCatalog(path)
	if err != nil {
		t.Fatalf("LoadCatalog after overwrite failed: %v", err)
	}
	if out2.Scope != "updated" || len(out2.Patterns) != 0 {
		t.Fatalf("unexpected overwritten catalog: %+v", out2)
	}
}
