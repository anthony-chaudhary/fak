package modelreg

import (
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/hfhub"
	"github.com/anthony-chaudhary/fak/internal/macfit"
)

// withCacheRoot points FAK_MODELS_DIR at a temp dir for the duration of a test, so
// Load reads a controlled registry.json and cache tree instead of the real user cache.
func withCacheRoot(t *testing.T) string {
	t.Helper()
	dir := t.TempDir()
	t.Setenv("FAK_MODELS_DIR", dir)
	return dir
}

func TestResolveHFURIPassesThrough(t *testing.T) {
	withCacheRoot(t)
	const uri = "hf://owner/repo/model.gguf"
	got, expanded := Resolve(uri)
	if got != uri || expanded {
		t.Fatalf("Resolve(%q) = (%q, %v); want (%q, false)", uri, got, expanded, uri)
	}
}

func TestResolveLocalPathPassesThrough(t *testing.T) {
	withCacheRoot(t)
	f := filepath.Join(t.TempDir(), "local.gguf")
	if err := os.WriteFile(f, []byte("x"), 0o644); err != nil {
		t.Fatal(err)
	}
	got, expanded := Resolve(f)
	if got != f || expanded {
		t.Fatalf("Resolve(localpath) = (%q, %v); want (%q, false)", got, expanded, f)
	}
}

func TestResolveEmbeddedAlias(t *testing.T) {
	withCacheRoot(t)
	got, expanded := Resolve("smollm2")
	if !expanded {
		t.Fatalf("Resolve(smollm2) did not expand; got %q", got)
	}
	if want := Catalog["smollm2"]; got != want {
		t.Fatalf("Resolve(smollm2) = %q; want embedded target %q", got, want)
	}
}

func TestResolveGLM53FlashAliases(t *testing.T) {
	withCacheRoot(t)
	cases := []struct {
		alias string
		want  string
	}{
		{"glm-5.3-flash", "hf://zai-org/GLM-5.3-Flash@04c4e9e95c5da8862dced7e5056455116f83a7e0"},
		{"glm-5.3-flash:bf16", "hf://zai-org/GLM-5.3-Flash-BF16@f12e0fe1f6b2ea274c11a569582edfd99d993c5e"},
		{"glm53", "hf://zai-org/GLM-5.3-Flash@04c4e9e95c5da8862dced7e5056455116f83a7e0"},
	}

	for _, tc := range cases {
		t.Run(tc.alias, func(t *testing.T) {
			got, expanded := Resolve(tc.alias)
			if !expanded || got != tc.want {
				t.Fatalf("Resolve(%q) = (%q, %v); want (%q, true)", tc.alias, got, expanded, tc.want)
			}
		})
	}
}

func TestResolveQwen25HalfBForGuard(t *testing.T) {
	withCacheRoot(t)
	const want = "hf://Qwen/Qwen2.5-0.5B-Instruct-GGUF/qwen2.5-0.5b-instruct-q8_0.gguf"
	got, expanded := Resolve("qwen2.5:0.5b")
	if !expanded || got != want {
		t.Fatalf("Resolve(qwen2.5:0.5b) = (%q, %v); want (%q, true)", got, expanded, want)
	}
}

func TestResolveUnknownReturnedUnchanged(t *testing.T) {
	withCacheRoot(t)
	got, expanded := Resolve("definitely-not-a-known-name")
	if expanded || got != "definitely-not-a-known-name" {
		t.Fatalf("Resolve(unknown) = (%q, %v); want unchanged, false", got, expanded)
	}
}

func TestUserOverlayWinsOverEmbedded(t *testing.T) {
	dir := withCacheRoot(t)
	// Override the embedded "smollm2" with a user target.
	const userTarget = "hf://me/my-smollm/custom.gguf"
	writeRegistry(t, dir, map[string]string{"smollm2": userTarget, "mine": "hf://me/mine/m.gguf"})

	r, err := Load()
	if err != nil {
		t.Fatalf("Load: %v", err)
	}
	if got, _ := r.Resolve("smollm2"); got != userTarget {
		t.Errorf("user overlay did not win: Resolve(smollm2) = %q; want %q", got, userTarget)
	}
	if got, expanded := r.Resolve("mine"); !expanded || got != "hf://me/mine/m.gguf" {
		t.Errorf("user-only alias not resolved: (%q, %v)", got, expanded)
	}
	// Source annotation must reflect the override.
	for _, e := range r.Entries() {
		if e.Name == "smollm2" && e.Source != "user" {
			t.Errorf("overridden smollm2 Source = %q; want user", e.Source)
		}
	}
}

func TestMalformedRegistryIsAnErrorButResolveFallsBack(t *testing.T) {
	dir := withCacheRoot(t)
	if err := os.WriteFile(filepath.Join(dir, registryFileName), []byte("{not json"), 0o644); err != nil {
		t.Fatal(err)
	}
	if _, err := Load(); err == nil {
		t.Fatal("Load with malformed registry.json: want error, got nil")
	}
	// Package-level Resolve must still resolve embedded names despite the bad file.
	got, expanded := Resolve("smollm2")
	if !expanded || got != Catalog["smollm2"] {
		t.Fatalf("Resolve fallback after malformed file = (%q, %v); want embedded target", got, expanded)
	}
}

func TestEntriesReportsLocalCacheStatus(t *testing.T) {
	dir := withCacheRoot(t)
	// Place a file at the cache path the embedded smollm2 hf:// ref maps to.
	r, err := Load()
	if err != nil {
		t.Fatal(err)
	}
	var smol ListEntry
	for _, e := range r.Entries() {
		if e.Name == "smollm2" {
			smol = e
		}
	}
	if smol.Cached() {
		t.Fatal("smollm2 should not be cached in a fresh temp cache")
	}
	_ = dir // cache root is wired via FAK_MODELS_DIR; this asserts the not-cached default path
}

// TestCodingAliasesResolveAndAreFlagged covers the #1058 curation: each seeded
// Qwen2.5-Coder alias resolves to a concrete single-file hf:// GGUF, is flagged coding
// via IsCoding, and surfaces Coding=true in its Entries() row; a non-coder chat alias
// stays unflagged so the column actually discriminates.
func TestCodingAliasesResolveAndAreFlagged(t *testing.T) {
	withCacheRoot(t)
	coders := []string{"qwen2.5-coder:1.5b", "qwen2.5-coder:3b", "qwen2.5-coder:7b"}
	for _, name := range coders {
		got, expanded := Resolve(name)
		if !expanded {
			t.Errorf("Resolve(%q) did not expand; got %q", name, got)
		}
		if want := Catalog[name]; got != want || want == "" {
			t.Errorf("Resolve(%q) = %q; want embedded target %q", name, got, want)
		}
		if !IsCoding(name) {
			t.Errorf("IsCoding(%q) = false; want true", name)
		}
	}
	// A capable but non-coder chat alias must NOT be flagged coding.
	if IsCoding("qwen2.5:7b") {
		t.Error("IsCoding(qwen2.5:7b) = true; a non-coder chat model must not be flagged")
	}
	if IsCoding("definitely-not-a-known-name") {
		t.Error("IsCoding(unknown) = true; want false")
	}

	// The Entries() row carries the same flag for `fak ls`.
	r, err := Load()
	if err != nil {
		t.Fatal(err)
	}
	seen := map[string]bool{}
	for _, e := range r.Entries() {
		if IsCoding(e.Name) && !e.Coding {
			t.Errorf("Entries(): %q is coding but row Coding=false", e.Name)
		}
		if !IsCoding(e.Name) && e.Coding {
			t.Errorf("Entries(): %q is not coding but row Coding=true", e.Name)
		}
		seen[e.Name] = true
	}
	for _, name := range coders {
		if !seen[name] {
			t.Errorf("Entries() omitted coding alias %q", name)
		}
	}
}

// TestNarratorAliasFailsClosed pins the Qwen3.6 narrator contract after its
// downloadable source was independently witnessed returning HTTP 404.
func TestNarratorAliasFailsClosed(t *testing.T) {
	withCacheRoot(t)
	const alias = "qwen3.6-27b"
	got, expanded := Resolve(alias)
	if expanded || got != alias {
		t.Fatalf("Resolve(%q) = %q, %v; want unresolved alias", alias, got, expanded)
	}
	if IsCoding(alias) {
		t.Errorf("IsCoding(%q) = true; the narrator reasoning model must not be flagged coding", alias)
	}
}

// TestDefaultLocalCodingAliasIsACuratedCoder pins the no-name default: it must be one of
// the curated coding aliases and resolve to a concrete embedded target, so the
// one-command `fak guard --local`/`--gguf` path (epic #1056) has a known-good model with
// no user knowledge of aliases.
func TestDefaultLocalCodingAliasIsACuratedCoder(t *testing.T) {
	withCacheRoot(t)
	if !IsCoding(DefaultLocalCodingAlias) {
		t.Fatalf("DefaultLocalCodingAlias %q is not flagged coding", DefaultLocalCodingAlias)
	}
	got, expanded := Resolve(DefaultLocalCodingAlias)
	if !expanded || got == "" || got == DefaultLocalCodingAlias {
		t.Fatalf("Resolve(default %q) = (%q, %v); want a concrete expanded target",
			DefaultLocalCodingAlias, got, expanded)
	}
}

// TestUserOverlayKeepsEmbeddedCodingFlag asserts that overriding a coding alias's TARGET
// via registry.json does not strip its coding nature — IsCoding checks the embedded set,
// so the flag tracks the model's identity, not the (now user-pointed) weights.
func TestUserOverlayKeepsEmbeddedCodingFlag(t *testing.T) {
	dir := withCacheRoot(t)
	writeRegistry(t, dir, map[string]string{
		"qwen2.5-coder:3b": "hf://me/my-coder/custom.gguf",
	})
	r, err := Load()
	if err != nil {
		t.Fatal(err)
	}
	for _, e := range r.Entries() {
		if e.Name == "qwen2.5-coder:3b" {
			if e.Source != "user" {
				t.Errorf("overridden coder Source = %q; want user", e.Source)
			}
			if !e.Coding {
				t.Error("user override stripped the embedded coding flag; want kept")
			}
		}
	}
}

// TestResolveNormalizesDashesToColons covers #1115: a user naturally types
// "qwen2.5-1.5b" but the registry uses "qwen2.5:1.5b". The normalization step
// treats both forms as equivalent for lookup, accepting the more intuitive dash
// separator without breaking the canonical colon form.
func TestResolveNormalizesDashesToColons(t *testing.T) {
	withCacheRoot(t)

	cases := []struct {
		name string
		want string
	}{
		{"qwen2.5-0.5b", "qwen2.5:0.5b"},
		{"qwen2.5-1.5b", "qwen2.5:1.5b"},
		{"qwen2.5-7b", "qwen2.5:7b"},
		{"qwen2.5-coder-1.5b", "qwen2.5-coder:1.5b"},
		{"qwen2.5-coder-3b", "qwen2.5-coder:3b"},
		{"qwen2.5-coder-7b", "qwen2.5-coder:7b"},
		{"smollm2-135m", "smollm2:135m"},
	}

	for _, tc := range cases {
		got, expanded := Resolve(tc.name)
		if !expanded {
			t.Errorf("Resolve(%q) did not expand; got %q", tc.name, got)
			continue
		}
		if want := Catalog[tc.want]; got != want {
			t.Errorf("Resolve(%q) = %q; want embedded target for %q (which is %q)",
				tc.name, got, tc.want, want)
		}
	}
	// The canonical colon form must still work.
	got, expanded := Resolve("qwen2.5:1.5b")
	if !expanded || got != Catalog["qwen2.5:1.5b"] {
		t.Errorf("Resolve(qwen2.5:1.5b) = (%q, %v); want expanded to embedded target",
			got, expanded)
	}
}

func TestQwen36AliasFailsClosedWithExactStagingContract(t *testing.T) {
	if got, ok := Resolve("qwen3.6-27b"); ok || got != "qwen3.6-27b" {
		t.Fatalf("Resolve(qwen3.6-27b) = %q, %v; want unresolved alias", got, ok)
	}

	got, ok := Blocked(" QWEN3.6-27B ")
	if !ok {
		t.Fatal("qwen3.6-27b missing fail-closed contract")
	}
	if got.Filename != "Qwen3.6-27B-Q4_K_M.gguf" || got.Bytes != 16547398784 || got.SHA256 != "33625d8dc3a5dd8d88c324d47db58561b11f7072816287078bfe58b4c55782f9" {
		t.Fatalf("Blocked(qwen3.6-27b) = %+v; want exact pinned artifact", got)
	}
	if got.Reason == "" {
		t.Fatal("blocked source must explain why the registry refuses it")
	}
}

func writeRegistry(t *testing.T, dir string, m map[string]string) {
	t.Helper()
	data, err := json.Marshal(m)
	if err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, registryFileName), data, 0o644); err != nil {
		t.Fatal(err)
	}
}

func TestEmbeddedQwen38Aliases(t *testing.T) {
	want := map[string]string{
		"qwen38":              "hf://unsloth/Qwen3.8-27B-GGUF@f1bfb127c64f7072bdd2cad55f258b9c8b2910fe/Qwen3.8-27B-Q4_K_M.gguf",
		"qwen38:27b":          "hf://unsloth/Qwen3.8-27B-GGUF@f1bfb127c64f7072bdd2cad55f258b9c8b2910fe/Qwen3.8-27B-Q4_K_M.gguf",
		"qwen38:27b-q4":       "hf://unsloth/Qwen3.8-27B-GGUF@f1bfb127c64f7072bdd2cad55f258b9c8b2910fe/Qwen3.8-27B-Q4_K_M.gguf",
		"qwen38:27b-q4_k_m":   "hf://unsloth/Qwen3.8-27B-GGUF@f1bfb127c64f7072bdd2cad55f258b9c8b2910fe/Qwen3.8-27B-Q4_K_M.gguf",
		"qwen38:27b-q4km":     "hf://unsloth/Qwen3.8-27B-GGUF@f1bfb127c64f7072bdd2cad55f258b9c8b2910fe/Qwen3.8-27B-Q4_K_M.gguf",
		"qwen38:q4":           "hf://unsloth/Qwen3.8-27B-GGUF@f1bfb127c64f7072bdd2cad55f258b9c8b2910fe/Qwen3.8-27B-Q4_K_M.gguf",
		"qwen38:q4_k_m":       "hf://unsloth/Qwen3.8-27B-GGUF@f1bfb127c64f7072bdd2cad55f258b9c8b2910fe/Qwen3.8-27B-Q4_K_M.gguf",
		"qwen38:q4km":         "hf://unsloth/Qwen3.8-27B-GGUF@f1bfb127c64f7072bdd2cad55f258b9c8b2910fe/Qwen3.8-27B-Q4_K_M.gguf",
		"qwen38:27b-fp8":      "hf://Qwen/Qwen3.8-27B-FP8",
		"qwen38:27b-q2k":      "hf://unsloth/Qwen3.8-27B-GGUF@4ca720788d1e01f1bff70c033e0d0028fd02e502/Qwen3.8-27B-UD-Q2_K_XL.gguf",
		"qwen38:27b-ud-q2kxl": "hf://unsloth/Qwen3.8-27B-GGUF@4ca720788d1e01f1bff70c033e0d0028fd02e502/Qwen3.8-27B-UD-Q2_K_XL.gguf",
		"qwen38:70b":          qwen70BTierURI,
		"qwen38:70b-q4":       qwen70BTierURI,
		"qwen38:70b-q4_k_m":   qwen70BTierURI,
		"qwen38:70b-q4km":     qwen70BTierURI,
		"qwen38:70b-fp8":      "hf://Qwen/Qwen3.8-70B-FP8",
	}
	for alias, target := range want {
		t.Run(alias, func(t *testing.T) {
			if got := Catalog[alias]; got != target {
				t.Fatalf("Catalog[%q] = %q, want %q", alias, got, target)
			}
			if !IsCoding(alias) {
				t.Fatalf("Qwen3.8 alias %q must be marked coding-capable", alias)
			}
		})
	}
}

func TestQwen38IsFirstClassDefault(t *testing.T) {
	withCacheRoot(t)
	if DefaultAlias != "qwen38:27b" {
		t.Fatalf("DefaultAlias = %q, want qwen38:27b", DefaultAlias)
	}
	want := "hf://unsloth/Qwen3.8-27B-GGUF@f1bfb127c64f7072bdd2cad55f258b9c8b2910fe/Qwen3.8-27B-Q4_K_M.gguf"
	if got := DefaultRef(); got != want {
		t.Fatalf("DefaultRef() = %q, want %q", got, want)
	}
	got, expanded := Resolve("default")
	if !expanded || got != want {
		t.Fatalf("Resolve(default) = %q, %v; want %q, true", got, expanded, want)
	}
	if !IsCoding(DefaultAlias) {
		t.Fatal("default model must retain coding/tool capability")
	}
}

func TestFindLocalModelDiscoversModelInDefaultDirs(t *testing.T) {
	tempDir := t.TempDir()
	t.Setenv("FAK_MODELS_DIR", tempDir)

	// Create a model file in gguf subdirectory
	ggufDir := filepath.Join(tempDir, "gguf")
	if err := os.MkdirAll(ggufDir, 0o755); err != nil {
		t.Fatal(err)
	}
	modelFile := filepath.Join(ggufDir, "custom-test-model.gguf")
	if err := os.WriteFile(modelFile, []byte("GGUF mock content"), 0o644); err != nil {
		t.Fatal(err)
	}

	// Should be found by filename
	got, found := FindLocalModel("custom-test-model.gguf")
	if !found || got != modelFile {
		t.Fatalf("FindLocalModel(custom-test-model.gguf) = (%q, %v); want (%q, true)", got, found, modelFile)
	}

	// Should be found by bare name (without .gguf suffix)
	got, found = FindLocalModel("custom-test-model")
	if !found || got != modelFile {
		t.Fatalf("FindLocalModel(custom-test-model) = (%q, %v); want (%q, true)", got, found, modelFile)
	}

	// Resolve should also find it
	got, expanded := Resolve("custom-test-model")
	if !expanded || got != modelFile {
		t.Fatalf("Resolve(custom-test-model) = (%q, %v); want (%q, true)", got, expanded, modelFile)
	}
}

func TestModelReg70BAlias(t *testing.T) {
	withCacheRoot(t)
	const want70B = "hf://bartowski/Qwen2.5-72B-Instruct-GGUF@d43fd973131bce821f41e2df3c78c6fe15c5627a/Qwen2.5-72B-Instruct-Q4_K_M.gguf"

	aliases := []string{"qwen38:70b", "qwen38:70b-q4_k_m", "qwen3.8-70b-q4_k_m"}
	for _, alias := range aliases {
		t.Run("catalog_"+alias, func(t *testing.T) {
			got, exists := Catalog[alias]
			if !exists {
				t.Fatalf("Catalog[%q] missing, want registered", alias)
			}
			if got != want70B {
				t.Fatalf("Catalog[%q] = %q, want %q", alias, got, want70B)
			}
			if !IsCoding(alias) {
				t.Fatalf("IsCoding(%q) = false, want true", alias)
			}
		})

		t.Run("resolve_"+alias, func(t *testing.T) {
			got, expanded := Resolve(alias)
			if !expanded {
				t.Fatalf("Resolve(%q) did not expand", alias)
			}
			if got != want70B {
				t.Fatalf("Resolve(%q) = %q, want %q", alias, got, want70B)
			}
		})
	}

	// Regression: >=64 GiB auto-tier selection must resolve to a pinned immutable
	// public artifact, never the anonymous-inaccessible unsloth/Qwen3.8-70B-GGUF.
	t.Run("64GiB_tier_pinned_immutable", func(t *testing.T) {
		tier := macfit.SelectModelTier(64 * macfit.GiB)
		got, expanded := Resolve(tier.ModelID)
		if !expanded {
			t.Fatalf("Resolve(%q) did not expand", tier.ModelID)
		}
		if strings.Contains(got, "unsloth/Qwen3.8-70B-GGUF") {
			t.Fatalf("64 GiB tier resolved to anonymous-inaccessible %q", got)
		}
		ref, err := hfhub.ParseURI(got)
		if err != nil {
			t.Fatalf("ParseURI(%q): %v", got, err)
		}
		if len(ref.Revision) != 40 { //boundarylint:ignore CHANGE_DETECTOR_TEST git revision is a 40-hex SHA-1 width
			t.Fatalf("70B tier revision = %q, want 40-char immutable commit SHA", ref.Revision)
		}
		pin, ok := PinnedArtifact(got)
		if !ok {
			t.Fatalf("PinnedArtifact(%q) missing, want sha256+size pin", got)
		}
		if pin.SHA256 != "e4c8fad16946be8cf0bbf67eb8f4e18fc7415a5a6d2854b4cda453edb4082545" || pin.Bytes != 47415715488 {
			t.Fatalf("PinnedArtifact(%q) = %+v, want sha256 e4c8...2545 and 47415715488 bytes", got, pin)
		}
	})

	// Verify all standard tiers from macfit resolve to valid hf:// URIs in modelreg.
	for _, tier := range macfit.StandardTiers {
		t.Run("macfit_tier_"+tier.Name, func(t *testing.T) {
			got, expanded := Resolve(tier.ModelID)
			if !expanded {
				t.Fatalf("Resolve(macfit tier %s %q) did not expand", tier.Name, tier.ModelID)
			}
			if !hfhub.IsURI(got) {
				t.Fatalf("Resolve(macfit tier %s %q) = %q, want valid hf:// URI", tier.Name, tier.ModelID, got)
			}
		})
	}
}

// TestSmallTurnkeyTiersAreQwen38OrNewer pins #14510: the 3B and 7B turnkey tier
// aliases and DefaultLocalCodingAlias must resolve to pinned, immutable Qwen3.8+
// artifacts (never Qwen2.5).
func TestSmallTurnkeyTiersAreQwen38OrNewer(t *testing.T) {
	withCacheRoot(t)
	for _, alias := range []string{"qwen3.8-3b-q4_k_m", "qwen3.8-7b-q4_k_m"} {
		t.Run(alias, func(t *testing.T) {
			got, expanded := Resolve(alias)
			if !expanded {
				t.Fatalf("Resolve(%q) did not expand", alias)
			}
			if strings.Contains(strings.ToLower(got), "qwen2.5") {
				t.Fatalf("Resolve(%q) = %q, must not point to Qwen2.5", alias, got)
			}
			if !strings.Contains(got, "Qwen3.8") {
				t.Fatalf("Resolve(%q) = %q, want Qwen3.8-or-newer artifact", alias, got)
			}
			if !IsCoding(alias) {
				t.Fatalf("IsCoding(%q) = false, want true", alias)
			}
			ref, err := hfhub.ParseURI(got)
			if err != nil {
				t.Fatalf("ParseURI(%q): %v", got, err)
			}
			if len(ref.Revision) != 40 { //boundarylint:ignore CHANGE_DETECTOR_TEST git revision is a 40-hex SHA-1 width
				t.Fatalf("Resolve(%q) revision = %q, want 40-char immutable commit SHA", alias, ref.Revision)
			}
			pin, ok := PinnedArtifact(got)
			if !ok || pin.SHA256 == "" || pin.Bytes <= 0 {
				t.Fatalf("PinnedArtifact(%q) = (%+v, %v), want valid sha256+size pin", got, pin, ok)
			}
		})
	}

	t.Run("default_local_coding_alias", func(t *testing.T) {
		if strings.Contains(strings.ToLower(DefaultLocalCodingAlias), "qwen2.5") {
			t.Fatalf("DefaultLocalCodingAlias = %q, must not be Qwen2.5", DefaultLocalCodingAlias)
		}
		got, expanded := Resolve(DefaultLocalCodingAlias)
		if !expanded || strings.Contains(strings.ToLower(got), "qwen2.5") {
			t.Fatalf("Resolve(DefaultLocalCodingAlias %q) = (%q, %v), must expand to non-Qwen2.5 target", DefaultLocalCodingAlias, got, expanded)
		}
		if !IsCoding(DefaultLocalCodingAlias) {
			t.Fatalf("IsCoding(DefaultLocalCodingAlias %q) = false, want true", DefaultLocalCodingAlias)
		}
	})
}

// TestResolveFollowsAliasChainAndRejectsCycle pins alias → alias resolution: a 3-hop
// chain reaches the concrete model, single-hop aliases are unchanged, and a cycle or an
// over-long chain is refused with a typed sentinel before it is ever stored.
func TestResolveFollowsAliasChainAndRejectsCycle(t *testing.T) {
	dir := withCacheRoot(t)
	const model = "hf://me/chain/m.gguf"
	writeRegistry(t, dir, map[string]string{"a": "b", "b": "c", "c": model, "d": "smollm2"})
	r, err := Load()
	if err != nil {
		t.Fatalf("Load: %v", err)
	}
	if got, expanded := r.Resolve("a"); !expanded || got != model {
		t.Fatalf("Resolve(a) = (%q, %v); want (%q, true)", got, expanded, model)
	}
	if got, expanded := r.Resolve("d"); !expanded || got != Catalog["smollm2"] {
		t.Fatalf("Resolve(d) = (%q, %v); want embedded smollm2 target", got, expanded)
	}
	if got, expanded := r.Resolve("c"); !expanded || got != model {
		t.Fatalf("single-hop Resolve(c) = (%q, %v); want (%q, true)", got, expanded, model)
	}
	if got, expanded := r.Resolve("smollm2"); !expanded || got != Catalog["smollm2"] {
		t.Fatalf("single-hop Resolve(smollm2) = (%q, %v); want embedded target", got, expanded)
	}

	if err := r.Register("x", "y"); err != nil {
		t.Fatalf("Register(x->y): %v", err)
	}
	if err := r.Register("y", "x"); !errors.Is(err, ErrAliasCycle) {
		t.Fatalf("Register(y->x) = %v; want ErrAliasCycle", err)
	}
	if got, expanded := r.Resolve("x"); !expanded || got != "y" {
		t.Fatalf("after refused cycle Resolve(x) = (%q, %v); want (y, true): cycle must not be stored", got, expanded)
	}
	if _, err := r.ResolveAlias("y"); err == nil {
		t.Fatalf("refused alias y was stored")
	}

	for i := 0; i < maxAliasHops-1; i++ {
		if err := r.Register(fmt.Sprintf("h%d", i), fmt.Sprintf("h%d", i+1)); err != nil {
			t.Fatalf("Register(h%d): %v", i, err)
		}
	}
	if err := r.Register(fmt.Sprintf("h%d", maxAliasHops-1), model); err != nil {
		t.Fatalf("Register(h%d): %v", maxAliasHops-1, err)
	}
	if got, expanded := r.Resolve("h0"); !expanded || got != model {
		t.Fatalf("%d-hop Resolve(h0) = (%q, %v); want (%q, true)", maxAliasHops, got, expanded, model)
	}
	if err := r.Register("h-start", "h0"); !errors.Is(err, ErrAliasChainTooLong) {
		t.Fatalf("Register(h-start) = %v; want ErrAliasChainTooLong", err)
	}

	writeRegistry(t, dir, map[string]string{"p": "q", "q": "p"})
	if _, err := Load(); !errors.Is(err, ErrAliasCycle) {
		t.Fatalf("Load with a 2-cycle = %v; want ErrAliasCycle", err)
	}
	if got, expanded := Resolve("smollm2"); !expanded || got != Catalog["smollm2"] {
		t.Fatalf("package Resolve after refused registry = (%q, %v); want embedded target", got, expanded)
	}
}

// fak-test:runtime fast est=100ms lane=default
func TestEntriesResolvesAliasChainCacheStatus(t *testing.T) {
	for _, cached := range []bool{true, false} {
		name := "cached_terminal"
		if !cached {
			name = "missing_terminal_decoy"
		}
		t.Run(name, func(t *testing.T) {
			dir := t.TempDir()
			t.Chdir(dir)
			target := filepath.Join(dir, "model.gguf")
			const contents = "model fixture"
			if cached {
				if err := os.WriteFile(target, []byte(contents), 0o600); err != nil {
					t.Fatal(err)
				}
			}
			// An intermediate alias name can also name an unrelated local file.
			// It must not supply the chain's cache status, path, or size.
			if err := os.WriteFile("middle", []byte("decoy"), 0o600); err != nil {
				t.Fatal(err)
			}
			// Local-only entries keep this fixture independent of the user's Hub
			// credentials, embedded catalog, and network. Register validates each
			// chain with the same resolver used by ordinary loaded registries.
			r := &Registry{entries: make(map[string]Entry), cacheDir: dir}
			names := []string{"chain", "direct", "middle", "qwen2.5-coder:3b", "terminal"}
			targets := []string{"middle", target, "terminal", "middle", target}
			for i, alias := range names {
				if err := r.Register(alias, targets[i]); err != nil {
					t.Fatal(err)
				}
			}
			if got, expanded := r.Resolve("chain"); !expanded || got != target {
				t.Fatalf("Resolve(chain) = (%q, %v), want (%q, true)", got, expanded, target)
			}
			entries := r.Entries()
			if len(entries) != len(names) {
				t.Fatalf("Entries returned %d rows, want %d", len(entries), len(names))
			}
			for i, entry := range entries {
				want := Entry{Name: names[i], Target: targets[i], Source: "user"}
				if entry.Entry != want || entry.Coding != (names[i] == "qwen2.5-coder:3b") {
					t.Errorf("row %d changed alias identity, coding flag, or order: %+v; want %+v", i, entry, want)
				}
				wantPath, wantSize := "", int64(0)
				if cached {
					wantPath, wantSize = target, int64(len(contents))
				}
				if entry.Cached() != cached || entry.LocalPath != wantPath || entry.SizeBytes != wantSize {
					t.Errorf("%s cache = (%v, %q, %d), want (%v, %q, %d)", entry.Name,
						entry.Cached(), entry.LocalPath, entry.SizeBytes, cached, wantPath, wantSize)
				}
			}
		})
	}
}
