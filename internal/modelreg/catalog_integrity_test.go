package modelreg

import (
	"strings"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/hfhub"
	"github.com/anthony-chaudhary/fak/internal/macfit"
)

func TestCatalogIntegrityStandardTiers(t *testing.T) {
	withCacheRoot(t)
	if len(macfit.StandardTiers) == 0 {
		t.Fatal("macfit.StandardTiers must not be empty")
	}
	for _, tier := range macfit.StandardTiers {
		tier := tier
		t.Run(tier.Name, func(t *testing.T) {
			resolved, expanded := Resolve(tier.ModelID)
			if !expanded {
				t.Fatalf("Resolve(%q) did not expand", tier.ModelID)
			}
			if !hfhub.IsURI(resolved) {
				t.Fatalf("Resolve(%q) = %q, want hf:// URI", tier.ModelID, resolved)
			}
			ref, err := hfhub.ParseURI(resolved)
			if err != nil {
				t.Fatalf("ParseURI(%q): %v", resolved, err)
			}
			if len(ref.Revision) != 40 { //boundarylint:ignore CHANGE_DETECTOR_TEST git revision is a 40-hex SHA-1 width
				t.Fatalf("revision %q is not a 40-char commit SHA", ref.Revision)
			}
		})
	}
	if got, ok := Catalog["qwen38:70b"]; !ok || !strings.HasPrefix(got, "hf://") {
		t.Fatalf("Catalog[qwen38:70b] = (%q, %v), want registered hf:// URI", got, ok)
	}
}
