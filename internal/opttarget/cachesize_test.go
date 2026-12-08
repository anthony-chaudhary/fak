package opttarget

import (
	"slices"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/rsiloop"
)

func TestCacheSizeTargetDefaultSweep(t *testing.T) {
	d := rsiloop.DefaultCacheSize
	tgt := CacheSizeTarget(nil)
	if want := []int{d, d + 2, d + 4}; !slices.Equal(tgt.Grammar.Ints, want) {
		t.Fatalf("CacheSizeTarget(nil).Grammar.Ints = %v, want %v", tgt.Grammar.Ints, want)
	}
	if tgt.Site.Path != rsiloop.TunableRelPath {
		t.Fatalf("Site.Path = %q, want %q", tgt.Site.Path, rsiloop.TunableRelPath)
	}
}
