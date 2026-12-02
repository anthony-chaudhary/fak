package conceptcatalog

import (
	"bytes"
	"testing"
)

// Regression (#14090 slice 6): the union planner's Generate binding must regenerate
// from an in-memory merged map through the canonical generator, and must refuse any
// merged path that escapes the clean-room tree.
func TestRegenerateFromMergedRefusesEscapingPath(t *testing.T) {
	// Validation runs before any Git or generator work, so no repository is needed.
	if _, err := RegenerateFromMerged(t.TempDir(), "HEAD", map[string][]byte{"../escape.md": []byte("x")}); err == nil {
		t.Fatal("an escaping merged path must be refused")
	}
}

// Regression (#14090 slice 6): a backslash-separated escape is an ordinary byte to
// path.Clean on Linux but resolves outside the clean-room tree on Windows, so it must
// be refused on every platform before any write.
func TestRegenerateFromMergedRefusesBackslashEscape(t *testing.T) {
	for _, rel := range []string{`..\escape.md`, `sub\..\..\escape.md`, `C:\escape.md`} {
		if _, err := RegenerateFromMerged(t.TempDir(), "HEAD", map[string][]byte{rel: []byte("x")}); err == nil {
			t.Fatalf("backslash merged path %q must be refused", rel)
		}
	}
}

func TestRegenerateFromMergedMatchesCheckedInWhenUnchanged(t *testing.T) {
	root := fixtureGitRepo(t)
	got, err := RegenerateFromMerged(root, "HEAD", nil)
	if err != nil {
		t.Fatal(err)
	}
	for _, art := range []string{GeneratedReadme, GeneratedIndex} {
		if _, ok := got[art]; !ok {
			t.Fatalf("regeneration produced no %s", art)
		}
		want, err := git(root, "show", "HEAD:"+art)
		if err != nil {
			t.Fatal(err)
		}
		if !bytes.Equal(got[art], want) {
			t.Fatalf("%s: regeneration from unchanged merged tree differs from checked-in bytes", art)
		}
	}
}
