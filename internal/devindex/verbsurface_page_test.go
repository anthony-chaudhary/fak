package devindex

import (
	"bytes"
	"strings"
	"testing"
)

// pageFixtureSurface is a small hand-built surface. The page is a pure function of
// the leaves, so a synthetic surface exercises the render path without the floors
// that ExtractVerbSurface enforces on a real tree.
func pageFixtureSurface() *VerbSurface {
	return &VerbSurface{Leaves: []SurfaceLeaf{
		{
			Words:    []string{"alpha"},
			Synopsis: "does alpha",
			Fn:       "runAlpha",
			Origin:   "docs/alpha.md",
			InHelp:   true,
			Pre:      SurfacePre{State: PreNotApplicable},
		},
		{
			Words:    []string{"beta", "check"},
			Synopsis: "checks beta",
			Fn:       "runBetaCheck",
			Origin:   "docs/beta.md",
			InHelp:   true,
			Pre:      SurfacePre{State: PreUnverified, Codes: []string{"LOCK_BUSY"}},
		},
	}}
}

// The page must not move when a non-verb Go file is added. Non-verb inputs (the
// refusal lexicon's source, the parsed-file set) feed the surface only through the
// leaves, so changing them without changing a leaf leaves the bytes identical.
func TestVerbSurfacePageIgnoresNonVerbInputs(t *testing.T) {
	base := pageFixtureSurface()
	before := base.Markdown()

	withLexicon := pageFixtureSurface()
	withLexicon.Lexicon = &ReasonLexicon{Codes: map[string]struct{}{"UNRELATED_CODE": {}}}
	if after := withLexicon.Markdown(); !bytes.Equal(before, after) {
		t.Fatalf("page moved when a non-verb input changed:\nbefore:\n%s\nafter:\n%s", before, after)
	}

	if strings.Contains(string(before), "parsed files") {
		t.Fatalf("page still carries the volatile parsed-files count:\n%s", before)
	}
}

// Each real surface change must move the page. Flags and tiers are not part of the
// rendered page model, so they are not listed here.
func TestVerbSurfacePageChangesOnSurfaceEdits(t *testing.T) {
	baseline := string(pageFixtureSurface().Markdown())

	cases := []struct {
		name   string
		mutate func(s *VerbSurface)
	}{
		{
			name: "added verb",
			mutate: func(s *VerbSurface) {
				s.Leaves = append(s.Leaves, SurfaceLeaf{Words: []string{"gamma"}, Synopsis: "does gamma", Fn: "runGamma", Origin: "docs/gamma.md", InHelp: true})
			},
		},
		{
			name: "removed verb",
			mutate: func(s *VerbSurface) {
				s.Leaves = s.Leaves[1:]
			},
		},
		{
			name: "renamed verb",
			mutate: func(s *VerbSurface) {
				s.Leaves[0].Words = []string{"alphabet"}
			},
		},
		{
			name: "changed refusal code",
			mutate: func(s *VerbSurface) {
				s.Leaves[1].Pre.Codes = []string{"OFF_TRUNK"}
			},
		},
		{
			name: "changed precondition state",
			mutate: func(s *VerbSurface) {
				s.Leaves[1].Pre.State = PreNotApplicable
			},
		},
		{
			name: "changed synopsis",
			mutate: func(s *VerbSurface) {
				s.Leaves[0].Synopsis = "does alpha differently"
			},
		},
		{
			name: "changed help coverage",
			mutate: func(s *VerbSurface) {
				s.Leaves[0].InHelp = false
			},
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			s := pageFixtureSurface()
			tc.mutate(s)
			if got := string(s.Markdown()); got == baseline {
				t.Fatalf("%s left the rendered page byte-identical", tc.name)
			}
		})
	}
}
