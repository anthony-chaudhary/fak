package safesync

import (
	"errors"
	"testing"
)

func conceptBlob(s string) ConceptBlob {
	return ConceptBlob{Exists: true, Data: []byte(s)}
}

func conceptInput(paths ...ConceptPathInput) ConceptUnionInput {
	return ConceptUnionInput{
		BaseSHA:           "base",
		OursSHA:           "ours",
		TheirsSHA:         "theirs",
		ObservedOursSHA:   "ours",
		ObservedTheirsSHA: "theirs",
		IndexTree:         "tree",
		ObservedIndexTree: "tree",
		GeneratorOurs:     "gen-1",
		GeneratorTheirs:   "gen-1",
		Paths:             paths,
	}
}

func findResolution(t *testing.T, plan ConceptUnionPlan, p string) ConceptResolution {
	t.Helper()
	for _, r := range plan.Resolutions {
		if r.Path == p {
			return r
		}
	}
	t.Fatalf("no resolution for %s", p)
	return ConceptResolution{}
}

func requireRefusal(t *testing.T, err error, code ConceptRefusalCode) {
	t.Helper()
	var refusal *ConceptRefusal
	if !errors.As(err, &refusal) {
		t.Fatalf("want refusal %s, got %v", code, err)
	}
	if refusal.Code != code {
		t.Fatalf("want refusal %s, got %s (%s)", code, refusal.Code, refusal.Detail)
	}
}

// Regression 1: source/corpus paths stay byte-preserved and disjoint sides union
// exactly, while the authored glossary keeps the common base and both appended sections.
func TestConceptUnionSourceCorpusAndAppendPreservation(t *testing.T) {
	base := "# Glossary\n\n## alpha\nbase text\n"
	ours := base + "\n## beta\nours section\n"
	theirs := base + "\n## gamma\ntheirs section\n"

	in := conceptInput(
		ConceptPathInput{Path: "internal/x/a.go", Kind: ConceptSource,
			Base: conceptBlob("A\n"), Ours: conceptBlob("A1\n"), Theirs: conceptBlob("A\n")},
		ConceptPathInput{Path: "corpus/b.txt", Kind: ConceptSource,
			Base: conceptBlob("B\n"), Ours: conceptBlob("B\n"), Theirs: conceptBlob("B2\n")},
		ConceptPathInput{Path: "docs/concept-glossary.md", Kind: ConceptAppendOnly,
			Base: conceptBlob(base), Ours: conceptBlob(ours), Theirs: conceptBlob(theirs)},
		ConceptPathInput{Path: "docs/concept/INDEX.md", Kind: ConceptGenerated,
			Base: conceptBlob("i0"), Ours: conceptBlob("i1"), Theirs: conceptBlob("i2")},
	)
	plan, err := PlanConceptUnion(in)
	if err != nil {
		t.Fatalf("PlanConceptUnion: %v", err)
	}

	if r := findResolution(t, plan, "internal/x/a.go"); r.Action != ConceptTakeOurs || string(r.Data) != "A1\n" {
		t.Fatalf("source one-sided change not preserved: %+v", r)
	}
	if r := findResolution(t, plan, "corpus/b.txt"); r.Action != ConceptTakeTheirs || string(r.Data) != "B2\n" {
		t.Fatalf("corpus one-sided change not preserved: %+v", r)
	}
	gl := findResolution(t, plan, "docs/concept-glossary.md")
	want := base + "\n## beta\nours section\n" + "\n## gamma\ntheirs section\n"
	if gl.Action != ConceptAppendUnion || string(gl.Data) != want {
		t.Fatalf("glossary append union wrong:\n got %q\nwant %q", gl.Data, want)
	}
	if len(gl.Data) < len(base) || string(gl.Data[:len(base)]) != base {
		t.Fatalf("glossary lost common base prefix")
	}
	if r := findResolution(t, plan, "docs/concept/INDEX.md"); r.Action != ConceptRegenerate || r.Data != nil {
		t.Fatalf("generated output must regenerate without bytes: %+v", r)
	}
}

// Regression 2: unknown Markdown overlap and non-appending glossary edits refuse.
func TestConceptUnionRefusesUnknownMarkdownOverlap(t *testing.T) {
	t.Run("unregistered markdown changed on both sides", func(t *testing.T) {
		_, err := PlanConceptUnion(conceptInput(ConceptPathInput{
			Path: "docs/guide.md", Kind: ConceptSource,
			Base: conceptBlob("x\n"), Ours: conceptBlob("y\n"), Theirs: conceptBlob("z\n"),
		}))
		requireRefusal(t, err, RefuseUnknownMarkdown)
	})
	t.Run("glossary edit rewrites the common base", func(t *testing.T) {
		_, err := PlanConceptUnion(conceptInput(ConceptPathInput{
			Path: "docs/concept-glossary.md", Kind: ConceptAppendOnly,
			Base:   conceptBlob("# G\n\n## a\nold\n"),
			Ours:   conceptBlob("# G\n\n## a\nnew\n"),
			Theirs: conceptBlob("# G\n\n## a\nold\n\n## b\nx\n"),
		}))
		requireRefusal(t, err, RefuseAppendPrefix)
	})
	t.Run("stale ours ref refuses before any union", func(t *testing.T) {
		in := conceptInput()
		in.ObservedOursSHA = "moved"
		_, err := PlanConceptUnion(in)
		requireRefusal(t, err, RefuseStaleRef)
	})
}
