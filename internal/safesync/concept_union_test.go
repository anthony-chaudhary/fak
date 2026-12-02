package safesync

import (
	"errors"
	"fmt"
	"sort"
	"strings"
	"testing"
)

// fakeConceptGit is an in-memory Git reader. Refs map to trees, and each tree maps
// repo-relative paths to blobs. Absent paths read back as Exists=false.
type fakeConceptGit struct {
	refs  map[string]string
	index string
	trees map[string]map[string]ConceptBlob
}

func (f *fakeConceptGit) RevTree(rev string) (string, error) {
	if tree, ok := f.refs[rev]; ok {
		return tree, nil
	}
	return "", fmt.Errorf("unknown revision %s", rev)
}

func (f *fakeConceptGit) IndexTree() (string, error) {
	return f.index, nil
}

func (f *fakeConceptGit) Blob(tree, p string) (ConceptBlob, error) {
	return f.trees[tree][p], nil
}

// put writes one blob into a fake tree.
func (f *fakeConceptGit) put(tree, p string, b ConceptBlob) {
	f.trees[tree][p] = b
}

// conceptFixture is one registered path with its bytes on each side.
type conceptFixture struct {
	Path               string
	Kind               ConceptPathKind
	Base, Ours, Theirs ConceptBlob
}

func conceptBlob(s string) ConceptBlob {
	return ConceptBlob{Exists: true, Data: []byte(s)}
}

// conceptGenerator derives INDEX from the merged files: one "path size" line per file.
func conceptGenerator(merged map[string][]byte) (map[string][]byte, error) {
	var names []string
	for p := range merged {
		names = append(names, p)
	}
	sort.Strings(names)
	var b strings.Builder
	for _, p := range names {
		fmt.Fprintf(&b, "%s %d\n", p, len(merged[p]))
	}
	return map[string][]byte{"docs/concept/INDEX.md": []byte(b.String())}, nil
}

// conceptInput builds a union over an in-memory repository. Refs base, ours and theirs
// point at trees that hold exactly the fixture bytes, and the observed ids match them.
func conceptInput(fixtures ...conceptFixture) ConceptUnionInput {
	git := &fakeConceptGit{
		refs:  map[string]string{"base": "base-tree", "ours": "ours-tree", "theirs": "theirs-tree"},
		index: "index-tree",
		trees: map[string]map[string]ConceptBlob{"base-tree": {}, "ours-tree": {}, "theirs-tree": {}},
	}
	for _, tree := range []string{"base-tree", "ours-tree", "theirs-tree"} {
		git.put(tree, "tools/gen.txt", conceptBlob("gen-1"))
	}
	in := ConceptUnionInput{
		Git:                git,
		BaseRef:            "base",
		OursRef:            "ours",
		TheirsRef:          "theirs",
		ObservedBaseTree:   "base-tree",
		ObservedOursTree:   "ours-tree",
		ObservedTheirsTree: "theirs-tree",
		ObservedIndexTree:  "index-tree",
		GeneratorPath:      "tools/gen.txt",
		Generate:           conceptGenerator,
	}
	for _, f := range fixtures {
		in.Paths = append(in.Paths, ConceptPathSpec{Path: f.Path, Kind: f.Kind})
		git.put("base-tree", f.Path, f.Base)
		git.put("ours-tree", f.Path, f.Ours)
		git.put("theirs-tree", f.Path, f.Theirs)
	}
	return in
}

// conceptFake returns the in-memory reader behind a conceptInput union.
func conceptFake(in ConceptUnionInput) *fakeConceptGit {
	return in.Git.(*fakeConceptGit)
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
		conceptFixture{Path: "internal/x/a.go", Kind: ConceptSource,
			Base: conceptBlob("A\n"), Ours: conceptBlob("A1\n"), Theirs: conceptBlob("A\n")},
		conceptFixture{Path: "corpus/b.txt", Kind: ConceptSource,
			Base: conceptBlob("B\n"), Ours: conceptBlob("B\n"), Theirs: conceptBlob("B2\n")},
		conceptFixture{Path: "docs/concept-glossary.md", Kind: ConceptAppendOnly,
			Base: conceptBlob(base), Ours: conceptBlob(ours), Theirs: conceptBlob(theirs)},
		conceptFixture{Path: "docs/concept/INDEX.md", Kind: ConceptGenerated,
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
	// The generated index is regenerated from the merged non-generated tree.
	wantIndex := fmt.Sprintf("corpus/b.txt 3\ndocs/concept-glossary.md %d\ninternal/x/a.go 3\n", len(want))
	if r := findResolution(t, plan, "docs/concept/INDEX.md"); r.Action != ConceptRegenerate || string(r.Data) != wantIndex {
		t.Fatalf("generated output must regenerate from the merged tree:\n got %q\nwant %q", r.Data, wantIndex)
	}
}

// Regression 2: unknown Markdown overlap and non-appending glossary edits refuse.
func TestConceptUnionRefusesUnknownMarkdownOverlap(t *testing.T) {
	t.Run("unregistered markdown changed on both sides", func(t *testing.T) {
		_, err := PlanConceptUnion(conceptInput(conceptFixture{
			Path: "docs/guide.md", Kind: ConceptSource,
			Base: conceptBlob("x\n"), Ours: conceptBlob("y\n"), Theirs: conceptBlob("z\n"),
		}))
		requireRefusal(t, err, RefuseUnknownMarkdown)
	})
	t.Run("glossary edit rewrites the common base", func(t *testing.T) {
		_, err := PlanConceptUnion(conceptInput(conceptFixture{
			Path: "docs/concept-glossary.md", Kind: ConceptAppendOnly,
			Base:   conceptBlob("# G\n\n## a\nold\n"),
			Ours:   conceptBlob("# G\n\n## a\nnew\n"),
			Theirs: conceptBlob("# G\n\n## a\nold\n\n## b\nx\n"),
		}))
		requireRefusal(t, err, RefuseAppendPrefix)
	})
	t.Run("stale ours tree refuses before any union", func(t *testing.T) {
		in := conceptInput()
		in.ObservedOursTree = "moved"
		_, err := PlanConceptUnion(in)
		requireRefusal(t, err, RefuseStaleRef)
	})
}
