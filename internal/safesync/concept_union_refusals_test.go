package safesync

import "testing"

// Regression: the planner refuses structural hazards before any per-path union:
// a moved index, a symlink on any side, a file/directory collision, and a path
// registered twice. Each refusal must carry its typed code and never produce a plan.
func TestConceptUnionRefusesStructuralHazards(t *testing.T) {
	t.Run("index tree moved since the packet was read", func(t *testing.T) {
		in := conceptInput()
		in.ObservedIndexTree = "moved"
		_, err := PlanConceptUnion(in)
		requireRefusal(t, err, RefuseStaleIndex)
	})
	t.Run("symlink on theirs side is never unioned", func(t *testing.T) {
		_, err := PlanConceptUnion(conceptInput(conceptFixture{
			Path: "docs/link.md", Kind: ConceptSource,
			Base:   conceptBlob("x\n"),
			Ours:   conceptBlob("x\n"),
			Theirs: ConceptBlob{Exists: true, Symlink: true, Data: []byte("target")},
		}))
		requireRefusal(t, err, RefuseSymlink)
	})
	t.Run("file path is a directory on another side", func(t *testing.T) {
		_, err := PlanConceptUnion(conceptInput(
			conceptFixture{Path: "docs/area", Kind: ConceptSource,
				Base: conceptBlob("a\n"), Ours: conceptBlob("a\n"), Theirs: conceptBlob("a\n")},
			conceptFixture{Path: "docs/area/child.md", Kind: ConceptSource,
				Base: conceptBlob("c\n"), Ours: conceptBlob("c\n"), Theirs: conceptBlob("c\n")},
		))
		requireRefusal(t, err, RefuseFileDirCollision)
	})
	t.Run("same path registered twice refuses", func(t *testing.T) {
		p := conceptFixture{Path: "docs/dup.md", Kind: ConceptSource,
			Base: conceptBlob("d\n"), Ours: conceptBlob("d\n"), Theirs: conceptBlob("d\n")}
		_, err := PlanConceptUnion(conceptInput(p, p))
		requireRefusal(t, err, RefuseSourceCollision)
	})
}

// Regression (slice 4b): the appended glossary tail must be exactly whole glossary
// sections. A balanced, line-terminated tail that is not a section still refuses.
func TestConceptUnionRefusesGlossaryTailThatIsNotWholeSections(t *testing.T) {
	base := "# Glossary\n\n## alpha\nbase text\n"
	t.Run("theirs appends a stray paragraph with no section heading", func(t *testing.T) {
		_, err := PlanConceptUnion(conceptInput(conceptFixture{
			Path: "docs/concept-glossary.md", Kind: ConceptAppendOnly,
			Base:   conceptBlob(base),
			Ours:   conceptBlob(base + "\n## beta\nours\n"),
			Theirs: conceptBlob(base + "\nstray paragraph\n"),
		}))
		requireRefusal(t, err, RefuseMarkdownSyntax)
	})
	t.Run("ours appends a level-1 title rewrite", func(t *testing.T) {
		_, err := PlanConceptUnion(conceptInput(conceptFixture{
			Path: "docs/concept-glossary.md", Kind: ConceptAppendOnly,
			Base:   conceptBlob(base),
			Ours:   conceptBlob(base + "\n# Other title\n\n## beta\nours\n"),
			Theirs: conceptBlob(base + "\n## gamma\ntheirs\n"),
		}))
		requireRefusal(t, err, RefuseMarkdownSyntax)
	})
}

// Regression (#14090 slice 6): a backslash-separated escape is an ordinary byte on
// Linux but a path separator on Windows, so the planner refuses it on every platform.
func TestConceptUnionRefusesBackslashEscapingPath(t *testing.T) {
	for _, p := range []string{`..\escape.md`, `docs\..\..\escape.md`} {
		_, err := PlanConceptUnion(conceptInput(conceptFixture{
			Path: p, Kind: ConceptSource,
			Base: conceptBlob("x\n"), Ours: conceptBlob("x\n"), Theirs: conceptBlob("x\n"),
		}))
		requireRefusal(t, err, RefuseInvalidPath)
	}
}
