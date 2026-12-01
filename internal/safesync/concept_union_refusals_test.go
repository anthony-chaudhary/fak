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
		_, err := PlanConceptUnion(conceptInput(ConceptPathInput{
			Path: "docs/link.md", Kind: ConceptSource,
			Base:   conceptBlob("x\n"),
			Ours:   conceptBlob("x\n"),
			Theirs: ConceptBlob{Exists: true, Symlink: true, Data: []byte("target")},
		}))
		requireRefusal(t, err, RefuseSymlink)
	})
	t.Run("file path is a directory on another side", func(t *testing.T) {
		_, err := PlanConceptUnion(conceptInput(
			ConceptPathInput{Path: "docs/area", Kind: ConceptSource,
				Base: conceptBlob("a\n"), Ours: conceptBlob("a\n"), Theirs: conceptBlob("a\n")},
			ConceptPathInput{Path: "docs/area/child.md", Kind: ConceptSource,
				Base: conceptBlob("c\n"), Ours: conceptBlob("c\n"), Theirs: conceptBlob("c\n")},
		))
		requireRefusal(t, err, RefuseFileDirCollision)
	})
	t.Run("same path registered twice refuses", func(t *testing.T) {
		p := ConceptPathInput{Path: "docs/dup.md", Kind: ConceptSource,
			Base: conceptBlob("d\n"), Ours: conceptBlob("d\n"), Theirs: conceptBlob("d\n")}
		_, err := PlanConceptUnion(conceptInput(p, p))
		requireRefusal(t, err, RefuseSourceCollision)
	})
}
