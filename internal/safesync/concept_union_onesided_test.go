package safesync

import "testing"

// Regression 3: a glossary change made by one side alone is checked against the same
// append-only rules as a two-sided change. A one-sided title rewrite was previously
// taken wholesale because base equalled the other side, so it passed unchecked.
func TestConceptUnionRefusesOneSidedGlossaryRewrite(t *testing.T) {
	base := "# Glossary\n\n## alpha\nold\n"

	t.Run("ours rewrites the title while theirs is unchanged", func(t *testing.T) {
		_, err := PlanConceptUnion(conceptInput(conceptFixture{
			Path: "docs/concept-glossary.md", Kind: ConceptAppendOnly,
			Base:   conceptBlob(base),
			Ours:   conceptBlob("# Rewritten\n\n## alpha\nold\n"),
			Theirs: conceptBlob(base),
		}))
		requireRefusal(t, err, RefuseAppendPrefix)
	})

	t.Run("theirs rewrites the title while ours is unchanged", func(t *testing.T) {
		_, err := PlanConceptUnion(conceptInput(conceptFixture{
			Path: "docs/concept-glossary.md", Kind: ConceptAppendOnly,
			Base:   conceptBlob(base),
			Ours:   conceptBlob(base),
			Theirs: conceptBlob("# Rewritten\n\n## alpha\nold\n"),
		}))
		requireRefusal(t, err, RefuseAppendPrefix)
	})

	t.Run("one-sided append of plain text outside a section refuses", func(t *testing.T) {
		_, err := PlanConceptUnion(conceptInput(conceptFixture{
			Path: "docs/concept-glossary.md", Kind: ConceptAppendOnly,
			Base:   conceptBlob(base),
			Ours:   conceptBlob(base + "loose sentence\n"),
			Theirs: conceptBlob(base),
		}))
		requireRefusal(t, err, RefuseMarkdownSyntax)
	})

	t.Run("one-sided deletion of glossary text refuses", func(t *testing.T) {
		_, err := PlanConceptUnion(conceptInput(conceptFixture{
			Path: "docs/concept-glossary.md", Kind: ConceptAppendOnly,
			Base:   conceptBlob(base),
			Ours:   ConceptBlob{},
			Theirs: conceptBlob(base),
		}))
		requireRefusal(t, err, RefuseAppendPrefix)
	})

	t.Run("one-sided whole-section append still resolves", func(t *testing.T) {
		want := base + "\n## beta\nnew\n"
		plan, err := PlanConceptUnion(conceptInput(conceptFixture{
			Path: "docs/concept-glossary.md", Kind: ConceptAppendOnly,
			Base:   conceptBlob(base),
			Ours:   conceptBlob(want),
			Theirs: conceptBlob(base),
		}))
		if err != nil {
			t.Fatalf("PlanConceptUnion: %v", err)
		}
		if r := findResolution(t, plan, "docs/concept-glossary.md"); string(r.Data) != want {
			t.Fatalf("one-sided append not preserved: got %q want %q", r.Data, want)
		}
	})
}
