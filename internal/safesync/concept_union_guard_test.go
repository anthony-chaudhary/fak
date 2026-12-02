package safesync

import (
	"context"
	"testing"
)

// Regression: the same glossary heading appended on both sides is an ambiguous
// anchor and must refuse with its typed code instead of producing a union.
func TestConceptUnionRefusesAmbiguousGlossaryAnchor(t *testing.T) {
	base := "# Glossary\n\n## alpha\nbase text\n"
	t.Run("same heading appended on both sides", func(t *testing.T) {
		_, err := PlanConceptUnion(conceptInput(conceptFixture{
			Path: "docs/concept-glossary.md", Kind: ConceptAppendOnly,
			Base:   conceptBlob(base),
			Ours:   conceptBlob(base + "\n## beta\nours\n"),
			Theirs: conceptBlob(base + "\n## beta\ntheirs\n"),
		}))
		requireRefusal(t, err, RefuseAnchorAmbiguous)
	})
	t.Run("appended heading duplicates a base anchor", func(t *testing.T) {
		_, err := PlanConceptUnion(conceptInput(conceptFixture{
			Path: "docs/concept-glossary.md", Kind: ConceptAppendOnly,
			Base:   conceptBlob(base),
			Ours:   conceptBlob(base + "\n## alpha\nagain\n"),
			Theirs: conceptBlob(base + "\n## gamma\ntheirs\n"),
		}))
		requireRefusal(t, err, RefuseAnchorAmbiguous)
	})
}

// Regression: a generator pin that differs between ours and theirs refuses, read
// natively from the generator path in each derived tree.
func TestConceptUnionRefusesGeneratorDrift(t *testing.T) {
	generated := conceptFixture{
		Path: "docs/concept/INDEX.md", Kind: ConceptGenerated,
		Base: conceptBlob("i0"), Ours: conceptBlob("i1"), Theirs: conceptBlob("i2"),
	}
	in := conceptInput(generated)
	conceptFake(in).put("theirs-tree", "tools/gen.txt", conceptBlob("gen-2"))
	_, err := PlanConceptUnion(in)
	requireRefusal(t, err, RefuseGeneratorDrift)

	same := conceptInput(generated)
	if _, err := PlanConceptUnion(same); err != nil {
		t.Fatalf("identical generators must regenerate: %v", err)
	}
}

// Integration: the executor plans the union read-only before any write and
// returns a REFUSED receipt with the typed code. No Git state is touched.
func TestConceptUnionExecutorRefusesBeforeWrites(t *testing.T) {
	in := conceptInput(conceptFixture{
		Path: "docs/concept/INDEX.md", Kind: ConceptGenerated,
		Base: conceptBlob("i0"), Ours: conceptBlob("i1"), Theirs: conceptBlob("i2"),
	})
	conceptFake(in).put("theirs-tree", "tools/gen.txt", conceptBlob("gen-2"))

	// The planner refusal is checked directly: the executor runs the shared integrity gates
	// before the planner, so it cannot reach this refusal in a repository-less test.
	receipt, _, err := guardConceptUnion(&in, "", nil, nil, nil)
	if err == nil {
		t.Fatal("expected refusal, got nil error")
	}
	if receipt == nil || receipt.Status != ExecuteStatusRefused {
		t.Fatalf("want REFUSED receipt, got %+v", receipt)
	}
	if receipt.Reason != string(RefuseGeneratorDrift) {
		t.Fatalf("want reason %s, got %s", RefuseGeneratorDrift, receipt.Reason)
	}
	if receipt.Pushed || receipt.NewHEAD != "" {
		t.Fatalf("refused execution must not report a write: %+v", receipt)
	}
}

// Execute-level: a stale observed ours tree refuses through the executor with STALE_REF
// on a real repository, and HEAD and the worktree are left untouched.
func TestConceptUnionExecutorRefusesStaleRef(t *testing.T) {
	fx := newApplyRepo(t, t.TempDir(), applyRepoOptions{})
	in := fx.in
	in.ObservedOursTree = "moved"
	packet := fx.packet(t)
	receipt, err := applyExecutor(fx.dir, t.TempDir(), &in, nil).Execute(context.Background(), packet)
	if err == nil || receipt == nil || receipt.Reason != string(RefuseStaleRef) {
		t.Fatalf("want STALE_REF refusal, got receipt=%+v err=%v", receipt, err)
	}
	if receipt.Pushed || receipt.NewHEAD != "" {
		t.Fatalf("refused execution must not report a write: %+v", receipt)
	}
	if got := fx.headSHA(t); got != fx.head {
		t.Fatalf("HEAD moved on a refused run: %s want %s", got, fx.head)
	}
	requireFile(t, fx.dir, "docs/a.txt", "a1")
}

// Regression: the union planner is review-only and has no apply step. A clean
// plan must not fall through to packet writes; the executor refuses with the typed
// apply-unsupported code and reports no write.
func TestConceptUnionExecutorRefusesCleanPlanWithoutApply(t *testing.T) {
	in := conceptInput(conceptFixture{
		Path: "src/keep.go", Kind: ConceptSource,
		Base: conceptBlob("package keep\n"), Ours: conceptBlob("package keep\n"), Theirs: conceptBlob("package keep\n"),
	})
	if _, err := PlanConceptUnion(in); err != nil {
		t.Fatalf("fixture must plan cleanly: %v", err)
	}
	receipt, _, err := guardConceptUnion(&in, "", nil, nil, nil)
	if err == nil {
		t.Fatal("expected apply-unsupported refusal, got nil error")
	}
	if receipt == nil || receipt.Status != ExecuteStatusRefused {
		t.Fatalf("want REFUSED receipt, got %+v", receipt)
	}
	if receipt.Reason != string(RefuseApplyUnsupported) {
		t.Fatalf("want reason %s, got %s", RefuseApplyUnsupported, receipt.Reason)
	}
	if receipt.Pushed || receipt.NewHEAD != "" || receipt.LocalCommitsContained {
		t.Fatalf("refused execution must not report a write: %+v", receipt)
	}

	// Execute-level: a clean concept plan without the apply opt-in is refused on a real
	// repository, and nothing is written, committed or published.
	fx := newApplyRepo(t, t.TempDir(), applyRepoOptions{})
	exec := NewPacketExecutor(ExecuteOptions{Repo: fx.dir, ConceptUnion: &fx.in})
	got, err := exec.Execute(context.Background(), fx.packet(t))
	if err == nil || got == nil || got.Reason != string(RefuseApplyUnsupported) {
		t.Fatalf("want APPLY_UNSUPPORTED through Execute, got receipt=%+v err=%v", got, err)
	}
	if got.Pushed || fx.headSHA(t) != fx.head {
		t.Fatalf("refused execution wrote or published: pushed=%v head=%s", got.Pushed, fx.headSHA(t))
	}
	requireFile(t, fx.dir, "docs/a.txt", "a1")
}
