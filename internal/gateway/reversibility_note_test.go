package gateway

import (
	"strings"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/abi"
)

const gitPushRemedy = "push with the safe compiled verb: fak sync push (a trusted-binary non-force push the kernel admits), or preview first with git push --dry-run"

func TestRemedySeamUnifiesBothRungs(t *testing.T) {
	argRule := renderVerdict(abi.Verdict{
		Kind:   abi.VerdictDeny,
		Reason: abi.ReasonPolicyBlock,
		By:     "monitor",
		Meta:   map[string]string{"fix": "use fak issue create"},
	}, nil)
	if argRule.Detail["remedy"] != "use fak issue create" {
		t.Fatalf("arg-rule sanctioned alternative not on the unified remedy field: %+v", argRule.Detail)
	}

	claim := `{"class":"outward-facing","preview":"outward-facing command: git push origin main","confirm_token":"fak-0011223344556677","dry_run_hint":"` + gitPushRemedy + `"}`
	rev := renderVerdict(abi.Verdict{
		Kind:    abi.VerdictRequireWitness,
		By:      "monitor/reversibility",
		Payload: abi.WitnessPayload{Claim: claim},
		Meta:    map[string]string{"dry_run_hint": gitPushRemedy},
	}, nil)
	if rev.Detail["remedy"] != gitPushRemedy {
		t.Fatalf("reversibility sanctioned alternative not on the unified remedy field: %+v", rev.Detail)
	}

	argAdj := ToolAdjudication{Tool: "Bash", Admitted: false, Verdict: argRule}
	revAdj := ToolAdjudication{Tool: "PowerShell", Admitted: false, Verdict: rev}
	if got := remedyNote(argAdj); got != "sanctioned alternative: use fak issue create" {
		t.Fatalf("remedyNote(arg-rule) = %q", got)
	}
	if got := remedyNote(revAdj); got != "sanctioned alternative: "+gitPushRemedy {
		t.Fatalf("remedyNote(reversibility) = %q", got)
	}

	recipe := reversibilityGateNote(revAdj)
	if !strings.Contains(recipe, "fak-0011223344556677") {
		t.Fatalf("recipe dropped its confirm token: %q", recipe)
	}
	if strings.Contains(recipe, gitPushRemedy) {
		t.Fatalf("recipe still embeds the alternative (it must ride the remedy seam): %q", recipe)
	}
}

func reversibilityRefusal() ToolAdjudication {
	claim := `{"class":"outward-facing","preview":"outward-facing command: git push origin main","confirm_token":"fak-0011223344556677","dry_run_hint":"` + gitPushRemedy + `"}`
	return ToolAdjudication{
		Tool:     "PowerShell",
		Admitted: false,
		Verdict: WireVerdict{
			Kind:        "REQUIRE_WITNESS",
			By:          "monitor/reversibility",
			Disposition: "ESCALATE",
			Detail:      map[string]string{"claim": claim, "remedy": gitPushRemedy},
		},
	}
}

func TestAdjudicationNoteCarriesReversibilityConfirmRecipe(t *testing.T) {
	note := adjudicationNote([]ToolAdjudication{reversibilityRefusal()})
	for _, want := range []string{
		"PowerShell (REQUIRE_WITNESS/ESCALATE)",
		"outward-facing command: git push origin main",
		"re-propose it byte-identical",
		`"_fak_confirm":"fak-0011223344556677"`,
		"fak sync push",
		"A preview-confirm refusal is a pause, not a denial",
		"sanctioned alternative: push with the safe compiled verb: fak sync push",
		"This is per-tool feedback, not a session stop",
		"A session stop only comes from a declared stop policy",
	} {
		if !strings.Contains(note, want) {
			t.Fatalf("adjudicationNote missing %q:\n%s", want, note)
		}
	}
	if strings.Contains(note, "(/ESCALATE)") {
		t.Fatalf("empty-reason refusal still renders the malformed (/ESCALATE) form:\n%s", note)
	}
	if strings.Contains(note, "Do not re-propose a refused call unchanged") {
		t.Fatalf("confirm recipe still contradicted by the blanket do-not-re-propose trailer:\n%s", note)
	}
}

func TestReversibilityRefusalLeadsWithCompiledSidestep(t *testing.T) {
	note := adjudicationNote([]ToolAdjudication{reversibilityRefusal()})

	if !strings.Contains(note, "fak sync push") {
		t.Fatalf("note dropped the compiled sidestep:\n%s", note)
	}
	if !strings.Contains(note, "sidesteps the gate entirely") {
		t.Fatalf("trailer does not lead with the sidestep as the resolution:\n%s", note)
	}

	fallback := "Only if you specifically need the raw gated call"
	sidestepAt := strings.Index(note, "sidesteps the gate entirely")
	fallbackAt := strings.Index(note, fallback)
	if fallbackAt < 0 {
		t.Fatalf("confirm recipe not demoted to a fallback clause:\n%s", note)
	}
	if fallbackAt < sidestepAt {
		t.Fatalf("confirm recipe (idx %d) precedes the sidestep lead (idx %d) — emphasis not fixed:\n%s", fallbackAt, sidestepAt, note)
	}
	if !strings.Contains(note, `"_fak_confirm":"fak-0011223344556677"`) {
		t.Fatalf("demoted recipe dropped its confirm token:\n%s", note)
	}
}

func TestReversibilityRefusalWithoutSidestepKeepsRecipeLead(t *testing.T) {
	adj := reversibilityRefusal()
	adj.Verdict.Detail["remedy"] = "preview first with npm publish --dry-run"
	note := adjudicationNote([]ToolAdjudication{adj})
	if !strings.Contains(note, "the sanctioned next step is to re-propose that same call with only the _fak_confirm key added") {
		t.Fatalf("preview-only refusal lost the recipe-first trailer:\n%s", note)
	}
	if strings.Contains(note, "sidesteps the gate entirely") {
		t.Fatalf("preview-only refusal wrongly claimed a compiled sidestep:\n%s", note)
	}
}

func TestAdjudicationNoteTrailerScopesProhibitionWhenMixed(t *testing.T) {
	plainDeny := ToolAdjudication{
		Tool:     "Write",
		Admitted: false,
		Verdict:  WireVerdict{Kind: "DENY", Reason: "DEFAULT_DENY", Disposition: "TERMINAL"},
	}
	note := adjudicationNote([]ToolAdjudication{reversibilityRefusal(), plainDeny})
	for _, want := range []string{
		`"_fak_confirm":"fak-0011223344556677"`,
		"Write (DEFAULT_DENY/TERMINAL)",
		"A preview-confirm refusal is a pause, not a denial",
		"This is per-tool feedback, not a session stop",
		"Do not re-propose any other refused call unchanged",
	} {
		if !strings.Contains(note, want) {
			t.Fatalf("mixed-refusal note missing %q:\n%s", want, note)
		}
	}
}

func TestDenySummaryCarriesReversibilityConfirmRecipe(t *testing.T) {
	sum := denySummary([]ToolAdjudication{reversibilityRefusal()})
	for _, want := range []string{
		"REQUIRE_WITNESS",
		`"_fak_confirm":"fak-0011223344556677"`,
	} {
		if !strings.Contains(sum, want) {
			t.Fatalf("denySummary missing %q:\n%s", want, sum)
		}
	}
}

func TestReversibilityNoteScopedToReversibilityGate(t *testing.T) {
	adj := reversibilityRefusal()
	adj.Verdict.By = "monitor/plan-cfi"
	if got := reversibilityGateNote(adj); got != "" {
		t.Fatalf("non-reversibility REQUIRE_WITNESS grew a confirm recipe: %q", got)
	}

	adj = reversibilityRefusal()
	adj.Verdict.Detail = nil
	if got := reversibilityGateNote(adj); got != "" {
		t.Fatalf("missing claim payload still produced a recipe: %q", got)
	}

	adj = reversibilityRefusal()
	adj.Verdict.Detail = map[string]string{"claim": `{"class":"outward-facing"}`}
	if got := reversibilityGateNote(adj); got != "" {
		t.Fatalf("claim without a confirm token still produced a recipe: %q", got)
	}
}

func TestAdjudicationNotePlainDenySaysFeedbackNotSessionStop(t *testing.T) {
	note := adjudicationNote([]ToolAdjudication{{
		Tool:     "Write",
		Admitted: false,
		Verdict:  WireVerdict{Kind: "DENY", Reason: "DEFAULT_DENY", Disposition: "TERMINAL"},
	}})
	if !strings.Contains(note, "Write (DEFAULT_DENY/TERMINAL)") {
		t.Fatalf("plain deny rendering changed:\n%s", note)
	}
	for _, want := range []string{
		"This is per-tool feedback, not a session stop",
		"Do not re-propose a refused call unchanged",
		"fix the arguments/tool choice or choose an allowed alternative",
		"A session stop only comes from a declared stop policy",
	} {
		if !strings.Contains(note, want) {
			t.Fatalf("plain-deny note missing %q:\n%s", want, note)
		}
	}
	if strings.Contains(note, "session stopped") {
		t.Fatalf("plain deny implied a stopped session:\n%s", note)
	}
}
