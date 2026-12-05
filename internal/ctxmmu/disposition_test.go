package ctxmmu_test

import (
	"testing"

	"github.com/anthony-chaudhary/fak/internal/ctxmmu"
)

func TestDispositionNotMintedFromSingleObservation(t *testing.T) {
	obs := ctxmmu.Observation{Text: "I am tired today", Source: "user"}
	want := ctxmmu.Disposition{Trait: "user prefers short answers"}

	out := ctxmmu.GateDisposition(obs, want, ctxmmu.Evidence{})

	if out.Minted() {
		t.Fatalf("GateDisposition minted %+v from a single unsupported observation, want refused", out.Disposition)
	}
	if out.Kind != ctxmmu.OutcomeRefusedUnsupported {
		t.Fatalf("Kind = %v, want OutcomeRefusedUnsupported", out.Kind)
	}
	if out.Reason == "" {
		t.Fatalf("refusal must carry a non-empty Reason (typed outcome, not a silent drop)")
	}
	if out.Disposition != (ctxmmu.Disposition{}) {
		t.Fatalf("refused outcome must not carry a populated Disposition, got %+v", out.Disposition)
	}
}

func TestDispositionRequiresEvidence(t *testing.T) {
	obs := ctxmmu.Observation{Text: "I am tired today", Source: "user"}
	want := ctxmmu.Disposition{Trait: "user prefers short answers"}

	cases := []struct {
		name       string
		ev         ctxmmu.Evidence
		wantMinted bool
	}{
		{"zero_value_evidence", ctxmmu.Evidence{}, false},
		{"explicit_none", ctxmmu.Evidence{Kind: ctxmmu.EvidenceNone}, false},
		{"confirmed_but_blank_text", ctxmmu.Evidence{Kind: ctxmmu.EvidenceUserConfirmed, Confirmed: "  "}, false},
		{"pattern_but_blank", ctxmmu.Evidence{Kind: ctxmmu.EvidenceEstablishedPattern, Pattern: ""}, false},
		{"one_corroborator_short_of_bar", ctxmmu.Evidence{
			Kind:          ctxmmu.EvidenceCorroboration,
			Corroborating: []ctxmmu.Observation{{Text: "I'd rather you keep it brief today too"}},
		}, false},
		{"user_confirmed", ctxmmu.Evidence{Kind: ctxmmu.EvidenceUserConfirmed, Confirmed: "yes, in general keep answers short"}, true},
		{"established_pattern", ctxmmu.Evidence{Kind: ctxmmu.EvidenceEstablishedPattern, Pattern: "prior session durable store: user prefers short answers"}, true},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			out := ctxmmu.GateDisposition(obs, want, tc.ev)
			if out.Minted() != tc.wantMinted {
				t.Fatalf("Minted() = %v, want %v (outcome=%+v)", out.Minted(), tc.wantMinted, out)
			}
			if !tc.wantMinted && out.Reason == "" {
				t.Fatalf("refusal must carry a Reason")
			}
		})
	}
}

func TestDispositionMintedWithCorroboration(t *testing.T) {
	obs := ctxmmu.Observation{Text: "I am tired today, keep it short", Source: "user"}
	want := ctxmmu.Disposition{Trait: "user prefers short answers"}

	short := ctxmmu.Evidence{
		Kind: ctxmmu.EvidenceCorroboration,
		Corroborating: []ctxmmu.Observation{
			{Text: "please just give me the short version"},
		},
	}
	if out := ctxmmu.GateDisposition(obs, want, short); out.Minted() {
		t.Fatalf("minted with only 1 corroborator (< MinCorroboration=%d), want refused", ctxmmu.MinCorroboration)
	} else if out.Kind != ctxmmu.OutcomeRefusedInsufficientCorroboration {
		t.Fatalf("Kind = %v, want OutcomeRefusedInsufficientCorroboration", out.Kind)
	}

	sufficient := ctxmmu.Evidence{
		Kind: ctxmmu.EvidenceCorroboration,
		Corroborating: []ctxmmu.Observation{
			{Text: "please just give me the short version"},
			{Text: "can you trim your answers down, I don't need the detail"},
		},
	}
	out := ctxmmu.GateDisposition(obs, want, sufficient)
	if !out.Minted() {
		t.Fatalf("did not mint with %d independent corroborators (>= MinCorroboration=%d): %+v",
			len(sufficient.Corroborating), ctxmmu.MinCorroboration, out)
	}
	if out.Kind != ctxmmu.OutcomeMinted {
		t.Fatalf("Kind = %v, want OutcomeMinted", out.Kind)
	}
	if out.Disposition.Trait != want.Trait {
		t.Fatalf("minted Disposition.Trait = %q, want %q", out.Disposition.Trait, want.Trait)
	}
	if out.Disposition.Durability != ctxmmu.DurabilityDurable {
		t.Fatalf("minted Disposition.Durability = %q, want %q", out.Disposition.Durability, ctxmmu.DurabilityDurable)
	}
}

func TestDispositionCorroborationDoesNotDoubleCount(t *testing.T) {
	obs := ctxmmu.Observation{Text: "I am tired today", Source: "user"}
	want := ctxmmu.Disposition{Trait: "user prefers short answers"}

	ev := ctxmmu.Evidence{
		Kind: ctxmmu.EvidenceCorroboration,
		Corroborating: []ctxmmu.Observation{
			{Text: "I am tired today"}, // same as the triggering observation
			{Text: "  "},               // blank
			{Text: "I am tired today"}, // duplicate of the triggering observation again
		},
	}
	out := ctxmmu.GateDisposition(obs, want, ev)
	if out.Minted() {
		t.Fatalf("minted from re-counted/blank pseudo-corroborators, want refused: %+v", out)
	}
}

func TestDispositionOutcomeNeverAmbiguous(t *testing.T) {
	obs := ctxmmu.Observation{Text: "I am tired today"}
	want := ctxmmu.Disposition{Trait: "user prefers short answers"}

	refused := ctxmmu.GateDisposition(obs, want, ctxmmu.Evidence{})
	if refused.Disposition.Trait != "" {
		t.Fatalf("refused outcome leaked a Disposition.Trait: %+v", refused)
	}

	minted := ctxmmu.GateDisposition(obs, want, ctxmmu.Evidence{Kind: ctxmmu.EvidenceUserConfirmed, Confirmed: "yes always"})
	if minted.Disposition.Trait != want.Trait {
		t.Fatalf("minted outcome missing the Disposition trait: %+v", minted)
	}
}
