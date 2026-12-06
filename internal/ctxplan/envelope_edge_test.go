package ctxplan

import "testing"

func TestEnvelopeEdgeBudget(t *testing.T) {
	rows := DefaultEnvelopes()
	if len(rows) == 0 {
		t.Fatal("DefaultEnvelopes returned no rows")
	}

	for _, row := range rows {
		name := row.ModelPattern + "/" + row.TaskClass
		t.Run(name, func(t *testing.T) {
			if row.HardContextCap <= 0 {
				t.Fatalf("HardContextCap=%d must be positive", row.HardContextCap)
			}
			if row.OutputReserve <= 0 || row.OutputReserve >= row.HardContextCap {
				t.Fatalf("OutputReserve=%d must be in (0, %d)", row.OutputReserve, row.HardContextCap)
			}
			effectiveCeiling := row.HardContextCap - row.OutputReserve
			safeCap := row.SafeCap()
			if safeCap > effectiveCeiling {
				t.Fatalf("SafeCap=%d exceeds HardContextCap-OutputReserve=%d", safeCap, effectiveCeiling)
			}
			if safeCap >= row.HardContextCap {
				t.Fatalf("SafeCap=%d must be strictly below HardContextCap=%d", safeCap, row.HardContextCap)
			}
			if safeCap+row.OutputReserve > row.HardContextCap {
				t.Fatalf("SafeCap+OutputReserve=%d exceeds HardContextCap=%d", safeCap+row.OutputReserve, row.HardContextCap)
			}
			target := row.Target()
			if target < row.MinViableEvidenceTokens || target > safeCap {
				t.Fatalf("Target=%d outside [%d, %d]", target, row.MinViableEvidenceTokens, safeCap)
			}
			if target >= row.HardContextCap {
				t.Fatalf("Target=%d must be strictly below HardContextCap=%d", target, row.HardContextCap)
			}
			if row.RawWindowTarget() {
				t.Fatalf("default row %s unexpectedly flagged as RawWindowTarget", name)
			}
		})
	}

	modelChecks := []string{"fable-1", "haiku-4", "codex-5", "deepseek-v4-flash", ""}
	for _, model := range modelChecks {
		env := EnvelopeForModel(model)
		ceiling := env.HardContextCap - env.OutputReserve
		if env.SafeCap() > ceiling || env.SafeCap() >= env.HardContextCap {
			t.Fatalf("EnvelopeForModel(%q): SafeCap=%d ceiling=%d cap=%d", model, env.SafeCap(), ceiling, env.HardContextCap)
		}
		if env.Target() >= env.HardContextCap {
			t.Fatalf("EnvelopeForModel(%q): Target=%d >= HardContextCap=%d", model, env.Target(), env.HardContextCap)
		}
	}

	generic := GenericTurnEnvelope()
	if generic.Target() > generic.SafeCap() || generic.SafeCap() >= generic.HardContextCap {
		t.Fatalf("GenericTurnEnvelope violated cap: target=%d safeCap=%d hardCap=%d", generic.Target(), generic.SafeCap(), generic.HardContextCap)
	}

	t.Run("boundary_250k_vs_262144", func(t *testing.T) {
		const advertisedCap = 262144
		const outputReserve = 12144
		const expectedEdge = 250000

		cases := []struct {
			name          string
			targetReq     int
			provenance    string
			wantTarget    int
			wantRawTarget bool
		}{
			{
				name:          "just_below_250k_edge",
				targetReq:     expectedEdge - 1,
				provenance:    ProvenanceModeled,
				wantTarget:    expectedEdge - 1,
				wantRawTarget: false,
			},
			{
				name:          "at_250k_edge_unwitnessed",
				targetReq:     expectedEdge,
				provenance:    ProvenanceModeled,
				wantTarget:    expectedEdge,
				wantRawTarget: true,
			},
			{
				name:          "above_250k_and_advertised_cap_clamps_strictly_below_262144",
				targetReq:     advertisedCap + 4096,
				provenance:    ProvenanceModeled,
				wantTarget:    expectedEdge,
				wantRawTarget: true,
			},
			{
				name:          "at_250k_edge_witnessed",
				targetReq:     expectedEdge,
				provenance:    ProvenanceWitnessed,
				wantTarget:    expectedEdge,
				wantRawTarget: false,
			},
		}

		for _, tc := range cases {
			t.Run(tc.name, func(t *testing.T) {
				env := EffectiveContextEnvelope{
					ModelPattern:            "deepseek-v4-flash",
					TaskClass:               "routine-agent-turn",
					HardContextCap:          advertisedCap,
					OutputReserve:           outputReserve,
					MinViableEvidenceTokens: 2000,
					TargetResidentTokens:    tc.targetReq,
					MaxEffectiveTokens:      expectedEdge,
					Provenance:              tc.provenance,
				}
				if got := env.SafeCap(); got != expectedEdge || got >= advertisedCap {
					t.Fatalf("SafeCap=%d, want %d (< %d)", got, expectedEdge, advertisedCap)
				}
				if got := env.Target(); got != tc.wantTarget || got >= advertisedCap {
					t.Fatalf("Target=%d, want %d (< %d)", got, tc.wantTarget, advertisedCap)
				}
				if got := env.RawWindowTarget(); got != tc.wantRawTarget {
					t.Fatalf("RawWindowTarget=%v, want %v", got, tc.wantRawTarget)
				}
			})
		}

		overReserved := EffectiveContextEnvelope{
			HardContextCap: advertisedCap,
			OutputReserve:  advertisedCap + 1,
		}
		if got := overReserved.SafeCap(); got != 0 {
			t.Fatalf("over-reserved SafeCap=%d, want 0", got)
		}
	})
}
