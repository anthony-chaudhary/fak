package ctxmmu_test

import (
	"bytes"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/abi"
	"github.com/anthony-chaudhary/fak/internal/ctxmmu"
	"github.com/anthony-chaudhary/fak/internal/ctxplan"
)

func makeBoundHistory(residentTokens []int, nonResidentTokens []int) []ctxmmu.TokenPage {
	pages := make([]ctxmmu.TokenPage, 0, len(residentTokens)+len(nonResidentTokens))
	var id uint64 = 1
	for i, tok := range residentTokens {
		pages = append(pages, ctxmmu.TokenPage{
			ID:        id,
			TurnIndex: i + 1,
			Kind:      ctxmmu.PageKindUser,
			Role:      "user",
			Content:   []byte("resident-turn-content"),
			Tokens:    tok,
			Resident:  true,
		})
		id++
	}
	for i, tok := range nonResidentTokens {
		pages = append(pages, ctxmmu.TokenPage{
			ID:        id,
			TurnIndex: len(residentTokens) + i + 1,
			Kind:      ctxmmu.PageKindToolResult,
			Role:      "tool",
			ToolName:  "read",
			Content:   []byte("paged-out-content"),
			Tokens:    tok,
			Resident:  false,
		})
		id++
	}
	return pages
}

func snapshotPages(pages []ctxmmu.TokenPage) []ctxmmu.TokenPage {
	cp := make([]ctxmmu.TokenPage, len(pages))
	for i := range pages {
		cp[i] = pages[i]
		cp[i].Content = bytes.Clone(pages[i].Content)
	}
	return cp
}

func assertHistoryIntact(t *testing.T, want, got []ctxmmu.TokenPage) {
	t.Helper()
	if len(got) != len(want) {
		t.Fatalf("history length changed: got %d, want %d", len(got), len(want))
	}
	for i := range want {
		if got[i].ID != want[i].ID ||
			got[i].TurnIndex != want[i].TurnIndex ||
			got[i].Kind != want[i].Kind ||
			got[i].Role != want[i].Role ||
			got[i].Tokens != want[i].Tokens ||
			got[i].Resident != want[i].Resident ||
			!bytes.Equal(got[i].Content, want[i].Content) {
			t.Fatalf("history page %d mutated: got %+v, want %+v", i, got[i], want[i])
		}
	}
}

func TestResidentBound_BelowAtOverAndNonLossy(t *testing.T) {
	// Large-window envelope (e.g. local DeepSeek V4 Flash: 300k cap, 32k reserve -> 268k usable),
	// so the ~250k default bound sits strictly below HardContextCap - OutputReserve.
	largeEnv := ctxplan.EffectiveContextEnvelope{
		ModelPattern:   "*deepseek*",
		TaskClass:      "routine-agent-turn",
		HardContextCap: 300000,
		OutputReserve:  32000,
	}
	bound := ctxmmu.DefaultResidentBound().WithEnvelope(largeEnv)
	if got := bound.EffectiveLimit(); got != ctxmmu.DefaultResidentContextBound {
		t.Fatalf("EffectiveLimit = %d, want %d", got, ctxmmu.DefaultResidentContextBound)
	}
	if bound.EffectiveLimit() >= largeEnv.HardContextCap-largeEnv.OutputReserve {
		t.Fatalf("EffectiveLimit %d must be strictly below HardContextCap-OutputReserve (%d)",
			bound.EffectiveLimit(), largeEnv.HardContextCap-largeEnv.OutputReserve)
	}

	mmu := ctxmmu.NewWithLimit(4)
	defer mmu.Close()

	tests := []struct {
		name              string
		residentTokens    []int
		nonResidentTokens []int
		wantAdmit         bool
		wantReason        abi.ReasonCode
		wantToken         string
		wantResident      int
	}{
		{
			name:              "below_bound_admits",
			residentTokens:    []int{100000, 149999},
			nonResidentTokens: []int{50000}, // paged-out pages do not count as resident
			wantAdmit:         true,
			wantReason:        abi.ReasonNone,
			wantToken:         "",
			wantResident:      249999,
		},
		{
			name:              "at_bound_refuses",
			residentTokens:    []int{125000, 125000},
			nonResidentTokens: []int{1000},
			wantAdmit:         false,
			wantReason:        abi.ReasonOversize,
			wantToken:         "OVERSIZE",
			wantResident:      250000,
		},
		{
			name:              "over_bound_refuses",
			residentTokens:    []int{200000, 60000},
			nonResidentTokens: nil,
			wantAdmit:         false,
			wantReason:        abi.ReasonOversize,
			wantToken:         "OVERSIZE",
			wantResident:      260000,
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			history := makeBoundHistory(tc.residentTokens, tc.nonResidentTokens)
			before := snapshotPages(history)

			dec := mmu.EnforceResidentBound(bound, history)
			if dec.Admit != tc.wantAdmit {
				t.Fatalf("Admit = %v, want %v (decision=%+v)", dec.Admit, tc.wantAdmit, dec)
			}
			if dec.Reason != tc.wantReason {
				t.Fatalf("Reason = %v, want %v", dec.Reason, tc.wantReason)
			}
			if dec.ReasonToken != tc.wantToken {
				t.Fatalf("ReasonToken = %q, want %q", dec.ReasonToken, tc.wantToken)
			}
			if dec.ResidentTokens != tc.wantResident {
				t.Fatalf("ResidentTokens = %d, want %d", dec.ResidentTokens, tc.wantResident)
			}
			if dec.BoundTokens != ctxmmu.DefaultResidentContextBound {
				t.Fatalf("BoundTokens = %d, want %d", dec.BoundTokens, ctxmmu.DefaultResidentContextBound)
			}
			if !dec.Admit {
				code, ok := abi.ReasonByName(dec.ReasonToken)
				if !ok || code != dec.Reason {
					t.Fatalf("refusal token %q not in closed abi vocabulary (code=%v ok=%v)", dec.ReasonToken, code, ok)
				}
			}

			// Non-lossy invariant: neither the input slice nor returned History may be mutated or truncated.
			assertHistoryIntact(t, before, history)
			assertHistoryIntact(t, before, dec.History)
		})
	}
}

func TestResidentBound_StrictlyBelowEnvelopeForModel(t *testing.T) {
	models := []string{"", "fable", "haiku", "codex"}
	for _, model := range models {
		env := ctxplan.EnvelopeForModel(model)
		hardMinusReserve := env.HardContextCap - env.OutputReserve

		// Default ~250k bound clamped against EnvelopeForModel.
		bDefault := ctxmmu.DefaultResidentBound().WithModel(model)
		if got := bDefault.EffectiveLimit(); got >= hardMinusReserve {
			t.Errorf("model=%q: default EffectiveLimit %d >= HardContextCap-OutputReserve %d", model, got, hardMinusReserve)
		}
		if got := bDefault.EffectiveLimit(); got <= 0 {
			t.Errorf("model=%q: default EffectiveLimit %d <= 0", model, got)
		}

		// Caller requesting above hardCap-reserve is still clamped strictly below by construction.
		bOver := ctxmmu.ResidentBound{MaxTokens: env.HardContextCap}.WithModel(model)
		if got := bOver.EffectiveLimit(); got != hardMinusReserve-1 {
			t.Errorf("model=%q: over-requested EffectiveLimit = %d, want %d", model, got, hardMinusReserve-1)
		}
	}
}

func TestResidentBound_ZeroUsableWindowFailsClosed(t *testing.T) {
	b := ctxmmu.DefaultResidentBound().WithEnvelope(ctxplan.EffectiveContextEnvelope{
		HardContextCap: 32000,
		OutputReserve:  32000,
	})
	if got := b.EffectiveLimit(); got != 0 {
		t.Fatalf("EffectiveLimit = %d, want 0", got)
	}
	dec := b.Enforce(nil)
	if dec.Admit || dec.Reason != abi.ReasonOversize || dec.ReasonToken != "OVERSIZE" {
		t.Fatalf("expected fail-closed OVERSIZE refusal, got %+v", dec)
	}
}
