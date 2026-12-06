package main

import (
	"strings"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/gatewayusageledger"
)

func TestFoldFleetUsageByPrincipal(t *testing.T) {
	rows := []gatewayusageledger.Row{
		{
			Kind:        "exit",
			SessionType: "serve",
			SessionID:   "s-alice",
			Principal:   "alice",
			Counters:    gatewayusageledger.Counters{InputTokens: 120, OutputTokens: 30, Submits: 2},
		},
		{
			Kind:        "exit",
			SessionType: "serve",
			SessionID:   "s-bob",
			Principal:   "bob",
			Counters:    gatewayusageledger.Counters{InputTokens: 450, OutputTokens: 90, Submits: 5},
		},
		{
			Kind:        "exit",
			SessionType: "serve",
			SessionID:   "s-anon",
			Counters:    gatewayusageledger.Counters{InputTokens: 10, OutputTokens: 5, Submits: 1},
		},
	}

	fold := foldFleetUsage(rows)
	if len(fold.ByPrincipal) != 2 {
		t.Fatalf("got %d principals, want 2", len(fold.ByPrincipal))
	}
	if fold.ByPrincipal["alice"].InputTokens != 120 || fold.ByPrincipal["bob"].InputTokens != 450 {
		t.Fatalf("unexpected principal rollups: alice=%+v bob=%+v", fold.ByPrincipal["alice"], fold.ByPrincipal["bob"])
	}

	w := newPromWriter()
	renderFleetUsageExposition(w, fold, 10, 0)
	out := w.b.String()
	for _, want := range []string{
		`fak_fleet_usage_by_principal_input_tokens{principal="alice"} 120`,
		`fak_fleet_usage_by_principal_input_tokens{principal="bob"} 450`,
	} {
		if !strings.Contains(out, want) {
			t.Fatalf("exposition missing %q:\n%s", want, out)
		}
	}
}
