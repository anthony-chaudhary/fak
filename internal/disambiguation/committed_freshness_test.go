package disambiguation

import (
	"errors"
	"os"
	"path/filepath"
	"testing"
)

func TestEvaluateCommittedFreshnessVerdicts(t *testing.T) {
	tests := []struct {
		name               string
		committed, overlay []byte
		probeErr           error
		verdict            CommittedFreshnessVerdict
	}{
		{"clean", []byte("same"), []byte("same"), nil, CommittedFreshnessClean},
		{"overlay drift", []byte("committed"), []byte("overlay"), nil, CommittedFreshnessOverlayDrift},
		{"unavailable", nil, nil, errors.New("git unavailable"), CommittedFreshnessUnavailable},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got := EvaluateCommittedFreshness(tt.committed, tt.overlay, tt.probeErr)
			if got.Verdict != tt.verdict {
				t.Fatalf("verdict=%q want %q", got.Verdict, tt.verdict)
			}
			if tt.verdict == CommittedFreshnessClean && (!got.CommittedClean || got.OverlayDrift || !got.ProbeAvailable) {
				t.Fatalf("clean report=%+v", got)
			}
			if tt.verdict == CommittedFreshnessOverlayDrift && (!got.CommittedClean || !got.OverlayDrift || !got.ProbeAvailable) {
				t.Fatalf("drift report=%+v", got)
			}
			if tt.verdict == CommittedFreshnessUnavailable && (got.CommittedClean || got.OverlayDrift || got.ProbeAvailable || got.Reason == "") {
				t.Fatalf("unavailable report=%+v", got)
			}
		})
	}
}

func TestCommittedFreshnessSymbols(t *testing.T) {
	root := t.TempDir()
	if err := os.MkdirAll(filepath.Join(root, "pkg"), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.MkdirAll(filepath.Join(root, "docs"), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(root, "pkg", "sym.go"), []byte("package pkg\nfunc LiveSymbol() {}\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(root, "docs", "glossary.md"), []byte("# Glossary\n\n## Live Anchor\n"), 0o644); err != nil {
		t.Fatal(err)
	}

	req := true
	forbidden := false
	makeEntry := func(term, sym, anchor string) Entry {
		return Entry{
			Schema:     EntrySchemaVersion,
			Identity:   Identity{CanonicalTerm: term, Aliases: []string{"alias-" + term}},
			Definition: "Canonical definition for " + term,
			Contrasts: []Contrast{{
				CanonicalTerm:       "other-term",
				Explanation:         "Distinct from other-term.",
				RequiredPair:        &req,
				ForbiddenConflation: &forbidden,
			}},
			Scope: Scope{Kind: "package", Value: "pkg"},
			Owner: Owner{Leaf: "disambiguation", Lane: "disambiguation"},
			Sources: []SourceWitness{
				{
					Kind:      SourceKindGoSource,
					Locator:   "pkg/sym.go",
					Revision:  "HEAD",
					CheckedAt: "2026-12-03T00:00:00Z",
					Probe:     "public-symbol/1",
					Reference: &PublicReference{Kind: ReferenceKindGoSymbol, Name: sym},
				},
				{
					Kind:      SourceKindDocument,
					Locator:   "docs/glossary.md#" + anchor,
					Revision:  "HEAD",
					CheckedAt: "2026-12-03T00:00:00Z",
					Probe:     "public-doc/1",
					Reference: &PublicReference{Kind: ReferenceKindDocAnchor, Name: anchor},
				},
			},
			Freshness: Freshness{Verdict: FreshnessFresh, ReasonCode: FreshnessReasonSourceCurrent, CheckedAt: "2026-12-03T00:00:00Z", Probe: "public/1"},
			Lifecycle: Lifecycle{Class: LifecycleCurrent, Rollout: RolloutOn},
		}
	}

	clean := EvaluateCommittedSymbols(root, []Entry{makeEntry("live-term", "LiveSymbol", "live-anchor")})
	if !clean.Clean || clean.StaleCount != 0 || clean.Checked != 1 {
		t.Fatalf("expected clean symbol report, got %+v", clean)
	}

	stale := EvaluateCommittedSymbols(root, []Entry{makeEntry("stale-term", "MissingSymbol", "live-anchor")})
	if stale.Clean || stale.StaleCount != 1 || len(stale.Findings) != 1 || stale.Findings[0].ReasonCode != FreshnessReasonPublicSymbolMissing {
		t.Fatalf("expected stale symbol finding, got %+v", stale)
	}
}
