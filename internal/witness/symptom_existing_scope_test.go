package witness

import (
	"context"
	"strings"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/abi"
)

// fak-test:runtime fast est=10ms
// Trunk advances past the pinned base while the worker is in flight: the candidate
// is built on the current trunk tip (its parent), which descends from the base. The
// red-then-green claim is still meaningful there, so the witness must not refuse.
func TestSymptomExistingAcceptsTrunkAdvancedPastBase(t *testing.T) {
	rig := newExistRig(
		map[string]string{"TestAdd": "fail"},
		map[string]string{"TestAdd": "pass"},
	)
	o := existDefaults()
	o.base = "old-base"
	o.baseAncestor = true
	_, outcome, detail := existResolve(t, rig, o)
	if outcome != abi.WitnessConfirmed {
		t.Fatalf("outcome = %v (%s), want confirmed when base is an ancestor of the trunk parent", outcome, detail)
	}
}

// fak-test:runtime fast est=10ms
// A base that is NOT an ancestor of the candidate parent is a real mismatch: the
// red run would reproduce against a different program than the worker diffed.
func TestSymptomExistingRefusesBaseNotAncestorOfParent(t *testing.T) {
	rig := newExistRig(
		map[string]string{"TestAdd": "fail"},
		map[string]string{"TestAdd": "pass"},
	)
	o := existDefaults()
	o.base = "unrelated-base"
	o.baseAncestor = false
	_, outcome, detail := existResolve(t, rig, o)
	if outcome != abi.WitnessRefuted || !strings.Contains(detail, "is not the land base") {
		t.Fatalf("outcome = %v (%s), want refuted base mismatch", outcome, detail)
	}
	if rig.calls != 0 {
		t.Fatalf("base mismatch ran %d go test invocation(s), want 0", rig.calls)
	}
}

// fak-test:runtime fast est=10ms
// Per-test selectors given once for the whole land must scope to their own package:
// TestAdd lives in ./pkg and TestMul lives in ./other. Each selector must match
// somewhere; a package that does not contain a selector's test is not a refusal.
func TestSymptomExistingScopesSelectorsPerPackage(t *testing.T) {
	pkgRig := newExistRig(
		map[string]string{"TestAdd": "fail"},
		map[string]string{"TestAdd": "pass"},
	)
	otherRig := newExistRig(
		map[string]string{"TestMul": "fail"},
		map[string]string{"TestMul": "pass"},
	)
	exec := func(ctx context.Context, dir string, argv ...string) (string, int, error) {
		if len(argv) > 0 && argv[len(argv)-1] == "./other" {
			return otherRig.exec(ctx, dir, argv...)
		}
		return pkgRig.exec(ctx, dir, argv...)
	}
	o := existDefaults()
	o.selectors = []string{"^TestAdd$", "^TestMul$"}
	o.pkgs = []string{"./pkg", "./other"}
	o.treeDirs = []string{"pkg", "other"}
	o.exec = exec
	_, outcome, detail := existResolve(t, pkgRig, o)
	if outcome != abi.WitnessConfirmed {
		t.Fatalf("outcome = %v (%s), want confirmed with per-package selector scope", outcome, detail)
	}
}

// fak-test:runtime fast est=10ms
// A selector that matches no test in ANY selected package is still refused: the
// per-package scope must not hide a typo.
func TestSymptomExistingRefusesSelectorMatchingNoPackage(t *testing.T) {
	pkgRig := newExistRig(
		map[string]string{"TestAdd": "fail"},
		map[string]string{"TestAdd": "pass"},
	)
	otherRig := newExistRig(
		map[string]string{"TestMul": "fail"},
		map[string]string{"TestMul": "pass"},
	)
	exec := func(ctx context.Context, dir string, argv ...string) (string, int, error) {
		if len(argv) > 0 && argv[len(argv)-1] == "./other" {
			return otherRig.exec(ctx, dir, argv...)
		}
		return pkgRig.exec(ctx, dir, argv...)
	}
	o := existDefaults()
	o.selectors = []string{"^TestAdd$", "^TestNope$"}
	o.pkgs = []string{"./pkg", "./other"}
	o.treeDirs = []string{"pkg", "other"}
	o.exec = exec
	_, outcome, detail := existResolve(t, pkgRig, o)
	if outcome != abi.WitnessRefuted || !strings.Contains(detail, "matched no executed test") {
		t.Fatalf("outcome = %v (%s), want refuted unmatched selector", outcome, detail)
	}
}
