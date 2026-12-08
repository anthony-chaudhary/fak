package witness

import (
	"context"
	"testing"
)

// A Resolver built with a nil git runner (witness.NewWithRunner(nil, dir), as the
// worker-land symptom witness does) must not panic in existing-test mode, where
// parentDeclaresTests calls the git runner directly.
func TestSymptomExistingNilRunnerDoesNotPanic(t *testing.T) {
	ctx := context.Background()

	// Direct: a nil runner handed to parentDeclaresTests falls back to the default git runner.
	declared := func() (out map[string]bool) {
		defer func() {
			if rec := recover(); rec != nil {
				t.Fatalf("parentDeclaresTests panicked on nil runner: %v", rec)
			}
		}()
		return parentDeclaresTests(ctx, nil, t.TempDir(), "HEAD", "HEAD^", []string{"no_such_pkg_test.go"}, []string{"TestNoSuchSymptomName"})
	}()
	if _, ok := declared["TestNoSuchSymptomName"]; !ok {
		t.Fatalf("nil-runner parentDeclaresTests returned no verdict for the requested name")
	}

	// Resolver level: existing-test mode with a nil runner must resolve without panicking.
	defer func() {
		if rec := recover(); rec != nil {
			t.Fatalf("resolver with nil git runner panicked in existing-test mode: %v", rec)
		}
	}()
	r := NewWithRunner(nil, t.TempDir()).WithSymptomExistingPackages([]string{"./internal/witness"})
	r.ResolveSymptomWithDetail(ctx, "nonexistent-symptom-ref-0000", true)
}
