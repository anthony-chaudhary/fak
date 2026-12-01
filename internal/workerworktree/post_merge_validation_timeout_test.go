package workerworktree

import (
	"context"
	"strings"
	"testing"
)

// fak-test:runtime fast est=1ms
func TestPostMergeValidationDeadlineIsTypedTimeout(t *testing.T) {
	g := isolatedHappyFake().reply("worktree", 0, "")
	res, handled := landIsolated("/trunk", "/wt", "diff --git a/x b/x\n@@\n-o\n+n\n", writeMsg(t, "fix: validate deadline"), []string{"x"}, VerifyHook(func(string) (bool, string) {
		return false, "go test ./x: " + context.DeadlineExceeded.Error()
	}), g.run, g.runEnv)
	if !handled || res.OK || res.Applied || res.Committed {
		t.Fatalf("validation deadline must be a terminal pre-CAS refusal: handled=%v result=%+v", handled, res)
	}
	if res.Code != DisambiguationTimeoutCode || !res.Preserved {
		t.Fatalf("validation deadline must surface the typed timeout code and preserve the worker: %+v", res)
	}
	if !strings.Contains(res.Reason, "post-merge validation deadline exceeded") || !strings.Contains(res.Detail, "--validate-timeout") {
		t.Fatalf("validation deadline must name the phase and the recovery knob: reason=%q detail=%q", res.Reason, res.Detail)
	}
	if !strings.Contains(res.Detail, context.DeadlineExceeded.Error()) {
		t.Fatalf("validation deadline must keep the verifier evidence: detail=%q", res.Detail)
	}
	if calls := g.trunkCASCalls("refs/heads/main"); len(calls) != 0 {
		t.Fatalf("validation deadline moved trunk: %v", calls)
	}
	if res.RecoveryRef == "" {
		t.Fatalf("validation deadline must retain the anchored recovery ref: %+v", res)
	}
}

// fak-test:runtime fast est=1ms
func TestPostMergeValidationVerdictKeepsReconciliationCode(t *testing.T) {
	g := isolatedHappyFake().reply("worktree", 0, "")
	res, handled := landIsolated("/trunk", "/wt", "diff --git a/x b/x\n@@\n-o\n+n\n", writeMsg(t, "fix: validate verdict"), []string{"x"}, VerifyHook(func(string) (bool, string) {
		return false, "candidate build failed"
	}), g.run, g.runEnv)
	if !handled || res.Code != LandResultReconciliationRequired || !res.Preserved {
		t.Fatalf("a real validation verdict must keep the reconciliation code: handled=%v result=%+v", handled, res)
	}
	if strings.Contains(res.Reason, "deadline") {
		t.Fatalf("a real verdict must not be reclassified as a timeout: %q", res.Reason)
	}
}
