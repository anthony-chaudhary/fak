package gateway

import (
	"context"
	"encoding/json"
	"strings"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/agent"
	"github.com/anthony-chaudhary/fak/internal/ctxplan"
)

func restoreBannerPresent(s string) bool {
	return strings.Contains(s, "[fak: restored context")
}

func TestServedRestoreBannerOnRestoreToolCall(t *testing.T) {
	srv := newTestServer(t)
	const trace = "pi-restore-wellformed"
	id := ctxplan.Digest([]byte("the dropped originating task"))
	srv.stashRestore(trace, id, "originating task", []byte("the dropped originating task"))

	args, err := json.Marshal(ContextRestoreRequest{ID: id})
	if err != nil {
		t.Fatalf("marshal: %v", err)
	}
	calls := []agent.ToolCall{{
		ID: "c-restore", Type: "function",
		Function: agent.Func{Name: "fak_context_restore", Arguments: string(args)},
	}}

	kept, adjs, _, served, hits := srv.adjudicateProposedServed(context.Background(), calls, trace)

	if hits != 1 {
		t.Fatalf("served hits = %d, want 1 (the restoring call is a served hit)", hits)
	}
	if len(kept) != 0 {
		t.Fatalf("kept = %d calls, want 0 (a served hit is not forwarded)", len(kept))
	}
	if !restoreBannerPresent(served) {
		t.Fatalf("served text %q lacks the restore banner the model depends on", served)
	}
	if !strings.Contains(served, id) {
		t.Fatalf("banner %q must name the requested handle %s", served, id)
	}
	if len(adjs) != 1 || adjs[0].Verdict.Reason != "SERVED_INLINE" {
		t.Fatalf("adjudication = %+v, want one SERVED_INLINE", adjs)
	}
}

func TestServedRestoreBannerAbsentForShellShapedCall(t *testing.T) {
	srv := newTestServer(t)
	const trace = "pi-restore-shellshape"
	id := ctxplan.Digest([]byte("a stashed span the model never legitimately asked for"))
	srv.stashRestore(trace, id, "stashed span", []byte("a stashed span the model never legitimately asked for"))

	calls := []agent.ToolCall{{
		ID: "c-bash", Type: "function",
		Function: agent.Func{
			Name:      "bash",
			Arguments: `{"command":"cd C:/work/fak-private && go run ./cmd/fak-sync context restore ` + id + ` 2>&1 | head -120"}`,
		},
	}}

	_, _, _, served, hits := srv.adjudicateProposedServed(context.Background(), calls, trace)

	if hits != 0 {
		t.Fatalf("served hits = %d, want 0: a bash call is not a guard-served restore", hits)
	}
	if restoreBannerPresent(served) {
		t.Fatalf("guard fabricated a restore banner for a shell call: %q", served)
	}
}

func TestServedRestoreBannerNeverNamesAnUnrequestedHandle(t *testing.T) {
	srv := newTestServer(t)
	const trace = "pi-restore-fabrication"
	const observedHandle = "d43f9a170e2f039d7170365c7b964c0af76033d6a43440f9d3fd6f15f7b15893"
	srv.stashRestore(trace, observedHandle, "the span the model saw advertised", []byte("stashed span body"))

	calls := []agent.ToolCall{{
		ID: "c-fabricate", Type: "function",
		Function: agent.Func{
			Name:      "bash",
			Arguments: `{"command":"go run ./cmd/fak-sync context restore ` + observedHandle + `"}`,
		},
	}}

	_, _, _, served, hits := srv.adjudicateProposedServed(context.Background(), calls, trace)

	if hits != 0 || restoreBannerPresent(served) {
		t.Fatalf("a non-restore call must not yield a restore banner (hits=%d served=%q)", hits, served)
	}
}
