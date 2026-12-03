package agent

// loop_continuation_intent_test.go: the runner-path witness for fak#13387. A real
// InKernelPlanner performs a scoped native admission inside the model request the
// armRunner makes, the runner-installed #13386 observer receives the dormant handle,
// and a repeated single tool publishes Prefix + a bounded ArrivingInMillis through the
// session table while the call is outstanding.

import (
	"context"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/radixkv"
	"github.com/anthony-chaudhary/fak/internal/session"
)

// admittingPlanner scripts completions but first runs a real native generation with
// the request ctx, so the observer the runner installed sees a real admission.
type admittingPlanner struct {
	p     *InKernelPlanner
	cfgV  int
	turns []*Completion
	n     int
}

func (a *admittingPlanner) Model() string { return "continuation-intent-model" }

func (a *admittingPlanner) Complete(ctx context.Context, _ []Message, _ []ToolDef, _ ...SampleOpt) (*Completion, error) {
	prompt := synthIDs(a.cfgV, 12, uint64(13387+a.n))
	_, _, _, _, _, _, _, _, err := a.p.generateReusedContextWithBias(ctx, prompt, 3, 0, 0, 0, nil, 0, 0, map[int]bool{}, func(int) bool { return false })
	if err != nil {
		return nil, err
	}
	c := a.turns[a.n]
	if a.n < len(a.turns)-1 {
		a.n++
	}
	return c, nil
}

func toolTurn(calls ...ToolCall) *Completion {
	return &Completion{Message: Message{ToolCalls: calls}, FinishReason: "tool_calls"}
}

func fetchCall(id string) ToolCall {
	return ToolCall{ID: id, Type: "function", Function: Func{Name: toolFetchDoc, Arguments: `{"topic": "baggage"}`}}
}

// fak-test:runtime fast est=500ms lane=default
func TestLoopContinuationIntent(t *testing.T) {
	cfg := tinyCfg()
	newPlanner := func(turns ...*Completion) *admittingPlanner {
		p := reusePlanner(true, false, cfg)
		p.scopedTree = radixkv.WrapScopedWithLocker(p.tree, &p.mu)
		return &admittingPlanner{p: p, cfgV: cfg.VocabSize, turns: turns}
	}
	done := &Completion{Message: Message{Content: "done"}, FinishReason: "stop"}
	// run returns the intent seen at each tool_started, the table, and whether the
	// handle seen then was active.
	run := func(t *testing.T, ap *admittingPlanner, withTree bool, trace string) ([]session.TurnIntent, *session.Table) {
		t.Helper()
		tbl := session.NewTable()
		var seen []session.TurnIntent
		ctx := WithPrefixCacheIdentity(context.Background(), "tenant-a", "agent-a")
		if withTree {
			ctx = WithNativeContinuationTree(ctx, ap.p.scopedTree)
		}
		_, err := RunArm(ctx, ap, "look up the policy", false, 4, nil,
			WithSessionTable(tbl, trace),
			WithProgressObserver(func(ev ProgressEvent) {
				if ev.Kind == ProgressToolStarted {
					seen = append(seen, tbl.Get(trace).Intent)
				}
			}))
		if err != nil {
			t.Fatalf("RunArm: %v", err)
		}
		return seen, tbl
	}

	t.Run("repeated_single_tool_publishes_measured_hint_then_clears", func(t *testing.T) {
		const trace = "intent-13387-repeat"
		seen, tbl := run(t, newPlanner(toolTurn(fetchCall("c1")), toolTurn(fetchCall("c2")), done), true, trace)
		if len(seen) != 2 {
			t.Fatalf("tool starts = %d, want 2", len(seen))
		}
		if !seen[0].IsZero() {
			t.Fatalf("first use intent = %+v, want zero (no measurement yet)", seen[0])
		}
		got := seen[1]
		if got.Prefix == "" || len(got.Prefix) > 64 || got.ArrivingInMillis < 1 || got.ArrivingInMillis > 30000 {
			t.Fatalf("repeat intent = %+v, want bounded Prefix and 1..30000ms", got)
		}
		if after := tbl.Get(trace).Intent; !after.IsZero() {
			t.Fatalf("intent after result = %+v, want zero", after)
		}
	})

	t.Run("multi_tool_turn_stays_zero", func(t *testing.T) {
		seen, _ := run(t, newPlanner(toolTurn(fetchCall("c1")), toolTurn(fetchCall("c2"), fetchCall("c3")), done), true, "intent-13387-multi")
		for i, in := range seen {
			if !in.IsZero() {
				t.Fatalf("start %d intent = %+v, want zero", i, in)
			}
		}
	})

	t.Run("missing_tree_evidence_stays_zero", func(t *testing.T) {
		seen, _ := run(t, newPlanner(toolTurn(fetchCall("c1")), toolTurn(fetchCall("c2")), done), false, "intent-13387-notree")
		for i, in := range seen {
			if !in.IsZero() {
				t.Fatalf("start %d intent = %+v, want zero without admitted continuation identity", i, in)
			}
		}
	})
}
