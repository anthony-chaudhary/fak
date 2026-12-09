package agent

import (
	"errors"
	"net/http"
	"strconv"
	"testing"
)

func TestIdenticalRetryRouterSaturation502Recovers(t *testing.T) {
	t.Setenv("FAK_PLANNER_MAX_ATTEMPTS", "5")
	t.Setenv("FAK_PLANNER_RETRY_BUDGET", "0")
	const body = `{"error":{"message":"routing: no backend attempted: aegis-inkling: skipped backend_saturated; aegis2-inkling: skipped backend_saturated; aegis3-inkling: skipped backend_unproven","type":"router_error","code":"no_backend_attempted","attempts":[{"backend":"aegis-inkling","reason":"backend_saturated"}]}}`
	for _, stream := range []bool{false, true} {
		t.Run("stream="+strconv.FormatBool(stream), func(t *testing.T) {
			srv, posts := agentHardenServer(t, func(n int32, w http.ResponseWriter) {
				if n <= 3 {
					agentHardenStatus(w, http.StatusBadGateway, body)
					return
				}
				agentHardenStatus(w, http.StatusOK, agentHardenOK)
			})
			p := agentHardenPlanner(srv, 1)
			var comp *Completion
			var err error
			if stream {
				comp, err = p.CompleteStream(agentHardenCtx(t), nil, agentHardenMsgs, nil)
			} else {
				comp, err = p.Complete(agentHardenCtx(t), agentHardenMsgs, nil)
			}
			if err != nil {
				t.Fatalf("err = %v, want nil", err)
			}
			if comp == nil || comp.Message.Content != "done" {
				t.Fatalf("comp = %+v, want content done", comp)
			}
			if got := posts.Load(); got != 4 {
				t.Fatalf("POSTs = %d, want 4", got)
			}
		})
	}
}

func TestIdenticalRetryRouterNonSaturation502StillStops(t *testing.T) {
	t.Setenv("FAK_PLANNER_MAX_ATTEMPTS", "5")
	t.Setenv("FAK_PLANNER_RETRY_BUDGET", "0")
	const body = `{"error":{"message":"routing: no backend attempted: aegis3-inkling: skipped backend_unproven","type":"router_error","code":"no_backend_attempted","attempts":[{"backend":"aegis3-inkling","reason":"backend_unproven"}]}}`
	srv, posts := agentHardenServer(t, func(_ int32, w http.ResponseWriter) {
		agentHardenStatus(w, http.StatusBadGateway, body)
	})
	err := agentHardenCall(t, agentHardenPlanner(srv, 1), false)
	if !errors.Is(err, ErrIdenticalRetry) {
		t.Fatalf("err = %v, want ErrIdenticalRetry", err)
	}
	if got := posts.Load(); got != 2 {
		t.Fatalf("POSTs = %d, want 2", got)
	}
}

func TestIsRouterSaturationRejectionCases(t *testing.T) {
	cases := []struct {
		name   string
		status int
		raw    string
		want   bool
	}{
		{
			name:   "backend_saturated_in_attempts",
			status: http.StatusBadGateway,
			raw:    `{"error":{"type":"router_error","code":"no_backend_attempted","message":"routing: no backend attempted","attempts":[{"reason":"backend_saturated"}]}}`,
			want:   true,
		},
		{
			name:   "tenant_saturated_in_message",
			status: http.StatusBadGateway,
			raw:    `{"error":{"type":"router_error","code":"no_backend_attempted","message":"routing: no backend attempted: aegis-inkling: skipped tenant_saturated"}}`,
			want:   true,
		},
		{
			name:   "non_502_status",
			status: http.StatusInternalServerError,
			raw:    `{"error":{"type":"router_error","code":"no_backend_attempted","message":"backend_saturated","attempts":[{"reason":"backend_saturated"}]}}`,
			want:   false,
		},
		{
			name:   "non_router_error_type",
			status: http.StatusBadGateway,
			raw:    `{"error":{"type":"server_error","code":"no_backend_attempted","message":"backend_saturated"}}`,
			want:   false,
		},
		{
			name:   "non_no_backend_attempted_code",
			status: http.StatusBadGateway,
			raw:    `{"error":{"type":"router_error","code":"upstream_failed","message":"backend_saturated"}}`,
			want:   false,
		},
		{
			name:   "malformed_json",
			status: http.StatusBadGateway,
			raw:    `{"error":`,
			want:   false,
		},
		{
			name:   "backend_unproven_only",
			status: http.StatusBadGateway,
			raw:    `{"error":{"type":"router_error","code":"no_backend_attempted","message":"routing: no backend attempted: aegis3: skipped backend_unproven","attempts":[{"reason":"backend_unproven"}]}}`,
			want:   false,
		},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			if got := isRouterSaturationRejection(tc.status, []byte(tc.raw)); got != tc.want {
				t.Fatalf("isRouterSaturationRejection(%d) = %v, want %v", tc.status, got, tc.want)
			}
		})
	}
}
