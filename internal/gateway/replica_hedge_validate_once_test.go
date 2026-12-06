package gateway

import (
	"context"
	"errors"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/anthony-chaudhary/fak/internal/agent"
)

func TestReplicaHedgeValidatesEachAttemptOnce(t *testing.T) {
	t.Run("early_primary_valid", func(t *testing.T) {
		var mu sync.Mutex
		calls := map[string]int{}
		pol := eligibleHedgePolicy(nil)
		pol.Delay = 200 * time.Millisecond
		pol.Validate = func(c *agent.Completion) error {
			mu.Lock()
			calls[c.Message.Content]++
			n := calls[c.Message.Content]
			mu.Unlock()
			if n > 1 {
				return errors.New("validated more than once")
			}
			return nil
		}
		router := hedgeRouter(
			&hedgeTestPlanner{model: "same", result: completion("ok-primary")},
			&hedgeTestPlanner{model: "same", result: completion("ok-hedge")},
			pol,
		)
		got, err := router.Complete(context.Background(), []agent.Message{{Role: agent.RoleUser, Content: "hi"}}, nil, zeroTemperatureOpt())
		if err != nil {
			t.Fatalf("Complete error: %v", err)
		}
		if got == nil || got.Message.Content != "ok-primary" {
			t.Fatalf("got = %+v, want ok-primary", got)
		}
		if calls["ok-primary"] != 1 {
			t.Fatalf("validate calls = %v, want ok-primary:1", calls)
		}
	})

	t.Run("hedged_both_invalid_validate_once_each", func(t *testing.T) {
		var mu sync.Mutex
		calls := map[string]int{}
		pol := eligibleHedgePolicy(nil)
		pol.Delay = 10 * time.Millisecond
		pol.Validate = func(c *agent.Completion) error {
			mu.Lock()
			calls[c.Message.Content]++
			mu.Unlock()
			return errors.New("rejected")
		}
		router := hedgeRouter(
			&hedgeTestPlanner{model: "same", delay: 30 * time.Millisecond, result: completion("bad-0")},
			&hedgeTestPlanner{model: "same", delay: 5 * time.Millisecond, result: completion("bad-1")},
			pol,
		)
		_, err := router.Complete(context.Background(), []agent.Message{{Role: agent.RoleUser, Content: "hi"}}, nil, zeroTemperatureOpt())
		if err == nil || !strings.Contains(err.Error(), "primary=invalid_completion") || !strings.Contains(err.Error(), "hedge=invalid_completion") {
			t.Fatalf("err = %v, want primary=invalid_completion; hedge=invalid_completion", err)
		}
		if calls["bad-0"] != 1 || calls["bad-1"] != 1 {
			t.Fatalf("validate calls = %v, want bad-0:1 and bad-1:1", calls)
		}
	})

	t.Run("hedged_winner_validated_once", func(t *testing.T) {
		var mu sync.Mutex
		calls := map[string]int{}
		pol := eligibleHedgePolicy(nil)
		pol.Delay = 10 * time.Millisecond
		pol.Validate = func(c *agent.Completion) error {
			mu.Lock()
			calls[c.Message.Content]++
			n := calls[c.Message.Content]
			mu.Unlock()
			if n > 1 {
				return errors.New("validated more than once")
			}
			return nil
		}
		router := hedgeRouter(
			&hedgeTestPlanner{model: "same", delay: 80 * time.Millisecond, result: completion("slow-primary")},
			&hedgeTestPlanner{model: "same", delay: 5 * time.Millisecond, result: completion("fast-hedge")},
			pol,
		)
		got, err := router.Complete(context.Background(), []agent.Message{{Role: agent.RoleUser, Content: "hi"}}, nil, zeroTemperatureOpt())
		if err != nil {
			t.Fatalf("Complete error: %v", err)
		}
		if got == nil || got.Message.Content != "fast-hedge" {
			t.Fatalf("got = %+v, want fast-hedge", got)
		}
		if calls["fast-hedge"] != 1 {
			t.Fatalf("validate calls = %v, want fast-hedge:1", calls)
		}
	})
}
