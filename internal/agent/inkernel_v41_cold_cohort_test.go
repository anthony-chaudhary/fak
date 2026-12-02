package agent

import (
	"context"
	"errors"
	"reflect"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/model"
)

func TestV41ColdCohortCoordinatorDecline(t *testing.T) {
	t.Setenv("FAK_V41_COLD_COHORT", "1")
	planner := &InKernelPlanner{m: &model.Model{}}
	var order []int
	var requests []*inKernelCoalesceRequest
	for i := 1; i <= 3; i++ {
		request := v41CoordinatorRequest(context.Background(), func(ctx context.Context) (inKernelGenerateResult, error) {
			order = append(order, i)
			session := &model.Session{}
			reply, offered := offerV41ColdPrefill(ctx, session, []int{i})
			if !offered || !reply.serial || reply.err != nil {
				return inKernelGenerateResult{}, errors.New("expected clean serial fallback")
			}
			if _, again := offerV41ColdPrefill(ctx, session, []int{i}); again {
				return inKernelGenerateResult{}, errors.New("second offer on a continued request")
			}
			order = append(order, -i)
			return inKernelGenerateResult{}, nil
		})
		requests = append(requests, request)
	}
	fatal := planner.runV41DecodeCohortCore(requests, inKernelV41DriverForLanes)
	if fatal != nil {
		t.Fatal(fatal.value)
	}
	for _, request := range requests {
		if out := <-request.result; out.err != nil {
			t.Fatal(out.err)
		}
	}
	if want := []int{1, 2, 3, -1, -2, -3}; !reflect.DeepEqual(order, want) {
		t.Fatalf("request preparation/resumption order %v, want %v", order, want)
	}
	if v41ColdOfferChannel(1) != nil {
		t.Fatal("single request entered cold-cohort admission")
	}
}

func TestV41ColdCohortSelectedResult(t *testing.T) {
	offers := []*v41ColdOffer{{}, {}}
	replies, fatal := resolveV41ColdOffers(offers, func(input []model.V41ColdPrefillLane) (model.V41BatchResult, error) {
		return model.V41BatchResult{Selected: true, Lanes: []model.V41BatchLaneResult{
			{ID: input[0].ID, Logits: []float32{7}, Committed: true},
			{ID: input[1].ID, Err: context.Canceled},
		}}, nil
	})
	if fatal != nil || replies[0].serial || !reflect.DeepEqual(replies[0].logits, []float32{7}) ||
		replies[1].serial || !errors.Is(replies[1].err, context.Canceled) {
		t.Fatalf("selected replies=%+v panic=%v", replies, fatal)
	}
	replies, fatal = resolveV41ColdOffers(offers, func([]model.V41ColdPrefillLane) (model.V41BatchResult, error) {
		panic("unknown device panic")
	})
	if fatal != "unknown device panic" || replies[0].serial || replies[0].err == nil || replies[1].err == nil {
		t.Fatalf("panic replies=%+v panic=%v", replies, fatal)
	}
}
