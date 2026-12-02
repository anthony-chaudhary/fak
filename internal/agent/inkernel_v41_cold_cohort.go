package agent

import (
	"context"
	"errors"
	"os"

	"github.com/anthony-chaudhary/fak/internal/model"
)

type v41ColdPrefillKey struct{}

// Each request may offer its first whole prefill once. The coordinator resumes
// request tails one at a time because they may also use the device.
type v41ColdPrefillSlot struct {
	offers chan<- *v41ColdOffer
}

type v41ColdOffer struct {
	lane   model.V41ColdPrefillLane
	resume chan v41ColdReply
}

type v41ColdReply struct {
	logits []float32
	err    error
	serial bool
}

func offerV41ColdPrefill(ctx context.Context, s inKernelPrefillSession, ids []int) (v41ColdReply, bool) {
	slot, _ := ctx.Value(v41ColdPrefillKey{}).(*v41ColdPrefillSlot)
	session, ok := s.(*model.Session)
	if slot == nil || slot.offers == nil || !ok || len(ids) == 0 {
		return v41ColdReply{}, false
	}
	offer := &v41ColdOffer{
		lane:   model.V41ColdPrefillLane{Context: ctx, Session: session, IDs: ids},
		resume: make(chan v41ColdReply),
	}
	slot.offers <- offer
	slot.offers = nil
	reply := <-offer.resume
	return reply, true
}

type v41ColdSubmission func([]model.V41ColdPrefillLane) (model.V41BatchResult, error)

func v41ColdOfferChannel(size int) chan *v41ColdOffer {
	if size > 1 && os.Getenv("FAK_V41_COLD_COHORT") == "1" {
		return make(chan *v41ColdOffer)
	}
	return nil
}

func resolveV41ColdOffers(offers []*v41ColdOffer, submit v41ColdSubmission) (replies []v41ColdReply, panicValue any) {
	replies = make([]v41ColdReply, len(offers))
	if len(offers) < 2 {
		for i := range replies {
			replies[i].serial = true
		}
		return replies, nil
	}
	defer func() {
		if value := recover(); value != nil {
			cause, known := recoverDevicePanic(value)
			if !known {
				panicValue = value
				cause = errInKernelV41CohortAborted
			}
			for i := range replies {
				replies[i] = v41ColdReply{err: cause}
			}
		}
	}()
	lanes := make([]model.V41ColdPrefillLane, len(offers))
	for i, offer := range offers {
		lanes[i] = offer.lane
		lanes[i].ID = uint64(i + 1)
	}
	result, err := submit(lanes)
	for !result.Selected && errors.Is(err, model.ErrV41BatchBusy) {
		if !v41ColdUntouched(result) {
			break
		}
		// A busy result owns nothing. Wait without blocking request cleanup on a
		// non-cancellable mutex. Recheck every lane before trying the owner again.
		cancelled := false
		for _, lane := range lanes {
			if lane.Context != nil && lane.Context.Err() != nil {
				cancelled = true
				break
			}
		}
		if cancelled {
			err = model.ErrV41BatchUnavailable
			break
		}
		_ = inKernelV41BusyWait(context.Background())
		result, err = submit(lanes)
	}
	serial := !result.Selected && errors.Is(err, model.ErrV41BatchUnavailable) && v41ColdUntouched(result)
	for i := range replies {
		switch {
		case serial:
			replies[i].serial = true
		case result.Selected && len(result.Lanes) == len(lanes) && result.Lanes[i].ID == lanes[i].ID:
			row := result.Lanes[i]
			if row.Err != nil {
				replies[i].err = row.Err
			} else if row.Committed && len(row.Logits) > 0 && err == nil {
				replies[i].logits = row.Logits
			} else {
				replies[i].err = errors.Join(errInKernelV41CohortAborted, err)
			}
		default:
			replies[i].err = errors.Join(errInKernelV41CohortAborted, err)
		}
	}
	return replies, nil
}

func v41ColdUntouched(result model.V41BatchResult) bool {
	for _, lane := range result.Lanes {
		if lane.Committed || lane.Err != nil || len(lane.Logits) != 0 {
			return false
		}
	}
	return true
}
