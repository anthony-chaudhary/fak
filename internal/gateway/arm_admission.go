package gateway

import (
	"errors"
	"fmt"
	"net/http"
	"strings"
	"time"

	"github.com/anthony-chaudhary/fak/internal/researcharm"
)

const armRefusalCode = "arm_concurrency_saturated"

func writeArmAdmissionRefusal(w http.ResponseWriter, err error) bool {
	if w == nil || err == nil {
		return false
	}
	var sat *researcharm.SaturationError
	if !errors.As(err, &sat) {
		return false
	}

	retry := sat.RetryAfter
	if retry < time.Second {
		retry = time.Second
	}
	w.Header().Set("Retry-After", fmt.Sprintf("%d", int(retry.Round(time.Second).Seconds())))

	message := fmt.Sprintf(
		"research arm %q is at its concurrency ceiling (%d/%d in flight); this request was refused for capacity after waiting %s. Retry after the Retry-After delay, or spread the work across arms / raise the arm ceiling.",
		sat.ArmID, sat.Active, sat.Limit, sat.Waited.Round(time.Millisecond))
	switch {
	case sat.Full:
		message = fmt.Sprintf(
			"research arm %q is at its concurrency ceiling (%d/%d in flight) and its admission queue is full (bound %d, %d waiting); this request was refused without waiting. Retry after the Retry-After delay, or spread the work across arms / raise the arm ceiling.",
			sat.ArmID, sat.Active, sat.Limit, sat.QueueBound, sat.Queued)
	case sat.CtxErr != nil:
		message = fmt.Sprintf(
			"research arm %q is at its concurrency ceiling (%d/%d in flight) and this request's own deadline expired after waiting %s (%v). Retry after the Retry-After delay, or spread the work across arms / raise the arm ceiling.",
			sat.ArmID, sat.Active, sat.Limit, sat.Waited.Round(time.Millisecond), sat.CtxErr)
	}

	writeJSON(w, http.StatusTooManyRequests, map[string]any{
		"error": errObject(http.StatusTooManyRequests, armRefusalCode, message, map[string]any{
			"arm_id":     sat.ArmID,
			"active":     sat.Active,
			"limit":      sat.Limit,
			"queued":     sat.Queued,
			"waited_ms":  sat.Waited.Milliseconds(),
			"queue_full": sat.Full,
		}),
		"reason": sat.Reason(),
	})
	return true
}

func (s *Server) refuseArmAdmission(w http.ResponseWriter, err error) {
	if w == nil || err == nil {
		return
	}
	if writeArmAdmissionRefusal(w, err) {
		return
	}
	w.Header().Set("Retry-After", "1")
	writeErr(w, http.StatusTooManyRequests, err.Error())
}

func (s *Server) writeArmQueueMetrics(b *strings.Builder) {
	c := s.ResearchArmCoordinator()
	if c == nil || b == nil {
		return
	}
	sats := c.Saturations()
	if len(sats) == 0 {
		return
	}

	writeHelpType(b, "fak_gateway_arm_queued_requests",
		"Requests currently WAITING for a concurrency slot on a research arm's bounded admission queue. Nonzero means the arm is saturated and callers are held rather than refused.",
		"gauge")
	writeHelpType(b, "fak_gateway_arm_active_requests",
		"Requests currently in flight per research arm, against that arm's effective concurrency ceiling (fak_gateway_arm_concurrency_limit).",
		"gauge")
	writeHelpType(b, "fak_gateway_arm_concurrency_limit",
		"Effective concurrency ceiling per research arm, from fak arms limit or a lease. 0 means unlimited.",
		"gauge")
	writeHelpType(b, "fak_gateway_arm_waited_total",
		"Cumulative requests that entered a research arm's admission queue (waited for a slot) rather than being admitted immediately. May exceed admitted_after_wait + sheds_total by the callers that abandoned the wait (their own context or client deadline expired), which is neither a grant nor a capacity shed.",
		"counter")
	writeHelpType(b, "fak_gateway_arm_admitted_after_wait_total",
		"Cumulative queued requests that were GRANTED a slot after waiting. A high waited:admitted ratio with a rising shed count means the arm is persistently over capacity, not bursting.",
		"counter")
	writeHelpType(b, "fak_gateway_arm_sheds_total",
		"Cumulative research-arm requests refused for CAPACITY (bounded wait exhausted, or the queue full). Each carries reason ARM_CONCURRENCY_SATURATED. A caller whose own context or deadline expired mid-wait is refused the same typed way but is NOT counted here.",
		"counter")

	for _, sat := range sats {
		lbl := fmt.Sprintf("arm=\"%s\"", promQuote(sat.ArmID))
		fmt.Fprintf(b, "fak_gateway_arm_queued_requests{%s} %d\n", lbl, sat.Queued)
		fmt.Fprintf(b, "fak_gateway_arm_active_requests{%s} %d\n", lbl, sat.Active)
		fmt.Fprintf(b, "fak_gateway_arm_concurrency_limit{%s} %d\n", lbl, sat.Limit)
		fmt.Fprintf(b, "fak_gateway_arm_waited_total{%s} %d\n", lbl, sat.WaitedTotal)
		fmt.Fprintf(b, "fak_gateway_arm_admitted_after_wait_total{%s} %d\n", lbl, sat.AdmittedAfterWait)
		fmt.Fprintf(b, "fak_gateway_arm_sheds_total{%s} %d\n", lbl, sat.ShedsTotal)
	}
}
