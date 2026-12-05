package gateway

import (
	"context"
	"errors"

	"github.com/anthony-chaudhary/fak/internal/model"
)

const (
	// WarmupFailurePanic: a boot-probe planner call panicked (ErrWarmupPanic).
	WarmupFailurePanic   = "warmup_panic"
	WarmupFailureTimeout = "warmup_timeout"
	// WarmupFailureCanceled: the serve context was cancelled or expired mid-warmup.
	WarmupFailureCanceled       = "canceled"
	WarmupFailureBackendRefused = "backend_refused"
	// WarmupFailureBackendError: any other error from the backend warmup forward.
	WarmupFailureBackendError = "backend_error"
	// WarmupFailureCoherenceProbe: the known-answer coherence probe errored.
	WarmupFailureCoherenceProbe = "coherence_probe_error"
	WarmupFailureKVCapacity     = "kv_capacity_unavailable"
)

func classifyWarmupFailure(err error, fallback string) string {
	switch {
	case errors.Is(err, ErrWarmupPanic):
		return WarmupFailurePanic
	case errors.Is(err, ErrWarmupTimeout):
		return WarmupFailureTimeout
	case errors.Is(err, context.Canceled), errors.Is(err, context.DeadlineExceeded):
		return WarmupFailureCanceled
	}
	var capErr *fixedWarmupCapacityError
	if errors.As(err, &capErr) {
		return WarmupFailureKVCapacity
	}
	if fallback != "" {
		return fallback
	}
	if isTypedBackendRefusal(err) {
		return WarmupFailureBackendRefused
	}
	return WarmupFailureBackendError
}

func isTypedBackendRefusal(err error) bool {
	var forward *model.BackendForwardOperationError
	var projection *model.V41ProjectionOperationError
	var expert *model.V41ExpertOperationError
	var stage *model.V41ForwardError
	_, v41 := model.V41RefusalSiteOf(err)
	return v41 ||
		errors.As(err, &forward) ||
		errors.As(err, &projection) ||
		errors.As(err, &expert) ||
		errors.As(err, &stage) ||
		errors.Is(err, model.ErrV41PrefillLatency) ||
		errors.Is(err, model.ErrV4FlashAttentionUnimplemented) ||
		errors.Is(err, model.ErrV4FlashAttentionRatioInvalid) ||
		errors.Is(err, model.ErrV41NativeUnsupported)
}

func (s *Server) failWarmup(err error, fallback string) error {
	if err == nil {
		return nil
	}
	message := ErrWarmupPanic.Error()
	if !errors.Is(err, ErrWarmupPanic) {
		message = scrubForbiddenDetail(err.Error())
	}
	s.warmup.markFailed(classifyWarmupFailure(err, fallback), message)
	if site, ok := model.V41RefusalSiteOf(err); ok {
		s.warmup.markFailedSite(site)
	}
	return err
}

func (g *warmupGate) markFailedSite(site model.V41RefusalSite) {
	g.mu.Lock()
	defer g.mu.Unlock()
	if !g.armed || g.complete || !g.failed {
		return
	}
	g.failSite = &site
}

// failureSite reports the recorded forward-refusal site of a held failed gate.
func (g *warmupGate) failureSite() (model.V41RefusalSite, bool) {
	g.mu.Lock()
	defer g.mu.Unlock()
	if !g.armed || g.complete || !g.failed || g.failSite == nil {
		return model.V41RefusalSite{}, false
	}
	return *g.failSite, true
}

func (g *warmupGate) markFailed(reason, message string) {
	g.mu.Lock()
	defer g.mu.Unlock()
	if !g.armed || g.complete {
		return
	}
	g.failed, g.failReason, g.failMessage, g.failSite = true, reason, message, nil
}

func (s *Server) WarmupFailure() (reason, message string, failed bool) {
	if s == nil {
		return "", "", false
	}
	return s.warmup.failure()
}

// failure reports the recorded terminal failure while the gate is still held.
func (g *warmupGate) failure() (reason, message string, failed bool) {
	g.mu.Lock()
	defer g.mu.Unlock()
	if !g.armed || g.complete || !g.failed {
		return "", "", false
	}
	return g.failReason, g.failMessage, true
}
