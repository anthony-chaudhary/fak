package gateway

import (
	"net/http"
	"strings"

	"github.com/anthony-chaudhary/fak/internal/agent"
)

const (
	HeaderFeaturesEnabled   = "X-Fak-Features-Enabled"
	HeaderFeaturesUsed      = "X-Fak-Features-Used"
	HeaderFeaturesUsedFinal = "X-Fak-Features-Used-Final"
)

func (s *Server) withFeatureActivations(next http.Handler) http.Handler {
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/v1/chat/completions", "/v1/messages", "/v1/fak/syscall":
		default:
			next.ServeHTTP(w, r)
			return
		}
		tracker := NewFeatureActivationTracker(s.FeatureSnapshot())
		r = r.WithContext(WithFeatureActivationTracker(r.Context(), tracker))
		r = r.WithContext(agent.WithNativeCompactionObserver(r.Context(), func(observation agent.NativeCompactionObservation) {
			if observation.DroppedMessages > 0 {
				tracker.RecordActivation(FeatureCompactHistory, FeatureOutcomeUsed)
			}
		}))
		wrapped, finish := newFeatureActivationResponseWriter(w, tracker)
		next.ServeHTTP(wrapped, r)
		snapshot, first := finish()
		if first && s.metrics != nil {
			s.metrics.featureActivations.ObserveFinal(snapshot)
		}
	})
}

func newFeatureActivationResponseWriter(w http.ResponseWriter, tracker *FeatureActivationTracker) (http.ResponseWriter, func() (FeatureActivationSnapshot, bool)) {
	if tracker == nil {
		return w, tracker.Finalize
	}
	r := &featureActivationResponseWriter{ResponseWriter: w, tracker: tracker}
	r.declareTrailer()
	if _, ok := w.(http.Flusher); ok {
		return &featureActivationFlusher{featureActivationFlushError: &featureActivationFlushError{featureActivationResponseWriter: r}}, r.finish
	}
	if _, ok := w.(interface{ FlushError() error }); ok {
		return &featureActivationFlushError{featureActivationResponseWriter: r}, r.finish
	}
	return r, r.finish
}

type featureActivationResponseWriter struct {
	http.ResponseWriter
	tracker   *FeatureActivationTracker
	committed bool
}

func (w *featureActivationResponseWriter) Unwrap() http.ResponseWriter {
	return w.ResponseWriter
}

func (w *featureActivationResponseWriter) declareTrailer() {
	for _, declaration := range w.Header().Values("Trailer") {
		for _, name := range strings.Split(declaration, ",") {
			if strings.EqualFold(strings.TrimSpace(name), HeaderFeaturesUsedFinal) {
				return
			}
		}
	}
	w.Header().Add("Trailer", HeaderFeaturesUsedFinal)
}

func (w *featureActivationResponseWriter) WriteHeader(status int) {
	if w.committed {
		return
	}
	if status >= 100 && status < 200 && status != http.StatusSwitchingProtocols {
		w.ResponseWriter.WriteHeader(status)
		return
	}
	snapshot := w.tracker.Snapshot()
	w.declareTrailer()
	h := w.Header()
	h.Set(HeaderFeaturesEnabled, joinActivationFeatures(snapshot.Enabled))
	h.Set(HeaderFeaturesUsed, joinActivationFeatures(snapshot.Used))
	h.Del("Content-Length")
	h.Del(HeaderFeaturesUsedFinal)
	w.ResponseWriter.WriteHeader(status)
	w.committed = true
}

func (w *featureActivationResponseWriter) Write(body []byte) (int, error) {
	if !w.committed {
		w.WriteHeader(http.StatusOK)
	}
	return w.ResponseWriter.Write(body)
}

func (w *featureActivationResponseWriter) finish() (FeatureActivationSnapshot, bool) {
	snapshot, first := w.tracker.Finalize()
	if first {
		if !w.committed {
			w.WriteHeader(http.StatusOK)
		}
		if w.tracker.completeEvidence() {
			w.Header().Set(HeaderFeaturesUsedFinal, joinActivationFeatures(snapshot.Used))
		}
	}
	return snapshot, first
}

type featureActivationFlushError struct {
	*featureActivationResponseWriter
}

func (w *featureActivationFlushError) FlushError() error {
	if !w.committed {
		w.WriteHeader(http.StatusOK)
	}
	if f, ok := w.ResponseWriter.(interface{ FlushError() error }); ok {
		return f.FlushError()
	}
	w.ResponseWriter.(http.Flusher).Flush()
	return nil
}

type featureActivationFlusher struct {
	*featureActivationFlushError
}

func (w *featureActivationFlusher) Flush() {
	_ = w.FlushError()
}

func joinActivationFeatures(features []ServeFeature) string {
	names := make([]string, len(features))
	for i, feature := range features {
		names[i] = string(feature)
	}
	return strings.Join(names, ",")
}
