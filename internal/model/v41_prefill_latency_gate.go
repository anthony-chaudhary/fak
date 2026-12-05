package model

import (
	"errors"
	"fmt"
)

var ErrV41PrefillLatency = errors.New("model: V4.1 prefill cannot reach a first token within the declared watchdog window")

type V41PrefillLatencyError struct {
	Tokens           int     // prompt tokens the prefill was asked to ingest
	FaultedPerToken  int64   // measured routed-expert stride bytes one prompt token faults
	FaultBandwidth   int64   // declared fault bandwidth, bytes/second
	ProjectedSeconds float64 // projected first-token latency, seconds
	WindowSeconds    float64 // the first-token watchdog window the projection missed
}

func (e *V41PrefillLatencyError) Error() string {
	return fmt.Sprintf("%v: %d prompt tokens at %d faulted bytes/token over %d B/s projects %.1fs "+
		"first-token latency, beyond the %.1fs window",
		ErrV41PrefillLatency, e.Tokens, e.FaultedPerToken, e.FaultBandwidth,
		e.ProjectedSeconds, e.WindowSeconds)
}

func (e *V41PrefillLatencyError) Unwrap() error { return ErrV41PrefillLatency }

func (m *Model) v41PrefillLatencyCheck(tokens int, faultedPerToken int64, windowSeconds float64) (float64, error) {
	if m == nil || m.v41PrefillFaultBandwidth <= 0 || faultedPerToken <= 0 || tokens <= 0 {
		return 0, nil
	}
	volume := float64(faultedPerToken) * float64(tokens)
	projected := volume / float64(m.v41PrefillFaultBandwidth)
	if windowSeconds <= 0 || projected <= windowSeconds {
		return projected, nil
	}
	return projected, &V41PrefillLatencyError{
		Tokens:           tokens,
		FaultedPerToken:  faultedPerToken,
		FaultBandwidth:   m.v41PrefillFaultBandwidth,
		ProjectedSeconds: projected,
		WindowSeconds:    windowSeconds,
	}
}

func (m *Model) v41SetPrefillFaultBandwidth(bytesPerSecond int64) {
	if m == nil {
		return
	}
	if bytesPerSecond < 0 {
		bytesPerSecond = 0
	}
	m.v41PrefillFaultBandwidth = bytesPerSecond
}

func (m *Model) v41SetPrefillFirstTokenWindow(seconds float64) {
	if m == nil {
		return
	}
	if seconds < 0 {
		seconds = 0
	}
	m.v41PrefillFirstTokenWindow = seconds
}

func (m *Model) v41PrefillFirstTokenAdmitted(tokens int) error {
	if m == nil {
		return nil
	}
	if m.v41PrefillFaultBandwidth <= 0 || m.v41PrefillFirstTokenWindow <= 0 {
		return nil
	}
	perToken := m.V41ExpertFaultAttribution().Prefill.FaultedBytesPerToken
	if perToken <= 0 {
		return nil // cold model: no measured fault volume to project from
	}
	_, err := m.v41PrefillLatencyCheck(tokens, int64(perToken), m.v41PrefillFirstTokenWindow)
	return err
}
