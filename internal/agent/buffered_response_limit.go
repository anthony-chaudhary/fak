package agent

import (
	"context"
	"errors"
	"fmt"
	"io"
	"math"
)

// DefaultMaxBufferedResponseBytes is the default byte ceiling for buffered upstream
// HTTP responses read by HTTPPlanner.Complete and CompleteStream's HTTP 200 non-SSE
// fallback. It aligns with the 8 MiB response-body ceiling enforced by internal/engine's
// HTTP adapters (maxHTTPAdapterResponseBytes = 8 << 20 in adapter_shared.go) and
// pkg/fakclient (maxResponseBytes = 8 << 20), while sitting above openAIChatResponseLimit
// (4 << 20 in openai_chat.go) so full-turn JSON completions, reasoning blocks, tool-call
// payloads, and ForceResponsesStream SSE envelopes fit with headroom while bounding memory
// against an unbounded upstream body.
const DefaultMaxBufferedResponseBytes int64 = 8 << 20

// maxPlannerRejectedBodyBytes bounds non-200 error response reads used for status/remedy
// classification and truncated operator diagnostics, matching streamConnect and
// StreamAnthropicRaw.
const maxPlannerRejectedBodyBytes int64 = 4096

// ErrUpstreamResponseTooLarge matches an *UpstreamResponseTooLargeError via errors.Is.
var ErrUpstreamResponseTooLarge = errors.New("agent: upstream buffered response exceeds byte limit")

// UpstreamResponseTooLargeError reports that a buffered upstream HTTP response body
// exceeded the planner's configured byte ceiling before JSON parsing or completion delivery.
type UpstreamResponseTooLargeError struct {
	Provider Provider
	Status   int
	Limit    int64
}

// Error formats the provider, HTTP status, and configured byte ceiling.
func (e *UpstreamResponseTooLargeError) Error() string {
	if e.Provider != "" {
		return fmt.Sprintf("planner: %s: buffered response body exceeds %d bytes (HTTP %d)", e.Provider, e.Limit, e.Status)
	}
	return fmt.Sprintf("planner: buffered response body exceeds %d bytes (HTTP %d)", e.Limit, e.Status)
}

// Unwrap returns ErrUpstreamResponseTooLarge for errors.Is matching.
func (e *UpstreamResponseTooLargeError) Unwrap() error { return ErrUpstreamResponseTooLarge }

func (p *HTTPPlanner) maxBufferedResponseBytes() int64 {
	if p != nil && p.MaxBufferedResponseBytes > 0 {
		return p.MaxBufferedResponseBytes
	}
	return DefaultMaxBufferedResponseBytes
}

func (p *HTTPPlanner) maxRejectedResponseBytes() int64 {
	limit := p.maxBufferedResponseBytes()
	if limit < maxPlannerRejectedBodyBytes {
		return limit
	}
	return maxPlannerRejectedBodyBytes
}

func readBufferedResponseBody(body io.Reader, limit int64, provider Provider, status int) ([]byte, error) {
	if limit <= 0 {
		limit = DefaultMaxBufferedResponseBytes
	}
	readLimit := limit + 1
	if limit == math.MaxInt64 {
		readLimit = math.MaxInt64
	}
	raw, err := io.ReadAll(io.LimitReader(body, readLimit))
	if errors.Is(err, context.Canceled) {
		return nil, err
	}
	if int64(len(raw)) > limit {
		return nil, &UpstreamResponseTooLargeError{
			Provider: provider,
			Status:   status,
			Limit:    limit,
		}
	}
	if err != nil {
		return nil, err
	}
	return raw, nil
}
