package agent

import (
	"regexp"
	"strconv"
	"strings"
	"time"
)

var unrealRetryInPattern = regexp.MustCompile(`(?i)\btry again in\s+([0-9]+(?:\.[0-9]+)?)\s*(ms|s|m)\b`)

// ParseRateLimitMessageHint extracts a server-requested wait duration from
// error text (e.g. "Please try again in 11.054s" or "28ms") strictly for
// rate_limit_exceeded errors.
func ParseRateLimitMessageHint(errCode, msg string) (time.Duration, bool) {
	if !strings.EqualFold(strings.TrimSpace(errCode), "rate_limit_exceeded") {
		return 0, false
	}
	m := unrealRetryInPattern.FindStringSubmatch(msg)
	if len(m) != 3 {
		return 0, false
	}
	val, err := strconv.ParseFloat(m[1], 64)
	if err != nil || val <= 0 {
		return 0, false
	}
	switch strings.ToLower(m[2]) {
	case "ms":
		return time.Duration(val * float64(time.Millisecond)), true
	case "s":
		return time.Duration(val * float64(time.Second)), true
	case "m":
		return time.Duration(val * float64(time.Minute)), true
	default:
		return 0, false
	}
}

// ComputeUnrealRetryDelay computes the effective retry wait:
//   - If a server hint (Retry-After or rate_limit_exceeded message hint) is
//     present, take max(headerHint, messageHint) and never shorten it with jitter.
//   - Otherwise apply downward-only jitter (jitterFactor in [0, 1]) to baseBackoff.
func ComputeUnrealRetryDelay(baseBackoff, headerHint, messageHint time.Duration, jitterFactor float64) time.Duration {
	serverHint := headerHint
	if messageHint > serverHint {
		serverHint = messageHint
	}
	if serverHint > 0 {
		if baseBackoff > serverHint {
			return baseBackoff
		}
		return serverHint
	}
	if jitterFactor <= 0 {
		return 0
	}
	if jitterFactor >= 1 {
		return baseBackoff
	}
	return time.Duration(float64(baseBackoff) * jitterFactor)
}
