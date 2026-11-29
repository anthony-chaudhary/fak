package gateway

import (
	"errors"
	"net/http"
	"strings"
)

// GatewayExceptionHeader signals an unrecoverable gateway/upstream error that
// must immediately halt fallback chain traversal.
const GatewayExceptionHeader = "x-portkey-gateway-exception"

// ErrGatewayExceptionHalted is returned when a fallback chain stops due to an
// unrecoverable gateway exception signal.
var ErrGatewayExceptionHalted = errors.New("gateway: fallback halted by unrecoverable exception")

// HasGatewayException reports whether the response headers carry a truthy
// gateway exception signal.
func HasGatewayException(headers http.Header) bool {
	if headers == nil {
		return false
	}
	val := strings.TrimSpace(strings.ToLower(headers.Get(GatewayExceptionHeader)))
	return val == "true" || val == "1" || val == "yes"
}

// RunFallbackChain executes targets in order until one succeeds or an
// unrecoverable gateway exception header halts the chain.
func RunFallbackChain(targets []string, invoke func(target string) (http.Header, error)) (string, []string, error) {
	var attempted []string
	var lastErr error
	for _, target := range targets {
		attempted = append(attempted, target)
		hdrs, err := invoke(target)
		if err == nil && !HasGatewayException(hdrs) {
			return target, attempted, nil
		}
		if HasGatewayException(hdrs) {
			if err != nil {
				return "", attempted, errors.Join(ErrGatewayExceptionHalted, err)
			}
			return "", attempted, ErrGatewayExceptionHalted
		}
		lastErr = err
	}
	if lastErr == nil {
		return "", attempted, ErrNoLeafTargets
	}
	return "", attempted, lastErr
}
