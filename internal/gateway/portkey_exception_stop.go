package gateway

import (
	"errors"
	"net/http"
	"strings"
)

const GatewayExceptionHeader = "x-portkey-gateway-exception"

var ErrGatewayExceptionHalted = errors.New("gateway: fallback halted by unrecoverable exception")

func HasGatewayException(headers http.Header) bool {
	if headers == nil {
		return false
	}
	val := strings.TrimSpace(strings.ToLower(headers.Get(GatewayExceptionHeader)))
	return val == "true" || val == "1" || val == "yes"
}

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
