package gateway

import (
	"errors"
	"net/http"
	"testing"
)

func TestPortkeyGatewayExceptionStopsFallback(t *testing.T) {
	targets := []string{"primary", "secondary", "tertiary"}

	winner, attempted, err := RunFallbackChain(targets, func(target string) (http.Header, error) {
		if target == "primary" {
			h := http.Header{}
			h.Set(GatewayExceptionHeader, "true")
			return h, errors.New("policy rejected")
		}
		return nil, nil
	})
	if !errors.Is(err, ErrGatewayExceptionHalted) {
		t.Fatalf("err = %v, want ErrGatewayExceptionHalted", err)
	}
	if winner != "" || len(attempted) != 1 || attempted[0] != "primary" {
		t.Fatalf("expected immediate stop after primary, got winner=%q attempted=%v", winner, attempted)
	}

	winner, attempted, err = RunFallbackChain(targets, func(target string) (http.Header, error) {
		if target == "primary" {
			return nil, errors.New("transient 503")
		}
		return nil, nil
	})
	if err != nil {
		t.Fatalf("unexpected err: %v", err)
	}
	if winner != "secondary" || len(attempted) != 2 {
		t.Fatalf("expected fallback to secondary, got winner=%q attempted=%v", winner, attempted)
	}
}
