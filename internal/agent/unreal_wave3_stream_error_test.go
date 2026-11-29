package agent

import "testing"

func TestUnrealWave3StreamErrorExtraction(t *testing.T) {
	nested := []byte(`{"error":{"code":"credit_balance_exhausted","type":"billing_error","message":"out of credits"}}`)
	e1, ok := ExtractUnrealStreamError(nested)
	if !ok || e1.Code != "credit_balance_exhausted" || !IsFinalStreamErrorCode(e1.Code) {
		t.Fatalf("expected final nested error, got %+v ok=%v", e1, ok)
	}

	top := []byte(`{"code":"rate_limit_exceeded","type":"rate_limit","message":"slow down"}`)
	e2, ok := ExtractUnrealStreamError(top)
	if !ok || e2.Code != "rate_limit_exceeded" || IsFinalStreamErrorCode(e2.Code) {
		t.Fatalf("expected retryable top-level error, got %+v ok=%v", e2, ok)
	}
}
