package agent

import (
	"encoding/json"
	"strings"
)

// UnrealStreamError represents an extracted in-band 200-stream error payload.
type UnrealStreamError struct {
	Code    string `json:"code"`
	Type    string `json:"type"`
	Message string `json:"message"`
}

// ExtractUnrealStreamError reads code/type/message from either top-level
// fields or a nested {"error": {...}} object.
func ExtractUnrealStreamError(raw []byte) (UnrealStreamError, bool) {
	var envelope struct {
		Code    string             `json:"code"`
		Type    string             `json:"type"`
		Message string             `json:"message"`
		Error   *UnrealStreamError `json:"error"`
	}
	if err := json.Unmarshal(raw, &envelope); err != nil {
		return UnrealStreamError{}, false
	}
	if envelope.Error != nil && (envelope.Error.Code != "" || envelope.Error.Type != "" || envelope.Error.Message != "") {
		return *envelope.Error, true
	}
	if envelope.Code != "" || envelope.Type != "" || envelope.Message != "" {
		return UnrealStreamError{Code: envelope.Code, Type: envelope.Type, Message: envelope.Message}, true
	}
	return UnrealStreamError{}, false
}

// IsFinalStreamErrorCode reports whether a normalized error code is terminal
// (quota, credit, billing, context_length, policy, auth) and must not retry.
func IsFinalStreamErrorCode(code string) bool {
	norm := strings.ToLower(strings.TrimSpace(code))
	switch {
	case strings.Contains(norm, "quota"),
		strings.Contains(norm, "credit"),
		strings.Contains(norm, "billing"),
		strings.Contains(norm, "context_length"),
		strings.Contains(norm, "policy"),
		strings.Contains(norm, "auth"),
		strings.Contains(norm, "invalid_api_key"):
		return true
	default:
		return false
	}
}
