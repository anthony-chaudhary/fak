package agent

import (
	"bytes"
	"encoding/json"
	"errors"
)

var ErrInvalidToolArguments = errors.New("agent: tool call arguments must be a valid JSON object")

// NormalizeReplayableToolArgs validates raw tool-call arguments for execution
// while preserving malformed or non-object payloads as {"invalid_arguments":"<raw>"}
// so transcript replay remains provider-valid without silently discarding errors.
func NormalizeReplayableToolArgs(raw string) (map[string]any, string, error) {
	trimmed := bytes.TrimSpace([]byte(raw))
	if len(trimmed) > 0 && trimmed[0] == '{' {
		var obj map[string]any
		if err := json.Unmarshal(trimmed, &obj); err == nil && obj != nil {
			canon, _ := json.Marshal(obj)
			return obj, string(canon), nil
		}
	}

	wrapped, err := json.Marshal(struct {
		InvalidArguments string `json:"invalid_arguments"`
	}{
		InvalidArguments: raw,
	})
	if err != nil {
		return nil, `{"invalid_arguments":""}`, ErrInvalidToolArguments
	}
	return nil, string(wrapped), ErrInvalidToolArguments
}
