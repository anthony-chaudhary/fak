package agent

import (
	"encoding/json"
	"errors"
	"testing"
)

func TestUnrealNormalizeReplayableToolArgs(t *testing.T) {
	cases := []struct {
		name    string
		raw     string
		wantErr bool
	}{
		{name: "valid_object", raw: `{"path":"a.go","line":10}`, wantErr: false},
		{name: "empty_string", raw: ``, wantErr: true},
		{name: "truncated_json", raw: `{"path":"a.go"`, wantErr: true},
		{name: "array_instead_of_object", raw: `[1,2,3]`, wantErr: true},
		{name: "null_literal", raw: `null`, wantErr: true},
		{name: "scalar_string", raw: `"hello"`, wantErr: true},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			parsed, replayJSON, err := NormalizeReplayableToolArgs(tc.raw)
			if tc.wantErr {
				if !errors.Is(err, ErrInvalidToolArguments) {
					t.Fatalf("expected ErrInvalidToolArguments, got %v", err)
				}
				if parsed != nil {
					t.Fatalf("expected nil parsed map on error, got %v", parsed)
				}
				var m map[string]string
				if uerr := json.Unmarshal([]byte(replayJSON), &m); uerr != nil {
					t.Fatalf("replay JSON invalid: %v", uerr)
				}
				if m["invalid_arguments"] != tc.raw {
					t.Fatalf("expected raw %q preserved, got %q", tc.raw, m["invalid_arguments"])
				}
			} else {
				if err != nil {
					t.Fatalf("unexpected error: %v", err)
				}
				if parsed["path"] != "a.go" {
					t.Fatalf("unexpected parsed map: %v", parsed)
				}
			}
		})
	}
}
