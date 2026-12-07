package main

import (
	"strings"
	"testing"
)

func TestResolveServeDefaultReasoningEffort(t *testing.T) {
	noEnv := func(string) string { return "" }
	tests := []struct {
		name    string
		flag    string
		env     string
		want    string
		wantErr bool
	}{
		{name: "unset is no default", want: ""},
		{name: "high accepted", flag: "high", want: "high"},
		{name: "case folded", flag: "XHIGH", want: "xhigh"},
		{name: "max accepted", flag: "max", want: "max"},
		{name: "bad value refused", flag: "ultra", wantErr: true},
		{name: "env fallback used", env: "high", want: "high"},
		{name: "flag beats env", flag: "low", env: "high", want: "low"},
		{name: "bad env refused", env: "bogus", wantErr: true},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			getenv := noEnv
			if tc.env != "" {
				getenv = func(k string) string {
					if k == serveDefaultReasoningEffortEnv {
						return tc.env
					}
					return ""
				}
			}
			got, err := resolveServeDefaultReasoningEffort(tc.flag, getenv)
			if tc.wantErr {
				if err == nil || !strings.Contains(err.Error(), "--default-reasoning-effort") {
					t.Fatalf("want flag error, got %v", err)
				}
				return
			}
			if err != nil {
				t.Fatalf("unexpected error: %v", err)
			}
			if got != tc.want {
				t.Fatalf("got %q, want %q", got, tc.want)
			}
		})
	}
}
